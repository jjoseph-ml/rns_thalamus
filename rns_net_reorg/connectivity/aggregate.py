"""Step 5c/5d: aggregate per-clip PLV and build daily exploratory summaries."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from rns_net_reorg.config import LL_DUR, PATIENTS_DIR, PRETRIGGER_EPOCH_SEC
from rns_net_reorg.io.atomic import save_npz_atomic
from rns_net_reorg.connectivity.plv import (
    EPOCH_FULL,
    EPOCH_PRE_TRIGGER,
    get_connectivity_dir,
    plv_clip_path,
)
from rns_net_reorg.io.catalog import (
    analysis_date_from_central,
    classify_day_night_central,
    load_catalog,
    to_central_datetime,
)
from rns_net_reorg.preproc.line_length import get_linelength_dir


logger = logging.getLogger("rns_net_reorg")

PLV_VARIANTS = (
    ("PLV", False),
    ("PLVDespiked", True),
)
EPOCHS = (EPOCH_PRE_TRIGGER, EPOCH_FULL)

BANDS = {
    "Theta (4-8Hz)": (4.0, 8.0),
    "Alpha (8-15Hz)": (8.0, 15.0),
    "Beta (15-30Hz)": (15.0, 30.0),
    "Gamma (30-100Hz)": (30.0, 100.0),
    "LowG (30-70Hz)": (30.0, 70.0),
    "HighG (70-100Hz)": (70.0, 100.0),
    "Broadband (4-100Hz)": (4.0, 100.0),
}


@dataclass(frozen=True)
class AggregatePLVResult:
    """Summary returned by the patient-level Step 5c runner."""

    outputs: Dict[str, Path]
    included_clips: Dict[str, int]
    skipped_clips: int
    written: bool


@dataclass(frozen=True)
class DailyFeatureResult:
    """Summary returned by the Step 5d daily resampling runner."""

    ll_output: Path
    plv_output: Path
    plv_despiked_output: Path
    plv_full_output: Path
    plv_despiked_full_output: Path
    written: bool


@dataclass(frozen=True)
class PLVTrendBuildResult:
    """Clip-aggregated PLV trend frames for the Daily PLV page."""

    combined: pd.DataFrame
    day: Optional[pd.DataFrame]
    night: Optional[pd.DataFrame]
    n_unclassified_clips: int


def get_glm_dir(patient_id: str) -> Path:
    """Return the per-patient GLM/daily-feature output directory."""
    return PATIENTS_DIR / str(patient_id) / "rns_net_reorg" / "glm"


def daily_plv_path(
    patient_id: str,
    epoch: str,
    despiked: bool = False,
) -> Path:
    """Return the daily PLV pickle path for one epoch and despike variant.

    Pre_Trigger keeps the historical filenames. Full uses separate exploratory
    ``*_Full_Features`` names so clip-duration variability is never mixed into
    the paper-aligned Pre_Trigger daily series.
    """

    patient_id = str(patient_id)
    if epoch == EPOCH_PRE_TRIGGER:
        name = (
            f"Daily_PLVDespiked_Features.{patient_id}.pkl"
            if despiked
            else f"Daily_PLV_Features.{patient_id}.pkl"
        )
    elif epoch == EPOCH_FULL:
        name = (
            f"Daily_PLVDespiked_Full_Features.{patient_id}.pkl"
            if despiked
            else f"Daily_PLV_Full_Features.{patient_id}.pkl"
        )
    else:
        raise ValueError(f"unsupported daily PLV epoch: {epoch}")
    return get_glm_dir(patient_id) / name


def _load_npz(path: Path) -> Dict:
    with np.load(path, allow_pickle=True) as npz:
        result = {}
        for key in npz.files:
            value = npz[key]
            if value.shape == () and value.dtype == object:
                value = value.item()
            result[key] = value
    return result


def patient_plv_path(patient_id: str, epoch: str, despiked: bool = False) -> Path:
    """Return the patient-level PLV / PLVDespiked Pre_Trigger/Full path."""
    prefix = "PLVDespiked" if despiked else "PLV"
    return get_connectivity_dir(patient_id) / f"{prefix}.{epoch}.{patient_id}.npz"


def _existing_clip_count(path: Path) -> int:
    with np.load(path, allow_pickle=False) as npz:
        return int(np.asarray(npz["signal"]).shape[0])


def _stack_variant(
    patient_id: str,
    catalog: pd.DataFrame,
    epoch: str,
    despiked: bool,
    epoch_sec: float,
) -> Tuple[Optional[Dict], int, int, int]:
    """Stack one PLV variant/epoch across eligible clips.

    Returns ``(stacked, n_included, n_short_pretrigger, n_missing_or_bad)``.
    """

    rows: List[np.ndarray] = []
    filenames: List[str] = []
    timestamps: List[str] = []
    catalog_indices: List[int] = []
    pretrigger_lengths: List[float] = []
    channel_rows: List[np.ndarray] = []
    pair_rows: List[np.ndarray] = []
    n_samples: List[int] = []
    masked_channel_rows: List[np.ndarray] = []
    masked_pair_rows: List[np.ndarray] = []
    freqs = None
    n_short = 0
    n_missing = 0
    variant = f"{'PLVDespiked' if despiked else 'PLV'}.{epoch}"

    for _, row in catalog.iterrows():
        filename = str(row["Filename"])
        try:
            pretrigger_length = float(row["ECoG pre-trigger length"])
        except (KeyError, TypeError, ValueError):
            pretrigger_length = np.nan

        if epoch == EPOCH_PRE_TRIGGER:
            if not np.isfinite(pretrigger_length) or pretrigger_length < epoch_sec:
                n_short += 1
                continue

        path = plv_clip_path(patient_id, filename, epoch, despiked=despiked)
        if not path.is_file():
            n_missing += 1
            continue

        try:
            payload = _load_npz(path)
            signal = np.asarray(payload["signal"], dtype=float)
            clip_freqs = np.asarray(payload["freqs"], dtype=float)
            channel_label = np.asarray(payload["channel_label"]).astype(str)
            pair_label = np.asarray(payload["pair_label"]).astype(str)
            clip_n_samples = int(np.asarray(payload["n_samples"]).item())
            masked_fraction_channel = np.asarray(
                payload["masked_fraction_channel"], dtype=float
            )
            masked_fraction_pair = np.asarray(
                payload["masked_fraction_pair"], dtype=float
            )
            timestamp = str(row.get("Raw UTC Timestamp", payload.get("timestamp", "")))
            catalog_index = int(row.get("original_index", len(rows)))

            if signal.shape != (25, 6):
                raise ValueError(f"unexpected PLV shape {signal.shape}")
            if clip_freqs.shape != (25,) or not np.isfinite(clip_freqs).all():
                raise ValueError(f"unexpected frequency axis shape {clip_freqs.shape}")
            if channel_label.shape != (4,):
                raise ValueError(
                    f"unexpected channel_label shape {channel_label.shape}"
                )
            if pair_label.shape != (6,):
                raise ValueError(f"unexpected pair_label shape {pair_label.shape}")
            if masked_fraction_channel.shape != (4,):
                raise ValueError(
                    "unexpected masked_fraction_channel shape "
                    f"{masked_fraction_channel.shape}"
                )
            if masked_fraction_pair.shape != (6,):
                raise ValueError(
                    f"unexpected masked_fraction_pair shape {masked_fraction_pair.shape}"
                )

            if freqs is not None and (
                clip_freqs.shape != freqs.shape or not np.allclose(clip_freqs, freqs)
            ):
                raise ValueError("frequency axes differ across clips")

            if freqs is None:
                freqs = clip_freqs
            rows.append(signal)
            filenames.append(filename)
            timestamps.append(timestamp)
            catalog_indices.append(catalog_index)
            pretrigger_lengths.append(
                pretrigger_length if np.isfinite(pretrigger_length) else np.nan
            )
            channel_rows.append(channel_label)
            pair_rows.append(pair_label)
            n_samples.append(clip_n_samples)
            masked_channel_rows.append(masked_fraction_channel)
            masked_pair_rows.append(masked_fraction_pair)
        except Exception as exc:
            logger.warning(
                "Skipping %s during PLV aggregation (%s): %s",
                filename,
                variant,
                exc,
            )
            n_missing += 1

    if n_short or n_missing:
        logger.info(
            "%s: included %d, skipped short-pretrigger %d, missing/bad inputs %d",
            variant,
            len(rows),
            n_short,
            n_missing,
        )

    if not rows:
        return None, 0, n_short, n_missing

    stacked = {
        "signal": np.stack(rows, axis=0),
        "freqs": np.asarray(freqs, dtype=float),
        "clip_filename": np.asarray(filenames),
        "clip_timestamp": np.asarray(timestamps),
        "clip_catalog_index": np.asarray(catalog_indices, dtype=int),
        "clip_pretrigger_sec": np.asarray(pretrigger_lengths, dtype=float),
        "channel_label": np.stack(channel_rows, axis=0).astype(str),
        "pair_label": np.stack(pair_rows, axis=0).astype(str),
        "n_samples": np.asarray(n_samples, dtype=int),
        "masked_fraction_channel": np.stack(masked_channel_rows, axis=0),
        "masked_fraction_pair": np.stack(masked_pair_rows, axis=0),
        "epoch": np.array(epoch),
        "epoch_sec": np.array(epoch_sec if epoch == EPOCH_PRE_TRIGGER else np.nan),
        "despiked": np.array(bool(despiked)),
        "trigger_filter": np.array("Scheduled"),
        "channel_rule": np.array("all_4_enabled"),
        "axis_ord": np.array(["clip", "wavelet", "pair"]),
    }
    return stacked, len(rows), n_short, n_missing


def run_aggregate_plv_patient(
    patient_id: str,
    overwrite: bool = False,
    epoch_sec: float = PRETRIGGER_EPOCH_SEC,
) -> AggregatePLVResult:
    """Aggregate per-clip PLV files into patient-level Pre_Trigger/Full tensors."""

    patient_id = str(patient_id)
    output_dir = get_connectivity_dir(patient_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        f"{prefix}.{epoch}": patient_plv_path(patient_id, epoch, despiked)
        for prefix, despiked in PLV_VARIANTS
        for epoch in EPOCHS
    }

    if all(path.is_file() for path in outputs.values()) and not overwrite:
        included = {
            key: _existing_clip_count(path) for key, path in outputs.items()
        }
        logger.info(
            "Step 5c outputs already exist for patient %s; skipping", patient_id
        )
        return AggregatePLVResult(
            outputs=outputs,
            included_clips=included,
            skipped_clips=0,
            written=False,
        )

    catalog = load_catalog(patient_id)
    catalog_n = int(len(catalog))
    included: Dict[str, int] = {}
    # Max unique-catalog skips across variants (not multiplied by 4).
    skipped_unique = 0
    written_any = False

    for prefix, despiked in PLV_VARIANTS:
        for epoch in EPOCHS:
            key = f"{prefix}.{epoch}"
            stacked, n_included, n_short, n_missing = _stack_variant(
                patient_id,
                catalog,
                epoch=epoch,
                despiked=despiked,
                epoch_sec=epoch_sec,
            )
            skipped_unique = max(skipped_unique, n_short + n_missing)
            included[key] = n_included
            if stacked is None:
                logger.warning(
                    "No eligible clips for %s patient %s", key, patient_id
                )
                continue
            out_path = outputs[key]
            save_npz_atomic(out_path, **stacked)
            written_any = True
            logger.info(
                "Wrote %s for patient %s: included %d / catalog %d",
                out_path.name,
                patient_id,
                n_included,
                catalog_n,
            )

    if not written_any and not all(path.is_file() for path in outputs.values()):
        raise RuntimeError(
            f"No eligible PLV clips could be aggregated for patient {patient_id}"
        )

    return AggregatePLVResult(
        outputs=outputs,
        included_clips=included,
        skipped_clips=skipped_unique,
        written=written_any,
    )


def _parse_clip_timestamps(values: np.ndarray) -> pd.DatetimeIndex:
    parsed = pd.to_datetime(pd.Series(values), errors="coerce", utc=False)
    if parsed.isna().all():
        raise ValueError("clip timestamps could not be parsed")
    return pd.DatetimeIndex(parsed)


def _metric_columns() -> List[str]:
    return ["PLV_Global", "PLV_Intra", "PLV_Inter"] + [
        f"PLV_Pair_{pair_i}" for pair_i in range(6)
    ]


def _build_clip_level_plv_frame(plv_path: Path) -> pd.DataFrame:
    """Return one row per clip per band with summary/pair PLV metrics."""

    data = _load_npz(plv_path)
    signal = np.asarray(data["signal"], dtype=float)
    freqs = np.asarray(data["freqs"], dtype=float)
    if signal.ndim != 3 or signal.shape[1:] != (freqs.size, 6):
        raise ValueError("PLV signal must have shape [clip, n_freq, 6]")

    filenames = np.asarray(data["clip_filename"]).astype(str)
    timestamps = _parse_clip_timestamps(data["clip_timestamp"])
    x_global = np.nanmedian(signal, axis=-1)
    x_intra = np.nanmedian(signal[:, :, [0, -1]], axis=-1)
    x_inter = np.nanmedian(signal[:, :, 1:-1], axis=-1)

    frames = []
    for band_name, (lo, hi) in BANDS.items():
        band_ix = np.flatnonzero((freqs >= lo) & (freqs < hi))
        if band_ix.size == 0:
            continue
        columns = {
            "clip_filename": filenames,
            "clip_timestamp": timestamps,
            "PLV_Global": np.nanmax(x_global[:, band_ix], axis=1),
            "PLV_Intra": np.nanmax(x_intra[:, band_ix], axis=1),
            "PLV_Inter": np.nanmax(x_inter[:, band_ix], axis=1),
        }
        for pair_i in range(6):
            columns[f"PLV_Pair_{pair_i}"] = np.nanmax(
                signal[:, band_ix, pair_i], axis=1
            )
        columns["PLV_Band"] = band_name
        frames.append(pd.DataFrame(columns))

    if not frames:
        raise ValueError("no frequency bands matched the PLV frequency axis")

    clip = pd.concat(frames, axis=0, ignore_index=True)
    clip = clip[~pd.isna(clip["clip_timestamp"])].sort_values("clip_timestamp")
    return clip.reset_index(drop=True)


def _catalog_utc_lookup(catalog: pd.DataFrame) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for _, row in catalog.iterrows():
        filename = str(row["Filename"])
        lookup[filename] = str(
            row.get("Raw UTC Timestamp", row.get("Raw UTC timestamp", ""))
        )
    return lookup


def _attach_central_metadata(
    clip: pd.DataFrame, catalog: pd.DataFrame
) -> Tuple[pd.DataFrame, int]:
    """Add Central timestamps, diurnal class, and analysis dates to clip rows."""

    utc_lookup = _catalog_utc_lookup(catalog)
    central_times: List[Optional[pd.Timestamp]] = []
    diurnal_values: List[Optional[str]] = []
    analysis_dates: List[Optional[date]] = []
    thumbnail_dates: List[Optional[date]] = []
    n_unclassified = 0
    seen_unclassified: set[str] = set()

    for filename in clip["clip_filename"].astype(str):
        dt_central = to_central_datetime(utc_lookup.get(filename))
        if dt_central is None:
            if filename not in seen_unclassified:
                seen_unclassified.add(filename)
                n_unclassified += 1
            central_times.append(None)
            diurnal_values.append(None)
            analysis_dates.append(None)
            thumbnail_dates.append(None)
            continue
        central_ts = pd.Timestamp(dt_central)
        central_times.append(central_ts)
        diurnal_values.append(classify_day_night_central(dt_central))
        analysis_dates.append(analysis_date_from_central(dt_central))
        thumbnail_dates.append(dt_central.date())

    enriched = clip.copy()
    enriched["central_timestamp"] = central_times
    enriched["diurnal"] = diurnal_values
    enriched["analysis_date"] = analysis_dates
    enriched["thumbnail_date"] = thumbnail_dates
    return enriched, n_unclassified


def _bin_starts_for_dates(dates: pd.DatetimeIndex, bin_rule: str) -> pd.DatetimeIndex:
    if dates.empty:
        return pd.DatetimeIndex([])
    if bin_rule == "1D":
        start = dates.min().normalize()
        end = dates.max().normalize()
        return pd.date_range(start, end, freq="1D")
    if bin_rule == "W-SUN":
        start = dates.min().to_period("W-SUN").start_time.normalize()
        end = dates.max().to_period("W-SUN").start_time.normalize()
        return pd.date_range(start, end, freq="W-MON")
    raise ValueError(f"unsupported bin rule: {bin_rule}")


def _aggregate_clip_frame(
    clip: pd.DataFrame,
    *,
    date_col: str,
    bin_rule: str,
    diurnal: Optional[str] = None,
) -> pd.DataFrame:
    """Mean clip-level PLV metrics into calendar-complete daily/weekly bins."""

    metric_cols = _metric_columns()
    subset = clip.copy()
    if diurnal is not None:
        subset = subset[subset["diurnal"] == diurnal]
    subset = subset[pd.notna(subset[date_col])].copy()
    if subset.empty:
        return pd.DataFrame(columns=metric_cols + ["PLV_Band"])

    subset["bin_date"] = pd.to_datetime(subset[date_col]).dt.normalize()
    if bin_rule == "W-SUN":
        subset["bin_date"] = (
            subset["bin_date"].dt.to_period("W-SUN").dt.start_time.dt.normalize()
        )

    daily_parts = []
    for band_name, group in subset.groupby("PLV_Band", sort=False):
        part = (
            group.groupby("bin_date", sort=True)[metric_cols]
            .mean()
            .sort_index()
        )
        full_index = _bin_starts_for_dates(
            pd.DatetimeIndex(part.index), bin_rule
        )
        part = part.reindex(full_index)
        part["PLV_Band"] = band_name
        daily_parts.append(part)

    if not daily_parts:
        return pd.DataFrame(columns=metric_cols + ["PLV_Band"])

    out = pd.concat(daily_parts).sort_index()
    out.index.name = "date"
    return out


def build_plv_trend_from_npz(
    plv_path: Path,
    catalog: pd.DataFrame,
    *,
    bin_rule: Literal["1D", "W-SUN"] = "1D",
    split: Literal["all", "day_night"] = "all",
) -> PLVTrendBuildResult:
    """Build exploratory PLV trends directly from a patient-level PLV NPZ."""

    clip = _build_clip_level_plv_frame(plv_path)
    enriched, n_unclassified = _attach_central_metadata(clip, catalog)
    if split == "all":
        working = enriched[pd.notna(enriched["thumbnail_date"])].copy()
        combined = _aggregate_clip_frame(
            working, date_col="thumbnail_date", bin_rule=bin_rule
        )
        return PLVTrendBuildResult(
            combined=combined,
            day=None,
            night=None,
            n_unclassified_clips=n_unclassified,
        )

    working = enriched[pd.notna(enriched["analysis_date"])].copy()
    combined = _aggregate_clip_frame(
        working, date_col="analysis_date", bin_rule=bin_rule
    )
    day = _aggregate_clip_frame(
        working,
        date_col="analysis_date",
        bin_rule=bin_rule,
        diurnal="day",
    )
    night = _aggregate_clip_frame(
        working,
        date_col="analysis_date",
        bin_rule=bin_rule,
        diurnal="night",
    )
    return PLVTrendBuildResult(
        combined=combined,
        day=day,
        night=night,
        n_unclassified_clips=n_unclassified,
    )


def build_daily_plv_features(plv_path: Path) -> pd.DataFrame:
    """Build exploratory daily band PLV features from a patient PLV NPZ.

    Follows reference resample_PLV band/Global/Intra/Inter definitions, then
    averages to calendar days. This is not the paper-faithful GLM input.
    """

    clip = _build_clip_level_plv_frame(plv_path)
    clip["clip_bin_date"] = pd.to_datetime(clip["clip_timestamp"]).dt.normalize()
    return _aggregate_clip_frame(clip, date_col="clip_bin_date", bin_rule="1D")


def build_weekly_plv_features(plv_path: Path, catalog: pd.DataFrame) -> pd.DataFrame:
    """Build exploratory weekly band PLV features using Central thumbnail dates."""

    result = build_plv_trend_from_npz(
        plv_path,
        catalog,
        bin_rule="W-SUN",
        split="all",
    )
    return result.combined


def build_daily_ll_features(ll_feat_path: Path) -> pd.DataFrame:
    """Build daily LL summary features from LL_FEAT.Pre_Trigger NPZ.

    Clip-level Fano and CoVR follow the reference resample_LL definitions;
    values are then averaged to calendar days.
    """

    data = _load_npz(ll_feat_path)
    signal = np.asarray(data["signal"], dtype=float)
    if signal.ndim != 3 or signal.shape[1] < 2:
        raise ValueError("LL_FEAT signal must have shape [clip, feature, channel]")

    ll_mean = signal[:, 0, :]
    ll_var = signal[:, 1, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        fano = ll_var / ll_mean
        covr = np.sqrt(ll_var) / ll_mean

    # Match reference: nanmax over channels, then keep mean/var/Fano/CoVR.
    clip = pd.DataFrame(
        {
            "ll_mean": np.nanmax(ll_mean, axis=1),
            "ll_variance": np.nanmax(ll_var, axis=1),
            "Fano": np.nanmax(fano, axis=1),
            "CoVR": np.nanmax(covr, axis=1),
        },
        index=_parse_clip_timestamps(data["clip_timestamp"]),
    )
    clip = clip[~clip.index.isna()].sort_index()
    daily = clip.resample("1D").mean()
    daily.index.name = "date"
    return daily


def run_daily_features_patient(
    patient_id: str,
    overwrite: bool = False,
    ll_dur: float = LL_DUR,
) -> DailyFeatureResult:
    """Write Step 5d daily LL and exploratory daily PLV pickle summaries.

    Pre_Trigger daily band PLV is the primary exploratory longitudinal series.
    Full-clip daily band PLV is written separately for PI-requested QA; clip
    durations and post-trigger content can vary, so it must not replace
    Pre_Trigger outputs or be mixed into them.
    """

    patient_id = str(patient_id)
    glm_dir = get_glm_dir(patient_id)
    glm_dir.mkdir(parents=True, exist_ok=True)

    ll_output = glm_dir / f"Daily_LL_Features.{patient_id}.pkl"
    plv_output = daily_plv_path(patient_id, EPOCH_PRE_TRIGGER, despiked=False)
    plv_despiked_output = daily_plv_path(
        patient_id, EPOCH_PRE_TRIGGER, despiked=True
    )
    plv_full_output = daily_plv_path(patient_id, EPOCH_FULL, despiked=False)
    plv_despiked_full_output = daily_plv_path(
        patient_id, EPOCH_FULL, despiked=True
    )

    outputs = (
        ll_output,
        plv_output,
        plv_despiked_output,
        plv_full_output,
        plv_despiked_full_output,
    )
    if all(path.is_file() for path in outputs) and not overwrite:
        logger.info(
            "Step 5d outputs already exist for patient %s; skipping", patient_id
        )
        return DailyFeatureResult(
            ll_output,
            plv_output,
            plv_despiked_output,
            plv_full_output,
            plv_despiked_full_output,
            written=False,
        )

    ll_feat_path = (
        get_linelength_dir(patient_id, ll_dur)
        / f"LL_FEAT.Pre_Trigger.{patient_id}.npz"
    )
    plv_path = patient_plv_path(patient_id, EPOCH_PRE_TRIGGER, despiked=False)
    plv_despiked_path = patient_plv_path(
        patient_id, EPOCH_PRE_TRIGGER, despiked=True
    )
    plv_full_path = patient_plv_path(patient_id, EPOCH_FULL, despiked=False)
    plv_despiked_full_path = patient_plv_path(
        patient_id, EPOCH_FULL, despiked=True
    )

    for path in (
        ll_feat_path,
        plv_path,
        plv_despiked_path,
        plv_full_path,
        plv_despiked_full_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Step 5d requires existing input file: {path}"
            )

    daily_ll = build_daily_ll_features(ll_feat_path)
    daily_plv = build_daily_plv_features(plv_path)
    daily_plv_despiked = build_daily_plv_features(plv_despiked_path)
    daily_plv_full = build_daily_plv_features(plv_full_path)
    daily_plv_despiked_full = build_daily_plv_features(plv_despiked_full_path)

    daily_ll.to_pickle(ll_output)
    daily_plv.to_pickle(plv_output)
    daily_plv_despiked.to_pickle(plv_despiked_output)
    daily_plv_full.to_pickle(plv_full_output)
    daily_plv_despiked_full.to_pickle(plv_despiked_full_output)
    logger.info("Completed Step 5d for patient %s", patient_id)
    return DailyFeatureResult(
        ll_output,
        plv_output,
        plv_despiked_output,
        plv_full_output,
        plv_despiked_full_output,
        written=True,
    )
