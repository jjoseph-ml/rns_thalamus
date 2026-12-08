"""Step 8: implant-relative slope association with seizure-reduction fraction."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from scipy import stats as sp_stats

from rns_net_reorg.config import DATA_ROOT, LL_DUR, PATIENTS_DIR
from rns_net_reorg.connectivity.aggregate import BANDS
from rns_net_reorg.connectivity.plv import pair_labels
from rns_net_reorg.io.npref import is_thalamic_localization, load_outcome_labels
from rns_net_reorg.io.reference_db import REFERENCE_DB
from rns_net_reorg.preproc.line_length import get_linelength_dir
from rns_net_reorg.preproc.stim_blank import StimDetectionError, excluded_filenames, stim_detect_meta_path


logger = logging.getLogger("rns_net_reorg")

SCHEMA_VERSION = 4
PRIMARY_HORIZON = 12
OUTCOME_COLUMNS = {
    6: "PctChangeInSeizureRate_6mo",
    12: "PctChangeInSeizureRate_12mo",
    18: "PctChangeInSeizureRate_18mo",
}
MONTHS = tuple(range(3, 19))
MIN_SLOPE_MONTH = 3
DAYS_PER_MONTH = 30
MONTAGE_POLICY = "majority_in_analysis_window"
MONTAGE_WINDOW_DAYS = int(max(OUTCOME_COLUMNS) * DAYS_PER_MONTH)
MIN_SLOPE_OBS = 10
MIN_SLOPE_SPAN_DAYS = 30
COND_NUMBER_MAX = 1e8
NEAR_ONE_EPS = 1e-12
N_PERMUTATIONS_DEFAULT = 999
MIN_N_PERMUTATIONS_RELEASE = 999
OUTCOME_TRANSFORM = "abs(clip(change_pct, -100, 0)) / 100"
OUTCOME_TRANSFORM_NOTE = (
    "Signed change is negative for improvement. Modeled seizure reduction is "
    "clipped to 0–100%; all worsening maps to 0, so worsening magnitude is not "
    "modeled. This is a descriptive in-sample association, not validated prediction."
)
FAMILY_NAME = "Binomial"
LL_ALIAS = "LL_mean"
LL_MEANING = "LL_CoVR"
ARTIFACT_FEATURES = "Prediction_Horizon_Features.pkl"
ARTIFACT_PREFLIGHT = "Prediction_Horizon_Preflight.pkl"
ARTIFACT_MODELS = "Binomial_Prediction_Horizon.pkl"
ARTIFACT_ATTRITION = "Prediction_Horizon_Attrition.json"
ARTIFACT_COMPLETE = "COMPLETE.json"
LATEST_NAME = "LATEST.json"
FIGURE_DIRNAME = "prediction_figures"

PLV_BAND_COLUMNS = tuple(BANDS.keys())
SLOPE_FEATURE_NAMES = tuple(
    ["Theta", "Alpha", "Beta", "Broadband", "Gamma", "LowG", "HighG", "LL_mean"]
)
SLOPE_COLUMNS = tuple(f"{name}_Slope" for name in SLOPE_FEATURE_NAMES)
DAILY_FEATURE_COLUMNS = tuple(list(PLV_BAND_COLUMNS) + [LL_ALIAS])
SOURCE_COLUMN_BY_SLOPE = {
    "Theta": "Theta (4-8Hz)",
    "Alpha": "Alpha (8-15Hz)",
    "Beta": "Beta (15-30Hz)",
    "Broadband": "Broadband (4-100Hz)",
    "Gamma": "Gamma (30-100Hz)",
    "LowG": "LowG (30-70Hz)",
    "HighG": "HighG (70-100Hz)",
    "LL_mean": LL_ALIAS,
}
PREDICTOR_SETS: Dict[str, Tuple[str, ...]] = {
    "IEA": ("LL_mean_Slope",),
    "IEA_Network": ("Theta_Slope", "Alpha_Slope", "Beta_Slope", "Gamma_Slope"),
}
MODEL_GROUP_ALL = "All"
MODEL_GROUPS = (MODEL_GROUP_ALL,)


class PredictionHorizonError(ValueError):
    """Raised when Step 8 hard validation or modeling gates fail."""


@dataclass
class PredictionHorizonResult:
    """Summary returned by the cohort Step 8 runner."""

    run_dir: Path
    latest_path: Path
    written: bool
    reused: bool
    n_patients: int
    n_eligible_primary_cells: int
    content_hash: str
    warnings: List[str] = field(default_factory=list)
    skipped_reason: Optional[str] = None


def prediction_root(data_root: Optional[Path] = None) -> Path:
    root = Path(data_root) if data_root is not None else Path(DATA_ROOT)
    return root / "rns_net_reorg" / "prediction"


def latest_manifest_path(data_root: Optional[Path] = None) -> Path:
    return prediction_root(data_root) / LATEST_NAME


def latest_run_dir(latest: Mapping[str, Any], data_root: Optional[Path] = None) -> Path:
    """Run folder named by a LATEST.json payload, under this data root's ``runs`` folder."""
    return prediction_root(data_root) / "runs" / str(latest["run_id"])


def plv_pretrigger_path(patient_id: str, patients_dir: Optional[Path] = None) -> Path:
    root = Path(patients_dir) if patients_dir is not None else Path(PATIENTS_DIR)
    return (
        root
        / str(patient_id)
        / "rns_net_reorg"
        / "connectivity"
        / f"PLV.Pre_Trigger.{patient_id}.npz"
    )


def ll_feat_path(
    patient_id: str,
    ll_dur: float = LL_DUR,
    patients_dir: Optional[Path] = None,
) -> Path:
    return get_linelength_dir(patient_id, ll_dur=ll_dur, patients_dir=patients_dir) / (
        f"LL_FEAT.Pre_Trigger.{patient_id}.npz"
    )


def stim_detect_path(patient_id: str, patients_dir: Optional[Path] = None) -> Path:
    root = Path(patients_dir) if patients_dir is not None else Path(PATIENTS_DIR)
    return (
        root
        / str(patient_id)
        / "rns_net_reorg"
        / "stim_detect"
        / f"Summary.Stim_Detect.{patient_id}.pkl"
    )


def stim_meta_path(patient_id: str, patients_dir: Optional[Path] = None) -> Path:
    root = Path(patients_dir) if patients_dir is not None else Path(PATIENTS_DIR)
    return stim_detect_meta_path(patient_id, patients_dir=root)


def min_nobs_for_predictors(n_predictors: int) -> int:
    p = int(n_predictors)
    return max(p + 5, 2 * p + 2)


def outcome_fraction(pct) -> float:
    """Map signed percent change to reduction fraction (worsening -> 0)."""
    value = pd.to_numeric(pct, errors="coerce")
    if not np.isfinite(value):
        return float("nan")
    return float(np.abs(np.clip(value, -100.0, 0.0)) / 100.0)


def sse_r2(observed: np.ndarray, predicted: np.ndarray) -> Tuple[float, float, float]:
    y = np.asarray(observed, dtype=float)
    yhat = np.asarray(predicted, dtype=float)
    if y.size == 0 or y.size != yhat.size:
        raise PredictionHorizonError("SSE R² requires aligned observed and predicted")
    sst = float(np.sum((y - y.mean()) ** 2))
    sse = float(np.sum((y - yhat) ** 2))
    if sst == 0 or not np.isfinite(sst):
        return sse, sst, float("nan")
    return sse, sst, float(1.0 - sse / sst)


def plus_one_p(n_extreme: int, n_perm: int) -> float:
    return float(int(n_extreme) + 1) / float(int(n_perm) + 1)


def two_sided_plus_one_p(true_value: float, null_values: np.ndarray) -> float:
    null = np.asarray(null_values, dtype=float)
    finite = null[np.isfinite(null)]
    if not np.isfinite(true_value) or finite.size == 0:
        return float("nan")
    n = int(finite.size)
    p_upper = plus_one_p(int(np.sum(finite >= true_value)), n)
    p_lower = plus_one_p(int(np.sum(finite <= true_value)), n)
    return float(min(1.0, 2.0 * min(p_upper, p_lower)))


def child_rng_seed(schema_version: int, seed: int, stratum: str, permutation_index: int) -> int:
    payload = f"{int(schema_version)}:{int(seed)}:{stratum}:{int(permutation_index)}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def hash_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonicalize_utc(values) -> pd.DatetimeIndex:
    """Parse timestamps to UTC-aware, failing closed on unparseable values."""
    series = pd.Series(values)
    parsed: List[pd.Timestamp] = []
    for raw in series.tolist():
        ts = pd.Timestamp(raw)
        if pd.isna(ts):
            parsed.append(pd.NaT)
            continue
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        parsed.append(ts)
    index = pd.DatetimeIndex(parsed, tz="UTC")
    return index


def implant_utc_midnight(implant) -> pd.Timestamp:
    if implant is None or pd.isna(pd.Timestamp(implant)):
        raise PredictionHorizonError("Implant date is missing")
    parsed = pd.Timestamp(implant)
    if parsed.tzinfo is not None:
        parsed = parsed.tz_convert("UTC")
    return pd.Timestamp(
        datetime(parsed.year, parsed.month, parsed.day), tz="UTC"
    )


def _unique_clip_keys(filenames: np.ndarray, timestamps: pd.DatetimeIndex) -> None:
    frame = pd.DataFrame({"clip_filename": filenames.astype(str), "clip_timestamp": timestamps})
    if frame["clip_timestamp"].isna().any():
        raise PredictionHorizonError("Clip timestamps include unparseable values")
    if frame.duplicated(["clip_filename", "clip_timestamp"]).any():
        raise PredictionHorizonError("Duplicate (clip_filename, clip_timestamp) keys")


def _broadcast_clip_labels(
    channel_label: np.ndarray,
    pair_label: np.ndarray,
    n_clips: int,
) -> Tuple[np.ndarray, np.ndarray]:
    channels = np.asarray(channel_label).astype(str)
    pairs = np.asarray(pair_label).astype(str)
    if channels.ndim == 1:
        channels = np.repeat(channels.reshape(1, -1), n_clips, axis=0)
    if pairs.ndim == 1:
        pairs = np.repeat(pairs.reshape(1, -1), n_clips, axis=0)
    if channels.ndim != 2 or pairs.ndim != 2:
        raise PredictionHorizonError("channel_label must be 4-wide and pair_label 6-wide")
    if channels.shape[0] != n_clips or pairs.shape[0] != n_clips:
        raise PredictionHorizonError("channel_label and pair_label clip axes differ")
    if channels.shape[1] != 4 or pairs.shape[1] != 6:
        raise PredictionHorizonError("channel_label must be 4-wide and pair_label 6-wide")
    return channels, pairs


def _validate_pair_channel_labels(channel_label: np.ndarray, pair_label: np.ndarray) -> None:
    channels = np.asarray(channel_label).astype(str)
    pairs = np.asarray(pair_label).astype(str)
    n_clips = channels.shape[0] if channels.ndim == 2 else (pairs.shape[0] if pairs.ndim == 2 else 1)
    channels, pairs = _broadcast_clip_labels(channels, pairs, n_clips)
    for row_i in range(channels.shape[0]):
        expected = pair_labels(channels[row_i]).astype(str)
        if pairs[row_i].tolist() != expected.tolist():
            raise PredictionHorizonError(
                "pair_label does not match upper-triangle labels from channel_label"
            )
        derived_pairs = [
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (2, 3),
        ]
        if derived_pairs[0] != (0, 1) or derived_pairs[5] != (2, 3):
            raise PredictionHorizonError("Intra pair positions 0 and 5 are not (0,1) and (2,3)")


def _montage_key(channel_row: np.ndarray, pair_row: np.ndarray) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    return (
        tuple(np.asarray(channel_row).astype(str).tolist()),
        tuple(np.asarray(pair_row).astype(str).tolist()),
    )


def _subset_plv_payload(payload: Dict[str, Any], keep: np.ndarray) -> Dict[str, Any]:
    keep = np.asarray(keep, dtype=bool)
    out = dict(payload)
    out["signal"] = np.asarray(payload["signal"])[keep]
    out["clip_filename"] = np.asarray(payload["clip_filename"])[keep]
    out["clip_timestamp"] = pd.DatetimeIndex(payload["clip_timestamp"])[keep]
    for key in ("channel_label", "pair_label"):
        values = payload.get(key)
        if values is not None and np.asarray(values).ndim == 2:
            out[key] = np.asarray(values)[keep]
    return out


def keep_majority_montage(
    payload: Dict[str, Any],
    implant,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Keep the majority montage inside the Step 8 analysis window."""
    timestamps = pd.DatetimeIndex(payload["clip_timestamp"])
    implant_ts = implant_utc_midnight(implant)
    elapsed = np.asarray(
        (timestamps - implant_ts) / pd.Timedelta(days=1),
        dtype=float,
    )
    in_window = (elapsed >= 0) & (elapsed < float(MONTAGE_WINDOW_DAYS))
    if not bool(np.any(in_window)):
        raise PredictionHorizonError(
            f"No clips in the Step 8 analysis window (0–{MONTAGE_WINDOW_DAYS} days)"
        )
    n_clips = int(len(timestamps))
    channels, pairs = _broadcast_clip_labels(
        payload["channel_label"], payload["pair_label"], n_clips
    )
    keys = [_montage_key(channels[i], pairs[i]) for i in range(n_clips)]
    counts: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], int] = {}
    for i, flag in enumerate(in_window):
        if not flag:
            continue
        key = keys[i]
        counts[key] = counts.get(key, 0) + 1
    spans: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], float] = {}
    for key in counts:
        ts = timestamps[
            [i for i, (item, flag) in enumerate(zip(keys, in_window)) if flag and item == key]
        ]
        spans[key] = float((ts.max() - ts.min()) / pd.Timedelta(days=1)) if len(ts) else 0.0
    winner = sorted(counts, key=lambda key: (-counts[key], -spans[key], key))[0]
    keep = np.array(
        [bool(flag) and item == winner for item, flag in zip(keys, in_window)],
        dtype=bool,
    )
    if not bool(np.any(keep)):
        raise PredictionHorizonError("No clips remain after majority-montage selection")
    n_dropped_in_window = int(int(np.sum(in_window)) - counts[winner])
    out = _subset_plv_payload(payload, keep)
    out["channel_label"] = channels[keep]
    out["pair_label"] = pairs[keep]
    info = {
        "montage_policy": MONTAGE_POLICY,
        "montage_window_days": int(MONTAGE_WINDOW_DAYS),
        "n_montages_in_window": int(len(counts)),
        "n_montage_dropped": int((~keep).sum()),
        "n_montage_dropped_in_window": n_dropped_in_window,
        "majority_channel_label": list(winner[0]),
        "majority_n_in_window": int(counts[winner]),
    }
    return out, info


def load_stim_filenames(patient_id: str, patients_dir: Optional[Path] = None) -> pd.Index:
    root = Path(patients_dir) if patients_dir is not None else Path(PATIENTS_DIR)
    try:
        return excluded_filenames(patient_id, patients_dir=root)
    except StimDetectionError as exc:
        raise PredictionHorizonError(f"Stim-detect output unusable: {exc}") from exc


def load_plv_pretrigger(patient_id: str, patients_dir: Optional[Path] = None) -> Dict[str, np.ndarray]:
    path = plv_pretrigger_path(patient_id, patients_dir=patients_dir)
    if not path.is_file():
        raise PredictionHorizonError(f"PLV Pre_Trigger NPZ not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as npz:
            payload = {key: npz[key] for key in npz.files}
    except Exception as exc:
        raise PredictionHorizonError(f"PLV NPZ is unreadable: {path}") from exc
    signal = np.asarray(payload["signal"], dtype=float)
    freqs = np.asarray(payload["freqs"], dtype=float)
    filenames = np.asarray(payload["clip_filename"]).astype(str)
    timestamps = canonicalize_utc(payload["clip_timestamp"])
    if signal.ndim != 3 or signal.shape[1:] != (25, 6):
        raise PredictionHorizonError(f"PLV signal must have shape [clip, 25, 6]: {path}")
    if freqs.shape != (25,):
        raise PredictionHorizonError(f"PLV freqs must have shape [25]: {path}")
    if signal.shape[0] != len(filenames) or signal.shape[0] != len(timestamps):
        raise PredictionHorizonError(f"PLV clip metadata is misaligned: {path}")
    _unique_clip_keys(filenames, timestamps)
    if "channel_label" not in payload or "pair_label" not in payload:
        raise PredictionHorizonError(f"PLV NPZ missing channel_label/pair_label: {path}")
    _validate_pair_channel_labels(payload["channel_label"], payload["pair_label"])
    channels, pairs = _broadcast_clip_labels(
        payload["channel_label"], payload["pair_label"], len(filenames)
    )
    return {
        "signal": signal,
        "freqs": freqs,
        "clip_filename": filenames,
        "clip_timestamp": timestamps,
        "channel_label": channels,
        "pair_label": pairs,
        "path": str(path),
    }


def load_ll_pretrigger(
    patient_id: str,
    ll_dur: float = LL_DUR,
    patients_dir: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    path = ll_feat_path(patient_id, ll_dur=ll_dur, patients_dir=patients_dir)
    if not path.is_file():
        raise PredictionHorizonError(f"LL_FEAT Pre_Trigger NPZ not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as npz:
            payload = {key: npz[key] for key in npz.files}
    except Exception as exc:
        raise PredictionHorizonError(f"LL_FEAT NPZ is unreadable: {path}") from exc
    signal = np.asarray(payload["signal"], dtype=float)
    filenames = np.asarray(payload["clip_filename"]).astype(str)
    timestamps = canonicalize_utc(payload["clip_timestamp"])
    if signal.ndim != 3 or signal.shape[1] < 2 or signal.shape[2] != 4:
        raise PredictionHorizonError(
            f"LL_FEAT signal must have shape [clip, >=2, 4]: {path}"
        )
    if signal.shape[0] != len(filenames) or signal.shape[0] != len(timestamps):
        raise PredictionHorizonError(f"LL_FEAT clip metadata is misaligned: {path}")
    if "feature_name" not in payload:
        raise PredictionHorizonError(f"LL_FEAT missing feature_name: {path}")
    names = np.asarray(payload["feature_name"]).astype(str)
    if names[:2].tolist() != ["ll_mean", "ll_variance"]:
        raise PredictionHorizonError(
            f"LL_FEAT feature_name[0:2] must be ll_mean, ll_variance: {path}"
        )
    _unique_clip_keys(filenames, timestamps)
    return {
        "signal": signal,
        "clip_filename": filenames,
        "clip_timestamp": timestamps,
        "feature_name": names,
        "path": str(path),
    }


def plv_intra_band_frame(signal: np.ndarray, freqs: np.ndarray) -> pd.DataFrame:
    """Clip-level intra-PLV band maxima; Global/Inter are discarded."""
    signal = np.asarray(signal, dtype=float)
    freqs = np.asarray(freqs, dtype=float)
    if signal.ndim != 3 or signal.shape[-1] != 6:
        raise PredictionHorizonError("PLV signal must have six pair columns")
    x_intra = np.nanmedian(signal[:, :, [0, -1]], axis=-1)
    columns: Dict[str, np.ndarray] = {}
    for band_name, (lo, hi) in BANDS.items():
        band_ix = np.flatnonzero((freqs >= lo) & (freqs < hi))
        if band_ix.size == 0:
            raise PredictionHorizonError(f"No PLV frequencies fall in {band_name}")
        columns[band_name] = np.nanmax(x_intra[:, band_ix], axis=1)
    return pd.DataFrame(columns)


def apply_arctanh_plv(frame: pd.DataFrame, columns: Sequence[str]) -> Tuple[pd.DataFrame, int]:
    out = frame.copy()
    near_one = 0
    for column in columns:
        values = np.asarray(out[column], dtype=float)
        finite = np.isfinite(values)
        if np.isinf(values).any():
            raise PredictionHorizonError(f"PLV column {column} contains Inf")
        if np.any(finite & ((values < 0.0) | (values > 1.0))):
            raise PredictionHorizonError(
                f"PLV column {column} has values outside [0, 1]"
            )
        if np.any(finite & (values == 1.0)):
            raise PredictionHorizonError(
                f"PLV column {column} contains exact 1 (singular arctanh)"
            )
        near = finite & (values >= (1.0 - NEAR_ONE_EPS)) & (values < 1.0)
        near_one += int(near.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            out[column] = np.arctanh(values)
    return out, near_one


def ll_mean_from_signal(signal: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=float)
    means = signal[:, 0, :]
    variances = signal[:, 1, :]
    finite_mean = np.isfinite(means)
    finite_var = np.isfinite(variances)
    if np.any(finite_mean & (means <= 0)):
        raise PredictionHorizonError("LL means must be > 0")
    if np.any(finite_var & (variances < 0)):
        raise PredictionHorizonError("LL variances must be >= 0")
    if not np.any(finite_mean & finite_var, axis=1).all():
        raise PredictionHorizonError("Each LL clip needs at least one finite channel")
    with np.errstate(invalid="ignore", divide="ignore"):
        covr = np.sqrt(variances) / means
    covr_max = np.nanmax(covr, axis=1)
    if not np.isfinite(covr_max).all():
        raise PredictionHorizonError("LL CoVR channelwise maximum is not finite")
    return covr_max


def drop_nan_plv_clips(payload: Dict[str, Any]) -> Dict[str, Any]:
    signal = np.asarray(payload["signal"], dtype=float)
    keep = ~np.any(~np.isfinite(signal), axis=(1, 2))
    out = dict(payload)
    out["signal"] = signal[keep]
    out["clip_filename"] = np.asarray(payload["clip_filename"])[keep]
    out["clip_timestamp"] = pd.DatetimeIndex(payload["clip_timestamp"])[keep]
    if np.asarray(payload["channel_label"]).ndim == 2:
        out["channel_label"] = np.asarray(payload["channel_label"])[keep]
    if np.asarray(payload["pair_label"]).ndim == 2:
        out["pair_label"] = np.asarray(payload["pair_label"])[keep]
    out["n_nan_dropped"] = int((~keep).sum())
    return out


def drop_stim_clips(payload: Dict[str, Any], blanked: pd.Index) -> Dict[str, Any]:
    filenames = np.asarray(payload["clip_filename"]).astype(str)
    keep = ~pd.Index(filenames).isin(blanked)
    out = dict(payload)
    out["signal"] = np.asarray(payload["signal"])[keep]
    out["clip_filename"] = filenames[keep]
    out["clip_timestamp"] = pd.DatetimeIndex(payload["clip_timestamp"])[keep]
    for key in ("channel_label", "pair_label"):
        values = payload.get(key)
        if values is not None and np.asarray(values).ndim == 2:
            out[key] = np.asarray(values)[keep]
    out["n_stim_dropped"] = int((~keep).sum())
    return out


def merge_plv_ll(
    plv: pd.DataFrame,
    ll: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    left = plv.copy()
    right = ll.copy()
    left["clip_filename"] = left["clip_filename"].astype(str)
    right["clip_filename"] = right["clip_filename"].astype(str)
    ts_merge = pd.merge(
        left[["clip_filename", "clip_timestamp"]],
        right[["clip_filename", "clip_timestamp"]],
        on="clip_timestamp",
        how="inner",
        suffixes=("_plv", "_ll"),
    )
    mismatch = ts_merge[ts_merge["clip_filename_plv"] != ts_merge["clip_filename_ll"]]
    if not mismatch.empty:
        raise PredictionHorizonError(
            "Timestamp match with different filenames between PLV and LL"
        )
    merged = pd.merge(
        left,
        right,
        on=["clip_filename", "clip_timestamp"],
        how="inner",
        validate="one_to_one",
    )
    plv_keys = set(zip(left["clip_filename"], left["clip_timestamp"]))
    ll_keys = set(zip(right["clip_filename"], right["clip_timestamp"]))
    counts = {
        "n_plv_unmatched": int(len(plv_keys - ll_keys)),
        "n_ll_unmatched": int(len(ll_keys - plv_keys)),
        "n_merged": int(len(merged)),
    }
    if merged.empty:
        raise PredictionHorizonError("PLV and LL inner-merge is empty")
    return merged, counts


def build_daily_frame(
    clip_frame: pd.DataFrame,
    implant,
    feature_columns: Sequence[str] = DAILY_FEATURE_COLUMNS,
) -> pd.DataFrame:
    work = clip_frame.copy()
    work["clip_timestamp"] = canonicalize_utc(work["clip_timestamp"])
    implant_ts = implant_utc_midnight(implant)
    work = work.loc[work["clip_timestamp"] >= implant_ts]
    if work.empty:
        raise PredictionHorizonError("No clips on or after implant date")
    work = work.set_index(work["clip_timestamp"] - implant_ts)
    work.index.name = "time_since_implant"
    features = work.loc[:, list(feature_columns)]
    zero_row = features.iloc[[0]].copy()
    zero_row.loc[:, :] = np.nan
    zero_row.index = pd.TimedeltaIndex([pd.Timedelta(0)], name="time_since_implant")
    stacked = pd.concat([zero_row, features]).sort_index()
    daily = stacked.resample("1D").mean()
    daily.index.name = "time_since_implant"
    return daily


def compute_feature_slope(elapsed_days: np.ndarray, values: np.ndarray) -> Dict[str, Any]:
    time = np.asarray(elapsed_days, dtype=float)
    feature = np.asarray(values, dtype=float)
    finite = np.isfinite(time) & np.isfinite(feature)
    time = time[finite]
    feature = feature[finite]
    n_days = int(len(np.unique(time)))
    span = float(time.max() - time.min()) if time.size else float("nan")
    result = {
        "slope": float("nan"),
        "n_days": n_days,
        "span_days": span if np.isfinite(span) else float("nan"),
        "status": "ok",
    }
    if n_days < MIN_SLOPE_OBS:
        result["status"] = "insufficient_obs"
        return result
    if not np.isfinite(span) or span < MIN_SLOPE_SPAN_DAYS:
        result["status"] = "insufficient_span"
        return result
    if not np.isfinite(np.nanstd(feature)) or np.nanstd(feature) <= 1e-12:
        result["status"] = "zero_feature_variance"
        return result
    if not np.isfinite(np.nanstd(time)) or np.nanstd(time) <= 1e-12:
        result["status"] = "zero_time_variance"
        return result
    scored = sp_stats.zscore(feature, nan_policy="raise")
    result["slope"] = float(sp_stats.linregress(time, scored)[0])
    return result


def compute_horizon_slopes(
    daily: pd.DataFrame,
    patient_id: str,
    responder_type: Any,
    pct: float,
    months: Sequence[int] = MONTHS,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    elapsed = daily.index / pd.Timedelta(days=1)
    elapsed = np.asarray(elapsed, dtype=float)
    fraction = outcome_fraction(pct)
    for month in months:
        row: Dict[str, Any] = {
            "Patient_ID": str(patient_id),
            "Months_Elapsed": int(month),
            "Model_Group": MODEL_GROUP_ALL,
            "Responder_Type": responder_type,
            "Raw_Pct_Change": float(pct) if np.isfinite(pct) else float("nan"),
            "Outcome_Fraction": fraction,
        }
        cutoff = float(int(month) * DAYS_PER_MONTH)
        in_window = (elapsed >= 0) & (elapsed < cutoff)
        window = daily.loc[in_window]
        window_elapsed = elapsed[in_window]
        for short_name in SLOPE_FEATURE_NAMES:
            source = SOURCE_COLUMN_BY_SLOPE[short_name]
            if int(month) < MIN_SLOPE_MONTH:
                row[f"{short_name}_Slope"] = np.nan
                row[f"{short_name}_N_Days"] = 0
                row[f"{short_name}_Span_Days"] = np.nan
                row[f"{short_name}_Status"] = "month_lt_3"
                continue
            series = pd.to_numeric(window[source], errors="coerce")
            keep = np.isfinite(series.to_numpy(dtype=float))
            computed = compute_feature_slope(window_elapsed[keep], series.to_numpy()[keep])
            row[f"{short_name}_Slope"] = computed["slope"]
            row[f"{short_name}_N_Days"] = computed["n_days"]
            row[f"{short_name}_Span_Days"] = computed["span_days"]
            row[f"{short_name}_Status"] = computed["status"]
        rows.append(row)
    return pd.DataFrame.from_records(rows)


def audit_cohort_labels(
    labels: pd.DataFrame,
    patient_ids: Sequence[str],
    allow_non_thalamic: bool = False,
) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
    required = ["Patient ID", "Date_First_Implant", *OUTCOME_COLUMNS.values()]
    if not allow_non_thalamic:
        required.append("Localization")
    missing = [column for column in required if column not in labels.columns]
    if missing:
        raise PredictionHorizonError(f"NP_Reference table is missing columns: {missing}")
    work = labels.copy()
    work["Patient ID"] = work["Patient ID"].astype(str).str.strip()
    if work["Patient ID"].duplicated().any():
        dupes = work.loc[work["Patient ID"].duplicated(), "Patient ID"].tolist()
        raise PredictionHorizonError(f"Duplicate Patient ID rows: {dupes}")
    warnings: List[str] = []
    audit_rows: List[Dict[str, Any]] = []
    selected = [str(pid).strip() for pid in patient_ids]
    for patient_id in selected:
        match = work[work["Patient ID"] == patient_id]
        if match.empty:
            warnings.append(f"{patient_id}: missing from the NP_Reference table")
            continue
        row = match.iloc[0]
        if not allow_non_thalamic and not is_thalamic_localization(row.get("Localization")):
            continue
        implant = pd.to_datetime(row.get("Date_First_Implant"), errors="coerce")
        if pd.isna(implant):
            warnings.append(f"{patient_id}: unparseable Date_First_Implant")
            continue
        for outcome_month, column in OUTCOME_COLUMNS.items():
            pct = pd.to_numeric(row.get(column), errors="coerce")
            if not np.isfinite(pct):
                warnings.append(f"{patient_id}: non-finite {column}")
            audit_rows.append(
                {
                    "Patient_ID": patient_id,
                    "Model_Group": MODEL_GROUP_ALL,
                    "Responder_Type": row.get("Responder_Type"),
                    "Date_First_Implant": implant.date().isoformat(),
                    "Outcome_Month": outcome_month,
                    "Outcome_Column": column,
                    "Raw_Pct_Change": float(pct) if np.isfinite(pct) else np.nan,
                    "Outcome_Fraction": outcome_fraction(pct),
                    "Outcome_Clipped": bool(np.isfinite(pct) and (pct < -100 or pct > 0)),
                    "Worsening_Collapsed": bool(np.isfinite(pct) and pct > 0),
                }
            )
    if not audit_rows:
        raise PredictionHorizonError("No eligible patients after label audit")
    frame = pd.DataFrame.from_records(audit_rows)
    provenance = {
        "source": "np_reference (state.sqlite3)",
        "stratification": "pooled_cohort",
        "model_groups": list(MODEL_GROUPS),
        "pi_decision": (
            "Do not stratify by N_Vs_MT; one pooled model is enough. "
            "Do not infer N/M from Localization."
        ),
        "outcome_transform": OUTCOME_TRANSFORM,
        "outcome_columns": OUTCOME_COLUMNS,
        "feature_windows": {month: list(range(MIN_SLOPE_MONTH, month + 1)) for month in OUTCOME_COLUMNS},
        "target_semantics": "implant-relative clinical outcome; no nominal post-outcome recording windows",
        "clinical_derivation_verified": False,
    }
    return frame, warnings, provenance


def build_patient_clip_features(
    patient_id: str,
    implant,
    ll_dur: float = LL_DUR,
    patients_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    plv_payload = load_plv_pretrigger(patient_id, patients_dir=patients_dir)
    ll_payload = load_ll_pretrigger(patient_id, ll_dur=ll_dur, patients_dir=patients_dir)
    blanked = load_stim_filenames(patient_id, patients_dir=patients_dir)
    plv_payload = drop_nan_plv_clips(plv_payload)
    plv_payload = drop_stim_clips(plv_payload, blanked)
    ll_payload = drop_stim_clips(ll_payload, blanked)
    if len(plv_payload["clip_filename"]) == 0 or len(ll_payload["clip_filename"]) == 0:
        raise PredictionHorizonError(f"All clips excluded for patient {patient_id}")
    plv_payload, montage_info = keep_majority_montage(plv_payload, implant)
    if montage_info["n_montage_dropped_in_window"]:
        logger.warning(
            "Patient %s: dropped %s analysis-window clips from minority montage(s); kept %s",
            patient_id,
            montage_info["n_montage_dropped_in_window"],
            montage_info["majority_channel_label"],
        )
    bands = plv_intra_band_frame(plv_payload["signal"], plv_payload["freqs"])
    bands, near_one = apply_arctanh_plv(bands, list(PLV_BAND_COLUMNS))
    bands["clip_filename"] = plv_payload["clip_filename"]
    bands["clip_timestamp"] = plv_payload["clip_timestamp"]
    ll_frame = pd.DataFrame(
        {
            LL_ALIAS: ll_mean_from_signal(ll_payload["signal"]),
            "clip_filename": ll_payload["clip_filename"],
            "clip_timestamp": ll_payload["clip_timestamp"],
        }
    )
    merged, merge_counts = merge_plv_ll(bands, ll_frame)
    daily = build_daily_frame(merged, implant)
    info = {
        "n_nan_plv_dropped": int(plv_payload.get("n_nan_dropped", 0)),
        "n_stim_plv_dropped": int(plv_payload.get("n_stim_dropped", 0)),
        "n_stim_ll_dropped": int(ll_payload.get("n_stim_dropped", 0)),
        "n_near_one_plv": int(near_one),
        **montage_info,
        **merge_counts,
        "n_daily_rows": int(len(daily)),
        "plv_path": plv_payload["path"],
        "ll_path": ll_payload["path"],
        "stim_path": str(stim_detect_path(patient_id, patients_dir=patients_dir)),
        "stim_meta_path": str(stim_meta_path(patient_id, patients_dir=patients_dir)),
    }
    if near_one:
        logger.warning("Patient %s has %s PLV values within 1e-12 of 1", patient_id, near_one)
    return daily, info


def preflight_table(
    features: pd.DataFrame,
    months: Sequence[int] = MONTHS,
    outcome_month: int = PRIMARY_HORIZON,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for stratum in MODEL_GROUPS:
        for pred_name, predictors in PREDICTOR_SETS.items():
            for month in months:
                subset = features[
                    (features["Model_Group"] == stratum)
                    & (features["Months_Elapsed"] == int(month))
                ].copy()
                candidate_ids = sorted(subset["Patient_ID"].astype(str).unique().tolist())
                needed = list(predictors) + ["Outcome_Fraction"]
                complete = subset.dropna(subset=needed).copy()
                complete_ids = sorted(complete["Patient_ID"].astype(str).unique().tolist())
                nobs = int(len(complete))
                n_predictors = int(len(predictors))
                status = "eligible"
                rank = 0
                cond = float("nan")
                outcome_var = float("nan")
                reasons: List[str] = []
                if nobs == 0:
                    status = "no_complete_cases"
                    reasons.append("no_complete_cases")
                else:
                    design = complete.loc[:, list(predictors)].to_numpy(dtype=float)
                    outcome = complete["Outcome_Fraction"].to_numpy(dtype=float)
                    outcome_var = float(np.nanvar(outcome))
                    if not np.isfinite(design).all():
                        status = "non_finite_design"
                        reasons.append("non_finite_design")
                    else:
                        rank = int(np.linalg.matrix_rank(design))
                        singular = np.linalg.svd(design, compute_uv=False)
                        if singular.size == 0 or not np.isfinite(singular).all():
                            cond = float("inf")
                        elif float(singular.min()) == 0:
                            cond = float("inf")
                        else:
                            cond = float(singular.max() / singular.min())
                    if nobs < min_nobs_for_predictors(n_predictors):
                        status = "insufficient_nobs"
                        reasons.append("insufficient_nobs")
                    if rank < n_predictors:
                        status = "rank_deficient"
                        reasons.append("rank_deficient")
                    if not np.isfinite(cond) or cond > COND_NUMBER_MAX:
                        status = "high_condition_number"
                        reasons.append("high_condition_number")
                    if not np.isfinite(outcome_var) or outcome_var == 0:
                        status = "constant_outcome"
                        reasons.append("constant_outcome")
                    if reasons:
                        # Prefer the first applied gate in a stable order.
                        priority = [
                            "no_complete_cases",
                            "non_finite_design",
                            "insufficient_nobs",
                            "rank_deficient",
                            "high_condition_number",
                            "constant_outcome",
                        ]
                        status = next(item for item in priority if item in reasons)
                    else:
                        status = "eligible"
                rows.append(
                    {
                        "Model_Group": stratum,
                        "predictor_set": pred_name,
                        "Months_Elapsed": int(month),
                        "candidate_patient_ids": candidate_ids,
                        "complete_patient_ids": complete_ids,
                        "n_candidate": int(len(candidate_ids)),
                        "nobs": nobs,
                        "n_predictors": n_predictors,
                        "design_rank": rank,
                        "condition_number": cond,
                        "outcome_variance": outcome_var,
                        "exclusion_reasons": reasons,
                        "status": status,
                        "is_primary_horizon": outcome_month == PRIMARY_HORIZON and int(month) == PRIMARY_HORIZON,
                    }
                )
    return pd.DataFrame.from_records(rows, columns=[
        "Model_Group", "predictor_set", "Months_Elapsed", "candidate_patient_ids",
        "complete_patient_ids", "n_candidate", "nobs", "n_predictors", "design_rank",
        "condition_number", "outcome_variance", "exclusion_reasons", "status", "is_primary_horizon",
    ])


def fit_binomial_glm(frame: pd.DataFrame, predictors: Sequence[str]) -> Dict[str, Any]:
    work = frame.copy()
    formula = "Outcome_Fraction ~ 0 + " + "+".join(predictors)
    try:
        result = smf.glm(
            formula=formula,
            data=work,
            family=sm.families.Binomial(),
        ).fit(disp=False)
    except Exception as exc:
        return {
            "status": "fit_exception",
            "converged": False,
            "error": str(exc),
            "formula": formula,
        }
    params = result.params
    predicted = np.asarray(result.predict(work), dtype=float)
    observed = np.asarray(work["Outcome_Fraction"], dtype=float)
    if not bool(getattr(result, "converged", True)):
        return {"status": "non_converged", "converged": False, "formula": formula}
    if not np.isfinite(np.asarray(params, dtype=float)).all():
        return {"status": "non_finite_params", "converged": True, "formula": formula}
    if not np.isfinite(predicted).all():
        return {"status": "non_finite_predictions", "converged": True, "formula": formula}
    if np.any((predicted < 0.0) | (predicted > 1.0)):
        return {"status": "predictions_out_of_range", "converged": True, "formula": formula}
    sse, sst, r2 = sse_r2(observed, predicted)
    if (
        not np.isfinite(sst)
        or sst <= 1e-18
        or np.unique(np.round(observed, 12)).size == 1
    ):
        return {
            "status": "zero_sst",
            "converged": True,
            "formula": formula,
            "sse": sse,
            "sst": sst,
        }
    coefs = {str(name): float(params[name]) for name in params.index}
    return {
        "status": "fitted",
        "converged": True,
        "formula": formula,
        "nobs": int(result.nobs),
        "coefficients": coefs,
        "predicted": predicted,
        "observed": observed,
        "patient_ids": work["Patient_ID"].astype(str).to_numpy(),
        "sse": sse,
        "sst": sst,
        "r2": r2,
    }


def permute_stratum_outcomes(
    features: pd.DataFrame,
    stratum: str,
    permutation_index: int,
    seed: int,
) -> Dict[str, float]:
    subset = features[features["Model_Group"] == stratum]
    one = subset.drop_duplicates("Patient_ID")[["Patient_ID", "Outcome_Fraction"]]
    one = one.sort_values("Patient_ID")
    ids = one["Patient_ID"].astype(str).to_numpy()
    values = one["Outcome_Fraction"].to_numpy(dtype=float, copy=True)
    rng = np.random.default_rng(
        child_rng_seed(SCHEMA_VERSION, seed, stratum, permutation_index)
    )
    shuffled = rng.permutation(values)
    return {str(pid): float(val) for pid, val in zip(ids, shuffled)}


def _eligible_preflight_rows(preflight: pd.DataFrame) -> pd.DataFrame:
    return preflight[preflight["status"] == "eligible"].copy()


def _apply_outcome_map(frame: pd.DataFrame, mapping: Mapping[str, float]) -> pd.DataFrame:
    out = frame.copy()
    out["Outcome_Fraction"] = out["Patient_ID"].astype(str).map(mapping)
    return out


def _cell_complete(features: pd.DataFrame, stratum: str, month: int, predictors: Sequence[str]) -> pd.DataFrame:
    subset = features[
        (features["Model_Group"] == stratum) & (features["Months_Elapsed"] == int(month))
    ].copy()
    return subset.dropna(subset=list(predictors) + ["Outcome_Fraction"])


def fit_true_and_null_models(
    features: pd.DataFrame,
    preflight: pd.DataFrame,
    seed: int,
    n_permutations: int,
) -> Dict[str, pd.DataFrame]:
    eligible = _eligible_preflight_rows(preflight)
    performance_rows: List[Dict[str, Any]] = []
    coefficient_rows: List[Dict[str, Any]] = []
    prediction_rows: List[Dict[str, Any]] = []
    null_performance_rows: List[Dict[str, Any]] = []
    null_coefficient_rows: List[Dict[str, Any]] = []
    true_fits: Dict[Tuple[str, str, int], Dict[str, Any]] = {}

    for _, cell in eligible.iterrows():
        stratum = str(cell["Model_Group"])
        pred_name = str(cell["predictor_set"])
        month = int(cell["Months_Elapsed"])
        predictors = PREDICTOR_SETS[pred_name]
        complete = _cell_complete(features, stratum, month, predictors)
        fitted = fit_binomial_glm(complete, predictors)
        key = (stratum, pred_name, month)
        true_fits[key] = fitted
        status = str(fitted.get("status", "fit_exception"))
        perf = {
            "Model_Group": stratum,
            "predictor_set": pred_name,
            "Months_Elapsed": month,
            "nobs": fitted.get("nobs", int(len(complete))),
            "sse": fitted.get("sse", np.nan),
            "sst": fitted.get("sst", np.nan),
            "r2_true": fitted.get("r2", np.nan),
            "converged": bool(fitted.get("converged", False)),
            "status": status,
            "formula": fitted.get("formula"),
            "is_primary_horizon": bool(cell["is_primary_horizon"]),
        }
        performance_rows.append(perf)
        if status == "fitted":
            for patient_id, observed, predicted in zip(
                fitted["patient_ids"], fitted["observed"], fitted["predicted"]
            ):
                prediction_rows.append(
                    {
                        "Patient_ID": str(patient_id),
                        "Model_Group": stratum,
                        "predictor_set": pred_name,
                        "Months_Elapsed": month,
                        "observed": float(observed),
                        "predicted": float(predicted),
                    }
                )
            for name, beta in fitted["coefficients"].items():
                coefficient_rows.append(
                    {
                        "Model_Group": stratum,
                        "predictor_set": pred_name,
                        "Months_Elapsed": month,
                        "parameter": name,
                        "beta_true": float(beta),
                    }
                )

    mappings: Dict[Tuple[str, int], Dict[str, float]] = {}
    for stratum in MODEL_GROUPS:
        for perm_i in range(1, int(n_permutations) + 1):
            mappings[(stratum, perm_i)] = permute_stratum_outcomes(
                features, stratum, perm_i, seed
            )

    for _, cell in eligible.iterrows():
        stratum = str(cell["Model_Group"])
        pred_name = str(cell["predictor_set"])
        month = int(cell["Months_Elapsed"])
        predictors = PREDICTOR_SETS[pred_name]
        complete = _cell_complete(features, stratum, month, predictors)
        key = (stratum, pred_name, month)
        if true_fits[key].get("status") != "fitted":
            continue
        for perm_i in range(1, int(n_permutations) + 1):
            mapped = _apply_outcome_map(complete, mappings[(stratum, perm_i)])
            fitted = fit_binomial_glm(mapped, predictors)
            null_performance_rows.append(
                {
                    "Model_Group": stratum,
                    "predictor_set": pred_name,
                    "Months_Elapsed": month,
                    "permutation_index": perm_i,
                    "r2": fitted.get("r2", np.nan),
                    "status": fitted.get("status"),
                }
            )
            if fitted.get("status") == "fitted":
                for name, beta in fitted["coefficients"].items():
                    null_coefficient_rows.append(
                        {
                            "Model_Group": stratum,
                            "predictor_set": pred_name,
                            "Months_Elapsed": month,
                            "permutation_index": perm_i,
                            "parameter": name,
                            "beta": float(beta),
                        }
                    )

    performance = pd.DataFrame.from_records(performance_rows, columns=[
        "Model_Group", "predictor_set", "Months_Elapsed", "nobs", "sse", "sst",
        "r2_true", "converged", "status", "formula", "is_primary_horizon",
    ])
    coefficients = pd.DataFrame.from_records(coefficient_rows, columns=[
        "Model_Group", "predictor_set", "Months_Elapsed", "parameter", "beta_true",
    ])
    predictions = pd.DataFrame.from_records(prediction_rows, columns=[
        "Patient_ID", "Model_Group", "predictor_set", "Months_Elapsed", "observed", "predicted",
    ])
    null_performance = pd.DataFrame.from_records(null_performance_rows, columns=[
        "Model_Group", "predictor_set", "Months_Elapsed", "permutation_index", "r2", "status",
    ])
    null_coefficients = pd.DataFrame.from_records(null_coefficient_rows, columns=[
        "Model_Group", "predictor_set", "Months_Elapsed", "permutation_index", "parameter", "beta",
    ])
    performance = _attach_r2_inference(performance, null_performance, n_permutations)
    coefficients = _attach_coefficient_inference(
        coefficients, null_coefficients, n_permutations
    )
    return {
        "performance": performance,
        "coefficients": coefficients,
        "predictions": predictions,
        "null_performance": null_performance,
        "null_coefficients": null_coefficients,
    }


def _attach_r2_inference(
    performance: pd.DataFrame,
    null_performance: pd.DataFrame,
    n_permutations: int,
) -> pd.DataFrame:
    if performance.empty:
        return performance
    out = performance.copy()
    out["r2_null_mean"] = np.nan
    out["r2_null_std"] = np.nan
    out["p_r2_cell"] = np.nan
    out["p_r2_fwer"] = np.nan
    for idx, row in out.iterrows():
        mask = (
            (null_performance["Model_Group"] == row["Model_Group"])
            & (null_performance["predictor_set"] == row["predictor_set"])
            & (null_performance["Months_Elapsed"] == row["Months_Elapsed"])
        )
        null_r2 = null_performance.loc[mask, "r2"].to_numpy(dtype=float)
        finite = null_r2[np.isfinite(null_r2)]
        if finite.size:
            out.at[idx, "r2_null_mean"] = float(np.mean(finite))
            out.at[idx, "r2_null_std"] = float(np.std(finite, ddof=0))
        true_r2 = row["r2_true"]
        if np.isfinite(true_r2) and finite.size:
            n_extreme = int(np.sum(finite >= true_r2))
            out.at[idx, "p_r2_cell"] = plus_one_p(n_extreme, int(finite.size))

    for (stratum, pred_name), group in out.groupby(["Model_Group", "predictor_set"]):
        fitted_mask = group["status"] == "fitted"
        if not fitted_mask.any():
            continue
        null_group = null_performance[
            (null_performance["Model_Group"] == stratum)
            & (null_performance["predictor_set"] == pred_name)
        ]
        max_by_perm = (
            null_group.groupby("permutation_index")["r2"].max()
            if not null_group.empty
            else pd.Series(dtype=float)
        )
        max_null = max_by_perm.to_numpy(dtype=float)
        finite_max = max_null[np.isfinite(max_null)]
        for idx in group.index:
            true_r2 = out.at[idx, "r2_true"]
            if np.isfinite(true_r2) and finite_max.size:
                n_extreme = int(np.sum(finite_max >= true_r2))
                out.at[idx, "p_r2_fwer"] = plus_one_p(n_extreme, int(finite_max.size))
    return out


def _attach_coefficient_inference(
    coefficients: pd.DataFrame,
    null_coefficients: pd.DataFrame,
    n_permutations: int,
) -> pd.DataFrame:
    if coefficients.empty:
        return coefficients
    out = coefficients.copy()
    out["null_mean"] = np.nan
    out["null_std"] = np.nan
    out["z"] = np.nan
    out["p_two_sided_cell"] = np.nan
    for idx, row in out.iterrows():
        mask = (
            (null_coefficients["Model_Group"] == row["Model_Group"])
            & (null_coefficients["predictor_set"] == row["predictor_set"])
            & (null_coefficients["Months_Elapsed"] == row["Months_Elapsed"])
            & (null_coefficients["parameter"] == row["parameter"])
        )
        null_beta = null_coefficients.loc[mask, "beta"].to_numpy(dtype=float)
        finite = null_beta[np.isfinite(null_beta)]
        if not finite.size:
            continue
        null_mean = float(np.mean(finite))
        null_std = float(np.std(finite, ddof=0))
        out.at[idx, "null_mean"] = null_mean
        out.at[idx, "null_std"] = null_std
        true_beta = float(row["beta_true"])
        if null_std == 0 or not np.isfinite(null_std):
            continue
        out.at[idx, "z"] = (true_beta - null_mean) / null_std
        out.at[idx, "p_two_sided_cell"] = two_sided_plus_one_p(true_beta, finite)
    return out


def peak_horizon(performance: pd.DataFrame, stratum: str, predictor_set: str) -> Optional[int]:
    subset = performance[
        (performance["Model_Group"] == stratum)
        & (performance["predictor_set"] == predictor_set)
        & (performance["status"] == "fitted")
    ]
    values = pd.to_numeric(subset["r2_true"], errors="coerce").to_numpy(dtype=float)
    if not np.any(np.isfinite(values)):
        return None
    # nanargmax over the fitted rows, preserving Months_Elapsed identity.
    finite_idx = int(np.nanargmax(values))
    return int(subset.iloc[finite_idx]["Months_Elapsed"])


def _figure_name(kind: str, stratum: str, predictor_set: str, month: int, outcome_month: int) -> str:
    return f"LinRegCV.Outcome{outcome_month}.{kind}.{stratum}.{predictor_set}.{int(month)}.Full.svg"


def write_figures(
    run_dir: Path,
    performance: pd.DataFrame,
    coefficients: pd.DataFrame,
    predictions: pd.DataFrame,
    null_performance: pd.DataFrame,
    outcome_month: int = PRIMARY_HORIZON,
) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = Path(run_dir) / FIGURE_DIRNAME
    fig_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    if performance.empty:
        return written

    def _save(fig, path: Path) -> None:
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    for stratum in MODEL_GROUPS:
        for pred_name in PREDICTOR_SETS:
            cells = performance[
                (performance["Model_Group"] == stratum)
                & (performance["predictor_set"] == pred_name)
                & (performance["status"] == "fitted")
            ].sort_values("Months_Elapsed")
            if cells.empty:
                continue
            months = cells["Months_Elapsed"].to_numpy(dtype=int)
            r2 = cells["r2_true"].to_numpy(dtype=float)
            null_lo = []
            null_hi = []
            for month in months:
                null = null_performance[
                    (null_performance["Model_Group"] == stratum)
                    & (null_performance["predictor_set"] == pred_name)
                    & (null_performance["Months_Elapsed"] == int(month))
                ]["r2"].to_numpy(dtype=float)
                finite = null[np.isfinite(null)]
                if finite.size:
                    null_lo.append(float(np.percentile(finite, 2.5)))
                    null_hi.append(float(np.percentile(finite, 97.5)))
                else:
                    null_lo.append(np.nan)
                    null_hi.append(np.nan)
            peak_month = peak_horizon(performance, stratum, pred_name)
            endpoint = cells[cells["Months_Elapsed"] == outcome_month]
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(months, r2, color="r")
            ax.fill_between(months, null_lo, null_hi, color="k", alpha=0.1)
            if peak_month is not None:
                peak_r2 = float(cells.loc[cells["Months_Elapsed"] == peak_month, "r2_true"].iloc[0])
                ax.scatter([peak_month], [peak_r2], marker="*", color="b")
            ymin = min([0.0, *(float(v) for v in (*r2, *null_lo) if np.isfinite(v))])
            ymax = max([1.0, *(float(v) for v in (*r2, *null_hi) if np.isfinite(v))])
            ax.set_ylim(ymin, ymax)
            ax.set_xlabel("Recording-window months after implant")
            ax.set_ylabel("SSE R^2")
            endpoint_txt = f"month-{outcome_month} endpoint ineligible"
            if not endpoint.empty:
                endpoint_row = endpoint.iloc[0]
                endpoint_txt = (
                    f"{outcome_month}-month endpoint R2: {endpoint_row['r2_true']:.3f} "
                    f"(p_cell={endpoint_row['p_r2_cell']})"
                )
            peak_txt = "peak ineligible"
            if peak_month is not None:
                peak_row = cells.loc[cells["Months_Elapsed"] == peak_month].iloc[0]
                peak_txt = (
                    f"exploratory peak {int(peak_month)}-month R2: {peak_row['r2_true']:.3f} "
                    f"(FWER p={peak_row['p_r2_fwer']})"
                )
            ax.set_title(f"Outcome {outcome_month} months: {endpoint_txt}\n{peak_txt}")
            time_month = peak_month if peak_month is not None else int(months[int(np.nanargmax(r2))])
            path = fig_dir / _figure_name("TimePerformance", stratum, pred_name, time_month, outcome_month)
            _save(fig, path)

            def _fitness(month: int, exploratory: bool) -> None:
                pred = predictions[
                    (predictions["Model_Group"] == stratum)
                    & (predictions["predictor_set"] == pred_name)
                    & (predictions["Months_Elapsed"] == int(month))
                ]
                cell = cells[cells["Months_Elapsed"] == int(month)]
                if pred.empty or cell.empty:
                    return
                row = cell.iloc[0]
                fig2, ax2 = plt.subplots(figsize=(6, 6))
                ax2.scatter(100.0 * pred["observed"], 100.0 * pred["predicted"])
                ax2.plot([0, 100], [0, 100], linestyle="--")
                ax2.set_xlim([-5, 105])
                ax2.set_ylim([-5, 105])
                ax2.set_xlabel("Observed seizure reduction (%, clipped)")
                ax2.set_ylabel("Predicted seizure reduction (%, clipped)")
                label = (
                    f"Outcome {outcome_month} months, "
                    f"{'exploratory peak' if exploratory else ('primary' if outcome_month == PRIMARY_HORIZON else 'secondary endpoint')} "
                    f"{int(month)}-month R2={row['r2_true']:.3f} "
                    f"(p_cell={row['p_r2_cell']}"
                    + (f", FWER p={row['p_r2_fwer']}" if exploratory else "")
                    + ")"
                )
                ax2.set_title(label)
                _save(fig2, fig_dir / _figure_name("Fitness", stratum, pred_name, month, outcome_month))

            def _coefs(month: int, exploratory: bool) -> None:
                coef = coefficients[
                    (coefficients["Model_Group"] == stratum)
                    & (coefficients["predictor_set"] == pred_name)
                    & (coefficients["Months_Elapsed"] == int(month))
                ]
                cell = cells[cells["Months_Elapsed"] == int(month)]
                if coef.empty or cell.empty:
                    return
                row = cell.iloc[0]
                fig3, ax3 = plt.subplots(figsize=(8, 4))
                z_display = coef["z"].to_numpy(dtype=float)
                ax3.errorbar(np.arange(len(coef)), z_display, yerr=1, fmt=".", color="k")
                ax3.hlines(0, -0.5, len(coef) - 0.5, color="k", linestyle="--")
                ax3.set_xticks(np.arange(len(coef)))
                ax3.set_xticklabels(coef["parameter"].astype(str).tolist())
                ax3.set_ylim([-4, 4])
                title = (
                    f"Outcome {outcome_month} months, "
                    f"{'exploratory peak' if exploratory else ('primary' if outcome_month == PRIMARY_HORIZON else 'secondary endpoint')} "
                    f"{int(month)}-month coefficients"
                )
                if exploratory:
                    title += f" (FWER p={row['p_r2_fwer']})"
                ax3.set_title(title)
                ax3.set_ylabel("Effect on seizure reduction (z-score)")
                _save(fig3, fig_dir / _figure_name("Coefs", stratum, pred_name, month, outcome_month))

            if not endpoint.empty:
                _fitness(outcome_month, False)
                _coefs(outcome_month, False)
            if peak_month is not None and (endpoint.empty or peak_month != outcome_month):
                _fitness(peak_month, True)
                _coefs(peak_month, True)
    return written


def analysis_content_hash(
    labels_digest: str,
    input_paths: Sequence[Path],
    constants: Mapping[str, Any],
) -> str:
    payload = {
        "labels": labels_digest,
        "inputs": {str(path): hash_file(path) for path in sorted(input_paths, key=str)},
        "constants": json.loads(json.dumps(constants, sort_keys=True, default=str)),
    }
    return hash_bytes(json.dumps(payload, sort_keys=True, default=str).encode("utf-8"))


def _numeric_patient_ids(patients_dir: Path) -> List[str]:
    if not patients_dir.exists():
        raise PredictionHorizonError(f"Patients directory not found at {patients_dir}")
    return sorted(
        directory.name
        for directory in patients_dir.iterdir()
        if directory.is_dir() and directory.name.isdigit()
    )


def _required_feature_columns() -> List[str]:
    columns = [
        "Patient_ID",
        "Months_Elapsed",
        "Model_Group",
        "Responder_Type",
        "Outcome_Month",
        "Outcome_Column",
        "Raw_Pct_Change",
        "Outcome_Clipped",
        "Worsening_Collapsed",
        "Outcome_Fraction",
    ]
    for name in SLOPE_FEATURE_NAMES:
        columns.extend([f"{name}_Slope", f"{name}_N_Days", f"{name}_Span_Days", f"{name}_Status"])
    return columns


def validate_run_dir(
    run_dir: Path,
    require_models: bool = True,
    require_figures: bool = True,
) -> None:
    run_dir = Path(run_dir)
    features_path = run_dir / ARTIFACT_FEATURES
    preflight_path = run_dir / ARTIFACT_PREFLIGHT
    if not features_path.is_file() or not preflight_path.is_file():
        raise PredictionHorizonError(f"Run directory is missing features/preflight: {run_dir}")
    features = pd.read_pickle(features_path)
    preflight = pd.read_pickle(preflight_path)
    missing = [name for name in _required_feature_columns() if name not in features.columns]
    if missing:
        raise PredictionHorizonError(f"Features pickle missing columns {missing}")
    needed_pre = [
        "Model_Group",
        "predictor_set",
        "Months_Elapsed",
        "nobs",
        "n_predictors",
        "design_rank",
        "condition_number",
        "outcome_variance",
        "status",
        "is_primary_horizon",
        "Outcome_Month",
    ]
    missing_pre = [name for name in needed_pre if name not in preflight.columns]
    if missing_pre:
        raise PredictionHorizonError(f"Preflight pickle missing columns {missing_pre}")
    for table in (features, preflight):
        if not table["Outcome_Month"].isin(OUTCOME_COLUMNS).all():
            raise PredictionHorizonError("Invalid clinical outcome month")
        if not ((table["Months_Elapsed"] >= MIN_SLOPE_MONTH) & (table["Months_Elapsed"] <= table["Outcome_Month"])).all():
            raise PredictionHorizonError("Features/preflight contain post-target or invalid windows")
    if not require_models:
        return
    model_path = run_dir / ARTIFACT_MODELS
    if not model_path.is_file():
        raise PredictionHorizonError(f"Missing model pickle: {model_path}")
    payload = pd.read_pickle(model_path)
    if not isinstance(payload, dict) or int(payload.get("schema_version", -1)) != SCHEMA_VERSION:
        raise PredictionHorizonError(
            f"Model pickle schema_version is not {SCHEMA_VERSION}"
        )
    for key in (
        "seed",
        "n_permutations",
        "source_patients",
        "outcome_transform",
        "outcomes",
        "metadata",
    ):
        if key not in payload:
            raise PredictionHorizonError(f"Model pickle missing {key}")
    if set(payload["outcomes"]) != set(OUTCOME_COLUMNS):
        raise PredictionHorizonError("Model pickle must contain outcomes 6, 12, 18")
    for outcome_month, target in payload["outcomes"].items():
        if target.get("outcome_month") != outcome_month or target.get("outcome_column") != OUTCOME_COLUMNS[outcome_month]:
            raise PredictionHorizonError(f"Outcome {outcome_month} has invalid provenance")
        for key in ("performance", "coefficients", "predictions", "null_performance", "null_coefficients"):
            if key not in target or not isinstance(target[key], pd.DataFrame):
                raise PredictionHorizonError(f"Outcome {outcome_month} missing table {key}")
            table = target[key]
            if "Outcome_Month" not in table.columns or not (table["Outcome_Month"] == outcome_month).all():
                raise PredictionHorizonError(f"Outcome {outcome_month} has invalid target identity")
            if not table["Months_Elapsed"].between(MIN_SLOPE_MONTH, outcome_month).all():
                raise PredictionHorizonError(f"Outcome {outcome_month} has post-target/invalid windows")
        performance = target["performance"]
        if require_figures and (performance["status"] == "fitted").any():
            fig_dir = run_dir / FIGURE_DIRNAME
            if not list(fig_dir.glob(f"LinRegCV.Outcome{outcome_month}.*.svg")):
                raise PredictionHorizonError(f"Missing outcome-{outcome_month} SVG figures")


def _atomic_write_json(
    path: Path,
    payload: Mapping[str, Any],
    permission_retries: int = 0,
) -> None:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True), encoding="utf-8")
        for attempt in range(int(permission_retries) + 1):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt >= int(permission_retries):
                    raise
                time.sleep(0.1 * (2**attempt))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _completion_marker(run_dir: Path) -> Optional[Dict[str, Any]]:
    path = Path(run_dir) / ARTIFACT_COMPLETE
    if not path.is_file():
        return None
    try:
        marker = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return marker if isinstance(marker, dict) else None


def _completed_run(
    runs_root: Path,
    content_hash: str,
) -> Optional[Tuple[Path, Dict[str, Any]]]:
    analysis_id = f"v{SCHEMA_VERSION}_{content_hash[:16]}"
    prefix = analysis_id + "_"
    candidates: List[Tuple[str, Path, Dict[str, Any]]] = []
    for run_dir in runs_root.iterdir():
        if not run_dir.is_dir() or not run_dir.name.startswith(prefix):
            continue
        marker = _completion_marker(run_dir)
        completed_utc = marker.get("completed_utc") if marker is not None else None
        try:
            marker_schema = int(marker.get("schema_version", -1)) if marker is not None else -1
        except (TypeError, ValueError):
            continue
        if (
            marker is None
            or marker_schema != SCHEMA_VERSION
            or marker.get("analysis_id") != analysis_id
            or marker.get("content_hash") != content_hash
            or marker.get("execution_id") != run_dir.name
            or not isinstance(completed_utc, str)
        ):
            continue
        try:
            datetime.fromisoformat(completed_utc.replace("Z", "+00:00"))
        except ValueError:
            continue
        candidates.append((completed_utc, run_dir, marker))
    for _, run_dir, marker in sorted(candidates, key=lambda item: item[0], reverse=True):
        try:
            validate_run_dir(run_dir, require_models=True)
            payload = pd.read_pickle(run_dir / ARTIFACT_MODELS)
            if payload.get("metadata", {}).get("content_hash") != content_hash:
                raise PredictionHorizonError("model content hash does not match completion marker")
        except Exception:
            logger.warning("Ignoring invalid completed Step 8 execution %s", run_dir.name)
            continue
        return run_dir, marker
    return None


def _latest_payload(
    run_dir: Path,
    analysis_id: str,
    content_hash: str,
    seed: int,
    n_permutations: int,
) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis_id": analysis_id,
        "run_id": run_dir.name,
        "content_hash": content_hash,
        "seed": int(seed),
        "n_permutations": int(n_permutations),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def _publish_latest(
    latest_path: Path,
    run_dir: Path,
    analysis_id: str,
    content_hash: str,
    seed: int,
    n_permutations: int,
) -> None:
    try:
        _atomic_write_json(
            latest_path,
            _latest_payload(
                run_dir,
                analysis_id,
                content_hash,
                seed,
                n_permutations,
            ),
            permission_retries=2,
        )
    except PermissionError as exc:
        raise PredictionHorizonError(
            "Step 8 computation completed, but LATEST.json publication failed. "
            f"Completed execution: {run_dir}"
        ) from exc


def _load_latest(data_root: Path) -> Optional[Dict[str, Any]]:
    path = latest_manifest_path(data_root)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def run_prediction_horizon_cohort(
    *,
    overwrite: bool = False,
    allow_non_thalamic: bool = False,
    seed: int = 0,
    n_permutations: int = N_PERMUTATIONS_DEFAULT,
    ll_dur: float = LL_DUR,
    data_root: Optional[Path] = None,
    patients_dir: Optional[Path] = None,
    months: Sequence[int] = MONTHS,
) -> PredictionHorizonResult:
    data_root = Path(data_root) if data_root is not None else Path(DATA_ROOT)
    patients_dir = Path(patients_dir) if patients_dir is not None else Path(PATIENTS_DIR)
    if int(n_permutations) < 1:
        raise PredictionHorizonError("n_permutations must be >= 1")

    patient_ids = _numeric_patient_ids(patients_dir)
    labels = load_outcome_labels()
    labels_source = Path(REFERENCE_DB)
    cohort, warnings, provenance = audit_cohort_labels(
        labels, patient_ids, allow_non_thalamic=allow_non_thalamic
    )

    input_paths: List[Path] = [labels_source]
    feature_frames: List[pd.DataFrame] = []
    patient_infos: Dict[str, Any] = {}
    feature_months = sorted({int(month) for month in months if MIN_SLOPE_MONTH <= int(month) <= max(OUTCOME_COLUMNS)})
    if not feature_months:
        raise PredictionHorizonError("No permitted feature windows (months 3–18)")
    for row in cohort.drop_duplicates("Patient_ID").itertuples(index=False):
        patient_id = str(row.Patient_ID)
        try:
            daily, info = build_patient_clip_features(
                patient_id,
                row.Date_First_Implant,
                ll_dur=ll_dur,
                patients_dir=patients_dir,
            )
        except PredictionHorizonError as exc:
            warnings.append(f"{patient_id}: {exc}")
            continue
        dropped_montage = int(info.get("n_montage_dropped_in_window", 0) or 0)
        if dropped_montage:
            warnings.append(
                f"{patient_id}: dropped {dropped_montage} analysis-window clips "
                f"from minority montage(s); kept {info.get('majority_channel_label')}"
            )
        slopes = compute_horizon_slopes(
            daily, patient_id, row.Responder_Type, np.nan, months=feature_months,
        )
        for target in cohort[cohort["Patient_ID"] == patient_id].itertuples(index=False):
            frame = slopes[slopes["Months_Elapsed"] <= target.Outcome_Month].copy()
            for column in ("Outcome_Month", "Outcome_Column", "Raw_Pct_Change", "Outcome_Fraction", "Outcome_Clipped", "Worsening_Collapsed"):
                frame[column] = getattr(target, column)
            feature_frames.append(frame)
        patient_infos[patient_id] = info
        input_paths.extend(
            [
                Path(info["plv_path"]),
                Path(info["ll_path"]),
                Path(info["stim_path"]),
                Path(info["stim_meta_path"]),
            ]
        )

    if not feature_frames:
        raise PredictionHorizonError("No patients produced horizon features")
    features = pd.concat(feature_frames, axis=0, ignore_index=True)
    target_features: Dict[int, pd.DataFrame] = {}
    target_preflight: Dict[int, pd.DataFrame] = {}
    for outcome_month in OUTCOME_COLUMNS:
        target = features[(features["Outcome_Month"] == outcome_month) & features["Outcome_Fraction"].notna()].copy()
        target_features[outcome_month] = target
        table = preflight_table(target, [month for month in feature_months if month <= outcome_month], outcome_month)
        table["Outcome_Month"] = outcome_month
        target_preflight[outcome_month] = table
    preflight = pd.concat(target_preflight.values(), ignore_index=True)
    primary = preflight[
        (preflight["is_primary_horizon"]) & (preflight["status"] == "eligible")
    ]
    n_primary = int(len(primary))

    constants = {
        "schema_version": SCHEMA_VERSION,
        "seed": int(seed),
        "n_permutations": int(n_permutations),
        "ll_dur": float(ll_dur),
        "allow_non_thalamic": bool(allow_non_thalamic),
        "months": feature_months,
        "outcome_columns": OUTCOME_COLUMNS,
        "feature_windows": {h: [m for m in feature_months if m <= h] for h in OUTCOME_COLUMNS},
        "target_semantics": provenance["target_semantics"],
        "primary_horizon": PRIMARY_HORIZON,
        "min_slope_month": MIN_SLOPE_MONTH,
        "days_per_month": DAYS_PER_MONTH,
        "min_slope_obs": MIN_SLOPE_OBS,
        "min_slope_span_days": MIN_SLOPE_SPAN_DAYS,
        "cond_number_max": COND_NUMBER_MAX,
        "outcome_transform": OUTCOME_TRANSFORM,
        "predictor_sets": {key: list(val) for key, val in PREDICTOR_SETS.items()},
        "bands": {key: list(val) for key, val in BANDS.items()},
        "cohort_provenance": provenance,
        "montage_policy": MONTAGE_POLICY,
        "montage_window_days": int(MONTAGE_WINDOW_DAYS),
    }
    labels_digest = hash_bytes(labels.to_csv(index=False).encode("utf-8"))
    content_hash = analysis_content_hash(labels_digest, input_paths, constants)
    pred_root = prediction_root(data_root)
    runs_root = pred_root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    analysis_id = f"v{SCHEMA_VERSION}_{content_hash[:16]}"
    latest_path = latest_manifest_path(data_root)

    latest = _load_latest(data_root)
    if not overwrite:
        completed = _completed_run(runs_root, content_hash)
        if completed is not None:
            completed_dir, _ = completed
            latest_matches = (
                latest is not None
                and latest.get("content_hash") == content_hash
                and latest.get("run_id") == completed_dir.name
            )
            if not latest_matches:
                _publish_latest(
                    latest_path,
                    completed_dir,
                    analysis_id,
                    content_hash,
                    seed,
                    n_permutations,
                )
                logger.info("Published completed Step 8 execution %s", completed_dir.name)
            else:
                logger.info("Reusing Step 8 execution %s", completed_dir.name)
            return PredictionHorizonResult(
                run_dir=completed_dir,
                latest_path=latest_path,
                written=False,
                reused=True,
                n_patients=int(features["Patient_ID"].nunique()),
                n_eligible_primary_cells=n_primary,
                content_hash=content_hash,
                warnings=warnings,
            )

        if (
            latest
            and latest.get("content_hash") == content_hash
            and latest.get("run_id") == analysis_id
        ):
            legacy_dir = latest_run_dir(latest, data_root)
            try:
                validate_run_dir(legacy_dir, require_models=True)
                payload = pd.read_pickle(legacy_dir / ARTIFACT_MODELS)
                if payload.get("metadata", {}).get("content_hash") != content_hash:
                    raise PredictionHorizonError("legacy model content hash does not match LATEST")
                logger.info("Reusing legacy Step 8 run %s", legacy_dir.name)
                return PredictionHorizonResult(
                    run_dir=legacy_dir,
                    latest_path=latest_path,
                    written=False,
                    reused=True,
                    n_patients=int(features["Patient_ID"].nunique()),
                    n_eligible_primary_cells=n_primary,
                    content_hash=content_hash,
                    warnings=warnings,
                )
            except Exception:
                logger.warning("Rejecting corrupt/stale Step 8 run %s", legacy_dir)

    run_id = f"{analysis_id}_{uuid.uuid4().hex[:12]}"
    run_dir = runs_root / run_id
    run_dir.mkdir()
    features.to_pickle(run_dir / ARTIFACT_FEATURES)
    preflight.to_pickle(run_dir / ARTIFACT_PREFLIGHT)
    attrition = {
        "n_enumerated": int(len(patient_ids)),
        "n_audited": int(cohort["Patient_ID"].nunique()),
        "outcomes": {
            str(h): {
                "source_column": OUTCOME_COLUMNS[h],
                "n_missing": int(cohort.loc[cohort["Outcome_Month"] == h, "Outcome_Fraction"].isna().sum()),
                "n_clipped": int(cohort.loc[cohort["Outcome_Month"] == h, "Outcome_Clipped"].sum()),
                "n_worsening_collapsed": int(cohort.loc[cohort["Outcome_Month"] == h, "Worsening_Collapsed"].sum()),
                "n_featured_with_outcome": int(target_features[h]["Patient_ID"].nunique()),
                "n_eligible_cells": int((target_preflight[h]["status"] == "eligible").sum()),
            }
            for h in OUTCOME_COLUMNS
        },
        "label_audit": cohort.astype(object).where(cohort.notna(), None).to_dict(orient="records"),
        "n_featured": int(features["Patient_ID"].nunique()),
        "n_eligible_primary_cells": n_primary,
        "warnings": warnings,
        "patient_input_info": patient_infos,
    }
    _atomic_write_json(run_dir / ARTIFACT_ATTRITION, attrition)
    validate_run_dir(run_dir, require_models=False)

    if n_primary == 0:
        raise PredictionHorizonError(
            "No estimable month-12 cells after feasibility gates. "
            f"Wrote attrition/preflight to {run_dir}. "
            "The pooled IEA / IEA_Network models need more complete patients."
        )

    outcomes = {}
    for outcome_month, target in target_features.items():
        target_seed = child_rng_seed(SCHEMA_VERSION, seed, f"Outcome{outcome_month}", 0)
        models = fit_true_and_null_models(target, target_preflight[outcome_month], target_seed, n_permutations)
        for table in models.values():
            table["Outcome_Month"] = outcome_month
        predictions = models["predictions"]
        models["predictions"] = predictions.merge(
            target[["Patient_ID", "Months_Elapsed", "Outcome_Column", "Raw_Pct_Change", "Outcome_Clipped", "Worsening_Collapsed"]],
            on=["Patient_ID", "Months_Elapsed"], how="left", validate="many_to_one",
        )
        outcomes[outcome_month] = {
            **models,
            "outcome_month": outcome_month,
            "outcome_column": OUTCOME_COLUMNS[outcome_month],
            "outcome_transform": OUTCOME_TRANSFORM,
            "seed": target_seed,
            "source_patients": sorted(target["Patient_ID"].unique().tolist()),
            "feature_windows": [m for m in feature_months if m <= outcome_month],
        }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "seed": int(seed),
        "n_permutations": int(n_permutations),
        "source_patients": sorted(features["Patient_ID"].astype(str).unique().tolist()),
        "outcome_transform": OUTCOME_TRANSFORM,
        "outcomes": outcomes,
        "metadata": {
            "content_hash": content_hash,
            "constants": constants,
            "mapping_provenance": provenance,
            "attrition": attrition,
            "warnings": warnings,
            "family": FAMILY_NAME,
            "response_note": OUTCOME_TRANSFORM_NOTE,
            "ll_alias": LL_ALIAS,
            "ll_meaning": LL_MEANING,
        },
    }
    pd.to_pickle(payload, run_dir / ARTIFACT_MODELS)
    for outcome_month, models in outcomes.items():
        write_figures(
            run_dir, models["performance"], models["coefficients"],
            models["predictions"], models["null_performance"], outcome_month,
        )
    validate_run_dir(run_dir, require_models=True)
    primary_fits = outcomes[PRIMARY_HORIZON]["performance"]
    if not ((primary_fits["is_primary_horizon"]) & (primary_fits["status"] == "fitted")).any():
        raise PredictionHorizonError("No fitted outcome-12 / month-12 primary cell; LATEST unchanged")

    completed_utc = datetime.now(timezone.utc).isoformat()
    _atomic_write_json(
        run_dir / ARTIFACT_COMPLETE,
        {
            "schema_version": SCHEMA_VERSION,
            "analysis_id": analysis_id,
            "execution_id": run_id,
            "content_hash": content_hash,
            "completed_utc": completed_utc,
        },
    )
    _publish_latest(
        latest_path,
        run_dir,
        analysis_id,
        content_hash,
        seed,
        n_permutations,
    )

    return PredictionHorizonResult(
        run_dir=run_dir,
        latest_path=latest_path,
        written=True,
        reused=False,
        n_patients=int(features["Patient_ID"].nunique()),
        n_eligible_primary_cells=n_primary,
        content_hash=content_hash,
        warnings=warnings,
    )
