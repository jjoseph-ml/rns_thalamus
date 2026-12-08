"""Read patient PLV artifacts and prepare daily/weekly chart payloads.

series_payload and grid_payload hide file selection, scientific aggregation,
labels, date alignment, and JSON conversion. Missing artifacts return the
viewer's established empty payloads; invalid choices/artifacts raise PLVTrendError.
"""
import logging

import numpy as np
import pandas as pd

from rns_net_reorg.connectivity.aggregate import (
    BANDS,
    PLVTrendBuildResult,
    build_plv_trend_from_npz,
    patient_plv_path,
)
from rns_net_reorg.connectivity.plv import EPOCH_FULL, EPOCH_PRE_TRIGGER
from rns_net_reorg.io.catalog import load_catalog

logger = logging.getLogger("web_v2.plv_trends")

_METRICS = {
    "global": "PLV_Global",
    "intra": "PLV_Intra",
    "inter": "PLV_Inter",
    **{f"pair_{i}": f"PLV_Pair_{i}" for i in range(6)},
}


class PLVTrendError(ValueError):
    """A chart choice or patient PLV artifact is invalid."""


def normalize_epoch(epoch: str) -> str:
    """Map viewer epoch choices to the stored tags, also used by clip endpoints."""
    key = str(epoch or "").strip().lower().replace("-", "_")
    if key in ("pre_trigger", "pretrigger"):
        return EPOCH_PRE_TRIGGER
    if key == "full":
        return EPOCH_FULL
    raise PLVTrendError("epoch must be 'pre_trigger' or 'full'")


def series_payload(
    patient_id: str,
    *,
    epoch: str = "pre_trigger",
    band: str = "Alpha (8-15Hz)",
    metric: str = "global",
    despiked: bool = False,
    bin_value: str = "day",
    split: str = "all",
) -> dict:
    """Prepare one selected band/metric series, with optional aligned day/night series."""
    metric_key = str(metric or "").strip().lower()
    if metric_key not in _METRICS:
        raise PLVTrendError("metric must be 'global', 'intra', 'inter', or 'pair_0'..'pair_5'")
    bin_mode = _normalize_bin(bin_value)
    split_mode = _normalize_split(split)
    metric_column = _METRICS[metric_key]
    meta, frame, trend_result = _load_frame(patient_id, epoch, despiked, bin_mode, split_mode)
    metric_label = _metric_label(metric_key, meta["metric_options"])
    prefix = "Weekly PLV" if bin_mode == "week" else "Daily PLV"
    payload = {
        "plv_present": meta["plv_present"],
        "plv_despiked_present": meta["plv_despiked_present"],
        "npz_present": meta.get("npz_present", False),
        "epoch": meta["epoch"],
        "epoch_label": meta["epoch_label"],
        "despiked": meta["despiked"],
        "bin": bin_mode,
        "period_label": meta["period_label"],
        "split": split_mode,
        "band": band,
        "metric": metric_key,
        "metric_label": metric_label,
        "metric_column": metric_column,
        "dates": [],
        "values": [],
        "series": [],
        "n_calendar_days": 0,
        "n_observed_days": 0,
        "n_calendar_bins": 0,
        "n_observed_bins": 0,
        "n_unclassified_clips": meta.get("n_unclassified_clips", 0),
        "available_bands": meta["available_bands"],
        "available_metrics": meta["available_metrics"],
        "metric_options": meta["metric_options"],
        "y_label": f"{prefix} {metric_label}",
        "message": meta["message"],
    }
    if frame is None:
        return payload
    available_bands = meta["available_bands"]
    if band not in available_bands:
        raise PLVTrendError(
            f"band must be one of: {', '.join(available_bands)}"
            if available_bands else "no bands available in the patient PLV NPZ"
        )
    if metric_column not in frame.columns:
        raise PLVTrendError(
            f"metric '{metric_key}' is not in the patient PLV NPZ. "
            "Rerun Step 5c (scripts/009_aggregate_plv.py)."
        )
    dates, values = _series_from_frame(frame, band, metric_column)
    n_observed = sum(value is not None for value in values)
    payload["dates"] = dates
    payload["values"] = values
    payload["n_calendar_bins"] = len(dates)
    payload["n_observed_bins"] = n_observed
    if bin_mode == "day":
        payload["n_calendar_days"] = len(dates)
        payload["n_observed_days"] = n_observed
    if split_mode == "day_night" and trend_result is not None:
        series = []
        for series_id, label, series_frame in (
            ("day", "Day", trend_result.day),
            ("night", "Night", trend_result.night),
        ):
            if series_frame is None:
                continue
            series.append({
                "id": series_id,
                "label": label,
                "values": _series_aligned_to_dates(series_frame, band, metric_column, dates),
            })
        payload["series"] = series
    payload["message"] = None
    return payload


def grid_payload(
    patient_id: str,
    *,
    epoch: str = "pre_trigger",
    despiked: bool = False,
    bin_value: str = "day",
) -> dict:
    """Prepare all band/metric charts on a shared calendar."""
    bin_mode = _normalize_bin(bin_value)
    meta, frame, _ = _load_frame(patient_id, epoch, despiked, bin_mode, "all")
    montage_varies = any(bool(item.get("montage_varies")) for item in meta["metric_options"])
    payload = {
        "plv_present": meta["plv_present"],
        "plv_despiked_present": meta["plv_despiked_present"],
        "npz_present": meta.get("npz_present", False),
        "epoch": meta["epoch"],
        "epoch_label": meta["epoch_label"],
        "despiked": meta["despiked"],
        "bin": bin_mode,
        "period_label": meta["period_label"],
        "y_label": "Weekly PLV" if bin_mode == "week" else "Daily PLV",
        "bands": [],
        "dates": [],
        "values": {},
        "n_calendar_days": 0,
        "n_observed_days": 0,
        "n_calendar_bins": 0,
        "n_observed_bins": 0,
        "available_bands": meta["available_bands"],
        "available_metrics": meta["available_metrics"],
        "metric_options": meta["metric_options"],
        "montage_note": "Channel-pair labels vary across clips; pair columns are positional." if montage_varies else None,
        "message": meta["message"],
    }
    if frame is None:
        return payload
    bands = meta["available_bands"]
    dates_index = pd.DatetimeIndex(frame.index.unique()).sort_values()
    dates = [ts.strftime("%Y-%m-%d") for ts in dates_index]
    values = {}
    observed_days = set()
    for band_name in bands:
        band_frame = frame.loc[frame["PLV_Band"].astype(str) == band_name].copy()
        band_frame = band_frame[~band_frame.index.duplicated(keep="first")]
        band_frame = band_frame.reindex(dates_index)
        values[band_name] = {}
        for metric_key, column in _METRICS.items():
            if column not in band_frame.columns:
                series = [None] * len(dates)
            else:
                series = _json_float_list(band_frame[column].to_numpy(dtype=float))
            values[band_name][metric_key] = series
            for day, value in zip(dates, series):
                if value is not None:
                    observed_days.add(day)
    payload["bands"] = bands
    payload["dates"] = dates
    payload["values"] = values
    payload["n_calendar_bins"] = len(dates)
    payload["n_observed_bins"] = len(observed_days)
    if bin_mode == "day":
        payload["n_calendar_days"] = len(dates)
        payload["n_observed_days"] = len(observed_days)
    payload["message"] = None
    return payload


def _normalize_bin(bin_value: str) -> str:
    key = str(bin_value or "day").strip().lower()
    if key in ("day", "week"):
        return key
    raise PLVTrendError("bin must be 'day' or 'week'")


def _normalize_split(split_value: str) -> str:
    key = str(split_value or "all").strip().lower().replace("-", "_")
    if key in ("all", ""):
        return "all"
    if key == "day_night":
        return "day_night"
    raise PLVTrendError("split must be 'all' or 'day_night'")


def _pair_metric_label(raw: str, index: int) -> str:
    text = str(raw or "").strip()
    if not text:
        return f"Pair {index + 1}"
    parts = text.split(".")
    if len(parts) == 2 and parts[0] and parts[1]:
        return f"{parts[0]} / {parts[1]}"
    return text


def _pair_metric_meta(patient_id: str, epoch: str, despiked: bool) -> list[dict]:
    defaults = [{"label": f"Pair {i + 1}", "montage_varies": False} for i in range(6)]
    path = patient_plv_path(patient_id, epoch, despiked=despiked)
    if not path.is_file():
        return defaults
    try:
        with np.load(path, allow_pickle=True) as npz:
            labels = np.asarray(npz["pair_label"]).astype(str)
        if labels.ndim == 1 and labels.size == 6:
            rows = labels.reshape(1, 6)
        elif labels.ndim == 2 and labels.shape[1] == 6 and labels.shape[0] > 0:
            rows = labels
        else:
            return defaults
        out = []
        for i in range(6):
            unique = []
            for name in rows[:, i].tolist():
                text = str(name or "").strip()
                if not text or text.lower() in ("nan", "none"):
                    continue
                if text not in unique:
                    unique.append(text)
            if len(unique) == 1:
                out.append({"label": _pair_metric_label(unique[0], i), "montage_varies": False})
            elif len(unique) > 1:
                out.append({"label": f"Pair {i + 1} (montage varies)", "montage_varies": True})
            else:
                out.append({"label": f"Pair {i + 1}", "montage_varies": False})
        return out
    except Exception:
        return defaults


def _metric_options(patient_id: str, epoch: str, despiked: bool) -> list[dict]:
    options = [
        {"value": "global", "label": "Global", "montage_varies": False},
        {"value": "intra", "label": "Intra", "montage_varies": False},
        {"value": "inter", "label": "Inter", "montage_varies": False},
    ]
    for i, meta in enumerate(_pair_metric_meta(patient_id, epoch, despiked)):
        options.append({"value": f"pair_{i}", "label": str(meta["label"]), "montage_varies": bool(meta["montage_varies"])})
    return options


def _available_bands(frame: pd.DataFrame) -> list[str]:
    bands_in_file = [str(name) for name in frame["PLV_Band"].dropna().astype(str).unique().tolist()]
    available = [name for name in BANDS if name in bands_in_file]
    for name in bands_in_file:
        if name not in available:
            available.append(name)
    return available


def _load_frame(
    patient_id: str, epoch: str, despiked: bool, bin_mode: str, split_mode: str,
) -> tuple[dict, pd.DataFrame | None, PLVTrendBuildResult | None]:
    epoch_tag = normalize_epoch(epoch)
    epoch_label = "Pre-trigger (30 s)" if epoch_tag == EPOCH_PRE_TRIGGER else "Full clip"
    raw_npz = patient_plv_path(patient_id, epoch_tag, despiked=False)
    despiked_npz = patient_plv_path(patient_id, epoch_tag, despiked=True)
    npz_path = despiked_npz if despiked else raw_npz
    meta = {
        "plv_present": raw_npz.is_file(),
        "plv_despiked_present": despiked_npz.is_file(),
        "npz_present": npz_path.is_file(),
        "epoch": "full" if epoch_tag == EPOCH_FULL else "pre_trigger",
        "epoch_label": epoch_label,
        "epoch_tag": epoch_tag,
        "despiked": bool(despiked),
        "bin": bin_mode,
        "period_label": "week" if bin_mode == "week" else "day",
        "split": split_mode,
        "available_bands": list(BANDS.keys()),
        "available_metrics": list(_METRICS.keys()),
        "metric_options": _metric_options(patient_id, epoch_tag, bool(despiked)),
        "n_unclassified_clips": 0,
        "message": None,
    }
    if not meta["npz_present"]:
        twin = "despiked" if despiked else "raw"
        meta["message"] = (
            f"Missing patient-level {twin} PLV NPZ for {epoch_label}. "
            "Run Step 5c (scripts/009_aggregate_plv.py) for this patient."
        )
        return meta, None, None
    try:
        catalog = load_catalog(patient_id)
    except FileNotFoundError as exc:
        meta["message"] = str(exc)
        return meta, None, None
    try:
        trend_result = build_plv_trend_from_npz(
            npz_path, catalog, bin_rule="W-SUN" if bin_mode == "week" else "1D", split=split_mode,
        )
    except Exception as exc:
        logger.warning("Failed to build PLV trend for %s (%s): %s", patient_id, npz_path.name, exc)
        raise PLVTrendError(f"Failed to build PLV trend series: {exc}") from exc
    frame = trend_result.combined
    meta["n_unclassified_clips"] = trend_result.n_unclassified_clips
    meta["available_bands"] = _available_bands(frame)
    return meta, frame, trend_result


def _series_from_frame(frame: pd.DataFrame, band: str, metric_column: str) -> tuple[list[str], list]:
    subset = frame.loc[frame["PLV_Band"].astype(str) == band, [metric_column]].copy().sort_index()
    dates = [ts.strftime("%Y-%m-%d") for ts in subset.index]
    return dates, _json_float_list(subset[metric_column].to_numpy(dtype=float))


def _series_aligned_to_dates(frame: pd.DataFrame, band: str, metric_column: str, dates: list[str]) -> list:
    if not dates:
        return []
    shared_index = pd.DatetimeIndex(pd.to_datetime(dates))
    subset = frame.loc[frame["PLV_Band"].astype(str) == band, [metric_column]].copy()
    subset = subset[~subset.index.duplicated(keep="first")].sort_index()
    aligned = subset.reindex(shared_index)
    return _json_float_list(aligned[metric_column].to_numpy(dtype=float))


def _metric_label(metric_key: str, options: list[dict]) -> str:
    for item in options:
        if item["value"] == metric_key:
            return str(item["label"])
    return metric_key.replace("_", " ").title()


def _json_float_list(values: np.ndarray) -> list:
    return [None if not np.isfinite(value) else float(value) for value in np.asarray(values, dtype=float).ravel()]
