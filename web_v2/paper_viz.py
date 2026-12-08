"""Thin adapters from current pipeline artifacts to Khambati paper_viz plots."""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from rns_net_reorg.config import DATA_ROOT, PATIENTS_DIR
from rns_net_reorg.connectivity.aggregate import (
    build_daily_plv_features,
    patient_plv_path,
)
from rns_net_reorg.connectivity.plv import EPOCH_PRE_TRIGGER
from rns_net_reorg.io.npref import get_patient_implant_date, load_outcome_labels
from rns_net_reorg.modeling import prediction_horizon as ph
from web_v2.fig2_significance import (
    FIG2_DEFAULT_METHOD,
    fig2_significance,
    parse_fig2_method,
)

logger = logging.getLogger(__name__)

FIG1D_ID = "1D"
FIG1D_ARTIFACT = "state.sqlite3/np_reference"
FIG1D_TRANSFORM_NOTE = (
    "Plotted y is the signed % change in seizure rate from PctChangeInSeizureRate_*mo: "
    "negative = fewer seizures (improvement), positive = more (worsening). "
    "Values beyond ±500% are off-scale and hidden. "
    "Groups use curated ResponderStatus_*mo, not a cutoff on this percent."
)
FIG1D_Y_CAP = 500.0
GROUP_ORDER = ("SR", "IR", "PR", "Unclassified")
GROUP_LABELS = {
    "SR": "Super responder",
    "IR": "Intermediate responder",
    "PR": "Poor responder",
    "Unclassified": "Unclassified",
}
# Khambati Fig 1D paper colors (Fig 4 still uses SR/PR via _responder_group).
GROUP_COLORS = {
    "SR": "#2563eb",
    "IR": "#f97316",
    "PR": "#16a34a",
    "Unclassified": "#9ca3af",
}


def _responder_group(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "Unclassified"
    text = str(value).strip().upper()
    if not text or text == "NAN":
        return "Unclassified"
    if text in GROUP_ORDER:
        return text
    return "Unclassified"


def _finite_float(value: Any) -> Optional[float]:
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return None
    number = float(number)
    if not np.isfinite(number):
        return None
    return number


def _horizon_status_group(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    normalized = str(value).strip().casefold()
    if normalized == "responders":
        return "Responders"
    if normalized == "non responders":
        return "Non Responders"
    return None


def fig1d_payload(df: pd.DataFrame, horizon_months: int = 12) -> Dict[str, Any]:
    """Fig 1D analog: clipped reduction by horizon-specific responder status."""
    try:
        horizon_months = int(horizon_months)
    except (TypeError, ValueError) as exc:
        raise ValueError("Fig 1D horizon must be 6, 12, or 18 months") from exc
    if horizon_months not in FIG2_STATUS_COLUMNS or horizon_months not in ph.OUTCOME_COLUMNS:
        raise ValueError("Fig 1D horizon must be 6, 12, or 18 months")
    work = df.copy()
    id_col = "Patient ID" if "Patient ID" in work.columns else None
    if id_col is None:
        raise ValueError("NP_Reference is missing Patient ID")
    status_column = FIG2_STATUS_COLUMNS[horizon_months]
    outcome_column = ph.OUTCOME_COLUMNS[horizon_months]
    if status_column not in work.columns:
        raise ValueError(f"NP_Reference is missing {status_column}")
    if outcome_column not in work.columns:
        raise ValueError(f"NP_Reference is missing {outcome_column}")

    patients: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []
    for _, row in work.iterrows():
        patient_id = str(row[id_col]).strip()
        group = _horizon_status_group(row.get(status_column))
        pct_change = _finite_float(row.get(outcome_column))
        patients.append(
            {
                "patient_id": patient_id,
                "responder_status": group,
                "pct_change": pct_change,
            }
        )
        if group is None:
            skipped.append(
                {
                    "patient_id": patient_id,
                    "reason": f"not Responders/Non Responders at {horizon_months}mo",
                }
            )
        elif pct_change is None:
            skipped.append(
                {
                    "patient_id": patient_id,
                    "reason": f"missing {outcome_column}",
                }
            )

    groups = []
    plotted: List[float] = []
    y_by_group: Dict[str, List[float]] = {}
    for key in FIG2_GROUPS:
        members = [p for p in patients if p["responder_status"] == key]
        y = [p["pct_change"] for p in members if p["pct_change"] is not None]
        y_by_group[key] = y
        plotted.extend(y)
        groups.append(
            {
                "key": key,
                "label": FIG2_GROUP_LABELS[key],
                "color": FIG2_COLORS[key],
                "n": len(members),
                "n_plotted": len(y),
                "y": y,
                "patient_ids": [p["patient_id"] for p in members if p["pct_change"] is not None],
            }
        )

    welch_t = None
    welch_p = None
    left = y_by_group.get("Responders") or []
    right = y_by_group.get("Non Responders") or []
    if len(left) >= 2 and len(right) >= 2:
        result = sp_stats.ttest_ind(left, right, equal_var=False)
        welch_t = float(result.statistic)
        welch_p = float(result.pvalue)

    return {
        "figure": FIG1D_ID,
        "artifact": FIG1D_ARTIFACT,
        "horizon_months": horizon_months,
        "status_column": status_column,
        "outcome_column": outcome_column,
        "transform_note": FIG1D_TRANSFORM_NOTE,
        "patients": patients,
        "groups": groups,
        "skipped": skipped,
        "n_total": len(patients),
        "n_plotted": len(plotted),
        "y_cap": FIG1D_Y_CAP,
        "n_off_scale": sum(1 for v in plotted if abs(v) > FIG1D_Y_CAP),
        "welch_t": welch_t,
        "welch_p": welch_p,
        "mean_pct": float(np.mean(plotted)) if plotted else None,
        "median_pct": float(np.median(plotted)) if plotted else None,
    }


FIG1D_HORIZONS = (6, 12, 18)


def load_fig1d_payload() -> Dict[str, Any]:
    labels = load_outcome_labels()
    return {
        "figure": FIG1D_ID,
        "artifact": FIG1D_ARTIFACT,
        "transform_note": FIG1D_TRANSFORM_NOTE,
        "panels": [fig1d_payload(labels, horizon_months=month) for month in FIG1D_HORIZONS],
    }


FIG2_ID = "2 analog"
FIG2_ARTIFACT = "PLV.Pre_Trigger.{patient_id}.npz"
FIG2_BANDS = (
    "Theta (4-8Hz)",
    "Alpha (8-15Hz)",
    "Beta (15-30Hz)",
    "Gamma (30-100Hz)",
)
FIG2_METRICS = (
    ("PLV_Intra", "Intra-lead (within-focus analog)"),
    ("PLV_Inter", "Inter-lead (between-foci analog)"),
)


class Fig2BaselineAnchor(Enum):
    FIRST_RECORDING = "first_recording"
    IMPLANT = "implant"


@dataclass(frozen=True)
class _Fig2BaselineOption:
    label: str
    anchor: Fig2BaselineAnchor
    skip_days: int
    window_days: Tuple[int, ...]


FIG2_BASELINE_OPTIONS: Dict[str, _Fig2BaselineOption] = {
    "first_90_recording_days": _Fig2BaselineOption(
        "90 days from first recording (default)", Fig2BaselineAnchor.FIRST_RECORDING, 0, (90,)
    ),
    "implant_ladder": _Fig2BaselineOption(
        "First month after implant", Fig2BaselineAnchor.IMPLANT, 0, (30, 90)
    ),
    "implant_ladder_skip14": _Fig2BaselineOption(
        "First month after implant, skip 2 weeks", Fig2BaselineAnchor.IMPLANT, 14, (30, 90)
    ),
}
FIG2_DEFAULT_BASELINE = "first_90_recording_days"
FIG2_BASELINE_MIN_WEEKS = 3
_FIG2_BASELINE_MONTH_DAYS = 30
_FIG2_LADDER_STEPS = {_FIG2_BASELINE_MONTH_DAYS: "month", 90: "three_months"}
FIG2_BIN_DAYS = 7
FIG2_MIN_N = 2
FIG2_X_MAX = 720
# Same smoother as Daily PLV over time (bin=day): net_reorg_daily_plv.js movingAverage.
FIG2_FILL_SPAN_DAYS = 90
FIG2_FILL_MODES = ("off", "ma", "line", "locf")
FIG2_STATUS_COLUMNS = {
    6: "ResponderStatus_6mo",
    12: "ResponderStatus_12mo",
    18: "ResponderStatus_18mo",
}
FIG2_GROUPS = ("Responders", "Non Responders")
FIG2_GROUP_LABELS = {
    "Responders": "Responders",
    "Non Responders": "Non Responders",
}
FIG2_COLORS = {"Responders": "#2563eb", "Non Responders": "#16a34a"}
FIG2_Y_RANGE = {
    "PLV_Intra": [-100.0, 100.0],
    "PLV_Inter": [-50.0, 50.0],
}
# e002 cell 5: patient-label shuffle of the mean curve difference.
FIG2_FDA_SEED = 0
FIG2_FDA_PERMS = 10000


def _sem(values: List[float]) -> Optional[float]:
    if len(values) < 2:
        return None
    return float(np.std(values, ddof=1) / np.sqrt(len(values)))


def _exponential_kernel_average(
    values: np.ndarray, span: int = FIG2_FILL_SPAN_DAYS
) -> np.ndarray:
    """Symmetric exp(-|j-i|/tau) mean; tau = span/6, window floor(span/2).

    Matches ``movingAverage`` in net_reorg_daily_plv.js. Missing values are
    skipped, not zero. A position stays NaN when no observation is in range.
    """
    series = np.asarray(values, dtype=float)
    n = int(series.size)
    if n == 0:
        return np.asarray([], dtype=float)
    half = int(span) // 2
    tau = float(span) / 6.0
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        weighted_sum = 0.0
        weight_total = 0.0
        lo = i - half if i >= half else 0
        hi = i + half if i + half < n else n - 1
        for j in range(lo, hi + 1):
            value = series[j]
            if not np.isfinite(value):
                continue
            weight = float(np.exp(-abs(j - i) / tau))
            weighted_sum += weight * float(value)
            weight_total += weight
        if weight_total:
            out[i] = weighted_sum / weight_total
    return out


def _fig2_kernel_week_pct(
    days: np.ndarray,
    plv: np.ndarray,
    baseline: float,
    span: int = FIG2_FILL_SPAN_DAYS,
) -> Dict[int, float]:
    """Weekly %Δ from the Daily PLV kernel, including days after the plot cutoff."""
    if not np.isfinite(baseline) or baseline == 0:
        return {}
    day_arr = np.asarray(days, dtype=int)
    plv_arr = np.asarray(plv, dtype=float)
    finite = np.isfinite(plv_arr)
    if not finite.any():
        return {}
    day_arr = day_arr[finite]
    plv_arr = plv_arr[finite]
    lo = int(day_arr.min())
    hi = int(day_arr.max())
    dense = np.full(hi - lo + 1, np.nan, dtype=float)
    dense[day_arr - lo] = plv_arr
    smoothed = _exponential_kernel_average(dense, span=span)
    by_bin: Dict[int, List[float]] = {}
    for i, value in enumerate(smoothed):
        if not np.isfinite(value):
            continue
        day = lo + i
        if day < 0 or day > FIG2_X_MAX:
            continue
        bin_start = (day // FIG2_BIN_DAYS) * FIG2_BIN_DAYS
        if bin_start > FIG2_X_MAX:
            continue
        pct = (float(value) - baseline) / baseline * 100.0
        if not np.isfinite(pct):
            continue
        by_bin.setdefault(int(bin_start), []).append(pct)
    return {bin_start: float(np.mean(pts)) for bin_start, pts in by_bin.items()}


def _fig2_line_fit(days: np.ndarray, plv: np.ndarray) -> Optional[Tuple[float, float]]:
    """(slope per day, intercept) of the OLS line of PLV on implant-day over every finite day.

    None when fewer than two finite days or all on one day.
    """
    day_arr = np.asarray(days, dtype=float)
    plv_arr = np.asarray(plv, dtype=float)
    finite = np.isfinite(day_arr) & np.isfinite(plv_arr)
    if int(np.count_nonzero(finite)) < 2:
        return None
    day_arr = day_arr[finite]
    plv_arr = plv_arr[finite]
    if float(np.max(day_arr) - np.min(day_arr)) == 0:
        return None
    slope, intercept = np.polyfit(day_arr, plv_arr, 1)
    return float(slope), float(intercept)


@dataclass(frozen=True)
class _Fig2Baseline:
    value: float
    lo: int
    hi: int
    step: str
    n_days: int


def _fig2_choose_baseline(
    recorded_days: np.ndarray,
    band_days: np.ndarray,
    band_plv: np.ndarray,
    t0: int,
    option: _Fig2BaselineOption,
) -> Optional[_Fig2Baseline]:
    """One band's baseline under option: its value, window [lo, hi), step name and day count.

    recorded_days are the patient's days with a finite value in either metric and any band;
    they pick the ladder step, so every band of a patient lands on the same step. The guard
    can still move one band to its first recorded month. None when the band has no usable
    baseline: an empty window, a zero or non-finite value, or no line fit.
    """
    days = np.asarray(band_days, dtype=int)
    plv = np.asarray(band_plv, dtype=float)
    finite = np.isfinite(plv)

    def baseline_over(lo: int, hi: int, step: str) -> Optional[_Fig2Baseline]:
        in_window = (days >= lo) & (days < hi)
        value = float(pd.Series(plv[in_window]).mean())
        if not np.isfinite(value) or value == 0:
            return None
        return _Fig2Baseline(value, lo, hi, step, int(finite[in_window].sum()))

    if option.anchor is Fig2BaselineAnchor.FIRST_RECORDING:
        return baseline_over(t0, t0 + option.window_days[0], "first_90_recording_days")

    recorded = np.asarray(recorded_days, dtype=int)
    skip = option.skip_days
    for length in option.window_days:
        in_window = recorded[(recorded >= skip) & (recorded < skip + length)]
        if np.unique(in_window // FIG2_BIN_DAYS).size >= FIG2_BASELINE_MIN_WEEKS:
            return baseline_over(skip, skip + length, _FIG2_LADDER_STEPS[length])

    fit = _fig2_line_fit(days, plv)
    if fit is None:
        return None
    slope, intercept = fit
    month_end = skip + _FIG2_BASELINE_MONTH_DAYS
    value = float(np.mean(slope * np.arange(skip, month_end) + intercept))
    low, high = np.percentile(plv[finite], [5, 95])
    if low <= value <= high:
        if value == 0:
            return None
        return _Fig2Baseline(value, skip, month_end, "best_fit", 0)
    after_skip = recorded[recorded >= skip]
    if after_skip.size == 0:
        return None
    start = t0 if skip == 0 else int(after_skip.min())
    return baseline_over(start, start + _FIG2_BASELINE_MONTH_DAYS, "first_recorded_month")


def _fig2_line_week_pct(
    days: np.ndarray,
    plv: np.ndarray,
    baseline: float,
) -> Dict[int, float]:
    """Weekly %Δ from a per-patient OLS line of PLV on implant-day.

    The line is fit on every finite day, including days past the plot cutoff,
    then evaluated on every week from 0 through FIG2_X_MAX.
    """
    if not np.isfinite(baseline) or baseline == 0:
        return {}
    fit = _fig2_line_fit(days, plv)
    if fit is None:
        return {}
    slope, intercept = fit
    out: Dict[int, float] = {}
    for bin_start in range(0, FIG2_X_MAX + 1, FIG2_BIN_DAYS):
        days_in_bin = np.arange(
            bin_start, min(bin_start + FIG2_BIN_DAYS, FIG2_X_MAX + 1), dtype=float
        )
        if days_in_bin.size == 0:
            continue
        pred = slope * days_in_bin + intercept
        pct = (float(np.mean(pred)) - baseline) / baseline * 100.0
        if np.isfinite(pct):
            out[int(bin_start)] = pct
    return out


def _fig2_locf_week_pct(
    days: np.ndarray,
    plv: np.ndarray,
    baseline: float,
) -> Dict[int, float]:
    """Weekly %Δ carrying each recorded week forward to the last week of the axis.

    Nothing before the first recorded week is filled. Recordings past the axis
    never reach a plotted week.
    """
    if not np.isfinite(baseline) or baseline == 0:
        return {}
    day_arr = np.asarray(days, dtype=int)
    plv_arr = np.asarray(plv, dtype=float)
    by_bin: Dict[int, List[float]] = {}
    for day, value in zip(day_arr, plv_arr):
        if np.isfinite(value):
            by_bin.setdefault(int(day // FIG2_BIN_DAYS) * FIG2_BIN_DAYS, []).append(
                float(value)
            )
    if not by_bin:
        return {}
    recorded = {
        bin_start: (float(np.mean(vals)) - baseline) / baseline * 100.0
        for bin_start, vals in by_bin.items()
    }
    out: Dict[int, float] = {}
    carried: Optional[float] = None
    for bin_start in range(min(recorded), FIG2_X_MAX + 1, FIG2_BIN_DAYS):
        carried = recorded.get(bin_start, carried)
        if carried is not None and np.isfinite(carried):
            out[bin_start] = carried
    return out


def _fig2_filled_weeks(
    days: np.ndarray,
    plv: np.ndarray,
    baseline: float,
    fill_mode: str,
) -> Dict[int, float]:
    if fill_mode == "ma":
        return _fig2_kernel_week_pct(days, plv, baseline)
    if fill_mode == "line":
        return _fig2_line_week_pct(days, plv, baseline)
    if fill_mode == "locf":
        return _fig2_locf_week_pct(days, plv, baseline)
    return {}


def _fig2_parse_fill_mode(fill_gaps: bool, fill_mode: Optional[str]) -> str:
    if fill_mode is None:
        return "ma" if fill_gaps else "off"
    mode = str(fill_mode).strip().casefold()
    if mode in ("1", "true"):
        mode = "ma"
    if mode in ("0", "false", ""):
        mode = "off"
    if mode not in FIG2_FILL_MODES:
        raise ValueError("Fig 2 fill must be off, ma, line, or locf")
    return mode


def _fig2_fda(
    values: np.ndarray,
    is_responder: np.ndarray,
    seed: int = FIG2_FDA_SEED,
    n_perms: int = FIG2_FDA_PERMS,
) -> Dict[str, Any]:
    """FDA-style P: shuffle patient labels, recompute group-mean curves.

    Statistic is nanmean over weeks of (responder mean - non-responder mean),
    skipping the first aligned week as in e002. One-sided in the direction of
    true_diff. This is the notebook method on this analog's weekly matrix, not
    the paper's 90-day SR/NR number.
    """
    empty = {
        "p_value": None,
        "true_diff": None,
        "n_permutations": int(n_perms),
        "seed": int(seed),
    }
    matrix = np.asarray(values, dtype=float)
    labels = np.asarray(is_responder, dtype=bool)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] < 2:
        return empty
    if labels.shape != (matrix.shape[0],):
        return empty
    n_responders = int(np.count_nonzero(labels))
    n_non_responders = int(matrix.shape[0] - n_responders)
    if n_responders == 0 or n_non_responders == 0:
        return empty

    def _stat(lab: np.ndarray) -> float:
        responder_mean = np.nanmean(matrix[lab], axis=0)
        non_responder_mean = np.nanmean(matrix[~lab], axis=0)
        return float(np.nanmean(responder_mean[1:] - non_responder_mean[1:]))

    true_diff = _stat(labels)
    if not np.isfinite(true_diff):
        return empty
    if true_diff == 0:
        return {
            "p_value": 1.0,
            "true_diff": 0.0,
            "n_permutations": int(n_perms),
            "seed": int(seed),
        }

    rng = np.random.default_rng(int(seed))
    null_diffs = []
    for _ in range(int(n_perms)):
        shuffled = rng.permutation(labels)
        diff = _stat(shuffled)
        if np.isfinite(diff):
            null_diffs.append(diff)
    null_arr = np.asarray(null_diffs, dtype=float)
    if null_arr.size == 0:
        return empty
    if true_diff > 0:
        p_value = float(np.mean(null_arr > true_diff))
    else:
        p_value = float(np.mean(null_arr < true_diff))
    return {
        "p_value": p_value,
        "true_diff": float(true_diff),
        "n_permutations": int(n_perms),
        "seed": int(seed),
    }


class _Fig2Matrix(NamedTuple):
    values: np.ndarray
    is_responder: np.ndarray
    patient_ids: Tuple[str, ...]
    bin_starts: np.ndarray


def _fig2_patient_week_matrix(
    weekly: Mapping[str, Any],
    included: List[str],
    status_by_patient: Mapping[str, str],
    metric_key: str,
    band: str,
    filled: Optional[Mapping[str, Any]] = None,
) -> _Fig2Matrix:
    """Patient x week %Delta matrix, responder labels, row patient IDs, and week starts.

    Recorded weeks keep their weekly mean. When filled is set, empty weeks
    use that patient's filled percent, the same values drawn on the curves.
    """
    filled = filled or {}
    rows: List[str] = []
    for pid in included:
        series = weekly.get(pid, {}).get(metric_key, {}).get(band, {})
        fill_series = filled.get(pid, {}).get(metric_key, {}).get(band, {})
        if series or fill_series:
            rows.append(pid)
    bins = sorted(
        {
            int(bin_start)
            for pid in rows
            for bin_start in weekly.get(pid, {}).get(metric_key, {}).get(band, {})
            if int(bin_start) <= FIG2_X_MAX
        }
        | {
            int(bin_start)
            for pid in rows
            for bin_start in filled.get(pid, {}).get(metric_key, {}).get(band, {})
            if int(bin_start) <= FIG2_X_MAX
        }
    )
    if not rows or not bins:
        return _Fig2Matrix(
            np.empty((0, 0)), np.empty((0,), dtype=bool), (), np.empty((0,), dtype=np.int64)
        )
    matrix = np.full((len(rows), len(bins)), np.nan, dtype=float)
    labels = np.zeros(len(rows), dtype=bool)
    bin_index = {bin_start: j for j, bin_start in enumerate(bins)}
    for i, pid in enumerate(rows):
        labels[i] = status_by_patient[pid] == "Responders"
        for bin_start, pts in weekly.get(pid, {}).get(metric_key, {}).get(band, {}).items():
            j = bin_index.get(int(bin_start))
            if j is None or not pts:
                continue
            matrix[i, j] = float(np.mean(pts))
        for bin_start, pct in filled.get(pid, {}).get(metric_key, {}).get(band, {}).items():
            j = bin_index.get(int(bin_start))
            if j is None or not np.isfinite(pct) or np.isfinite(matrix[i, j]):
                continue
            matrix[i, j] = float(pct)
    return _Fig2Matrix(matrix, labels, tuple(rows), np.asarray(bins, dtype=np.int64))


def _normalize_daily_plv(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    if "date" not in work.columns:
        work = work.reset_index()
        if "date" not in work.columns:
            work = work.rename(columns={work.columns[0]: "date"})
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    return work


def fig2_payload(
    patient_dailies: Mapping[str, pd.DataFrame],
    labels: pd.DataFrame,
    implants: Mapping[str, Optional[date]],
    horizon_months: int = 12,
    fill_gaps: bool = False,
    fill_mode: Optional[str] = None,
    method: str = FIG2_DEFAULT_METHOD,
    baseline: str = FIG2_DEFAULT_BASELINE,
) -> Dict[str, Any]:
    """Fig 2 layout analog for the thalamic cohort: Intra/Inter %Δ PLV by status.

    baseline names a FIG2_BASELINE_OPTIONS entry. The default is the mean PLV of the first 90
    calendar days from the patient's first post-implant PLV day, not implant days 0–89. The
    implant options average the first month after implant, falling back to the first three
    months and then the patient's best-fit line; see _fig2_choose_baseline. Each band keeps its
    own baseline window, and the red markers skip weeks before that window's end.
    Groups use the selected ResponderStatus horizon column.
    fill_mode is display-only for the saved files: ma uses the Daily PLV exponential
    kernel, line uses a per-patient OLS fit, locf carries each patient's last recorded
    week forward to the end of the axis. Saved NPZs are not written. When fill
    is on, the drawn curves and the FDA P use those filled weeks. Recorded weeks keep
    their recorded percent. fill_gaps=True is fill_mode='ma'.
    method selects the red-marker test (fig2_significance.FIG2_METHODS). Markers use
    the same filled matrix but never a patient's own baseline weeks; the FDA P and the
    curves do not depend on method.
    """
    fill_mode = _fig2_parse_fill_mode(fill_gaps, fill_mode)
    spec = parse_fig2_method(method)
    option = FIG2_BASELINE_OPTIONS.get(baseline)
    if option is None:
        raise ValueError("Fig 2 baseline must be one of " + ", ".join(FIG2_BASELINE_OPTIONS))
    fill_on = fill_mode != "off"
    try:
        horizon_months = int(horizon_months)
    except (TypeError, ValueError) as exc:
        raise ValueError("Fig 2 horizon must be 6, 12, or 18 months") from exc
    if horizon_months not in FIG2_STATUS_COLUMNS:
        raise ValueError("Fig 2 horizon must be 6, 12, or 18 months")
    status_column = FIG2_STATUS_COLUMNS[horizon_months]
    if not isinstance(labels, pd.DataFrame) or "Patient ID" not in labels.columns:
        raise ValueError("NP_Reference is missing Patient ID")
    if status_column not in labels.columns:
        raise ValueError(f"NP_Reference is missing {status_column}")

    status_by_patient: Dict[str, str] = {}
    for _, row in labels.iterrows():
        patient_value = row.get("Patient ID")
        if pd.isna(patient_value):
            continue
        status = row.get(status_column)
        if pd.isna(status):
            continue
        normalized = str(status).strip().casefold()
        if normalized == "responders".casefold():
            status_by_patient[str(patient_value).strip()] = "Responders"
        elif normalized == "non responders".casefold():
            status_by_patient[str(patient_value).strip()] = "Non Responders"

    skipped: List[Dict[str, str]] = []
    weekly: Dict[str, Dict[str, Dict[str, Dict[int, List[float]]]]] = {}
    raw_weekly: Dict[str, Dict[str, Dict[str, Dict[int, List[float]]]]] = {}
    observed: Dict[str, Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, float]]]] = {}
    baselines: Dict[str, Dict[str, Dict[str, _Fig2Baseline]]] = {}
    included: List[str] = []

    for patient_id, daily in patient_dailies.items():
        pid = str(patient_id).strip()
        group = status_by_patient.get(pid)
        if group is None:
            skipped.append(
                {
                    "patient_id": pid,
                    "reason": f"not Responders/Non Responders at {horizon_months}mo",
                }
            )
            continue
        implant = implants.get(pid)
        if implant is None:
            skipped.append({"patient_id": pid, "reason": "no implant date"})
            continue
        work = _normalize_daily_plv(daily)
        if "PLV_Band" not in work.columns:
            skipped.append({"patient_id": pid, "reason": "missing PLV_Band"})
            continue
        work["days"] = work["date"].dt.date.map(lambda d: (d - implant).days)
        work = work[work["days"] >= 0]
        if work.empty:
            skipped.append({"patient_id": pid, "reason": "no post-implant PLV"})
            continue
        t0 = int(work["days"].min())
        metric_values = work.reindex(columns=[key for key, _label in FIG2_METRICS]).apply(
            pd.to_numeric, errors="coerce"
        )
        recorded_days = work.loc[np.isfinite(metric_values).any(axis=1), "days"].unique()
        used = False
        for metric_key, _label in FIG2_METRICS:
            if metric_key not in work.columns:
                continue
            for band in FIG2_BANDS:
                subset = work[work["PLV_Band"] == band]
                if subset.empty:
                    continue
                values = pd.to_numeric(subset[metric_key], errors="coerce")
                chosen = _fig2_choose_baseline(
                    recorded_days, subset["days"].to_numpy(), values.to_numpy(), t0, option
                )
                if chosen is None:
                    continue
                baseline_mean = chosen.value
                pct = (values - baseline_mean) / baseline_mean * 100.0
                day_nums = subset["days"].astype(int)
                bins = (day_nums // FIG2_BIN_DAYS) * FIG2_BIN_DAYS
                finite_days: List[int] = []
                finite_plv: List[float] = []
                for day_num, plv_val, bin_start, pct_val in zip(
                    day_nums, values, bins, pct
                ):
                    if np.isfinite(plv_val):
                        finite_days.append(int(day_num))
                        finite_plv.append(float(plv_val))
                        raw_weekly.setdefault(pid, {}).setdefault(metric_key, {}).setdefault(
                            band, {}
                        ).setdefault(int(bin_start), []).append(float(plv_val))
                    if not np.isfinite(pct_val):
                        continue
                    weekly.setdefault(pid, {}).setdefault(metric_key, {}).setdefault(
                        band, {}
                    ).setdefault(int(bin_start), []).append(float(pct_val))
                    used = True
                if finite_days:
                    observed.setdefault(pid, {}).setdefault(metric_key, {})[band] = (
                        np.asarray(finite_days, dtype=int),
                        np.asarray(finite_plv, dtype=float),
                        baseline_mean,
                    )
                    baselines.setdefault(pid, {}).setdefault(metric_key, {})[band] = chosen
        if used:
            included.append(pid)
        else:
            skipped.append({"patient_id": pid, "reason": f"no baseline ({option.label})"})

    n_by_group = {
        group: sum(1 for pid in included if status_by_patient[pid] == group)
        for group in FIG2_GROUPS
    }

    filled: Dict[str, Dict[str, Dict[str, Dict[int, float]]]] = {}
    if fill_on:
        for pid, metrics in observed.items():
            for metric_key, bands in metrics.items():
                for band, (days, plv, baseline_mean) in bands.items():
                    real_bins = set(
                        weekly.get(pid, {}).get(metric_key, {}).get(band, {})
                    )
                    for bin_start, pct in _fig2_filled_weeks(
                        days, plv, baseline_mean, fill_mode
                    ).items():
                        if bin_start in real_bins:
                            continue
                        filled.setdefault(pid, {}).setdefault(metric_key, {}).setdefault(
                            band, {}
                        )[int(bin_start)] = pct

    panels = []
    for metric_key, metric_label in FIG2_METRICS:
        bands_out = []
        for band in FIG2_BANDS:
            grouped: Dict[str, Dict[int, List[float]]] = {
                group: {} for group in FIG2_GROUPS
            }
            plot_grouped: Dict[str, Dict[int, List[Tuple[float, bool]]]] = {
                group: {} for group in FIG2_GROUPS
            }
            for pid in included:
                series = weekly.get(pid, {}).get(metric_key, {}).get(band, {})
                group = status_by_patient[pid]
                for bin_start, pts in series.items():
                    week_mean = float(np.mean(pts))
                    grouped[group].setdefault(int(bin_start), []).append(week_mean)
                    plot_grouped[group].setdefault(int(bin_start), []).append(
                        (week_mean, True)
                    )
                if fill_on:
                    for bin_start, pct in (
                        filled.get(pid, {}).get(metric_key, {}).get(band, {}).items()
                    ):
                        plot_grouped[group].setdefault(int(bin_start), []).append(
                            (float(pct), False)
                        )
            series_out = {}
            for group in FIG2_GROUPS:
                source = plot_grouped[group] if fill_on else {
                    bin_start: [(value, True) for value in vals]
                    for bin_start, vals in grouped[group].items()
                }
                plot_bins = [b for b in sorted(source) if b <= FIG2_X_MAX]
                xs, ys, sems = [], [], []
                n_real_pts: List[int] = []
                n_contrib_pts: List[int] = []
                imputed_pts: List[bool] = []
                for bin_start in plot_bins:
                    entries = source.get(bin_start, [])
                    vals = [value for value, _is_real in entries]
                    if len(vals) < FIG2_MIN_N:
                        continue
                    n_real = sum(1 for _value, is_real in entries if is_real)
                    xs.append(int(bin_start))
                    ys.append(float(np.mean(vals)))
                    sems.append(_sem(vals))
                    n_real_pts.append(int(n_real))
                    n_contrib_pts.append(len(vals))
                    imputed_pts.append(n_real < len(vals))
                series_payload: Dict[str, Any] = {
                    "x": xs,
                    "y": ys,
                    "sem": sems,
                    "n_patients": len(
                        {
                            pid
                            for pid in included
                            if status_by_patient[pid] == group
                            and weekly.get(pid, {}).get(metric_key, {}).get(band)
                        }
                    ),
                    "color": FIG2_COLORS[group],
                    "label": FIG2_GROUP_LABELS[group],
                }
                if fill_on:
                    series_payload["n_real"] = n_real_pts
                    series_payload["n_contributing"] = n_contrib_pts
                    series_payload["imputed"] = imputed_pts
                series_out[group] = series_payload

            raw_grouped: Dict[str, Dict[int, List[Tuple[float, bool]]]] = {
                group: {} for group in FIG2_GROUPS
            }
            for pid in included:
                group = status_by_patient[pid]
                for bin_start, vals in (
                    raw_weekly.get(pid, {}).get(metric_key, {}).get(band, {}).items()
                ):
                    if int(bin_start) > FIG2_X_MAX or not vals:
                        continue
                    raw_grouped[group].setdefault(int(bin_start), []).append(
                        (float(np.mean(vals)), True)
                    )
            if fill_on:
                for pid in included:
                    group = status_by_patient[pid]
                    obs = observed.get(pid, {}).get(metric_key, {}).get(band)
                    baseline_mean = obs[2] if obs is not None else float("nan")
                    if not np.isfinite(baseline_mean):
                        continue
                    for bin_start, pct in (
                        filled.get(pid, {}).get(metric_key, {}).get(band, {}).items()
                    ):
                        if int(bin_start) > FIG2_X_MAX:
                            continue
                        raw_grouped[group].setdefault(int(bin_start), []).append(
                            (baseline_mean * (1.0 + float(pct) / 100.0), False)
                        )
            raw_plv_out: Dict[str, Any] = {}
            for group in FIG2_GROUPS:
                xs, ys, sems, n_recorded, n_filled = [], [], [], [], []
                plot_bins = [b for b in sorted(raw_grouped[group]) if b <= FIG2_X_MAX]
                for bin_start in plot_bins:
                    entries = raw_grouped[group][bin_start]
                    vals = [value for value, _is_real in entries]
                    if len(vals) < FIG2_MIN_N:
                        continue
                    n_real = sum(1 for _value, is_real in entries if is_real)
                    xs.append(int(bin_start))
                    ys.append(float(np.mean(vals)))
                    sems.append(_sem(vals))
                    n_recorded.append(n_real)
                    n_filled.append(len(entries) - n_real)
                raw_plv_out[group] = {
                    "x": xs,
                    "y": ys,
                    "sem": sems,
                    "n_recorded": n_recorded,
                    "n_filled": n_filled,
                }

            band_baselines = {
                pid: baselines[pid][metric_key][band]
                for pid in included
                if band in baselines.get(pid, {}).get(metric_key, {})
            }
            grid = _fig2_patient_week_matrix(
                weekly,
                included,
                status_by_patient,
                metric_key,
                band,
                filled if fill_on else None,
            )
            fda = _fig2_fda(grid.values, grid.is_responder)
            markers = fig2_significance(
                grid.values,
                grid.is_responder,
                grid.bin_starts,
                np.array([band_baselines[pid].hi for pid in grid.patient_ids], dtype=np.int64),
                spec,
                panel=f"{metric_label} / {band}",
            )
            patients_out = []
            for pid in included:
                series = weekly.get(pid, {}).get(metric_key, {}).get(band, {})
                filled_series = filled.get(pid, {}).get(metric_key, {}).get(band, {})
                points: Dict[int, Tuple[float, bool]] = {}
                for bin_start, pts in series.items():
                    if int(bin_start) > FIG2_X_MAX or not pts:
                        continue
                    points[int(bin_start)] = (float(np.mean(pts)), False)
                if fill_on:
                    for bin_start, pct in filled_series.items():
                        if int(bin_start) > FIG2_X_MAX or int(bin_start) in points:
                            continue
                        points[int(bin_start)] = (float(pct), True)
                if not points:
                    continue
                xs = sorted(points)
                group = status_by_patient[pid]
                baseline_plv = observed[pid][metric_key][band][2]
                raw_series = raw_weekly.get(pid, {}).get(metric_key, {}).get(band, {})
                raw_y = [
                    baseline_plv * (1.0 + points[x][0] / 100.0)
                    if points[x][1]
                    else float(np.mean(raw_series[x]))
                    for x in xs
                ]
                line_fit = _fig2_line_fit(*observed[pid][metric_key][band][:2])
                patients_out.append(
                    {
                        "patient_id": pid,
                        "group": group,
                        "color": FIG2_COLORS[group],
                        "x": xs,
                        "y": [points[x][0] for x in xs],
                        "imputed": [points[x][1] for x in xs],
                        "baseline_plv": baseline_plv,
                        "baseline_step": band_baselines[pid].step,
                        "baseline_n_days": band_baselines[pid].n_days,
                        "raw_y": raw_y,
                        "fit_slope_per_year": None if line_fit is None else line_fit[0] * 365.0,
                    }
                )
            patients_out.sort(
                key=lambda row: (FIG2_GROUPS.index(row["group"]), row["patient_id"])
            )
            bands_out.append(
                {
                    "band": band,
                    "baseline_windows": {
                        pid: [found.lo, found.hi] for pid, found in band_baselines.items()
                    },
                    "raw_plv": raw_plv_out,
                    "first_sig_day": markers["first_sig_day"],
                    "first_sig_p": markers["first_sig_p"],
                    "sig_days": markers["sig_days"],
                    "fda_p": fda["p_value"],
                    "fda_true_diff": fda["true_diff"],
                    "groups": series_out,
                    "patients": patients_out,
                }
            )
        panels.append(
            {
                "metric": metric_key,
                "label": metric_label,
                "y_range": FIG2_Y_RANGE[metric_key],
                "bands": bands_out,
            }
        )

    step_counts: Dict[str, Counter] = {group: Counter() for group in FIG2_GROUPS}
    for pid in included:
        found = next(b for bands in baselines[pid].values() for b in bands.values())
        step = "best_fit" if found.step == "first_recorded_month" else found.step
        step_counts[status_by_patient[pid]][step] += 1

    return {
        "figure": FIG2_ID,
        "artifact": FIG2_ARTIFACT,
        "baseline_mode": baseline,
        "baseline_label": option.label,
        "baseline_step_counts": {group: dict(counts) for group, counts in step_counts.items()},
        "bin_days": FIG2_BIN_DAYS,
        "x_max": FIG2_X_MAX,
        "horizon_months": horizon_months,
        "status_column": status_column,
        "n_reference_patients": len(labels),
        "min_n_per_group": FIG2_MIN_N,
        **spec.metadata(),
        "included_patients": included,
        "n_by_group": n_by_group,
        "skipped": skipped,
        "fill_gaps": fill_on,
        "fill_mode": fill_mode,
        "fill_span_days": FIG2_FILL_SPAN_DAYS if fill_mode == "ma" else None,
        "panels": panels,
    }


def _warn_if_mixed_montage(patient_id: str, plv_path: Path, implant: Optional[date]) -> None:
    """Log a warning when the Fig 2 window holds clips from more than one montage (SH-11).

    Fig 2 pairs channels by position, so a montage change inside the window mixes contacts.
    """
    if implant is None:
        return
    with np.load(plv_path, allow_pickle=False) as payload:
        channels = np.asarray(payload["channel_label"]).astype(str)
        timestamps = pd.to_datetime(
            pd.Series(np.asarray(payload["clip_timestamp"]).astype(str)), errors="coerce"
        )
    days = (timestamps.dt.normalize() - pd.Timestamp(implant)).dt.days
    in_window = ((days >= 0) & (days <= FIG2_X_MAX)).to_numpy()
    counts = Counter(" | ".join(row) for row in channels[in_window])
    if len(counts) > 1:
        logger.warning(
            "Fig 2: patient %s has %d montages in days 0-%d after implant; its daily PLV "
            "mixes them (clips per montage: %s)",
            patient_id,
            len(counts),
            FIG2_X_MAX,
            dict(counts.most_common()),
        )


def load_fig2_payload(
    horizon_months: int = 12,
    fill_gaps: bool = False,
    fill_mode: Optional[str] = None,
    method: str = FIG2_DEFAULT_METHOD,
    baseline: str = FIG2_DEFAULT_BASELINE,
) -> Dict[str, Any]:
    labels = load_outcome_labels()
    dailies: Dict[str, pd.DataFrame] = {}
    implants: Dict[str, Optional[date]] = {}
    patients_dir = Path(PATIENTS_DIR)
    if patients_dir.is_dir():
        for path in sorted(patients_dir.iterdir()):
            if not path.is_dir():
                continue
            pid = path.name
            npz = patient_plv_path(pid, EPOCH_PRE_TRIGGER, despiked=False)
            if not npz.is_file():
                continue
            dailies[pid] = build_daily_plv_features(npz)
            implants[pid] = get_patient_implant_date(pid)
            _warn_if_mixed_montage(pid, npz, implants[pid])
    return fig2_payload(
        dailies,
        labels,
        implants,
        horizon_months=horizon_months,
        fill_gaps=fill_gaps,
        fill_mode=fill_mode,
        method=method,
        baseline=baseline,
    )


FIG3_ID = "3 analog"
FIG3_SET_LABELS = {
    "IEA": "Line-length model",
    "IEA_Network": "Connectivity model",
}
FIG3_SET_COLORS = {
    "IEA": "#2563eb",
    "IEA_Network": "#e11d48",
}
FIG3_CONN_WEIGHTS = (
    ("Theta_Slope", "Theta conn."),
    ("Alpha_Slope", "Alpha conn."),
    ("Beta_Slope", "Beta conn."),
    ("Gamma_Slope", "Gamma conn."),
)


def _json_float(value: Any) -> Optional[float]:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _fitted_cells(perf: pd.DataFrame, pred_name: str) -> pd.DataFrame:
    return perf[
        (perf["predictor_set"] == pred_name) & (perf["status"] == "fitted")
    ].sort_values("Months_Elapsed")


def _pick_fig3_month(cells: pd.DataFrame, primary: int) -> tuple[Optional[int], bool]:
    if cells.empty:
        return None, False
    month12 = cells[cells["Months_Elapsed"] == primary]
    if not month12.empty:
        return primary, True
    r2 = pd.to_numeric(cells["r2_true"], errors="coerce")
    if not r2.notna().any():
        return None, False
    return int(cells.loc[r2.idxmax(), "Months_Elapsed"]), False


def _null_band(null: pd.DataFrame, pred_name: str, months: List[int]) -> tuple[List, List]:
    lo, hi = [], []
    if not isinstance(null, pd.DataFrame) or null.empty:
        return [None] * len(months), [None] * len(months)
    for month in months:
        dist = pd.to_numeric(
            null[
                (null["predictor_set"] == pred_name)
                & (null["Months_Elapsed"] == int(month))
            ]["r2"],
            errors="coerce",
        )
        finite = dist[np.isfinite(dist.to_numpy(dtype=float))]
        if len(finite):
            lo.append(float(np.percentile(finite, 2.5)))
            hi.append(float(np.percentile(finite, 97.5)))
        else:
            lo.append(None)
            hi.append(None)
    return lo, hi


def fig3_payload(bundle: Mapping[str, Any], horizon_months: int = 12) -> Dict[str, Any]:
    """Pooled Fig 3 analog for one clinical outcome, not N vs MT."""
    if horizon_months not in ph.OUTCOME_COLUMNS:
        raise ValueError("Fig 3 horizon must be 6, 12, or 18 months")
    if bundle.get("schema_version") != 4 or "outcomes" not in bundle:
        raise ValueError("Rerun Step 8 for horizon-specific outcomes (schema v4 required)")
    if horizon_months not in bundle["outcomes"]:
        raise ValueError("Rerun Step 8: selected horizon-specific outcome is missing")
    bundle = bundle["outcomes"][horizon_months]
    perf = bundle["performance"]
    if not perf["Months_Elapsed"].between(ph.MIN_SLOPE_MONTH, horizon_months).all():
        raise ValueError("Rerun Step 8: selected outcome contains invalid recording windows")
    pred = bundle["predictions"]
    coef = bundle["coefficients"]
    null = bundle.get("null_performance", pd.DataFrame())
    primary = ph.PRIMARY_HORIZON
    notes = [
        "Paper Fig 3 is neocortical (A–C) vs mesial temporal (D–F). "
        "This analog is one pooled All row matching A–C layout."
    ]
    net_cells = _fitted_cells(perf, "IEA_Network")
    ll_cells = _fitted_cells(perf, "IEA")
    month, is_endpoint = _pick_fig3_month(net_cells, horizon_months)
    is_primary = horizon_months == primary and is_endpoint
    scatters = []
    coef_panels = []
    if month is None:
        notes.append("Connectivity model has no fitted horizon.")
    else:
        if not is_endpoint:
            notes.append(
                f"Connectivity model has no month-{horizon_months} endpoint fit; "
                f"A/B use peak R² month {month}."
            )
        row = net_cells[net_cells["Months_Elapsed"] == month].iloc[0]
        pts = pred[
            (pred["predictor_set"] == "IEA_Network")
            & (pred["Months_Elapsed"] == month)
        ]
        obs = (100.0 * pd.to_numeric(pts["observed"], errors="coerce")).tolist()
        hat = (100.0 * pd.to_numeric(pts["predicted"], errors="coerce")).tolist()
        scatters.append(
            {
                "predictor_set": "IEA_Network",
                "label": FIG3_SET_LABELS["IEA_Network"],
                "color": "#111827",
                "month": int(month),
                "is_primary": is_primary,
                "is_endpoint": is_endpoint,
                "exploratory": not is_endpoint,
                "r2": _json_float(row.get("r2_true")),
                "p_r2": _json_float(row.get("p_r2_cell")),
                "p_r2_fwer": _json_float(row.get("p_r2_fwer")),
                "n": int(row["nobs"]) if pd.notna(row.get("nobs")) else len(pts),
                "patient_ids": pts["Patient_ID"].astype(str).tolist(),
                "observed_pct": [_json_float(v) for v in obs],
                "predicted_pct": [_json_float(v) for v in hat],
            }
        )
        by_param = {
            str(crow["parameter"]): crow
            for _, crow in coef[
                (coef["predictor_set"] == "IEA_Network")
                & (coef["Months_Elapsed"] == month)
            ].iterrows()
        }
        weights = []
        for key, label in FIG3_CONN_WEIGHTS:
            crow = by_param.get(key)
            z = _json_float(crow.get("z")) if crow is not None else None
            p_val = _json_float(crow.get("p_two_sided_cell")) if crow is not None else None
            weights.append(
                {
                    "parameter": label,
                    "z_display": z,
                    "p": p_val,
                    "significant": p_val is not None and p_val < 0.05,
                }
            )
        coef_panels.append(
            {
                "predictor_set": "IEA_Network",
                "label": FIG3_SET_LABELS["IEA_Network"],
                "month": int(month),
                "weights": weights,
            }
        )

    r2_series = []
    for pred_name, cells in (("IEA_Network", net_cells), ("IEA", ll_cells)):
        months = cells["Months_Elapsed"].astype(int).tolist()
        r2 = [_json_float(v) for v in cells["r2_true"].tolist()]
        lo, hi = _null_band(null, pred_name, months)
        r2_series.append(
            {
                "predictor_set": pred_name,
                "label": FIG3_SET_LABELS[pred_name],
                "color": FIG3_SET_COLORS[pred_name],
                "months": months,
                "r2": r2,
                "null_lo": lo if pred_name == "IEA_Network" else [None] * len(months),
                "null_hi": hi if pred_name == "IEA_Network" else [None] * len(months),
            }
        )
    return {
        "figure": FIG3_ID,
        "artifact": ph.ARTIFACT_MODELS,
        "model_group": "All",
        "primary_horizon": primary,
        "horizon_months": horizon_months,
        "outcome_column": ph.OUTCOME_COLUMNS[horizon_months],
        "outcome_transform": ph.OUTCOME_TRANSFORM,
        "transform_note": ph.OUTCOME_TRANSFORM_NOTE,
        "analysis_designation": "primary" if horizon_months == primary else "secondary descriptive",
        "outcome_note": (
            "A/B are the connectivity model. C overlays connectivity (red), "
            "line-length (blue), and the connectivity permutation band (gray)."
        ),
        "notes": notes,
        "scatters": scatters,
        "coefs": coef_panels,
        "r2_series": r2_series,
    }


def load_fig3_payload(horizon_months: int = 12) -> Dict[str, Any]:
    if horizon_months not in ph.OUTCOME_COLUMNS:
        raise ValueError("Fig 3 horizon must be 6, 12, or 18 months")
    latest = Path(DATA_ROOT) / "rns_net_reorg" / "prediction" / ph.LATEST_NAME
    if not latest.is_file():
        raise FileNotFoundError(f"Step 8 LATEST.json not found: {latest}")
    info = json.loads(latest.read_text(encoding="utf-8"))
    run_dir = ph.latest_run_dir(info, Path(DATA_ROOT))
    pickle_path = run_dir / ph.ARTIFACT_MODELS
    if not pickle_path.is_file():
        raise FileNotFoundError(f"Step 8 pickle not found: {pickle_path}")
    bundle = pd.read_pickle(pickle_path)
    payload = fig3_payload(bundle, horizon_months=horizon_months)
    payload["run_id"] = str(info.get("run_id", ""))
    payload["artifact"] = str(pickle_path)
    return payload


FIG4_ID = "4 analog"
FIG4_ARTIFACT_DAILY = "Daily_NTF_Clinical.{patient_id}.pkl"
FIG4_ARTIFACT_GLM = "Poisson_Therapy_GLM.{patient_id}.pkl"
# e004 cell 7 plot kernel: unnormalized exponential, tau = 180 d.
FIG4_TAU_DAYS = 180
FIG4_WCE_KERNEL_LEN = 10000
FIG4_ROLL_DAYS = 360
FIG4_X_MAX = 1000
FIG4_FDA_SEED = 0
FIG4_FDA_PERMS = 1000
FIG4_FAC_COLUMNS = ("Fac_0", "Fac_1", "Fac_2")
FIG4_LL_COLUMN = "LL_mean"
FIG4_BETA_FAC = ("beta_Fac_0", "beta_Fac_1", "beta_Fac_2")
FIG4_BETA_LL = "beta_LL_CoVR"
FIG4_D_ROW_LABELS = ("Factor 1", "Factor 2", "Factor 3", "Line-length")
# seaborn tab10 order for SR then PR (NOT Fig 1D PR green).
FIG4_COLORS = {"SR": "#1f77b4", "PR": "#ff7f0e", "chance": "#9ca3af"}


def _fig4_wce_unnormalized(dose: np.ndarray, tau_days: int) -> np.ndarray:
    """e004 cell 7 plot kernel: exp(-t/tau) WITHOUT the /sum() normalization."""
    values = np.asarray(dose, dtype=float)
    kernel = np.exp(
        -np.arange(FIG4_WCE_KERNEL_LEN, dtype=float) / float(tau_days)
    )
    return np.convolve(values, kernel, mode="full")[: len(values)]


def _fig4_minmax(values: np.ndarray) -> np.ndarray:
    """Min-max to [0, 1]; all-NaN or constant input maps to all-NaN."""
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.full_like(arr, np.nan, dtype=float)
    lo = float(finite.min())
    hi = float(finite.max())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi == lo:
        return np.full_like(arr, np.nan, dtype=float)
    return (arr - lo) / (hi - lo)


def _fig4_daily_days(daily: pd.DataFrame) -> List[int]:
    try:
        idx = pd.TimedeltaIndex(daily.index)
        return [int(v) for v in idx.days]
    except Exception:
        return list(range(len(daily)))


def fig4_panel_b(daily: pd.DataFrame) -> Dict[str, Any]:
    """e004 cell 7: daily dose + unnormalized 180 d WCE, 360 D rolled factors."""
    needed = ["Tx_Current_Dose", *FIG4_FAC_COLUMNS, FIG4_LL_COLUMN]
    missing = [c for c in needed if c not in daily.columns]
    if missing:
        raise ValueError(f"Daily_NTF_Clinical is missing columns: {missing}")
    days = _fig4_daily_days(daily)
    dose = pd.to_numeric(daily["Tx_Current_Dose"], errors="coerce").to_numpy(
        dtype=float
    )
    wce = _fig4_wce_unnormalized(np.nan_to_num(dose, nan=0.0), FIG4_TAU_DAYS)
    factors = daily[[*FIG4_FAC_COLUMNS, FIG4_LL_COLUMN]].apply(
        pd.to_numeric, errors="coerce"
    )
    factors = factors.interpolate(limit_direction="both")
    rolled = factors.rolling(window=FIG4_ROLL_DAYS, min_periods=1).mean()
    scaled = {
        col: _fig4_minmax(rolled[col].to_numpy(dtype=float)) for col in rolled.columns
    }
    return {
        "tau_days": FIG4_TAU_DAYS,
        "x_max": FIG4_X_MAX,
        "n_days": len(daily),
        "days": days,
        "tx_dose": [_json_float(v) for v in dose],
        "tx_wce": [_json_float(v) for v in wce],
        "fac_0": [_json_float(v) for v in scaled["Fac_0"]],
        "fac_1": [_json_float(v) for v in scaled["Fac_1"]],
        "fac_2": [_json_float(v) for v in scaled["Fac_2"]],
        "ll_mean": [_json_float(v) for v in scaled[FIG4_LL_COLUMN]],
    }


def _fig4_true_perm_max(frame: pd.DataFrame) -> pd.DataFrame:
    """Per patient x window max R2 for true rows and perm rows (best of 100)."""
    work = frame.copy()
    if "is_permuted" not in work.columns or "cumulative_days" not in work.columns:
        raise ValueError("Poisson_Therapy_GLM is missing is_permuted/cumulative_days")
    if "r2" not in work.columns:
        raise ValueError("Poisson_Therapy_GLM is missing r2")
    work["cumulative_days"] = pd.to_numeric(
        work["cumulative_days"], errors="coerce"
    ).astype("Int64")
    work["r2"] = pd.to_numeric(work["r2"], errors="coerce")
    work = work.dropna(subset=["cumulative_days"])
    work["cumulative_days"] = work["cumulative_days"].astype(int)
    flag = work["is_permuted"].astype(bool)
    true_max = (
        work[~flag].groupby("cumulative_days")["r2"].max().rename("r2_true")
    )
    perm_max = (
        work[flag].groupby("cumulative_days")["r2"].max().rename("r2_perm_max")
    )
    out = pd.concat([true_max, perm_max], axis=1).reset_index()
    for col in ("r2_true", "r2_perm_max"):
        out[col] = pd.to_numeric(out[col], errors="coerce").clip(lower=0.0, upper=1.0)
    return out


def _fig4_group_curve(values: List[float]) -> Dict[str, Any]:
    finite = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not finite:
        return {"mean": None, "sem": None, "n": 0}
    return {
        "mean": float(np.mean(finite)),
        "sem": _sem(finite),
        "n": len(finite),
    }


def _fig4_fda(
    rows: pd.DataFrame, windows: List[int], seed: int, n_perms: int
) -> Dict[str, Any]:
    """Cell 11 FDA: mean over windows of (mean SR - mean PR), row-label shuffle."""
    use = rows[rows["responder_type"].isin(["SR", "PR"])].copy()
    if use.empty:
        return {
            "true_diff": None,
            "p_value": None,
            "n_permutations": int(n_perms),
            "seed": int(seed),
        }

    def _stat(frame: pd.DataFrame) -> float:
        diffs = []
        for window in windows:
            sub = frame[frame["cumulative_days"] == int(window)]
            sr = pd.to_numeric(
                sub[sub["responder_type"] == "SR"]["r2_true"], errors="coerce"
            ).dropna()
            pr = pd.to_numeric(
                sub[sub["responder_type"] == "PR"]["r2_true"], errors="coerce"
            ).dropna()
            if len(sr) == 0 or len(pr) == 0:
                continue
            diffs.append(float(sr.mean() - pr.mean()))
        if not diffs:
            return float("nan")
        return float(np.mean(diffs))

    true_diff = _stat(use)
    if not np.isfinite(true_diff):
        return {
            "true_diff": None,
            "p_value": None,
            "n_permutations": int(n_perms),
            "seed": int(seed),
        }
    rng = np.random.default_rng(int(seed))
    labels = use["responder_type"].to_numpy()
    null_diffs = []
    for _ in range(int(n_perms)):
        shuffled = use.copy()
        shuffled["responder_type"] = rng.permutation(labels)
        null_diffs.append(_stat(shuffled))
    null_arr = np.asarray(null_diffs, dtype=float)
    null_arr = null_arr[np.isfinite(null_arr)]
    p_value = (
        float(np.mean(null_arr > true_diff)) if null_arr.size else None
    )
    return {
        "true_diff": float(true_diff),
        "p_value": p_value,
        "n_permutations": int(n_perms),
        "seed": int(seed),
    }


def fig4_panels_cd(
    glms: Mapping[str, pd.DataFrame], labels: pd.DataFrame
) -> Dict[str, Any]:
    """e004 cells 11/13: cohort R2 vs exposure and |z| beta heatmap inputs."""
    label_map: Dict[str, str] = {}
    if isinstance(labels, pd.DataFrame) and not labels.empty:
        id_col = "Patient ID" if "Patient ID" in labels.columns else None
        if id_col is not None and "Responder_Type" in labels.columns:
            for _, row in labels.iterrows():
                label_map[str(row[id_col]).strip()] = _responder_group(
                    row.get("Responder_Type")
                )
    per_patient: Dict[str, pd.DataFrame] = {}
    for pid, frame in glms.items():
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            continue
        try:
            per_patient[str(pid).strip()] = _fig4_true_perm_max(frame)
        except ValueError:
            continue
    if not per_patient:
        raise ValueError("No usable Poisson_Therapy_GLM rows for Fig 4C/4D")
    windows = sorted(
        {int(w) for tab in per_patient.values() for w in tab["cumulative_days"]}
    )
    log_x = [float(np.log10(int(w) + 1)) for w in windows]

    aligned_rows = []
    for pid, tab in per_patient.items():
        for _, row in tab.iterrows():
            true_v = _json_float(row.get("r2_true"))
            perm_v = _json_float(row.get("r2_perm_max"))
            if true_v is None or perm_v is None:
                continue
            aligned_rows.append(
                {
                    "patient_id": pid,
                    "cumulative_days": int(row["cumulative_days"]),
                    "r2_true": float(true_v),
                    "r2_perm_max": float(perm_v),
                    "responder_type": label_map.get(pid, "Unclassified"),
                }
            )
    aligned = pd.DataFrame.from_records(aligned_rows)
    if aligned.empty:
        raise ValueError("No aligned true/permuted R2 pairs for Fig 4C")

    def _curve(group: Optional[str], col: str) -> Dict[str, Any]:
        means: List[Optional[float]] = []
        sems: List[Optional[float]] = []
        ns: List[int] = []
        for window in windows:
            sub = aligned[aligned["cumulative_days"] == int(window)]
            if group is not None:
                sub = sub[sub["responder_type"] == group]
            curve = _fig4_group_curve(sub[col].tolist())
            means.append(curve["mean"])
            sems.append(curve["sem"])
            ns.append(curve["n"])
        return {"mean": means, "sem": sems, "n": ns}

    sr_curve = _curve("SR", "r2_true")
    pr_curve = _curve("PR", "r2_true")
    chance_curve = _curve(None, "r2_perm_max")

    wilcoxon: List[Dict[str, Any]] = []
    for window in windows:
        sub = aligned[aligned["cumulative_days"] == int(window)]
        true_vals = sub["r2_true"].to_numpy(dtype=float)
        perm_vals = sub["r2_perm_max"].to_numpy(dtype=float)
        p_val: Optional[float] = None
        if len(true_vals) >= 2 and len(true_vals) == len(perm_vals):
            try:
                res = sp_stats.wilcoxon(true_vals, perm_vals)
                p_val = float(res.pvalue) if np.isfinite(res.pvalue) else None
            except Exception:
                p_val = None
        wilcoxon.append(
            {
                "cumulative_days": int(window),
                "log_x": float(np.log10(int(window) + 1)),
                "p_value": p_val,
                "starred": p_val is not None and p_val < 0.05,
                "star_y": 0.3,
            }
        )

    fda = _fig4_fda(aligned, windows, FIG4_FDA_SEED, FIG4_FDA_PERMS)

    # Cell 13: per patient x window |z| of betas vs perm distribution.
    z_rows = []
    for pid, frame in glms.items():
        key = str(pid).strip()
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            continue
        work = frame.copy()
        needed = [*FIG4_BETA_FAC, FIG4_BETA_LL]
        if any(c not in work.columns for c in needed):
            continue
        work["cumulative_days"] = pd.to_numeric(
            work["cumulative_days"], errors="coerce"
        )
        work = work.dropna(subset=["cumulative_days"])
        if work.empty:
            continue
        work["cumulative_days"] = work["cumulative_days"].astype(int)
        flag = work["is_permuted"].astype(bool)
        for window, sub in work.groupby("cumulative_days"):
            sub_flag = sub["is_permuted"].astype(bool).to_numpy()
            true = sub[~sub_flag]
            perm = sub[sub_flag]
            if true.empty or perm.empty:
                continue
            true_betas = pd.to_numeric(true.iloc[0][list(needed)], errors="coerce")
            z_vals: Dict[str, float] = {}
            for col in needed:
                t_val = pd.to_numeric(
                    pd.Series([true_betas[col]]), errors="coerce"
                ).iloc[0]
                p_dist = pd.to_numeric(perm[col], errors="coerce").dropna()
                if not np.isfinite(t_val) or len(p_dist) < 2:
                    z_vals[col] = float("nan")
                    continue
                sd = float(p_dist.std(ddof=1))
                if not np.isfinite(sd) or sd == 0:
                    z_vals[col] = float("nan")
                    continue
                z_vals[col] = float(abs((float(t_val) - float(p_dist.mean())) / sd))
            fac = np.sort(
                np.asarray(
                    [z_vals[c] for c in FIG4_BETA_FAC], dtype=float
                )
            )
            z_rows.append(
                {
                    "patient_id": key,
                    "cumulative_days": int(window),
                    "ranked_0": float(fac[0]),
                    "ranked_1": float(fac[1]),
                    "ranked_2": float(fac[2]),
                    "ll": float(z_vals[FIG4_BETA_LL]),
                }
            )
    z_frame = pd.DataFrame.from_records(z_rows)
    heat_windows = sorted(
        {int(w) for w in windows}
    )
    heat_values: List[List[Optional[float]]] = []
    heat_n: List[int] = []
    for key in ("ranked_0", "ranked_1", "ranked_2", "ll"):
        row_vals: List[Optional[float]] = []
        for window in heat_windows:
            if z_frame.empty:
                vals: List[float] = []
            else:
                vals = (
                    pd.to_numeric(
                        z_frame[z_frame["cumulative_days"] == int(window)][key],
                        errors="coerce",
                    )
                    .dropna()
                    .tolist()
                )
            finite = [float(v) for v in vals if np.isfinite(v)]
            row_vals.append(float(np.median(finite)) if finite else None)
        heat_values.append(row_vals)
    for window in heat_windows:
        if z_frame.empty:
            heat_n.append(0)
        else:
            sub = z_frame[z_frame["cumulative_days"] == int(window)]
            heat_n.append(int(sub["patient_id"].nunique()))

    panel_c = {
        "windows": windows,
        "log_x": log_x,
        "y_range": [0.0, 0.5],
        "groups": {
            "SR": {
                "label": "Super responder",
                "color": FIG4_COLORS["SR"],
                **sr_curve,
            },
            "PR": {
                "label": "Poor responder",
                "color": FIG4_COLORS["PR"],
                **pr_curve,
            },
            "chance": {
                "label": "Chance",
                "color": FIG4_COLORS["chance"],
                **chance_curve,
            },
        },
        "wilcoxon": wilcoxon,
        "fda": fda,
        "n_patients": len(per_patient),
    }
    panel_d = {
        "windows": heat_windows,
        "row_labels": list(FIG4_D_ROW_LABELS),
        "values": [
            [_json_float(v) for v in row] for row in heat_values
        ],
        "n_patients": heat_n,
        "vmin": 0.0,
        "vmax": 4.0,
    }
    return {"panel_c": panel_c, "panel_d": panel_d}


def fig4_payload(
    selected_patient_id: Optional[str],
    daily: Optional[pd.DataFrame],
    glms: Mapping[str, pd.DataFrame],
    labels: pd.DataFrame,
    patients_4b: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Assemble the Fig 4 analog payload from in-memory Step 7 frames."""
    notes = [
        "Plots follow e004 cells 7 (Cumulative_Effect), 11 (Model_Fit), "
        "and 13 (Beta_Coefs), not the PDF composite.",
        "4B WCE is the unnormalized 180 d exponential kernel on a twin axis. "
        "4C chance is the per-patient max of 100 predictor permutations; "
        "bands are mean +/- SEM (not the seaborn ci=68 bootstrap). "
        "Local PR stands in for notebook NR. X labels are actual windows "
        "(360, not 365). 4D factor rows are re-ranked by |z| per patient.",
    ]
    panel_b = None
    if daily is not None:
        panel_b = fig4_panel_b(daily)
        panel_b["patient_id"] = selected_patient_id
    cd = fig4_panels_cd(glms, labels)
    return {
        "figure": FIG4_ID,
        "artifact_daily": FIG4_ARTIFACT_DAILY,
        "artifact_glm": FIG4_ARTIFACT_GLM,
        "selected_patient_id": selected_patient_id,
        "patients_4b": patients_4b,
        "panel_b": panel_b,
        "panel_c": cd["panel_c"],
        "panel_d": cd["panel_d"],
        "notes": notes,
    }


def load_fig4_payload(patient_id: Optional[str] = None) -> Dict[str, Any]:
    """Scan Step 7 pickles and build the Fig 4 analog payload."""
    from rns_net_reorg.modeling.glm_poisson import (
        daily_ntf_clinical_path,
        poisson_therapy_glm_path,
    )

    labels: pd.DataFrame
    try:
        labels = load_outcome_labels()
    except FileNotFoundError:
        labels = pd.DataFrame()
    label_map: Dict[str, str] = {}
    if isinstance(labels, pd.DataFrame) and not labels.empty:
        id_col = "Patient ID" if "Patient ID" in labels.columns else None
        if id_col is not None and "Responder_Type" in labels.columns:
            for _, row in labels.iterrows():
                label_map[str(row[id_col]).strip()] = _responder_group(
                    row.get("Responder_Type")
                )
    patients_dir = Path(PATIENTS_DIR)
    daily_frames: Dict[str, pd.DataFrame] = {}
    glm_frames: Dict[str, pd.DataFrame] = {}
    if patients_dir.is_dir():
        for path in sorted(patients_dir.iterdir()):
            if not path.is_dir():
                continue
            pid = path.name
            daily_path = daily_ntf_clinical_path(pid)
            if daily_path.is_file():
                try:
                    frame = pd.read_pickle(daily_path)
                    if isinstance(frame, pd.DataFrame) and not frame.empty:
                        daily_frames[pid] = frame
                except Exception:
                    continue
            glm_path = poisson_therapy_glm_path(pid)
            if glm_path.is_file():
                try:
                    models = pd.read_pickle(glm_path)
                    if isinstance(models, pd.DataFrame) and not models.empty:
                        glm_frames[pid] = models
                except Exception:
                    continue
    if not daily_frames and not glm_frames:
        raise FileNotFoundError("No Step 7 Daily_NTF_Clinical/Poisson_Therapy_GLM pickles found")
    patients_4b = [
        {"patient_id": pid, "responder_type": label_map.get(pid, "Unclassified")}
        for pid in sorted(daily_frames)
    ]
    selected: Optional[str] = None
    daily: Optional[pd.DataFrame] = None
    if patients_4b:
        if patient_id is not None:
            want = str(patient_id).strip()
            if want not in daily_frames:
                raise ValueError(f"No Daily_NTF_Clinical pickle for patient {want}")
            selected = want
            daily = daily_frames[want]
        else:
            selected = patients_4b[0]["patient_id"]
            daily = daily_frames[selected]
    if not glm_frames:
        raise ValueError("No usable Poisson_Therapy_GLM rows for Fig 4C/4D")
    return fig4_payload(selected, daily, glm_frames, labels, patients_4b)
