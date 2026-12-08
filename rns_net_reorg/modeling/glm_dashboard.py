"""Build JSON-safe Poisson GLM dashboard payloads from Step 7 pickles."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats as sp_stats

from rns_net_reorg.modeling.glm_poisson import (
    CUMUL_DAYS,
    GLMPoissonError,
    PREDICTORS,
    _complete_design,
    _zscore_predictors,
    wce_kernel,
    weighted_cumulative_dose,
)

DAILY_REQUIRED_COLUMNS = (
    "LL_mean",
    "Fac_0",
    "Fac_1",
    "Fac_2",
    "Tx_Current_Dose",
    "Dx_Current_LE",
)
GLM_REQUIRED_COLUMNS = (
    "cumulative_days",
    "is_permuted",
    "r2",
    "deviance_model",
    "deviance_null",
    "nobs",
    "converged",
    "beta_LL_CoVR",
    "beta_Fac_0",
    "beta_Fac_1",
    "beta_Fac_2",
)
BETA_KEYS = ("LL_CoVR", "Fac_0", "Fac_1", "Fac_2")
BETA_COLUMNS = {
    "LL_CoVR": "beta_LL_CoVR",
    "Fac_0": "beta_Fac_0",
    "Fac_1": "beta_Fac_1",
    "Fac_2": "beta_Fac_2",
}
ZERO_THERAPY_MESSAGE = (
    "Step 7 skipped Poisson GLM because therapy-triggering episode counts "
    "sum to zero. Daily series are not modeled."
)
KERNEL_MAX_POINTS = 100
KERNEL_MAX_DAYS = 1000


class GLMDashboardError(ValueError):
    """Raised when Step 7 artifacts cannot be turned into a dashboard payload."""


def sanitize_json(obj: Any) -> Any:
    """Replace non-finite numbers with None so JSON stays JavaScript-safe."""
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        if not np.isfinite(value):
            return None
        return value
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(key): sanitize_json(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if pd.isna(obj):
        return None
    return obj


def build_therapy_glm_dashboard_payload(
    daily: pd.DataFrame,
    glm: pd.DataFrame,
    patient_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Convert Step 7 daily + GLM frames into a JSON-safe dashboard payload."""
    _validate_daily(daily)
    if not isinstance(glm, pd.DataFrame):
        raise GLMDashboardError("Poisson GLM artifact is not a DataFrame")
    if glm.empty:
        return sanitize_json(_empty_zero_therapy_payload(daily, patient_id))

    _validate_glm_schema(glm)
    for window in CUMUL_DAYS:
        _true_row(glm, int(window))
    dose = _numeric_series(daily["Tx_Current_Dose"], "Tx_Current_Dose")
    implant_ts = _implant_timestamp(daily)
    patient = str(patient_id or daily.attrs.get("patient_id") or "")
    windows_data: Dict[str, Dict[str, Any]] = {}
    for window in CUMUL_DAYS:
        windows_data[str(window)] = _window_payload(
            daily, glm, dose, int(window)
        )

    available_windows = [
        int(item["window"])
        for item in windows_data.values()
        if item.get("available") and _is_finite(item.get("r2"))
    ]
    if not available_windows:
        raise GLMDashboardError(
            "No WCE window has a finite true R² and valid permutation statistics"
        )
    default_window = max(
        available_windows,
        key=lambda window: float(windows_data[str(window)]["r2"]),
    )
    timeline = _timeline_payload(daily, dose, implant_ts)
    payload = {
        "available": True,
        "reason": None,
        "message": None,
        "metadata": {
            "patient_id": patient,
            "implant_date": implant_ts.strftime("%Y-%m-%d"),
            "n_days": int(len(daily)),
            "n_complete_days": int(_complete_mask(daily).sum()),
            "start_date": timeline["dates"][0] if timeline["dates"] else None,
            "end_date": timeline["dates"][-1] if timeline["dates"] else None,
            "windows": [int(w) for w in CUMUL_DAYS],
            "default_window": int(default_window),
        },
        "timeline": timeline,
        "trajectories": _trajectory_payload(windows_data),
        "windows_data": windows_data,
    }
    return sanitize_json(payload)


def _empty_zero_therapy_payload(
    daily: pd.DataFrame, patient_id: Optional[str]
) -> Dict[str, Any]:
    implant_ts = _implant_timestamp(daily)
    patient = str(patient_id or daily.attrs.get("patient_id") or "")
    return {
        "available": False,
        "reason": "zero_therapy_dose",
        "message": ZERO_THERAPY_MESSAGE,
        "metadata": {
            "patient_id": patient,
            "implant_date": implant_ts.strftime("%Y-%m-%d"),
            "n_days": int(len(daily)),
            "n_complete_days": int(_complete_mask(daily).sum()),
            "windows": [int(w) for w in CUMUL_DAYS],
            "default_window": None,
        },
        "timeline": None,
        "trajectories": None,
        "windows_data": None,
    }


def _validate_daily(daily: pd.DataFrame) -> None:
    if not isinstance(daily, pd.DataFrame):
        raise GLMDashboardError("Daily NTF clinical artifact is not a DataFrame")
    if daily.empty:
        raise GLMDashboardError("Daily NTF clinical table is empty")
    missing = [name for name in DAILY_REQUIRED_COLUMNS if name not in daily.columns]
    if missing:
        raise GLMDashboardError(
            f"Daily NTF clinical table is missing columns: {missing}"
        )
    if "implant_date" not in daily.attrs or daily.attrs.get("implant_date") in (None, ""):
        raise GLMDashboardError("Daily NTF clinical table is missing implant_date")
    if not isinstance(daily.index, pd.TimedeltaIndex):
        raise GLMDashboardError(
            "Daily NTF clinical index must be a TimedeltaIndex of days since implant"
        )


def _validate_glm_schema(glm: pd.DataFrame) -> None:
    missing = [name for name in GLM_REQUIRED_COLUMNS if name not in glm.columns]
    if missing:
        raise GLMDashboardError(f"Poisson GLM table is missing columns: {missing}")


def _implant_timestamp(daily: pd.DataFrame) -> pd.Timestamp:
    try:
        stamp = pd.Timestamp(daily.attrs["implant_date"])
    except Exception as exc:
        raise GLMDashboardError("Daily implant_date is unparseable") from exc
    if pd.isna(stamp):
        raise GLMDashboardError("Daily implant_date is unparseable")
    return stamp.normalize()


def _complete_mask(daily: pd.DataFrame) -> pd.Series:
    return ~daily[list(PREDICTORS) + ["Tx_Current_Dose"]].isna().any(axis=1)


def _numeric_series(series: pd.Series, name: str) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if values.size == 0:
        raise GLMDashboardError(f"{name} is empty")
    return values


def _finite(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def _is_finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _true_row(glm: pd.DataFrame, window: int) -> pd.Series:
    subset = glm[glm["cumulative_days"] == window]
    if subset.empty:
        raise GLMDashboardError(f"Poisson GLM is missing window {window}")
    true_rows = subset[~subset["is_permuted"].astype(bool)]
    if len(true_rows) != 1:
        raise GLMDashboardError(
            f"Poisson GLM must have exactly one true row for window {window}; "
            f"got {len(true_rows)}"
        )
    return true_rows.iloc[0]


def _perm_rows(glm: pd.DataFrame, window: int) -> pd.DataFrame:
    subset = glm[glm["cumulative_days"] == window]
    return subset[subset["is_permuted"].astype(bool)].copy()


def _kernel_payload(window: int) -> Dict[str, Any]:
    if int(window) <= 0:
        return {
            "window": 0,
            "half_life": 0.0,
            "ninety_pct": 0.0,
            "k_days": [0],
            "k_weights": [1.0],
        }
    half_life = float(window) * float(np.log(2.0))
    ninety_pct = float(window) * float(np.log(10.0))
    max_k_days = min(int(window * 3.5), KERNEL_MAX_DAYS)
    k_days = np.arange(max_k_days + 1, dtype=float)
    k_vals = wce_kernel(window)[: max_k_days + 1]
    if len(k_days) > KERNEL_MAX_POINTS:
        step = max(len(k_days) // KERNEL_MAX_POINTS, 1)
        k_days = k_days[::step]
        k_vals = k_vals[::step]
    return {
        "window": int(window),
        "half_life": float(half_life),
        "ninety_pct": float(ninety_pct),
        "k_days": [int(v) for v in k_days],
        "k_weights": [float(v) for v in k_vals],
    }


def _fit_true_window(daily: pd.DataFrame, dose: np.ndarray, window: int) -> Dict[str, Any]:
    work = daily.copy()
    work["Tx_WCE_Dose"] = weighted_cumulative_dose(dose, int(window))
    try:
        complete = _complete_design(work)
        z_df = _zscore_predictors(complete)
        formula = "Tx_WCE_Dose ~ 1 + " + "+".join(PREDICTORS)
        model = smf.glm(formula=formula, data=z_df, family=sm.families.Poisson()).fit()
    except GLMPoissonError as exc:
        raise GLMDashboardError(str(exc)) from exc
    except Exception as exc:
        raise GLMDashboardError(
            f"True Poisson GLM refit failed for window {window}"
        ) from exc
    pred_y = np.asarray(model.predict(z_df), dtype=float)
    obs_y = np.asarray(z_df["Tx_WCE_Dose"], dtype=float)
    if np.std(pred_y) > 0 and np.std(obs_y) > 0:
        corr_val, _ = sp_stats.pearsonr(obs_y, pred_y)
    else:
        corr_val = 0.0
    implant_ts = _implant_timestamp(daily)
    comp_days = [int(td.days) for td in z_df.index]
    comp_dates = [
        (implant_ts + td).strftime("%Y-%m-%d") for td in z_df.index
    ]
    return {
        "intercept": float(model.params["Intercept"]),
        "comp_days": comp_days,
        "comp_dates": comp_dates,
        "observed": [float(v) for v in obs_y],
        "predicted": [float(v) for v in pred_y],
        "corr_r": float(corr_val),
        "aic": float(model.aic),
    }


def _beta_null_intervals(perm_rows: pd.DataFrame) -> Optional[Dict[str, Dict[str, float]]]:
    intervals: Dict[str, Dict[str, float]] = {}
    for key, column in BETA_COLUMNS.items():
        finite = _finite(perm_rows[column]) if column in perm_rows.columns else np.array([])
        if finite.size == 0:
            return None
        intervals[key] = {
            "p05": float(np.percentile(finite, 5)),
            "p50": float(np.percentile(finite, 50)),
            "p95": float(np.percentile(finite, 95)),
        }
    return intervals


def _window_payload(
    daily: pd.DataFrame,
    glm: pd.DataFrame,
    dose: np.ndarray,
    window: int,
) -> Dict[str, Any]:
    true_row = _true_row(glm, window)
    perm_rows = _perm_rows(glm, window)
    n_total = int(len(perm_rows))
    perm_r2 = _finite(perm_rows["r2"]) if "r2" in perm_rows.columns else np.array([])
    n_valid = int(perm_r2.size)
    true_r2 = _optional_float(true_row["r2"])
    raw_reason = true_row.get("failure_reason")
    if raw_reason is None or pd.isna(raw_reason):
        failure_reason = None
    else:
        text = str(raw_reason).strip()
        failure_reason = text or None
    perm_intervals = _beta_null_intervals(perm_rows)
    base = {
        "window": int(window),
        "available": False,
        "r2": true_r2,
        "failure_reason": failure_reason,
        "deviance_model": _optional_float(true_row["deviance_model"]),
        "deviance_null": _optional_float(true_row["deviance_null"]),
        "deviance_diff": None,
        "nobs": _optional_int(true_row["nobs"]),
        "converged": bool(true_row["converged"]),
        "p_val": None,
        "n_permutations_valid": n_valid,
        "n_permutations_total": n_total,
        "betas": None,
        "rate_ratios": None,
        "perm_r2_values": [float(v) for v in perm_r2],
        "perm_r2_p95": None,
        "perm_r2_max": None,
        "perm_betas_ci": None,
        "kernel": _kernel_payload(window),
        "fitted": None,
    }
    if true_r2 is None or n_valid == 0 or perm_intervals is None:
        return base
    if _is_finite(true_row["deviance_model"]) and _is_finite(true_row["deviance_null"]):
        base["deviance_diff"] = float(true_row["deviance_null"]) - float(
            true_row["deviance_model"]
        )
    p_val = (1.0 + float(np.sum(perm_r2 >= true_r2))) / (1.0 + float(n_valid))
    betas = {}
    rate_ratios = {}
    for key, column in BETA_COLUMNS.items():
        beta = _optional_float(true_row[column])
        betas[key] = beta
        rate_ratios[key] = None if beta is None else float(np.exp(beta))
    if any(value is None for value in betas.values()):
        return base
    base.update(
        {
            "available": True,
            "p_val": float(p_val),
            "betas": betas,
            "rate_ratios": rate_ratios,
            "perm_r2_p95": float(np.percentile(perm_r2, 95)),
            "perm_r2_max": float(np.max(perm_r2)),
            "perm_betas_ci": perm_intervals,
            "fitted": _fit_true_window(daily, dose, window),
        }
    )
    return base


def _optional_float(value: Any) -> Optional[float]:
    if not _is_finite(value):
        return None
    return float(value)


def _optional_int(value: Any) -> Optional[int]:
    if not _is_finite(value):
        return None
    return int(value)


def _nullable_list(values: Sequence[Any]) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for value in values:
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            out.append(None)
        elif pd.isna(value):
            out.append(None)
        else:
            try:
                number = float(value)
            except (TypeError, ValueError):
                out.append(None)
                continue
            out.append(None if not np.isfinite(number) else number)
    return out


def _timeline_payload(
    daily: pd.DataFrame, dose: np.ndarray, implant_ts: pd.Timestamp
) -> Dict[str, Any]:
    days = [int(td.days) for td in daily.index]
    dates = [(implant_ts + td).strftime("%Y-%m-%d") for td in daily.index]
    wce = {
        str(window): [float(v) for v in weighted_cumulative_dose(dose, int(window))]
        for window in CUMUL_DAYS
    }
    complete = [bool(flag) for flag in _complete_mask(daily)]
    return {
        "days": days,
        "dates": dates,
        "tx_dose": _nullable_list(dose),
        "dx_le": _nullable_list(daily["Dx_Current_LE"]),
        "fac_0": _nullable_list(daily["Fac_0"]),
        "fac_1": _nullable_list(daily["Fac_1"]),
        "fac_2": _nullable_list(daily["Fac_2"]),
        "ll_covr": _nullable_list(daily["LL_mean"]),
        "is_complete": complete,
        "wce_smoothed": wce,
    }


def _trajectory_payload(windows_data: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    windows = [int(w) for w in CUMUL_DAYS]
    true_r2 = []
    null_p05 = []
    null_p50 = []
    null_p95 = []
    null_max = []
    betas = {key: [] for key in BETA_KEYS}
    for window in windows:
        item = windows_data[str(window)]
        if not item.get("available"):
            true_r2.append(None)
            null_p05.append(None)
            null_p50.append(None)
            null_p95.append(None)
            null_max.append(None)
            for key in BETA_KEYS:
                betas[key].append(None)
            continue
        perm_r2 = np.asarray(item["perm_r2_values"], dtype=float)
        true_r2.append(item["r2"])
        null_p05.append(float(np.percentile(perm_r2, 5)))
        null_p50.append(float(np.percentile(perm_r2, 50)))
        null_p95.append(item["perm_r2_p95"])
        null_max.append(item["perm_r2_max"])
        for key in BETA_KEYS:
            betas[key].append(item["betas"][key])
    return {
        "windows": windows,
        "true_r2": true_r2,
        "null_p05": null_p05,
        "null_p50": null_p50,
        "null_p95": null_p95,
        "null_max": null_max,
        "betas": betas,
    }
