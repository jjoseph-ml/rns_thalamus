"""Step 7: Poisson GLM of weighted-cumulative therapy dose vs NTF + CoVR."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats as sp_stats

from rns_net_reorg.batch import derive_patient_seed
from rns_net_reorg.config import DATA_ROOT, LL_DUR, PATIENTS_DIR
from rns_net_reorg.connectivity.aggregate import get_glm_dir
from rns_net_reorg.io.histograms import load_hourly_counts
from rns_net_reorg.io.npref import get_patient_implant_date
from rns_net_reorg.preproc.line_length import get_linelength_dir
from rns_net_reorg.preproc.stim_blank import StimDetectionError, excluded_filenames

logger = logging.getLogger("rns_net_reorg")

CUMUL_DAYS: Tuple[int, ...] = (0, 1, 2, 3, 4, 7, 14, 30, 90, 180, 360, 720)
N_PERMUTATIONS = 100
SELECTED_RANK = 3
FACTOR_COLUMNS = ("Fac_0", "Fac_1", "Fac_2")
LL_ALIAS = "LL_mean"
LL_MEANING = "LL_CoVR"
PREDICTORS = (LL_ALIAS, *FACTOR_COLUMNS)
N_MODEL_PARAMS = 1 + len(PREDICTORS)
MIN_COMPLETE_DAYS = N_MODEL_PARAMS + 1
WCE_KERNEL_LEN = 10000
SCHEMA_VERSION = 1
FAMILY_NAME = "Poisson"
RESPONSE_NOTE = (
    "WCE smoothing yields a fractional Poisson response; this matches the "
    "reference notebook and is not recast as a count family."
)
COHORT_PICKLE_NAME = "Cumulative_Therapy_Effects.rank_3.despiked_False.pkl"


class GLMPoissonError(ValueError):
    """Raised when Step 7 hard validation fails."""


@dataclass
class GLMPoissonResult:
    """Summary returned by the per-patient Step 7 runner."""

    patient_id: str
    daily_output: Path
    glm_output: Path
    n_days: int
    n_model_rows: int
    skipped_reason: Optional[str]
    written: bool
    seed: Optional[int]
    warnings: List[str] = field(default_factory=list)


def ntf_optimal_path(patient_id: str) -> Path:
    return PATIENTS_DIR / str(patient_id) / "rns_net_reorg" / "ntf" / f"NTF_Optimal.{patient_id}.pkl"


def ll_feat_path(patient_id: str, ll_dur: float = LL_DUR) -> Path:
    return get_linelength_dir(patient_id, ll_dur=ll_dur) / f"LL_FEAT.Pre_Trigger.{patient_id}.npz"


def daily_ntf_clinical_path(patient_id: str) -> Path:
    return get_glm_dir(patient_id) / f"Daily_NTF_Clinical.{patient_id}.pkl"


def poisson_therapy_glm_path(patient_id: str) -> Path:
    return get_glm_dir(patient_id) / f"Poisson_Therapy_GLM.{patient_id}.pkl"


def cohort_therapy_glm_path() -> Path:
    return DATA_ROOT / "rns_net_reorg" / "glm" / COHORT_PICKLE_NAME


def wce_kernel(cumul_days: int) -> np.ndarray:
    """Exponential recency-weighted kernel, normalized over WCE_KERNEL_LEN days."""
    kernel = np.exp(-np.arange(WCE_KERNEL_LEN, dtype=float) / float(cumul_days))
    return kernel / kernel.sum()


def weighted_cumulative_dose(dose: np.ndarray, cumul_days: int) -> np.ndarray:
    """Exponential recency-weighted cumulative exposure, matching the notebook."""
    values = np.asarray(dose, dtype=float)
    if int(cumul_days) <= 0:
        return values.copy()
    return np.convolve(values, wce_kernel(cumul_days), mode="full")[: len(values)]


def _parse_timestamps(values) -> pd.DatetimeIndex:
    parsed = pd.to_datetime(pd.Index(values), errors="coerce")
    return pd.DatetimeIndex(parsed, name="Timestamp")


def _blank_filenames(patient_id: str) -> pd.Index:
    try:
        return excluded_filenames(patient_id, patients_dir=PATIENTS_DIR)
    except StimDetectionError as exc:
        raise GLMPoissonError(f"Stim-detect output unusable: {exc}") from exc


def _load_ntf_time(patient_id: str, remove_blank: bool = True) -> pd.DataFrame:
    path = ntf_optimal_path(patient_id)
    if not path.is_file():
        raise GLMPoissonError(f"NTF Optimal pickle not found: {path}")
    try:
        payload = pd.read_pickle(path)
    except Exception as exc:
        raise GLMPoissonError(f"NTF Optimal pickle is unreadable: {path}") from exc
    if not isinstance(payload, dict) or "W_time" not in payload:
        raise GLMPoissonError(f"NTF Optimal pickle is missing W_time: {path}")
    rank = int(payload.get("rank", -1))
    if rank != SELECTED_RANK:
        raise GLMPoissonError(
            f"NTF Optimal rank is {rank}, expected {SELECTED_RANK} for patient {patient_id}"
        )
    w_time = payload["W_time"].copy()
    if not isinstance(w_time, pd.DataFrame):
        raise GLMPoissonError(f"NTF W_time is not a DataFrame for patient {patient_id}")
    missing = [name for name in FACTOR_COLUMNS if name not in w_time.columns]
    if missing:
        raise GLMPoissonError(f"NTF W_time missing {missing} for patient {patient_id}")
    if "Filename" not in w_time.columns:
        raise GLMPoissonError(f"NTF W_time missing Filename for patient {patient_id}")
    w_time.index = _parse_timestamps(w_time.index)
    w_time["Filename"] = w_time["Filename"].astype(str)
    if w_time.index.isna().any():
        raise GLMPoissonError(f"NTF W_time has unparseable timestamps for patient {patient_id}")
    if w_time.index.duplicated().any():
        raise GLMPoissonError(f"NTF W_time has duplicate timestamps for patient {patient_id}")
    if remove_blank:
        blanked = _blank_filenames(patient_id)
        w_time = w_time[~w_time["Filename"].isin(blanked)]
    return w_time


def _load_ll_covr(patient_id: str, remove_blank: bool = True, ll_dur: float = LL_DUR) -> pd.DataFrame:
    path = ll_feat_path(patient_id, ll_dur=ll_dur)
    if not path.is_file():
        raise GLMPoissonError(f"LL_FEAT Pre_Trigger NPZ not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as npz:
            signal = np.asarray(npz["signal"], dtype=float)
            timestamps = np.asarray(npz["clip_timestamp"])
            filenames = np.asarray(npz["clip_filename"]).astype(str)
    except Exception as exc:
        raise GLMPoissonError(f"LL_FEAT NPZ is unreadable: {path}") from exc
    if signal.ndim != 3 or signal.shape[1] < 2:
        raise GLMPoissonError(
            f"LL_FEAT signal must have shape [clip, feature, channel] with >=2 features: {path}"
        )
    if signal.shape[0] != len(timestamps) or signal.shape[0] != len(filenames):
        raise GLMPoissonError(f"LL_FEAT clip metadata is misaligned: {path}")
    ll_mean = signal[:, 0, :]
    ll_var = signal[:, 1, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        covr = np.sqrt(ll_var) / ll_mean
    clip = pd.DataFrame(
        {
            LL_ALIAS: np.nanmax(covr, axis=1),
            "Filename": filenames,
        },
        index=_parse_timestamps(timestamps),
    )
    if clip.index.isna().any():
        raise GLMPoissonError(f"LL_FEAT has unparseable timestamps for patient {patient_id}")
    if clip.index.duplicated().any():
        raise GLMPoissonError(f"LL_FEAT has duplicate timestamps for patient {patient_id}")
    if remove_blank:
        blanked = _blank_filenames(patient_id)
        clip = clip[~clip["Filename"].isin(blanked)]
    return clip


def combine_temporal_features(
    patient_id: str,
    remove_blank: bool = True,
    ll_dur: float = LL_DUR,
) -> pd.DataFrame:
    """Build the implant-relative daily NTF + CoVR + hourly-count table."""
    patient_id = str(patient_id)
    implant = get_patient_implant_date(patient_id)
    if implant is None:
        raise GLMPoissonError(f"Implant date is missing for patient {patient_id}")
    implant_ts = pd.Timestamp(datetime(implant.year, implant.month, implant.day))

    w_time = _load_ntf_time(patient_id, remove_blank=remove_blank)
    w_ll = _load_ll_covr(patient_id, remove_blank=remove_blank, ll_dur=ll_dur)
    hourly = load_hourly_counts(patient_id)

    time_ll = w_time.drop(columns=["Filename"]).reset_index()
    covr = w_ll.drop(columns=["Filename"]).reset_index()
    merged = pd.merge(time_ll, covr, on="Timestamp", how="inner")
    if merged.empty:
        raise GLMPoissonError(
            f"NTF and LL timestamps do not inner-merge for patient {patient_id}"
        )

    counts = hourly.reset_index()[["Timestamp", "episode_starts_with_rx", "long_episodes"]]
    combined = pd.concat([merged, counts], axis=0, ignore_index=True)
    combined = combined.set_index("Timestamp").sort_index()
    combined = combined.loc[combined.index >= implant_ts]
    if combined.empty:
        raise GLMPoissonError(f"No rows on or after implant date for patient {patient_id}")

    combined.index = combined.index - implant_ts
    combined.index.name = "time_since_implant"
    zero_row = combined.iloc[[0]].copy()
    zero_row.loc[:, :] = np.nan
    zero_row.index = pd.TimedeltaIndex([pd.Timedelta(0)], name="time_since_implant")
    stacked = pd.concat([zero_row, combined]).sort_index()

    daily = stacked.resample("1D").mean()
    daily["Tx_Current_Dose"] = stacked.resample("1D").sum()["episode_starts_with_rx"]
    daily["Dx_Current_LE"] = stacked.resample("1D").sum()["long_episodes"]
    daily.index.name = "time_since_implant"
    daily.attrs["ll_alias"] = LL_ALIAS
    daily.attrs["ll_meaning"] = LL_MEANING
    daily.attrs["implant_date"] = implant.isoformat()
    daily.attrs["remove_blank"] = bool(remove_blank)
    daily.attrs["patient_id"] = patient_id
    return daily


def _complete_design(frame: pd.DataFrame) -> pd.DataFrame:
    needed = list(PREDICTORS) + ["Tx_WCE_Dose"]
    complete = frame.dropna(subset=needed).copy()
    if len(complete) < MIN_COMPLETE_DAYS:
        raise GLMPoissonError(
            f"Need at least {MIN_COMPLETE_DAYS} complete days for a "
            f"{N_MODEL_PARAMS}-parameter Poisson GLM; got {len(complete)}"
        )
    for name in PREDICTORS:
        values = pd.to_numeric(complete[name], errors="coerce")
        if not np.isfinite(values).all():
            raise GLMPoissonError(f"Predictor {name} has non-finite values")
        if np.nanstd(values.to_numpy(dtype=float)) == 0:
            raise GLMPoissonError(f"Predictor {name} is constant")
        complete[name] = values
    predictor_values = complete[list(PREDICTORS)].to_numpy(dtype=float)
    design = np.column_stack(
        [np.ones(len(predictor_values)), sp_stats.zscore(predictor_values, axis=0)]
    )
    rank = int(np.linalg.matrix_rank(design))
    if rank < N_MODEL_PARAMS:
        raise GLMPoissonError(
            f"Predictors are collinear: design matrix has rank {rank} of {N_MODEL_PARAMS}"
        )
    response = pd.to_numeric(complete["Tx_WCE_Dose"], errors="coerce")
    if not np.isfinite(response).all():
        raise GLMPoissonError("Tx_WCE_Dose has non-finite values")
    complete["Tx_WCE_Dose"] = response
    return complete


def _zscore_predictors(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for name in PREDICTORS:
        out[name] = sp_stats.zscore(np.asarray(out[name], dtype=float), nan_policy="raise")
    return out


def _empty_fit_row(
    patient_id: str,
    cumul_days: int,
    is_permuted: bool,
    permutation_index: int,
    seed: int,
) -> Dict[str, Any]:
    return {
        "patient_id": str(patient_id),
        "cumulative_days": int(cumul_days),
        "is_permuted": bool(is_permuted),
        "permutation_index": int(permutation_index),
        "r2": np.nan,
        "deviance_model": np.nan,
        "deviance_null": np.nan,
        "nobs": np.nan,
        "converged": False,
        "failure_reason": "",
        "beta_LL_CoVR": np.nan,
        "beta_Fac_0": np.nan,
        "beta_Fac_1": np.nan,
        "beta_Fac_2": np.nan,
        "seed": int(seed),
        "ll_alias": LL_ALIAS,
        "ll_meaning": LL_MEANING,
        "family": FAMILY_NAME,
        "response_note": RESPONSE_NOTE,
        "schema_version": SCHEMA_VERSION,
    }


def fit_counts(frame: pd.DataFrame) -> Dict[str, Any]:
    """Fit Poisson GLM vs intercept-only null. Returns metrics keyed by covariate."""
    response = np.asarray(frame["Tx_WCE_Dose"], dtype=float)
    if (not np.isfinite(response).all()) or np.nanstd(response) == 0:
        raise GLMPoissonError("Null Poisson deviance is zero or non-finite")
    formula = "Tx_WCE_Dose ~ 1 + " + "+".join(PREDICTORS)
    model = smf.glm(formula=formula, data=frame, family=sm.families.Poisson()).fit()
    null = smf.glm(formula="Tx_WCE_Dose ~ 1", data=frame, family=sm.families.Poisson()).fit()
    null_dev = float(null.deviance)
    model_dev = float(model.deviance)
    if not np.isfinite(null_dev) or null_dev == 0:
        raise GLMPoissonError("Null Poisson deviance is zero or non-finite")
    if not np.isfinite(model_dev):
        raise GLMPoissonError("Model Poisson deviance is non-finite")
    params = model.params
    return {
        "r2": float(1.0 - model_dev / null_dev),
        "deviance_model": model_dev,
        "deviance_null": null_dev,
        "nobs": int(model.nobs),
        "converged": bool(getattr(model, "converged", True)),
        "beta_LL_CoVR": float(params[LL_ALIAS]),
        "beta_Fac_0": float(params["Fac_0"]),
        "beta_Fac_1": float(params["Fac_1"]),
        "beta_Fac_2": float(params["Fac_2"]),
    }


def _fit_row_or_nan(
    patient_id: str,
    cumul_days: int,
    is_permuted: bool,
    permutation_index: int,
    seed: int,
    frame: pd.DataFrame,
) -> Dict[str, Any]:
    row = _empty_fit_row(patient_id, cumul_days, is_permuted, permutation_index, seed)
    try:
        row.update(fit_counts(frame))
    except (ValueError, np.linalg.LinAlgError) as exc:
        row["failure_reason"] = str(exc)
        logger.warning(
            "Poisson fit failed patient=%s cumul_days=%s permuted=%s: %s",
            patient_id,
            cumul_days,
            is_permuted,
            exc,
        )
    return row


def _permute_predictors(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = frame.copy()
    order = rng.permutation(len(out))
    out.loc[:, list(PREDICTORS)] = out.iloc[order][list(PREDICTORS)].to_numpy()
    return out


def fit_therapy_windows(
    daily: pd.DataFrame,
    patient_id: str,
    seed: int,
    cumul_days: Sequence[int] = CUMUL_DAYS,
    n_permutations: int = N_PERMUTATIONS,
) -> pd.DataFrame:
    """Fit true and permuted Poisson GLMs across WCE windows."""
    rng = np.random.default_rng(int(seed))
    rows: List[Dict[str, Any]] = []
    dose = np.asarray(daily["Tx_Current_Dose"], dtype=float)

    for window in cumul_days:
        work = daily.copy()
        work["Tx_WCE_Dose"] = weighted_cumulative_dose(dose, int(window))
        complete = _complete_design(work)
        indexed = complete.copy()
        indexed["time"] = indexed.index.days
        indexed = indexed.reset_index(drop=True)
        scored = _zscore_predictors(indexed)

        rows.append(
            _fit_row_or_nan(
                patient_id,
                int(window),
                False,
                0,
                seed,
                scored,
            )
        )
        for perm_i in range(1, int(n_permutations) + 1):
            shuffled = _permute_predictors(scored, rng)
            rows.append(
                _fit_row_or_nan(
                    patient_id,
                    int(window),
                    True,
                    perm_i,
                    seed,
                    shuffled,
                )
            )
    true_rows = [row for row in rows if not row["is_permuted"]]
    if true_rows and not any(np.isfinite(row["r2"]) for row in true_rows):
        first_reason = next(
            (row["failure_reason"] for row in true_rows if row["failure_reason"]),
            "unknown error",
        )
        raise GLMPoissonError(
            f"All true Poisson GLM fits failed for patient {patient_id}: {first_reason}"
        )
    return pd.DataFrame.from_records(rows)


def _blank_true_window_warnings(models: pd.DataFrame) -> List[str]:
    if models.empty:
        return []
    true_rows = models[~models["is_permuted"].astype(bool)]
    blank_rows = true_rows[~np.isfinite(true_rows["r2"].astype(float))]
    messages: List[str] = []
    for _, row in blank_rows.iterrows():
        # Older files have no failure_reason column.
        reason = row.get("failure_reason")
        suffix = f": {reason}" if isinstance(reason, str) and reason else ""
        messages.append(f"Window {row['cumulative_days']}d true fit failed{suffix}")
    return messages


def run_poisson_glm_patient(
    patient_id: str,
    overwrite: bool = False,
    seed: Optional[int] = None,
    ll_dur: float = LL_DUR,
    n_permutations: int = N_PERMUTATIONS,
) -> GLMPoissonResult:
    """Build daily features and fit WCE Poisson GLMs for one patient."""
    patient_id = str(patient_id)
    glm_dir = get_glm_dir(patient_id)
    glm_dir.mkdir(parents=True, exist_ok=True)
    daily_path = daily_ntf_clinical_path(patient_id)
    glm_path = poisson_therapy_glm_path(patient_id)
    effective_seed = derive_patient_seed(seed, patient_id)

    if daily_path.is_file() and glm_path.is_file() and not overwrite:
        daily = pd.read_pickle(daily_path)
        models = pd.read_pickle(glm_path)
        skipped = None
        if isinstance(models, pd.DataFrame) and models.empty:
            skipped = "zero_therapy_dose"
        n_days = 0 if daily is None else len(daily)
        n_rows = 0 if not isinstance(models, pd.DataFrame) else len(models)
        logger.info("Reusing Step 7 artifacts for patient %s", patient_id)
        return GLMPoissonResult(
            patient_id=patient_id,
            daily_output=daily_path,
            glm_output=glm_path,
            n_days=n_days,
            n_model_rows=n_rows,
            skipped_reason=skipped,
            written=False,
            seed=effective_seed,
            warnings=_blank_true_window_warnings(models),
        )

    daily = combine_temporal_features(patient_id, remove_blank=True, ll_dur=ll_dur)
    daily.to_pickle(daily_path)

    dose_sum = float(np.nansum(np.asarray(daily["Tx_Current_Dose"], dtype=float)))
    if dose_sum == 0:
        empty = pd.DataFrame()
        empty.to_pickle(glm_path)
        logger.info("Skipping Poisson GLM for %s: Tx_Current_Dose sums to 0", patient_id)
        return GLMPoissonResult(
            patient_id=patient_id,
            daily_output=daily_path,
            glm_output=glm_path,
            n_days=len(daily),
            n_model_rows=0,
            skipped_reason="zero_therapy_dose",
            written=True,
            seed=effective_seed,
        )

    models = fit_therapy_windows(
        daily,
        patient_id,
        seed=effective_seed,
        n_permutations=n_permutations,
    )
    models.to_pickle(glm_path)
    logger.info(
        "Wrote Step 7 Poisson GLM for %s: days=%s rows=%s seed=%s",
        patient_id,
        len(daily),
        len(models),
        effective_seed,
    )
    return GLMPoissonResult(
        patient_id=patient_id,
        daily_output=daily_path,
        glm_output=glm_path,
        n_days=len(daily),
        n_model_rows=len(models),
        skipped_reason=None,
        written=True,
        seed=effective_seed,
        warnings=_blank_true_window_warnings(models),
    )


def concat_cohort_results(patient_ids: Sequence[str], overwrite: bool = True) -> Path:
    """Concatenate successful per-patient GLM rows into the cohort pickle."""
    frames = []
    for patient_id in patient_ids:
        path = poisson_therapy_glm_path(patient_id)
        if not path.is_file():
            continue
        frame = pd.read_pickle(path)
        if isinstance(frame, pd.DataFrame) and not frame.empty:
            frames.append(frame)
    out_path = cohort_therapy_glm_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise GLMPoissonError("No successful Step 7 patient GLM tables to concatenate")
    combined = pd.concat(frames, axis=0, ignore_index=True)
    if overwrite or not out_path.is_file():
        combined.to_pickle(out_path)
    return out_path
