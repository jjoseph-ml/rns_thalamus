"""Step 6: non-negative tensor factorization of pre-trigger PLV."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr

from rns_net_reorg.batch import derive_patient_seed
from rns_net_reorg.config import PATIENTS_DIR
from rns_net_reorg.connectivity.plv import EPOCH_PRE_TRIGGER, get_connectivity_dir
from rns_net_reorg.io.npref import get_patient_implant_date
from rns_net_reorg.io.reference_db import read_ntf_clip_windows
from rns_net_reorg.tensor_tools.optimize import ncp_nnlds
from rns_net_reorg.tensor_tools.optimize._betadiv import calc_cost
from rns_net_reorg.tensor_tools.tensors import KTensor

logger = logging.getLogger("rns_net_reorg")

NTF_RANKS = (2, 3, 4, 5, 6)
SELECTED_RANK = 3
N_FOLD = 10
N_FULL = 50
N_FREQ = 25
N_PAIR = 6
SCHEMA_VERSION = 1
STABILITY_N = 10
STABILITY_WARN = 0.90
REQUIRED_KEYS = (
    "signal",
    "freqs",
    "clip_filename",
    "clip_timestamp",
    "pair_label",
    "axis_ord",
    "epoch",
    "despiked",
    "trigger_filter",
)
NTF_DICT = {"beta": 1, "init": "rand"}
FIT_DICT = {
    "method": "β-Divergence",
    "tol": 1e-4,
    "min_iter": 1,
    "max_iter": 4000,
    "verbose": False,
}
FACTOR_COLUMNS = ("Fac_0", "Fac_1", "Fac_2")
_BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def default_ntf_workers() -> int:
    """Return a computer-friendly default worker count for parallel NTF fits."""
    cpus = os.cpu_count() or 1
    if cpus <= 2:
        return 1
    if cpus <= 4:
        return cpus - 1
    return min(16, cpus - 2)


def _resolve_workers(workers: Optional[int]) -> int:
    if workers is None:
        return default_ntf_workers()
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be an int >= 1, got {workers!r}")
    return workers


def _warn_blas_oversubscription(workers: int) -> None:
    if workers <= 1:
        return
    unpinned = [
        f"{name}={os.environ.get(name)!r}"
        for name in _BLAS_THREAD_VARS
        if os.environ.get(name) != "1"
    ]
    if unpinned:
        logger.warning(
            "NTF running with workers=%s while BLAS thread variables are not pinned to '1' (%s); "
            "this may oversubscribe CPU threads",
            workers,
            ", ".join(unpinned),
        )


def _map_tasks(task, tasks, workers: int):
    if workers == 1:
        for args in tasks:
            yield task(args)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(task, tasks)


# Intentional deviation from the reference NTF, which required one montage
# with no date window. Per-patient windows are stored in state.sqlite3
# (ntf_clip_windows) rather than hard-coded here. Other views still read the
# complete PLV tensor.
@dataclass(frozen=True)
class NTFClipWindow:
    """Inclusive calendar window relative to Date_First_Implant."""

    start_offset_days: int
    end_years: Optional[int] = None


class MixedMontageError(ValueError):
    """Raised when retained clips do not share one pair-label row."""


class NTFSelectionError(ValueError):
    """Raised when no valid rank-3 model remains."""


class NTFValidationError(ValueError):
    """Raised when a hard numerical validation check fails."""


@dataclass
class PLVTensor:
    """Filtered Step 5c pre-trigger PLV cube and aligned metadata."""

    signal: np.ndarray
    freqs: np.ndarray
    clip_filename: np.ndarray
    clip_timestamp: np.ndarray
    pair_label: np.ndarray
    n_input: int
    n_dropped: int
    source_path: Path


@dataclass
class NTFRunResult:
    """Summary returned by the Step 6 patient runner."""

    patient_id: str
    n_input: int
    n_retained: int
    n_dropped: int
    outputs: Dict[str, Path]
    actions: Dict[str, str]
    elapsed_sec: float
    warnings: List[str] = field(default_factory=list)
    skipped_reason: Optional[str] = None
    seed: Optional[int] = None


def get_ntf_dir(patient_id: str) -> Path:
    """Return the per-patient NTF output directory."""
    return PATIENTS_DIR / str(patient_id) / "rns_net_reorg" / "ntf"


def plv_pretrigger_path(patient_id: str) -> Path:
    """Return the Step 5c non-despiked pre-trigger PLV tensor path."""
    return get_connectivity_dir(patient_id) / f"PLV.Pre_Trigger.{patient_id}.npz"


def ntf_paths(patient_id: str) -> Dict[str, Path]:
    """Return Step 6 artifact paths for one patient."""
    ntf_dir = get_ntf_dir(patient_id)
    return {
        "dir": ntf_dir,
        "xval": ntf_dir / f"NTF.{patient_id}.XVAL.pkl",
        "full": ntf_dir / f"NTF.{patient_id}.FULL.pkl",
        "optimal": ntf_dir / f"NTF_Optimal.{patient_id}.pkl",
        "validation_json": ntf_dir / f"NTF.Validation.{patient_id}.json",
        "validation_png": ntf_dir / f"NTF.Validation.{patient_id}.png",
        "log": ntf_dir / f"NTF.{patient_id}.log",
    }


def _as_text(value: Any) -> str:
    array = np.asarray(value)
    if array.shape == ():
        item = array.item()
    else:
        item = np.asarray(value).reshape(-1)[0]
    if isinstance(item, bytes):
        return item.decode("utf-8")
    return str(item)


def _as_bool(value: Any) -> bool:
    array = np.asarray(value)
    item = array.item() if array.shape == () else array.reshape(-1)[0]
    return bool(item)


def _naive_midnight(value) -> pd.Timestamp:
    parsed = pd.Timestamp(value)
    return pd.Timestamp(datetime(parsed.year, parsed.month, parsed.day))


def _clip_window_mask(
    timestamps: np.ndarray, patient_id: str, window: NTFClipWindow
) -> np.ndarray:
    """Keep clips whose calendar date falls in the patient NTF window."""
    implant = get_patient_implant_date(patient_id)
    if implant is None:
        raise ValueError(f"Implant date is missing for patient {patient_id}")
    parsed = pd.to_datetime(pd.Index(timestamps), errors="coerce")
    if parsed.isna().any():
        raise ValueError(
            f"clip timestamps include unparseable values for patient {patient_id}"
        )
    implant_ts = _naive_midnight(implant)
    start_ts = implant_ts + pd.Timedelta(days=int(window.start_offset_days))
    days = pd.DatetimeIndex(parsed).normalize()
    keep = np.asarray(days >= start_ts, dtype=bool)
    if window.end_years is not None:
        end_ts = implant_ts + pd.DateOffset(years=int(window.end_years))
        keep &= np.asarray(days <= end_ts, dtype=bool)
    n_drop = int((~keep).sum())
    if n_drop:
        logger.info(
            "NTF window patient=%s dropped=%s retained=%s start=%s end_years=%s",
            patient_id,
            n_drop,
            int(keep.sum()),
            start_ts.date(),
            window.end_years,
        )
    return keep


def _majority_pair_label_mask(pair_label: np.ndarray) -> np.ndarray:
    """Keep clips sharing the unique most-common pair-label row."""
    keys = [tuple(row.tolist()) for row in np.asarray(pair_label)]
    counts: Dict[Tuple[str, ...], int] = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    max_count = max(counts.values())
    winners = [key for key, n in counts.items() if n == max_count]
    if len(winners) != 1:
        raise MixedMontageError(
            "retained clips have mixed pair labels; NTF requires one montage"
        )
    winner = winners[0]
    keep = np.array([key == winner for key in keys], dtype=bool)
    n_drop = int((~keep).sum())
    if n_drop:
        logger.info(
            "NTF majority montage dropped=%s retained=%s",
            n_drop,
            int(keep.sum()),
        )
    return keep


def load_plv_tensor(path: Path | str, patient_id: Optional[str] = None) -> PLVTensor:
    """Load and validate a Step 5c pre-trigger PLV NPZ for NTF."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Step 5c PLV tensor not found: {path}")

    with np.load(path, allow_pickle=False) as npz:
        missing = [key for key in REQUIRED_KEYS if key not in npz.files]
        if missing:
            raise ValueError(f"PLV tensor missing fields {missing}: {path}")
        payload = {key: npz[key] for key in npz.files}

    signal = np.asarray(payload["signal"], dtype=float)
    if signal.ndim != 3 or signal.shape[1:] != (N_FREQ, N_PAIR):
        raise ValueError(
            f"expected signal shape [N, {N_FREQ}, {N_PAIR}], got {signal.shape}"
        )
    n_clip = signal.shape[0]
    freqs = np.asarray(payload["freqs"], dtype=float)
    if freqs.shape != (N_FREQ,):
        raise ValueError(f"expected freqs shape ({N_FREQ},), got {freqs.shape}")

    filenames = np.asarray(payload["clip_filename"]).astype(str).reshape(-1)
    timestamps = np.asarray(payload["clip_timestamp"]).astype(str).reshape(-1)
    pair_label = np.asarray(payload["pair_label"]).astype(str)
    if filenames.shape != (n_clip,) or timestamps.shape != (n_clip,):
        raise ValueError("clip filename/timestamp length does not match signal")
    if pair_label.shape != (n_clip, N_PAIR):
        raise ValueError(
            f"expected pair_label shape [{n_clip}, {N_PAIR}], got {pair_label.shape}"
        )

    axis_ord = tuple(str(item) for item in np.asarray(payload["axis_ord"]).tolist())
    if axis_ord != ("clip", "wavelet", "pair"):
        raise ValueError(f"unexpected axis_ord {axis_ord}")
    epoch = _as_text(payload["epoch"])
    if epoch != EPOCH_PRE_TRIGGER:
        raise ValueError(f"NTF requires epoch={EPOCH_PRE_TRIGGER}, got {epoch}")
    if _as_bool(payload["despiked"]):
        raise ValueError("NTF requires non-despiked PLV")
    trigger = _as_text(payload["trigger_filter"])
    if trigger != "Scheduled":
        raise ValueError(f"NTF requires Scheduled clips, got {trigger}")

    good_clip = ~np.isnan(signal).any(axis=(1, 2))
    signal = signal[good_clip]
    filenames = filenames[good_clip]
    timestamps = timestamps[good_clip]
    pair_label = pair_label[good_clip]
    if signal.shape[0] == 0:
        raise ValueError(f"no finite clips remain in {path}")

    window: Optional[NTFClipWindow] = None
    if patient_id is not None:
        windows = read_ntf_clip_windows()
        row = windows.get(str(patient_id))
        if row is not None:
            window = NTFClipWindow(start_offset_days=row[0], end_years=row[1])
    if window is not None:
        keep = _clip_window_mask(timestamps, str(patient_id), window)
        signal = signal[keep]
        filenames = filenames[keep]
        timestamps = timestamps[keep]
        pair_label = pair_label[keep]
        if signal.shape[0] == 0:
            raise ValueError(f"no clips remain in NTF window for patient {patient_id}")
        if not np.all(pair_label == pair_label[0]):
            keep = _majority_pair_label_mask(pair_label)
            signal = signal[keep]
            filenames = filenames[keep]
            timestamps = timestamps[keep]
            pair_label = pair_label[keep]
            if signal.shape[0] == 0:
                raise ValueError(
                    f"no clips remain after majority montage for patient {patient_id}"
                )

    canonical = pair_label[0]
    if not np.all(pair_label == canonical):
        raise MixedMontageError(
            "retained clips have mixed pair labels; NTF requires one montage"
        )

    return PLVTensor(
        signal=signal,
        freqs=freqs,
        clip_filename=filenames,
        clip_timestamp=timestamps,
        pair_label=canonical,
        n_input=n_clip,
        n_dropped=n_clip - int(signal.shape[0]),
        source_path=path,
    )


def child_random_state(seed: Optional[int], *parts: int) -> Optional[np.random.RandomState]:
    """Return a deterministic RandomState derived from a parent seed."""
    if seed is None:
        return None
    sequence = np.random.SeedSequence((int(seed),) + tuple(int(part) for part in parts))
    generated = sequence.generate_state(1, dtype=np.uint32)[0]
    return np.random.RandomState(int(generated))


def gen_folds(
    n_obs: int,
    n_fold: int = N_FOLD,
    rng: Optional[np.random.RandomState] = None,
) -> List[np.ndarray]:
    """Split every observation into ``n_fold`` test folds."""
    if n_obs < n_fold:
        raise ValueError(f"need at least {n_fold} clips for XVAL, got {n_obs}")
    if rng is None:
        perm = np.random.permutation(n_obs)
    else:
        perm = rng.permutation(n_obs)
    return [np.asarray(fold, dtype=int) for fold in np.array_split(perm, n_fold)]


def l1_normalize_absorb_time(weights: KTensor) -> KTensor:
    """L1-normalize all modes and absorb scale into the time mode."""
    rank = weights.rank
    scale = np.ones(rank, dtype=float)
    for mode in range(3):
        true_l1 = np.linalg.norm(weights.factors[mode], axis=0, ord=1)
        guarded_l1 = np.where(true_l1 == 0, 1.0, true_l1)
        weights.factors[mode] = weights.factors[mode] / guarded_l1
        scale *= true_l1
    weights.factors[0] = weights.factors[0] * scale
    return weights


def reconstruct_from_factors(
    w_time: np.ndarray,
    w_freq: np.ndarray,
    w_conn: np.ndarray,
) -> np.ndarray:
    """Rebuild a clip × frequency × pair tensor from CP factors."""
    return np.einsum("tr,fr,pr->tfp", w_time, w_freq, w_conn)


def compute_metrics(weights: KTensor, tensor: np.ndarray) -> Dict[str, float]:
    """Return reconstruction RSS, AIC, BIC, Pearson r, and KL cost."""
    reconstructed = weights.full()
    residual = reconstructed - tensor
    rss = float(np.nansum(residual**2))
    size = float(reconstructed.size)
    rank = int(weights.rank)
    n_params = rank * int(np.sum(reconstructed.shape))
    if rss <= 0 or size <= n_params + 1:
        aic = float("nan")
        bic = float("nan")
    else:
        log_term = size * np.log(rss / size)
        aic = float(
            log_term
            + 2 * n_params
            + (2 * n_params * (n_params + 1)) / (size - n_params - 1)
        )
        bic = float(log_term + n_params * np.log(size))
    flat_hat = reconstructed.reshape(-1)
    flat_obs = tensor.reshape(-1)
    finite = np.isfinite(flat_hat) & np.isfinite(flat_obs)
    if finite.sum() < 2:
        corr = float("nan")
    else:
        corr = float(pearsonr(flat_hat[finite], flat_obs[finite])[0])
    kl = float(calc_cost(tensor, reconstructed, beta=1))
    return {"RSS": rss, "AIC": aic, "BIC": bic, "R": corr, "KL": kl}


def fit_ntf(
    tensor: np.ndarray,
    rank: int,
    random_state: Optional[np.random.RandomState] = None,
    fixed_axes: Optional[List[int]] = None,
    preset_factors: Optional[KTensor] = None,
    fit_dict: Optional[dict] = None,
) -> Any:
    """Fit one NCP model, optionally freezing frequency and connection modes."""
    rank = int(rank)
    options = dict(FIT_DICT)
    if fit_dict:
        options.update(fit_dict)
    model = ncp_nnlds.init_model(
        tensor,
        rank=rank,
        NTF_dict=dict(NTF_DICT),
        REG_dict=None,
        LDS_dict=None,
        exog_input=None,
        random_state=random_state,
    )
    if preset_factors is not None:
        model.model_param["NTF"]["W"].factors[1] = np.array(
            preset_factors.factors[1], copy=True
        )
        model.model_param["NTF"]["W"].factors[2] = np.array(
            preset_factors.factors[2], copy=True
        )
    model = ncp_nnlds.model_update(
        tensor,
        model,
        exog_input=None,
        fixed_axes=list(fixed_axes or []),
        mask=np.ones_like(tensor, dtype=bool),
        fit_dict=options,
    )
    return model


def _xval_task(args: Tuple[np.ndarray, List[np.ndarray], int, int, Optional[int], Optional[dict]]) -> Dict[str, Any]:
    signal, folds, rank, fold_index, seed, fit_dict = args
    cost_train = float("nan")
    cost_test = float("nan")
    weights = None
    error: Optional[str] = None
    try:
        test_idx = folds[fold_index]
        train_idx = np.concatenate(
            [folds[index] for index in range(len(folds)) if index != fold_index]
        )
        train = signal[train_idx]
        test = signal[test_idx]
        train_model = fit_ntf(
            train,
            rank,
            random_state=child_random_state(seed, 1, rank, fold_index),
            fit_dict=fit_dict,
        )
        cost_train = float(train_model.status["obj"])
        test_model = fit_ntf(
            test,
            rank,
            random_state=child_random_state(seed, 1, rank, fold_index, 1),
            fixed_axes=[1, 2],
            preset_factors=train_model.model_param["NTF"]["W"],
            fit_dict=fit_dict,
        )
        cost_test = float(test_model.status["obj"])
        weights = test_model.model_param["NTF"]["W"]
    except Exception as exc:
        error = str(exc)
    return {
        "RANK": rank,
        "FOLD": fold_index,
        "COST_TRAIN": cost_train,
        "COST_TEST": cost_test,
        "W": weights,
        "error": error,
    }


def run_xval(
    signal: np.ndarray,
    seed: Optional[int] = None,
    ranks: Sequence[int] = NTF_RANKS,
    n_fold: int = N_FOLD,
    fit_dict: Optional[dict] = None,
    workers: Optional[int] = None,
    *,
    _warn_blas: bool = True,
) -> Tuple[pd.DataFrame, Optional[float], Optional[str]]:
    """Run diagnostic XVAL over ranks and folds."""
    n_workers = _resolve_workers(workers)
    n_obs = int(signal.shape[0])
    if n_obs < n_fold:
        reason = f"n_obs={n_obs} < {n_fold} folds"
        logger.info("Skipping XVAL (%s)", reason)
        return pd.DataFrame(), None, reason

    if _warn_blas:
        _warn_blas_oversubscription(n_workers)

    rng = child_random_state(seed, 0)
    folds = gen_folds(n_obs, n_fold=n_fold, rng=rng)
    tasks = [
        (signal, folds, int(rank), fold_index, seed, fit_dict)
        for rank in ranks
        for fold_index in range(n_fold)
    ]
    records: List[Dict[str, Any]] = []
    for item in _map_tasks(_xval_task, tasks, n_workers):
        error = item.pop("error")
        if error is not None:
            logger.warning(
                "XVAL rank=%s fold=%s failed: %s", item["RANK"], item["FOLD"], error
            )
        else:
            logger.info(
                "XVAL rank=%s fold=%s train_kl=%.4g test_kl=%.4g",
                item["RANK"],
                item["FOLD"],
                item["COST_TRAIN"],
                item["COST_TEST"],
            )
        records.append(item)
    table = pd.DataFrame.from_records(records)
    knee = locate_knee(table)
    return table, knee, None


def locate_knee(xval: pd.DataFrame) -> Optional[float]:
    """Return the kneed knee on mean XVAL test cost, if available."""
    if xval.empty or "COST_TEST" not in xval:
        return None
    try:
        from kneed import KneeLocator
    except ImportError:
        logger.warning("kneed is not installed; skipping XVAL knee")
        return None
    grouped = xval.groupby("RANK")["COST_TEST"].mean().reset_index()
    finite = grouped[np.isfinite(grouped["COST_TEST"])]
    if len(finite) < 3:
        return None
    locator = KneeLocator(
        x=finite["RANK"].to_numpy(),
        y=finite["COST_TEST"].to_numpy(),
        curve="convex",
        direction="decreasing",
    )
    knee = locator.knee
    return None if knee is None else int(knee)


def _full_task(args: Tuple[np.ndarray, int, int, Optional[int], Optional[dict]]) -> Dict[str, Any]:
    signal, rank, rep, seed, fit_dict = args
    metrics = {
        "RSS": float("nan"),
        "AIC": float("nan"),
        "BIC": float("nan"),
        "R": float("nan"),
        "KL": float("nan"),
    }
    weights = None
    converged = False
    n_iter = 0
    error: Optional[str] = None
    started = time.perf_counter()
    try:
        model = fit_ntf(
            signal,
            rank,
            random_state=child_random_state(seed, 2, rank, rep),
            fit_dict=fit_dict,
        )
        weights = model.model_param["NTF"]["W"]
        before = weights.full()
        metrics = compute_metrics(weights, signal)
        l1_normalize_absorb_time(weights)
        after = weights.full()
        if not np.allclose(before, after, rtol=1e-10, atol=1e-12):
            raise NTFValidationError(
                "L1 normalization changed the reconstructed tensor"
            )
        converged = bool(model.status.get("converged", False)) and (
            abs(model.status.get("improvement", float("inf"))) < model.fit_param["tol"]
        )
        n_iter = int(model.status.get("iterations", 0))
    except Exception as exc:
        error = str(exc)
        weights = None
    return {
        "RANK": rank,
        "REP": rep,
        "RSS": metrics["RSS"],
        "AIC": metrics["AIC"],
        "BIC": metrics["BIC"],
        "R": metrics["R"],
        "KL": metrics["KL"],
        "CONVERGED": converged,
        "N_ITER": n_iter,
        "W": weights,
        "elapsed": time.perf_counter() - started,
        "error": error,
    }


def run_full(
    signal: np.ndarray,
    seed: Optional[int] = None,
    ranks: Sequence[int] = NTF_RANKS,
    n_full: int = N_FULL,
    fit_dict: Optional[dict] = None,
    workers: Optional[int] = None,
    *,
    _warn_blas: bool = True,
) -> pd.DataFrame:
    """Fit FULL random restarts across ranks."""
    n_workers = _resolve_workers(workers)
    if _warn_blas:
        _warn_blas_oversubscription(n_workers)

    tasks = [
        (signal, int(rank), rep, seed, fit_dict)
        for rank in ranks
        for rep in range(int(n_full))
    ]
    records: List[Dict[str, Any]] = []
    for item in _map_tasks(_full_task, tasks, n_workers):
        error = item.pop("error")
        elapsed = item.pop("elapsed")
        if error is not None:
            logger.warning(
                "FULL rank=%s rep=%s failed: %s", item["RANK"], item["REP"], error
            )
        else:
            logger.info(
                "FULL rank=%s rep=%s kl=%.4g bic=%.4g iter=%s elapsed=%.1fs",
                item["RANK"],
                item["REP"],
                item["KL"],
                item["BIC"],
                item["N_ITER"],
                elapsed,
            )
        records.append(item)
    return pd.DataFrame.from_records(records)


def select_optimal_full(df_full: pd.DataFrame, rank: int = SELECTED_RANK) -> pd.Series:
    """Return the min-BIC valid row at the analysis rank."""
    subset = df_full[df_full["RANK"] == int(rank)].copy()
    if subset.empty:
        raise NTFSelectionError(f"FULL table has no rank-{rank} rows")
    valid = subset["W"].notna() & np.isfinite(pd.to_numeric(subset["BIC"], errors="coerce"))
    subset = subset.loc[valid]
    if subset.empty:
        raise NTFSelectionError(f"no valid rank-{rank} NTF fit remains")
    return subset.loc[subset["BIC"].idxmin()]


def factors_to_dataframes(
    weights: KTensor,
    timestamps: np.ndarray,
    filenames: np.ndarray,
    freqs: np.ndarray,
    pair_label: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convert a selected KTensor into labeled factor DataFrames."""
    n_comp = int(weights.rank)
    fac_names = [f"Fac_{index}" for index in range(n_comp)]
    w_time = pd.DataFrame(
        {name: weights.factors[0][:, index] for index, name in enumerate(fac_names)}
    )
    w_time["Filename"] = np.asarray(filenames).astype(str)
    w_time.index = pd.Index(np.asarray(timestamps).astype(str), name="Timestamp")
    w_freq = pd.DataFrame(
        {name: weights.factors[1][:, index] for index, name in enumerate(fac_names)}
    )
    w_freq.index = pd.Index(np.asarray(freqs, dtype=float), name="Frequency")
    w_conn = pd.DataFrame(
        {name: weights.factors[2][:, index] for index, name in enumerate(fac_names)}
    )
    w_conn.index = pd.Index(np.asarray(pair_label).astype(str), name="Connections")
    return w_time, w_freq, w_conn


def build_optimal_payload(
    patient_id: str,
    row: pd.Series,
    loaded: PLVTensor,
    seed: int,
) -> Dict[str, Any]:
    """Build the Step 7-facing Optimal pickle payload."""
    weights = row["W"]
    w_time, w_freq, w_conn = factors_to_dataframes(
        weights,
        loaded.clip_timestamp,
        loaded.clip_filename,
        loaded.freqs,
        loaded.pair_label,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "patient_id": str(patient_id),
        "seed": seed,
        "rank": int(row["RANK"]),
        "selection_metric": "BIC",
        "KL": float(row["KL"]),
        "BIC": float(row["BIC"]),
        "AIC": float(row["AIC"]),
        "RSS": float(row["RSS"]),
        "R": float(row["R"]),
        "source_plv": str(loaded.source_path),
        "W_time": w_time,
        "W_freq": w_freq,
        "W_conn": w_conn,
    }


def _col_cosine(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom == 0:
        return 0.0
    return float(np.dot(left, right) / denom)


def align_components(
    reference: Sequence[np.ndarray],
    candidate: Sequence[np.ndarray],
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Align candidate CP components to a reference with Hungarian assignment."""
    rank = reference[0].shape[1]
    score = np.zeros((rank, rank), dtype=float)
    for ref_i in range(rank):
        for cand_j in range(rank):
            score[ref_i, cand_j] = sum(
                _col_cosine(mode[:, ref_i], cand[:, cand_j])
                for mode, cand in zip(reference, candidate)
            )
    _, assignment = linear_sum_assignment(-score)
    aligned = [np.array(mode[:, assignment], copy=True) for mode in candidate]
    per_mode = np.zeros((len(reference), rank), dtype=float)
    for mode_i, (ref_mode, aligned_mode) in enumerate(zip(reference, aligned)):
        for comp in range(rank):
            per_mode[mode_i, comp] = _col_cosine(ref_mode[:, comp], aligned_mode[:, comp])
    return aligned, assignment, per_mode


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot JSON-encode {type(value)}")


def _factor_arrays(payload: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    w_time = payload["W_time"][list(FACTOR_COLUMNS)].to_numpy(dtype=float)
    w_freq = payload["W_freq"][list(FACTOR_COLUMNS)].to_numpy(dtype=float)
    w_conn = payload["W_conn"][list(FACTOR_COLUMNS)].to_numpy(dtype=float)
    return w_time, w_freq, w_conn


def build_validation(
    patient_id: str,
    loaded: PLVTensor,
    xval: pd.DataFrame,
    full: pd.DataFrame,
    payload: Dict[str, Any],
    xval_skip_reason: Optional[str],
    knee: Optional[float],
) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """Compute machine-readable diagnostics for the selected model."""
    errors: List[str] = []
    warnings: List[str] = []
    w_time, w_freq, w_conn = _factor_arrays(payload)
    reconstructed = reconstruct_from_factors(w_time, w_freq, w_conn)
    if reconstructed.shape != loaded.signal.shape:
        errors.append(
            f"reconstruction shape {reconstructed.shape} != {loaded.signal.shape}"
        )
    if np.any(~np.isfinite(w_time)) or np.any(w_time < -1e-12):
        errors.append("W_time has non-finite or negative values")
    if np.any(~np.isfinite(w_freq)) or np.any(w_freq < -1e-12):
        errors.append("W_freq has non-finite or negative values")
    if np.any(~np.isfinite(w_conn)) or np.any(w_conn < -1e-12):
        errors.append("W_conn has non-finite or negative values")
    for name, factor in (("W_time", w_time), ("W_freq", w_freq), ("W_conn", w_conn)):
        dead = np.flatnonzero(~np.any(factor > 0, axis=0))
        for column in dead:
            errors.append(f"dead component {int(column)} in {name}")

    synthetic = KTensor([w_time, w_freq, w_conn])
    recomputed = compute_metrics(synthetic, loaded.signal)
    for key in ("KL", "BIC", "AIC", "RSS", "R"):
        stored = float(payload[key])
        fresh = float(recomputed[key])
        if not np.isfinite(stored) or not np.isfinite(fresh):
            errors.append(f"{key} stored/recomputed is non-finite")
        elif not np.allclose(stored, fresh, rtol=1e-6, atol=1e-8):
            errors.append(f"{key} stored={stored} recomputed={fresh}")

    residual = reconstructed - loaded.signal
    fit_counts = (
        full.assign(
            valid=full["W"].notna()
            & np.isfinite(pd.to_numeric(full["BIC"], errors="coerce"))
        )
        .groupby("RANK")["valid"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "valid", "count": "total"})
    )
    xval_mean = {}
    if not xval.empty:
        xval_mean = {
            int(rank): float(mean)
            for rank, mean in xval.groupby("RANK")["COST_TEST"].mean().items()
            if np.isfinite(mean)
        }

    selected_factors = [w_time, w_freq, w_conn]
    rank3 = full[
        (full["RANK"] == SELECTED_RANK)
        & full["W"].notna()
        & np.isfinite(pd.to_numeric(full["BIC"], errors="coerce"))
    ]
    matches = rank3[rank3["BIC"] == payload["BIC"]]
    if not matches.empty:
        selected_idx = matches.index[0]
        selected_row = matches.iloc[0]
        rank3 = rank3.drop(index=selected_idx)
        selected_converged = selected_row.get("CONVERGED")
        if (
            selected_converged is not None
            and pd.notna(selected_converged)
            and not bool(selected_converged)
        ):
            warnings.append(
                f"selected rank-3 restart {selected_row.get('REP')} did not converge"
            )
    stability_rows = []
    for _, row in rank3.sort_values("BIC").head(STABILITY_N).iterrows():
        candidate = row["W"]
        _, _, per_mode = align_components(
            selected_factors,
            [candidate.factors[0], candidate.factors[1], candidate.factors[2]],
        )
        combined = float(per_mode.mean())
        cosine_min = float(per_mode.min())
        stability_rows.append(
            {
                "rep": int(row.get("REP", -1)),
                "BIC": float(row["BIC"]),
                "cosine_time": per_mode[0].tolist(),
                "cosine_freq": per_mode[1].tolist(),
                "cosine_conn": per_mode[2].tolist(),
                "cosine_mean": combined,
                "cosine_min": cosine_min,
            }
        )
        if cosine_min < STABILITY_WARN:
            warnings.append(
                f"rank-3 restart {row.get('REP')} min cosine {cosine_min:.3f} < {STABILITY_WARN}"
            )

    report = {
        "patient_id": str(patient_id),
        "seed": payload.get("seed"),
        "n_input": loaded.n_input,
        "n_retained": int(loaded.signal.shape[0]),
        "n_dropped": loaded.n_dropped,
        "tensor_shape": list(loaded.signal.shape),
        "fit_counts": {
            str(int(rank)): {"valid": int(row.valid), "total": int(row.total)}
            for rank, row in fit_counts.iterrows()
        },
        "xval_mean_test_kl": xval_mean,
        "xval_knee": knee,
        "xval_skipped": xval_skip_reason,
        "full_by_rank": {
            str(int(rank)): {
                "KL_mean": float(group["KL"].mean()),
                "BIC_mean": float(group["BIC"].mean()),
                "R_mean": float(group["R"].mean()),
            }
            for rank, group in full.groupby("RANK")
        },
        "selected": {
            "rank": int(payload["rank"]),
            "KL": float(payload["KL"]),
            "BIC": float(payload["BIC"]),
            "AIC": float(payload["AIC"]),
            "RSS": float(payload["RSS"]),
            "R": float(payload["R"]),
            "reconstruction_r": recomputed["R"],
            "residual_rmse": float(np.sqrt(np.nanmean(residual**2))),
        },
        "stability": stability_rows,
        "errors": errors,
        "warnings": warnings,
    }
    return report, errors, warnings


def write_validation_figure(
    path: Path,
    loaded: PLVTensor,
    xval: pd.DataFrame,
    full: pd.DataFrame,
    payload: Dict[str, Any],
    report: Dict[str, Any],
) -> None:
    """Write the static six-panel NTF QA figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w_time, w_freq, w_conn = _factor_arrays(payload)
    reconstructed = reconstruct_from_factors(w_time, w_freq, w_conn)
    residual = (reconstructed - loaded.signal).reshape(-1)
    fig, axes = plt.subplots(3, 2, figsize=(11, 10))

    ax = axes[0, 0]
    if report.get("xval_skipped"):
        ax.text(0.5, 0.5, f"XVAL skipped\n{report['xval_skipped']}", ha="center", va="center")
        ax.set_axis_off()
    elif not xval.empty:
        means = xval.groupby("RANK")["COST_TEST"].mean()
        ax.plot(means.index, means.values, marker="o")
        ax.set_xlabel("Rank")
        ax.set_ylabel("XVAL test KL")
        ax.set_title("XVAL test KL versus rank")
        if report.get("xval_knee") is not None:
            ax.axvline(report["xval_knee"], color="0.4", linestyle="--")
    else:
        ax.text(0.5, 0.5, "XVAL unavailable", ha="center", va="center")
        ax.set_axis_off()

    ax = axes[0, 1]
    ranks = sorted(full["RANK"].dropna().unique())
    data = [
        pd.to_numeric(full.loc[full["RANK"] == rank, "BIC"], errors="coerce")
        .dropna()
        .to_numpy()
        for rank in ranks
    ]
    if any(len(item) for item in data):
        ax.boxplot(data, tick_labels=[str(int(rank)) for rank in ranks])
        ax.axhline(payload["BIC"], color="C1", linestyle="--", label="selected BIC")
        ax.legend()
    ax.set_xlabel("Rank")
    ax.set_ylabel("BIC")
    ax.set_title("FULL BIC by rank")

    ax = axes[1, 0]
    ax.plot(payload["W_freq"].index.to_numpy(), w_freq)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Loading")
    ax.set_title("Selected frequency factors")
    ax.legend(list(FACTOR_COLUMNS), loc="best")

    ax = axes[1, 1]
    ax.imshow(w_conn.T, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(payload["W_conn"].index)))
    ax.set_xticklabels(list(payload["W_conn"].index), rotation=45, ha="right")
    ax.set_yticks(range(w_conn.shape[1]))
    ax.set_yticklabels(list(FACTOR_COLUMNS))
    ax.set_title("Selected connection factors")

    ax = axes[2, 0]
    try:
        dates = pd.to_datetime(payload["W_time"].index, errors="coerce")
        x_values = dates if dates.notna().all() else np.arange(len(w_time))
        xlabel = "Clip date" if dates.notna().all() else "Clip index"
    except Exception:
        x_values = np.arange(len(w_time))
        xlabel = "Clip index"
    ax.plot(x_values, w_time)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Loading")
    ax.set_title("Selected time factors")

    ax = axes[2, 1]
    observed = loaded.signal.reshape(-1)
    fitted = reconstructed.reshape(-1)
    sample = min(4000, observed.size)
    rng = np.random.RandomState(0)
    take = rng.choice(observed.size, size=sample, replace=False)
    ax.scatter(observed[take], fitted[take], s=4, alpha=0.4)
    ax.set_xlabel("Observed PLV")
    ax.set_ylabel("Reconstructed PLV")
    ax.set_title(f"Reconstruction (RMSE={report['selected']['residual_rmse']:.3g})")

    fig.suptitle(f"NTF validation {payload['patient_id']}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _attach_patient_log(log_path: Path) -> logging.FileHandler:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(handler)
    return handler


def run_ntf_patient(
    patient_id: str,
    overwrite: bool = False,
    seed: Optional[int] = None,
    ranks: Sequence[int] = NTF_RANKS,
    n_full: int = N_FULL,
    n_fold: int = N_FOLD,
    fit_dict: Optional[dict] = None,
    workers: Optional[int] = None,
) -> NTFRunResult:
    """Run or resume XVAL, FULL, Optimal, and Validation for one patient."""
    n_workers = _resolve_workers(workers)
    effective_seed = derive_patient_seed(None, patient_id) if seed is None else int(seed)
    started = time.perf_counter()
    paths = ntf_paths(patient_id)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    handler = _attach_patient_log(paths["log"])
    actions = {
        "xval": "reused",
        "full": "reused",
        "optimal": "reused",
        "validation": "reused",
    }
    warnings: List[str] = []
    xval = pd.DataFrame()
    xval_skip_reason = None
    knee = None
    try:
        logger.info("Starting Step 6 NTF for patient %s (seed=%s)", patient_id, effective_seed)
        loaded = load_plv_tensor(plv_pretrigger_path(patient_id), patient_id=patient_id)
        logger.info(
            "Loaded PLV tensor %s retained=%s dropped=%s",
            loaded.signal.shape,
            loaded.signal.shape[0],
            loaded.n_dropped,
        )

        need_xval = overwrite or not paths["xval"].is_file()
        need_full = overwrite or not paths["full"].is_file()
        if need_xval or need_full:
            _warn_blas_oversubscription(n_workers)

        if need_xval:
            xval, knee, xval_skip_reason = run_xval(
                loaded.signal,
                seed=effective_seed,
                ranks=ranks,
                n_fold=n_fold,
                fit_dict=fit_dict,
                workers=n_workers,
                _warn_blas=False,
            )
            if xval_skip_reason:
                actions["xval"] = "skipped"
            else:
                xval.to_pickle(paths["xval"])
                actions["xval"] = "written"
                logger.info("Wrote %s", paths["xval"])
        else:
            xval = pd.read_pickle(paths["xval"])
            knee = locate_knee(xval)
            logger.info("Reused %s", paths["xval"])

        full_written = False
        if need_full:
            full = run_full(
                loaded.signal,
                seed=effective_seed,
                ranks=ranks,
                n_full=n_full,
                fit_dict=fit_dict,
                workers=n_workers,
                _warn_blas=False,
            )
            full.to_pickle(paths["full"])
            actions["full"] = "written"
            full_written = True
            logger.info("Wrote %s", paths["full"])
        else:
            full = pd.read_pickle(paths["full"])
            logger.info("Reused %s", paths["full"])

        optimal_due = overwrite or full_written or not paths["optimal"].is_file()
        if optimal_due:
            selected = select_optimal_full(full)
            payload = build_optimal_payload(patient_id, selected, loaded, effective_seed)
        else:
            payload = pd.read_pickle(paths["optimal"])
            logger.info("Reused %s", paths["optimal"])

        need_validation = (
            overwrite
            or full_written
            or optimal_due
            or actions["xval"] == "written"
            or not paths["validation_json"].is_file()
            or not paths["validation_png"].is_file()
        )
        if need_validation:
            report, errors, warnings = build_validation(
                patient_id,
                loaded,
                xval,
                full,
                payload,
                xval_skip_reason,
                knee,
            )
            if errors:
                # A failed validation must not leave a readable NTF_Optimal,
                # even if the diagnostic write below raises.
                paths["optimal"].unlink(missing_ok=True)
            paths["validation_json"].write_text(
                json.dumps(report, indent=2, default=_json_default),
                encoding="utf-8",
            )
            write_validation_figure(
                paths["validation_png"],
                loaded,
                xval,
                full,
                payload,
                report,
            )
            actions["validation"] = "written"
            logger.info("Wrote %s and %s", paths["validation_json"], paths["validation_png"])
            if errors:
                raise NTFValidationError("; ".join(errors))
        else:
            report = json.loads(paths["validation_json"].read_text(encoding="utf-8"))
            stored_errors = [str(item) for item in (report.get("errors") or [])]
            if stored_errors:
                paths["optimal"].unlink(missing_ok=True)
                raise NTFValidationError("; ".join(stored_errors))
            warnings = list(report.get("warnings") or [])
            logger.info("Reused validation artifacts")

        if optimal_due:
            pd.to_pickle(payload, paths["optimal"])
            actions["optimal"] = "written"
            logger.info("Wrote %s", paths["optimal"])

        elapsed = time.perf_counter() - started
        logger.info("Finished Step 6 for patient %s in %.1fs", patient_id, elapsed)
        return NTFRunResult(
            patient_id=str(patient_id),
            n_input=loaded.n_input,
            n_retained=int(loaded.signal.shape[0]),
            n_dropped=loaded.n_dropped,
            outputs={
                "xval": paths["xval"],
                "full": paths["full"],
                "optimal": paths["optimal"],
                "validation_json": paths["validation_json"],
                "validation_png": paths["validation_png"],
                "log": paths["log"],
            },
            actions=actions,
            elapsed_sec=elapsed,
            warnings=warnings,
            skipped_reason=xval_skip_reason,
            seed=payload.get("seed"),
        )
    finally:
        logger.removeHandler(handler)
        handler.close()
