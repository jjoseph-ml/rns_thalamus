"""Step 3d: aggregate per-clip pre-trigger features into patient-level tensors."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from rns_net_reorg.config import DESAI_THRESHOLDS, LL_DUR, PATIENTS_DIR, PRETRIGGER_EPOCH_SEC
from rns_net_reorg.io.atomic import save_npz_atomic
from rns_net_reorg.io.catalog import load_catalog
from rns_net_reorg.preproc.line_length import get_linelength_dir


logger = logging.getLogger("rns_net_reorg")

LL_THRESHOLDS = np.arange(1, 21, dtype=float)
EXPECTED_DESAI_THRESHOLDS = np.asarray(DESAI_THRESHOLDS, dtype=float)


@dataclass(frozen=True)
class AggregationResult:
    """Summary returned by the patient-level Step 3d runner."""

    ll_output: Path
    npspk_output: Path
    included_clips: int
    skipped_clips: int
    written: bool


def _time_mask(timestamps: np.ndarray, epoch_sec: float, name: str) -> np.ndarray:
    timestamps = np.asarray(timestamps, dtype=float)
    if timestamps.ndim != 1 or timestamps.size < 2:
        raise ValueError(f"{name} timestamps must be a one-dimensional time series")
    if not np.all(np.isfinite(timestamps)) or np.any(np.diff(timestamps) <= 0):
        raise ValueError(f"{name} timestamps must be finite and strictly increasing")

    sample_interval = float(np.median(np.diff(timestamps)))
    elapsed = timestamps - timestamps[0]
    if elapsed[-1] + sample_interval < epoch_sec - sample_interval * 1e-6:
        raise ValueError(f"{name} does not contain a full {epoch_sec:g}-second epoch")
    return (elapsed >= 0.0) & (elapsed < epoch_sec)


def _labels(data: Dict, name: str) -> np.ndarray:
    try:
        labels = np.asarray(data["channel"]["label"]).astype(str)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{name} is missing channel labels") from exc
    if labels.ndim != 1 or labels.size != 4:
        raise ValueError(f"{name} must contain exactly four channel labels")
    return labels


def _validate_thresholds(actual: np.ndarray, expected: np.ndarray, name: str) -> None:
    actual = np.asarray(actual, dtype=float)
    if actual.shape != expected.shape or not np.allclose(actual, expected):
        raise ValueError(f"{name} thresholds do not match the expected feature axis")


def summarize_pretrigger_clip(
    ll_dict: Dict,
    spike_dict: Dict,
    npspk_dict: Dict,
    epoch_sec: float = PRETRIGGER_EPOCH_SEC,
) -> Tuple[np.ndarray, np.ndarray]:
    """Summarize one aligned clip using the paper's pre-trigger definitions."""

    if epoch_sec <= 0:
        raise ValueError("epoch_sec must be positive")

    ll_signal = np.asarray(ll_dict["signal"], dtype=float)
    spike_signal = np.asarray(spike_dict["signal"], dtype=object)
    npspk_signal = np.asarray(npspk_dict["signal"], dtype=bool)
    if ll_signal.ndim != 3 or ll_signal.shape[1:] != (1, 4):
        raise ValueError("LineLength signal must have shape [sample, 1, 4]")
    if spike_signal.shape != (20, 1, 4):
        raise ValueError("SpikeTimes signal must have shape [20, 1, 4]")
    if npspk_signal.ndim != 3 or npspk_signal.shape[1:] != (39, 4):
        raise ValueError("NPSpkDetect signal must have shape [sample, 39, 4]")

    ll_labels = _labels(ll_dict, "LineLength")
    spike_labels = _labels(spike_dict, "SpikeTimes")
    npspk_labels = _labels(npspk_dict, "NPSpkDetect")
    if not (
        np.array_equal(ll_labels, spike_labels)
        and np.array_equal(ll_labels, npspk_labels)
    ):
        raise ValueError("Per-clip channel labels are not aligned across inputs")

    _validate_thresholds(
        spike_dict["threshold"]["name"], LL_THRESHOLDS, "SpikeTimes"
    )
    _validate_thresholds(
        npspk_dict["kernel"]["threshold"],
        EXPECTED_DESAI_THRESHOLDS,
        "NPSpkDetect",
    )

    ll_mask = _time_mask(
        ll_dict["sample"]["timestamp"], epoch_sec, "LineLength"
    )
    npspk_mask = _time_mask(
        npspk_dict["sample"]["timestamp"], epoch_sec, "NPSpkDetect"
    )
    if ll_signal.shape[0] != ll_mask.size:
        raise ValueError("LineLength samples and timestamps have different lengths")
    if npspk_signal.shape[0] != npspk_mask.size:
        raise ValueError("NPSpkDetect samples and timestamps have different lengths")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        ll_mean = np.nanmean(ll_signal[ll_mask, 0, :], axis=0)
        ll_variance = np.nanvar(ll_signal[ll_mask, 0, :], axis=0)

    ll_rates = np.zeros((20, 4), dtype=float)
    for threshold_index in range(20):
        for channel_index in range(4):
            spike_times = np.asarray(
                spike_signal[threshold_index, 0, channel_index], dtype=float
            )
            in_epoch = (
                np.isfinite(spike_times)
                & (spike_times >= 0.0)
                & (spike_times < epoch_sec)
            )
            ll_rates[threshold_index, channel_index] = (
                np.count_nonzero(in_epoch) / epoch_sec
            )

    ll_features = np.concatenate(
        [ll_mean[None, :], ll_variance[None, :], ll_rates], axis=0
    )
    desai_rates = np.mean(npspk_signal[npspk_mask, :, :], axis=0)
    return ll_features, desai_rates


def _load_npz(path: Path) -> Dict:
    with np.load(path, allow_pickle=True) as npz:
        result = {}
        for key in npz.files:
            value = npz[key]
            if value.shape == () and value.dtype == object:
                value = value.item()
            result[key] = value
    return result


def _feature_name(prefix: str, threshold: float) -> str:
    threshold_text = f"{threshold:g}".replace(".", "p")
    return f"{prefix}_z{threshold_text}"


def _existing_clip_count(path: Path) -> int:
    with np.load(path, allow_pickle=False) as npz:
        return int(np.asarray(npz["signal"]).shape[0])


def run_aggregate_pretrigger_patient(
    patient_id: str,
    overwrite: bool = False,
    ll_dur: float = LL_DUR,
    epoch_sec: float = PRETRIGGER_EPOCH_SEC,
) -> AggregationResult:
    """Aggregate all eligible, aligned clips for one patient and save two NPZs."""

    patient_id = str(patient_id)
    ll_dir = get_linelength_dir(patient_id, ll_dur)
    canonical_ll_dir = get_linelength_dir(patient_id, LL_DUR)
    npspk_dir = PATIENTS_DIR / patient_id / "rns_net_reorg" / "npspkdetect"
    ll_output = ll_dir / f"LL_FEAT.Pre_Trigger.{patient_id}.npz"
    desai_name = f"NPSPKDETECT_FEAT.Pre_Trigger.{patient_id}.npz"
    if ll_dir != canonical_ll_dir:
        npspk_output = ll_dir / desai_name
    else:
        npspk_output = npspk_dir / desai_name

    if ll_output.is_file() and npspk_output.is_file() and not overwrite:
        included = _existing_clip_count(ll_output)
        logger.info(
            "Step 3d outputs already exist for patient %s; skipping", patient_id
        )
        return AggregationResult(
            ll_output, npspk_output, included, 0, written=False
        )

    catalog = load_catalog(patient_id)
    pretrigger_column = "ECoG pre-trigger length"
    if pretrigger_column not in catalog.columns:
        raise ValueError(f"Catalog is missing required column: {pretrigger_column}")

    ll_rows = []
    npspk_rows = []
    filenames = []
    timestamps = []
    catalog_indices = []
    pretrigger_lengths = []
    channel_rows = []
    skipped = 0
    expected_ll_duration = None

    for _, row in catalog.iterrows():
        filename = str(row["Filename"])
        try:
            pretrigger_length = float(row[pretrigger_column])
        except (TypeError, ValueError):
            pretrigger_length = np.nan
        if not np.isfinite(pretrigger_length) or pretrigger_length < epoch_sec:
            logger.info(
                "Skipping %s: pre-trigger length %s is below %g seconds",
                filename,
                row[pretrigger_column],
                epoch_sec,
            )
            skipped += 1
            continue

        ll_path = ll_dir / f"LineLength.{patient_id}.{filename}.npz"
        spike_path = ll_dir / f"SpikeTimes.{patient_id}.{filename}.npz"
        npspk_path = npspk_dir / f"NPSpkDetect.{patient_id}.{filename}.npz"
        try:
            missing = [
                path.name
                for path in (ll_path, spike_path, npspk_path)
                if not path.is_file()
            ]
            if missing:
                raise FileNotFoundError(", ".join(missing))
            ll_dict = _load_npz(ll_path)
            spike_dict = _load_npz(spike_path)
            npspk_dict = _load_npz(npspk_path)

            stored_duration = float(
                np.asarray(ll_dict["kernel"]["duration"], dtype=float).flat[0]
            )
            spike_duration = float(
                np.asarray(spike_dict["kernel"]["duration"], dtype=float).flat[0]
            )
            if not (
                np.isclose(stored_duration, ll_dur)
                and np.isclose(spike_duration, ll_dur)
            ):
                raise ValueError(
                    f"stored LL duration does not match requested {ll_dur:g}"
                )
            if expected_ll_duration is None:
                expected_ll_duration = stored_duration
            elif not np.isclose(stored_duration, expected_ll_duration):
                raise ValueError("LineLength durations differ across clips")

            ll_features, npspk_features = summarize_pretrigger_clip(
                ll_dict, spike_dict, npspk_dict, epoch_sec=epoch_sec
            )
            ll_rows.append(ll_features)
            npspk_rows.append(npspk_features)
            filenames.append(filename)
            timestamps.append(str(row.get("Raw UTC Timestamp", "")))
            catalog_indices.append(int(row.get("original_index", len(filenames) - 1)))
            pretrigger_lengths.append(pretrigger_length)
            channel_rows.append(_labels(ll_dict, "LineLength"))
        except Exception as exc:
            logger.warning("Skipping %s during Step 3d: %s", filename, exc)
            skipped += 1

    if not ll_rows:
        raise RuntimeError(
            f"No eligible clips could be aggregated for patient {patient_id}"
        )

    ll_signal = np.stack(ll_rows, axis=0)
    npspk_signal = np.stack(npspk_rows, axis=0)
    clip_metadata = {
        "axis_ord": np.array(["clip", "feature", "channel"]),
        "clip_filename": np.asarray(filenames),
        "clip_timestamp": np.asarray(timestamps),
        "clip_catalog_index": np.asarray(catalog_indices, dtype=int),
        "clip_pretrigger_sec": np.asarray(pretrigger_lengths, dtype=float),
        "channel_label": np.stack(channel_rows, axis=0).astype(str),
        "epoch_sec": np.array(epoch_sec, dtype=float),
        "trigger_filter": np.array("Scheduled"),
        "channel_rule": np.array("all_4_enabled"),
    }

    ll_feature_names = ["ll_mean", "ll_variance"] + [
        _feature_name("spike_rate", threshold) for threshold in LL_THRESHOLDS
    ]
    ll_payload = {
        "signal": ll_signal,
        "feature_name": np.asarray(ll_feature_names),
        "feature_threshold": np.concatenate(
            [np.array([np.nan, np.nan]), LL_THRESHOLDS]
        ),
        "ll_duration": np.array(ll_dur, dtype=float),
        **clip_metadata,
    }
    npspk_payload = {
        "signal": npspk_signal,
        "feature_name": np.asarray(
            [
                _feature_name("frac_above", threshold)
                for threshold in EXPECTED_DESAI_THRESHOLDS
            ]
        ),
        "feature_threshold": EXPECTED_DESAI_THRESHOLDS,
        **clip_metadata,
    }

    ll_dir.mkdir(parents=True, exist_ok=True)
    npspk_output.parent.mkdir(parents=True, exist_ok=True)
    save_npz_atomic(ll_output, **ll_payload)
    save_npz_atomic(npspk_output, **npspk_payload)
    logger.info(
        "Completed Step 3d for patient %s: included %d, skipped %d",
        patient_id,
        len(ll_rows),
        skipped,
    )
    return AggregationResult(
        ll_output,
        npspk_output,
        included_clips=len(ll_rows),
        skipped_clips=skipped,
        written=True,
    )
