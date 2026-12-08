"""Step 5a/5b: Phase-Locking Value from wavelet coefficients."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from rns_net_reorg.config import LL_DUR, PATIENTS_DIR, PRETRIGGER_EPOCH_SEC
from rns_net_reorg.io.atomic import save_npz_atomic
from rns_net_reorg.io.catalog import load_catalog
from rns_net_reorg.preproc.line_length import get_linelength_dir
from rns_net_reorg.preproc.wavelet import get_wavelet_dir


logger = logging.getLogger("rns_net_reorg")

DESPIKE_Z = 4
DESPIKE_HALF_WINDOW_SEC = 0.25
EPOCH_PRE_TRIGGER = "Pre_Trigger"
EPOCH_FULL = "Full"


def get_connectivity_dir(patient_id: str) -> Path:
    """Return the per-patient Step 5 connectivity output directory."""
    return PATIENTS_DIR / str(patient_id) / "rns_net_reorg" / "connectivity"


def _load_npz(path: Path) -> Dict:
    with np.load(path, allow_pickle=True) as npz:
        result = {}
        for key in npz.files:
            value = npz[key]
            if value.shape == () and value.dtype == object:
                value = value.item()
            result[key] = value
    return result


def _fs_from_timestamps(timestamps: np.ndarray) -> float:
    timestamps = np.asarray(timestamps, dtype=float)
    if timestamps.ndim != 1 or timestamps.size < 2:
        raise ValueError("timestamps must be a one-dimensional series")
    if not np.all(np.isfinite(timestamps)) or np.any(np.diff(timestamps) <= 0):
        raise ValueError("timestamps must be finite and strictly increasing")
    return float(1.0 / np.median(np.diff(timestamps)))


def _channel_labels(wavelet_dict: Dict) -> np.ndarray:
    try:
        labels = np.asarray(wavelet_dict["channel"]["label"]).astype(str)
    except (KeyError, TypeError) as exc:
        raise ValueError("wavelet dict is missing channel labels") from exc
    if labels.ndim != 1 or labels.size != 4:
        raise ValueError("wavelet dict must contain exactly four channel labels")
    return labels


def pair_labels(channel_labels: np.ndarray) -> np.ndarray:
    """Return upper-triangle pair labels for four channels."""
    channel_labels = np.asarray(channel_labels).astype(str)
    triu_ix, triu_iy = np.triu_indices(4, k=1)
    return np.asarray(
        [
            f"{channel_labels[ix]}.{channel_labels[iy]}"
            for ix, iy in zip(triu_ix, triu_iy)
        ],
        dtype=object,
    )


def masked_fractions(signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-channel and per-pair masked fractions over time."""
    signal = np.asarray(signal)
    if signal.ndim != 3 or signal.shape[2] != 4:
        raise ValueError("signal must have shape [sample, wavelet, 4]")
    n_ts = signal.shape[0]
    if n_ts == 0:
        raise ValueError("signal must contain at least one sample")

    # A sample is masked for a channel if any frequency is non-finite or exactly 0,
    # the values calc_plv turns into NaN (0 / |0|).
    channel_mask = ~(np.isfinite(signal) & (signal != 0)).all(axis=1)
    masked_fraction_channel = channel_mask.mean(axis=0).astype(float)

    triu_ix, triu_iy = np.triu_indices(4, k=1)
    pair_mask = channel_mask[:, triu_ix] | channel_mask[:, triu_iy]
    masked_fraction_pair = pair_mask.mean(axis=0).astype(float)
    return masked_fraction_channel, masked_fraction_pair


def subset_epoch(
    wavelet_dict: Dict,
    mode: str = "pre_trigger",
    epoch_sec: float = PRETRIGGER_EPOCH_SEC,
) -> Dict:
    """Return a wavelet dict restricted to the requested epoch."""

    mode_key = mode.lower().replace("-", "_")
    signal = np.asarray(wavelet_dict["signal"])
    timestamps = np.asarray(wavelet_dict["sample"]["timestamp"], dtype=float)
    if signal.ndim != 3 or signal.shape[0] != timestamps.size:
        raise ValueError("signal and timestamps must have aligned sample axes")
    if signal.shape[2] != 4:
        raise ValueError("wavelet signal must have four channels")

    if mode_key == "full":
        sample_slice = slice(None)
        duration = (
            float(timestamps[-1] - timestamps[0] + np.median(np.diff(timestamps)))
            if timestamps.size > 1
            else 0.0
        )
        epoch_name = EPOCH_FULL
    elif mode_key in ("pre_trigger", "pretrigger"):
        if epoch_sec <= 0:
            raise ValueError("epoch_sec must be positive")
        if timestamps.size < 2:
            raise ValueError("wavelet timestamps must have at least 2 samples")
        sample_interval = float(np.median(np.diff(timestamps)))
        elapsed = timestamps - timestamps[0]
        if elapsed[-1] + sample_interval < epoch_sec - sample_interval * 1e-6:
            raise ValueError(
                f"wavelet does not contain a full {epoch_sec:g}-second epoch"
            )
        keep = (elapsed >= 0.0) & (elapsed < epoch_sec)
        sample_slice = keep
        duration = float(epoch_sec)
        epoch_name = EPOCH_PRE_TRIGGER
    else:
        raise ValueError("mode must be 'pre_trigger' or 'full'")

    subset = {
        "signal": np.array(signal[sample_slice], copy=True),
        "axis_ord": np.asarray(wavelet_dict["axis_ord"]),
        "sample": {
            key: (
                np.asarray(value)[sample_slice]
                if np.asarray(value).shape[:1] == (timestamps.size,)
                else np.asarray(value)
            )
            for key, value in wavelet_dict["sample"].items()
        },
        "wavelet": {
            key: np.asarray(value) for key, value in wavelet_dict["wavelet"].items()
        },
        "channel": {
            key: np.asarray(value) for key, value in wavelet_dict["channel"].items()
        },
        "epoch": epoch_name,
        "epoch_sec": np.array(duration, dtype=float),
    }
    return subset


def calc_plv(wavelet_dict: Dict) -> np.ndarray:
    """Compute same-frequency PLV for the six channel pairs.

    Matches the reference: unit-magnitude normalization and division by the
    full sample count ``n_ts`` even when NaNs are present. Entries with zero
    valid overlapping samples return ``NaN`` (intentional deviation from the
    reference ``0.0``).
    """

    signal = np.asarray(wavelet_dict["signal"])
    if signal.ndim != 3 or signal.shape[2] != 4:
        raise ValueError("wavelet signal must have shape [sample, wavelet, 4]")
    n_ts, n_wv, n_ch = signal.shape
    if n_ts < 1:
        raise ValueError("wavelet signal must contain at least one sample")

    magnitude = np.abs(signal)
    with np.errstate(invalid="ignore", divide="ignore"):
        x_cn = signal / magnitude

    triu_ix, triu_iy = np.triu_indices(n_ch, k=1)
    if np.isnan(x_cn).any():
        x_flat = np.ma.masked_invalid(x_cn).reshape(n_ts, n_wv * n_ch)
        dotted = np.ma.dot(x_flat.T, np.conj(x_flat))
        plv_full = np.abs(np.ma.filled(dotted, np.nan) / n_ts).reshape(n_wv, n_ch, n_wv, n_ch)
        # Reference transposes to (freq_a, freq_b, ch_a, ch_b) then takes diagonal.
        plv_full = np.transpose(plv_full, (0, 2, 1, 3))
        plv_same = plv_full[np.arange(n_wv), np.arange(n_wv), :, :]
    else:
        dotted = np.tensordot(x_cn, np.conj(x_cn), axes=(0, 0))
        plv_full = np.abs(dotted / n_ts)
        plv_full = np.transpose(plv_full, (0, 2, 1, 3))
        plv_same = plv_full[np.arange(n_wv), np.arange(n_wv), :, :]

    return np.asarray(plv_same[:, triu_ix, triu_iy], dtype=float)


def mask_spikes_on_wavelet(
    wavelet_dict: Dict,
    spike_dict: Dict,
    z: int = DESPIKE_Z,
    half_window_sec: float = DESPIKE_HALF_WINDOW_SEC,
) -> Dict:
    """Return a copy with ±half_window around Z-threshold spikes set to NaN."""

    result = {
        "signal": np.array(wavelet_dict["signal"], copy=True),
        "axis_ord": np.asarray(wavelet_dict["axis_ord"]),
        "sample": {
            key: np.asarray(value) for key, value in wavelet_dict["sample"].items()
        },
        "wavelet": {
            key: np.asarray(value) for key, value in wavelet_dict["wavelet"].items()
        },
        "channel": {
            key: np.asarray(value) for key, value in wavelet_dict["channel"].items()
        },
    }
    for key in ("epoch", "epoch_sec"):
        if key in wavelet_dict:
            result[key] = wavelet_dict[key]

    timestamps = np.asarray(result["sample"]["timestamp"], dtype=float)
    fs = _fs_from_timestamps(timestamps)
    pad_len = int(fs * half_window_sec)
    n_ts = result["signal"].shape[0]

    thresholds = np.asarray(spike_dict["threshold"]["name"])
    matches = np.flatnonzero(thresholds == z)
    if matches.size == 0:
        raise ValueError(f"SpikeTimes is missing threshold z={z}")
    thr_ix = int(matches[0])
    spike_signal = np.asarray(spike_dict["signal"], dtype=object)

    for ch_ix in range(4):
        spike_times = np.asarray(spike_signal[thr_ix, 0, ch_ix], dtype=float)
        for spike_sec in spike_times:
            if not np.isfinite(spike_sec):
                continue
            index = int(np.round(spike_sec * fs))
            if index + pad_len > n_ts or index - pad_len < 0:
                continue
            result["signal"][index - pad_len : index + pad_len, :, ch_ix] = np.nan
    return result


def build_plv_payload(
    wavelet_epoch: Dict,
    *,
    patient_id: str,
    filename: str,
    timestamp: str,
    despiked: bool,
) -> Dict:
    """Compute PLV and pack the per-clip NPZ payload."""

    signal = np.asarray(wavelet_epoch["signal"])
    channels = _channel_labels(wavelet_epoch)
    pairs = pair_labels(channels)
    masked_channel, masked_pair = masked_fractions(signal)
    plv = calc_plv(wavelet_epoch)
    freqs = np.asarray(wavelet_epoch["wavelet"]["freqs"], dtype=float)
    fs_output = _fs_from_timestamps(wavelet_epoch["sample"]["timestamp"])
    epoch = str(wavelet_epoch.get("epoch", EPOCH_FULL))
    epoch_sec = float(np.asarray(wavelet_epoch.get("epoch_sec", 0.0)).flat[0])

    return {
        "signal": plv,
        "freqs": freqs,
        "pair_label": pairs.astype(str),
        "channel_label": channels.astype(str),
        "epoch": np.array(epoch),
        "epoch_sec": np.array(epoch_sec, dtype=float),
        "fs_output": np.array(fs_output, dtype=float),
        "filename": np.array(filename),
        "timestamp": np.array(timestamp),
        "patient_id": np.array(str(patient_id)),
        "despiked": np.array(bool(despiked)),
        "n_samples": np.array(signal.shape[0], dtype=int),
        "masked_fraction_channel": masked_channel,
        "masked_fraction_pair": masked_pair,
        "axis_ord": np.array(["wavelet", "pair"]),
    }


def plv_clip_path(
    patient_id: str,
    filename: str,
    epoch: str,
    despiked: bool = False,
) -> Path:
    """Return the per-clip PLV/PLVDespiked output path."""
    prefix = "PLVDespiked" if despiked else "PLV"
    return (
        get_connectivity_dir(patient_id)
        / f"{prefix}.{epoch}.{patient_id}.{filename}.npz"
    )


def _wavelet_epochs(wavelet_dict, *, filename, want_pre, epoch_sec):
    """Return (epoch name, epoch dict) for the epochs this wavelet can produce."""

    epochs = []
    if want_pre:
        try:
            epochs.append(
                (
                    EPOCH_PRE_TRIGGER,
                    subset_epoch(
                        wavelet_dict, mode="pre_trigger", epoch_sec=epoch_sec
                    ),
                )
            )
        except ValueError as exc:
            logger.info("Skipping Pre_Trigger PLV for %s: %s", filename, exc)
    epochs.append((EPOCH_FULL, subset_epoch(wavelet_dict, mode="full")))
    return epochs


def compute_plv_clip(
    wavelet_dict: Dict,
    *,
    patient_id: str,
    filename: str,
    timestamp: str = "",
    spike_dict: Optional[Dict] = None,
    epoch_sec: float = PRETRIGGER_EPOCH_SEC,
) -> Dict[str, Dict]:
    """Compute raw and despiked PLV for Pre_Trigger and Full epochs."""

    outputs: Dict[str, Dict] = {}
    for epoch_name, epoch_dict in _wavelet_epochs(
        wavelet_dict, filename=filename, want_pre=True, epoch_sec=epoch_sec
    ):
        outputs[f"PLV.{epoch_name}"] = build_plv_payload(
            epoch_dict,
            patient_id=patient_id,
            filename=filename,
            timestamp=timestamp,
            despiked=False,
        )
        if spike_dict is None:
            continue
        despiked_epoch = mask_spikes_on_wavelet(epoch_dict, spike_dict)
        outputs[f"PLVDespiked.{epoch_name}"] = build_plv_payload(
            despiked_epoch,
            patient_id=patient_id,
            filename=filename,
            timestamp=timestamp,
            despiked=True,
        )
    return outputs


def run_plv_patient(
    patient_id: str,
    overwrite: bool = False,
    ll_dur: float = LL_DUR,
    epoch_sec: float = PRETRIGGER_EPOCH_SEC,
) -> int:
    """Run Step 5a/5b for all catalog clips with available wavelet inputs.

    Raises FileNotFoundError when the catalog is missing.
    """

    patient_id = str(patient_id)
    output_dir = get_connectivity_dir(patient_id)
    wavelet_dir = get_wavelet_dir(patient_id)
    spike_dir = get_linelength_dir(patient_id, ll_dur)
    catalog = load_catalog(patient_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    pretrigger_column = "ECoG pre-trigger length"
    processed = 0
    skipped = 0

    for _, row in catalog.iterrows():
        filename = str(row["Filename"])
        timestamp = str(row.get("Raw UTC Timestamp", ""))
        try:
            pretrigger_length = float(row[pretrigger_column])
        except (KeyError, TypeError, ValueError):
            pretrigger_length = np.nan

        wavelet_path = wavelet_dir / f"Wavelet.{patient_id}.{filename}.npz"
        spike_path = spike_dir / f"SpikeTimes.{patient_id}.{filename}.npz"
        if not wavelet_path.is_file():
            logger.info("Skipping %s: missing wavelet file", filename)
            skipped += 1
            continue

        want_pre = np.isfinite(pretrigger_length) and pretrigger_length >= epoch_sec
        has_spikes = spike_path.is_file()
        expected = [plv_clip_path(patient_id, filename, EPOCH_FULL, False)]
        if want_pre:
            expected.append(
                plv_clip_path(patient_id, filename, EPOCH_PRE_TRIGGER, False)
            )
        if has_spikes:
            expected.append(plv_clip_path(patient_id, filename, EPOCH_FULL, True))
            if want_pre:
                expected.append(
                    plv_clip_path(patient_id, filename, EPOCH_PRE_TRIGGER, True)
                )

        if not overwrite and all(path.is_file() for path in expected):
            skipped += 1
            continue

        if not has_spikes:
            logger.warning(
                "Missing SpikeTimes for %s; writing raw PLV only", filename
            )

        try:
            wavelet_dict = _load_npz(wavelet_path)
            epochs = _wavelet_epochs(
                wavelet_dict,
                filename=filename,
                want_pre=want_pre,
                epoch_sec=epoch_sec,
            )
            pending_standard = []
            for epoch_name, epoch_dict in epochs:
                out_path = plv_clip_path(patient_id, filename, epoch_name, False)
                if out_path.is_file() and not overwrite:
                    continue
                pending_standard.append(
                    (
                        out_path,
                        build_plv_payload(
                            epoch_dict,
                            patient_id=patient_id,
                            filename=filename,
                            timestamp=timestamp,
                            despiked=False,
                        ),
                    )
                )
        except ValueError as exc:
            logger.warning("Failed PLV for clip %s: %s", filename, exc)
            skipped += 1
            continue
        else:
            for out_path, payload in pending_standard:
                save_npz_atomic(out_path, **payload)

        written_any = bool(pending_standard)
        if has_spikes:
            pending_despiked = []
            for epoch_name, epoch_dict in epochs:
                out_path = plv_clip_path(patient_id, filename, epoch_name, True)
                if out_path.is_file() and not overwrite:
                    continue
                pending_despiked.append((epoch_dict, out_path))
            if pending_despiked:
                try:
                    spike_dict = _load_npz(spike_path)
                    ready = []
                    for epoch_dict, out_path in pending_despiked:
                        masked = mask_spikes_on_wavelet(epoch_dict, spike_dict)
                        ready.append(
                            (
                                out_path,
                                build_plv_payload(
                                    masked,
                                    patient_id=patient_id,
                                    filename=filename,
                                    timestamp=timestamp,
                                    despiked=True,
                                ),
                            )
                        )
                except ValueError as exc:
                    logger.warning(
                        "Failed despiked PLV for clip %s: %s", filename, exc
                    )
                else:
                    for out_path, payload in ready:
                        save_npz_atomic(out_path, **payload)
                    written_any = written_any or bool(ready)

        if written_any:
            processed += 1
        else:
            skipped += 1
            logger.info("Skipping %s: no new PLV files written", filename)

    logger.info(
        "Completed Step 5a/5b for patient %s: processed %d, skipped %d",
        patient_id,
        processed,
        skipped,
    )
    return processed
