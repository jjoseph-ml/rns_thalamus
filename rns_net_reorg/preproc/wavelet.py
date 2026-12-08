"""Step 4: Morlet wavelet convolution for each raw ECoG clip."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from rns_net_reorg.config import PATIENTS_DIR
from rns_net_reorg.io.atomic import save_npz_atomic
from rns_net_reorg.io.catalog import build_data_dict, load_catalog
from rns_net_reorg.preproc.convolve import fftconvolve_centered
from rns_net_reorg.preproc.stim_blank import (
    ClipStatus,
    StimDetectionError,
    blank_stim_intervals,
    check_reusable_output,
    load_stim_detection,
    stim_processing,
)


logger = logging.getLogger("rns_net_reorg")

FREQ_LOW = 3.0
FREQ_HIGH = 96.0
N_WAVELETS = 25
N_CYCLES = 6.0
N_WIN = 7.0
FS_TARGET = 4.0 * (FREQ_HIGH / N_CYCLES)


def get_wavelet_dir(patient_id: str) -> Path:
    """Return the per-patient Step 4 output directory."""
    return PATIENTS_DIR / str(patient_id) / "rns_net_reorg" / "wavelets"


def build_morlet_family(
    fs: float,
    freqs: Optional[np.ndarray] = None,
    cycles: Optional[np.ndarray] = None,
    n_win: float = N_WIN,
) -> Dict:
    """Build unit-energy, complete Morlet kernels matching PyEisen's family."""

    if fs <= 0:
        raise ValueError("fs must be positive")
    if freqs is None:
        freqs = np.logspace(
            np.log10(FREQ_HIGH), np.log10(FREQ_LOW), N_WAVELETS
        )
    freqs = np.asarray(freqs, dtype=float)
    if cycles is None:
        cycles = np.full(freqs.shape, N_CYCLES, dtype=float)
    cycles = np.asarray(cycles, dtype=float)
    if freqs.ndim != 1 or cycles.shape != freqs.shape:
        raise ValueError("freqs and cycles must be one-dimensional and aligned")
    if np.any(freqs <= 0) or np.any(cycles <= 0):
        raise ValueError("freqs and cycles must be positive")
    if np.any(freqs >= fs / 2.0):
        raise ValueError("wavelet frequencies must be below Nyquist")
    if n_win <= 0:
        raise ValueError("n_win must be positive")

    sigma = cycles / (2.0 * np.pi * freqs)
    max_len = int(np.max(np.ceil(sigma * fs * n_win)))
    max_len = max(max_len, 3)
    scales = freqs * max_len / (2.0 * cycles * fs)
    kernels = []
    for frequency, cycle, scale in zip(freqs, cycles, scales):
        x = np.linspace(-scale * 2.0 * np.pi, scale * 2.0 * np.pi, max_len)
        kernel = (
            np.exp(1j * cycle * x) - np.exp(-0.5 * cycle**2)
        ) * np.exp(-0.5 * x**2) * np.pi ** (-0.25)
        energy = np.sqrt(np.sum(np.abs(kernel) ** 2))
        kernels.append(kernel / energy)

    return {
        "kernel": np.asarray(kernels, dtype=np.complex128),
        "freqs": freqs,
        "cycles": cycles,
        "n_win": np.array(n_win, dtype=float),
        "sample": {"time": np.arange(max_len, dtype=float) / fs},
    }


def _convolve_nan_aware(signal: np.ndarray, kernels: np.ndarray) -> np.ndarray:
    """Convolve each channel with each kernel using valid-energy correction."""

    signal = np.asarray(signal, dtype=float)
    kernels = np.asarray(kernels, dtype=np.complex128)
    if signal.ndim != 2:
        raise ValueError("signal must have shape [sample, channel]")
    if kernels.ndim != 2:
        raise ValueError("kernels must have shape [wavelet, sample]")

    output = np.zeros(
        (signal.shape[0], kernels.shape[0], signal.shape[1]),
        dtype=np.complex128,
    )
    for wavelet_index, kernel in enumerate(kernels):
        kernel_energy = np.abs(kernel) ** 2
        for channel_index in range(signal.shape[1]):
            channel = signal[:, channel_index]
            valid = np.isfinite(channel).astype(float)
            signal_zero = np.where(valid, channel, 0.0)
            convolved = fftconvolve_centered(signal_zero, kernel)
            valid_energy = fftconvolve_centered(valid, kernel_energy)
            valid_energy = np.maximum(valid_energy.real, 0.0)
            denominator = np.sqrt(valid_energy)
            good = denominator > 10 * np.finfo(float).eps
            result = np.zeros(signal.shape[0], dtype=np.complex128)
            result[good] = convolved[good] / denominator[good]
            output[:, wavelet_index, channel_index] = result
    return output


def apply_wavelet(
    data_dict: Dict,
    fs_target: float = FS_TARGET,
    freqs: Optional[np.ndarray] = None,
    cycles: Optional[np.ndarray] = None,
) -> Dict:
    """Apply the Morlet filterbank and reference-compatible integer decimation."""

    signal = np.asarray(data_dict["signal"], dtype=float)
    timestamps = np.asarray(data_dict["sample"]["timestamp"], dtype=float)
    if signal.ndim != 2 or signal.shape[0] != timestamps.size:
        raise ValueError("signal and timestamps must have aligned sample axes")
    if timestamps.size < 2 or np.any(np.diff(timestamps) <= 0):
        raise ValueError("timestamps must be strictly increasing")
    fs_input = 1.0 / np.median(np.diff(timestamps))
    if fs_target <= 0:
        raise ValueError("fs_target must be positive")
    decimation = int(np.round(fs_input / fs_target))
    if decimation < 1:
        raise ValueError("reference decimation factor must be at least one")

    family = build_morlet_family(
        fs_input, freqs=freqs, cycles=cycles
    )
    coefficients = _convolve_nan_aware(signal, family["kernel"])
    sample_indices = np.arange(signal.shape[0])[::decimation]
    output_timestamps = timestamps[sample_indices]
    fs_output = 1.0 / np.median(np.diff(output_timestamps))

    return {
        "signal": coefficients[sample_indices],
        "axis_ord": np.array(["sample", "wavelet", "channel"], dtype=object),
        "sample": {
            "timestamp": output_timestamps,
            "filename": np.asarray(data_dict["sample"]["filename"])[
                sample_indices
            ],
            "fs_input": np.array(fs_input, dtype=float),
            "fs_target": np.array(fs_target, dtype=float),
            "fs_output": np.array(fs_output, dtype=float),
            "decimation": np.array(decimation, dtype=int),
        },
        "wavelet": {
            "freqs": family["freqs"],
            "cycles": family["cycles"],
            "n_win": family["n_win"],
        },
        "channel": {
            "label": np.asarray(data_dict["channel"]["label"]).astype(str)
        },
    }


def run_wavelet_patient(
    patient_id: str,
    overwrite: bool = False,
) -> int:
    """Run Step 4 for all catalog clips, blanked with Step 2's stim intervals.

    Raises FileNotFoundError when the catalog is missing, and StimDetectionError
    when Step 2's output is missing or stale, or when an existing output was not
    blanked with the current Step 2 result.
    """

    patient_id = str(patient_id)
    output_dir = get_wavelet_dir(patient_id)
    catalog = load_catalog(patient_id)
    detection = load_stim_detection(patient_id, catalog)
    output_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    reused = 0
    failed = 0
    for _, row in catalog.iterrows():
        filename = str(row["Filename"])
        output_path = output_dir / f"Wavelet.{patient_id}.{filename}.npz"
        clip = detection.clips[filename]
        if clip.status is ClipStatus.FAILED:
            if output_path.is_file():
                raise StimDetectionError(
                    f"Clip {filename} failed in Step 2 but has old outputs "
                    f"({output_path}); remove its Step 3a to 5 outputs and rerun"
                )
            failed += 1
            continue
        if output_path.is_file() and not overwrite:
            check_reusable_output(output_path, detection, clip)
            reused += 1
            continue
        try:
            data_dict = build_data_dict(patient_id, row)
            clip.check_n_samples(data_dict["signal"].shape[0])
            blank_stim_intervals(data_dict["signal"], clip.intervals)
            wavelet_dict = apply_wavelet(data_dict)
            wavelet_dict["processing"] = {
                "fs_input": wavelet_dict["sample"]["fs_input"],
                "fs_target": wavelet_dict["sample"]["fs_target"],
                "fs_output": wavelet_dict["sample"]["fs_output"],
                "decimation": wavelet_dict["sample"]["decimation"],
                **stim_processing(detection, clip),
            }
        except StimDetectionError:
            raise
        except (FileNotFoundError, ValueError) as exc:
            logger.warning(
                "Failed to process wavelet clip %s: %s", filename, exc
            )
            failed += 1
        else:
            save_npz_atomic(output_path, **wavelet_dict)
            processed += 1

    logger.info(
        "Completed Step 4 for patient %s: processed %d, reused %d, failed %d",
        patient_id,
        processed,
        reused,
        failed,
    )
    return processed
