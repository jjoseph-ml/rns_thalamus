"""Shared FFT convolution helper aligned with pyEisen's fconv windowing."""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve


def fftconvolve_centered(signal: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """FFT convolution trimmed to len(signal), starting at K // 2 of the full output, as pyEisen fconv does."""
    full = fftconvolve(signal, kernel, mode="full")
    start = len(kernel) // 2
    return full[start : start + len(signal)]
