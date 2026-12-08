"""
RNS ECoG – shared logic for NeuroPace ECoG catalog, .dat loading, MNE Raw, and plots.

Use from the script (ecog_mne_analysis.py) or the web app (app.py).
Plot functions live in rns_ecog.plotting; core has only I/O and signal processing.
"""

from rns_ecog.core import (
    BINARY_DTYPE,
    DEVICE_OFFSET,
    N_DEVICE_CHAN,
    read_neuropace_dat,
    find_dat,
    normalize_catalog,
    first_available_session_index,
    list_available_sessions,
    load_ecog_as_mne_raw,
    detect_stim_segments,
    compute_line_length,
)
# Plot functions moved to plotting.py (core no longer defines them)
from rns_ecog.plotting import (
    plot_raw_to_png_bytes,
    plot_raw_shared_scale_to_png_bytes,
    plot_raw_shared_scale_fixed_to_png_bytes,
    plot_raw_normalize_to_png_bytes,
    plot_raw_normalize_robust_to_png_bytes,
    plot_psd_to_png_bytes,
    plot_line_length_to_png_bytes,
    plot_raw_and_line_length_to_png_bytes,
    plot_ecog_iea_to_png_bytes,
)

__all__ = [
    "BINARY_DTYPE",
    "DEVICE_OFFSET",
    "N_DEVICE_CHAN",
    "read_neuropace_dat",
    "find_dat",
    "normalize_catalog",
    "first_available_session_index",
    "list_available_sessions",
    "load_ecog_as_mne_raw",
    "detect_stim_segments",
    "compute_line_length",
    "plot_raw_to_png_bytes",
    "plot_raw_shared_scale_to_png_bytes",
    "plot_raw_shared_scale_fixed_to_png_bytes",
    "plot_raw_normalize_to_png_bytes",
    "plot_raw_normalize_robust_to_png_bytes",
    "plot_psd_to_png_bytes",
    "plot_line_length_to_png_bytes",
    "plot_raw_and_line_length_to_png_bytes",
    "plot_ecog_iea_to_png_bytes",
]
