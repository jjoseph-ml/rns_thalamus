"""Load NeuroPace hourly count CSVs for Step 7."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from rns_net_reorg.config import PATIENTS_DIR

logger = logging.getLogger("rns_net_reorg")

TIMESTAMP_ALIASES = ("utc start time", "utc_start_time", "raw utc timestamp")
EPISODE_RX_ALIASES = ("episode starts with rx", "episode_starts_with_rx")
LONG_EPISODE_ALIASES = ("long episodes", "long_episodes")


def hourly_histogram_path(patient_id: str) -> Path:
    """Return the canonical hourly histogram CSV path for one patient."""
    return PATIENTS_DIR / str(patient_id) / "derived" / "histograms_hourly.csv"


def _norm_name(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower())


def _find_column(columns, aliases) -> str:
    lookup = {_norm_name(col): col for col in columns}
    for alias in aliases:
        if alias in lookup:
            return lookup[alias]
    raise ValueError(
        f"Hourly histogram is missing a required column matching {aliases}; "
        f"found {list(columns)}"
    )


def load_hourly_counts(patient_id: str) -> pd.DataFrame:
    """Load hourly therapy-triggering episode and long-episode counts.

    Maps local NeuroPace export headers onto the reference names
    ``episode_starts_with_rx`` and ``long_episodes``. Does not skip header rows.
    """
    path = hourly_histogram_path(patient_id)
    if not path.is_file():
        raise FileNotFoundError(f"Hourly histogram not found at {path}")

    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"Hourly histogram is empty at {path}")

    ts_col = _find_column(frame.columns, TIMESTAMP_ALIASES)
    rx_col = _find_column(frame.columns, EPISODE_RX_ALIASES)
    le_col = _find_column(frame.columns, LONG_EPISODE_ALIASES)

    timestamps = pd.to_datetime(frame[ts_col], errors="coerce")
    if timestamps.isna().all():
        raise ValueError(f"Hourly histogram timestamps are unparseable in {path}")

    rx_values = pd.to_numeric(frame[rx_col], errors="coerce").to_numpy()
    le_values = pd.to_numeric(frame[le_col], errors="coerce").to_numpy()
    ts_values = pd.DatetimeIndex(timestamps.to_numpy(), name="Timestamp")
    out = pd.DataFrame(
        {
            "episode_starts_with_rx": rx_values,
            "long_episodes": le_values,
        },
        index=ts_values,
    )
    out = out[~out.index.isna()].sort_index()
    logger.info(
        "Loaded %d hourly count rows for patient %s from %s",
        len(out),
        patient_id,
        path,
    )
    return out
