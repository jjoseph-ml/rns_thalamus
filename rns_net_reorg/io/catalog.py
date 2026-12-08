import os
import logging
import numpy as np
import pandas as pd
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple
from zoneinfo import ZoneInfo

from rns_net_reorg.config import PATIENTS_DIR

# Setup logger
logger = logging.getLogger("rns_net_reorg")

# NeuroPace Constants
BINARY_DTYPE = np.int16
DEVICE_OFFSET = 512
N_DEVICE_CHAN = 4

CENTRAL_TZ = ZoneInfo("America/Chicago")
DAY_START_HOUR = 7
DAY_END_HOUR = 19


def parse_utc_timestamp(value) -> Optional[datetime]:
    """Parse a catalog UTC timestamp into a timezone-aware datetime."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none"):
        return None
    try:
        dt_utc = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        parsed = pd.to_datetime(text, errors="coerce", utc=True)
        if pd.isna(parsed):
            return None
        dt_utc = parsed.to_pydatetime()
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    return dt_utc.astimezone(timezone.utc)


def to_central_datetime(value) -> Optional[datetime]:
    """Convert a catalog UTC timestamp to America/Chicago."""
    dt_utc = parse_utc_timestamp(value)
    if dt_utc is None:
        return None
    return dt_utc.astimezone(CENTRAL_TZ)


def classify_day_night_central(dt_central: datetime) -> str:
    """Return ``day`` or ``night`` for a Central-time clip timestamp."""
    hour = int(dt_central.hour)
    if DAY_START_HOUR <= hour < DAY_END_HOUR:
        return "day"
    return "night"


def analysis_date_from_central(dt_central: datetime) -> date:
    """Map a Central clip time to the day/night analysis calendar date."""
    local_date = dt_central.date()
    if classify_day_night_central(dt_central) == "night" and dt_central.hour < DAY_START_HOUR:
        return local_date - timedelta(days=1)
    return local_date


def iso_week_monday(value: date) -> date:
    """Return the Monday of the ISO week containing ``value``."""
    return value - timedelta(days=value.weekday())


def format_timestamp_central(value) -> str:
    """Format a catalog UTC timestamp for America/Chicago display."""
    dt_central = to_central_datetime(value)
    if dt_central is None:
        return "—"
    return dt_central.strftime("%b %d, %Y %H:%M:%S")

def normalize_catalog_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalizes catalog column names to handle variations in case and spacing.
    Ensures that "Raw UTC timestamp" takes precedence over plain "timestamp"
    to avoid creating duplicate column names.
    Returns a copy of the DataFrame with normalized column names.
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    
    rename_mapping = {}
    
    def find_col(possible_names):
        for name in possible_names:
            for col in df.columns:
                if col.lower() == name.lower():
                    return col
        return None
        
    # Standard mapping logic:
    trig_col = find_col(["ecog trigger"])
    if trig_col: rename_mapping[trig_col] = "ECoG trigger"
    
    pretrig_col = find_col(["ecog pre-trigger length"])
    if pretrig_col: rename_mapping[pretrig_col] = "ECoG pre-trigger length"
    
    # Raw UTC Timestamp precedence
    raw_utc_col = find_col(["raw utc timestamp"])
    if raw_utc_col:
        rename_mapping[raw_utc_col] = "Raw UTC Timestamp"
    else:
        ts_col = find_col(["timestamp"])
        if ts_col:
            rename_mapping[ts_col] = "Raw UTC Timestamp"
            
    # Raw Local Timestamp
    raw_local_col = find_col(["raw local timestamp"])
    if raw_local_col:
        rename_mapping[raw_local_col] = "Raw local timestamp"
            
    sr_col = find_col(["sampling rate"])
    if sr_col: rename_mapping[sr_col] = "Sampling rate"
    
    len_col = find_col(["ecog length"])
    if len_col: rename_mapping[len_col] = "ECoG length"
    
    wc_col = find_col(["waveform count"])
    if wc_col: rename_mapping[wc_col] = "Waveform count"
    
    fn_col = find_col(["filename"])
    if fn_col: rename_mapping[fn_col] = "Filename"
    
    for ch in range(1, 5):
        en_col = find_col([f"ch {ch} enabled"])
        if en_col: rename_mapping[en_col] = f"Ch {ch} enabled"
        
        nm_col = find_col([f"ch {ch} name"])
        if nm_col: rename_mapping[nm_col] = f"Ch {ch} name"
        
    df = df.rename(columns=rename_mapping)
    return df


def load_catalog(patient_id: str) -> pd.DataFrame:
    """
    Loads catalog CSV file for a given patient, normalizes its columns,
    and filters it for:
      1. Scheduled clips only (ECoG trigger == 'Scheduled')
      2. All 4 channels enabled ('On')
    Raises FileNotFoundError if catalog does not exist.
    """
    catalog_path = PATIENTS_DIR / str(patient_id) / "metadata" / "catalog.csv"
    if not catalog_path.is_file():
        raise FileNotFoundError(f"Catalog not found for patient {patient_id} at {catalog_path}")
        
    df = pd.read_csv(catalog_path)
    df = normalize_catalog_columns(df)
    
    # Store original 0-indexed row number from unfiltered catalog to map to session_id
    df["original_index"] = df.index
    
    filter_cols = ["ECoG trigger"] + [f"Ch {ch} enabled" for ch in range(1, 5)]
    missing = [col for col in filter_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Catalog for patient {patient_id} is missing filter columns {missing}")

    # Keep Scheduled clips with all 4 channels enabled
    df = df[df["ECoG trigger"] == "Scheduled"]
    for ch in range(1, 5):
        df = df[df[f"Ch {ch} enabled"] == "On"]
            
    # Check for number of unique channels across history
    all_names = set()
    for ch in range(1, 5):
        col_name = f"Ch {ch} name"
        if col_name in df.columns:
            names = df[col_name].dropna().astype(str).str.strip().unique()
            all_names.update(names)
            
    if len(all_names) > 4:
        logger.warning(
            "CRITICAL WARNING: Patient %s has %d unique channels in their history: %s. "
            "To replicate the reference implementation, active channels will be sorted locally (yielding shape [T x 4]). "
            "Note that different clips may record from different channels, which can lead to column alignment mix-ups across montages.",
            patient_id, len(all_names), sorted(list(all_names))
        )
            
    return df.reset_index(drop=True)


def load_catalog_unfiltered(patient_id: str) -> pd.DataFrame:
    """Load catalog.csv with normalized columns and no trigger/channel filters.

    Raises FileNotFoundError if catalog does not exist.
    """
    catalog_path = PATIENTS_DIR / str(patient_id) / "metadata" / "catalog.csv"
    if not catalog_path.is_file():
        raise FileNotFoundError(f"Catalog not found for patient {patient_id} at {catalog_path}")

    df = pd.read_csv(catalog_path)
    df = normalize_catalog_columns(df)

    df["original_index"] = df.index
    return df.reset_index(drop=True)

def read_dat(path_dat: str, n_chan: int, n_sample: int) -> np.ndarray:
    """
    Reads a raw binary NeuroPace .dat file, de-interleaves channels, 
    and subtracts the device offset (512).
    
    Returns array of shape [n_sample x n_chan].
    """
    path_dat_path = Path(path_dat)
    if not path_dat_path.is_file():
        raise FileNotFoundError(f"Raw binary file not found at {path_dat}")
    if not 1 <= n_chan <= 4:
        raise ValueError(f"Raw binary {path_dat_path.name}: channel count {n_chan} is outside 1 to 4.")

    raw = np.fromfile(str(path_dat_path), dtype=BINARY_DTYPE)
    if len(raw) == 0:
        raise ValueError(f"Raw binary {path_dat_path.name} is empty.")

    # Validate raw data size
    raw_sample_per_chan = len(raw) / n_chan
    if raw_sample_per_chan != np.round(raw_sample_per_chan):
        raise ValueError(
            f"Raw binary {path_dat_path.name} length {len(raw)} is not divisible by channel count {n_chan}."
        )

    n_s = int(raw_sample_per_chan)
    # Allow a difference of 1 for rounding in ECoG length * Fs, as the reference does
    if np.abs(n_s - n_sample) > 1:
        raise ValueError(
            f"Raw binary {path_dat_path.name} has {n_s} samples per channel; the catalog expects {n_sample}."
        )
        
    # De-interleave channel data (data format is: s1_c1, s1_c2, s1_c3, s1_c4, s2_c1, ...)
    data_arr = np.zeros((n_s, n_chan), dtype=np.float64)
    for ch in range(n_chan):
        data_arr[:, ch] = raw[ch::n_chan]
        
    # Subtract DC Offset
    data_arr -= DEVICE_OFFSET
    
    return data_arr

def build_data_dict(patient_id: str, row: pd.Series) -> Dict:
    """
    Loads raw binary signal for a catalog row and packs it into a data dictionary structure.
    Timestamps are parsed and stored in UTC epoch seconds, matching the canonical timeline
    used throughout web_v2.
    
    Returns data_dict:
        {
            'signal': [T x 4] np.ndarray (float),
            'sample': {
                'timestamp': [T] np.ndarray (float, UTC timestamp in seconds since epoch),
                'filename': [T] np.ndarray (str)
            },
            'channel': {
                'label': [4] np.ndarray (str, channel names)
            },
            'axis_ord': np.ndarray(['sample', 'channel'])
        }
    """
    filename = row["Filename"]
    dat_path = PATIENTS_DIR / str(patient_id) / "raw" / filename
    
    if not dat_path.is_file():
        raise FileNotFoundError(f"Binary file {filename} not found under raw/ folder for patient {patient_id}")
        
    fs = float(row["Sampling rate"])
    ecog_len = float(row["ECoG length"])
    n_chan_value = float(row["Waveform count"])
    if not (np.isfinite(fs) and fs > 0 and np.isfinite(ecog_len) and ecog_len > 0 and np.isfinite(n_chan_value)):
        raise ValueError(
            f"Catalog row for {filename} has Sampling rate {fs}, ECoG length {ecog_len}, "
            f"Waveform count {n_chan_value}; rate and length must be positive and all must be finite."
        )
    n_sample = int(np.round(fs * ecog_len))
    n_chan = int(n_chan_value)
    
    # Load raw data (de-interleaved, offset-corrected)
    signal = read_dat(str(dat_path), n_chan=n_chan, n_sample=n_sample)
    T = signal.shape[0]
    
    # Parse timestamp - always treat as UTC
    raw_timestamp = row.get("Raw UTC Timestamp", row.get("Raw UTC timestamp"))
    base_time = parse_utc_timestamp(raw_timestamp)
    if base_time is None:
        raise ValueError(f"Unparseable Raw UTC Timestamp {raw_timestamp!r} for {filename}")
    base_epoch_sec = base_time.timestamp()
    timestamps = base_epoch_sec + np.arange(T) / fs
    
    # Compile channel labels and reorder columns alphabetically by channel name.
    # This aligns the active channels of the clip alphabetically to match the reference implementation.
    # WARNING: If patient montages/channels change over time, they are still reordered locally to a shape [T x 4].
    channels = []
    col_idx = 0
    for ch in range(1, 5):
        if row.get(f"Ch {ch} enabled") == "On":
            ch_name = str(row.get(f"Ch {ch} name", f"Ch {ch}")).strip()
            channels.append((ch_name, col_idx))
            col_idx += 1
            
    if len(channels) != n_chan:
        raise ValueError(
            f"Clip {filename}: {len(channels)} channels are enabled but Waveform count is {n_chan}."
        )

    # Sort alphabetically by channel name
    channels_sorted = sorted(channels, key=lambda x: x[0])

    # Reorder signal columns and assign labels
    sorted_indices = [idx for name, idx in channels_sorted]
    # Check if the channel order changed during sorting and log
    original_order = [name for name, idx in channels]
    sorted_order = [name for name, idx in channels_sorted]
    if original_order != sorted_order:
        logger.info(
            "Clip %s: Reordered channels alphabetically to match reference layout: %s -> %s",
            filename, original_order, sorted_order
        )
    signal = signal[:, sorted_indices]
    labels = [name for name, idx in channels_sorted]

    data_dict = {
        "signal": signal,
        "sample": {
            "timestamp": timestamps,
            "filename": np.repeat(filename, T)
        },
        "channel": {
            "label": np.array(labels, dtype=object)
        },
        "axis_ord": np.array(["sample", "channel"], dtype=object)
    }
    
    return data_dict
