"""
RNS ECoG core: load NeuroPace .dat, catalog, MNE Raw, signal processing (line length, IEA detection).

Used by ecog_mne_analysis.py (script), app.py (web app), and rns_ecog.plotting.
Layout-agnostic: callers pass catalog_path and dat_folder.
"""

import os
import numpy as np
import pandas as pd
import mne

# NeuroPace .dat format (from device)
BINARY_DTYPE = np.int16
DEVICE_OFFSET = 512
N_DEVICE_CHAN = 4


def read_neuropace_dat(path_dat, n_chan, n_sample):
    """Read one NeuroPace binary .dat file. Returns (n_sample, n_chan)."""
    raw = np.fromfile(path_dat, dtype=BINARY_DTYPE)
    raw_sample_per_chan = len(raw) / n_chan
    if raw_sample_per_chan != np.round(raw_sample_per_chan):
        raise ValueError("Raw data does not contain an even number of samples per channel.")
    n_s = int(raw_sample_per_chan)
    if np.abs(n_s - n_sample) > 1:
        raise ValueError(f"Raw length mismatch: got {n_s}, expected ~{n_sample}")
    data = np.zeros((n_s, n_chan))
    for ch in range(n_chan):
        data[:, ch] = raw[ch::n_chan]
    data -= DEVICE_OFFSET
    return data


def find_dat(base_path, filename):
    """Locate a .dat file under base_path (searches recursively if needed)."""
    direct = os.path.join(base_path, filename)
    if os.path.isfile(direct):
        return direct
    for root, _, files in os.walk(base_path):
        if filename in files:
            return os.path.join(root, filename)
    return None


def _dat_basenames_under_folder(dat_folder):
    """Basenames of all .dat files under dat_folder (single os.walk)."""
    out = set()
    for _, _, files in os.walk(dat_folder):
        for f in files:
            if f.lower().endswith(".dat"):
                out.add(f)
    return out


def _catalog_row_has_dat(dat_folder, filename, dat_basenames):
    """Whether catalog Filename resolves like find_dat (direct path or basename somewhere under tree)."""
    if os.path.isfile(os.path.join(dat_folder, filename)):
        return True
    return os.path.basename(str(filename)) in dat_basenames


def normalize_catalog(df):
    """Normalize catalog column names (e.g. Raw UTC timestamp -> Raw UTC Timestamp)."""
    if "Raw UTC timestamp" in df.columns and "Raw UTC Timestamp" not in df.columns:
        df = df.rename(columns={"Raw UTC timestamp": "Raw UTC Timestamp"})
    return df


def first_available_session_index(catalog_path, dat_folder):
    """
    Return the first catalog row index for which the .dat file exists.
    """
    df = pd.read_csv(catalog_path)
    df = normalize_catalog(df)
    dat_basenames = _dat_basenames_under_folder(dat_folder)
    for i in range(len(df)):
        filename = df.iloc[i]["Filename"]
        if _catalog_row_has_dat(dat_folder, filename, dat_basenames):
            return i
    return None


def list_available_sessions(catalog_path, dat_folder):
    """
    List sessions that have a .dat file on disk.

    Returns
    -------
    list of dict
        Each dict: index, filename, timestamp, duration_sec, trigger
    """
    df = pd.read_csv(catalog_path)
    df = normalize_catalog(df)
    dat_basenames = _dat_basenames_under_folder(dat_folder)
    out = []
    ts_col = "Raw UTC Timestamp" if "Raw UTC Timestamp" in df.columns else None
    trigger_col = "ECoG trigger" if "ECoG trigger" in df.columns else None
    for i in range(len(df)):
        row = df.iloc[i]
        filename = row["Filename"]
        if not _catalog_row_has_dat(dat_folder, filename, dat_basenames):
            continue
        duration_sec = float(row.get("ECoG length", 0))
        timestamp = str(row[ts_col]) if ts_col else None
        trigger = str(row[trigger_col]) if trigger_col else None
        out.append({
            "index": i,
            "filename": filename,
            "timestamp": timestamp,
            "duration_sec": duration_sec,
            "trigger": trigger,
        })
    return out


def load_ecog_as_mne_raw(catalog_path, dat_folder, session_index=0):
    """
    Load one ECoG session from catalog into an MNE Raw object.

    Parameters
    ----------
    catalog_path : str
        Path to catalog CSV (e.g. *_Catalog.csv or metadata/catalog.csv).
    dat_folder : str
        Folder containing .dat files.
    session_index : int
        Row index in the catalog.

    Returns
    -------
    raw : mne.io.RawArray
    """
    df = pd.read_csv(catalog_path)
    df = normalize_catalog(df)

    row = df.iloc[session_index]
    n_sample = int(np.round(row["Sampling rate"] * row["ECoG length"]))
    n_chan = int(row["Waveform count"])
    sfreq = float(row["Sampling rate"])
    filename = row["Filename"]

    path_dat = find_dat(dat_folder, filename)
    if path_dat is None:
        first_avail = first_available_session_index(catalog_path, dat_folder)
        if first_avail is not None:
            raise FileNotFoundError(
                f".dat file not found: {filename} in {dat_folder}\n"
                f"Catalog row {session_index} is missing on disk. "
                f"First available session is row {first_avail}. "
                f"Use session_index={first_avail} or run with session_index=None to auto-pick."
            )
        raise FileNotFoundError(f".dat file not found: {filename} in {dat_folder}")

    data = read_neuropace_dat(path_dat, n_chan, n_sample)
    data = data.T  # (n_chan, n_sample) for MNE

    ch_names = [str(row[f"Ch {i} name"]).strip() for i in range(1, N_DEVICE_CHAN + 1)]
    enabled = [row.get(f"Ch {i} enabled", "On") == "On" for i in range(1, N_DEVICE_CHAN + 1)]
    ch_names = [c for c, e in zip(ch_names, enabled) if e]
    data = data[np.array(enabled), :]

    ch_types = ["ecog"] * len(ch_names)
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    info["description"] = "NeuroPace RNS ECoG (ADC units)"

    raw = mne.io.RawArray(data, info, verbose=False)
    return raw


def detect_stim_segments(
    raw,
    min_flat_samples=15,
    min_channels_flat=3,
    merge_gap_samples=100,
    flat_tolerance=0,
):
    """
    Detect stimulation segments using Penn findStim logic (flat-line + duration + agreement + merge).

    Parameters
    ----------
    raw : mne.io.RawArray
    min_flat_samples : int
        Minimum consecutive zero-slope samples to count as stim (Penn default 15).
    min_channels_flat : int
        Require at least this many channels flat at the same time (3 = discard single-channel artifact).
    merge_gap_samples : int
        Merge events closer than this (Penn: 100).
    flat_tolerance : float
        Max abs diff to consider "flat" (0 = exact zero).

    Returns
    -------
    dict
        {"segments": [{"start_sec", "end_sec"}, ...], "summary": {"n_segments", "total_sec", "duration_sec"}}
    """
    data, times = raw.get_data(return_times=True)
    n_chan, n_times = data.shape
    sfreq = raw.info["sfreq"]
    if n_times < 2:
        return {"segments": [], "summary": {"n_segments": 0, "total_sec": 0.0, "duration_sec": 0.0}}

    # Slope: (n_chan, n_times - 1)
    diff_data = np.diff(data.astype(np.float64), axis=1)
    flat = np.abs(diff_data) <= flat_tolerance  # (n_chan, n_times - 1)

    # Optional rail handling: discard short runs at rails (Penn: AllData+512, rails 100/900)
    # Our data is ADC minus 512; rails roughly -412 and +412. Skip for now unless needed.

    # Per-channel: find runs of flat with length >= min_flat_samples
    # flat has indices 0..n_times-2 for "between sample i and i+1". So run from idx a to b (inclusive)
    # means samples a..b+1 are "flat" (b - a + 1 diff values, so (b - a + 1) + 1 = b - a + 2 samples?)
    # Simpler: treat flat[i] as "sample i and i+1 same", so a run of True from i to j = samples i to j+1, length j-i+2? No.
    # Penn: ZeroSlopeStarts/Ends from diff(Slope==0). So they get run starts/ends in the slope index. Slope has n_times-1 points. So a run from start to end in slope indices = that many consecutive zeros = (end - start + 1) slope points = (end - start + 2) samples? Actually slope[i] = data[i+1]-data[i], so slope indices 0..n_times-2. A run from s to e (in slope index) = samples s to e+1 inclusive = e - s + 2 samples. So length in samples = (e - s + 1) + 1 = e - s + 2. So we need e - s + 2 >= Min, i.e. e - s >= Min - 1. So run length in "diff" terms is (e - s + 1); in sample terms (e - s + 2). So keep if (e - s + 1) >= Min? Then e - s >= Min - 1. So run length in diff indices >= Min. So keep runs where (end - start + 1) >= min_flat_samples.
    events = []  # list of (sample_start, sample_end) in slope/diff index terms; we'll convert to time
    for ch in range(n_chan):
        f = np.concatenate([[False], flat[ch], [False]])
        run_start = np.where(np.diff(f.astype(int)) == 1)[0]
        run_end = np.where(np.diff(f.astype(int)) == -1)[0]
        for s, e in zip(run_start, run_end):
            run_len = e - s
            if run_len >= min_flat_samples:
                # f indices s..e-1 = diff indices (s-1)..(e-2); store start=(s-1), end=(e-1) so segment is [s-1, e-1]
                events.append((s - 1, 1))
                events.append((e - 1, -1))

    if not events:
        duration_sec = float(times[-1] - times[0]) if len(times) > 1 else 0.0
        return {"segments": [], "summary": {"n_segments": 0, "total_sec": 0.0, "duration_sec": duration_sec}}

    events = np.array(events)
    order = np.argsort(events[:, 0])
    sorted_events = events[order]
    cum = np.cumsum(sorted_events[:, 1])
    n = len(cum)
    starts = []
    ends = []
    for i in range(n - 1):
        if cum[i] == min_channels_flat - 1 and cum[i + 1] == min_channels_flat:
            starts.append(sorted_events[i + 1, 0])
        if cum[i] == min_channels_flat and cum[i + 1] == min_channels_flat - 1:
            ends.append(sorted_events[i, 0])
    if len(starts) != len(ends):
        # Trim to same count
        k = min(len(starts), len(ends))
        starts = starts[:k]
        ends = ends[:k]

    # Convert to sample indices for merge (use start sample, end sample)
    seg_starts = [int(s) for s in starts]
    seg_ends = [int(e) for e in ends]

    # Merge: gap < merge_gap_samples
    merged_starts = []
    merged_ends = []
    for i in range(len(seg_starts)):
        if merged_ends and (seg_starts[i] - merged_ends[-1]) < merge_gap_samples:
            merged_ends[-1] = seg_ends[i]
        else:
            merged_starts.append(seg_starts[i])
            merged_ends.append(seg_ends[i])

    segments = []
    for s, e in zip(merged_starts, merged_ends):
        # diff index s..e = samples s to e+1
        t_start = times[s] if s < len(times) else times[-1]
        end_samp = min(e + 1, len(times) - 1)
        t_end = times[end_samp] if end_samp >= 0 else times[-1]
        segments.append({"start_sec": float(t_start), "end_sec": float(t_end)})

    total_sec = sum(seg["end_sec"] - seg["start_sec"] for seg in segments)
    duration_sec = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    summary = {"n_segments": len(segments), "total_sec": total_sec, "duration_sec": duration_sec}
    return {"segments": segments, "summary": summary}


def compute_line_length(signal, window_samples):
    """
    Line length per channel: sum(abs(diff(window))) / length(window) in a sliding window.
    Matches MATLAB getFeatures: llfun = @(n) sum(abs(diff(n)))./length(n); uses only
    diffs inside each window (no boundary cross).

    Parameters
    ----------
    signal : ndarray, shape (n_channels, n_times)
    window_samples : int

    Returns
    -------
    ll : ndarray, shape (n_channels, n_times)
    """
    n_chan, n_times = signal.shape
    d = np.abs(np.diff(signal.astype(np.float64), axis=1))  # shape (n_chan, n_times - 1)
    ll = np.full((n_chan, n_times), np.nan, dtype=np.float64)

    w = int(window_samples)
    if w < 2 or n_times < w:
        return ll

    # Sum of (w - 1) internal diffs per window via cumulative sum along time.
    w_diffs = w - 1
    cumsum_d = np.cumsum(d, axis=1)
    ll[:, w - 1] = cumsum_d[:, w_diffs - 1] / w
    if n_times > w:
        ll[:, w:] = (cumsum_d[:, w_diffs:] - cumsum_d[:, :-w_diffs]) / w
    return ll


def mask_ll_at_stim(ll, times, stim_segments):
    """
    Set ll to NaN at time indices that fall inside any stim segment (in place).
    Downstream nanmax/nanmean will then exclude these samples.

    Parameters
    ----------
    ll : ndarray, shape (n_chan, n_times)
        Line length array; modified in place.
    times : ndarray, shape (n_times,)
        Time in seconds for each sample.
    stim_segments : list of dict or tuple, optional
        Each item: {"start_sec", "end_sec"} or (start_sec, end_sec).
        If None or empty, no-op.
    """
    if not stim_segments or ll.size == 0:
        return
    mask = np.zeros(times.shape, dtype=bool)
    for seg in stim_segments:
        start_sec = seg["start_sec"] if isinstance(seg, dict) else seg[0]
        end_sec = seg["end_sec"] if isinstance(seg, dict) else seg[1]
        mask |= (times >= start_sec) & (times < end_sec)
    ll[:, mask] = np.nan


# ---------------------------------------------------------------------------
# Rolling z-score from LL (preceding window)
# ---------------------------------------------------------------------------


def compute_rolling_z(ll_timeseries, times, window_sec):
    """
    Compute z-score time series from line length using a preceding rolling window.
    z(t) = (LL(t) - mean) / std, where mean and std are over LL in [t - window_sec, t].

    Parameters
    ----------
    ll_timeseries : ndarray, shape (n_chan, n_times)
    times : ndarray, shape (n_times,)
        Time in seconds for each sample.
    window_sec : float
        Window length in seconds (preceding current time).

    Returns
    -------
    z_array : ndarray, shape (n_chan, n_times)
        NaN where not enough data or LL was NaN.
    """
    n_chan, n_times = ll_timeseries.shape
    if n_times == 0:
        return np.zeros((n_chan, 0))
    # Infer sfreq from times
    if len(times) >= 2:
        sfreq = 1.0 / (times[1] - times[0])
    else:
        sfreq = 250.0
    win_samples = max(1, int(window_sec * sfreq))
    z_array = np.full((n_chan, n_times), np.nan, dtype=np.float64)
    for ch in range(n_chan):
        ll = np.asarray(ll_timeseries[ch], dtype=np.float64)
        for i in range(n_times):
            start = max(0, i - win_samples + 1)
            end = i + 1
            window_ll = ll[start:end]
            valid = np.isfinite(window_ll)
            if not np.any(valid):
                continue
            mean = np.nanmean(window_ll)
            std = np.nanstd(window_ll)
            std = max(std, 1e-10)
            if np.isfinite(ll[i]):
                z_array[ch, i] = (ll[i] - mean) / std
    return z_array


def compute_z_whole_duration(ll_timeseries):
    """
    Compute z-score time series from line length using the whole session as the window.
    z(t) = (LL(t) - global_mean) / global_std per channel (mean and std over all samples).

    Parameters
    ----------
    ll_timeseries : ndarray, shape (n_chan, n_times)

    Returns
    -------
    z_array : ndarray, shape (n_chan, n_times)
        NaN where LL was NaN.
    """
    n_chan, n_times = ll_timeseries.shape
    if n_times == 0:
        return np.zeros((n_chan, 0))
    ll = np.asarray(ll_timeseries, dtype=np.float64)
    z_array = np.full((n_chan, n_times), np.nan, dtype=np.float64)
    for ch in range(n_chan):
        valid = np.isfinite(ll[ch, :])
        if not np.any(valid):
            continue
        mean = np.nanmean(ll[ch, :])
        std = np.nanstd(ll[ch, :])
        std = max(std, 1e-10)
        z_array[ch, valid] = (ll[ch, valid] - mean) / std
    return z_array


# ---------------------------------------------------------------------------
# IEA detection: baseline and events (plotting in rns_ecog.plotting)
# ---------------------------------------------------------------------------


def compute_ll_baseline(ll_timeseries, times, baseline_sec):
    """
    Compute baseline mean and std of line length.

    Parameters
    ----------
    ll_timeseries : ndarray, shape (n_chan, n_times)
    times : ndarray, shape (n_times,)
    baseline_sec : float
        If > 0: use first baseline_sec seconds (or full duration if session is shorter).
        If 0: use full session duration (mean over complete recording).

    Returns
    -------
    baseline_mean : ndarray, shape (n_chan,)
    baseline_std : ndarray, shape (n_chan,)
    baseline_mask : ndarray, bool
        Mask of samples used for baseline (for percentile later).
    """
    n_chan, n_times = ll_timeseries.shape
    if n_times == 0:
        return np.zeros(n_chan), np.ones(n_chan), np.array([], dtype=bool)
    t_max = np.nanmax(times)
    if baseline_sec is None or baseline_sec <= 0:
        use_sec = t_max  # full session
    else:
        use_sec = min(baseline_sec, t_max) if t_max > 0 else baseline_sec
    baseline_mask = times <= use_sec
    if not np.any(baseline_mask):
        baseline_mask = np.ones(n_times, dtype=bool)
    baseline_mean = np.nanmean(np.where(baseline_mask, ll_timeseries, np.nan), axis=1)
    baseline_std = np.nanstd(np.where(baseline_mask, ll_timeseries, np.nan), axis=1)
    baseline_std = np.maximum(baseline_std, 1e-10)
    return baseline_mean, baseline_std, baseline_mask


def detect_iea_events(
    ll_timeseries,
    times,
    baseline_mean,
    baseline_std,
    baseline_mask,
    sfreq,
    z_threshold=3,
    min_duration_sec=0.05,
    merge_gap_sec=0.5,
):
    """
    Detect IEA-like events where line length exceeds z_threshold above baseline.

    Returns
    -------
    events_per_channel : list of list of dict
        events_per_channel[ch] = [{"t_start", "t_end", "max_ll", "z_max", "percentile", "baseline"}, ...]
    """
    n_chan, n_times = ll_timeseries.shape
    min_samples = max(1, int(min_duration_sec * sfreq))
    merge_gap_samples = int(merge_gap_sec * sfreq)

    events_per_channel = []
    for ch in range(n_chan):
        z = (ll_timeseries[ch] - baseline_mean[ch]) / baseline_std[ch]
        above = z >= z_threshold
        run_starts = np.where(np.diff(np.concatenate([[False], above, [False]]).astype(int)) == 1)[0]
        run_ends = np.where(np.diff(np.concatenate([[False], above, [False]]).astype(int)) == -1)[0]
        events = []
        for start, end in zip(run_starts, run_ends):
            if end - start < min_samples:
                continue
            t_start = times[start]
            t_end = times[end - 1] if end > start else times[start]
            seg_ll = ll_timeseries[ch, start:end]
            seg_z = z[start:end]
            max_ll = float(np.nanmax(seg_ll))
            z_max = float(np.nanmax(seg_z))
            baseline_val = float(baseline_mean[ch])
            bl_vals = ll_timeseries[ch, baseline_mask]
            bl_vals = bl_vals[np.isfinite(bl_vals)]
            if len(bl_vals) > 0:
                percentile = float(100 * np.mean(bl_vals <= max_ll))
            else:
                percentile = 0.0
            events.append({
                "t_start": t_start,
                "t_end": t_end,
                "max_ll": max_ll,
                "z_max": z_max,
                "percentile": percentile,
                "baseline": baseline_val,
            })
        merged = []
        for ev in events:
            if merged and (ev["t_start"] - merged[-1]["t_end"]) * sfreq <= merge_gap_samples:
                merged[-1]["t_end"] = ev["t_end"]
                merged[-1]["max_ll"] = max(merged[-1]["max_ll"], ev["max_ll"])
                merged[-1]["z_max"] = max(merged[-1]["z_max"], ev["z_max"])
                merged[-1]["percentile"] = max(merged[-1]["percentile"], ev["percentile"])
            else:
                merged.append(ev.copy())
        events_per_channel.append(merged)
    return events_per_channel
