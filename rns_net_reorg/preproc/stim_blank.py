import os
import json
import logging
import numpy as np
import pandas as pd
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from scipy import stats
from typing import Dict, List, Mapping, Optional, Tuple

from rns_net_reorg import config
from rns_net_reorg.config import PATIENTS_DIR, STIM_HOLD_SAMPLE
from rns_net_reorg.io.catalog import load_catalog, build_data_dict

logger = logging.getLogger("rns_net_reorg")

PICKLE_COLUMNS = ["NP_code", "Filename", "StimOnset_ix", "StimOffset_ix", "ReachesEnd"]
_EXACT_FIELDS = ("stim_hold_sample", "stim_pad_sample", "n_samples", "stim_intervals")
_CLOSE_FIELDS = ("stim_pad_sec", "sampling_rate")


class StimDetectionError(ValueError):
    """Step 2 output is missing, malformed, or stale for a patient."""


class ClipStatus(str, Enum):
    OK = "ok"
    FAILED = "failed"


@dataclass(frozen=True)
class StimClip:
    """One clip as Step 2 scanned it. ``intervals`` is an N x 2 int array, inclusive ends."""

    filename: str
    status: ClipStatus
    error: Optional[str]
    n_samples: Optional[int]
    sampling_rate: Optional[float]
    stim_pad_sample: Optional[int]
    intervals: np.ndarray

    def check_n_samples(self, n_samples: int) -> None:
        if n_samples != self.n_samples:
            raise StimDetectionError(
                f"Step 2 is stale; rerun it: clip {self.filename} has {n_samples} samples, "
                f"Step 2 scanned {self.n_samples}"
            )


@dataclass(frozen=True)
class StimDetection:
    """Step 2 output for one patient, parsed and validated."""

    stim_hold_sample: int
    stim_pad_sec: float
    clips: Mapping[str, StimClip]


def stim_pad_samples(fs: float) -> int:
    """Convert ``config.STIM_PAD_SAMPLE_SEC`` to samples at ``fs`` Hz, reading it at call time."""
    if fs <= 0:
        raise ValueError(f"Sampling rate must be positive, got {fs}")
    return int(round(fs * config.STIM_PAD_SAMPLE_SEC))


def find_stim_intervals(signal: np.ndarray, hold_sample: int, pad_sample: int) -> List[Tuple[int, int]]:
    """
    Detect flat-line holds in the mean ECoG signal.

    Each hold of at least ``hold_sample`` samples is padded by ``pad_sample`` after its
    offset and clipped to ``T - 1``. The result is merged and sorted, with inclusive
    ends; an interval reaches the clip end exactly when its offset is ``T - 1``.
    """
    T = signal.shape[0]
    if T < 2:
        return []

    # Compute mean across channels and its first difference
    mean_sig = signal.mean(axis=1)
    thr = np.diff(mean_sig)

    # Binarize difference: 0 where exactly 0, 1 elsewhere
    thr_bin = np.zeros_like(thr)
    thr_bin[thr != 0] = 1

    # Detect transitions
    diff_bin = np.diff(thr_bin)
    ix_on = np.flatnonzero(diff_bin < 0) + 1
    ix_off = np.flatnonzero(diff_bin > 0) + 1

    # Handle single transition edge cases
    if len(ix_on) == 0 and len(ix_off) > 0:
        ix_on = np.array([0])
    if len(ix_off) == 0 and len(ix_on) > 0:
        ix_off = np.array([T - 1])
    if len(ix_on) == 0 and len(ix_off) == 0:
        return []

    # Resolve onset/offset alignment mismatch
    # If the first event is an offset, drop it (ignores initial flat segment)
    if ix_on[0] > ix_off[0]:
        ix_off = ix_off[1:]
    # If the last event is an onset, drop it (ignores final flat segment)
    if len(ix_on) > 0 and len(ix_off) > 0 and ix_off[-1] < ix_on[-1]:
        ix_on = ix_on[:-1]

    # Ensure they have the same length
    n_events = min(len(ix_on), len(ix_off))
    ix_on = ix_on[:n_events]
    ix_off = ix_off[:n_events]

    intervals = []
    for i1, i2 in zip(ix_on, ix_off):
        # Filter by minimum hold duration
        if (i2 - i1) < hold_sample:
            continue
        intervals.append((int(i1), min(int(i2) + int(pad_sample), T - 1)))
    return merge_intervals(intervals)


def blank_stim_intervals(signal: np.ndarray, intervals) -> None:
    """
    Fill each inclusive ``(onset_ix, offset_ix)`` interval of ``signal`` IN-PLACE.

    An interval ending at ``T - 1`` is NaN from its onset to the end. Any other interval
    gets a per-channel straight line between the samples just outside it.
    """
    T, n_chan = signal.shape
    for onset_ix, offset_ix in intervals:
        onset_ix, offset_ix = int(onset_ix), int(offset_ix)
        if offset_ix == T - 1:
            signal[onset_ix:, :] = np.nan
            continue

        # Clamps the left boundary to 0 to avoid -1 indexing wraparound bug in reference code
        left_idx = max(0, onset_ix - 1)
        right_idx = offset_ix + 1
        for ch in range(n_chan):
            x_pts = [left_idx, right_idx]
            y_pts = [signal[left_idx, ch], signal[right_idx, ch]]
            m, yint, _, _, _ = stats.linregress(x_pts, y_pts)
            signal[onset_ix : offset_ix + 1, ch] = m * np.arange(onset_ix, offset_ix + 1) + yint


def nan_hold_sample(data_dict: Dict, hold_sample: int = STIM_HOLD_SAMPLE, pad_sample: int = 0) -> Optional[Dict]:
    """
    Detects flat-line holds in the mean ECoG signal and blank/interpolate them.
    Modifies data_dict['signal'] IN-PLACE.

    Parameters
    ----------
    data_dict : Dict
        Data dictionary containing 'signal' array of shape [T x channels].
    hold_sample : int
        Minimum consecutive zero-slope samples to count as a flatline hold.
    pad_sample : int
        Number of samples to pad after the flatline offset.

    Returns
    -------
    Optional[Dict]
        A dictionary containing lists of merged 'onset_ix' and 'offset_ix', including
        segments that reach the clip end, or None if no segments were detected.
    """
    signal = data_dict["signal"]
    intervals = find_stim_intervals(signal, hold_sample, pad_sample)
    blank_stim_intervals(signal, intervals)
    if not intervals:
        return None
    return {
        "onset_ix": [i1 for i1, _ in intervals],
        "offset_ix": [i2 for _, i2 in intervals],
    }


def merge_intervals(intervals):
    """
    Merge overlapping and contiguous integer coordinate intervals (inclusive).
    Each interval is a tuple or list: (onset_ix, offset_ix).
    """
    if not intervals:
        return []
    # Sort by onset index
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged = [list(sorted_intervals[0])]
    for current in sorted_intervals[1:]:
        prev_onset, prev_offset = merged[-1]
        curr_onset, curr_offset = current
        if curr_onset <= prev_offset + 1:
            merged[-1][1] = max(prev_offset, curr_offset)
        else:
            merged.append(list(current))
    return [tuple(x) for x in merged]


def stim_detect_dir(patient_id: str, patients_dir: Optional[Path] = None) -> Path:
    root = Path(patients_dir) if patients_dir is not None else PATIENTS_DIR
    return root / str(patient_id) / "rns_net_reorg" / "stim_detect"


def stim_detect_pickle_path(patient_id: str, patients_dir: Optional[Path] = None) -> Path:
    return stim_detect_dir(patient_id, patients_dir) / f"Summary.Stim_Detect.{patient_id}.pkl"


def stim_detect_meta_path(patient_id: str, patients_dir: Optional[Path] = None) -> Path:
    return stim_detect_dir(patient_id, patients_dir) / f"Stim_Detect.Meta.{patient_id}.json"


def _optional(cast, value):
    return None if value is None else cast(value)


def _read_stim_detection(patient_id: str, patients_dir: Optional[Path] = None) -> StimDetection:
    pickle_path = stim_detect_pickle_path(patient_id, patients_dir)
    meta_path = stim_detect_meta_path(patient_id, patients_dir)
    for path in (meta_path, pickle_path):
        if not path.is_file():
            raise StimDetectionError(f"Step 2 output not found: {path}; run Step 2 first")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        frame = pd.read_pickle(pickle_path)
        rows = {
            str(filename): group[["StimOnset_ix", "StimOffset_ix"]].to_numpy(dtype=int)
            for filename, group in frame.groupby("Filename", sort=False)
        }
        clips = {}
        for entry in meta["clips"]:
            filename = str(entry["filename"])
            status = ClipStatus(entry["status"])
            clip = StimClip(
                filename=filename,
                status=status,
                error=_optional(str, entry["error"]),
                n_samples=_optional(int, entry["n_samples"]),
                sampling_rate=_optional(float, entry["sampling_rate"]),
                stim_pad_sample=_optional(int, entry["stim_pad_sample"]),
                intervals=(
                    rows.pop(filename, np.empty((0, 2), dtype=int))
                    if status is ClipStatus.OK
                    else np.empty((0, 2), dtype=int)
                ),
            )
            if status is ClipStatus.OK and None in (clip.n_samples, clip.sampling_rate, clip.stim_pad_sample):
                raise ValueError(f"ok clip {filename} is missing n_samples, sampling_rate or stim_pad_sample")
            clips[filename] = clip
        detection = StimDetection(
            stim_hold_sample=int(meta["stim_hold_sample"]),
            stim_pad_sec=float(meta["stim_pad_sec"]),
            clips=clips,
        )
    except Exception as exc:
        raise StimDetectionError(f"Step 2 output is unreadable ({meta_path}): {exc}; rerun Step 2") from exc
    if rows:
        raise StimDetectionError(
            f"Step 2 pickle has stim rows for clips its sidecar does not mark ok ({sorted(rows)[:5]}); "
            f"rerun Step 2: {pickle_path}"
        )
    return detection


def load_stim_detection(patient_id: str, catalog: pd.DataFrame, patients_dir: Optional[Path] = None) -> StimDetection:
    """
    Load Step 2's output for Steps 3a and 4, raising ``StimDetectionError`` for the patient
    if it is missing, was made with other settings than ``config``, or predates ``catalog``.
    """
    detection = _read_stim_detection(patient_id, patients_dir)
    if detection.stim_hold_sample != config.STIM_HOLD_SAMPLE or not np.isclose(
        detection.stim_pad_sec, config.STIM_PAD_SAMPLE_SEC
    ):
        raise StimDetectionError(
            f"Stim padding changed for patient {patient_id}: Step 2 used hold {detection.stim_hold_sample}, "
            f"pad {detection.stim_pad_sec} s; config has hold {config.STIM_HOLD_SAMPLE}, "
            f"pad {config.STIM_PAD_SAMPLE_SEC} s; rerun Step 2, then Steps 3a and 4 with --overwrite"
        )
    stale = []
    for _, row in catalog.iterrows():
        filename = str(row["Filename"])
        clip = detection.clips.get(filename)
        if clip is None:
            stale.append(f"{filename} was not scanned")
        elif clip.status is ClipStatus.OK and not np.isclose(float(row["Sampling rate"]), clip.sampling_rate):
            stale.append(f"{filename} rate {row['Sampling rate']} != {clip.sampling_rate}")
    if stale:
        raise StimDetectionError(
            f"Step 2 is stale for patient {patient_id}; rerun it ({len(stale)} clips: {'; '.join(stale[:5])})"
        )
    return detection


def stim_processing(detection: StimDetection, clip: StimClip) -> Dict[str, np.ndarray]:
    """The ``processing`` fields that tie a Step 3a or 4 output to the Step 2 result it was blanked with."""
    return {
        "stim_hold_sample": np.array(detection.stim_hold_sample, dtype=int),
        "stim_pad_sec": np.array(detection.stim_pad_sec, dtype=float),
        "stim_pad_sample": np.array(clip.stim_pad_sample, dtype=int),
        "n_samples": np.array(clip.n_samples, dtype=int),
        "sampling_rate": np.array(clip.sampling_rate, dtype=float),
        "stim_intervals": clip.intervals,
    }


def check_reusable_output(path: Path, detection: StimDetection, clip: StimClip) -> None:
    """Raise ``StimDetectionError`` unless the output at ``path`` was blanked with ``clip``'s Step 2 result."""
    expected = stim_processing(detection, clip)
    with np.load(path, allow_pickle=True) as npz:
        stored = npz["processing"][()] if "processing" in npz.files else {}
    mismatched = [
        key for key in _EXACT_FIELDS if key not in stored or not np.array_equal(stored[key], expected[key])
    ] + [key for key in _CLOSE_FIELDS if key not in stored or not np.isclose(stored[key], expected[key])]
    if mismatched:
        raise StimDetectionError(
            f"{path} was not blanked with the current Step 2 result ({', '.join(mismatched)} differ "
            f"or are missing); rerun with --overwrite"
        )


def excluded_filenames(patient_id: str, patients_dir: Optional[Path] = None) -> pd.Index:
    """Clips Steps 7 and 8 drop: those with a stim interval and those Step 2 failed on."""
    detection = _read_stim_detection(patient_id, patients_dir)
    return pd.Index(
        sorted(
            filename
            for filename, clip in detection.clips.items()
            if clip.status is ClipStatus.FAILED or len(clip.intervals) > 0
        ),
        dtype=object,
    )


def run_stim_detection_patient(patient_id: str) -> pd.DataFrame:
    """
    Detects stimulation in all Scheduled clips of a patient and saves the merged intervals
    (``Summary.Stim_Detect.{id}.pkl``) and the per-clip scan record (``Stim_Detect.Meta.{id}.json``).
    """
    logger.info(f"Starting stimulation detection for patient {patient_id}")

    output_dir = stim_detect_dir(patient_id)
    output_path = stim_detect_pickle_path(patient_id)
    meta_path = stim_detect_meta_path(patient_id)

    df_cat = load_catalog(patient_id)
    hold_sample = config.STIM_HOLD_SAMPLE
    pad_sec = config.STIM_PAD_SAMPLE_SEC

    records = []
    clip_entries = []
    for _, row in df_cat.iterrows():
        filename = str(row["Filename"])
        entry = {
            "filename": filename,
            "status": ClipStatus.OK.value,
            "error": None,
            "n_samples": None,
            "sampling_rate": None,
            "stim_pad_sample": None,
        }
        clip_entries.append(entry)
        try:
            fs = float(row["Sampling rate"])
            pad_sample = stim_pad_samples(fs)
            entry["sampling_rate"], entry["stim_pad_sample"] = fs, pad_sample
            signal = build_data_dict(patient_id, row)["signal"]
            entry["n_samples"] = int(signal.shape[0])
            intervals = find_stim_intervals(signal, hold_sample, pad_sample)
        except Exception as e:
            logger.warning(f"Failed to detect stimulation for clip {filename}: {e}")
            entry["status"], entry["error"] = ClipStatus.FAILED.value, str(e)
            continue
        for i1, i2 in intervals:
            records.append({
                "NP_code": str(patient_id),
                "Filename": filename,
                "StimOnset_ix": i1,
                "StimOffset_ix": i2,
                "ReachesEnd": i2 == entry["n_samples"] - 1,
            })

    if clip_entries and not any(entry["status"] == ClipStatus.OK.value for entry in clip_entries):
        raise StimDetectionError(
            f"Step 2 failed on every clip for patient {patient_id} ({len(clip_entries)} clips); nothing written"
        )

    df_out = pd.DataFrame(records, columns=PICKLE_COLUMNS)
    meta = {"stim_hold_sample": hold_sample, "stim_pad_sec": pad_sec, "clips": clip_entries}

    # Sidecar last: a crash part way leaves no sidecar, never a new pickle beside an old sidecar.
    os.makedirs(output_dir, exist_ok=True)
    meta_path.unlink(missing_ok=True)
    df_out.to_pickle(output_path)
    meta_path.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    n_failed = sum(entry["status"] == ClipStatus.FAILED.value for entry in clip_entries)
    logger.info(
        f"Saved stimulation detection summary for patient {patient_id} ({len(df_out)} segments, "
        f"{len(clip_entries) - n_failed} clips ok, {n_failed} failed) to {output_path}"
    )

    return df_out
