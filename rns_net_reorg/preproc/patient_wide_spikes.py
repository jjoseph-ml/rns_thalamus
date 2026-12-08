# PATIENT_WIDE_EXPLORE — disposable exploration helpers (safe to delete with UI/API hooks)

"""On-the-fly patient-wide Z normalization for net_reorg explorer exploration.

Does not write SpikeTimes / NPSpkDetect NPZs. Stats are cached in-process per patient.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np

from rns_net_reorg.config import PATIENTS_DIR
from rns_net_reorg.io.catalog import build_data_dict, load_catalog
from rns_net_reorg.preproc.line_length import apply_spiketimes, get_linelength_dir
from rns_net_reorg.preproc.npspkdetect import apply_bpass, apply_npspkdetect

logger = logging.getLogger("rns_net_reorg")

# LL_DUR_EXPLORE — patient/duration -> pooled LL stats for the selected folder.
_ll_stats_cache: Dict[Tuple[str, float], Tuple[np.ndarray, np.ndarray]] = {}
# patient_id -> (mean [n_chan], std [n_chan])
_desai_stats_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}


def clear_patient_wide_cache(patient_id: Optional[str] = None) -> None:
    """Clear in-process patient-wide stats cache (tests / reload)."""
    if patient_id is None:
        _ll_stats_cache.clear()
        _desai_stats_cache.clear()
        return
    key = str(patient_id)
    for cache_key in [cache_key for cache_key in _ll_stats_cache if cache_key[0] == key]:
        _ll_stats_cache.pop(cache_key, None)
    _desai_stats_cache.pop(key, None)


def compute_ll_patient_stats(
    patient_id: str, ll_dur: float = 0.04
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Pool Scheduled LineLength NPZs → patient median and scaled MAD per channel."""
    key = str(patient_id)
    cache_key = (key, ll_dur)
    if cache_key in _ll_stats_cache:
        return _ll_stats_cache[cache_key]

    try:
        df_cat = load_catalog(patient_id)
    except FileNotFoundError:
        return None

    # LL_DUR_EXPLORE — pool only the selected duration's LineLength files.
    ll_dir = get_linelength_dir(key, ll_dur)
    chunks = []
    for filename in df_cat["Filename"]:
        ll_path = ll_dir / f"LineLength.{key}.{filename}.npz"
        if not ll_path.is_file():
            continue
        try:
            with np.load(str(ll_path), allow_pickle=True) as ll_npz:
                stored_dur = float(
                    np.asarray(ll_npz["kernel"][()]["duration"]).flat[0]
                )
                if not np.isclose(stored_dur, ll_dur):
                    raise ValueError(
                        f"stored duration {stored_dur} does not match {ll_dur}"
                    )
                chunks.append(np.asarray(ll_npz["signal"], dtype=float))
        except Exception as e:
            logger.warning("PATIENT_WIDE_EXPLORE: failed to load %s: %s", ll_path.name, e)

    if not chunks:
        return None

    pooled = np.concatenate(chunks, axis=0)
    median_val = np.nanmedian(pooled, axis=0)
    mad = np.nanmedian(np.abs(pooled - median_val), axis=0)
    mad_scaled = mad * 1.4826
    stats = (median_val, mad_scaled)
    _ll_stats_cache[cache_key] = stats
    return stats


def compute_desai_patient_stats(patient_id: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Pool bandpassed Scheduled clips → patient mean and std per channel."""
    key = str(patient_id)
    if key in _desai_stats_cache:
        return _desai_stats_cache[key]

    try:
        df_cat = load_catalog(patient_id)
    except FileNotFoundError:
        return None

    chunks = []
    for _, row in df_cat.iterrows():
        try:
            data_dict = build_data_dict(patient_id, row)
            timestamps = data_dict["sample"]["timestamp"]
            if len(timestamps) < 2:
                continue
            fs = 1.0 / np.median(np.diff(timestamps))
            bp = apply_bpass(data_dict["signal"], fs)
            chunks.append(np.asarray(bp, dtype=float))
        except Exception as e:
            logger.warning(
                "PATIENT_WIDE_EXPLORE: failed Desai pool for %s: %s",
                row.get("Filename", "?"),
                e,
            )

    if not chunks:
        return None

    pooled = np.concatenate(chunks, axis=0)
    mean_val = np.nanmean(pooled, axis=0)
    std_val = np.nanstd(pooled, axis=0)
    stats = (mean_val, std_val)
    _desai_stats_cache[key] = stats
    return stats


def spiketimes_dict_to_api(spk_dict: Dict) -> Dict[int, Dict[str, list]]:
    """Convert apply_spiketimes output to channel -> threshold_str -> times."""
    signal = spk_dict["signal"]
    thresholds = spk_dict["threshold"]["name"]
    n_thr, _n_ker, n_chan = signal.shape
    out: Dict[int, Dict[str, list]] = {}
    for ch in range(n_chan):
        out[ch] = {}
        for thr_idx in range(n_thr):
            thr_str = str(int(thresholds[thr_idx]))
            ch_spikes = signal[thr_idx, 0, ch]
            if isinstance(ch_spikes, (np.ndarray, list)):
                out[ch][thr_str] = [float(t) for t in ch_spikes]
            else:
                out[ch][thr_str] = []
    return out


def desai_dict_to_api(spk_dict: Dict, fs: float) -> Dict[int, Dict[str, list]]:
    """Convert apply_npspkdetect bool array to channel -> threshold_str -> onset times."""
    signal = spk_dict["signal"]
    thresholds = spk_dict["kernel"]["threshold"]
    _T, n_thr, n_chan = signal.shape
    out: Dict[int, Dict[str, list]] = {}
    for ch in range(n_chan):
        out[ch] = {}
        for thr_idx, thr_val in enumerate(thresholds):
            thr_str = f"{float(thr_val):.1f}"
            thr_binary = signal[:, thr_idx, ch]
            thr_binary_prepended = np.concatenate(([False], thr_binary))
            crossings = np.flatnonzero(np.diff(thr_binary_prepended.astype(int)) > 0)
            out[ch][thr_str] = (crossings / fs).tolist()
    return out


def build_patient_wide_ll_spikes(
    patient_id: str, filename: str, ll_dur: float = 0.04
) -> Optional[Dict[int, Dict[str, list]]]:
    """Patient-wide LL spike times for one clip (JSON-shaped)."""
    stats = compute_ll_patient_stats(patient_id, ll_dur)
    if stats is None:
        return None

    key = str(patient_id)
    # LL_DUR_EXPLORE — apply pooled stats to the matching duration's clip.
    ll_path = get_linelength_dir(key, ll_dur) / f"LineLength.{key}.{filename}.npz"
    if not ll_path.is_file():
        return None

    try:
        with np.load(str(ll_path), allow_pickle=True) as ll_npz:
            stored_dur = float(
                np.asarray(ll_npz["kernel"][()]["duration"]).flat[0]
            )
            if not np.isclose(stored_dur, ll_dur):
                raise ValueError(
                    f"stored duration {stored_dur} does not match {ll_dur}"
                )
            ll_dict = {
                "signal": ll_npz["signal"],
                "axis_ord": ll_npz["axis_ord"] if "axis_ord" in ll_npz else None,
                "sample": ll_npz["sample"][()],
                "channel": ll_npz["channel"][()],
                "kernel": ll_npz["kernel"][()],
            }
        spk_dict = apply_spiketimes(ll_dict, robust_stats=stats)
        return spiketimes_dict_to_api(spk_dict)
    except Exception as e:
        logger.warning(
            "PATIENT_WIDE_EXPLORE: LL spikes failed for %s/%s: %s", patient_id, filename, e
        )
        return None


def build_patient_wide_desai_spikes(
    patient_id: str, filename: str, data_dict: Dict
) -> Optional[Dict[int, Dict[str, list]]]:
    """Patient-wide Desai spike onset times for one clip (JSON-shaped)."""
    stats = compute_desai_patient_stats(patient_id)
    if stats is None:
        return None

    try:
        timestamps = data_dict["sample"]["timestamp"]
        fs = float(1.0 / np.median(np.diff(timestamps)))
        spk_dict = apply_npspkdetect(data_dict, zscore_stats=stats)
        return desai_dict_to_api(spk_dict, fs)
    except Exception as e:
        logger.warning(
            "PATIENT_WIDE_EXPLORE: Desai spikes failed for %s/%s: %s",
            patient_id,
            filename,
            e,
        )
        return None
