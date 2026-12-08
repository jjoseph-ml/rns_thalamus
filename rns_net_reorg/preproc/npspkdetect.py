import os
import logging
import numpy as np
import scipy.signal as sp_sig
import scipy.stats as sp_stats
from pathlib import Path
from typing import Dict, Optional, Tuple

from rns_net_reorg.config import (
    PATIENTS_DIR,
    DESAI_WP,
    DESAI_WS,
    DESAI_GPASS,
    DESAI_GSTOP,
    DESAI_THRESHOLDS
)
from rns_net_reorg.io.atomic import save_npz_atomic
from rns_net_reorg.io.catalog import load_catalog, build_data_dict

# Setup logger
logger = logging.getLogger("rns_net_reorg")


def apply_bpass(signal: np.ndarray, fs: float) -> np.ndarray:
    """
    Applies a Butterworth bandpass filter (10-100 Hz) using second-order sections.
    
    Parameters
    ----------
    signal : np.ndarray
        Raw signal array of shape [T x channels].
    fs : float
        Sampling frequency in Hz.
        
    Returns
    -------
    filtered_signal : np.ndarray
        Zero-phase bandpass filtered signal.
    """
    # Get butterworth filter order and natural frequency
    buttord_params = {
        "wp": DESAI_WP,
        "ws": DESAI_WS,
        "gpass": DESAI_GPASS,
        "gstop": DESAI_GSTOP,
        "analog": False,
        "fs": fs
    }
    
    ford, wn = sp_sig.buttord(**buttord_params)
    
    # Design the filter using second-order sections (SOS) for numerical stability
    sos = sp_sig.butter(ford, wn, btype="bandpass", output="sos", fs=fs)
    
    # Apply zero-phase forward/backward filter along the time axis (axis=0)
    filtered = sp_sig.sosfiltfilt(sos, signal, axis=0)
    
    return filtered


def apply_npspkdetect(
    data_dict: Dict,
    zscore_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Dict:
    """
    Detects spike indicator events using standard deviation threshold sweeps.
    
    Parameters
    ----------
    data_dict : Dict
        Data dictionary containing:
            'signal': [T x 4] np.ndarray (float),
            'sample': {
                'timestamp': [T] np.ndarray (float),
                'filename': [T] np.ndarray (str)
            },
            'channel': {
                'label': [4] np.ndarray (str)
            }
    zscore_stats : tuple, optional
        Optional ``(mean, std)`` arrays of shape ``[n_chan]`` (or broadcastable).
        When None (default), uses per-clip ``scipy.stats.zscore`` along time.
            
    Returns
    -------
    spk_dict : Dict
        Dictionary containing:
            'signal': [T x N_thresholds x 4] np.ndarray (bool),
            'axis_ord': ['sample', 'kernel', 'channel'] np.ndarray (str),
            'sample': {
                'timestamp': [T] np.ndarray,
                'filename': [T] np.ndarray
            },
            'channel': {
                'label': [4] np.ndarray
            },
            'kernel': {
                'threshold': [N_thresholds] np.ndarray
            }
    """
    signal = data_dict["signal"]
    T, n_chan = signal.shape
    
    # Calculate sampling rate Fs from timestamps
    timestamps = data_dict["sample"]["timestamp"]
    Fs = 1.0 / np.median(np.diff(timestamps))
    
    # 1. Bandpass filter
    bp_sig = apply_bpass(signal, Fs)
    
    # 2. Z-score standard normalization along the time axis
    if zscore_stats is None:
        bp_sig_zs = sp_stats.zscore(bp_sig, axis=0)
    else:
        mean_val, std_val = zscore_stats
        std_guarded = np.where(np.asarray(std_val) < 1e-9, 1.0, std_val)
        bp_sig_zs = (bp_sig - mean_val) / std_guarded
    
    # 3. Apply threshold sweeps
    thresholds = np.array(DESAI_THRESHOLDS)
    n_thr = len(thresholds)
    
    spk_signal = np.zeros((T, n_thr, n_chan), dtype=bool)
    
    for thr_i, thr in enumerate(thresholds):
        spk_signal[:, thr_i, :] = bp_sig_zs > thr
        
    spk_dict = {
        "signal": spk_signal,
        "axis_ord": np.array(["sample", "kernel", "channel"], dtype=object),
        "sample": {
            "timestamp": timestamps,
            "filename": data_dict["sample"]["filename"]
        },
        "channel": {
            "label": data_dict["channel"]["label"]
        },
        "kernel": {
            "threshold": thresholds
        }
    }
    
    return spk_dict


def run_npspkdetect_patient(patient_id: str, overwrite: bool = False) -> int:
    """
    Computes Desai NPSpikeDetect for all Scheduled clips of a patient and saves
    each to its individual .npz file. Supports resumability.
    
    Returns the number of clips processed successfully.
    """
    logger.info(f"Starting Desai NPSpikeDetect extraction for patient {patient_id}")
    
    output_dir = PATIENTS_DIR / str(patient_id) / "rns_net_reorg" / "npspkdetect"
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        df_cat = load_catalog(patient_id)
    except FileNotFoundError as e:
        logger.error(str(e))
        return 0
        
    processed_count = 0
    skipped_count = 0
    
    for _, row in df_cat.iterrows():
        filename = row["Filename"]
        out_path = output_dir / f"NPSpkDetect.{patient_id}.{filename}.npz"
        
        # Resumability check
        if out_path.is_file() and not overwrite:
            logger.debug(f"NPSpkDetect output already exists for clip {filename}. Skipping.")
            skipped_count += 1
            continue
            
        try:
            # Step 1: Load raw signal (the Desai method operates on raw)
            data_dict = build_data_dict(patient_id, row)
            
            # Step 2: Compute and save NPSpikeDetect indicators
            spk_dict = apply_npspkdetect(data_dict)
            save_npz_atomic(str(out_path), **spk_dict)
            
            processed_count += 1
        except Exception as e:
            logger.warning(f"Failed to process NPSpkDetect for clip {filename}: {e}", exc_info=True)
            
    logger.info(f"Completed Desai NPSpikeDetect for patient {patient_id}. Processed: {processed_count}, Skipped: {skipped_count}")
    return processed_count
