import os
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional

from rns_net_reorg.config import PATIENTS_DIR, LL_DUR
from rns_net_reorg.io.atomic import save_npz_atomic
from rns_net_reorg.io.catalog import load_catalog, build_data_dict
from rns_net_reorg.preproc.convolve import fftconvolve_centered
from rns_net_reorg.preproc.stim_blank import (
    ClipStatus,
    StimDetectionError,
    blank_stim_intervals,
    check_reusable_output,
    load_stim_detection,
    stim_processing,
)

# Setup logger
logger = logging.getLogger("rns_net_reorg")

# LL_DUR_EXPLORE — fixed temporary duration-to-storage mapping.
_LL_DUR_SUBDIRS = {
    0.04: None,
    0.08: "explore_0p08",
    0.16: "explore_0p16",
    0.32: "explore_0p32",
}


def get_linelength_dir(
    patient_id: str,
    ll_dur: float = LL_DUR,
    patients_dir: Optional[Path] = None,
) -> Path:
    """Return the fixed canonical/explore directory for a supported LL duration."""
    duration = next(
        (supported for supported in _LL_DUR_SUBDIRS if np.isclose(ll_dur, supported)),
        None,
    )
    if duration is None:
        raise ValueError(
            f"Unsupported LL duration {ll_dur}; choose one of {tuple(_LL_DUR_SUBDIRS)}"
        )
    root = Path(patients_dir) if patients_dir is not None else PATIENTS_DIR
    base_dir = root / str(patient_id) / "rns_net_reorg" / "linelength"
    subdir = _LL_DUR_SUBDIRS[duration]
    return base_dir / subdir if subdir else base_dir


def fconv_nan(kernel: np.ndarray, signal: np.ndarray, interp_nan: bool = True) -> np.ndarray:
    """
    Convolve kernel with multidimensional signal using FFT, handling NaNs with a validity mask.
    This replicates the exact mathematical behavior of pyEisen's fconv function.
    
    Parameters
    ----------
    kernel : np.ndarray, shape: [K, n_kernel]
        Array of kernels.
    signal : np.ndarray, shape: [T, n_signal]
        Multidimensional signal array.
    interp_nan : bool
        Whether to return the interpolated results, or set NaN positions back to NaN.
        
    Returns
    -------
    arr_conv : np.ndarray, shape: [T, n_kernel, n_signal]
        The convolved complex-valued array.
    """
    kernel = np.asarray(kernel, dtype=complex)
    signal = np.asarray(signal, dtype=complex)
    
    n_sample_1, n_kernel = kernel.shape
    n_sample_2, n_signal = signal.shape
    
    arr_conv = np.zeros((n_sample_2, n_kernel, n_signal), dtype=complex)
    
    # Identify NaNs/Infs
    mask_nan = ~np.isfinite(signal)
    signal_zero = np.where(mask_nan, 0.0, signal)
    mask_valid = np.where(mask_nan, 0.0, 1.0)
    
    # Process each kernel and signal channel
    for k_i in range(n_kernel):
        k_col = kernel[:, k_i]
        k_energy = np.abs(k_col**2)
        
        for s_i in range(n_signal):
            s_col = signal_zero[:, s_i]
            m_col = mask_valid[:, s_i]
            
            # Convolve signal using FFT
            conv_sig = fftconvolve_centered(s_col, k_col)
            
            # Convolve mask with kernel energy
            conv_mask_energy = fftconvolve_centered(m_col, k_energy)
            
            # Take square root to get normalization term (matching fconv's ifft_missnrg)
            conv_mask_energy = np.maximum(conv_mask_energy, 0.0)
            norm_term = np.sqrt(conv_mask_energy)
            
            # Divide to normalize
            eps = 10 * np.finfo(float).eps
            result = np.zeros_like(conv_sig)
            valid_indices = norm_term >= eps
            result[valid_indices] = conv_sig[valid_indices] / norm_term[valid_indices]
            
            # Put NaNs back if not interpolating
            if not interp_nan:
                result[mask_nan[:, s_i]] = np.nan
                
            arr_conv[:, k_i, s_i] = result
            
    return arr_conv


def apply_linelength(data_dict: Dict, ll_dur: float = LL_DUR) -> Dict:
    """
    Computes sliding-window line-length for each channel in data_dict.
    Normalizes around NaNs using a validity mask, then downsamples using the
    reference ``fs_target = 4 / ll_dur`` behavior.
    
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
    ll_dur : float
        Sliding window duration in seconds.
        
    Returns
    -------
    ll_dict : Dict
        Line-Length dictionary structured like the reference output:
            'signal': [T_dec x 1 x 4] np.ndarray (float),
            'axis_ord': ['sample', 'kernel', 'channel'] np.ndarray (str),
            'sample': {
                'timestamp': [T_dec] np.ndarray,
                'filename': [T_dec] np.ndarray
            },
            'channel': {
                'label': [4] np.ndarray
            },
            'kernel': {
                'duration': [1] np.ndarray
            }
    """
    signal = data_dict["signal"]
    T, n_chan = signal.shape
    
    # Calculate sampling rate Fs from timestamps
    timestamps = data_dict["sample"]["timestamp"]
    Fs = 1.0 / np.median(np.diff(timestamps))
    
    # Prepend 0 to absolute first-order difference to keep size T
    abs_diff = np.abs(np.diff(signal, axis=0))
    abs_diff_prepended = np.concatenate((np.zeros((1, n_chan)), abs_diff), axis=0)
    
    # Construct the flat boxcar kernel of duration ll_dur
    kernel_len = int(np.round(ll_dur * Fs))
    kernel = np.ones((kernel_len, 1))  # N_KERN = 1
    
    # Convolve with custom NaN-normalizing function
    conv_out = fconv_nan(kernel, abs_diff_prepended, interp_nan=True)
    
    # Result is real-valued, take absolute value
    ll_signal = np.abs(conv_out)
    
    # Keep the reference duration-dependent target and integer decimation.
    # At 250 Hz input this yields 125/50/25/12.5 Hz for 40/80/160/320 ms.
    fs_target = 4.0 / ll_dur
    q = int(np.round(Fs / fs_target))
    
    # Downsample by slicing every q-th sample (does not propagate NaNs)
    ll_signal_dec = ll_signal[::q, :, :]
    timestamps_dec = timestamps[::q]
    filenames = data_dict["sample"]["filename"]
    filenames_dec = filenames[::q]
    
    ll_dict = {
        "signal": ll_signal_dec,
        "axis_ord": np.array(["sample", "kernel", "channel"], dtype=object),
        "sample": {
            "timestamp": timestamps_dec,
            "filename": filenames_dec
        },
        "channel": {
            "label": data_dict["channel"]["label"]
        },
        "kernel": {
            "duration": np.array([ll_dur])
        }
    }
    
    return ll_dict


def run_linelength_patient(
    patient_id: str, overwrite: bool = False, ll_dur: float = LL_DUR
) -> int:
    """
    Computes Line-Length for all Scheduled clips of a patient, blanked with Step 2's
    stim intervals, and saves each to its individual .npz file. Supports resumability.

    Raises StimDetectionError for the patient when Step 2's output is missing or stale,
    or when an existing output was not blanked with the current Step 2 result.
    
    Returns the number of clips processed successfully.
    """
    logger.info(f"Starting Line-Length extraction for patient {patient_id}")
    
    # LL_DUR_EXPLORE — explore outputs never share the canonical directory.
    output_dir = get_linelength_dir(patient_id, ll_dur)
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        df_cat = load_catalog(patient_id)
    except FileNotFoundError as e:
        logger.error(str(e))
        return 0
    detection = load_stim_detection(patient_id, df_cat)
        
    processed_count = 0
    reused_count = 0
    failed_count = 0
    
    for _, row in df_cat.iterrows():
        filename = row["Filename"]
        out_path = output_dir / f"LineLength.{patient_id}.{filename}.npz"
        clip = detection.clips[str(filename)]

        if clip.status is ClipStatus.FAILED:
            if out_path.is_file():
                raise StimDetectionError(
                    f"Clip {filename} failed in Step 2 but has old outputs ({out_path}); "
                    "remove its Step 3a to 5 outputs and rerun"
                )
            logger.debug(f"Clip {filename} failed in Step 2. Skipping.")
            failed_count += 1
            continue
        
        # Resumability check
        if out_path.is_file() and not overwrite:
            check_reusable_output(out_path, detection, clip)
            logger.debug(f"Line-Length output already exists for clip {filename}. Skipping.")
            reused_count += 1
            continue
            
        try:
            # Step 1: Load raw signal
            data_dict = build_data_dict(patient_id, row)
            clip.check_n_samples(data_dict["signal"].shape[0])
            
            blank_stim_intervals(data_dict["signal"], clip.intervals)
            
            # Step 3: Compute and save Line-Length
            ll_dict = apply_linelength(data_dict, ll_dur=ll_dur)
            ll_dict["processing"] = stim_processing(detection, clip)
            save_npz_atomic(str(out_path), **ll_dict)
            
            processed_count += 1
        except StimDetectionError:
            raise
        except Exception as e:
            logger.warning(f"Failed to process Line-Length for clip {filename}: {e}", exc_info=True)
            failed_count += 1
            
    logger.info(
        f"Completed Line-Length for patient {patient_id}. "
        f"Processed: {processed_count}, Reused: {reused_count}, Failed: {failed_count}"
    )
    return processed_count


def apply_spiketimes(ll_dict: Dict, robust_stats=None) -> Dict:
    """
    Applies robust Z-scoring (Median & MAD) and crossing detection with a 0.5s
    refractory period on the continuous Line-Length signal to identify spike timestamps.
    
    Parameters
    ----------
    ll_dict : Dict
        Line-Length dictionary containing:
            'signal': [T_dec x 1 x 4] np.ndarray (float),
            'sample': {
                'timestamp': [T_dec] np.ndarray (float),
                'filename': [T_dec] np.ndarray (str)
            },
            'channel': {
                'label': [4] np.ndarray (str)
            },
            'kernel': {
                'duration': [1] np.ndarray (float)
            }
    robust_stats : tuple, optional
        Optional ``(median_val, mad_scaled)`` arrays broadcastable to the signal
        non-time dims. When None (default), median/MAD are computed per clip.
            
    Returns
    -------
    spk_dict : Dict
        SpikeTimes dictionary:
            'signal': [20 x 1 x 4] np.ndarray (dtype=object),
                where each element is a list or np.ndarray of float timestamps in seconds.
            'threshold': {
                'name': [20] np.ndarray (int)
            },
            'kernel': {
                'duration': [1] np.ndarray (float)
            },
            'channel': {
                'label': [4] np.ndarray (str)
            },
            'axis_ord': ['threshold', 'kernel', 'channel'] np.ndarray (str)
    """
    signal = ll_dict["signal"]  # shape: [T_dec x 1 x 4]
    T_dec, n_ker, n_chan = signal.shape
    
    # 1. Compute robust Z-score along the time axis (axis=0)
    # dev = signal - median(signal)
    # MAD = scale * median(abs(dev))
    # robust_z = dev / MAD
    if robust_stats is None:
        median_val = np.nanmedian(signal, axis=0)
        mad = np.nanmedian(np.abs(signal - median_val), axis=0)
        # MAD scaling factor matching the reference code
        mad_scaled = mad * 1.4826
    else:
        median_val, mad_scaled = robust_stats
    
    # Guard against division by zero (e.g. flat signal)
    mad_scaled_guarded = np.where(mad_scaled < 1e-9, 1.0, mad_scaled)
    z_robust = (signal - median_val) / mad_scaled_guarded
    
    # Derive sampling frequency from this duration's loaded Line-Length series.
    timestamps_dec = ll_dict["sample"]["timestamp"]
    if len(timestamps_dec) > 1:
        Fs = 1.0 / np.median(np.diff(timestamps_dec))
    else:
        Fs = 1.0  # No crossings are possible for a one-sample series.
        
    thresholds = list(range(1, 21))
    n_thr = len(thresholds)
    
    # ix_on will hold list of timestamps for each [threshold, kernel, channel]
    ix_on = np.empty((n_thr, n_ker, n_chan), dtype=object)
    
    for thr_ii, ZZZ in enumerate(thresholds):
        for k_i in range(n_ker):
            for ch_i in range(n_chan):
                # We take the absolute value of the Z-score, matching reference code
                chan_z = np.abs(z_robust[:, k_i, ch_i])

                # An onset needs two valid samples: at or below the threshold,
                # then above it. NaN compares False both ways, so it never
                # starts or ends an onset (the reference keeps NaN as NaN in
                # its threshold series, so np.diff(...) > 0 is False there).
                crossings = np.flatnonzero((chan_z[:-1] <= ZZZ) & (chan_z[1:] > ZZZ))
                crossings_sec = crossings / Fs
                
                # Apply 0.5s refractory period to avoid double counting wiggles
                filtered_sec = []
                if len(crossings_sec) > 0:
                    filtered_sec.append(float(crossings_sec[0]))
                    for sec in crossings_sec[1:]:
                        if (sec - filtered_sec[-1]) > 0.5:
                            filtered_sec.append(float(sec))
                            
                ix_on[thr_ii, k_i, ch_i] = np.array(filtered_sec, dtype=float)
                
    spk_dict = {
        "signal": ix_on,
        "threshold": {
            "name": np.array(thresholds, dtype=int)
        },
        "kernel": ll_dict["kernel"],
        "channel": ll_dict["channel"],
        "axis_ord": np.array(["threshold", "kernel", "channel"], dtype=object)
    }
    
    return spk_dict


def run_spiketimes_patient(
    patient_id: str, overwrite: bool = False, ll_dur: float = LL_DUR
) -> int:
    """
    Computes Line-Length SpikeTimes threshold crossings for all Scheduled clips of a patient 
    and saves each to its individual .npz file. Supports resumability.
    
    Returns the number of clips processed successfully.
    """
    logger.info(f"Starting Line-Length SpikeTimes extraction for patient {patient_id}")
    
    # LL_DUR_EXPLORE — LineLength and SpikeTimes always use the same directory.
    input_dir = get_linelength_dir(patient_id, ll_dur)
    os.makedirs(input_dir, exist_ok=True)
    
    try:
        df_cat = load_catalog(patient_id)
    except FileNotFoundError as e:
        logger.error(str(e))
        return 0
        
    processed_count = 0
    skipped_count = 0
    
    for _, row in df_cat.iterrows():
        filename = row["Filename"]
        ll_path = input_dir / f"LineLength.{patient_id}.{filename}.npz"
        out_path = input_dir / f"SpikeTimes.{patient_id}.{filename}.npz"
        
        # Check if the Line-Length input file exists
        if not ll_path.is_file():
            logger.debug(f"Line-Length input file missing for clip {filename}. Skipping.")
            continue
            
        # Resumability check
        if out_path.is_file() and not overwrite:
            logger.debug(f"SpikeTimes output already exists for clip {filename}. Skipping.")
            skipped_count += 1
            continue
            
        try:
            # Step 1: Load Line-Length npz
            with np.load(str(ll_path), allow_pickle=True) as ll_npz:
                ll_dict = {
                    "signal": ll_npz["signal"],
                    "axis_ord": ll_npz["axis_ord"],
                    "sample": ll_npz["sample"][()],
                    "channel": ll_npz["channel"][()],
                    "kernel": ll_npz["kernel"][()]
                }
            stored_dur = float(np.asarray(ll_dict["kernel"]["duration"]).flat[0])
            if not np.isclose(stored_dur, ll_dur):
                raise ValueError(
                    f"LineLength duration {stored_dur} does not match requested {ll_dur}"
                )
            
            # Step 2: Compute SpikeTimes crossings
            spk_dict = apply_spiketimes(ll_dict)
            save_npz_atomic(str(out_path), **spk_dict)
            
            processed_count += 1
        except Exception as e:
            logger.warning(f"Failed to process SpikeTimes for clip {filename}: {e}", exc_info=True)
            
    logger.info(f"Completed Line-Length SpikeTimes for patient {patient_id}. Processed: {processed_count}, Skipped: {skipped_count}")
    return processed_count

