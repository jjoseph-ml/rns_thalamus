import importlib.util
import os
import numpy as np
import pandas as pd
from pathlib import Path

from support_stim import clip_signal, serve_clips
from rns_net_reorg.preproc import npspkdetect as npspkdetect_module
from rns_net_reorg.preproc.npspkdetect import apply_bpass, apply_npspkdetect, run_npspkdetect_patient
from rns_net_reorg.config import DESAI_THRESHOLDS

WORKSPACE = Path(__file__).resolve().parents[2]


def _load_script(name):
    path = WORKSPACE / "scripts" / name
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def test_apply_bpass_basic():
    # Construct a signal with a low-frequency noise (5 Hz) and a high-frequency signal (50 Hz)
    # 5 Hz should be heavily attenuated because wp = [10, 100], ws = [8, 102]
    # 50 Hz is in the passband and should be preserved.
    fs = 250.0
    T = 1000
    t = np.arange(T) / fs
    
    # 5 Hz component (amplitude 10.0)
    sig_5hz = 10.0 * np.sin(2 * np.pi * 5.0 * t)
    # 50 Hz component (amplitude 1.0)
    sig_50hz = 1.0 * np.sin(2 * np.pi * 50.0 * t)
    
    signal = (sig_5hz + sig_50hz).reshape(-1, 1)
    
    # Filter
    filtered = apply_bpass(signal, fs)
    
    # Check that 5 Hz component is attenuated (its standard deviation should be close to 0)
    # Standard deviation of 5 Hz sine wave of amp 10 would be 10 / sqrt(2) = 7.07
    # But after filtering, it should be heavily reduced.
    # The 50 Hz component should be preserved (standard deviation approx 1 / sqrt(2) = 0.707)
    # So the total filtered signal standard deviation should be very close to 0.707
    filtered_std = np.std(filtered)
    assert np.isclose(filtered_std, 1.0 / np.sqrt(2.0), atol=0.1)


def test_apply_npspkdetect_mock():
    # Construct mock data dict with a large injected spike at index 100 on channel 1
    fs = 250.0
    T = 500
    t = np.arange(T) / fs
    n_chan = 4
    
    # Create white noise
    np.random.seed(42)
    signal = np.random.normal(0, 1.0, (T, n_chan))
    
    # Inject large spike (amplitude 50) at index 100 of channel 1
    signal[100, 1] = 50.0
    
    data_dict = {
        "signal": signal,
        "sample": {
            "timestamp": t,
            "filename": np.array(["mock.dat"] * T)
        },
        "channel": {
            "label": np.array(["Ch1", "Ch2", "Ch3", "Ch4"], dtype=object)
        }
    }
    
    # Run detector
    spk_dict = apply_npspkdetect(data_dict)
    
    assert "signal" in spk_dict
    assert "axis_ord" in spk_dict
    assert "sample" in spk_dict
    assert "kernel" in spk_dict
    
    # Check shape: [T x N_thresholds x N_channels]
    n_thr = len(DESAI_THRESHOLDS)
    assert spk_dict["signal"].shape == (T, n_thr, n_chan)
    assert spk_dict["signal"].dtype == bool
    
    # The index 100 of channel 1 should be detected as True for lower thresholds
    # e.g., threshold 1.0 (index 0)
    assert spk_dict["signal"][100, 0, 1] == True
    
    # It should not detect a spike at index 100 on channel 0 (which has no injected spike) at high thresholds
    # e.g., threshold 15.0 (index 28)
    assert spk_dict["signal"][100, 28, 0] == False


def test_run_npspkdetect_patient_writes_and_resumes(tmp_path, monkeypatch):
    patient_id = "123"
    clips = {
        "a.dat": clip_signal(500, seed=1),
        "b.dat": clip_signal(500, seed=2),
    }
    serve_clips(monkeypatch, tmp_path, clips, npspkdetect_module)

    assert run_npspkdetect_patient(patient_id) == 2
    assert run_npspkdetect_patient(patient_id) == 0
    assert run_npspkdetect_patient(patient_id, overwrite=True) == 2

    path = (
        tmp_path / patient_id / "rns_net_reorg" / "npspkdetect"
        / f"NPSpkDetect.{patient_id}.a.dat.npz"
    )
    with np.load(path, allow_pickle=True) as data:
        assert "signal" in data
        assert "axis_ord" in data
        assert "sample" in data
        assert "kernel" in data
        sample = data["sample"][()]
        assert "timestamp" in sample
        assert "filename" in sample


def test_extract_npspkdetect_counts_only_npspkdetect_files(tmp_path, monkeypatch, capsys):
    script = _load_script("004_extract_npspkdetect.py")
    patient_id = "42"
    monkeypatch.setattr(script, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(script, "is_thalamic_patient", lambda _pid: True)
    monkeypatch.setattr(script, "run_npspkdetect_patient", lambda _pid, overwrite=False: 0)

    out_dir = tmp_path / patient_id / "rns_net_reorg" / "npspkdetect"
    out_dir.mkdir(parents=True)
    (out_dir / f"NPSpkDetect.{patient_id}.clip.dat.npz").write_bytes(b"")
    (out_dir / f"NPSPKDETECT_FEAT.Pre_Trigger.{patient_id}.npz").write_bytes(b"")

    script.process_patient(patient_id)
    assert "Total NPSpkDetect files on disk: 1" in capsys.readouterr().out
