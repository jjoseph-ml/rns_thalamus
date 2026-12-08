import os
import json
import tempfile
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from support_stim import clip_signal, serve_clips
from rns_net_reorg import config
from rns_net_reorg.io import catalog as catalog_mod
from rns_net_reorg.preproc import stim_blank as stim_blank_mod
from rns_net_reorg.preproc.stim_blank import (
    StimDetectionError,
    blank_stim_intervals,
    find_stim_intervals,
    merge_intervals,
    nan_hold_sample,
    run_stim_detection_patient,
    stim_pad_samples,
)

def test_nan_hold_sample_basic():
    # Setup mock data with 100 samples, 4 channels
    n_samples = 100
    n_chan = 4
    signal = np.arange(n_samples * n_chan, dtype=np.float64).reshape((n_samples, n_chan))
    
    # Insert a flatline hold of 15 samples at indices 30 to 44 (inclusive)
    # The mean signal will be flat here
    flat_val = signal[30, :].copy()
    signal[30:45, :] = flat_val
    
    data_dict = {
        "signal": signal.copy(),
        "sample": {"timestamp": np.arange(n_samples), "filename": ["test.dat"] * n_samples},
        "channel": {"label": ["Ch1", "Ch2", "Ch3", "Ch4"]}
    }
    
    # Run with hold_sample=10, pad_sample=5
    detect_dict = nan_hold_sample(data_dict, hold_sample=10, pad_sample=5)
    
    assert detect_dict is not None
    assert len(detect_dict["onset_ix"]) == 1
    assert detect_dict["onset_ix"][0] == 30
    # i2 was 44. pad_sample = 5, so i2_padded = 44 + 5 = 49
    assert detect_dict["offset_ix"][0] == 49
    
    # Check linear interpolation:
    # Boundary points should be left_idx = 29, right_idx = 50
    # Interpolated values should match exact line between those points
    interpolated_signal = data_dict["signal"]
    for ch in range(n_chan):
        val_left = signal[29, ch]
        val_right = signal[50, ch]
        expected_line = np.linspace(val_left, val_right, 50 - 29 + 1)
        
        # Verify the segment in the modified signal is interpolated
        # Index range 30 to 49 is what got overwritten
        segment = interpolated_signal[30:50, ch]
        expected_segment = expected_line[1:-1]
        
        assert np.allclose(segment, expected_segment)

def test_nan_hold_sample_out_of_bounds():
    n_samples = 100
    signal = np.arange(n_samples * 4, dtype=np.float64).reshape((n_samples, 4))
    
    # Flat segment from 80 to 95 (length 15)
    signal[80:96, :] = signal[80, :]
    
    data_dict = {"signal": signal}
    
    # pad_sample = 10 -> padded offset = 95 + 10 = 105 (out of bounds)
    detect_dict = nan_hold_sample(data_dict, hold_sample=10, pad_sample=10)
    
    assert np.all(np.isnan(data_dict["signal"][80:, :]))
    assert not np.any(np.isnan(data_dict["signal"][:80, :]))
    assert detect_dict == {"onset_ix": [80], "offset_ix": [99]}

def test_nan_hold_sample_first_sample_guard():
    # If flatline starts at index 0 (which can happen if onset is forced at 0)
    n_samples = 50
    signal = np.arange(n_samples * 4, dtype=np.float64).reshape((n_samples, 4))
    
    # Make indices 0 to 20 flat
    signal[0:21, :] = 100.0
    original = signal.copy()
    
    data_dict = {"signal": signal}
    
    # Onset will be forced at 0 because of offset at 20 but no onset
    detect_dict = nan_hold_sample(data_dict, hold_sample=10, pad_sample=0)
    
    # Verify no wrap-around exception was raised
    assert detect_dict is not None
    assert detect_dict["onset_ix"][0] == 0
    assert detect_dict["offset_ix"][0] == 20
    
    # ST2-13: left boundary clamps to 0, so [0..20] is a straight line from 100.0 to signal[21, ch]
    assert not np.any(np.isnan(data_dict["signal"]))
    for ch in range(4):
        expected_line = np.linspace(100.0, original[21, ch], 22)[:-1]
        np.testing.assert_allclose(data_dict["signal"][0:21, ch], expected_line, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(data_dict["signal"][21:], original[21:])

def test_run_stim_detection_raises_when_every_clip_fails(tmp_path, monkeypatch):
    catalog = pd.DataFrame(
        [
            {
                "Filename": "100000000000000007.dat",
                "Sampling rate": float("nan"),
                "ECoG length": 90.124,
                "Waveform count": float("nan"),
            }
        ]
    )
    monkeypatch.setattr(stim_blank_mod, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(stim_blank_mod, "load_catalog", lambda _pid: catalog)

    with pytest.raises(StimDetectionError, match="every clip"):
        stim_blank_mod.run_stim_detection_patient("11000001")

    assert not (tmp_path / "11000001").exists()


def test_merge_intervals():
    # Empty intervals
    assert merge_intervals([]) == []
    
    # Disjoint intervals
    assert merge_intervals([(10, 20), (30, 40)]) == [(10, 20), (30, 40)]
    
    # Overlapping intervals
    assert merge_intervals([(10, 25), (20, 30)]) == [(10, 30)]
    
    # Nested intervals
    assert merge_intervals([(10, 40), (20, 30)]) == [(10, 40)]
    
    # Touching/adjacent intervals
    assert merge_intervals([(10, 20), (20, 30)]) == [(10, 30)]
    assert merge_intervals([(10, 20), (21, 30)]) == [(10, 30)]
    assert merge_intervals([(10, 20), (22, 30)]) == [(10, 20), (22, 30)]
    
    # Unsorted input
    assert merge_intervals([(20, 30), (10, 25)]) == [(10, 30)]
    
    # Multiple overlaps and chains
    input_intervals = [(5, 10), (12, 15), (14, 20), (25, 30), (8, 13)]
    # sorted: (5,10), (8,13), (12,15), (14,20), (25,30)
    # merged: (5,20), (25,30)
    assert merge_intervals(input_intervals) == [(5, 20), (25, 30)]


def _ramp(n_samples, inclusive_flat_runs=()):
    signal = np.arange(n_samples * 4, dtype=np.float64).reshape((n_samples, 4))
    for start, stop in inclusive_flat_runs:
        signal[start : stop + 1, :] = signal[start, :]
    return signal


def test_overlapping_stims_get_one_straight_line():
    original = clip_signal(200, [(20, 34), (40, 54)])
    signal = original.copy()
    intervals = find_stim_intervals(signal, hold_sample=10, pad_sample=10)
    assert intervals == [(20, 64)]

    blank_stim_intervals(signal, intervals)
    for ch in range(4):
        line = np.linspace(original[19, ch], original[65, ch], 65 - 19 + 1)
        assert np.allclose(signal[20:65, ch], line[1:-1])
    assert np.array_equal(signal[:20], original[:20])
    assert np.array_equal(signal[65:], original[65:])


def test_overlap_reaching_end_is_nan_from_first_onset():
    signal = _ramp(100, [(50, 64), (70, 84)])
    intervals = find_stim_intervals(signal, hold_sample=10, pad_sample=20)
    assert intervals == [(50, 99)]

    blank_stim_intervals(signal, intervals)
    assert np.all(np.isnan(signal[50:, :]))
    assert not np.any(np.isnan(signal[:50, :]))


def test_find_stim_intervals_drops_runs_shorter_than_hold():
    signal = _ramp(100, [(20, 25), (50, 64)])
    assert find_stim_intervals(signal, hold_sample=10, pad_sample=0) == [(50, 64)]


@pytest.mark.parametrize(
    "flat_runs, expected",
    [
        ([(0, 20), (40, 54)], [(40, 54)]),
        ([(40, 54), (85, 99)], [(40, 54)]),
        ([(85, 99)], [(85, 99)]),
        ([(0, 99)], []),
    ],
    ids=["flat_start_dropped", "flat_end_dropped", "flat_end_alone", "fully_flat"],
)
def test_flat_runs_at_clip_edges_keep_todays_rules(flat_runs, expected):
    signal = _ramp(100, flat_runs)
    assert find_stim_intervals(signal, hold_sample=10, pad_sample=0) == expected


def test_stim_pad_samples_reads_padding_when_called(monkeypatch):
    assert stim_pad_samples(250.0) == 250
    monkeypatch.setattr(config, "STIM_PAD_SAMPLE_SEC", 0.5)
    assert stim_pad_samples(250.0) == 125
    monkeypatch.setattr(config, "STIM_PAD_SAMPLE_SEC", 0.1)
    assert stim_pad_samples(249.0) == 25


@pytest.mark.parametrize("fs", [0.0, -250.0, float("nan")])
def test_stim_pad_samples_rejects_bad_rates(fs):
    with pytest.raises(ValueError):
        stim_pad_samples(fs)


def _read_step2(tmp_path, patient_id):
    stim_dir = tmp_path / patient_id / "rns_net_reorg" / "stim_detect"
    frame = pd.read_pickle(stim_dir / f"Summary.Stim_Detect.{patient_id}.pkl")
    meta = json.loads((stim_dir / f"Stim_Detect.Meta.{patient_id}.json").read_text(encoding="utf-8"))
    return frame, meta


def test_step2_sidecar_records_ok_and_failed_clips(tmp_path, monkeypatch):
    patient_id = "123"
    clips = {
        "stim.dat": clip_signal(1500, [(400, 420), (1400, 1450)]),
        "clean.dat": clip_signal(1200, seed=3),
        "missing.dat": FileNotFoundError("no raw file"),
    }
    serve_clips(monkeypatch, tmp_path, clips)

    run_stim_detection_patient(patient_id)

    frame, meta = _read_step2(tmp_path, patient_id)
    assert list(frame.columns) == ["NP_code", "Filename", "StimOnset_ix", "StimOffset_ix", "ReachesEnd"]
    assert frame[["Filename", "StimOnset_ix", "StimOffset_ix", "ReachesEnd"]].values.tolist() == [
        ["stim.dat", 400, 670, False],
        ["stim.dat", 1400, 1499, True],
    ]
    assert meta["stim_hold_sample"] == 10
    assert meta["stim_pad_sec"] == 1.0
    assert meta["clips"] == [
        {"filename": "stim.dat", "status": "ok", "error": None,
         "n_samples": 1500, "sampling_rate": 250.0, "stim_pad_sample": 250},
        {"filename": "clean.dat", "status": "ok", "error": None,
         "n_samples": 1200, "sampling_rate": 250.0, "stim_pad_sample": 250},
        {"filename": "missing.dat", "status": "failed", "error": "no raw file",
         "n_samples": None, "sampling_rate": 250.0, "stim_pad_sample": 250},
    ]


def test_step2_records_null_rate_for_clip_with_bad_rate(tmp_path, monkeypatch):
    patient_id = "123"
    catalog = serve_clips(monkeypatch, tmp_path, {"ok.dat": clip_signal(500), "bad.dat": clip_signal(500)})
    catalog.loc[1, "Sampling rate"] = float("nan")

    run_stim_detection_patient(patient_id)

    _frame, meta = _read_step2(tmp_path, patient_id)
    bad = meta["clips"][1]
    assert bad["status"] == "failed"
    assert (bad["n_samples"], bad["sampling_rate"], bad["stim_pad_sample"]) == (None, None, None)


def test_step2_missing_catalog_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(stim_blank_mod, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(catalog_mod, "PATIENTS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        run_stim_detection_patient("123")
    assert not (tmp_path / "123" / "rns_net_reorg").exists()


def test_step2_empty_catalog_writes_empty_pickle_and_sidecar(tmp_path, monkeypatch):
    patient_id = "123"
    serve_clips(monkeypatch, tmp_path, {})

    df_out = run_stim_detection_patient(patient_id)

    assert df_out.empty
    frame, meta = _read_step2(tmp_path, patient_id)
    assert frame.empty
    assert list(frame.columns) == ["NP_code", "Filename", "StimOnset_ix", "StimOffset_ix", "ReachesEnd"]
    assert meta["clips"] == []


def test_step2_all_fail_rerun_leaves_previous_outputs(tmp_path, monkeypatch):
    patient_id = "123"
    clips = {"stim.dat": clip_signal(1500, [(400, 420)])}
    serve_clips(monkeypatch, tmp_path, clips)
    run_stim_detection_patient(patient_id)
    before = _read_step2(tmp_path, patient_id)

    clips["stim.dat"] = FileNotFoundError("raw file removed")
    with pytest.raises(StimDetectionError, match="every clip"):
        run_stim_detection_patient(patient_id)

    after = _read_step2(tmp_path, patient_id)
    assert after[0].equals(before[0])
    assert after[1] == before[1]
