import logging
import os
import warnings
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from rns_net_reorg.preproc.line_length import (
    apply_linelength,
    fconv_nan,
    get_linelength_dir,
    run_spiketimes_patient,
)

def test_fconv_nan_with_nans():
    # signal: [5 x 1] with NaN at index 2
    signal = np.array([1.0, 2.0, np.nan, 4.0, 5.0], dtype=float).reshape(-1, 1)
    kernel = np.ones((3, 1))
    
    # 1. Test interp_nan = True
    out_interp = fconv_nan(kernel, signal, interp_nan=True)
    assert out_interp.shape == (5, 1, 1)
    assert not np.any(np.isnan(out_interp))
    
    # Index 2: window [2.0, NaN, 4.0] -> zeroed: [2.0, 0.0, 4.0] -> sum = 6.0
    # norm_term: sqrt(2) (since only 2 points are valid in window)
    # expected = 6 / sqrt(2) = 4.24264
    expected_2 = 6.0 / np.sqrt(2.0)
    assert np.allclose(out_interp[2, 0, 0], expected_2)
    
    # 2. Test interp_nan = False (should put NaN back at index 2)
    out_no_interp = fconv_nan(kernel, signal, interp_nan=False)
    assert out_no_interp.shape == (5, 1, 1)
    assert np.isnan(out_no_interp[2, 0, 0])
    assert not np.isnan(out_no_interp[1, 0, 0])


def test_fconv_nan_even_kernel_step_centering():
    # Step between samples 99 and 100 -> abs diff has a unit impulse at index 100.
    # Starting the 10-sample window at K // 2 = 5 centres the response on 95..104.
    signal = np.zeros((200, 1), dtype=float)
    signal[100:, 0] = 1.0
    abs_diff = np.abs(np.diff(signal, axis=0))
    abs_diff_prepended = np.concatenate((np.zeros((1, 1)), abs_diff), axis=0)

    out = fconv_nan(np.ones((10, 1)), abs_diff_prepended, interp_nan=True)
    values = out[:, 0, 0]

    assert np.allclose(values[95:105], 1.0 / np.sqrt(10.0), rtol=0.0, atol=1e-12)
    outside = np.concatenate((values[:95], values[105:]))
    assert np.allclose(outside, 0.0, rtol=0.0, atol=1e-12)


def test_fconv_nan_odd_kernel_matches_scipy_same():
    from scipy.signal import fftconvolve

    rng = np.random.default_rng(7)
    signal = rng.normal(size=(50, 2))
    kernel = np.ones((3, 1))

    out = fconv_nan(kernel, signal, interp_nan=True)

    valid = np.ones(signal.shape[0], dtype=float)
    k_col = kernel[:, 0]
    norm = np.sqrt(fftconvolve(valid, np.abs(k_col**2), mode="same"))
    for ch in range(signal.shape[1]):
        expected = fftconvolve(signal[:, ch], k_col, mode="same") / norm
        assert np.allclose(out[:, 0, ch], expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("ll_dur", "expected_samples", "expected_fs"),
    [
        (0.04, 125, 125.0),
        (0.08, 50, 50.0),
        (0.16, 25, 25.0),
        (0.32, 13, 12.5),
    ],
)
def test_apply_linelength_explore_output_rates(ll_dur, expected_samples, expected_fs):
    fs = 250.0
    n_samples = 250
    timestamps = np.arange(n_samples) / fs
    signal = np.column_stack(
        [(ch + 1) * np.arange(n_samples, dtype=float) for ch in range(4)]
    )
    data_dict = {
        "signal": signal,
        "sample": {
            "timestamp": timestamps,
            "filename": np.array(["mock.dat"] * n_samples),
        },
        "channel": {"label": np.array(["a", "b", "c", "d"], dtype=object)},
    }

    result = apply_linelength(data_dict, ll_dur=ll_dur)

    assert "signal" in result
    assert "axis_ord" in result
    assert "sample" in result
    assert "channel" in result
    assert "kernel" in result
    assert np.array_equal(result["axis_ord"], ["sample", "kernel", "channel"])
    assert result["signal"].shape == (expected_samples, 1, 4)
    assert len(result["sample"]["timestamp"]) == expected_samples
    assert len(result["sample"]["filename"]) == expected_samples
    assert np.isclose(
        1.0 / np.median(np.diff(result["sample"]["timestamp"])), expected_fs
    )
    assert np.isclose(result["kernel"]["duration"][0], ll_dur)

    # Exact closed-form values for a unit-step ramp (ch + 1) * n:
    # prepended abs-diff is 0 at index 0 and (ch + 1) at indices 1..T-1;
    # centered boxcar of even length K at index i spans [max(0, i - K//2 + 1), min(T - 1, i + K//2)].
    kernel_len = int(round(ll_dur * fs))
    half = kernel_len // 2
    q = int(round(fs / (4.0 / ll_dur)))
    dec_indices = np.arange(0, n_samples, q)
    expected = np.empty((len(dec_indices), 1, 4), dtype=float)
    for out_i, raw_i in enumerate(dec_indices):
        lo = max(0, int(raw_i) - half + 1)
        hi = min(n_samples - 1, int(raw_i) + half)
        n_valid = hi - lo + 1
        n_nonzero = n_valid - 1 if lo == 0 else n_valid
        scale = n_nonzero / np.sqrt(n_valid)
        for ch in range(4):
            expected[out_i, 0, ch] = (ch + 1) * scale
    np.testing.assert_allclose(result["signal"], expected, rtol=1e-12, atol=1e-12)


def test_ll_duration_explore_directories(tmp_path, monkeypatch):
    from rns_net_reorg.preproc import line_length

    monkeypatch.setattr(line_length, "PATIENTS_DIR", tmp_path)
    canonical = tmp_path / "123" / "rns_net_reorg" / "linelength"

    assert get_linelength_dir("123", 0.04) == canonical
    assert get_linelength_dir("123", 0.08) == canonical / "explore_0p08"
    assert get_linelength_dir("123", 0.16) == canonical / "explore_0p16"
    assert get_linelength_dir("123", 0.32) == canonical / "explore_0p32"
    with pytest.raises(ValueError, match="Unsupported LL duration"):
        get_linelength_dir("123", 0.1)


def test_get_linelength_dir_explicit_patients_dir(tmp_path):
    from rns_net_reorg.preproc import line_length

    expected = tmp_path / "123" / "rns_net_reorg" / "linelength" / "explore_0p08"
    assert get_linelength_dir("123", 0.08, patients_dir=tmp_path) == expected
    assert get_linelength_dir("123", 0.08, patients_dir=str(tmp_path)) == expected
    assert (
        get_linelength_dir("123", 0.08)
        == line_length.PATIENTS_DIR / "123" / "rns_net_reorg" / "linelength" / "explore_0p08"
    )


def test_spiketimes_explore_reads_and_writes_matching_directory(tmp_path, monkeypatch):
    from rns_net_reorg.preproc import line_length

    patient_id = "123"
    filename = "clip.dat"
    monkeypatch.setattr(line_length, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(
        line_length,
        "load_catalog",
        lambda _patient_id: pd.DataFrame({"Filename": [filename]}),
    )
    explore_dir = get_linelength_dir(patient_id, 0.08)
    explore_dir.mkdir(parents=True)
    signal = np.random.default_rng(0).normal(size=(100, 1, 4))
    np.savez(
        explore_dir / f"LineLength.{patient_id}.{filename}.npz",
        signal=signal,
        axis_ord=np.array(["sample", "kernel", "channel"], dtype=object),
        sample={
            "timestamp": np.arange(100) / 50.0,
            "filename": np.array([filename] * 100),
        },
        channel={"label": np.array(["a", "b", "c", "d"], dtype=object)},
        kernel={"duration": np.array([0.08])},
    )

    assert run_spiketimes_patient(patient_id, ll_dur=0.08) == 1
    assert (
        explore_dir / f"SpikeTimes.{patient_id}.{filename}.npz"
    ).is_file()
    assert not (
        explore_dir.parent / f"SpikeTimes.{patient_id}.{filename}.npz"
    ).exists()


def test_run_spiketimes_patient_writes_and_resumes(tmp_path, monkeypatch):
    from rns_net_reorg.preproc import line_length

    patient_id = "123"
    filename = "clip.dat"
    monkeypatch.setattr(line_length, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(
        line_length,
        "load_catalog",
        lambda _patient_id: pd.DataFrame({"Filename": [filename]}),
    )
    canonical_dir = get_linelength_dir(patient_id, 0.04)
    canonical_dir.mkdir(parents=True)
    signal = np.random.default_rng(0).normal(size=(100, 1, 4))
    np.savez(
        canonical_dir / f"LineLength.{patient_id}.{filename}.npz",
        signal=signal,
        axis_ord=np.array(["sample", "kernel", "channel"], dtype=object),
        sample={
            "timestamp": np.arange(100) / 125.0,
            "filename": np.array([filename] * 100),
        },
        channel={"label": np.array(["a", "b", "c", "d"], dtype=object)},
        kernel={"duration": np.array([0.04])},
    )

    assert run_spiketimes_patient(patient_id) == 1
    assert run_spiketimes_patient(patient_id) == 0
    assert run_spiketimes_patient(patient_id, overwrite=True) == 1

    path = canonical_dir / f"SpikeTimes.{patient_id}.{filename}.npz"
    with np.load(path, allow_pickle=True) as data:
        assert "signal" in data
        assert "threshold" in data
        assert "kernel" in data
        assert "channel" in data
        assert "axis_ord" in data
        assert np.array_equal(data["threshold"][()]["name"], list(range(1, 21)))


def _write_linelength(folder, patient_id, filename, duration):
    np.savez(
        folder / f"LineLength.{patient_id}.{filename}.npz",
        signal=np.random.default_rng(0).normal(size=(100, 1, 4)),
        axis_ord=np.array(["sample", "kernel", "channel"], dtype=object),
        sample={
            "timestamp": np.arange(100) / 125.0,
            "filename": np.array([filename] * 100),
        },
        channel={"label": np.array(["a", "b", "c", "d"], dtype=object)},
        kernel={"duration": np.array([duration])},
    )


def test_run_spiketimes_patient_skips_missing_input_and_rejects_wrong_duration(
    tmp_path, monkeypatch, caplog
):
    from rns_net_reorg.preproc import line_length

    patient_id = "123"
    # The good clip is last, so its output proves the loop went on past both failures.
    filenames = ["missing.dat", "wrong.dat", "good.dat"]
    monkeypatch.setattr(line_length, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(
        line_length,
        "load_catalog",
        lambda _patient_id: pd.DataFrame({"Filename": filenames}),
    )
    folder = get_linelength_dir(patient_id, 0.04)
    folder.mkdir(parents=True)
    _write_linelength(folder, patient_id, "wrong.dat", 0.08)
    _write_linelength(folder, patient_id, "good.dat", 0.04)

    with caplog.at_level(logging.WARNING, logger="rns_net_reorg"):
        processed = run_spiketimes_patient(patient_id, ll_dur=0.04)

    assert processed == 1
    written = sorted(p.name for p in folder.glob("SpikeTimes.*.npz"))
    assert written == [f"SpikeTimes.{patient_id}.good.dat.npz"]
    # Exactly one warning: a missing input is skipped silently, not failed.
    warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings_logged) == 1
    message = warnings_logged[0].getMessage()
    assert "wrong.dat" in message
    assert "does not match requested" in message


def test_apply_spiketimes_one_sample_series_has_no_onsets():
    from rns_net_reorg.preproc.line_length import apply_spiketimes

    ll_dict = {
        "signal": np.array([[[1.0, 2.0, 3.0, 4.0]]]),
        "sample": {"timestamp": np.array([1.6e9])},
        "channel": {"label": np.array(["a", "b", "c", "d"], dtype=object)},
        "kernel": {"duration": np.array([0.04])},
    }
    # Warnings are errors: without the one-sample branch, np.median of an empty
    # diff warns. Without this filter Fs would be NaN and the cells still empty.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spk = apply_spiketimes(ll_dict)

    assert spk["signal"].shape == (20, 1, 4)
    assert np.array_equal(spk["threshold"]["name"], list(range(1, 21)))
    assert all(len(cell) == 0 for cell in spk["signal"].flat)


def test_apply_spiketimes_mock():
    from rns_net_reorg.preproc.line_length import apply_spiketimes
    
    # Decimated sampling rate = 125 Hz
    fs_dec = 125.0
    T_dec = 500  # 4 seconds
    n_chan = 4
    
    # 1. Base signal with minor wiggles
    np.random.seed(42)
    signal = np.random.normal(1.0, 0.1, (T_dec, 1, n_chan))
    
    # 2. Inject peaks for channel 1
    # First peak at sample 100 (t = 0.8s)
    signal[100, 0, 1] = 10.0
    
    # Second peak at sample 130 (t = 1.04s) -> delta t = 0.24s (within 0.5s refractory window)
    signal[130, 0, 1] = 10.0
    
    # Third peak at sample 250 (t = 2.0s) -> delta t = 1.2s (outside refractory window)
    signal[250, 0, 1] = 10.0
    
    ll_dict = {
        "signal": signal,
        "sample": {
            "timestamp": np.arange(T_dec) / fs_dec,
            "filename": np.array(["mock.dat"] * T_dec)
        },
        "channel": {
            "label": np.array(["Ch1", "Ch2", "Ch3", "Ch4"], dtype=object)
        },
        "kernel": {
            "duration": np.array([0.04])
        }
    }
    
    # Run
    spk_dict = apply_spiketimes(ll_dict)
    
    assert "signal" in spk_dict
    assert "threshold" in spk_dict
    assert "axis_ord" in spk_dict
    
    # Shape: [20 thresholds x 1 kernel x 4 channels]
    assert spk_dict["signal"].shape == (20, 1, 4)
    assert spk_dict["signal"].dtype == object
    
    # For threshold 5 (index 4), Ch 1 should have exactly 2 crossings:
    # First: sample 100 (onset at index 99 -> 0.792s)
    # Second: sample 250 (onset at index 249 -> 1.992s). The sample 130 crossing is ignored due to the 0.5s refractory period!
    ch1_spikes = spk_dict["signal"][4, 0, 1]
    assert len(ch1_spikes) == 2
    assert np.isclose(ch1_spikes[0], 99.0 / fs_dec)
    assert np.isclose(ch1_spikes[1], 249.0 / fs_dec)
    
    # Other channels should have 0 spikes at high thresholds (e.g. Z = 15, index 14)
    assert len(spk_dict["signal"][14, 0, 0]) == 0


def test_apply_spiketimes_uses_loaded_series_rate():
    from rns_net_reorg.preproc.line_length import apply_spiketimes

    fs_dec = 50.0
    # Non-zero MAD baseline (|z| ~ 0.67 < 1) so this does not rely on the zero-spread shortcut.
    signal = np.tile([0.9, 1.1], 50).reshape(100, 1, 1).repeat(4, axis=2)
    signal[25, 0, 0] = 100.0
    ll_dict = {
        "signal": signal,
        "sample": {"timestamp": np.arange(100) / fs_dec},
        "channel": {"label": np.array(["a", "b", "c", "d"], dtype=object)},
        "kernel": {"duration": np.array([0.08])},
    }

    spikes = apply_spiketimes(ll_dict)["signal"][0, 0, 0]

    assert np.allclose(spikes, [24.0 / fs_dec])


_NAN_FS = 125.0


def _nan_edge_spikes(edit):
    """Z = 5 onsets (seconds) of channel 1, with ``edit`` applied to its signal.

    The baseline alternates 0.9 / 1.1: non-zero MAD, and |z| stays below
    about 1.35 away from the injected peaks. Warnings are errors, so a NaN must not
    trigger a RuntimeWarning.
    """
    from rns_net_reorg.preproc.line_length import apply_spiketimes

    T = 500
    signal = np.tile([0.9, 1.1], T // 2).reshape(T, 1, 1).repeat(4, axis=2)
    edit(signal[:, 0, 1])
    ll_dict = {
        "signal": signal,
        "sample": {"timestamp": np.arange(T) / _NAN_FS},
        "channel": {"label": np.array(["a", "b", "c", "d"], dtype=object)},
        "kernel": {"duration": np.array([0.04])},
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return apply_spiketimes(ll_dict)["signal"][4, 0, 1]


def test_apply_spiketimes_nan_to_high_is_not_an_onset():
    def edit(ch):
        ch[100:110] = np.nan
        ch[110] = 10.0

    assert len(_nan_edge_spikes(edit)) == 0


def test_apply_spiketimes_high_to_nan_is_not_an_onset():
    # The high value is the first sample, so no valid low-to-high step exists.
    def edit(ch):
        ch[0] = 10.0
        ch[1:10] = np.nan

    assert len(_nan_edge_spikes(edit)) == 0


def test_apply_spiketimes_onset_after_nan_and_low_sample_is_kept():
    def edit(ch):
        ch[100:110] = np.nan  # ch[110] stays at baseline
        ch[111] = 10.0

    assert np.allclose(_nan_edge_spikes(edit), [110 / _NAN_FS])


def test_apply_spiketimes_nan_edge_does_not_suppress_a_later_onset():
    # The NaN-to-high edge at 110 must not start the 0.5 s refractory period:
    # the real onset 40 samples (0.32 s) later has to survive.
    def edit(ch):
        ch[100:110] = np.nan
        ch[110] = 10.0
        ch[150] = 10.0

    assert np.allclose(_nan_edge_spikes(edit), [149 / _NAN_FS])

