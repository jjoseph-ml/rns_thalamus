import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rns_net_reorg.connectivity import aggregate
from rns_net_reorg.connectivity import plv
from rns_net_reorg import config
from rns_net_reorg.preproc import aggregate_pretrigger


CHANNELS = np.array(["A", "B", "C", "D"])
FREQS = np.logspace(np.log10(96), np.log10(3), 25)
FS = 62.5


def _wavelet_dict(
    n_samples=100,
    fs=FS,
    phase_offsets=None,
    freqs=None,
    start_time=0.0,
):
    freqs = FREQS if freqs is None else np.asarray(freqs, dtype=float)
    timestamps = start_time + np.arange(n_samples) / fs
    if phase_offsets is None:
        phase_offsets = [0.0, 0.0, 0.0, 0.0]
    signal = np.zeros((n_samples, len(freqs), 4), dtype=np.complex128)
    for channel_index, offset in enumerate(phase_offsets):
        for freq_index, frequency in enumerate(freqs):
            phase = 2.0 * np.pi * frequency * (timestamps - start_time) + offset
            signal[:, freq_index, channel_index] = np.exp(1j * phase)
    return {
        "signal": signal,
        "axis_ord": np.array(["sample", "wavelet", "channel"], dtype=object),
        "sample": {
            "timestamp": timestamps,
            "filename": np.array(["clip.dat"] * n_samples),
            "fs_output": np.array(fs, dtype=float),
        },
        "wavelet": {
            "freqs": freqs,
            "cycles": np.full(freqs.shape, 6.0),
        },
        "channel": {"label": CHANNELS.copy()},
    }


def _spike_dict(spike_times_by_channel=None):
    spike_signal = np.empty((20, 1, 4), dtype=object)
    for index in np.ndindex(spike_signal.shape):
        spike_signal[index] = np.array([], dtype=float)
    if spike_times_by_channel:
        for channel_index, times in spike_times_by_channel.items():
            spike_signal[3, 0, channel_index] = np.asarray(times, dtype=float)
    return {
        "signal": spike_signal,
        "threshold": {"name": np.arange(1, 21, dtype=int)},
        "kernel": {"duration": np.array([0.04])},
        "channel": {"label": CHANNELS.copy()},
        "axis_ord": np.array(["threshold", "kernel", "channel"], dtype=object),
    }


def test_calc_plv_perfect_lock_is_one():
    data = _wavelet_dict(phase_offsets=[0.0, 0.0, np.pi / 2, np.pi / 2])
    result = plv.calc_plv(data)
    assert result.shape == (25, 6)
    # Pairs (0,1) and (2,3) are perfectly locked (constant phase offset).
    assert np.allclose(result[:, 0], 1.0, atol=1e-10)
    assert np.allclose(result[:, 5], 1.0, atol=1e-10)


def test_calc_plv_random_phase_is_low():
    rng = np.random.default_rng(0)
    data = _wavelet_dict(n_samples=2000)
    random_phase = rng.uniform(0.0, 2.0 * np.pi, size=data["signal"].shape)
    data["signal"] = np.exp(1j * random_phase)
    result = plv.calc_plv(data)
    assert result.shape == (25, 6)
    assert np.all(result < 0.15)


def test_calc_plv_dead_channel_returns_nan_for_its_pairs():
    data = _wavelet_dict(n_samples=16, phase_offsets=[0.0, 0.0, 0.0, 0.0])
    data["signal"][:, :, 0] = np.nan
    result = plv.calc_plv(data)
    assert np.isnan(result[:, :3]).all()
    assert np.allclose(result[:, 3:], 1.0, atol=1e-10)

    data_zero = _wavelet_dict(n_samples=16, phase_offsets=[0.0, 0.0, 0.0, 0.0])
    data_zero["signal"][:, :, 0] = 0.0 + 0.0j
    res_zero = plv.calc_plv(data_zero)
    assert np.isnan(res_zero[:, :3]).all()
    assert np.allclose(res_zero[:, 3:], 1.0, atol=1e-10)


def test_calc_plv_disjoint_valid_samples_returns_nan():
    data = _wavelet_dict(n_samples=10, phase_offsets=[0.0, 0.0, 0.0, 0.0])
    data["signal"][:5, :, 0] = np.nan
    data["signal"][5:, :, 1] = np.nan
    result = plv.calc_plv(data)
    assert np.isnan(result[:, 0]).all()
    assert np.isfinite(result[:, 1:]).all()
    assert np.allclose(result[:, 1:5], 0.5, atol=1e-10)
    assert np.allclose(result[:, 5], 1.0, atol=1e-10)


def test_calc_plv_genuine_phase_cancellation_stays_zero():
    data = _wavelet_dict(n_samples=4, phase_offsets=[0.0, 0.0, 0.0, 0.0])
    data["signal"] = np.ones((4, len(FREQS), 4), dtype=np.complex128)
    data["signal"][:, :, 1] = np.array([1.0, -1.0, 1.0, -1.0])[:, None]
    data["signal"][0, :, 3] = np.nan  # exercise the masked branch
    result = plv.calc_plv(data)
    assert np.isfinite(result[:, 0]).all()
    assert np.allclose(result[:, 0], 0.0, atol=1e-12)


def _reference_calc_plv(data_dict, cross_freq=False, imag=False):
    """Faithful copy of EpiNetReorgChronicRNS apply_wavelet.calc_plv.

    The reference module imports unavailable optional deps (pyeisen/pyfftw) at
    import time, so the algorithm is inlined here for parity testing.
    """
    assert "wavelet" in data_dict["axis_ord"]
    n_ts = data_dict["sample"]["timestamp"].shape[0]
    n_wv = data_dict["wavelet"]["freqs"].shape[0]
    n_ch = data_dict["channel"]["label"].shape[0]
    x_cn = data_dict["signal"].copy()
    x_a = np.abs(data_dict["signal"])
    x_cn /= x_a
    if np.isnan(x_cn).any():
        x_cn_masked = np.ma.masked_invalid(x_cn).reshape(n_ts, n_wv * n_ch)
        dotted = np.ma.dot(x_cn_masked.T, np.conj(x_cn_masked))
        if imag:
            x_plv = np.abs(dotted.imag / n_ts)
        else:
            x_plv = np.abs(dotted / n_ts)
        x_plv = x_plv.reshape(n_wv, n_ch, n_wv, n_ch)
    else:
        dotted = np.tensordot(x_cn, np.conj(x_cn), axes=((0), (0)))
        if imag:
            x_plv = np.abs(dotted.imag / n_ts)
        else:
            x_plv = np.abs(dotted / n_ts)
    x_plv = np.transpose(x_plv, (0, 2, 1, 3))
    if not cross_freq:
        x_plv = x_plv[np.arange(n_wv), np.arange(n_wv), :, :]
    return np.expand_dims(x_plv, 0)


def test_calc_plv_matches_reference_apply_wavelet():
    data = _wavelet_dict(n_samples=64, phase_offsets=[0.0, 0.2, 0.4, 0.6])
    data["signal"][10:12, :, 1] = np.nan
    local = plv.calc_plv(data)
    reference = _reference_calc_plv(data, cross_freq=False, imag=False)
    triu_ix, triu_iy = np.triu_indices(4, k=1)
    expected = np.asarray(reference[0])[:, triu_ix, triu_iy]
    assert np.allclose(local, expected, equal_nan=True)


def test_subset_pretrigger_uses_actual_fs_not_64hz():
    n_full = int(FS * 40)
    data = _wavelet_dict(n_samples=n_full)
    subset = plv.subset_epoch(data, mode="pre_trigger", epoch_sec=30.0)
    assert subset["signal"].shape[0] == int(FS * 30)  # 1875, not 1920
    assert subset["epoch"] == "Pre_Trigger"
    assert float(subset["epoch_sec"]) == 30.0


def test_pretrigger_cut_keeps_1875_samples_at_the_real_wavelet_rate():
    # ST5-11: we keep 0 <= t - t0 < 30 s (1,875 samples); reference int(Fs * 30) keeps 1,874
    n_samples = 5636
    timestamps = 1_654_286_318.966 + np.arange(n_samples) * 0.0160000324
    assert int((1.0 / np.median(np.diff(timestamps))) * 30.0) == 1874

    data = _wavelet_dict(n_samples=n_samples)
    data["sample"]["timestamp"] = timestamps
    subset = plv.subset_epoch(data, mode="pre_trigger", epoch_sec=30.0)

    kept_timestamps = subset["sample"]["timestamp"]
    assert subset["signal"].shape[0] == 1875
    assert kept_timestamps.size == 1875
    assert kept_timestamps[-1] - timestamps[0] < 30.0
    assert timestamps[kept_timestamps.size] - timestamps[0] >= 30.0


def test_pretrigger_rejects_a_single_timestamp():
    data = _wavelet_dict(n_samples=1)
    with pytest.raises(ValueError, match="timestamps"):
        plv.subset_epoch(data, mode="pre_trigger", epoch_sec=30.0)


def test_despike_pad_uses_truncated_int_fs_times_quarter():
    assert int(FS * 0.25) == 15
    data = _wavelet_dict(n_samples=int(FS * 4))
    spikes = _spike_dict({0: [2.0]})
    masked = plv.mask_spikes_on_wavelet(data, spikes)
    center = int(np.round(2.0 * FS))
    pad = 15
    assert np.isnan(masked["signal"][center - pad : center + pad, :, 0]).all()
    assert np.isfinite(masked["signal"][center - pad - 1, :, 0]).all()
    assert np.isfinite(masked["signal"][center + pad, :, 0]).all()
    assert np.isfinite(masked["signal"][:, :, 1]).all()


def test_despike_skips_edge_spikes():
    data = _wavelet_dict(n_samples=int(FS * 2))
    spikes = _spike_dict({0: [0.01, 1.99]})
    masked = plv.mask_spikes_on_wavelet(data, spikes)
    assert np.isfinite(masked["signal"]).all()


def test_despiked_plv_with_no_spikes_equals_standard_plv():
    wavelet = _wavelet_dict(
        n_samples=int(FS * 40),
        phase_offsets=[0.0, 0.2, 0.4, 0.6],
    )
    outputs = plv.compute_plv_clip(
        wavelet,
        patient_id="123",
        filename="clip.dat",
        timestamp="2020-01-01 00:00:00",
        spike_dict=_spike_dict(),
    )
    for epoch in (plv.EPOCH_PRE_TRIGGER, plv.EPOCH_FULL):
        std = outputs[f"PLV.{epoch}"]
        despiked = outputs[f"PLVDespiked.{epoch}"]
        np.testing.assert_array_equal(despiked["signal"], std["signal"])
        np.testing.assert_array_equal(
            despiked["masked_fraction_channel"], std["masked_fraction_channel"]
        )
        np.testing.assert_array_equal(
            despiked["masked_fraction_pair"], std["masked_fraction_pair"]
        )


def test_build_plv_payload_records_diagnostics():
    data = _wavelet_dict(n_samples=20)
    data["signal"][:, :, 0] = np.nan
    epoch = plv.subset_epoch(data, mode="full")
    assert epoch["signal"].shape[0] == 20
    assert epoch["epoch"] == "Full"
    payload = plv.build_plv_payload(
        epoch,
        patient_id="123",
        filename="clip.dat",
        timestamp="2020-01-01 00:00:00",
        despiked=False,
    )
    assert payload["signal"].shape == (25, 6)
    assert payload["n_samples"] == 20
    assert np.isclose(payload["masked_fraction_channel"][0], 1.0)
    assert np.allclose(payload["masked_fraction_channel"][1:], 0.0)
    # Pair (0,1) is first upper-triangle pair and is fully masked.
    assert np.isclose(payload["masked_fraction_pair"][0], 1.0)
    assert payload["pair_label"].tolist() == [
        "A.B",
        "A.C",
        "A.D",
        "B.C",
        "B.D",
        "C.D",
    ]


def test_run_plv_patient_writes_both_epochs(tmp_path, monkeypatch):
    patient_id = "123"
    filename = "clip.dat"
    wavelet_dir = tmp_path / patient_id / "rns_net_reorg" / "wavelets"
    ll_dir = tmp_path / patient_id / "rns_net_reorg" / "linelength"
    wavelet_dir.mkdir(parents=True)
    ll_dir.mkdir(parents=True)

    wavelet = _wavelet_dict(n_samples=int(FS * 35))
    spikes = _spike_dict({0: [1.0]})
    np.savez(wavelet_dir / f"Wavelet.{patient_id}.{filename}.npz", **wavelet)
    np.savez(ll_dir / f"SpikeTimes.{patient_id}.{filename}.npz", **spikes)

    catalog = pd.DataFrame(
        {
            "Filename": [filename],
            "ECoG pre-trigger length": [35.0],
            "Raw UTC Timestamp": ["2020-01-01 00:00:00"],
        }
    )
    monkeypatch.setattr(plv, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(plv, "get_wavelet_dir", lambda pid: wavelet_dir)
    monkeypatch.setattr(plv, "get_linelength_dir", lambda pid, _dur: ll_dir)
    monkeypatch.setattr(plv, "load_catalog", lambda _pid: catalog)

    processed = plv.run_plv_patient(patient_id)
    assert processed == 1

    conn = tmp_path / patient_id / "rns_net_reorg" / "connectivity"
    expected = [
        f"PLV.Pre_Trigger.{patient_id}.{filename}.npz",
        f"PLV.Full.{patient_id}.{filename}.npz",
        f"PLVDespiked.Pre_Trigger.{patient_id}.{filename}.npz",
        f"PLVDespiked.Full.{patient_id}.{filename}.npz",
    ]
    for name in expected:
        path = conn / name
        assert path.is_file()
        with np.load(path, allow_pickle=False) as npz:
            assert npz["signal"].shape == (25, 6)
            assert npz["channel_label"].tolist() == CHANNELS.tolist()
            assert int(npz["n_samples"]) > 0

    # Resume should skip when outputs exist.
    processed_again = plv.run_plv_patient(patient_id)
    assert processed_again == 0


def test_run_plv_patient_missing_catalog_raises(tmp_path, monkeypatch):
    monkeypatch.setattr("rns_net_reorg.io.catalog.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(plv, "PATIENTS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        plv.run_plv_patient("no-such-patient")
    assert not (tmp_path / "no-such-patient").exists()


def _prepare_three_plv_clips(tmp_path, monkeypatch):
    patient_id = "123"
    filenames = ["a.dat", "b.dat", "c.dat"]
    wavelet_dir = tmp_path / patient_id / "rns_net_reorg" / "wavelets"
    ll_dir = tmp_path / patient_id / "rns_net_reorg" / "linelength"
    wavelet_dir.mkdir(parents=True)
    ll_dir.mkdir(parents=True)
    for filename in filenames:
        np.savez(
            wavelet_dir / f"Wavelet.{patient_id}.{filename}.npz",
            **_wavelet_dict(n_samples=int(FS * 35)),
        )
        np.savez(
            ll_dir / f"SpikeTimes.{patient_id}.{filename}.npz",
            **_spike_dict({0: [1.0]}),
        )
    catalog = pd.DataFrame(
        {
            "Filename": filenames,
            "ECoG pre-trigger length": [35.0, 35.0, 35.0],
            "Raw UTC Timestamp": ["2020-01-01 00:00:00"] * 3,
        }
    )
    monkeypatch.setattr(plv, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(plv, "get_wavelet_dir", lambda pid: wavelet_dir)
    monkeypatch.setattr(plv, "get_linelength_dir", lambda pid, _dur: ll_dir)
    monkeypatch.setattr(plv, "load_catalog", lambda _pid: catalog)
    return patient_id


def _raise_for_b(exc_type, real_load):
    def load(path):
        if ".b.dat." in Path(path).name:
            raise exc_type("b.dat")
        return real_load(path)

    return load


def _full_plv_exists(tmp_path, patient_id, filename):
    conn = tmp_path / patient_id / "rns_net_reorg" / "connectivity"
    return (conn / f"PLV.Full.{patient_id}.{filename}.npz").is_file()


def test_run_plv_patient_skips_value_error(tmp_path, monkeypatch):
    patient_id = _prepare_three_plv_clips(tmp_path, monkeypatch)
    monkeypatch.setattr(plv, "_load_npz", _raise_for_b(ValueError, plv._load_npz))
    processed = plv.run_plv_patient(patient_id)
    assert processed == 2
    assert _full_plv_exists(tmp_path, patient_id, "a.dat")
    assert not _full_plv_exists(tmp_path, patient_id, "b.dat")
    assert _full_plv_exists(tmp_path, patient_id, "c.dat")


def test_run_plv_patient_propagates_unexpected_error(tmp_path, monkeypatch):
    patient_id = _prepare_three_plv_clips(tmp_path, monkeypatch)
    monkeypatch.setattr(plv, "_load_npz", _raise_for_b(RuntimeError, plv._load_npz))
    with pytest.raises(RuntimeError):
        plv.run_plv_patient(patient_id)


def test_run_plv_patient_propagates_write_error(tmp_path, monkeypatch):
    patient_id = _prepare_three_plv_clips(tmp_path, monkeypatch)

    def fail_write(*_args, **_kwargs):
        raise ValueError("write failed")

    monkeypatch.setattr(plv, "save_npz_atomic", fail_write)
    with pytest.raises(ValueError):
        plv.run_plv_patient(patient_id)


def test_masked_fractions_maps_channel_masks_to_pairs_and_unions_overlaps():
    # bug: pair masks are summed instead of unioned, or pairs are indexed in the wrong order (A.B, A.C, A.D, B.C, B.D, C.D)
    signal = np.ones((5, 2, 4), dtype=complex)
    signal[2, 1, 2] = np.nan  # channel C masked at sample 2
    channel_frac, pair_frac = plv.masked_fractions(signal)
    np.testing.assert_allclose(channel_frac, [0.0, 0.0, 0.2, 0.0])
    np.testing.assert_allclose(pair_frac, [0.0, 0.2, 0.0, 0.2, 0.0, 0.2])  # A.C, B.C, C.D

    signal[2, 0, 0] = np.inf  # channel A also masked at the same sample: A.C must count once
    channel_frac, pair_frac = plv.masked_fractions(signal)
    np.testing.assert_allclose(channel_frac, [0.2, 0.0, 0.2, 0.0])
    np.testing.assert_allclose(pair_frac, [0.2, 0.2, 0.2, 0.2, 0.0, 0.2])  # every pair except B.D


def test_masked_fractions_counts_zero_coefficients_that_calc_plv_masks():
    # bug: a coefficient of exactly 0 becomes NaN in calc_plv (0 / |0|) but was reported as unmasked
    signal = np.ones((4, 2, 4), dtype=complex)
    signal[1, 0, 3] = 0.0  # channel D, one frequency, sample 1
    channel_frac, pair_frac = plv.masked_fractions(signal)
    np.testing.assert_allclose(channel_frac, [0.0, 0.0, 0.0, 0.25])
    np.testing.assert_allclose(pair_frac, [0.0, 0.0, 0.25, 0.0, 0.25, 0.25])  # A.D, B.D, C.D


def _conn_dir(tmp_path, patient_id):
    return tmp_path / patient_id / "rns_net_reorg" / "connectivity"


def _plv_name(patient_id, filename, epoch, despiked):
    prefix = "PLVDespiked" if despiked else "PLV"
    return f"{prefix}.{epoch}.{patient_id}.{filename}.npz"


def _prepare_one_plv_clip(
    tmp_path,
    monkeypatch,
    *,
    n_samples,
    pretrigger_length,
    with_spikes,
    filename="clip.dat",
):
    patient_id = "123"
    wavelet_dir = tmp_path / patient_id / "rns_net_reorg" / "wavelets"
    ll_dir = tmp_path / patient_id / "rns_net_reorg" / "linelength"
    wavelet_dir.mkdir(parents=True)
    ll_dir.mkdir(parents=True)
    np.savez(
        wavelet_dir / f"Wavelet.{patient_id}.{filename}.npz",
        **_wavelet_dict(n_samples=n_samples),
    )
    if with_spikes:
        np.savez(
            ll_dir / f"SpikeTimes.{patient_id}.{filename}.npz",
            **_spike_dict({0: [1.0]}),
        )
    catalog = pd.DataFrame(
        {
            "Filename": [filename],
            "ECoG pre-trigger length": [pretrigger_length],
            "Raw UTC Timestamp": ["2020-01-01 00:00:00"],
        }
    )
    monkeypatch.setattr(plv, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(plv, "get_wavelet_dir", lambda pid: wavelet_dir)
    monkeypatch.setattr(plv, "get_linelength_dir", lambda pid, _dur: ll_dir)
    monkeypatch.setattr(plv, "load_catalog", lambda _pid: catalog)
    return patient_id, filename


def _three_clip_catalog():
    return pd.DataFrame(
        {
            "Filename": ["a.dat", "b.dat", "c.dat"],
            "ECoG pre-trigger length": [35.0, 35.0, 35.0],
            "Raw UTC Timestamp": ["2020-01-01 00:00:00"] * 3,
            "original_index": [0, 1, 2],
        }
    )


def _assert_aggregate_covers_recovered_b(tmp_path, monkeypatch, patient_id):
    monkeypatch.setattr(aggregate, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(aggregate, "load_catalog", lambda _pid: _three_clip_catalog())
    result = aggregate.run_aggregate_plv_patient(patient_id)

    def names(key):
        with np.load(result.outputs[key], allow_pickle=False) as npz:
            return npz["clip_filename"].tolist()

    assert names("PLV.Pre_Trigger") == ["a.dat", "b.dat", "c.dat"]
    assert names("PLV.Full") == ["a.dat", "b.dat", "c.dat"]
    assert names("PLVDespiked.Pre_Trigger") == ["a.dat", "c.dat"]
    assert names("PLVDespiked.Full") == ["a.dat", "c.dat"]


def _spike_dict_missing_z4():
    names = np.delete(np.arange(1, 21), 3)
    spike_signal = np.empty((19, 1, 4), dtype=object)
    for index in np.ndindex(spike_signal.shape):
        spike_signal[index] = np.array([], dtype=float)
    return {
        "signal": spike_signal,
        "threshold": {"name": names},
        "kernel": {"duration": np.array([0.04])},
        "channel": {"label": CHANNELS.copy()},
        "axis_ord": np.array(["threshold", "kernel", "channel"], dtype=object),
    }


def _raise_for_spiketimes_b(real_load):
    def load(path):
        name = Path(path).name
        if name.startswith("SpikeTimes.") and ".b.dat." in name:
            raise ValueError("bad spikes")
        return real_load(path)

    return load


def test_run_plv_patient_without_spiketimes_second_run_processes_nothing(
    tmp_path, monkeypatch
):
    patient_id, filename = _prepare_one_plv_clip(
        tmp_path,
        monkeypatch,
        n_samples=int(FS * 35),
        pretrigger_length=35.0,
        with_spikes=False,
    )
    assert plv.run_plv_patient(patient_id) == 1
    conn = _conn_dir(tmp_path, patient_id)
    assert (conn / _plv_name(patient_id, filename, "Pre_Trigger", False)).is_file()
    assert (conn / _plv_name(patient_id, filename, "Full", False)).is_file()
    assert not (conn / _plv_name(patient_id, filename, "Pre_Trigger", True)).exists()
    assert not (conn / _plv_name(patient_id, filename, "Full", True)).exists()
    assert plv.run_plv_patient(patient_id) == 0


def test_run_plv_patient_short_wavelet_second_run_processes_nothing(
    tmp_path, monkeypatch
):
    patient_id, filename = _prepare_one_plv_clip(
        tmp_path,
        monkeypatch,
        n_samples=int(FS * 20),
        pretrigger_length=35.0,
        with_spikes=True,
    )
    assert plv.run_plv_patient(patient_id) == 1
    conn = _conn_dir(tmp_path, patient_id)
    assert (conn / _plv_name(patient_id, filename, "Full", False)).is_file()
    assert (conn / _plv_name(patient_id, filename, "Full", True)).is_file()
    assert not (conn / _plv_name(patient_id, filename, "Pre_Trigger", False)).exists()
    assert not (conn / _plv_name(patient_id, filename, "Pre_Trigger", True)).exists()
    assert plv.run_plv_patient(patient_id) == 0


def test_run_plv_patient_rewrites_only_the_missing_despiked_file(tmp_path, monkeypatch):
    patient_id, filename = _prepare_one_plv_clip(
        tmp_path,
        monkeypatch,
        n_samples=int(FS * 35),
        pretrigger_length=35.0,
        with_spikes=True,
    )
    assert plv.run_plv_patient(patient_id) == 1
    conn = _conn_dir(tmp_path, patient_id)
    missing = conn / _plv_name(patient_id, filename, "Full", True)
    kept = [
        conn / _plv_name(patient_id, filename, "Pre_Trigger", False),
        conn / _plv_name(patient_id, filename, "Full", False),
        conn / _plv_name(patient_id, filename, "Pre_Trigger", True),
    ]
    stamps = {path: path.stat().st_mtime_ns for path in kept}
    missing.unlink()
    calls = []
    real_build = plv.build_plv_payload

    def spy(epoch_dict, **kwargs):
        # Internal spy: file mtimes cannot show that an existing file was recomputed.
        calls.append((str(epoch_dict["epoch"]), bool(kwargs["despiked"])))
        return real_build(epoch_dict, **kwargs)

    monkeypatch.setattr(plv, "build_plv_payload", spy)
    assert plv.run_plv_patient(patient_id) == 1
    assert missing.is_file()
    for path, stamp in stamps.items():
        assert path.stat().st_mtime_ns == stamp
    assert calls == [("Full", True)]
    assert plv.run_plv_patient(patient_id) == 0


def test_bad_spiketimes_on_rerun_skips_without_rewriting_standard(tmp_path, monkeypatch):
    patient_id, filename = _prepare_one_plv_clip(
        tmp_path,
        monkeypatch,
        n_samples=int(FS * 35),
        pretrigger_length=35.0,
        with_spikes=True,
    )
    assert plv.run_plv_patient(patient_id) == 1
    conn = _conn_dir(tmp_path, patient_id)
    for epoch in ("Pre_Trigger", "Full"):
        (conn / _plv_name(patient_id, filename, epoch, True)).unlink()
    standards = [
        conn / _plv_name(patient_id, filename, epoch, False)
        for epoch in ("Pre_Trigger", "Full")
    ]
    stamps = {path: path.stat().st_mtime_ns for path in standards}
    real_load = plv._load_npz

    def load(path):
        if Path(path).name.startswith("SpikeTimes."):
            raise ValueError("bad spikes")
        return real_load(path)

    monkeypatch.setattr(plv, "_load_npz", load)
    assert plv.run_plv_patient(patient_id) == 0
    for path, stamp in stamps.items():
        assert path.stat().st_mtime_ns == stamp


def test_despiked_write_error_propagates(tmp_path, monkeypatch):
    patient_id, _filename = _prepare_one_plv_clip(
        tmp_path,
        monkeypatch,
        n_samples=int(FS * 35),
        pretrigger_length=35.0,
        with_spikes=True,
    )
    real_save = plv.save_npz_atomic

    def fail_despiked(path, **kwargs):
        if Path(path).name.startswith("PLVDespiked"):
            raise ValueError("despike write failed")
        return real_save(path, **kwargs)

    monkeypatch.setattr(plv, "save_npz_atomic", fail_despiked)
    with pytest.raises(ValueError, match="despike write failed"):
        plv.run_plv_patient(patient_id)


def test_bad_spiketimes_keeps_standard_plv_for_that_clip(tmp_path, monkeypatch):
    patient_id = _prepare_three_plv_clips(tmp_path, monkeypatch)
    monkeypatch.setattr(
        plv, "_load_npz", _raise_for_spiketimes_b(plv._load_npz)
    )
    assert plv.run_plv_patient(patient_id) == 3
    conn = _conn_dir(tmp_path, patient_id)
    for filename in ("a.dat", "c.dat"):
        for epoch in ("Pre_Trigger", "Full"):
            for despiked in (False, True):
                assert (conn / _plv_name(patient_id, filename, epoch, despiked)).is_file()
    for epoch in ("Pre_Trigger", "Full"):
        assert (conn / _plv_name(patient_id, "b.dat", epoch, False)).is_file()
        assert not (conn / _plv_name(patient_id, "b.dat", epoch, True)).exists()
    _assert_aggregate_covers_recovered_b(tmp_path, monkeypatch, patient_id)


def test_missing_z4_keeps_standard_plv_and_continues(tmp_path, monkeypatch):
    patient_id = _prepare_three_plv_clips(tmp_path, monkeypatch)
    spike_path = (
        tmp_path
        / patient_id
        / "rns_net_reorg"
        / "linelength"
        / f"SpikeTimes.{patient_id}.b.dat.npz"
    )
    np.savez(spike_path, **_spike_dict_missing_z4())
    assert plv.run_plv_patient(patient_id) == 3
    conn = _conn_dir(tmp_path, patient_id)
    for filename in ("a.dat", "c.dat"):
        for epoch in ("Pre_Trigger", "Full"):
            for despiked in (False, True):
                assert (conn / _plv_name(patient_id, filename, epoch, despiked)).is_file()
    for epoch in ("Pre_Trigger", "Full"):
        assert (conn / _plv_name(patient_id, "b.dat", epoch, False)).is_file()
        assert not (conn / _plv_name(patient_id, "b.dat", epoch, True)).exists()
    _assert_aggregate_covers_recovered_b(tmp_path, monkeypatch, patient_id)


def test_unexpected_despike_error_propagates_after_standard_files(tmp_path, monkeypatch):
    patient_id, filename = _prepare_one_plv_clip(
        tmp_path,
        monkeypatch,
        n_samples=int(FS * 35),
        pretrigger_length=35.0,
        with_spikes=True,
    )

    def boom(*_args, **_kwargs):
        raise RuntimeError("despike blew up")

    monkeypatch.setattr(plv, "mask_spikes_on_wavelet", boom)
    with pytest.raises(RuntimeError, match="despike blew up"):
        plv.run_plv_patient(patient_id)
    conn = _conn_dir(tmp_path, patient_id)
    assert (conn / _plv_name(patient_id, filename, "Pre_Trigger", False)).is_file()
    assert (conn / _plv_name(patient_id, filename, "Full", False)).is_file()


def test_extract_plv_script_counts_only_per_clip_files(tmp_path, monkeypatch, capsys):
    path = Path(__file__).resolve().parents[2] / "scripts" / "008_extract_plv.py"
    spec = importlib.util.spec_from_file_location("script_008_extract_plv", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    patient_id = "123"
    conn = tmp_path / "connectivity"
    conn.mkdir()
    (conn / f"PLV.Pre_Trigger.{patient_id}.npz").write_bytes(b"x")
    (conn / f"PLV.Full.{patient_id}.a.dat.npz").write_bytes(b"x")
    (conn / f"PLVDespiked.Full.{patient_id}.a.dat.npz").write_bytes(b"x")
    monkeypatch.setattr(script, "is_thalamic_patient", lambda _pid: True)
    monkeypatch.setattr(script, "run_plv_patient", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(script, "get_connectivity_dir", lambda _pid: conn)
    script.process_patient(patient_id)
    assert "Total per-clip PLV files on disk: 2" in capsys.readouterr().out


def test_pretrigger_epoch_sec_is_one_config_object():
    assert config.PRETRIGGER_EPOCH_SEC == 30.0
    for module in (plv, aggregate_pretrigger, aggregate):
        assert module.PRETRIGGER_EPOCH_SEC is config.PRETRIGGER_EPOCH_SEC
    assert plv.PRETRIGGER_EPOCH_SEC is aggregate_pretrigger.PRETRIGGER_EPOCH_SEC
    functions = (
        plv.subset_epoch,
        plv.compute_plv_clip,
        plv.run_plv_patient,
        aggregate_pretrigger.summarize_pretrigger_clip,
        aggregate_pretrigger.run_aggregate_pretrigger_patient,
        aggregate.run_aggregate_plv_patient,
    )
    for function in functions:
        default = inspect.signature(function).parameters["epoch_sec"].default
        assert default is config.PRETRIGGER_EPOCH_SEC
