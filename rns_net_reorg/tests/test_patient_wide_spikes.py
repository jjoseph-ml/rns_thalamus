# PATIENT_WIDE_EXPLORE — tests for disposable patient-wide Z helpers

import numpy as np
import pytest

from rns_net_reorg.preproc.line_length import apply_spiketimes
from rns_net_reorg.preproc.patient_wide_spikes import (
    clear_patient_wide_cache,
    compute_ll_patient_stats,
    spiketimes_dict_to_api,
)


def _make_ll_dict(signal, fs_dec=125.0):
    T_dec = signal.shape[0]
    return {
        "signal": signal,
        "sample": {
            "timestamp": np.arange(T_dec) / fs_dec,
            "filename": np.array(["mock.dat"] * T_dec),
        },
        "channel": {"label": np.array(["Ch1", "Ch2", "Ch3", "Ch4"], dtype=object)},
        "kernel": {"duration": np.array([0.04])},
    }


def test_apply_spiketimes_injected_stats_changes_detections():
    """Quiet clip + noisy patient baseline → fewer spikes under patient-wide stats."""
    fs_dec = 125.0
    T_dec = 500
    n_chan = 4
    np.random.seed(0)

    quiet = np.random.normal(1.0, 0.02, (T_dec, 1, n_chan))
    quiet[100, 0, 1] = 1.5  # clear vs quiet MAD; weak vs patient-wide MAD

    noisy = np.random.normal(1.0, 0.02, (T_dec, 1, n_chan))
    noisy[:, 0, 1] = np.random.normal(1.0, 5.0, T_dec)

    per_clip = apply_spiketimes(_make_ll_dict(quiet, fs_dec))
    pooled = np.concatenate([quiet, noisy], axis=0)
    median_val = np.nanmedian(pooled, axis=0)
    mad_scaled = np.nanmedian(np.abs(pooled - median_val), axis=0) * 1.4826
    patient_wide = apply_spiketimes(
        _make_ll_dict(quiet, fs_dec), robust_stats=(median_val, mad_scaled)
    )

    clip_counts = [len(per_clip["signal"][t, 0, 1]) for t in range(20)]
    pw_counts = [len(patient_wide["signal"][t, 0, 1]) for t in range(20)]
    assert sum(clip_counts) >= 1
    assert sum(pw_counts) < sum(clip_counts)


def test_spiketimes_dict_to_api_shape():
    fs_dec = 125.0
    signal = np.random.normal(1.0, 0.1, (200, 1, 4))
    signal[50, 0, 0] = 20.0
    spk = apply_spiketimes(_make_ll_dict(signal, fs_dec))
    api = spiketimes_dict_to_api(spk)
    assert set(api.keys()) == {0, 1, 2, 3}
    assert "5" in api[0]
    assert isinstance(api[0]["5"], list)


def test_compute_ll_patient_stats_cache(tmp_path, monkeypatch):
    clear_patient_wide_cache()
    patient_id = "pw_test"
    ll_dir = tmp_path / patient_id / "rns_net_reorg" / "linelength"
    ll_dir.mkdir(parents=True)

    T = 100
    sig_a = np.ones((T, 1, 4))
    sig_b = np.ones((T, 1, 4)) * 3.0
    for name, sig in [("a.dat", sig_a), ("b.dat", sig_b)]:
        np.savez(
            ll_dir / f"LineLength.{patient_id}.{name}.npz",
            signal=sig,
            sample={"timestamp": np.arange(T) / 125.0, "filename": np.array([name] * T)},
            channel={"label": np.array(["a", "b", "c", "d"], dtype=object)},
            kernel={"duration": np.array([0.04])},
            axis_ord=np.array(["sample", "kernel", "channel"], dtype=object),
        )

    import pandas as pd
    from rns_net_reorg.preproc import line_length, patient_wide_spikes as pws

    monkeypatch.setattr(pws, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(line_length, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(
        pws,
        "load_catalog",
        lambda pid: pd.DataFrame({"Filename": ["a.dat", "b.dat"]}),
    )

    stats1 = compute_ll_patient_stats(patient_id)
    assert stats1 is not None
    median_val, mad_scaled = stats1
    assert median_val.shape == (1, 4)
    assert np.allclose(median_val, 2.0)

    stats2 = compute_ll_patient_stats(patient_id)
    assert stats2 is stats1  # cached

    clear_patient_wide_cache(patient_id)
    stats3 = compute_ll_patient_stats(patient_id)
    assert stats3 is not stats1
    assert np.allclose(stats3[0], 2.0)


def test_compute_ll_patient_stats_cache_is_duration_specific(tmp_path, monkeypatch):
    clear_patient_wide_cache()
    patient_id = "pw_test"
    base_dir = tmp_path / patient_id / "rns_net_reorg" / "linelength"
    explore_dir = base_dir / "explore_0p08"
    base_dir.mkdir(parents=True)
    explore_dir.mkdir()

    for directory, duration, value, fs in [
        (base_dir, 0.04, 2.0, 125.0),
        (explore_dir, 0.08, 8.0, 50.0),
    ]:
        np.savez(
            directory / f"LineLength.{patient_id}.a.dat.npz",
            signal=np.ones((100, 1, 4)) * value,
            sample={
                "timestamp": np.arange(100) / fs,
                "filename": np.array(["a.dat"] * 100),
            },
            channel={"label": np.array(["a", "b", "c", "d"], dtype=object)},
            kernel={"duration": np.array([duration])},
            axis_ord=np.array(["sample", "kernel", "channel"], dtype=object),
        )

    import pandas as pd
    from rns_net_reorg.preproc import line_length, patient_wide_spikes as pws

    monkeypatch.setattr(pws, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(line_length, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(
        pws, "load_catalog", lambda _pid: pd.DataFrame({"Filename": ["a.dat"]})
    )

    canonical = compute_ll_patient_stats(patient_id, 0.04)
    explore = compute_ll_patient_stats(patient_id, 0.08)

    assert np.allclose(canonical[0], 2.0)
    assert np.allclose(explore[0], 8.0)
    assert canonical is compute_ll_patient_stats(patient_id, 0.04)
    assert explore is compute_ll_patient_stats(patient_id, 0.08)
