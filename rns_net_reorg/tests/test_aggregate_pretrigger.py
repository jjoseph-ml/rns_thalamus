import numpy as np
import pandas as pd
import pytest

from rns_net_reorg.preproc import aggregate_pretrigger as aggregate
from rns_net_reorg.preproc import line_length


CHANNELS = np.array(["A", "B", "C", "D"])
LL_THRESHOLDS = np.arange(1, 21)
DESAI_THRESHOLDS = np.arange(1.0, 20.5, 0.5)


def _clip_dicts(filename="clip.dat", ll_value=None, duration=0.04):
    ll_timestamps = 1_000.0 + np.arange(62) / 2.0
    ll_base = (
        np.arange(62, dtype=float)
        if ll_value is None
        else np.full(62, ll_value, dtype=float)
    )
    ll_signal = np.repeat(ll_base[:, None, None], 4, axis=2)
    ll_dict = {
        "signal": ll_signal,
        "axis_ord": np.array(["sample", "kernel", "channel"]),
        "sample": {
            "timestamp": ll_timestamps,
            "filename": np.array([filename] * len(ll_timestamps)),
        },
        "channel": {"label": CHANNELS.copy()},
        "kernel": {"duration": np.array([duration])},
    }

    spike_signal = np.empty((20, 1, 4), dtype=object)
    for index in np.ndindex(spike_signal.shape):
        spike_signal[index] = np.array([], dtype=float)
    spike_signal[0, 0, 0] = np.array([0.0, 29.9, 30.0])
    spike_signal[1, 0, 0] = np.array([10.0])
    spike_dict = {
        "signal": spike_signal,
        "axis_ord": np.array(["threshold", "kernel", "channel"]),
        "threshold": {"name": LL_THRESHOLDS.copy()},
        "kernel": {"duration": np.array([duration])},
        "channel": {"label": CHANNELS.copy()},
    }

    np_timestamps = 2_000.0 + np.arange(62) / 2.0
    np_signal = np.zeros((62, 39, 4), dtype=bool)
    np_signal[:30, 0, 0] = True
    np_signal[:15, 1, 0] = True
    npspk_dict = {
        "signal": np_signal,
        "axis_ord": np.array(["sample", "kernel", "channel"]),
        "sample": {
            "timestamp": np_timestamps,
            "filename": np.array([filename] * len(np_timestamps)),
        },
        "channel": {"label": CHANNELS.copy()},
        "kernel": {"threshold": DESAI_THRESHOLDS.copy()},
    }
    return ll_dict, spike_dict, npspk_dict


def _linelength_input_dir(root, patient_id, ll_dur):
    """Folder a clip's LineLength inputs live in, relative to an explicit root.

    Mirrors the duration-to-folder table without calling get_linelength_dir.
    """
    base = root / patient_id / "rns_net_reorg" / "linelength"
    subdirs = {
        0.04: None,
        0.08: "explore_0p08",
        0.16: "explore_0p16",
        0.32: "explore_0p32",
    }
    subdir = next(
        name for duration, name in subdirs.items() if np.isclose(ll_dur, duration)
    )
    return base / subdir if subdir else base


def _save_clip_inputs(root, patient_id, filename, ll_value=1.0, ll_dur=0.04):
    ll_dir = _linelength_input_dir(root, patient_id, ll_dur)
    np_dir = root / patient_id / "rns_net_reorg" / "npspkdetect"
    ll_dir.mkdir(parents=True, exist_ok=True)
    np_dir.mkdir(parents=True, exist_ok=True)
    ll_dict, spike_dict, npspk_dict = _clip_dicts(
        filename, ll_value=ll_value, duration=ll_dur
    )
    np.savez(ll_dir / f"LineLength.{patient_id}.{filename}.npz", **ll_dict)
    np.savez(ll_dir / f"SpikeTimes.{patient_id}.{filename}.npz", **spike_dict)
    np.savez(np_dir / f"NPSpkDetect.{patient_id}.{filename}.npz", **npspk_dict)


def test_summarize_pretrigger_clip_uses_timestamps_and_keeps_all_thresholds():
    ll_dict, spike_dict, npspk_dict = _clip_dicts()

    # Give each channel distinct LL, spike, and Desai values inside this test only.
    scales = np.array([1.0, 2.0, 3.0, 4.0])
    ll_dict["signal"] = np.arange(62, dtype=float)[:, None, None] * scales[None, None, :]

    spike_dict["signal"][0, 0, 1] = np.array([1.0, 5.0, 15.0, 30.0])
    spike_dict["signal"][1, 0, 1] = np.array([2.0, 4.0])
    spike_dict["signal"][0, 0, 2] = np.array([12.0])
    spike_dict["signal"][0, 0, 3] = np.array([0.5, 2.5, 4.5, 6.5])
    spike_dict["signal"][1, 0, 3] = np.array([1.0, 2.0, 3.0])

    npspk_dict["signal"][:12, 0, 1] = True
    npspk_dict["signal"][:6, 1, 1] = True
    npspk_dict["signal"][:45, 0, 2] = True
    npspk_dict["signal"][:30, 1, 2] = True
    npspk_dict["signal"][:6, 0, 3] = True
    npspk_dict["signal"][60:, 0, 3] = True  # outside [0, 30) s
    npspk_dict["signal"][:3, 1, 3] = True

    ll_features, desai_rates = aggregate.summarize_pretrigger_clip(
        ll_dict, spike_dict, npspk_dict, epoch_sec=30.0
    )

    assert ll_features.shape == (22, 4)
    assert desai_rates.shape == (39, 4)
    np.testing.assert_allclose(ll_features[0, :], 29.5 * scales)
    np.testing.assert_allclose(ll_features[1, :], np.var(np.arange(60)) * (scales ** 2))
    np.testing.assert_allclose(ll_features[2, :], np.array([2.0, 3.0, 1.0, 4.0]) / 30.0)
    np.testing.assert_allclose(ll_features[3, :], np.array([1.0, 2.0, 0.0, 3.0]) / 30.0)
    assert np.all(ll_features[4:, :] == 0.0)
    np.testing.assert_allclose(desai_rates[0, :], [0.5, 0.2, 0.75, 0.1])
    np.testing.assert_allclose(desai_rates[1, :], [0.25, 0.1, 0.5, 0.05])
    assert np.all(desai_rates[2:, :] == 0.0)


def test_summarize_pretrigger_clip_preserves_nan_ll_summary():
    ll_dict, spike_dict, npspk_dict = _clip_dicts(ll_value=np.nan)

    ll_features, _ = aggregate.summarize_pretrigger_clip(
        ll_dict, spike_dict, npspk_dict
    )

    assert np.isnan(ll_features[0, :]).all()
    assert np.isnan(ll_features[1, :]).all()


def test_summarize_pretrigger_clip_rejects_misaligned_channels():
    ll_dict, spike_dict, npspk_dict = _clip_dicts()
    npspk_dict["channel"]["label"] = np.array(["B", "A", "C", "D"])

    with pytest.raises(ValueError, match="channel labels"):
        aggregate.summarize_pretrigger_clip(ll_dict, spike_dict, npspk_dict)


def test_run_aggregate_patient_filters_and_writes_labeled_outputs(
    tmp_path, monkeypatch, caplog
):
    patient_id = "123"
    _save_clip_inputs(tmp_path, patient_id, "valid.dat", ll_value=3.0)
    _save_clip_inputs(tmp_path, patient_id, "short.dat", ll_value=9.0)
    catalog = pd.DataFrame(
        {
            "Filename": ["valid.dat", "short.dat", "missing.dat"],
            "ECoG pre-trigger length": [30.0, 29.9, 30.0],
            "Raw UTC Timestamp": [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
            ],
            "original_index": [4, 5, 6],
        }
    )
    monkeypatch.setattr(aggregate, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(
        aggregate,
        "get_linelength_dir",
        lambda pid, _dur: tmp_path / pid / "rns_net_reorg" / "linelength",
    )
    monkeypatch.setattr(aggregate, "load_catalog", lambda _patient_id: catalog)

    result = aggregate.run_aggregate_pretrigger_patient(patient_id)

    assert result.included_clips == 1
    assert result.skipped_clips == 2
    assert result.ll_output.is_file()
    assert result.npspk_output.is_file()
    assert "missing.dat" in caplog.text

    with np.load(result.ll_output, allow_pickle=False) as ll_output:
        assert ll_output["signal"].shape == (1, 22, 4)
        assert ll_output["axis_ord"].tolist() == ["clip", "feature", "channel"]
        assert ll_output["feature_name"][0:3].tolist() == [
            "ll_mean",
            "ll_variance",
            "spike_rate_z1",
        ]
        assert all(name.startswith("spike_rate_z") for name in ll_output["feature_name"][2:])
        assert ll_output["clip_filename"].tolist() == ["valid.dat"]
        assert ll_output["clip_timestamp"].tolist() == ["2020-01-01 00:00:00"]
        assert ll_output["clip_catalog_index"].tolist() == [4]
        assert ll_output["channel_label"].shape == (1, 4)
        assert float(ll_output["epoch_sec"]) == 30.0
        assert float(ll_output["ll_duration"]) == 0.04

    with np.load(result.npspk_output, allow_pickle=False) as npspk_output:
        assert npspk_output["signal"].shape == (1, 39, 4)
        assert npspk_output["feature_threshold"].tolist() == pytest.approx(
            DESAI_THRESHOLDS
        )
        # ST3D-03: Desai values are a fraction of samples, not spikes per second
        assert all(name.startswith("frac_above_z") for name in npspk_output["feature_name"])
        assert npspk_output["clip_filename"].tolist() == ["valid.dat"]


def test_summarize_pretrigger_clip_requires_full_30s_epoch():
    # bug: a clip shorter than the 30 s pre-trigger epoch is summarized anyway, biasing its mean and rates
    ll_dict, spike_dict, npspk_dict = _clip_dicts()

    def _truncated_ll(n_samples):
        ll = dict(ll_dict)
        ll["signal"] = ll_dict["signal"][:n_samples]
        ll["sample"] = {
            "timestamp": ll_dict["sample"]["timestamp"][:n_samples],
            "filename": ll_dict["sample"]["filename"][:n_samples],
        }
        return ll

    with pytest.raises(ValueError, match="LineLength does not contain a full 30-second epoch"):
        aggregate.summarize_pretrigger_clip(_truncated_ll(59), spike_dict, npspk_dict, epoch_sec=30.0)

    # 60 samples at 0.5 s span exactly 30 s, so the full epoch is kept
    ll_features, _ = aggregate.summarize_pretrigger_clip(_truncated_ll(60), spike_dict, npspk_dict, epoch_sec=30.0)
    assert np.isclose(ll_features[0, 0], 29.5)


def test_pretrigger_cut_keeps_2500_samples_at_the_real_line_length_rate():
    # ST3D-04: we keep 0 <= t < 30 s, which is 2,500 samples at 0.012 s; the reference's int(Fs * 30) keeps 2,499
    ll_dict, spike_dict, npspk_dict = _clip_dicts()
    n_samples = 7514  # a real clip's length; Unix-time seconds like the real LineLength files
    timestamps = 1_654_286_318.966 + np.arange(n_samples) * 0.012
    ll_base = np.zeros(n_samples)
    ll_base[2499] = 2500.0  # the 2,500th sample, at 29.988 s: mean is 1.0 only if it is kept
    ll_base[2500] = 1e6  # the sample at 30.000 s: kept by mistake, it would swamp the mean
    ll_dict["signal"] = np.repeat(ll_base[:, None, None], 4, axis=2)
    ll_dict["sample"] = {
        "timestamp": timestamps,
        "filename": np.array(["clip.dat"] * n_samples),
    }

    ll_features, _ = aggregate.summarize_pretrigger_clip(
        ll_dict, spike_dict, npspk_dict, epoch_sec=30.0
    )

    assert ll_features[0, :] == pytest.approx(1.0)


def _one_clip_catalog(filename="valid.dat"):
    return pd.DataFrame(
        {
            "Filename": [filename],
            "ECoG pre-trigger length": [30.0],
            "Raw UTC Timestamp": ["2020-01-01 00:00:00"],
            "original_index": [0],
        }
    )


def _patch_real_linelength_dirs(monkeypatch, root):
    monkeypatch.setattr(aggregate, "PATIENTS_DIR", root)
    monkeypatch.setattr(line_length, "PATIENTS_DIR", root)


def test_default_ll_dur_writes_both_outputs_in_canonical_folders(tmp_path, monkeypatch):
    patient_id = "123"
    _save_clip_inputs(tmp_path, patient_id, "valid.dat")
    _patch_real_linelength_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr(aggregate, "load_catalog", lambda _patient_id: _one_clip_catalog())

    result = aggregate.run_aggregate_pretrigger_patient(patient_id)

    canonical_ll = (
        tmp_path / patient_id / "rns_net_reorg" / "linelength"
        / f"LL_FEAT.Pre_Trigger.{patient_id}.npz"
    )
    canonical_desai = (
        tmp_path / patient_id / "rns_net_reorg" / "npspkdetect"
        / f"NPSPKDETECT_FEAT.Pre_Trigger.{patient_id}.npz"
    )
    assert result.written is True
    assert result.ll_output == canonical_ll
    assert result.npspk_output == canonical_desai
    assert canonical_ll.is_file()
    assert canonical_desai.is_file()

    second = aggregate.run_aggregate_pretrigger_patient(patient_id)
    assert second.written is False
    assert second.included_clips == 1


def test_explore_ll_dur_writes_desai_beside_line_length_not_canonical(
    tmp_path, monkeypatch
):
    patient_id = "123"
    filename = "valid.dat"
    _save_clip_inputs(tmp_path, patient_id, filename, ll_dur=0.08)
    _patch_real_linelength_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr(aggregate, "load_catalog", lambda _patient_id: _one_clip_catalog(filename))

    canonical_desai = (
        tmp_path / patient_id / "rns_net_reorg" / "npspkdetect"
        / f"NPSPKDETECT_FEAT.Pre_Trigger.{patient_id}.npz"
    )
    canonical_desai.write_bytes(b"canonical-bytes")
    per_clip = (
        tmp_path / patient_id / "rns_net_reorg" / "npspkdetect"
        / f"NPSpkDetect.{patient_id}.{filename}.npz"
    )
    assert per_clip.is_file()

    result = aggregate.run_aggregate_pretrigger_patient(patient_id, ll_dur=0.08)

    explore = tmp_path / patient_id / "rns_net_reorg" / "linelength" / "explore_0p08"
    assert canonical_desai.read_bytes() == b"canonical-bytes"
    assert result.included_clips == 1
    assert result.ll_output == explore / f"LL_FEAT.Pre_Trigger.{patient_id}.npz"
    assert result.npspk_output == explore / f"NPSPKDETECT_FEAT.Pre_Trigger.{patient_id}.npz"
    assert result.ll_output.is_file()
    assert result.npspk_output.is_file()
    assert list(explore.glob("NPSpkDetect.*.npz")) == []

    second = aggregate.run_aggregate_pretrigger_patient(patient_id, ll_dur=0.08)
    assert second.written is False
    assert canonical_desai.read_bytes() == b"canonical-bytes"
