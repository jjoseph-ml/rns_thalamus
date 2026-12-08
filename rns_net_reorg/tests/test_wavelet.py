import numpy as np
import pandas as pd
import pytest

from rns_net_reorg.preproc import stim_blank, wavelet


CHANNELS = np.array(["A", "B", "C", "D"])


def _data_dict(duration_sec=2.0, fs=250.0):
    timestamps = np.arange(int(duration_sec * fs)) / fs
    signal = np.zeros((len(timestamps), 4), dtype=float)
    signal[:, 0] = np.sin(2 * np.pi * 12.0 * timestamps)
    signal[:, 1] = np.sin(2 * np.pi * 12.0 * timestamps + 0.3)
    signal[:, 2] = np.sin(2 * np.pi * 40.0 * timestamps)
    signal[:, 3] = np.cos(2 * np.pi * 40.0 * timestamps)
    return {
        "signal": signal,
        "sample": {
            "timestamp": timestamps,
            "filename": np.array(["mock.dat"] * len(timestamps)),
        },
        "channel": {"label": CHANNELS.copy()},
        "axis_ord": np.array(["sample", "channel"]),
    }


def test_build_morlet_family_defaults():
    family = wavelet.build_morlet_family(250.0)

    assert family["kernel"].shape[0] == 25
    assert family["kernel"].dtype == np.complex128
    assert np.allclose(
        family["freqs"], np.logspace(np.log10(96), np.log10(3), 25)
    )
    assert np.allclose(family["cycles"], 6.0)
    assert np.allclose(
        np.sqrt(np.sum(np.abs(family["kernel"]) ** 2, axis=1)), 1.0
    )


def test_apply_wavelet_shape_dtype_and_actual_decimated_rate():
    data = _data_dict()
    result = wavelet.apply_wavelet(data)

    assert result["signal"].shape == (125, 25, 4)
    assert np.issubdtype(result["signal"].dtype, np.complexfloating)
    assert np.array_equal(
        result["axis_ord"], ["sample", "wavelet", "channel"]
    )
    actual_fs = 1.0 / np.median(np.diff(result["sample"]["timestamp"]))
    assert np.isclose(actual_fs, 62.5)
    assert np.isclose(result["sample"]["fs_output"], 62.5)
    assert np.isclose(result["sample"]["fs_target"], 64.0)


def test_apply_wavelet_detects_known_frequency():
    data = _data_dict(duration_sec=4.0)
    result = wavelet.apply_wavelet(data)
    interior = slice(50, -50)
    mean_magnitude = np.mean(np.abs(result["signal"][interior, :, 0]), axis=0)
    detected_frequency = result["wavelet"]["freqs"][np.argmax(mean_magnitude)]

    assert np.isclose(detected_frequency, 12.0, rtol=0.15)


def test_nan_aware_wavelet_convolution_does_not_contaminate_clip():
    data = _data_dict(duration_sec=2.0)
    data["signal"][100:120, 0] = np.nan

    result = wavelet.apply_wavelet(data)

    assert np.isfinite(result["signal"]).all()
    assert np.abs(result["signal"][0, :, 0]).sum() > 0


def test_wavelet_unit_spike_centering():
    signal = np.zeros((3000, 1), dtype=float)
    signal[1500, 0] = 1.0
    family = wavelet.build_morlet_family(250.0)

    out = wavelet._convolve_nan_aware(signal, family["kernel"])

    for w_idx in range(family["kernel"].shape[0]):
        mag = np.abs(out[:, w_idx, 0])
        top2 = np.argsort(mag)[-2:]
        assert set(top2.tolist()) == {1499, 1500}
        assert np.isclose(mag[1499], mag[1500], rtol=0.0, atol=1e-12)


def test_run_wavelet_patient_writes_nested_resumable_output(tmp_path, monkeypatch):
    patient_id = "123"
    filename = "clip.dat"
    patient_root = tmp_path / patient_id
    (patient_root / "metadata").mkdir(parents=True)
    catalog = pd.DataFrame(
        {
            "Filename": [filename],
            "Sampling rate": [250.0],
            "ECoG pre-trigger length": [30.0],
            "Raw UTC Timestamp": ["2020-01-01 00:00:00"],
            "original_index": [0],
        }
    )
    for module in (stim_blank, wavelet):
        monkeypatch.setattr(module, "PATIENTS_DIR", tmp_path)
        monkeypatch.setattr(module, "load_catalog", lambda _pid: catalog)
        monkeypatch.setattr(
            module,
            "build_data_dict",
            lambda _pid, _row: _data_dict(),
        )
    stim_blank.run_stim_detection_patient(patient_id)

    first = wavelet.run_wavelet_patient(patient_id)
    second = wavelet.run_wavelet_patient(patient_id)

    assert first == 1
    assert second == 0
    output_path = (
        patient_root
        / "rns_net_reorg"
        / "wavelets"
        / f"Wavelet.{patient_id}.{filename}.npz"
    )
    with np.load(output_path, allow_pickle=True) as output:
        assert output["signal"].shape == (125, 25, 4)
        assert output["axis_ord"].tolist() == [
            "sample",
            "wavelet",
            "channel",
        ]
        assert np.isclose(float(output["sample"][()]["fs_output"]), 62.5)
        assert output["wavelet"][()]["freqs"].shape == (25,)
        processing = output["processing"][()]
        assert processing["stim_hold_sample"] == 10
        assert np.isclose(processing["stim_pad_sec"], 1.0)
        assert processing["stim_pad_sample"] == 250


def test_run_wavelet_patient_missing_catalog_raises(tmp_path, monkeypatch):
    monkeypatch.setattr("rns_net_reorg.io.catalog.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(wavelet, "PATIENTS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        wavelet.run_wavelet_patient("no-such-patient")
    assert not (tmp_path / "no-such-patient").exists()


_CLIP_NAMES = ["a.dat", "b.dat", "c.dat"]


def _three_clip_catalog():
    return pd.DataFrame(
        {
            "Filename": _CLIP_NAMES,
            "Sampling rate": [250.0, 250.0, 250.0],
            "ECoG pre-trigger length": [30.0, 30.0, 30.0],
            "Raw UTC Timestamp": ["2020-01-01 00:00:00"] * 3,
            "original_index": [0, 1, 2],
        }
    )


def _build_raising(exc_type):
    def build(_pid, row):
        if str(row["Filename"]) == "b.dat":
            raise exc_type("b.dat")
        return _data_dict()

    return build


def _prepare_three_clips(tmp_path, monkeypatch, stim_build, wavelet_build):
    patient_id = "123"
    catalog = _three_clip_catalog()
    for module, build in (
        (stim_blank, stim_build),
        (wavelet, wavelet_build),
    ):
        monkeypatch.setattr(module, "PATIENTS_DIR", tmp_path)
        monkeypatch.setattr(module, "load_catalog", lambda _pid: catalog)
        monkeypatch.setattr(module, "build_data_dict", build)
    stim_blank.run_stim_detection_patient(patient_id)
    return patient_id


def _written_wavelets(tmp_path, patient_id):
    root = tmp_path / patient_id / "rns_net_reorg" / "wavelets"
    return {
        name: (root / f"Wavelet.{patient_id}.{name}.npz").is_file()
        for name in _CLIP_NAMES
    }


def _ok_build(_pid, _row):
    return _data_dict()


def test_run_wavelet_patient_skips_clip_step2_failed(tmp_path, monkeypatch):
    missing = _build_raising(FileNotFoundError)
    patient_id = _prepare_three_clips(tmp_path, monkeypatch, missing, missing)
    processed = wavelet.run_wavelet_patient(patient_id)
    assert processed == 2
    assert _written_wavelets(tmp_path, patient_id) == {
        "a.dat": True,
        "b.dat": False,
        "c.dat": True,
    }


def test_run_wavelet_patient_skips_dat_missing_after_step2(tmp_path, monkeypatch):
    patient_id = _prepare_three_clips(
        tmp_path, monkeypatch, _ok_build, _build_raising(FileNotFoundError)
    )
    processed = wavelet.run_wavelet_patient(patient_id)
    assert processed == 2
    assert _written_wavelets(tmp_path, patient_id)["b.dat"] is False


def test_run_wavelet_patient_skips_value_error(tmp_path, monkeypatch):
    patient_id = _prepare_three_clips(
        tmp_path, monkeypatch, _ok_build, _build_raising(ValueError)
    )
    processed = wavelet.run_wavelet_patient(patient_id)
    assert processed == 2
    assert _written_wavelets(tmp_path, patient_id) == {
        "a.dat": True,
        "b.dat": False,
        "c.dat": True,
    }


def test_run_wavelet_patient_propagates_unexpected_error(tmp_path, monkeypatch):
    patient_id = _prepare_three_clips(
        tmp_path, monkeypatch, _ok_build, _build_raising(RuntimeError)
    )
    with pytest.raises(RuntimeError):
        wavelet.run_wavelet_patient(patient_id)


def test_run_wavelet_patient_propagates_write_error(tmp_path, monkeypatch):
    patient_id = _prepare_three_clips(tmp_path, monkeypatch, _ok_build, _ok_build)

    def fail_write(*_args, **_kwargs):
        raise FileNotFoundError("write failed")

    monkeypatch.setattr(wavelet, "save_npz_atomic", fail_write)
    with pytest.raises(FileNotFoundError):
        wavelet.run_wavelet_patient(patient_id)
