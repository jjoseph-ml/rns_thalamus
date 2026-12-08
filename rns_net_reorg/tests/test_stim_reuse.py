import re
from typing import Callable, NamedTuple

import numpy as np
import pytest

from support_stim import clip_data_dict, clip_signal, serve_clips
from rns_net_reorg import config
from rns_net_reorg.preproc import line_length, stim_blank, wavelet
from rns_net_reorg.preproc.stim_blank import StimDetectionError, blank_stim_intervals

PATIENT_ID = "123"
N_SAMPLES = 1500
STIM_RUN = (400, 420)


class Step(NamedTuple):
    module: object
    run: Callable
    apply: Callable
    folder: str
    prefix: str

    def output(self, tmp_path, filename):
        return tmp_path / PATIENT_ID / "rns_net_reorg" / self.folder / f"{self.prefix}.{PATIENT_ID}.{filename}.npz"


STEPS = {
    "3a": Step(line_length, line_length.run_linelength_patient, line_length.apply_linelength, "linelength", "LineLength"),
    "4": Step(wavelet, wavelet.run_wavelet_patient, wavelet.apply_wavelet, "wavelets", "Wavelet"),
}


@pytest.fixture(params=sorted(STEPS))
def step(request):
    return STEPS[request.param]


def _clips():
    return {
        "stim.dat": clip_signal(N_SAMPLES, [STIM_RUN], seed=1),
        "clean.dat": clip_signal(N_SAMPLES, seed=2),
    }


def _processing(path):
    with np.load(path, allow_pickle=True) as npz:
        return npz["processing"][()], npz["signal"]


def test_step_blanks_with_step2_intervals_and_reuses_its_output(step, tmp_path, monkeypatch):
    clips = _clips()
    serve_clips(monkeypatch, tmp_path, clips, step.module)
    stim_blank.run_stim_detection_patient(PATIENT_ID)

    assert step.run(PATIENT_ID) == 2
    assert step.run(PATIENT_ID) == 0

    processing, signal = _processing(step.output(tmp_path, "stim.dat"))
    interval = (STIM_RUN[0], STIM_RUN[1] + 250)
    assert processing["stim_intervals"].tolist() == [list(interval)]
    assert processing["stim_hold_sample"] == 10
    assert np.isclose(processing["stim_pad_sec"], 1.0)
    assert processing["stim_pad_sample"] == 250
    assert processing["n_samples"] == N_SAMPLES
    assert np.isclose(processing["sampling_rate"], 250.0)
    blanked = clip_data_dict("stim.dat", clips["stim.dat"])
    blank_stim_intervals(blanked["signal"], [interval])
    assert np.array_equal(signal, step.apply(blanked)["signal"], equal_nan=True)

    with np.load(step.output(tmp_path, "stim.dat"), allow_pickle=True) as data:
        assert "axis_ord" in data
        assert "sample" in data
        sample = data["sample"][()]
        assert "timestamp" in sample
        assert "filename" in sample

    clean_processing, _ = _processing(step.output(tmp_path, "clean.dat"))
    assert clean_processing["stim_intervals"].shape == (0, 2)


def test_missing_sidecar_raises_for_patient(tmp_path, monkeypatch):
    step = STEPS["3a"]
    serve_clips(monkeypatch, tmp_path, _clips(), step.module)
    with pytest.raises(StimDetectionError, match="run Step 2 first"):
        step.run(PATIENT_ID)

    stim_blank.run_stim_detection_patient(PATIENT_ID)
    stim_blank.stim_detect_meta_path(PATIENT_ID).unlink()
    with pytest.raises(StimDetectionError, match="run Step 2 first"):
        step.run(PATIENT_ID)


def test_settings_changed_since_step2_raises(step, tmp_path, monkeypatch):
    serve_clips(monkeypatch, tmp_path, _clips(), step.module)
    stim_blank.run_stim_detection_patient(PATIENT_ID)
    monkeypatch.setattr(config, "STIM_PAD_SAMPLE_SEC", 0.5)
    with pytest.raises(StimDetectionError, match="padding changed"):
        step.run(PATIENT_ID)


def test_catalog_clip_missing_from_sidecar_raises(tmp_path, monkeypatch):
    step = STEPS["3a"]
    clips = _clips()
    serve_clips(monkeypatch, tmp_path, {"stim.dat": clips["stim.dat"]}, step.module)
    stim_blank.run_stim_detection_patient(PATIENT_ID)
    serve_clips(monkeypatch, tmp_path, clips, step.module)
    with pytest.raises(StimDetectionError, match="Step 2 is stale"):
        step.run(PATIENT_ID)


def test_catalog_sampling_rate_changed_since_step2_raises(tmp_path, monkeypatch):
    step = STEPS["3a"]
    clips = _clips()
    serve_clips(monkeypatch, tmp_path, clips, step.module)
    stim_blank.run_stim_detection_patient(PATIENT_ID)
    serve_clips(monkeypatch, tmp_path, clips, step.module, fs=500.0)
    with pytest.raises(StimDetectionError, match="Step 2 is stale"):
        step.run(PATIENT_ID)


def test_raw_length_changed_since_step2_raises(step, tmp_path, monkeypatch):
    clips = _clips()
    serve_clips(monkeypatch, tmp_path, clips, step.module)
    stim_blank.run_stim_detection_patient(PATIENT_ID)
    clips["clean.dat"] = clip_signal(N_SAMPLES + 10, seed=2)
    with pytest.raises(StimDetectionError, match="Step 2 is stale"):
        step.run(PATIENT_ID)


def test_clip_failed_in_step2_is_skipped_and_counted(step, tmp_path, monkeypatch, caplog):
    clips = {"stim.dat": _clips()["stim.dat"], "missing.dat": FileNotFoundError("no raw file")}
    serve_clips(monkeypatch, tmp_path, clips, step.module)
    stim_blank.run_stim_detection_patient(PATIENT_ID)

    with caplog.at_level("INFO", logger="rns_net_reorg"):
        assert step.run(PATIENT_ID) == 1

    assert not step.output(tmp_path, "missing.dat").exists()
    assert re.search(r"failed:? 1\b", caplog.text, flags=re.IGNORECASE)


@pytest.mark.parametrize("overwrite", [False, True])
def test_clip_that_fails_on_step2_rerun_with_old_outputs_raises(step, tmp_path, monkeypatch, overwrite):
    clips = _clips()
    serve_clips(monkeypatch, tmp_path, clips, step.module)
    stim_blank.run_stim_detection_patient(PATIENT_ID)
    assert step.run(PATIENT_ID) == 2

    clips["clean.dat"] = FileNotFoundError("raw file removed")
    stim_blank.run_stim_detection_patient(PATIENT_ID)
    with pytest.raises(StimDetectionError, match="failed in Step 2 but has old outputs"):
        step.run(PATIENT_ID, overwrite=overwrite)
    assert step.output(tmp_path, "clean.dat").exists()


def test_reusing_output_blanked_with_old_settings_raises(step, tmp_path, monkeypatch):
    serve_clips(monkeypatch, tmp_path, _clips(), step.module)
    stim_blank.run_stim_detection_patient(PATIENT_ID)
    assert step.run(PATIENT_ID) == 2

    monkeypatch.setattr(config, "STIM_PAD_SAMPLE_SEC", 0.5)
    stim_blank.run_stim_detection_patient(PATIENT_ID)
    with pytest.raises(StimDetectionError, match="--overwrite"):
        step.run(PATIENT_ID)
    assert step.run(PATIENT_ID, overwrite=True) == 2


@pytest.mark.parametrize(
    "changed_clip, new_signal",
    [
        ("clean.dat", clip_signal(N_SAMPLES + 10, seed=2)),
        ("stim.dat", clip_signal(N_SAMPLES, [(800, 820)], seed=1)),
    ],
    ids=["longer_clip", "moved_stim"],
)
def test_reusing_output_after_clip_changed_with_same_settings_raises(
    tmp_path, monkeypatch, changed_clip, new_signal
):
    step = STEPS["3a"]
    clips = _clips()
    serve_clips(monkeypatch, tmp_path, clips, step.module)
    stim_blank.run_stim_detection_patient(PATIENT_ID)
    assert step.run(PATIENT_ID) == 2

    clips[changed_clip] = new_signal
    stim_blank.run_stim_detection_patient(PATIENT_ID)
    with pytest.raises(StimDetectionError, match="--overwrite"):
        step.run(PATIENT_ID)


def test_reusing_output_without_processing_raises(tmp_path, monkeypatch):
    step = STEPS["3a"]
    serve_clips(monkeypatch, tmp_path, _clips(), step.module)
    stim_blank.run_stim_detection_patient(PATIENT_ID)
    assert step.run(PATIENT_ID) == 2

    np.savez(step.output(tmp_path, "stim.dat"), signal=np.zeros(3))
    with pytest.raises(StimDetectionError, match="--overwrite"):
        step.run(PATIENT_ID)


def test_reusing_wavelet_with_pre_sidecar_processing_raises(tmp_path, monkeypatch):
    step = STEPS["4"]
    serve_clips(monkeypatch, tmp_path, _clips(), step.module)
    stim_blank.run_stim_detection_patient(PATIENT_ID)
    assert step.run(PATIENT_ID) == 2

    path = step.output(tmp_path, "clean.dat")
    with np.load(path, allow_pickle=True) as npz:
        payload = {key: npz[key] for key in npz.files}
    sample = payload["sample"][()]
    payload["processing"] = {
        "fs_input": sample["fs_input"],
        "fs_target": sample["fs_target"],
        "fs_output": sample["fs_output"],
        "decimation": sample["decimation"],
        "stim_hold_sample": np.array(10, dtype=int),
        "stim_pad_sec": np.array(1.0, dtype=float),
        "stim_pad_sample": np.array(250, dtype=int),
    }
    np.savez(path, **payload)
    with pytest.raises(StimDetectionError, match="--overwrite"):
        step.run(PATIENT_ID)
