import json
import numpy as np
import pandas as pd

from rns_net_reorg.preproc import stim_blank

FS = 250.0
CHANNELS = np.array(["A", "B", "C", "D"])


def clip_signal(n_samples, inclusive_flat_runs=(), seed=0):
    signal = np.cumsum(np.random.default_rng(seed).standard_normal((n_samples, 4)), axis=0)
    for start, stop in inclusive_flat_runs:
        signal[start : stop + 1, :] = signal[start, :]
    return signal


def clip_data_dict(filename, signal, fs=FS):
    n_samples = signal.shape[0]
    return {
        "signal": signal.copy(),
        "sample": {
            "timestamp": np.arange(n_samples) / fs,
            "filename": np.array([filename] * n_samples),
        },
        "channel": {"label": CHANNELS.copy()},
        "axis_ord": np.array(["sample", "channel"]),
    }


def serve_clips(monkeypatch, tmp_path, clips, *step_modules, fs=FS):
    catalog = pd.DataFrame(
        {
            "Filename": list(clips),
            "Sampling rate": [fs] * len(clips),
            "original_index": list(range(len(clips))),
        }
    )

    def build_data_dict(_patient_id, row):
        value = clips[row["Filename"]]
        if isinstance(value, Exception):
            raise value
        return clip_data_dict(row["Filename"], value, fs)

    for module in (stim_blank, *step_modules):
        monkeypatch.setattr(module, "PATIENTS_DIR", tmp_path)
        monkeypatch.setattr(module, "load_catalog", lambda _patient_id: catalog)
        monkeypatch.setattr(module, "build_data_dict", build_data_dict)
    return catalog


def write_step2_outputs(patients_dir, patient_id, stim_filenames, failed=()):
    stim_dir = patients_dir / str(patient_id) / "rns_net_reorg" / "stim_detect"
    stim_dir.mkdir(parents=True, exist_ok=True)
    stim_filenames = list(stim_filenames)
    pd.DataFrame(
        {
            "NP_code": [str(patient_id)] * len(stim_filenames),
            "Filename": stim_filenames,
            "StimOnset_ix": [0] * len(stim_filenames),
            "StimOffset_ix": [1] * len(stim_filenames),
            "ReachesEnd": [False] * len(stim_filenames),
        }
    ).to_pickle(stim_dir / f"Summary.Stim_Detect.{patient_id}.pkl")
    ok = {"status": "ok", "error": None, "n_samples": 100, "sampling_rate": FS, "stim_pad_sample": 250}
    bad = {"status": "failed", "error": "no raw file", "n_samples": None, "sampling_rate": FS, "stim_pad_sample": 250}
    meta = {
        "stim_hold_sample": 10,
        "stim_pad_sec": 1.0,
        "clips": [{"filename": name, **ok} for name in stim_filenames]
        + [{"filename": name, **bad} for name in failed],
    }
    (stim_dir / f"Stim_Detect.Meta.{patient_id}.json").write_text(json.dumps(meta), encoding="utf-8")
