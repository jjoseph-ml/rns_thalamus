"""Reference parity tests comparing our implementations against EpiNetReorgChronicRNS."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest

from rns_net_reorg.config import DESAI_THRESHOLDS, STIM_HOLD_SAMPLE
from rns_net_reorg.io.catalog import read_dat
from rns_net_reorg.preproc.line_length import fconv_nan
from rns_net_reorg.preproc.npspkdetect import apply_bpass, apply_npspkdetect
from rns_net_reorg.preproc.stim_blank import nan_hold_sample
from rns_net_reorg.preproc.wavelet import _convolve_nan_aware, build_morlet_family

WORKSPACE = Path(__file__).resolve().parents[2]
PYEISEN_SRC = WORKSPACE / "EpiNetReorgChronicRNS" / "pyEisen" / "src"
REF_UTILS_DIR = WORKSPACE / "EpiNetReorgChronicRNS" / "notebooks" / "utils"


@contextlib.contextmanager
def _import_pyeisen(monkeypatch):
    if not (PYEISEN_SRC / "pyeisen").is_dir():
        pytest.skip("reference clone EpiNetReorgChronicRNS/ is not present")

    if importlib.util.find_spec("pyfftw") is None:
        monkeypatch.setitem(sys.modules, "pyfftw", types.ModuleType("pyfftw"))
    monkeypatch.syspath_prepend(str(PYEISEN_SRC))

    try:
        convolve = importlib.import_module("pyeisen.convolve")
        family = importlib.import_module("pyeisen.family")
        yield convolve, family
    finally:
        for name in list(sys.modules):
            if name == "pyeisen" or name.startswith("pyeisen."):
                sys.modules.pop(name, None)


@contextlib.contextmanager
def _import_ref_utils(monkeypatch, *submodules):
    if not REF_UTILS_DIR.is_dir():
        pytest.skip("reference clone EpiNetReorgChronicRNS/ is not present")

    pkg = types.ModuleType("_ref_utils")
    pkg.__path__ = [str(REF_UTILS_DIR)]
    monkeypatch.setitem(sys.modules, "_ref_utils", pkg)
    monkeypatch.setattr(np, "float", float, raising=False)

    try:
        yield tuple(importlib.import_module(f"_ref_utils.{name}") for name in submodules)
    finally:
        for name in list(sys.modules):
            if name == "_ref_utils" or name.startswith("_ref_utils."):
                sys.modules.pop(name, None)


def test_fconv_nan_matches_pyeisen_fconv(monkeypatch):
    rng = np.random.default_rng(101)
    x = rng.normal(size=(2500, 2))
    kernel = np.ones((10, 1))

    with _import_pyeisen(monkeypatch) as (pyeisen_convolve, _):
        ref = pyeisen_convolve.fconv(kernel, x.copy())

    got = fconv_nan(kernel, x)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_fconv_nan_with_nan_gap_matches_pyeisen_fconv(monkeypatch):
    rng = np.random.default_rng(102)
    x = rng.normal(size=(2500, 2))
    x[1000:1010, 0] = np.nan
    x[1500:1510, 1] = np.nan
    kernel = np.ones((10, 1))

    with _import_pyeisen(monkeypatch) as (pyeisen_convolve, _):
        ref = pyeisen_convolve.fconv(kernel, x.copy())

    got = fconv_nan(kernel, x)
    for ch in range(x.shape[1]):
        valid = np.isfinite(x[:, ch])
        np.testing.assert_allclose(got[valid, :, ch], ref[valid, :, ch], rtol=1e-12, atol=1e-12)


def test_wavelet_convolve_matches_pyeisen_fconv(monkeypatch):
    rng = np.random.default_rng(201)
    x = rng.normal(size=(2500, 2))
    family = build_morlet_family(250.0)["kernel"]

    with _import_pyeisen(monkeypatch) as (pyeisen_convolve, _):
        ref = pyeisen_convolve.fconv(family.T, x.copy())

    got = _convolve_nan_aware(x, family)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_wavelet_convolve_with_nan_gap_matches_pyeisen_fconv(monkeypatch):
    rng = np.random.default_rng(202)
    x = rng.normal(size=(2500, 2))
    x[1000:1010, 0] = np.nan
    x[1500:1510, 1] = np.nan
    family = build_morlet_family(250.0)["kernel"]

    with _import_pyeisen(monkeypatch) as (pyeisen_convolve, _):
        ref = pyeisen_convolve.fconv(family.T, x.copy())

    got = _convolve_nan_aware(x, family)
    for ch in range(x.shape[1]):
        valid = np.isfinite(x[:, ch])
        np.testing.assert_allclose(got[valid, :, ch], ref[valid, :, ch], rtol=1e-12, atol=1e-12)


def test_wavelet_convolve_short_signal_matches_pyeisen_fconv(monkeypatch):
    # 500 samples < 558-sample Morlet kernel (K > N).
    rng = np.random.default_rng(203)
    x = rng.normal(size=(500, 2))
    family = build_morlet_family(250.0)["kernel"]

    with _import_pyeisen(monkeypatch) as (pyeisen_convolve, _):
        ref = pyeisen_convolve.fconv(family.T, x.copy())

    got = _convolve_nan_aware(x, family)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_morlet_family_matches_pyeisen(monkeypatch):
    ours = build_morlet_family(250.0)

    with _import_pyeisen(monkeypatch) as (_, pyeisen_family):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            ref = pyeisen_family.morlet(
                ours["freqs"], ours["cycles"], fs=250.0, n_win=7
            )["kernel"]

    np.testing.assert_allclose(ours["kernel"], ref, rtol=1e-14, atol=1e-14)


def test_read_dat_matches_reference(monkeypatch, tmp_path):
    rng = np.random.default_rng(301)
    n_sample, n_chan = 250, 4
    raw = rng.integers(0, 1024, size=(n_sample, n_chan), dtype=np.int16)
    dat_path = tmp_path / "clip.dat"
    raw.flatten().tofile(dat_path)

    with _import_ref_utils(monkeypatch, "neuropaceIO") as (ref_io,):
        for requested_samples in (n_sample, n_sample - 1, n_sample + 1):
            ref = ref_io.read_dat(str(dat_path), n_chan=n_chan, n_sample=requested_samples)
            got = read_dat(str(dat_path), n_chan=n_chan, n_sample=requested_samples)
            np.testing.assert_array_equal(got, ref)


def test_nan_hold_sample_matches_reference(monkeypatch):
    rng = np.random.default_rng(302)
    signal = rng.normal(size=(2500, 4))
    # Two interior flat stretches >= STIM_HOLD_SAMPLE, well separated even after pad_sample=25.
    signal[400 : 400 + STIM_HOLD_SAMPLE + 5, :] = 1.5
    signal[1200 : 1200 + STIM_HOLD_SAMPLE + 10, :] = -2.0

    ours_dict = {"signal": signal.copy()}
    ref_dict = {"signal": signal.copy()}

    ours_det = nan_hold_sample(ours_dict, hold_sample=STIM_HOLD_SAMPLE, pad_sample=25)
    with _import_ref_utils(monkeypatch, "stim_blank") as (ref_stim,):
        ref_det = ref_stim.nan_hold_sample(ref_dict, hold_sample=STIM_HOLD_SAMPLE, pad_sample=25)

    assert len(ours_det["onset_ix"]) == 2
    assert ours_det["onset_ix"] == ref_det["onset_ix"]
    assert ours_det["offset_ix"] == ref_det["offset_ix"]
    np.testing.assert_allclose(ours_dict["signal"], ref_dict["signal"], rtol=1e-12, atol=1e-12)


def test_desai_detector_matches_reference(monkeypatch):
    rng = np.random.default_rng(303)
    n_samples, n_chan, fs = 2500, 4, 250.0
    signal = rng.normal(size=(n_samples, n_chan))
    signal[500, 1] = 50.0
    timestamps = 1_700_000_000.0 + np.arange(n_samples) / fs

    def _make_dict():
        return {
            "signal": signal.copy(),
            "axis_ord": np.array(["sample", "channel"]),
            "sample": {
                "timestamp": timestamps.copy(),
                "filename": np.repeat("clip.dat", n_samples),
            },
            "channel": {
                "label": np.array(["CH1", "CH2", "CH3", "CH4"]),
            },
        }

    ours_bp = apply_bpass(signal, fs)
    ours_spk = apply_npspkdetect(_make_dict())

    with _import_ref_utils(monkeypatch, "apply_npspkdetect") as (ref_spk,):
        ref_bp = ref_spk.apply_bpass(signal, fs)
        ref_thresholds = ref_spk.kernel_dict["threshold"].copy()
        ref_out = ref_spk.apply(_make_dict())

    np.testing.assert_allclose(ours_bp, ref_bp, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(np.asarray(DESAI_THRESHOLDS), ref_thresholds)
    np.testing.assert_array_equal(ours_spk["signal"], ref_out["signal"])
    # Verify the injected spike triggers high-threshold flags (including the max threshold).
    assert ours_spk["signal"][:, -1, 1].any()
