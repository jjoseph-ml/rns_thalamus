import importlib.util
import json
import logging
import os
import re
import sys
import types
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rns_net_reorg.factorization import ntf
from rns_net_reorg.io import reference_db
from rns_net_reorg.tensor_tools import KTensor, ncp_nnlds
from rns_net_reorg.tensor_tools.tensors import KTensor as KTensorDirect


WORKSPACE = Path(__file__).resolve().parents[2]
FREQS = np.logspace(np.log10(96), np.log10(3), 25)
PAIRS = np.array(["A.B", "A.C", "A.D", "B.C", "B.D", "C.D"])
ALT_PAIRS = np.array(["W.X", "W.Y", "W.Z", "X.Y", "X.Z", "Y.Z"])
IMPLANT_DATES = {
    "10000001": date(2001, 3, 10),
    "10000002": date(2002, 4, 15),
    "2000001": date(2003, 7, 20),
}
TEST_NTF_WINDOWS = {
    "10000001": (0, None),
    "10000002": (0, 3),
    "2000001": (1, None),
}
FAST_FIT = {
    "method": "β-Divergence",
    "tol": 1e-4,
    "min_iter": 1,
    "max_iter": 25,
    "verbose": False,
}
CAPPED_FIT = {
    "method": "β-Divergence",
    "tol": 1e-4,
    "min_iter": 1,
    "max_iter": 500,
    "verbose": False,
}


def _save_plv_npz(
    path,
    signal,
    filenames=None,
    timestamps=None,
    pairs=None,
    freqs=None,
    epoch="Pre_Trigger",
    despiked=False,
    trigger="Scheduled",
    axis_ord=("clip", "wavelet", "pair"),
):
    n_clip = signal.shape[0]
    filenames = (
        np.array([f"c{i}.dat" for i in range(n_clip)])
        if filenames is None
        else np.asarray(filenames)
    )
    timestamps = (
        np.array([f"2020-01-{i + 1:02d} 00:00:00" for i in range(n_clip)])
        if timestamps is None
        else np.asarray(timestamps)
    )
    if pairs is None:
        pairs = np.tile(PAIRS, (n_clip, 1))
    payload = {
        "signal": np.asarray(signal, dtype=float),
        "freqs": np.asarray(FREQS if freqs is None else freqs, dtype=float),
        "clip_filename": filenames.astype(str),
        "clip_timestamp": timestamps.astype(str),
        "pair_label": np.asarray(pairs).astype(str),
        "axis_ord": np.array(axis_ord),
        "epoch": np.array(epoch),
        "despiked": np.array(despiked),
        "trigger_filter": np.array(trigger),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)


def _planted_tensor(n_clip=16, n_freq=8, n_pair=6, rank=3, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    w_time = rng.random((n_clip, rank)) + 0.2
    w_freq = rng.random((n_freq, rank)) + 0.2
    w_conn = rng.random((n_pair, rank)) + 0.2
    w_freq /= np.linalg.norm(w_freq, axis=0, ord=1)
    w_conn /= np.linalg.norm(w_conn, axis=0, ord=1)
    tensor = np.einsum("tr,fr,pr->tfp", w_time, w_freq, w_conn)
    if noise:
        tensor = tensor + noise * rng.random(tensor.shape)
        tensor = np.clip(tensor, 1e-6, None)
    return tensor, (w_time, w_freq, w_conn)


def test_tensor_tools_imports_without_top_level_tensortools():
    assert "tensortools" not in sys.modules
    model = ncp_nnlds.init_model(
        np.ones((4, 3, 2)),
        rank=2,
        NTF_dict={"beta": 1, "init": "rand"},
        REG_dict=None,
        LDS_dict=None,
        random_state=np.random.RandomState(0),
    )
    assert "tensortools" not in sys.modules
    assert isinstance(model.model_param["NTF"]["W"], KTensor)
    assert KTensor is KTensorDirect


def test_load_plv_tensor_drops_nan_and_keeps_alignment(tmp_path):
    signal = np.full((3, 25, 6), 0.4)
    signal[1, 4, 2] = np.nan
    filenames = np.array(["keep0.dat", "bad.dat", "keep2.dat"])
    timestamps = np.array(["t0", "t1", "t2"])
    path = tmp_path / "PLV.Pre_Trigger.1.npz"
    _save_plv_npz(path, signal, filenames=filenames, timestamps=timestamps)
    loaded = ntf.load_plv_tensor(path)
    assert loaded.signal.shape == (2, 25, 6)
    assert loaded.clip_filename.tolist() == ["keep0.dat", "keep2.dat"]
    assert loaded.clip_timestamp.tolist() == ["t0", "t2"]
    assert loaded.n_dropped == 1
    assert loaded.pair_label.tolist() == PAIRS.tolist()


def test_load_plv_tensor_rejects_wrong_metadata(tmp_path):
    path = tmp_path / "bad.npz"
    _save_plv_npz(path, np.ones((2, 25, 6)), epoch="Full")
    with pytest.raises(ValueError, match="epoch"):
        ntf.load_plv_tensor(path)


def test_load_plv_tensor_rejects_mixed_pair_labels(tmp_path):
    signal = np.ones((2, 25, 6))
    pairs = np.vstack([PAIRS, ALT_PAIRS])
    path = tmp_path / "mixed.npz"
    _save_plv_npz(path, signal, pairs=pairs)
    with pytest.raises(ntf.MixedMontageError):
        ntf.load_plv_tensor(path)
    with pytest.raises(ntf.MixedMontageError):
        ntf.load_plv_tensor(path, patient_id="123")


def _patch_implant_dates(monkeypatch):
    monkeypatch.setattr(
        ntf,
        "get_patient_implant_date",
        lambda patient_id: IMPLANT_DATES.get(str(patient_id)),
    )


def _patch_ntf_windows(tmp_path, monkeypatch, windows=TEST_NTF_WINDOWS):
    db = tmp_path / "state.sqlite3"
    reference_db.save_ntf_clip_windows(windows, db_path=db)
    monkeypatch.setattr(reference_db, "REFERENCE_DB", db)
    return db


def test_load_plv_tensor_requires_windows_table_only_when_patient_id_given(
    tmp_path, monkeypatch
):
    path = tmp_path / "PLV.Pre_Trigger.10000001.npz"
    _save_plv_npz(path, np.ones((2, 25, 6)))

    # Missing database: plain load (patient_id=None) never touches SQLite.
    missing_db = tmp_path / "missing.sqlite3"
    monkeypatch.setattr(reference_db, "REFERENCE_DB", missing_db)
    loaded = ntf.load_plv_tensor(path)
    assert loaded.signal.shape == (2, 25, 6)

    with pytest.raises(FileNotFoundError, match="ntf_clip_windows"):
        ntf.load_plv_tensor(path, patient_id="10000001")

    # Database exists via import_reference() without ntf_clip_windows: must fail loudly.
    ref_csv = tmp_path / "ref.csv"
    ref_csv.write_text("Patient ID\n10000001\n", encoding="utf-8")
    notes_csv = tmp_path / "notes.csv"
    notes_csv.write_text(
        "pat_id,encounter_id,appt_time,seizure_frequency,freq_per_month\n",
        encoding="utf-8",
    )
    db = tmp_path / "state.sqlite3"
    reference_db.import_reference(db, ref_csv, notes_csv)
    monkeypatch.setattr(reference_db, "REFERENCE_DB", db)
    with pytest.raises(RuntimeError, match="ntf_clip_windows missing"):
        ntf.load_plv_tensor(path, patient_id="10000001")


def test_load_plv_tensor_window_10000001_keeps_majority_after_implant(
    tmp_path, monkeypatch
):
    _patch_implant_dates(monkeypatch)
    _patch_ntf_windows(tmp_path, monkeypatch)
    timestamps = [
        "2001-03-10 01:00:00",
        "2001-03-10 02:00:00",
        "2001-03-11 00:00:00",
        "2001-03-12 12:00:00",
        "2001-03-13 12:00:00",
    ]
    filenames = ["lcmn0.dat", "lcmn1.dat", "lcm0.dat", "lcm1.dat", "lcm2.dat"]
    pairs = np.vstack([ALT_PAIRS, ALT_PAIRS, PAIRS, PAIRS, PAIRS])
    path = tmp_path / "PLV.Pre_Trigger.10000001.npz"
    _save_plv_npz(
        path,
        np.ones((5, 25, 6)),
        filenames=filenames,
        timestamps=timestamps,
        pairs=pairs,
    )
    loaded = ntf.load_plv_tensor(path, patient_id="10000001")
    assert loaded.clip_filename.tolist() == ["lcm0.dat", "lcm1.dat", "lcm2.dat"]
    assert loaded.n_input == 5
    assert loaded.n_dropped == 2
    assert loaded.pair_label.tolist() == PAIRS.tolist()


def test_load_plv_tensor_window_10000002_drops_clips_after_three_years(
    tmp_path, monkeypatch
):
    _patch_implant_dates(monkeypatch)
    _patch_ntf_windows(tmp_path, monkeypatch)
    timestamps = [
        "2002-04-09 00:00:00",
        "2002-04-23 00:00:00",
        "2005-04-15 15:00:00",
        "2005-04-16 00:00:00",
        "2005-06-20 00:00:00",
    ]
    filenames = ["pre.dat", "keep0.dat", "keep1.dat", "late_cm.dat", "pulvinar.dat"]
    pairs = np.vstack([PAIRS, PAIRS, PAIRS, PAIRS, ALT_PAIRS])
    path = tmp_path / "PLV.Pre_Trigger.10000002.npz"
    _save_plv_npz(
        path,
        np.ones((5, 25, 6)),
        filenames=filenames,
        timestamps=timestamps,
        pairs=pairs,
    )
    loaded = ntf.load_plv_tensor(path, patient_id="10000002")
    assert loaded.clip_filename.tolist() == ["keep0.dat", "keep1.dat"]
    assert loaded.n_dropped == 3
    assert loaded.pair_label.tolist() == PAIRS.tolist()


def test_load_plv_tensor_window_2000001_starts_day_after_implant(
    tmp_path, monkeypatch
):
    _patch_implant_dates(monkeypatch)
    _patch_ntf_windows(tmp_path, monkeypatch)
    timestamps = [
        "1990-09-15 00:00:00",
        "2003-07-20 23:00:00",
        "2003-07-26 00:00:00",
        "2003-07-27 00:00:00",
    ]
    filenames = ["old.dat", "implant_day.dat", "keep0.dat", "keep1.dat"]
    pairs = np.vstack([ALT_PAIRS, ALT_PAIRS, PAIRS, PAIRS])
    path = tmp_path / "PLV.Pre_Trigger.2000001.npz"
    _save_plv_npz(
        path,
        np.ones((4, 25, 6)),
        filenames=filenames,
        timestamps=timestamps,
        pairs=pairs,
    )
    loaded = ntf.load_plv_tensor(path, patient_id="2000001")
    assert loaded.clip_filename.tolist() == ["keep0.dat", "keep1.dat"]
    assert loaded.n_dropped == 2
    assert loaded.pair_label.tolist() == PAIRS.tolist()


def test_l1_normalization_absorbs_scale_and_preserves_reconstruction():
    rng = np.random.default_rng(1)
    weights = KTensor(
        [rng.random((5, 3)) + 0.1, rng.random((4, 3)) + 0.1, rng.random((6, 3)) + 0.1]
    )
    before = weights.full()
    ntf.l1_normalize_absorb_time(weights)
    after = weights.full()
    assert np.allclose(before, after)
    assert np.allclose(np.linalg.norm(weights.factors[1], axis=0, ord=1), 1.0)
    assert np.allclose(np.linalg.norm(weights.factors[2], axis=0, ord=1), 1.0)


def _expected_kl(x, x_h):
    """KL sum with the convention that a 0,0 pair contributes 0."""
    x = np.asarray(x, dtype=float)
    x_h = np.asarray(x_h, dtype=float)
    terms = np.empty(x.shape, dtype=float)
    both_zero = (x == 0) & (x_h == 0)
    x_zero = (x == 0) & ~both_zero
    positive = x > 0
    terms[both_zero] = 0.0
    terms[x_zero] = x_h[x_zero]
    terms[positive] = (
        x[positive] * np.log(x[positive] / x_h[positive]) - x[positive] + x_h[positive]
    )
    return float(np.sum(terms))


def test_calc_cost_beta1_is_finite_with_exact_zeros():
    x = np.array([[[1.0, 0.0], [0.4, 0.0]], [[0.0, 2.0], [0.0, 0.3]]])
    x_h = np.array([[[0.5, 0.0], [0.2, 0.7]], [[0.4, 1.0], [0.0, 0.3]]])
    cost = ncp_nnlds.calc_cost(x, x_h, beta=1)
    assert np.isfinite(cost)
    assert cost == pytest.approx(_expected_kl(x, x_h), abs=0.0)


def test_fit_ntf_one_exact_zero_converges_before_cap():
    tensor, _ = _planted_tensor(n_clip=12, n_freq=6, n_pair=4, rank=2, seed=1)
    tensor[0, 0, 0] = 0.0
    model = ntf.fit_ntf(
        tensor, 2, random_state=np.random.RandomState(1), fit_dict=CAPPED_FIT
    )
    assert model.status["converged"]
    assert model.status["iterations"] < CAPPED_FIT["max_iter"]
    assert np.isfinite(model.status["obj"])
    for factor in model.model_param["NTF"]["W"].factors:
        assert np.all(np.isfinite(factor))
        assert np.all(factor >= 0.0)


def test_fit_ntf_all_zero_pair_slice_converges_before_cap():
    tensor, _ = _planted_tensor(n_clip=12, n_freq=6, n_pair=4, rank=2, seed=2)
    tensor[:, :, 0] = 0.0
    model = ntf.fit_ntf(
        tensor, 2, random_state=np.random.RandomState(2), fit_dict=CAPPED_FIT
    )
    assert model.status["converged"]
    assert model.status["iterations"] < CAPPED_FIT["max_iter"]
    assert np.isfinite(model.status["obj"])
    for factor in model.model_param["NTF"]["W"].factors:
        assert np.all(np.isfinite(factor))
        assert np.all(factor >= 0.0)


def test_zero_free_fit_matches_legacy_kl_cost(monkeypatch):
    tensor, _ = _planted_tensor(n_clip=12, n_freq=6, n_pair=4, rank=2, seed=3)
    current = ntf.fit_ntf(
        tensor, 2, random_state=np.random.RandomState(4), fit_dict=CAPPED_FIT
    )
    calls = {"n": 0}
    original = ncp_nnlds.calc_cost

    def legacy_calc_cost(x, x_h, beta):
        calls["n"] += 1
        if beta == 1:
            return np.sum(x * np.log(x / x_h) - x + x_h)
        return original(x, x_h, beta)

    # ncp_nnlds binds calc_cost with a from-import. Patching _betadiv alone
    # would compare the current formula with itself.
    monkeypatch.setattr(ncp_nnlds, "calc_cost", legacy_calc_cost)
    legacy = ntf.fit_ntf(
        tensor, 2, random_state=np.random.RandomState(4), fit_dict=CAPPED_FIT
    )
    assert calls["n"] > 0
    assert current.status["iterations"] == legacy.status["iterations"]
    assert current.status["obj"] == pytest.approx(legacy.status["obj"], abs=0.0)
    assert np.array_equal(
        current.model_param["NTF"]["W"].full(),
        legacy.model_param["NTF"]["W"].full(),
    )


@pytest.mark.parametrize("mode", [1, 2])
def test_l1_normalize_zeros_time_column_of_dead_factor(mode):
    rng = np.random.default_rng(1)
    factors = [
        rng.random((5, 3)) + 0.1,
        rng.random((4, 3)) + 0.1,
        rng.random((6, 3)) + 0.1,
    ]
    factors[mode][:, 0] = 0.0
    weights = KTensor([factor.copy() for factor in factors])
    before = weights.full()
    ntf.l1_normalize_absorb_time(weights)
    assert np.all(weights.factors[0][:, 0] == 0.0)
    assert np.any(weights.factors[0][:, 1] > 0.0)
    assert all(np.all(np.isfinite(factor)) for factor in weights.factors)
    assert np.allclose(before, weights.full())


def _validation_case(mode=None):
    rank = 3
    rng = np.random.default_rng(5)
    factors = [
        rng.random((4, rank)) + 0.2,
        rng.random((3, rank)) + 0.2,
        rng.random((3, rank)) + 0.2,
    ]
    if mode is not None:
        mode_index = {"W_time": 0, "W_freq": 1, "W_conn": 2}[mode]
        factors[mode_index][:, 0] = 0.0
    tensor = np.einsum("tr,fr,pr->tfp", *factors) + 0.05
    metrics = ntf.compute_metrics(KTensor([factor.copy() for factor in factors]), tensor)
    frames = {
        name: pd.DataFrame(factor, columns=list(ntf.FACTOR_COLUMNS))
        for name, factor in zip(("W_time", "W_freq", "W_conn"), factors)
    }
    payload = {
        "rank": rank,
        "KL": metrics["KL"],
        "BIC": metrics["BIC"],
        "AIC": metrics["AIC"],
        "RSS": metrics["RSS"],
        "R": metrics["R"],
        **frames,
    }
    loaded = ntf.PLVTensor(
        signal=tensor,
        freqs=np.arange(tensor.shape[1], dtype=float),
        clip_filename=np.array([f"c{i}.dat" for i in range(tensor.shape[0])]),
        clip_timestamp=np.array([f"t{i}" for i in range(tensor.shape[0])]),
        pair_label=np.array(["A.B", "A.C", "B.C"]),
        n_input=tensor.shape[0],
        n_dropped=0,
        source_path=Path("plv.npz"),
    )
    full = pd.DataFrame(
        {
            "RANK": pd.Series(dtype=int),
            "W": pd.Series(dtype=object),
            "BIC": pd.Series(dtype=float),
            "KL": pd.Series(dtype=float),
            "R": pd.Series(dtype=float),
        }
    )
    xval = pd.DataFrame(columns=["RANK", "COST_TEST"])
    return loaded, xval, full, payload


@pytest.mark.parametrize("mode", ["W_time", "W_freq", "W_conn"])
def test_build_validation_errors_on_dead_component(mode):
    loaded, xval, full, payload = _validation_case(mode)
    _, errors, _ = ntf.build_validation("p", loaded, xval, full, payload, None, None)
    assert errors == [f"dead component 0 in {mode}"]


def _rank3_full(payload, other_restarts=(), selected_rep=0, selected_converged=True):
    selected_factors = [
        payload[name][list(ntf.FACTOR_COLUMNS)].to_numpy(dtype=float).copy()
        for name in ("W_time", "W_freq", "W_conn")
    ]
    rows = [
        {
            "RANK": ntf.SELECTED_RANK,
            "REP": selected_rep,
            "W": KTensor(selected_factors),
            "BIC": payload["BIC"],
            "KL": payload["KL"],
            "R": payload["R"],
            "CONVERGED": selected_converged,
        }
    ]
    for offset, (rep, factors) in enumerate(other_restarts, start=1):
        rows.append(
            {
                "RANK": ntf.SELECTED_RANK,
                "REP": rep,
                "W": KTensor([factor.copy() for factor in factors]),
                "BIC": payload["BIC"] + float(offset),
                "KL": payload["KL"],
                "R": payload["R"],
                "CONVERGED": True,
            }
        )
    return pd.DataFrame(rows)


def test_build_validation_excludes_selected_fit_from_stability():
    loaded, xval, _, payload = _validation_case()
    selected_factors = [
        payload[name][list(ntf.FACTOR_COLUMNS)].to_numpy(dtype=float)
        for name in ("W_time", "W_freq", "W_conn")
    ]
    full = _rank3_full(payload, other_restarts=[(7, selected_factors)], selected_rep=2)
    report, errors, warnings = ntf.build_validation("p", loaded, xval, full, payload, None, None)
    assert errors == []
    assert warnings == []
    assert len(report["stability"]) == 1
    assert report["stability"][0]["rep"] == 7
    assert report["stability"][0]["rep"] != 2


def test_build_validation_warns_on_single_unstable_component():
    loaded, xval, _, payload = _validation_case()
    selected_factors = [
        payload[name][list(ntf.FACTOR_COLUMNS)].to_numpy(dtype=float)
        for name in ("W_time", "W_freq", "W_conn")
    ]
    u = selected_factors[0][:, 0]
    u_unit = u / np.linalg.norm(u)
    basis = np.zeros_like(u)
    basis[int(np.argmin(u))] = 1.0
    perp = basis - np.dot(basis, u_unit) * u_unit
    perp /= np.linalg.norm(perp)
    other_factors = [factor.copy() for factor in selected_factors]
    other_factors[0][:, 0] = 0.3 * u_unit + np.sqrt(1.0 - 0.3**2) * perp

    full = _rank3_full(payload, other_restarts=[(5, other_factors)], selected_rep=2)
    report, errors, warnings = ntf.build_validation("p", loaded, xval, full, payload, None, None)
    assert errors == []
    assert len(report["stability"]) == 1
    row = report["stability"][0]
    assert row["cosine_mean"] >= ntf.STABILITY_WARN
    assert row["cosine_min"] < ntf.STABILITY_WARN
    assert any(
        "restart 5" in warning and f"{row['cosine_min']:.3f}" in warning
        for warning in warnings
    )


def test_build_validation_warns_when_selected_fit_did_not_converge():
    loaded, xval, _, payload = _validation_case()
    full_unconv = _rank3_full(payload, selected_rep=4, selected_converged=False)
    _, errors, warnings = ntf.build_validation("p", loaded, xval, full_unconv, payload, None, None)
    assert errors == []
    assert any("restart 4" in warning and "converge" in warning.lower() for warning in warnings)

    full_conv = _rank3_full(payload, selected_rep=4, selected_converged=True)
    _, errors_conv, warnings_conv = ntf.build_validation(
        "p", loaded, xval, full_conv, payload, None, None
    )
    assert errors_conv == []
    assert not any("converge" in warning.lower() for warning in warnings_conv)


@pytest.mark.parametrize(
    "improvement,expected_converged",
    [(-1e-2, False), (-1e-9, True), (1e-5, True), (None, False)],
)
def test_full_task_marks_rising_step_as_not_converged(
    monkeypatch, improvement, expected_converged
):
    tensor, factors = _planted_tensor(n_clip=6, n_freq=4, n_pair=3, rank=2, seed=7, noise=0.05)
    status = {"converged": True, "iterations": 12}
    if improvement is not None:
        status["improvement"] = improvement
    stub = types.SimpleNamespace(
        model_param={"NTF": {"W": KTensor([factor.copy() for factor in factors])}},
        fit_param={"tol": 1e-4},
        status=status,
    )
    monkeypatch.setattr(ntf, "fit_ntf", lambda *_args, **_kwargs: stub)
    result = ntf._full_task((tensor, 2, 0, 1, None))
    assert result["error"] is None
    assert result["CONVERGED"] is expected_converged


def test_aic_bic_match_reference_formula():
    weights = KTensor(
        [
            np.array([[1.0], [2.0], [3.0], [4.0]]),
            np.array([[1.0], [0.5], [1.5]]),
            np.array([[0.5], [1.0]]),
        ]
    )
    tensor = weights.full() + 0.1
    metrics = ntf.compute_metrics(weights, tensor)
    reconstructed = weights.full()
    rss = float(np.nansum((reconstructed - tensor) ** 2))
    size = reconstructed.size
    n_params = 1 * int(np.sum(reconstructed.shape))
    log_term = size * np.log(rss / size)
    expected_aic = log_term + 2 * n_params + (2 * n_params * (n_params + 1)) / (
        size - n_params - 1
    )
    expected_bic = log_term + n_params * np.log(size)
    assert metrics["RSS"] == pytest.approx(rss)
    assert metrics["AIC"] == pytest.approx(expected_aic)
    assert metrics["BIC"] == pytest.approx(expected_bic)


def test_planted_rank3_recovers_aligned_factors():
    tensor, planted = _planted_tensor(n_clip=18, n_freq=8, n_pair=6, seed=3, noise=0.0)
    full = ntf.run_full(
        tensor,
        seed=3,
        ranks=(3,),
        n_full=4,
        fit_dict={"method": "β-Divergence", "tol": 1e-5, "min_iter": 1, "max_iter": 80, "verbose": False},
        workers=1,
    )
    selected = ntf.select_optimal_full(full, rank=3)
    weights = selected["W"]
    _, _, per_mode = ntf.align_components(
        planted,
        [weights.factors[0], weights.factors[1], weights.factors[2]],
    )
    reconstructed = weights.full()
    corr = ntf.compute_metrics(weights, tensor)["R"]
    assert corr >= 0.99
    assert float(per_mode.min()) >= 0.95


def test_noisy_planted_tensor_recovers_above_fixture_threshold():
    # Fixture-specific floors for this 0.02 additive-noise draw, not paper metrics.
    tensor, planted = _planted_tensor(n_clip=18, n_freq=8, n_pair=6, seed=4, noise=0.02)
    full = ntf.run_full(
        tensor,
        seed=4,
        ranks=(3,),
        n_full=4,
        fit_dict={"method": "β-Divergence", "tol": 1e-5, "min_iter": 1, "max_iter": 80, "verbose": False},
        workers=1,
    )
    selected = ntf.select_optimal_full(full, rank=3)
    weights = selected["W"]
    _, _, per_mode = ntf.align_components(
        planted,
        [weights.factors[0], weights.factors[1], weights.factors[2]],
    )
    assert ntf.compute_metrics(weights, tensor)["R"] >= 0.90
    assert float(per_mode.mean()) >= 0.80


def test_align_components_handles_permutation_and_scale():
    rng = np.random.default_rng(5)
    reference = [rng.random((8, 3)) + 0.2 for _ in range(3)]
    perm = np.array([2, 0, 1])
    scales = np.array([1.5, 0.5, 2.0])
    candidate = [mode[:, perm] * scales for mode in reference]
    aligned, assignment, per_mode = ntf.align_components(reference, candidate)
    assert float(per_mode.min()) == pytest.approx(1.0, abs=1e-6)
    for mode_i, ref_mode in enumerate(reference):
        ref_unit = ref_mode / np.linalg.norm(ref_mode, axis=0)
        aligned_unit = aligned[mode_i] / np.linalg.norm(aligned[mode_i], axis=0)
        assert np.allclose(aligned_unit, ref_unit)
    assert sorted(assignment.tolist()) == [0, 1, 2]


def test_xval_freezes_frequency_and_connection_modes():
    tensor, _ = _planted_tensor(n_clip=12, n_freq=5, n_pair=4, seed=6)
    train = tensor[:8]
    held = tensor[8:]
    train_model = ntf.fit_ntf(train, 2, random_state=np.random.RandomState(6), fit_dict=FAST_FIT)
    test_model = ntf.fit_ntf(
        held,
        2,
        random_state=np.random.RandomState(7),
        fixed_axes=[1, 2],
        preset_factors=train_model.model_param["NTF"]["W"],
        fit_dict=FAST_FIT,
    )
    train_w = train_model.model_param["NTF"]["W"]
    test_w = test_model.model_param["NTF"]["W"]
    assert np.allclose(train_w.factors[1], test_w.factors[1])
    assert np.allclose(train_w.factors[2], test_w.factors[2])
    assert test_w.factors[0].shape[0] == held.shape[0]


def test_gen_folds_covers_every_clip_and_skips_below_ten():
    folds = ntf.gen_folds(23, n_fold=10, rng=np.random.RandomState(8))
    stacked = np.concatenate(folds)
    assert len(folds) == 10
    assert sorted(stacked.tolist()) == list(range(23))
    table, knee, reason = ntf.run_xval(
        np.ones((9, 5, 4)), seed=1, ranks=(2,), n_fold=10, workers=1
    )
    assert table.empty
    assert reason is not None
    assert knee is None


def test_select_optimal_ignores_failed_rows_and_errors_when_none_remain():
    good = KTensor([np.ones((3, 3)), np.ones((3, 3)), np.ones((3, 3))])
    df = pd.DataFrame(
        {
            "RANK": [3, 3, 2],
            "BIC": [np.nan, 10.0, 1.0],
            "W": [None, good, good],
            "KL": [np.nan, 1.0, 1.0],
            "AIC": [np.nan, 2.0, 2.0],
            "RSS": [np.nan, 0.2, 0.2],
            "R": [np.nan, 0.9, 0.9],
        }
    )
    selected = ntf.select_optimal_full(df, rank=3)
    assert selected["BIC"] == 10.0
    with pytest.raises(ntf.NTFSelectionError):
        ntf.select_optimal_full(df.iloc[[0]], rank=3)


def test_optimal_payload_schema_and_row_order(tmp_path):
    loaded = ntf.PLVTensor(
        signal=np.ones((2, 25, 6)),
        freqs=FREQS,
        clip_filename=np.array(["a.dat", "b.dat"]),
        clip_timestamp=np.array(["t0", "t1"]),
        pair_label=PAIRS,
        n_input=2,
        n_dropped=0,
        source_path=tmp_path / "PLV.Pre_Trigger.1.npz",
    )
    weights = KTensor([np.ones((2, 3)), np.ones((25, 3)), np.ones((6, 3))])
    row = pd.Series(
        {"RANK": 3, "KL": 1.0, "BIC": 2.0, "AIC": 3.0, "RSS": 0.1, "R": 0.9, "W": weights}
    )
    payload = ntf.build_optimal_payload("1", row, loaded, seed=13)
    assert payload["schema_version"] == 1
    assert payload["seed"] == 13
    assert list(payload["W_time"]["Filename"]) == ["a.dat", "b.dat"]
    assert list(payload["W_time"].index) == ["t0", "t1"]
    assert list(payload["W_time"].columns[:3]) == ["Fac_0", "Fac_1", "Fac_2"]
    assert payload["W_freq"].index.name == "Frequency"
    assert payload["W_conn"].index.name == "Connections"


def test_identical_seeds_reproduce_folds():
    left = ntf.gen_folds(20, rng=ntf.child_random_state(11, 0))
    right = ntf.gen_folds(20, rng=ntf.child_random_state(11, 0))
    for a, b in zip(left, right):
        assert np.array_equal(a, b)
    assert ntf.child_random_state(None, 0) is None


def _write_patient_plv(tmp_path, patient_id, n_clip=12, nan_last=False):
    rng = np.random.default_rng(12)
    signal = 0.2 + 0.6 * rng.random((n_clip, 25, 6))
    if nan_last:
        signal[-1, 0, 0] = np.nan
    path = (
        tmp_path
        / patient_id
        / "rns_net_reorg"
        / "connectivity"
        / f"PLV.Pre_Trigger.{patient_id}.npz"
    )
    _save_plv_npz(path, signal)
    return path


def test_patient_runner_resume_overwrite_and_validation(tmp_path, monkeypatch):
    patient_id = "123"
    _write_patient_plv(tmp_path, patient_id, n_clip=12)
    monkeypatch.setattr(ntf, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.connectivity.plv.PATIENTS_DIR", tmp_path)
    kwargs = dict(ranks=(3,), n_full=1, n_fold=10, seed=13, fit_dict=FAST_FIT, workers=1)
    first = ntf.run_ntf_patient(patient_id, overwrite=True, **kwargs)
    assert first.actions["full"] == "written"
    assert first.outputs["validation_png"].is_file()
    report = json.loads(first.outputs["validation_json"].read_text(encoding="utf-8"))
    assert report["n_retained"] == 12
    assert "errors" in report
    second = ntf.run_ntf_patient(patient_id, overwrite=False, **kwargs)
    assert second.actions["full"] == "reused"
    assert second.actions["optimal"] == "reused"
    first.outputs["optimal"].unlink()
    first.outputs["validation_json"].unlink()
    first.outputs["validation_png"].unlink()
    third = ntf.run_ntf_patient(patient_id, overwrite=False, **kwargs)
    assert third.actions["full"] == "reused"
    assert third.actions["optimal"] == "written"
    assert third.actions["validation"] == "written"
    payload = pd.read_pickle(third.outputs["optimal"])
    assert payload["W_time"].shape[0] == 12


_RUNNER = dict(ranks=(3,), n_full=1, n_fold=10, seed=13, fit_dict=FAST_FIT, workers=1)


def _patch_patient_plv(tmp_path, monkeypatch, n_clip=12):
    patient_id = "123"
    _write_patient_plv(tmp_path, patient_id, n_clip=n_clip)
    monkeypatch.setattr(ntf, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.connectivity.plv.PATIENTS_DIR", tmp_path)
    return patient_id


def _inject_validation_error(monkeypatch, message="injected failure"):
    real = ntf.build_validation

    def wrapped(*args, **kwargs):
        report, errors, warnings = real(*args, **kwargs)
        errors.append(message)
        return report, errors, warnings

    monkeypatch.setattr(ntf, "build_validation", wrapped)


def test_failing_validation_leaves_no_optimal_and_records_errors(tmp_path, monkeypatch):
    patient_id = _patch_patient_plv(tmp_path, monkeypatch)
    _inject_validation_error(monkeypatch)
    with pytest.raises(ntf.NTFValidationError, match="injected failure"):
        ntf.run_ntf_patient(patient_id, overwrite=True, **_RUNNER)
    paths = ntf.ntf_paths(patient_id)
    assert not paths["optimal"].is_file()
    report = json.loads(paths["validation_json"].read_text(encoding="utf-8"))
    assert "injected failure" in report["errors"]


def test_validation_figure_oserror_deletes_optimal_first(tmp_path, monkeypatch):
    patient_id = _patch_patient_plv(tmp_path, monkeypatch)
    first = ntf.run_ntf_patient(patient_id, overwrite=True, **_RUNNER)
    assert first.outputs["optimal"].is_file()
    _inject_validation_error(monkeypatch)

    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(ntf, "write_validation_figure", boom)
    with pytest.raises(OSError, match="disk full"):
        ntf.run_ntf_patient(patient_id, overwrite=True, **_RUNNER)
    assert not first.outputs["optimal"].is_file()


def test_reused_payload_failed_validation_deletes_optimal(tmp_path, monkeypatch):
    patient_id = _patch_patient_plv(tmp_path, monkeypatch)
    first = ntf.run_ntf_patient(patient_id, overwrite=True, **_RUNNER)
    first.outputs["validation_json"].unlink()
    first.outputs["validation_png"].unlink()
    _inject_validation_error(monkeypatch)
    with pytest.raises(ntf.NTFValidationError, match="injected failure"):
        ntf.run_ntf_patient(patient_id, overwrite=False, **_RUNNER)
    assert not first.outputs["optimal"].is_file()


def test_legacy_optimal_beside_error_json_is_deleted(tmp_path, monkeypatch):
    patient_id = _patch_patient_plv(tmp_path, monkeypatch)
    first = ntf.run_ntf_patient(patient_id, overwrite=True, **_RUNNER)
    report = json.loads(first.outputs["validation_json"].read_text(encoding="utf-8"))
    report["errors"] = ["legacy error"]
    first.outputs["validation_json"].write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ntf.NTFValidationError, match="legacy error"):
        ntf.run_ntf_patient(patient_id, overwrite=False, **_RUNNER)
    assert not first.outputs["optimal"].is_file()


def test_overwrite_failed_validation_deletes_previous_optimal(tmp_path, monkeypatch):
    patient_id = _patch_patient_plv(tmp_path, monkeypatch)
    first = ntf.run_ntf_patient(patient_id, overwrite=True, **_RUNNER)
    assert first.outputs["optimal"].is_file()
    _inject_validation_error(monkeypatch)
    with pytest.raises(ntf.NTFValidationError, match="injected failure"):
        ntf.run_ntf_patient(patient_id, overwrite=True, **_RUNNER)
    assert not first.outputs["optimal"].is_file()


def test_under_ten_clips_rerun_reuses_validation(tmp_path, monkeypatch):
    patient_id = _patch_patient_plv(tmp_path, monkeypatch, n_clip=9)
    kwargs = dict(_RUNNER)
    kwargs["seed"] = 14
    first = ntf.run_ntf_patient(patient_id, overwrite=True, **kwargs)
    assert first.actions["xval"] == "skipped"
    assert first.n_retained == 9
    assert not first.outputs["xval"].is_file()
    second = ntf.run_ntf_patient(patient_id, overwrite=False, **kwargs)
    assert second.actions["xval"] == "skipped"
    assert second.actions["validation"] == "reused"
    assert not second.outputs["xval"].is_file()


def test_second_run_still_raises_when_validation_keeps_failing(tmp_path, monkeypatch):
    patient_id = _patch_patient_plv(tmp_path, monkeypatch)
    _inject_validation_error(monkeypatch)
    with pytest.raises(ntf.NTFValidationError):
        ntf.run_ntf_patient(patient_id, overwrite=True, **_RUNNER)
    with pytest.raises(ntf.NTFValidationError, match="injected failure"):
        ntf.run_ntf_patient(patient_id, overwrite=False, **_RUNNER)
    assert not ntf.ntf_paths(patient_id)["optimal"].is_file()


def test_rewritten_xval_refreshes_validation_json(tmp_path, monkeypatch):
    patient_id = _patch_patient_plv(tmp_path, monkeypatch)
    first = ntf.run_ntf_patient(patient_id, overwrite=True, **_RUNNER)
    first.outputs["xval"].unlink()
    second = ntf.run_ntf_patient(patient_id, overwrite=False, **_RUNNER)
    assert second.actions["xval"] == "written"
    assert second.actions["validation"] == "written"


def _load_script(name):
    path = WORKSPACE / "scripts" / name
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_standalone_cli_prints_result_and_nonzero_on_failure(tmp_path, monkeypatch, capsys):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(var, "1")
    script = _load_script("011_factorize_ntf.py")
    monkeypatch.setattr(script, "is_thalamic_patient", lambda _pid: True)

    def boom(*_args, **_kwargs):
        raise ntf.NTFValidationError("bad reconstruction")

    monkeypatch.setattr(script, "run_ntf_patient", boom)
    with pytest.raises(ntf.NTFValidationError):
        script.process_patient("123", overwrite=False, allow_non_thalamic=False, seed=1)

    result = ntf.NTFRunResult(
        patient_id="123",
        n_input=4,
        n_retained=4,
        n_dropped=0,
        outputs={"full": tmp_path / "full.pkl"},
        actions={"full": "written"},
        elapsed_sec=1.2,
        warnings=["unstable"],
    )
    monkeypatch.setattr(script, "run_ntf_patient", lambda *_args, **_kwargs: result)
    script.process_patient("123", seed=4)
    captured = capsys.readouterr().out
    assert "retained=4" in captured
    assert "seed=None" in captured
    assert "full: written" in captured

    monkeypatch.setattr(sys, "argv", ["011_factorize_ntf.py", "--patient", "123", "--seed", "9"])
    called = {}

    def fake_process(
        patient_id, overwrite=False, allow_non_thalamic=False, seed=None, workers=None
    ):
        called.update(
            {
                "patient_id": patient_id,
                "overwrite": overwrite,
                "allow_non_thalamic": allow_non_thalamic,
                "seed": seed,
                "workers": workers,
            }
        )

    monkeypatch.setattr(script, "process_patient", fake_process)
    script.main()
    assert called == {
        "patient_id": "123",
        "overwrite": False,
        "allow_non_thalamic": False,
        "seed": 9,
        "workers": None,
    }


def test_master_pipeline_forwards_overwrite_and_ntf_seed(monkeypatch):
    script = _load_script("run_pipeline.py")
    captured = []
    monkeypatch.setattr(script, "run_step", lambda name, args: captured.append((name, args)))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_pipeline.py",
            "--patient",
            "123",
            "--overwrite",
            "--ntf-seed",
            "7",
            "--glm-seed",
            "11",
        ],
    )
    script.main()
    names = [name for name, _args in captured]
    assert "011_factorize_ntf.py" in names
    assert names[-1] == "012_fit_poisson_glm.py"
    ntf_args = dict(captured)["011_factorize_ntf.py"]
    assert ntf_args[:2] == ["--patient", "123"]
    assert "--overwrite" in ntf_args
    assert ntf_args[ntf_args.index("--seed") + 1] == "7"
    glm_args = dict(captured)["012_fit_poisson_glm.py"]
    assert "--overwrite" in glm_args
    assert glm_args[glm_args.index("--seed") + 1] == "11"


# NumPy names that old SciPy re-exported and the reference fork calls as scipy.<name>.
_REMOVED_SCIPY_NAMES = ("random", "dot", "reshape", "array")


class _MunkresStub:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("munkres stub must not be called by the solver")


def test_vendored_matches_reference_on_small_tensor(monkeypatch):
    ref_root = WORKSPACE / "EpiNetReorgChronicRNS" / "tensortools"
    if not (ref_root / "tensortools").is_dir():
        pytest.skip("reference clone EpiNetReorgChronicRNS/ is not present")

    import scipy

    for name in _REMOVED_SCIPY_NAMES:
        if not hasattr(scipy, name):
            monkeypatch.setattr(scipy, name, getattr(np, name), raising=False)
    # tensortools/__init__ imports kruskal_align, which needs munkres; the solver never calls it.
    if importlib.util.find_spec("munkres") is None:
        stub = types.ModuleType("munkres")
        stub.Munkres = _MunkresStub
        monkeypatch.setitem(sys.modules, "munkres", stub)
    monkeypatch.syspath_prepend(str(ref_root))

    tensor = 0.2 + 0.5 * np.random.RandomState(21).random((6, 4, 3))
    local = ntf.fit_ntf(tensor, 2, random_state=np.random.RandomState(21), fit_dict=FAST_FIT)
    try:
        ref_mod = importlib.import_module("tensortools.optimize.ncp_nnlds")
        ref_model = ref_mod.init_model(
            tensor,
            rank=2,
            NTF_dict={"beta": 1, "init": "rand"},
            REG_dict=None,
            LDS_dict=None,
            random_state=np.random.RandomState(21),
        )
        ref_model = ref_mod.model_update(
            tensor,
            ref_model,
            exog_input=None,
            mask=np.ones_like(tensor, dtype=bool),
            fit_dict=FAST_FIT,
        )
        ref_obj = ref_model.status["obj"]
        ref_w = ref_model.model_param["NTF"]["W"].full()
    finally:
        for name in list(sys.modules):
            if name == "tensortools" or name.startswith("tensortools."):
                sys.modules.pop(name, None)

    assert local.status["obj"] == pytest.approx(ref_obj, rel=1e-10, abs=1e-12)
    assert np.allclose(local.model_param["NTF"]["W"].full(), ref_w, rtol=1e-10, atol=1e-12)


def _assert_ntf_tables_bit_identical(left: pd.DataFrame, right: pd.DataFrame):
    assert list(left.columns) == list(right.columns)
    assert len(left) == len(right)
    scalar_cols = [col for col in left.columns if col != "W"]
    assert left[scalar_cols].equals(right[scalar_cols])
    for w_left, w_right in zip(left["W"], right["W"]):
        if w_left is None or w_right is None:
            assert w_left is None and w_right is None
        else:
            assert w_left.rank == w_right.rank
            assert len(w_left.factors) == len(w_right.factors)
            for f_left, f_right in zip(w_left.factors, w_right.factors):
                assert np.array_equal(f_left, f_right)


def _extract_progress_lines(log_text: str):
    lines = []
    for line in log_text.splitlines():
        if "XVAL rank=" in line:
            lines.append(line.split("rns_net_reorg: ", 1)[1])
        elif "FULL rank=" in line:
            msg = line.split("rns_net_reorg: ", 1)[1]
            lines.append(re.sub(r" elapsed=[0-9.]+s$", "", msg))
    return lines


@pytest.mark.parametrize(
    "cpus,expected",
    [(1, 1), (2, 1), (4, 3), (8, 6), (32, 16)],
)
def test_default_ntf_workers_cpu_counts(monkeypatch, cpus, expected):
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    assert ntf.default_ntf_workers() == expected


@pytest.mark.parametrize("bad_workers", [0, True])
def test_invalid_workers_raises_value_error(tmp_path, monkeypatch, bad_workers):
    monkeypatch.setattr(ntf, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.connectivity.plv.PATIENTS_DIR", tmp_path)
    tiny = np.ones((5, 4, 3))
    with pytest.raises(ValueError):
        ntf.run_xval(tiny, seed=1, ranks=(2,), n_fold=10, workers=bad_workers)
    with pytest.raises(ValueError):
        ntf.run_full(tiny, seed=1, ranks=(2,), n_full=1, fit_dict=FAST_FIT, workers=bad_workers)
    with pytest.raises(ValueError):
        ntf.run_ntf_patient("999", workers=bad_workers)


def test_parallel_xval_and_full_match_serial_bit_for_bit_including_failed_rank(caplog):
    tensor, _ = _planted_tensor(n_clip=12, n_freq=8, n_pair=6, seed=19)
    with caplog.at_level(logging.WARNING, logger="rns_net_reorg"):
        xval_serial, knee_serial, reason_serial = ntf.run_xval(
            tensor, seed=21, ranks=(0, 2, 3), n_fold=4, fit_dict=FAST_FIT, workers=1
        )
        caplog.clear()
        xval_par, knee_par, reason_par = ntf.run_xval(
            tensor, seed=21, ranks=(0, 2, 3), n_fold=4, fit_dict=FAST_FIT, workers=2
        )
        xval_warnings = [rec.message for rec in caplog.records if rec.levelno == logging.WARNING]

    assert knee_serial == knee_par
    assert reason_serial == reason_par
    _assert_ntf_tables_bit_identical(xval_serial, xval_par)
    xval_rank0 = xval_par[xval_par["RANK"] == 0]
    assert len(xval_rank0) == 4
    assert xval_rank0["COST_TRAIN"].isna().all()
    assert xval_rank0["COST_TEST"].isna().all()
    assert xval_rank0["W"].isna().all()
    assert any("XVAL rank=0" in msg and "failed:" in msg for msg in xval_warnings)

    with caplog.at_level(logging.WARNING, logger="rns_net_reorg"):
        full_serial = ntf.run_full(
            tensor, seed=22, ranks=(0, 2, 3), n_full=2, fit_dict=FAST_FIT, workers=1
        )
        caplog.clear()
        full_par = ntf.run_full(
            tensor, seed=22, ranks=(0, 2, 3), n_full=2, fit_dict=FAST_FIT, workers=2
        )
        full_warnings = [rec.message for rec in caplog.records if rec.levelno == logging.WARNING]

    _assert_ntf_tables_bit_identical(full_serial, full_par)
    full_rank0 = full_par[full_par["RANK"] == 0]
    assert len(full_rank0) == 2
    assert full_rank0["KL"].isna().all()
    assert full_rank0["BIC"].isna().all()
    assert full_rank0["W"].isna().all()
    assert any("FULL rank=0" in msg and "failed:" in msg for msg in full_warnings)


def test_parallel_run_ntf_patient_matches_serial_and_logs(tmp_path, monkeypatch, caplog):
    patient_id = _patch_patient_plv(tmp_path, monkeypatch, n_clip=12)
    kwargs = dict(ranks=(2, 3), n_full=2, n_fold=4, seed=25, fit_dict=FAST_FIT)

    with caplog.at_level(logging.INFO, logger="rns_net_reorg"):
        res_serial = ntf.run_ntf_patient(patient_id, overwrite=True, workers=1, **kwargs)
        xval_serial = pd.read_pickle(res_serial.outputs["xval"])
        full_serial = pd.read_pickle(res_serial.outputs["full"])
        opt_serial = pd.read_pickle(res_serial.outputs["optimal"])
        val_serial = json.loads(res_serial.outputs["validation_json"].read_text(encoding="utf-8"))
        png_serial = res_serial.outputs["validation_png"].read_bytes()
        log_serial = _extract_progress_lines(res_serial.outputs["log"].read_text(encoding="utf-8"))

        res_serial.outputs["log"].unlink()

        res_par = ntf.run_ntf_patient(patient_id, overwrite=True, workers=2, **kwargs)
        xval_par = pd.read_pickle(res_par.outputs["xval"])
        full_par = pd.read_pickle(res_par.outputs["full"])
        opt_par = pd.read_pickle(res_par.outputs["optimal"])
        val_par = json.loads(res_par.outputs["validation_json"].read_text(encoding="utf-8"))
        png_par = res_par.outputs["validation_png"].read_bytes()
        log_par = _extract_progress_lines(res_par.outputs["log"].read_text(encoding="utf-8"))

    _assert_ntf_tables_bit_identical(xval_serial, xval_par)
    _assert_ntf_tables_bit_identical(full_serial, full_par)
    assert opt_serial.keys() == opt_par.keys()
    for key in opt_serial:
        if key in ("W_time", "W_freq", "W_conn"):
            assert opt_serial[key].equals(opt_par[key])
        else:
            assert opt_serial[key] == opt_par[key]
    assert val_serial == val_par
    assert png_par == png_serial
    assert len(log_serial) == 2 * 4 + 2 * 2
    assert log_par == log_serial


def test_blas_oversubscription_warning(tmp_path, monkeypatch, caplog):
    blas_vars = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    tensor, _ = _planted_tensor(n_clip=12, n_freq=8, n_pair=6, seed=31)

    for var in blas_vars:
        monkeypatch.setenv(var, "2")

    with caplog.at_level(logging.WARNING, logger="rns_net_reorg"):
        caplog.clear()
        ntf.run_xval(tensor, seed=31, ranks=(2,), n_fold=2, fit_dict=FAST_FIT, workers=2)
        xval_blas = [r.message for r in caplog.records if "THREADS" in r.message]
        assert len(xval_blas) == 1

        caplog.clear()
        ntf.run_full(tensor, seed=31, ranks=(2,), n_full=1, fit_dict=FAST_FIT, workers=2)
        full_blas = [r.message for r in caplog.records if "THREADS" in r.message]
        assert len(full_blas) == 1

        patient_id = _patch_patient_plv(tmp_path, monkeypatch, n_clip=12)
        caplog.clear()
        res = ntf.run_ntf_patient(
            patient_id, overwrite=True, ranks=(3,), n_full=1, n_fold=2, seed=31, fit_dict=FAST_FIT, workers=2
        )
        patient_blas = [r.message for r in caplog.records if "THREADS" in r.message]
        assert len(patient_blas) == 1
        assert not any("THREADS" in w for w in res.warnings)
        report = json.loads(res.outputs["validation_json"].read_text(encoding="utf-8"))
        assert not any("THREADS" in w for w in report["warnings"])

    for var in blas_vars:
        monkeypatch.setenv(var, "1")

    with caplog.at_level(logging.WARNING, logger="rns_net_reorg"):
        caplog.clear()
        ntf.run_xval(tensor, seed=31, ranks=(2,), n_fold=2, fit_dict=FAST_FIT, workers=2)
        ntf.run_full(tensor, seed=31, ranks=(2,), n_full=1, fit_dict=FAST_FIT, workers=2)
        ntf.run_ntf_patient(
            patient_id, overwrite=True, ranks=(3,), n_full=1, n_fold=2, seed=31, fit_dict=FAST_FIT, workers=2
        )
        assert not [r.message for r in caplog.records if "THREADS" in r.message]


def test_cli_forwards_workers_and_ntf_workers(monkeypatch):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(var, "1")
    ntf_script = _load_script("011_factorize_ntf.py")

    forwarded = {}
    monkeypatch.setattr(ntf_script, "is_thalamic_patient", lambda _pid: True)
    monkeypatch.setattr(
        ntf_script,
        "run_ntf_patient",
        lambda pid, overwrite=False, seed=None, workers=None: (
            forwarded.update({"pid": pid, "workers": workers}),
            ntf.NTFRunResult(
                patient_id=pid,
                n_input=1,
                n_retained=1,
                n_dropped=0,
                outputs={},
                actions={},
                elapsed_sec=0.1,
            ),
        )[1],
    )
    ntf_script.process_patient("123", workers=2)
    assert forwarded == {"pid": "123", "workers": 2}

    called = {}

    def fake_process(
        patient_id, overwrite=False, allow_non_thalamic=False, seed=None, workers=None
    ):
        called.update({"patient_id": patient_id, "workers": workers})

    monkeypatch.setattr(ntf_script, "process_patient", fake_process)
    monkeypatch.setattr(sys, "argv", ["011_factorize_ntf.py", "--patient", "123", "--workers", "2"])
    ntf_script.main()
    assert called == {"patient_id": "123", "workers": 2}

    pipe_script = _load_script("run_pipeline.py")
    captured = []
    monkeypatch.setattr(pipe_script, "run_step", lambda name, args: captured.append((name, args)))
    monkeypatch.setattr(
        sys, "argv", ["run_pipeline.py", "--patient", "123", "--ntf-workers", "2"]
    )
    pipe_script.main()
    ntf_args = dict(captured)["011_factorize_ntf.py"]
    assert ntf_args[ntf_args.index("--workers") + 1] == "2"


def _load_ntf_data_snapshot(outputs):
    xval = pd.read_pickle(outputs["xval"])[["RANK", "FOLD", "COST_TRAIN", "COST_TEST"]]
    full = pd.read_pickle(outputs["full"])[["KL", "BIC", "R", "CONVERGED"]]
    payload = pd.read_pickle(outputs["optimal"])
    return xval, full, payload["W_time"], payload["W_freq"], payload["W_conn"]


def _assert_ntf_data_equal(left, right):
    xval_l, full_l, wt_l, wf_l, wc_l = left
    xval_r, full_r, wt_r, wf_r, wc_r = right
    assert xval_l.equals(xval_r)
    assert full_l.equals(full_r)
    assert wt_l.equals(wt_r)
    assert wf_l.equals(wf_r)
    assert wc_l.equals(wc_r)


def test_seed_saved_in_result_payload_and_validation(tmp_path, monkeypatch):
    patient_id = _patch_patient_plv(tmp_path, monkeypatch, n_clip=12)
    kwargs = dict(ranks=(3,), n_full=1, n_fold=4, fit_dict=FAST_FIT, workers=1)

    default_res = ntf.run_ntf_patient(patient_id, overwrite=True, **kwargs)
    assert isinstance(default_res.seed, int) and not isinstance(default_res.seed, bool)
    default_payload = pd.read_pickle(default_res.outputs["optimal"])
    default_report = json.loads(
        default_res.outputs["validation_json"].read_text(encoding="utf-8")
    )
    assert default_payload["seed"] == default_res.seed
    assert default_report["seed"] == default_res.seed

    explicit_res = ntf.run_ntf_patient(patient_id, overwrite=True, seed=13, **kwargs)
    assert explicit_res.seed == 13
    explicit_payload = pd.read_pickle(explicit_res.outputs["optimal"])
    explicit_report = json.loads(
        explicit_res.outputs["validation_json"].read_text(encoding="utf-8")
    )
    assert explicit_payload["seed"] == 13
    assert explicit_report["seed"] == 13


def test_saved_seed_replays_default_run(tmp_path, monkeypatch):
    patient_id = _patch_patient_plv(tmp_path, monkeypatch, n_clip=12)
    kwargs = dict(ranks=(3,), n_full=2, n_fold=4, fit_dict=FAST_FIT, workers=1)

    first = ntf.run_ntf_patient(patient_id, overwrite=True, **kwargs)
    saved_seed = pd.read_pickle(first.outputs["optimal"])["seed"]
    snap_first = _load_ntf_data_snapshot(first.outputs)

    second = ntf.run_ntf_patient(patient_id, overwrite=True, **kwargs)
    snap_second = _load_ntf_data_snapshot(second.outputs)
    _assert_ntf_data_equal(snap_first, snap_second)

    replayed = ntf.run_ntf_patient(
        patient_id, overwrite=True, seed=saved_seed, **kwargs
    )
    snap_replayed = _load_ntf_data_snapshot(replayed.outputs)
    _assert_ntf_data_equal(snap_first, snap_replayed)


def test_reused_payload_reports_its_own_seed_and_legacy_none(tmp_path, monkeypatch):
    patient_id = _patch_patient_plv(tmp_path, monkeypatch, n_clip=12)
    kwargs = dict(ranks=(3,), n_full=1, n_fold=4, fit_dict=FAST_FIT, workers=1)

    first = ntf.run_ntf_patient(patient_id, overwrite=True, seed=13, **kwargs)
    first.outputs["validation_json"].unlink()
    first.outputs["validation_png"].unlink()

    reused = ntf.run_ntf_patient(patient_id, overwrite=False, seed=7, **kwargs)
    assert reused.actions["optimal"] == "reused"
    assert reused.actions["validation"] == "written"
    assert reused.seed == 13
    reused_report = json.loads(
        reused.outputs["validation_json"].read_text(encoding="utf-8")
    )
    assert reused_report["seed"] == 13

    payload = pd.read_pickle(reused.outputs["optimal"])
    payload.pop("seed")
    pd.to_pickle(payload, reused.outputs["optimal"])
    reused.outputs["validation_json"].unlink()
    reused.outputs["validation_png"].unlink()

    legacy = ntf.run_ntf_patient(patient_id, overwrite=False, seed=7, **kwargs)
    assert legacy.actions["optimal"] == "reused"
    assert legacy.actions["validation"] == "written"
    assert legacy.seed is None
    legacy_report = json.loads(
        legacy.outputs["validation_json"].read_text(encoding="utf-8")
    )
    assert "seed" in legacy_report
    assert legacy_report["seed"] is None

