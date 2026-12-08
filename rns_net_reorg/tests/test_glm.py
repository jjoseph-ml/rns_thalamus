from support_reference import point_reference_at
from support_stim import write_step2_outputs
import importlib.util
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

from rns_net_reorg.connectivity import aggregate
from rns_net_reorg.modeling import glm_poisson
from rns_net_reorg.preproc import line_length


WORKSPACE = Path(__file__).resolve().parents[2]
PATIENT_ID = "1234567"


def _load_script(name):
    path = WORKSPACE / "scripts" / name
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _patch_dirs(monkeypatch, tmp_path):
    monkeypatch.setattr(glm_poisson, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(glm_poisson, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(aggregate, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(line_length, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.io.histograms.PATIENTS_DIR", tmp_path)


def _write_reference_csv(tmp_path, implant="2020-01-01", patient_id=PATIENT_ID):
    path = tmp_path / "NP_Reference.csv"
    pd.DataFrame(
        {
            "Patient ID": [patient_id],
            "Date_First_Implant": [implant],
            "Localization": ["Thalamic"],
        }
    ).to_csv(path, index=False)
    return path


def _write_hourly(tmp_path, timestamps, rx, le, patient_id=PATIENT_ID):
    derived = tmp_path / patient_id / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "UTC start time": timestamps,
            "Episode starts with RX": rx,
            "Long episodes": le,
        }
    ).to_csv(derived / "histograms_hourly.csv", index=False)


def _write_stim(tmp_path, filenames, patient_id=PATIENT_ID, failed=()):
    write_step2_outputs(tmp_path, patient_id, filenames, failed=failed)


def _write_ll_feat(tmp_path, timestamps, filenames, means, variances, patient_id=PATIENT_ID):
    ll_dir = tmp_path / patient_id / "rns_net_reorg" / "linelength"
    ll_dir.mkdir(parents=True, exist_ok=True)
    n_clip = len(filenames)
    signal = np.zeros((n_clip, 2, 4), dtype=float)
    signal[:, 0, :] = np.asarray(means, dtype=float)[:, None]
    signal[:, 1, :] = np.asarray(variances, dtype=float)[:, None]
    np.savez(
        ll_dir / f"LL_FEAT.Pre_Trigger.{patient_id}.npz",
        signal=signal,
        clip_timestamp=np.asarray(timestamps).astype(str),
        clip_filename=np.asarray(filenames).astype(str),
    )


def _write_ntf(tmp_path, timestamps, filenames, factors, patient_id=PATIENT_ID):
    ntf_dir = tmp_path / patient_id / "rns_net_reorg" / "ntf"
    ntf_dir.mkdir(parents=True, exist_ok=True)
    w_time = pd.DataFrame(factors, index=pd.Index(timestamps, name="Timestamp"))
    w_time["Filename"] = filenames
    payload = {"rank": 3, "patient_id": patient_id, "W_time": w_time}
    pd.to_pickle(payload, ntf_dir / f"NTF_Optimal.{patient_id}.pkl")


def _plant_patient(
    tmp_path,
    n_days=12,
    include_blank=True,
    rx_scale=3.0,
    constant_fac=False,
    zero_rx=False,
    rank=3,
):
    implant = date(2020, 1, 1)
    filenames = [f"c{i}.dat" for i in range(n_days)]
    timestamps = [f"2020-01-{i + 2:02d} 12:00:00" for i in range(n_days)]
    if constant_fac:
        factors = {
            "Fac_0": np.ones(n_days),
            "Fac_1": np.ones(n_days) * 2,
            "Fac_2": np.ones(n_days) * 3,
        }
    else:
        factors = {
            "Fac_0": np.linspace(0.2, 1.4, n_days),
            "Fac_1": np.cos(np.linspace(0, 7, n_days)) + 1.5,
            "Fac_2": np.sin(np.linspace(0, 3, n_days)) + 1.5,
        }
    means = np.linspace(4.0, 8.0, n_days)
    variances = np.linspace(1.0, 4.0, n_days)
    hourly_ts = [f"2020-01-{i + 2:02d} 00:00:00" for i in range(n_days)]
    rx = [0 if zero_rx else (i + 1) * rx_scale for i in range(n_days)]
    le = [i % 3 for i in range(n_days)]

    _write_ntf(tmp_path, timestamps, filenames, factors)
    if rank != 3:
        path = tmp_path / PATIENT_ID / "rns_net_reorg" / "ntf" / f"NTF_Optimal.{PATIENT_ID}.pkl"
        payload = pd.read_pickle(path)
        payload["rank"] = rank
        pd.to_pickle(payload, path)
    _write_ll_feat(tmp_path, timestamps, filenames, means, variances)
    _write_hourly(tmp_path, hourly_ts, rx, le)
    blank = [filenames[0]] if include_blank else []
    _write_stim(tmp_path, blank)
    return implant


def test_wce_kernel_normalized_and_truncated():
    dose = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    out = glm_poisson.weighted_cumulative_dose(dose, 2)
    kernel = np.exp(-np.arange(10000) / 2.0)
    kernel = kernel / kernel.sum()
    expected = np.convolve(dose, kernel, mode="full")[: len(dose)]
    np.testing.assert_allclose(out, expected)
    np.testing.assert_allclose(glm_poisson.weighted_cumulative_dose(dose, 0), dose)
    assert np.isclose(kernel.sum(), 1.0)


def test_combine_temporal_features_implant_relative_and_blank(
    monkeypatch, tmp_path
):
    _patch_dirs(monkeypatch, tmp_path)
    _write_reference_csv(tmp_path)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    _plant_patient(tmp_path, n_days=8, include_blank=True)

    daily = glm_poisson.combine_temporal_features(PATIENT_ID)
    assert daily.index.name == "time_since_implant"
    assert daily.index[0] == pd.Timedelta(0)
    # Clip on Jan 2 is day 1 after Jan 1 implant; blanked c0.dat is Jan 2.
    assert "LL_mean" in daily.columns
    assert {"Fac_0", "Fac_1", "Fac_2", "Tx_Current_Dose", "Dx_Current_LE"} <= set(daily.columns)
    # CoVR = sqrt(var)/mean, nanmax over channels (all equal here).
    kept_means = np.linspace(4.0, 8.0, 8)[1:]
    kept_vars = np.linspace(1.0, 4.0, 8)[1:]
    expected_covr = np.sqrt(kept_vars) / kept_means
    observed = daily.dropna(subset=["LL_mean"])["LL_mean"].to_numpy()
    np.testing.assert_allclose(observed, expected_covr, rtol=1e-10)
    # Hourly RX is summed even on days whose clip was blanked.
    assert daily.loc[pd.Timedelta(days=1), "Tx_Current_Dose"] == 3.0


def test_poisson_r2_and_named_coefficients(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    _write_reference_csv(tmp_path)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    _plant_patient(tmp_path, n_days=12, include_blank=False)

    daily = glm_poisson.combine_temporal_features(PATIENT_ID)
    work = daily.copy()
    work["Tx_WCE_Dose"] = glm_poisson.weighted_cumulative_dose(
        np.asarray(work["Tx_Current_Dose"], dtype=float), 0
    )
    complete = glm_poisson._complete_design(work)
    complete = complete.copy()
    complete["time"] = complete.index.days
    complete = complete.reset_index(drop=True)
    scored = glm_poisson._zscore_predictors(complete)
    fitted = glm_poisson.fit_counts(scored)

    formula = "Tx_WCE_Dose ~ 1 + LL_mean+Fac_0+Fac_1+Fac_2"
    model = smf.glm(formula=formula, data=scored, family=sm.families.Poisson()).fit()
    null = smf.glm("Tx_WCE_Dose ~ 1", data=scored, family=sm.families.Poisson()).fit()
    expected_r2 = 1.0 - model.deviance / null.deviance
    assert fitted["converged"] is True
    assert fitted["r2"] == pytest.approx(expected_r2)
    assert fitted["beta_LL_CoVR"] == pytest.approx(float(model.params["LL_mean"]))
    assert fitted["beta_Fac_0"] == pytest.approx(float(model.params["Fac_0"]))
    assert fitted["beta_Fac_1"] == pytest.approx(float(model.params["Fac_1"]))
    assert fitted["beta_Fac_2"] == pytest.approx(float(model.params["Fac_2"]))
    assert set(fitted).issuperset({"beta_LL_CoVR", "beta_Fac_0", "beta_Fac_1", "beta_Fac_2"})


def test_joint_row_permutation_preserves_covariance_and_seed(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    _write_reference_csv(tmp_path)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    _plant_patient(tmp_path, n_days=12, include_blank=False)

    daily = glm_poisson.combine_temporal_features(PATIENT_ID)
    first = glm_poisson.fit_therapy_windows(daily, PATIENT_ID, seed=9, n_permutations=4)
    second = glm_poisson.fit_therapy_windows(daily, PATIENT_ID, seed=9, n_permutations=4)
    pd.testing.assert_frame_equal(first, second)

    scored = glm_poisson._zscore_predictors(
        glm_poisson._complete_design(
            daily.assign(
                Tx_WCE_Dose=glm_poisson.weighted_cumulative_dose(
                    np.asarray(daily["Tx_Current_Dose"], dtype=float), 0
                )
            )
        )
    )
    rng = np.random.default_rng(3)
    shuffled = glm_poisson._permute_predictors(scored, rng)
    orig = scored[list(glm_poisson.PREDICTORS)]
    perm = shuffled[list(glm_poisson.PREDICTORS)]
    assert not np.array_equal(orig.to_numpy(), perm.to_numpy())
    np.testing.assert_array_equal(
        shuffled["Tx_WCE_Dose"].to_numpy(), scored["Tx_WCE_Dose"].to_numpy()
    )
    np.testing.assert_allclose(
        np.corrcoef(orig.to_numpy().T),
        np.corrcoef(perm.to_numpy().T),
        atol=1e-12,
    )


def test_run_patient_writes_101_rows_and_fractional_wce(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    _write_reference_csv(tmp_path)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    _plant_patient(tmp_path, n_days=12, include_blank=False)

    result = glm_poisson.run_poisson_glm_patient(PATIENT_ID, overwrite=True, seed=4)
    models = pd.read_pickle(result.glm_output)
    counts = models.groupby("cumulative_days").size()
    assert (counts == 101).all()
    assert result.n_model_rows == 101 * len(glm_poisson.CUMUL_DAYS)
    true_rows = models[~models["is_permuted"]]
    assert (true_rows["permutation_index"] == 0).all()
    assert set(true_rows.columns) >= {
        "patient_id",
        "beta_LL_CoVR",
        "beta_Fac_0",
        "beta_Fac_1",
        "beta_Fac_2",
        "r2",
        "seed",
    }
    assert true_rows["converged"].astype(bool).all()
    for col in (
        "r2",
        "beta_LL_CoVR",
        "beta_Fac_0",
        "beta_Fac_1",
        "beta_Fac_2",
        "deviance_model",
        "deviance_null",
    ):
        assert np.isfinite(true_rows[col]).all(), col

    daily = pd.read_pickle(result.daily_output)
    work = daily.copy()
    work["Tx_WCE_Dose"] = glm_poisson.weighted_cumulative_dose(
        np.asarray(work["Tx_Current_Dose"], dtype=float), 7
    )
    assert np.issubdtype(work["Tx_WCE_Dose"].dtype, np.floating)
    assert np.any(work["Tx_WCE_Dose"] % 1 != 0)


def test_skip_zero_therapy_dose(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    _write_reference_csv(tmp_path)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    _plant_patient(tmp_path, n_days=12, include_blank=False, zero_rx=True)
    result = glm_poisson.run_poisson_glm_patient(PATIENT_ID, overwrite=True, seed=1)
    assert result.skipped_reason == "zero_therapy_dose"
    assert pd.read_pickle(result.glm_output).empty


def test_constant_predictors_fail(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    _write_reference_csv(tmp_path)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    _plant_patient(tmp_path, n_days=12, include_blank=False, constant_fac=True)
    with pytest.raises(glm_poisson.GLMPoissonError, match="constant"):
        glm_poisson.run_poisson_glm_patient(PATIENT_ID, overwrite=True, seed=1)


def test_too_few_complete_days_fail(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    _write_reference_csv(tmp_path)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    _plant_patient(tmp_path, n_days=4, include_blank=False)
    with pytest.raises(glm_poisson.GLMPoissonError, match="complete days"):
        glm_poisson.run_poisson_glm_patient(PATIENT_ID, overwrite=True, seed=1)


def test_wrong_rank_fails(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    _write_reference_csv(tmp_path)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    _plant_patient(tmp_path, n_days=12, rank=2)
    with pytest.raises(glm_poisson.GLMPoissonError, match="rank"):
        glm_poisson.run_poisson_glm_patient(PATIENT_ID, overwrite=True, seed=1)


def test_zero_null_deviance_fails():
    frame = pd.DataFrame(
        {
            "LL_mean": np.linspace(0, 1, 8),
            "Fac_0": np.linspace(1, 2, 8),
            "Fac_1": np.linspace(2, 1, 8),
            "Fac_2": np.linspace(0.5, 1.5, 8),
            "Tx_WCE_Dose": np.zeros(8),
        }
    )
    with pytest.raises(glm_poisson.GLMPoissonError, match="deviance"):
        glm_poisson.fit_counts(frame)


def test_cli_and_cohort_concat(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    _write_reference_csv(tmp_path)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    _plant_patient(tmp_path, n_days=12, include_blank=False)
    script = _load_script("012_fit_poisson_glm.py")
    monkeypatch.setattr(script, "is_thalamic_patient", lambda _pid: True)

    def _run(patient_id, overwrite=False, seed=None, ll_dur=0.04):
        return glm_poisson.run_poisson_glm_patient(
            patient_id,
            overwrite=overwrite,
            seed=seed,
            ll_dur=ll_dur,
            n_permutations=2,
        )

    monkeypatch.setattr(script, "run_poisson_glm_patient", _run)
    monkeypatch.setattr(script, "concat_cohort_results", glm_poisson.concat_cohort_results)
    result = script.process_patient(PATIENT_ID, overwrite=True, seed=2)
    assert result.n_model_rows == 3 * len(glm_poisson.CUMUL_DAYS)
    cohort = glm_poisson.concat_cohort_results([PATIENT_ID])
    assert cohort.is_file()
    assert len(pd.read_pickle(cohort)) == result.n_model_rows


def test_clip_failed_in_step2_with_old_features_is_excluded(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    _write_reference_csv(tmp_path)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    _plant_patient(tmp_path, n_days=8, include_blank=False)
    _write_stim(tmp_path, [], failed=["c1.dat"])

    daily = glm_poisson.combine_temporal_features(PATIENT_ID)

    kept = [i for i in range(8) if i != 1]
    expected_covr = np.sqrt(np.linspace(1.0, 4.0, 8)[kept]) / np.linspace(4.0, 8.0, 8)[kept]
    observed = daily.dropna(subset=["LL_mean"])["LL_mean"].to_numpy()
    np.testing.assert_allclose(observed, expected_covr, rtol=1e-10)


def test_missing_stim_sidecar_raises_glm_error(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    _write_reference_csv(tmp_path)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    _plant_patient(tmp_path, n_days=8, include_blank=True)
    (tmp_path / PATIENT_ID / "rns_net_reorg" / "stim_detect" / f"Stim_Detect.Meta.{PATIENT_ID}.json").unlink()

    with pytest.raises(glm_poisson.GLMPoissonError, match="Stim-detect.*run Step 2 first"):
        glm_poisson.combine_temporal_features(PATIENT_ID)


def _full_rank_daily(n_days=20):
    index = pd.timedelta_range(start=0, periods=n_days, freq="D", name="time_since_implant")
    t = np.arange(n_days, dtype=float)
    return pd.DataFrame(
        {
            "LL_mean": 0.2 + t / 20.0,
            "Fac_0": np.sin(t / 3.0) + 1.5,
            "Fac_1": np.cos(t / 3.0) + 1.5,
            "Fac_2": (t % 5.0) + 1.0,
            "Tx_Current_Dose": 5.0 + t,
            "Dx_Current_LE": np.zeros(n_days),
        },
        index=index,
    )


def test_collinear_predictors_fail():
    daily = _full_rank_daily(n_days=16)
    daily["Fac_1"] = 2.0 * daily["Fac_0"] + 0.5
    with pytest.raises(glm_poisson.GLMPoissonError, match="collinear"):
        glm_poisson.fit_therapy_windows(daily, PATIENT_ID, seed=1, n_permutations=2)


def test_one_bad_window_keeps_other_windows():
    daily = _full_rank_daily(n_days=20)
    odd = np.arange(20) % 2 == 1
    daily.loc[odd, list(glm_poisson.PREDICTORS)] = np.nan
    daily["Tx_Current_Dose"] = np.where(odd, 5.0 + np.arange(20, dtype=float), 0.0)

    models = glm_poisson.fit_therapy_windows(daily, PATIENT_ID, seed=1, n_permutations=4)

    counts = models.groupby("cumulative_days").size()
    assert list(counts.index) == list(glm_poisson.CUMUL_DAYS)
    assert (counts == 5).all()

    true_rows = models[~models["is_permuted"]].set_index("cumulative_days")
    assert np.isnan(true_rows.loc[0, "r2"])
    assert not bool(true_rows.loc[0, "converged"])
    assert "deviance" in str(true_rows.loc[0, "failure_reason"]).lower()

    other_true = true_rows.drop(index=0)
    assert np.isfinite(other_true["r2"]).all()
    assert (other_true["failure_reason"] == "").all()


def test_true_fit_value_error_leaves_blank_row_and_warns_on_fresh_and_reuse(
    monkeypatch, tmp_path
):
    _patch_dirs(monkeypatch, tmp_path)
    _write_reference_csv(tmp_path)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    _plant_patient(tmp_path, n_days=12, include_blank=False)

    real_fit_counts = glm_poisson.fit_counts
    calls = {"n": 0}

    def _fail_first(frame):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("NaN, inf or invalid value detected in weights")
        return real_fit_counts(frame)

    monkeypatch.setattr(glm_poisson, "fit_counts", _fail_first)
    result = glm_poisson.run_poisson_glm_patient(
        PATIENT_ID, overwrite=True, seed=1, n_permutations=2
    )
    models = pd.read_pickle(result.glm_output)
    bad = models[(models["cumulative_days"] == 0) & (~models["is_permuted"])].iloc[0]
    assert np.isnan(bad["r2"])
    assert "invalid value detected in weights" in bad["failure_reason"]

    rest = models.drop(index=bad.name)
    assert np.isfinite(rest["r2"]).all()
    assert (rest["failure_reason"] == "").all()

    assert len(result.warnings) == 1
    assert "0" in result.warnings[0]
    assert "invalid value detected in weights" in result.warnings[0]

    reused = glm_poisson.run_poisson_glm_patient(
        PATIENT_ID, overwrite=False, seed=1, n_permutations=2
    )
    assert reused.written is False
    assert reused.warnings == result.warnings


def _reused_warnings(models):
    daily_path = glm_poisson.daily_ntf_clinical_path(PATIENT_ID)
    daily_path.parent.mkdir(parents=True, exist_ok=True)
    _full_rank_daily().to_pickle(daily_path)
    models.to_pickle(glm_poisson.poisson_therapy_glm_path(PATIENT_ID))
    return glm_poisson.run_poisson_glm_patient(PATIENT_ID).warnings


def test_reused_files_warn_once_per_blank_true_window(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)

    # Zero-therapy-dose patients have an empty saved table.
    assert _reused_warnings(pd.DataFrame()) == []

    # A file saved before the failure_reason column existed.
    old_file = pd.DataFrame(
        {
            "cumulative_days": [0, 90, 360, 90],
            "is_permuted": [False, False, False, True],
            "r2": [0.1, np.nan, np.nan, np.nan],
        }
    )
    assert _reused_warnings(old_file) == [
        "Window 90d true fit failed",
        "Window 360d true fit failed",
    ]


def test_all_true_fits_fail_raises_glm_error(monkeypatch):
    daily = _full_rank_daily(n_days=16)

    def _fail(_frame):
        raise ValueError("weights exploded")

    monkeypatch.setattr(glm_poisson, "fit_counts", _fail)
    with pytest.raises(glm_poisson.GLMPoissonError, match="weights exploded"):
        glm_poisson.fit_therapy_windows(daily, PATIENT_ID, seed=1, n_permutations=1)


def test_unexpected_error_in_fit_counts_propagates(monkeypatch):
    daily = _full_rank_daily(n_days=16)

    def _boom(_frame):
        raise RuntimeError("unexpected programming bug")

    monkeypatch.setattr(glm_poisson, "fit_counts", _boom)
    with pytest.raises(RuntimeError, match="unexpected programming bug"):
        glm_poisson.fit_therapy_windows(daily, PATIENT_ID, seed=1, n_permutations=1)


def test_cli_prints_blank_window_warnings(monkeypatch, tmp_path, capsys):
    script = _load_script("012_fit_poisson_glm.py")
    monkeypatch.setattr(script, "is_thalamic_patient", lambda _pid: True)
    monkeypatch.setattr(
        script,
        "run_poisson_glm_patient",
        lambda *_args, **_kwargs: glm_poisson.GLMPoissonResult(
            patient_id=PATIENT_ID,
            daily_output=tmp_path / "daily.pkl",
            glm_output=tmp_path / "glm.pkl",
            n_days=20,
            n_model_rows=60,
            skipped_reason=None,
            written=True,
            seed=1,
            warnings=["Window 0d true fit failed: Null Poisson deviance is zero or non-finite"],
        ),
    )
    script.process_patient(PATIENT_ID, overwrite=True, seed=1)
    out = capsys.readouterr().out
    assert "Window 0d true fit failed: Null Poisson deviance is zero or non-finite" in out
