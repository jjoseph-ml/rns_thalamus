from support_reference import point_reference_at
from support_stim import write_step2_outputs
import importlib.util
import json
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats as sp_stats

from rns_net_reorg.connectivity import plv
from rns_net_reorg.connectivity.aggregate import BANDS
from rns_net_reorg.modeling import prediction_horizon as ph
from rns_net_reorg.preproc import line_length


WORKSPACE = Path(__file__).resolve().parents[2]
CHANNELS = np.array(["A", "B", "C", "D"])
FREQS = np.logspace(np.log10(96), np.log10(3), 25)
PAIRS = plv.pair_labels(CHANNELS).astype(str)


def _load_script(name):
    path = WORKSPACE / "scripts" / name
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _patch_dirs(monkeypatch, tmp_path):
    monkeypatch.setattr(ph, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(ph, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(line_length, "PATIENTS_DIR", tmp_path)


def _write_reference_csv(tmp_path, rows):
    path = tmp_path / "NP_Reference.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _write_stim(tmp_path, patient_id, filenames, failed=()):
    write_step2_outputs(tmp_path, patient_id, filenames, failed=failed)


def _plv_signal_from_trends(n_clips, theta, alpha, beta, gamma):
    signal = np.full((n_clips, 25, 6), 0.2, dtype=float)
    for i, freq in enumerate(FREQS):
        if 4 <= freq < 8:
            values = theta
        elif 8 <= freq < 15:
            values = alpha
        elif 15 <= freq < 30:
            values = beta
        elif 30 <= freq < 100:
            values = gamma
        else:
            continue
        signal[:, i, 0] = values
        signal[:, i, 5] = values
    return signal


def _write_plv_npz(tmp_path, patient_id, timestamps, filenames, signal):
    conn = tmp_path / patient_id / "rns_net_reorg" / "connectivity"
    conn.mkdir(parents=True, exist_ok=True)
    n = len(filenames)
    np.savez(
        conn / f"PLV.Pre_Trigger.{patient_id}.npz",
        signal=np.asarray(signal, dtype=float),
        freqs=FREQS.copy(),
        clip_filename=np.asarray(filenames).astype(str),
        clip_timestamp=np.asarray(timestamps).astype(str),
        channel_label=np.tile(CHANNELS, (n, 1)).astype(str),
        pair_label=np.tile(PAIRS, (n, 1)).astype(str),
    )


def _write_ll_npz(tmp_path, patient_id, timestamps, filenames, means, variances):
    ll_dir = tmp_path / patient_id / "rns_net_reorg" / "linelength"
    ll_dir.mkdir(parents=True, exist_ok=True)
    n = len(filenames)
    signal = np.zeros((n, 4, 4), dtype=float)
    signal[:, 0, :] = np.asarray(means, dtype=float)[:, None]
    signal[:, 1, :] = np.asarray(variances, dtype=float)[:, None]
    np.savez(
        ll_dir / f"LL_FEAT.Pre_Trigger.{patient_id}.npz",
        signal=signal,
        clip_timestamp=np.asarray(timestamps).astype(str),
        clip_filename=np.asarray(filenames).astype(str),
        feature_name=np.array(["ll_mean", "ll_variance", "spike_rate_z1", "spike_rate_z4"]),
    )


def _plant_horizon_patient(
    tmp_path,
    patient_id,
    n_days=400,
    implant="2020-01-01",
    blank=(),
    theta0=0.2,
    theta_slope=0.0003,
    alpha0=0.25,
    alpha_slope=0.0002,
    beta0=0.3,
    beta_slope=-0.0001,
    gamma0=0.35,
    gamma_slope=0.00015,
    ll_mean0=4.0,
    ll_mean_delta=0.01,
):
    implant_day = pd.Timestamp(implant)
    filenames = [f"{patient_id}_c{i}.dat" for i in range(n_days)]
    timestamps = [
        (implant_day + pd.Timedelta(days=i + 1, hours=12)).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n_days)
    ]
    days = np.arange(n_days, dtype=float)
    theta = np.clip(theta0 + theta_slope * days, 0.01, 0.99)
    alpha = np.clip(alpha0 + alpha_slope * days, 0.01, 0.99)
    beta = np.clip(beta0 + beta_slope * days, 0.01, 0.99)
    gamma = np.clip(gamma0 + gamma_slope * days, 0.01, 0.99)
    signal = _plv_signal_from_trends(n_days, theta, alpha, beta, gamma)
    means = ll_mean0 + ll_mean_delta * days
    variances = np.full(n_days, 1.0)
    _write_plv_npz(tmp_path, patient_id, timestamps, filenames, signal)
    _write_ll_npz(tmp_path, patient_id, timestamps, filenames, means, variances)
    _write_stim(tmp_path, patient_id, list(blank))
    return filenames, timestamps


def test_bands_and_intra_pair_semantics():
    assert list(BANDS) == [
        "Theta (4-8Hz)",
        "Alpha (8-15Hz)",
        "Beta (15-30Hz)",
        "Gamma (30-100Hz)",
        "LowG (30-70Hz)",
        "HighG (70-100Hz)",
        "Broadband (4-100Hz)",
    ]
    assert PAIRS[0] == "A.B"
    assert PAIRS[5] == "C.D"
    signal = np.zeros((2, 25, 6))
    signal[:, :, 0] = 0.4
    signal[:, :, 5] = 0.6
    signal[:, :, 1:5] = 0.9
    frame = ph.plv_intra_band_frame(signal, FREQS)
    for column in ph.PLV_BAND_COLUMNS:
        np.testing.assert_allclose(frame[column], [0.5, 0.5])


def test_arctanh_domain_cases():
    frame = pd.DataFrame(
        {
            "Theta (4-8Hz)": [0.0, 0.5, 1.0 - 1e-13],
            "LL_mean": [3.0, 4.0, 5.0],
        }
    )
    transformed, near_one = ph.apply_arctanh_plv(frame, ["Theta (4-8Hz)"])
    assert transformed["Theta (4-8Hz)"].iloc[0] == pytest.approx(0.0)
    assert transformed["LL_mean"].tolist() == [3.0, 4.0, 5.0]
    assert near_one == 1
    with pytest.raises(ph.PredictionHorizonError, match="exact 1"):
        ph.apply_arctanh_plv(pd.DataFrame({"Theta (4-8Hz)": [1.0]}), ["Theta (4-8Hz)"])
    with pytest.raises(ph.PredictionHorizonError, match="outside"):
        ph.apply_arctanh_plv(pd.DataFrame({"Theta (4-8Hz)": [-0.1]}), ["Theta (4-8Hz)"])
    with pytest.raises(ph.PredictionHorizonError, match="outside"):
        ph.apply_arctanh_plv(pd.DataFrame({"Theta (4-8Hz)": [1.2]}), ["Theta (4-8Hz)"])
    with pytest.raises(ph.PredictionHorizonError, match="Inf"):
        ph.apply_arctanh_plv(pd.DataFrame({"Theta (4-8Hz)": [np.inf]}), ["Theta (4-8Hz)"])


def test_ll_mean_covr_gates():
    good = np.zeros((2, 2, 4))
    good[0, 0, :] = [4.0, 2.0, 5.0, 10.0]
    good[0, 1, :] = [1.0, 4.0, 9.0, 16.0]
    good[1, 0, :] = [2.0, 4.0, 8.0, 1.0]
    good[1, 1, :] = [1.0, 1.0, 4.0, 9.0]
    # Per-channel CoVR = sqrt(var) / mean:
    # clip 0 -> [0.25, 1.0, 0.6, 0.4] -> max 1.0; clip 1 -> [0.5, 0.25, 0.25, 3.0] -> max 3.0
    np.testing.assert_allclose(ph.ll_mean_from_signal(good), [1.0, 3.0])
    bad_mean = good.copy()
    bad_mean[0, 0, :] = 0.0
    with pytest.raises(ph.PredictionHorizonError, match="means"):
        ph.ll_mean_from_signal(bad_mean)
    bad_var = good.copy()
    bad_var[0, 1, :] = -1.0
    with pytest.raises(ph.PredictionHorizonError, match="variances"):
        ph.ll_mean_from_signal(bad_var)
    nan_clip = good.copy()
    nan_clip[0, :, :] = np.nan
    with pytest.raises(ph.PredictionHorizonError, match="finite channel"):
        ph.ll_mean_from_signal(nan_clip)


def test_outcome_transform_matches_e003():
    assert ph.outcome_fraction(83) == pytest.approx(0.0)
    assert ph.outcome_fraction(0) == pytest.approx(0.0)
    assert ph.outcome_fraction(-16) == pytest.approx(0.16)
    assert ph.outcome_fraction(-150) == pytest.approx(1.0)
    assert ph.outcome_fraction(17043) == pytest.approx(0.0)
    assert np.isnan(ph.outcome_fraction(np.inf))


def test_outcome_audit_independent_missingness_and_clipping():
    labels = pd.DataFrame(
        {
            "Patient ID": ["1", "2", "3"],
            "Date_First_Implant": ["2020-01-01"] * 3,
            "Localization": ["Thalamic"] * 3,
            "Responder_Type": ["SR", "PR", "SR"],
            "PctChangeInSeizureRate_6mo": [-100, np.nan, 0],
            "PctChangeInSeizureRate_12mo": [500, -150, np.inf],
            "PctChangeInSeizureRate_18mo": [np.nan, -50, -25],
            "Baseline_Sz_Per_Month": [0.0, 10.0, 10.0],
            "Current_Sz_Per_Month": [1.0, 2.0, 9.0],
        }
    )
    frame, warnings, _prov = ph.audit_cohort_labels(labels, ["1", "2", "3"], allow_non_thalamic=True)
    assert set(frame["Patient_ID"]) == {"1", "2", "3"}
    assert set(frame["Model_Group"]) == {ph.MODEL_GROUP_ALL}
    assert len(frame) == 9
    assert len(warnings) == 3
    assert not any("Baseline" in warning for warning in warnings)
    h12 = frame[frame["Outcome_Month"] == 12].set_index("Patient_ID")
    assert h12.loc["1", "Outcome_Fraction"] == 0
    assert h12.loc["2", "Outcome_Fraction"] == 1
    assert h12.loc["1", "Worsening_Collapsed"]
    assert h12.loc["2", "Outcome_Clipped"]
    assert np.isnan(h12.loc["3", "Outcome_Fraction"])
    with pytest.raises(ph.PredictionHorizonError, match="missing columns"):
        ph.audit_cohort_labels(labels.drop(columns="PctChangeInSeizureRate_6mo"), ["1"], True)
    with pytest.raises(ph.PredictionHorizonError, match="Duplicate"):
        ph.audit_cohort_labels(pd.concat([labels, labels.iloc[:1]]), ["1"], True)


def test_leftover_n_vs_mt_does_not_split_models():
    labels_no_col = pd.DataFrame(
        {
            "Patient ID": ["1"],
            "Date_First_Implant": ["2020-01-01"],
            "PctChangeInSeizureRate_6mo": [-50.0],
            "PctChangeInSeizureRate_12mo": [-60.0],
            "PctChangeInSeizureRate_18mo": [-70.0],
        }
    )
    frame_no_col, _warnings, prov_no_col = ph.audit_cohort_labels(
        labels_no_col, ["1"], allow_non_thalamic=True
    )
    assert list(frame_no_col["Patient_ID"]) == ["1"] * 3
    assert list(frame_no_col["Model_Group"]) == [ph.MODEL_GROUP_ALL] * 3
    assert prov_no_col["stratification"] == "pooled_cohort"

    labels = pd.DataFrame(
        {
            "Patient ID": ["1", "2"],
            "Date_First_Implant": ["2020-01-01"] * 2,
            "N_Vs_MT": ["N", "M"],
            "PctChangeInSeizureRate_6mo": [-50.0, -80.0],
            "PctChangeInSeizureRate_12mo": [-60.0, -80.0],
            "PctChangeInSeizureRate_18mo": [-70.0, -80.0],
        }
    )
    frame, _warnings, provenance = ph.audit_cohort_labels(
        labels, ["1", "2"], allow_non_thalamic=True
    )
    assert set(frame["Patient_ID"]) == {"1", "2"}
    assert set(frame["Model_Group"]) == {ph.MODEL_GROUP_ALL}
    assert provenance["model_groups"] == ["All"]


def test_daily_frame_timezone_day_zero_and_preimplant():
    implant = date(2020, 1, 1)
    frame = pd.DataFrame(
        {
            "clip_timestamp": [
                "2019-12-31 12:00:00",
                pd.Timestamp("2020-01-02 12:00:00"),
                pd.Timestamp("2020-01-02 18:00:00+00:00"),
                pd.Timestamp("2020-01-03 12:00:00", tz="UTC"),
            ],
            "Theta (4-8Hz)": [9.0, 0.2, 0.4, 0.6],
            "Alpha (8-15Hz)": [0.1, 0.1, 0.1, 0.1],
            "Beta (15-30Hz)": [0.1, 0.1, 0.1, 0.1],
            "Gamma (30-100Hz)": [0.1, 0.1, 0.1, 0.1],
            "LowG (30-70Hz)": [0.1, 0.1, 0.1, 0.1],
            "HighG (70-100Hz)": [0.1, 0.1, 0.1, 0.1],
            "Broadband (4-100Hz)": [0.1, 0.1, 0.1, 0.1],
            "LL_mean": [1.0, 2.0, 4.0, 5.0],
        }
    )
    daily = ph.build_daily_frame(frame, implant)
    assert daily.index[0] == pd.Timedelta(0)
    assert np.isnan(daily.iloc[0]["LL_mean"])
    assert daily.loc[pd.Timedelta(days=1), "Theta (4-8Hz)"] == pytest.approx(0.3)
    assert daily.loc[pd.Timedelta(days=1), "LL_mean"] == pytest.approx(3.0)
    assert 9.0 not in daily["Theta (4-8Hz)"].dropna().to_numpy()


def test_horizon_gates_month_window_and_independent_missingness():
    idx = pd.timedelta_range(0, periods=120, freq="D")
    daily = pd.DataFrame(index=idx)
    for column in ph.DAILY_FEATURE_COLUMNS:
        daily[column] = np.linspace(0.1, 1.0, len(idx))
    daily.loc[pd.Timedelta(days=10):pd.Timedelta(days=20), "Theta (4-8Hz)"] = np.nan
    daily.loc[:, "Alpha (8-15Hz)"] = 0.4
    slopes = ph.compute_horizon_slopes(daily, "1", "SR", 50.0)
    assert len(slopes) == 16
    slopes_with_early = ph.compute_horizon_slopes(
        daily, "1", "SR", 50.0, months=range(0, 19)
    )
    early = slopes_with_early[slopes_with_early["Months_Elapsed"] < 3]
    assert len(early) == 3
    assert early["Theta_Slope"].isna().all()
    assert (early["Theta_Status"] == "month_lt_3").all()
    month3 = slopes[slopes["Months_Elapsed"] == 3].iloc[0]
    assert month3["Theta_N_Days"] == 79
    assert month3["LL_mean_N_Days"] == 90
    assert month3["Alpha_Status"] == "zero_feature_variance"
    assert month3["Theta_Status"] == "ok"
    sparse = daily.copy()
    sparse.iloc[:, :] = np.nan
    sparse.iloc[[0, 2, 4], :] = 0.2
    sparse_slopes = ph.compute_horizon_slopes(sparse, "1", "SR", 50.0)
    assert sparse_slopes.loc[sparse_slopes["Months_Elapsed"] == 3, "LL_mean_Status"].iloc[0] == "insufficient_obs"
    short = daily.iloc[:20].copy()
    short_slopes = ph.compute_horizon_slopes(short, "1", "SR", 50.0)
    assert short_slopes.loc[short_slopes["Months_Elapsed"] == 3, "LL_mean_Status"].iloc[0] == "insufficient_span"


def test_month3_uses_days_0_90():
    idx = pd.timedelta_range(0, periods=120, freq="D")
    daily = pd.DataFrame(index=idx)
    for column in ph.DAILY_FEATURE_COLUMNS:
        daily[column] = 0.2
    # Make a varying series in [0, 90) so slope is defined, and a huge outlier at day 90.
    daily.loc[:, "LL_mean"] = np.linspace(1.0, 2.0, len(idx))
    daily.loc[pd.Timedelta(days=90), "LL_mean"] = 1000.0
    with_outlier_window = daily.loc[daily.index / pd.Timedelta(days=1) < 90, "LL_mean"]
    expected = ph.compute_feature_slope(
        (with_outlier_window.index / pd.Timedelta(days=1)).to_numpy(),
        with_outlier_window.to_numpy(),
    )["slope"]
    slopes = ph.compute_horizon_slopes(daily, "1", "SR", 40.0)
    assert slopes.loc[slopes["Months_Elapsed"] == 3, "LL_mean_Slope"].iloc[0] == pytest.approx(expected)


def test_golden_e003_slope_and_glm_parity():
    time = np.arange(40, dtype=float)
    values = np.linspace(0.1, 0.8, 40)
    expected = sp_stats.linregress(time, sp_stats.zscore(values))[0]
    computed = ph.compute_feature_slope(time, values)
    assert computed["slope"] == pytest.approx(expected)
    frame = pd.DataFrame(
        {
            "Patient_ID": [f"p{i}" for i in range(8)],
            "Outcome_Fraction": np.linspace(0.1, 0.8, 8),
            "LL_mean_Slope": np.linspace(-0.02, 0.03, 8),
        }
    )
    fitted = ph.fit_binomial_glm(frame, ["LL_mean_Slope"])
    model = smf.glm(
        "Outcome_Fraction ~ 0 + LL_mean_Slope",
        data=frame,
        family=sm.families.Binomial(),
    ).fit(disp=False)
    y = frame["Outcome_Fraction"].to_numpy(dtype=float)
    yhat = np.asarray(model.predict(frame), dtype=float)
    sse = float(np.sum((y - yhat) ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - sse / sst
    assert fitted["status"] == "fitted"
    assert "1 +" not in fitted["formula"] and "~ 0 +" in fitted["formula"]
    assert fitted["sse"] == pytest.approx(sse)
    assert fitted["sst"] == pytest.approx(sst)
    assert fitted["r2"] == pytest.approx(r2)
    assert fitted["coefficients"]["LL_mean_Slope"] == pytest.approx(float(model.params["LL_mean_Slope"]))
    # Negative R² is retained when predictions are worse than the mean.
    bad = ph.sse_r2(np.array([0.1, 0.2, 0.3]), np.array([0.9, 0.8, 0.7]))
    assert bad[0] == pytest.approx(1.16)
    assert bad[1] == pytest.approx(0.02)
    assert bad[2] == pytest.approx(-57.0)


def test_preflight_gates():
    rows = []
    for month in range(61):
        for i in range(5):
            rows.append(
                {
                    "Patient_ID": f"p{i}",
                    "Months_Elapsed": month,
                    "Model_Group": ph.MODEL_GROUP_ALL,
                    "Outcome_Fraction": 0.2 if i < 4 else 0.2,
                    "LL_mean_Slope": np.nan if i == 0 else 0.01 * i,
                    "Theta_Slope": 0.01,
                    "Alpha_Slope": 0.01,
                    "Beta_Slope": 0.01,
                    "Gamma_Slope": 0.01,
                }
            )
    features = pd.DataFrame(rows)
    table = ph.preflight_table(features)
    iea = table[(table["predictor_set"] == "IEA") & (table["Months_Elapsed"] == 12)].iloc[0]
    net = table[(table["predictor_set"] == "IEA_Network") & (table["Months_Elapsed"] == 12)].iloc[0]
    assert iea["status"] == "insufficient_nobs"
    assert net["status"] in {"insufficient_nobs", "rank_deficient", "constant_outcome"}

    const = features.copy()
    const["LL_mean_Slope"] = 0.02
    const["Outcome_Fraction"] = 0.4
    extra = []
    for i in range(6, 12):
        extra.append(
            {
                "Patient_ID": f"p{i}",
                "Months_Elapsed": 12,
                "Model_Group": ph.MODEL_GROUP_ALL,
                "Outcome_Fraction": 0.4,
                "LL_mean_Slope": 0.02,
                "Theta_Slope": 0.01,
                "Alpha_Slope": 0.01,
                "Beta_Slope": 0.01,
                "Gamma_Slope": 0.01,
            }
        )
    const = pd.concat([const, pd.DataFrame(extra)], ignore_index=True)
    const_table = ph.preflight_table(const)
    const_iea = const_table[
        (const_table["predictor_set"] == "IEA") & (const_table["Months_Elapsed"] == 12)
    ].iloc[0]
    assert const_iea["status"] == "constant_outcome"


def _network_cell(n=12, alpha_noise_sd=None):
    """Month-12 rows with varying outcomes; Alpha copies Theta, plus optional noise."""
    rng = np.random.default_rng(0)
    theta = rng.normal(0.0, 0.02, n)
    alpha = theta.copy() if alpha_noise_sd is None else theta + rng.normal(0.0, alpha_noise_sd, n)
    return pd.DataFrame(
        {
            "Patient_ID": [f"p{i}" for i in range(n)],
            "Months_Elapsed": 12,
            "Model_Group": ph.MODEL_GROUP_ALL,
            "Outcome_Fraction": np.linspace(0.1, 0.9, n),
            "LL_mean_Slope": rng.normal(0.0, 0.02, n),
            "Theta_Slope": theta,
            "Alpha_Slope": alpha,
            "Beta_Slope": rng.normal(0.0, 0.02, n),
            "Gamma_Slope": rng.normal(0.0, 0.02, n),
        }
    )


def _network_preflight(features):
    table = ph.preflight_table(features, months=(12,))
    return table[table["predictor_set"] == "IEA_Network"].iloc[0]


def test_preflight_rank_deficient_design():
    row = _network_preflight(_network_cell())
    assert row["status"] == "rank_deficient"
    assert row["design_rank"] == 3
    assert list(row["exclusion_reasons"]) == ["rank_deficient", "high_condition_number"]


def test_preflight_high_condition_number_design():
    row = _network_preflight(_network_cell(alpha_noise_sd=1e-12))
    assert row["status"] == "high_condition_number"
    assert list(row["exclusion_reasons"]) == ["high_condition_number"]
    assert row["design_rank"] == 4
    assert np.isfinite(row["condition_number"])
    assert row["condition_number"] > ph.COND_NUMBER_MAX

    control = _network_preflight(_network_cell(alpha_noise_sd=0.02))
    assert control["status"] == "eligible"


def test_feature_slope_gate_boundaries():
    def slope(n_days, span):
        days = np.linspace(0, span, n_days)
        return ph.compute_feature_slope(days, 0.1 + 0.01 * days)

    ok = slope(10, 30)
    assert ok["status"] == "ok" and np.isfinite(ok["slope"])
    for n_days, span, status in [(10, 29, "insufficient_span"), (9, 30, "insufficient_obs")]:
        result = slope(n_days, span)
        assert result["status"] == status
        assert np.isnan(result["slope"])


def test_zero_sst_and_zero_null_sd():
    frame = pd.DataFrame(
        {
            "Patient_ID": ["a", "b", "c", "d", "e", "f"],
            "Outcome_Fraction": [0.2] * 6,
            "LL_mean_Slope": np.linspace(-0.01, 0.01, 6),
        }
    )
    fitted = ph.fit_binomial_glm(frame, ["LL_mean_Slope"])
    assert fitted["status"] == "zero_sst"
    p = ph.two_sided_plus_one_p(1.0, np.array([1.0, 1.0, 1.0]))
    assert p == pytest.approx(1.0)
    coefs = pd.DataFrame(
        {
            "Model_Group": [ph.MODEL_GROUP_ALL],
            "predictor_set": ["IEA"],
            "Months_Elapsed": [12],
            "parameter": ["LL_mean_Slope"],
            "beta_true": [1.0],
        }
    )
    null = pd.DataFrame(
        {
            "Model_Group": [ph.MODEL_GROUP_ALL] * 3,
            "predictor_set": ["IEA"] * 3,
            "Months_Elapsed": [12] * 3,
            "parameter": ["LL_mean_Slope"] * 3,
            "beta": [1.0, 1.0, 1.0],
        }
    )
    inferred = ph._attach_coefficient_inference(coefs, null, 3)
    assert np.isnan(inferred.iloc[0]["z"])
    assert np.isnan(inferred.iloc[0]["p_two_sided_cell"])


def test_shared_permutations_preserve_multiset_and_seed(monkeypatch, tmp_path):
    features = pd.DataFrame(
        {
            "Patient_ID": ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"],
            "Months_Elapsed": [12, 13, 12, 13, 12, 13, 12, 13, 12, 13],
            "Model_Group": [ph.MODEL_GROUP_ALL] * 10,
            "Outcome_Fraction": [0.1, 0.1, 0.4, 0.4, 0.7, 0.7, 0.2, 0.2, 0.5, 0.5],
        }
    )
    first = ph.permute_stratum_outcomes(features, ph.MODEL_GROUP_ALL, 1, seed=9)
    second = ph.permute_stratum_outcomes(features, ph.MODEL_GROUP_ALL, 1, seed=9)
    shuffled_order = ph.permute_stratum_outcomes(
        features.iloc[::-1], ph.MODEL_GROUP_ALL, 1, seed=9
    )
    assert first == second == shuffled_order
    assert sorted(first.values()) == pytest.approx(sorted([0.1, 0.4, 0.7, 0.2, 0.5]))
    other = ph.permute_stratum_outcomes(features, ph.MODEL_GROUP_ALL, 2, seed=9)
    assert first != other
    p = ph.plus_one_p(0, 999)
    assert p == pytest.approx(1.0 / 1000.0)
    fwer = ph.plus_one_p(2, 9)
    assert fwer == pytest.approx(3.0 / 10.0)


def test_clip_alignment_stim_and_filename_timestamp_merge(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    patient_id = "1001"
    filenames, timestamps = _plant_horizon_patient(tmp_path, patient_id, n_days=12, blank=[])
    _write_stim(tmp_path, patient_id, [filenames[0]])
    daily, info = ph.build_patient_clip_features(patient_id, "2020-01-01", patients_dir=tmp_path)
    assert info["n_stim_plv_dropped"] == 1
    assert daily.index[0] == pd.Timedelta(0)

    plv_payload = ph.load_plv_pretrigger(patient_id, patients_dir=tmp_path)
    ll_payload = ph.load_ll_pretrigger(patient_id, patients_dir=tmp_path)
    plv_df = pd.DataFrame(
        {
            "clip_filename": plv_payload["clip_filename"],
            "clip_timestamp": plv_payload["clip_timestamp"],
            "Theta (4-8Hz)": 0.2,
        }
    )
    ll_df = pd.DataFrame(
        {
            "clip_filename": ["other.dat"] + list(ll_payload["clip_filename"][1:]),
            "clip_timestamp": ll_payload["clip_timestamp"],
            "LL_mean": 1.0,
        }
    )
    with pytest.raises(ph.PredictionHorizonError, match="different filenames"):
        ph.merge_plv_ll(plv_df, ll_df)


def test_missing_inputs_and_all_clips_excluded(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    patient_id = "1002"
    with pytest.raises(ph.PredictionHorizonError, match="Stim-detect"):
        ph.load_stim_filenames(patient_id, patients_dir=tmp_path)
    _plant_horizon_patient(tmp_path, patient_id, n_days=8)
    filenames = [f"{patient_id}_c{i}.dat" for i in range(8)]
    _write_stim(tmp_path, patient_id, filenames)
    with pytest.raises(ph.PredictionHorizonError, match="All clips excluded"):
        ph.build_patient_clip_features(patient_id, "2020-01-01", patients_dir=tmp_path)

    sidecar_patient = "1006"
    _write_stim(tmp_path, sidecar_patient, [])
    (
        tmp_path
        / sidecar_patient
        / "rns_net_reorg"
        / "stim_detect"
        / f"Stim_Detect.Meta.{sidecar_patient}.json"
    ).unlink()
    with pytest.raises(ph.PredictionHorizonError, match="Stim-detect.*run Step 2 first"):
        ph.load_stim_filenames(sidecar_patient, patients_dir=tmp_path)


def _write_mixed_plv_npz(tmp_path, patient_id, timestamps, filenames, channel_rows):
    n = len(filenames)
    signal = _plv_signal_from_trends(
        n, [0.2] * n, [0.2] * n, [0.2] * n, [0.2] * n
    )
    channels = np.asarray(channel_rows).astype(str)
    pairs = np.vstack([plv.pair_labels(row).astype(str) for row in channels])
    conn = tmp_path / patient_id / "rns_net_reorg" / "connectivity"
    conn.mkdir(parents=True, exist_ok=True)
    np.savez(
        conn / f"PLV.Pre_Trigger.{patient_id}.npz",
        signal=signal,
        freqs=FREQS.copy(),
        clip_filename=np.asarray(filenames).astype(str),
        clip_timestamp=np.asarray(timestamps).astype(str),
        channel_label=channels,
        pair_label=pairs,
    )


def test_duplicate_keys_and_mixed_montage_load(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    patient_id = "1003"
    timestamps = ["2020-01-02 12:00:00"] * 2
    filenames = ["a.dat", "a.dat"]
    signal = _plv_signal_from_trends(2, [0.2, 0.3], [0.2, 0.3], [0.2, 0.3], [0.2, 0.3])
    _write_plv_npz(tmp_path, patient_id, timestamps, filenames, signal)
    with pytest.raises(ph.PredictionHorizonError, match="Duplicate"):
        ph.load_plv_pretrigger(patient_id, patients_dir=tmp_path)

    timestamps = ["2020-01-02 12:00:00", "2020-01-03 12:00:00"]
    filenames = ["a.dat", "b.dat"]
    alt = np.array(["W", "X", "Y", "Z"])
    _write_mixed_plv_npz(
        tmp_path,
        patient_id,
        timestamps,
        filenames,
        [CHANNELS, alt],
    )
    loaded = ph.load_plv_pretrigger(patient_id, patients_dir=tmp_path)
    assert loaded["channel_label"].shape == (2, 4)
    kept, info = ph.keep_majority_montage(loaded, "2020-01-01")
    assert info["n_montages_in_window"] == 2
    assert info["n_montage_dropped_in_window"] == 1
    assert info["majority_channel_label"] == CHANNELS.tolist()
    assert kept["clip_filename"].tolist() == ["a.dat"]


def test_keep_majority_montage_ignores_preimplant_and_post_horizon(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    patient_id = "1004"
    alt = np.array(["W", "X", "Y", "Z"])
    implant = pd.Timestamp("2020-01-01")
    timestamps = [
        "2019-12-01 12:00:00",
        "2019-12-02 12:00:00",
        "2019-12-03 12:00:00",
        "2020-01-02 12:00:00",
        "2020-01-03 12:00:00",
        *(
            (implant + pd.Timedelta(days=600 + i)).strftime("%Y-%m-%d %H:%M:%S")
            for i in range(8)
        ),
    ]
    filenames = [f"{i}.dat" for i in range(len(timestamps))]
    channel_rows = [alt, alt, alt, CHANNELS, CHANNELS] + [alt] * 8
    _write_mixed_plv_npz(tmp_path, patient_id, timestamps, filenames, channel_rows)
    loaded = ph.load_plv_pretrigger(patient_id, patients_dir=tmp_path)
    kept, info = ph.keep_majority_montage(loaded, "2020-01-01")
    assert info["majority_channel_label"] == CHANNELS.tolist()
    assert info["majority_n_in_window"] == 2
    assert info["n_montage_dropped_in_window"] == 0
    assert info["montage_window_days"] == 540
    assert sorted(kept["clip_filename"].tolist()) == ["3.dat", "4.dat"]


def test_build_patient_clip_features_drops_minority_montage(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    patient_id = "1005"
    n = 12
    timestamps = [f"2020-01-{day:02d} 12:00:00" for day in range(2, 14)]
    filenames = [f"{patient_id}_c{i}.dat" for i in range(n)]
    alt = np.array(["W", "X", "Y", "Z"])
    channel_rows = [CHANNELS] * 10 + [alt, alt]
    _write_mixed_plv_npz(tmp_path, patient_id, timestamps, filenames, channel_rows)
    _write_ll_npz(
        tmp_path,
        patient_id,
        timestamps,
        filenames,
        means=np.full(n, 4.0),
        variances=np.full(n, 1.0),
    )
    _write_stim(tmp_path, patient_id, [])
    daily, info = ph.build_patient_clip_features(
        patient_id, "2020-01-01", patients_dir=tmp_path
    )
    assert info["n_montage_dropped_in_window"] == 2
    assert info["majority_channel_label"] == CHANNELS.tolist()
    assert info["montage_policy"] == ph.MONTAGE_POLICY
    assert len(daily.dropna(how="all")) >= 10


def _cohort_rows(n=16):
    rows = []
    for i in range(n):
        rows.append(
            {
                "Patient ID": str(2000 + i),
                "Date_First_Implant": "2020-01-01",
                "Localization": "Thalamic",
                "Responder_Type": "SR" if i % 2 == 0 else "PR",
                "PctChangeInSeizureRate_6mo": -10.0 - 4.0 * i,
                "PctChangeInSeizureRate_12mo": -10.0 - 5.0 * i,
                "PctChangeInSeizureRate_18mo": -20.0 - 4.0 * i,
            }
        )
    return rows


def _plant_cohort(tmp_path, n=16, n_days=400):
    rows = _cohort_rows(n=n)
    _write_reference_csv(tmp_path, rows)
    for i, row in enumerate(rows):
        pid = str(row["Patient ID"])
        _plant_horizon_patient(
            tmp_path,
            pid,
            n_days=n_days,
            theta_slope=0.0002 * (1 + (i % 5)),
            alpha_slope=-0.00015 * (1 + (i % 3)),
            beta_slope=0.0001 * (1 if i % 2 else -1) * (1 + i % 4),
            gamma_slope=0.00012 * ((i % 7) - 3),
            ll_mean_delta=0.003 + 0.002 * (i % 5),
        )
    return rows


def test_frozen_end_to_end_and_month12_artifacts(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    _plant_cohort(tmp_path, n=16, n_days=400)
    db = point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    assert ph.REFERENCE_DB == db
    result = ph.run_prediction_horizon_cohort(
        overwrite=True,
        allow_non_thalamic=True,
        seed=3,
        n_permutations=5,
        data_root=tmp_path,
        patients_dir=tmp_path,
    )
    assert result.written
    assert result.n_eligible_primary_cells >= 1
    assert (result.run_dir / ph.ARTIFACT_COMPLETE).is_file()
    assert not list(result.run_dir.parent.glob(".incomplete_*"))
    features = pd.read_pickle(result.run_dir / ph.ARTIFACT_FEATURES)
    assert features.groupby("Patient_ID").size().max() == 30
    bundle = pd.read_pickle(result.run_dir / ph.ARTIFACT_MODELS)
    assert bundle["schema_version"] == 4
    assert bundle["outcome_transform"] == ph.OUTCOME_TRANSFORM
    assert set(bundle["outcomes"]) == {6, 12, 18}
    for h, target in bundle["outcomes"].items():
        assert target["performance"]["Months_Elapsed"].between(3, h).all()
        assert target["performance"]["is_primary_horizon"].any() == (h == 12)
        assert target["seed"] != bundle["outcomes"][6 if h != 6 else 12]["seed"]
    models = bundle["outcomes"][12]
    performance = models["performance"]
    assert set(features["Model_Group"].unique()) == {ph.MODEL_GROUP_ALL}
    assert set(performance["Model_Group"].unique()) == {ph.MODEL_GROUP_ALL}
    month12 = performance[
        (performance["Months_Elapsed"] == 12) & (performance["status"] == "fitted")
    ]
    assert not month12.empty
    assert set(month12["predictor_set"]).issubset({"IEA", "IEA_Network"})
    assert len(month12) <= 2
    fig_dir = result.run_dir / ph.FIGURE_DIRNAME
    month12_svgs = list(fig_dir.glob("*Fitness*.12.Full.svg")) + list(
        fig_dir.glob("*Coefs*.12.Full.svg")
    )
    assert month12_svgs
    svg_text = month12_svgs[0].read_text(encoding="utf-8", errors="ignore")
    assert "12" in svg_text
    peak_svgs = [path for path in fig_dir.glob("*Fitness*") if ".12.Full.svg" not in path.name]
    if peak_svgs:
        peak_text = peak_svgs[0].read_text(encoding="utf-8", errors="ignore")
        assert "exploratory" in peak_text.lower()
    time_svg = next(fig_dir.glob("*TimePerformance*"))
    time_text = time_svg.read_text(encoding="utf-8", errors="ignore")
    assert "R2" in time_text or "R^2" in time_text
    failed = performance[performance["status"] != "fitted"]
    for _, row in failed.iterrows():
        unexpected = list(
            fig_dir.glob(
                f"LinRegCV.Outcome12.Fitness.{row['Model_Group']}.{row['predictor_set']}.{int(row['Months_Elapsed'])}.Full.svg"
            )
        )
        assert not unexpected
    null = models["null_performance"]
    fitted_cells = performance[performance["status"] == "fitted"]
    for _, row in fitted_cells.iterrows():
        count = len(
            null[
                (null["Model_Group"] == row["Model_Group"])
                & (null["predictor_set"] == row["predictor_set"])
                & (null["Months_Elapsed"] == row["Months_Elapsed"])
            ]
        )
        assert count == 5

    reused = ph.run_prediction_horizon_cohort(
        overwrite=False,
        allow_non_thalamic=True,
        seed=3,
        n_permutations=5,
        data_root=tmp_path,
        patients_dir=tmp_path,
    )
    assert reused.reused
    assert reused.run_dir == result.run_dir

    (result.run_dir / ph.ARTIFACT_COMPLETE).unlink()
    legacy_dir = result.run_dir.parent / f"v4_{result.content_hash[:16]}"
    result.run_dir.rename(legacy_dir)
    latest = json.loads(result.latest_path.read_text(encoding="utf-8"))
    latest["run_id"] = legacy_dir.name
    ph._atomic_write_json(result.latest_path, latest)
    legacy_reused = ph.run_prediction_horizon_cohort(
        overwrite=False,
        allow_non_thalamic=True,
        seed=3,
        n_permutations=5,
        data_root=tmp_path,
        patients_dir=tmp_path,
    )
    assert legacy_reused.reused
    assert legacy_reused.run_dir == legacy_dir


def test_resumability_hash_corrupt_and_interrupted(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    _plant_cohort(tmp_path, n=10, n_days=400)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    first = ph.run_prediction_horizon_cohort(
        overwrite=True,
        allow_non_thalamic=True,
        seed=1,
        n_permutations=3,
        data_root=tmp_path,
        patients_dir=tmp_path,
    )
    latest = json.loads(first.latest_path.read_text(encoding="utf-8"))
    incomplete = first.run_dir.parent / ".incomplete_simulated"
    incomplete.mkdir()
    (incomplete / "partial.txt").write_text("interrupted", encoding="utf-8")
    still = pd.read_pickle(first.run_dir / ph.ARTIFACT_MODELS)
    assert still["schema_version"] == 4
    assert json.loads(first.latest_path.read_text(encoding="utf-8")) == latest

    corrupt = first.run_dir / ph.ARTIFACT_MODELS
    corrupt.write_bytes(b"not-a-pickle")
    rebuilt = ph.run_prediction_horizon_cohort(
        overwrite=False,
        allow_non_thalamic=True,
        seed=1,
        n_permutations=3,
        data_root=tmp_path,
        patients_dir=tmp_path,
    )
    assert rebuilt.written
    pd.read_pickle(rebuilt.run_dir / ph.ARTIFACT_MODELS)

    labels = pd.read_csv(tmp_path / "NP_Reference.csv")
    labels.loc[0, "PctChangeInSeizureRate_12mo"] = -99.0
    labels.to_csv(tmp_path / "NP_Reference.csv", index=False)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    changed = ph.run_prediction_horizon_cohort(
        overwrite=False,
        allow_non_thalamic=True,
        seed=1,
        n_permutations=3,
        data_root=tmp_path,
        patients_dir=tmp_path,
    )
    assert changed.written
    assert changed.content_hash != first.content_hash


def test_overwrite_publish_failure_preserves_and_recovers_latest(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    _plant_cohort(tmp_path, n=10, n_days=400)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    first = ph.run_prediction_horizon_cohort(
        overwrite=True,
        allow_non_thalamic=True,
        seed=1,
        n_permutations=2,
        data_root=tmp_path,
        patients_dir=tmp_path,
    )
    previous_latest = first.latest_path.read_text(encoding="utf-8")
    previous_model_hash = ph.hash_file(first.run_dir / ph.ARTIFACT_MODELS)
    original_atomic_write = ph._atomic_write_json

    def fail_latest(path, payload, permission_retries=0):
        if Path(path) == first.latest_path:
            ph.validate_run_dir(first.run_dir)
            raise PermissionError("simulated OneDrive lock")
        return original_atomic_write(path, payload, permission_retries)

    monkeypatch.setattr(ph, "_atomic_write_json", fail_latest)
    with pytest.raises(ph.PredictionHorizonError, match="computation completed"):
        ph.run_prediction_horizon_cohort(
            overwrite=True,
            allow_non_thalamic=True,
            seed=1,
            n_permutations=2,
            data_root=tmp_path,
            patients_dir=tmp_path,
        )
    assert first.latest_path.read_text(encoding="utf-8") == previous_latest
    assert ph.hash_file(first.run_dir / ph.ARTIFACT_MODELS) == previous_model_hash
    completed = [
        path
        for path in first.run_dir.parent.glob("v4_*")
        if (path / ph.ARTIFACT_COMPLETE).is_file()
    ]
    assert len(completed) == 2
    pending = next(path for path in completed if path != first.run_dir)
    ph.validate_run_dir(first.run_dir)
    ph.validate_run_dir(pending)

    monkeypatch.setattr(ph, "_atomic_write_json", original_atomic_write)
    monkeypatch.setattr(
        ph,
        "fit_true_and_null_models",
        lambda *args, **kwargs: pytest.fail("completed execution should be republished"),
    )
    recovered = ph.run_prediction_horizon_cohort(
        overwrite=False,
        allow_non_thalamic=True,
        seed=1,
        n_permutations=2,
        data_root=tmp_path,
        patients_dir=tmp_path,
    )
    assert recovered.reused
    assert recovered.run_dir == pending
    latest = json.loads(recovered.latest_path.read_text(encoding="utf-8"))
    assert latest["run_id"] == pending.name
    assert "run_dir" not in latest  # an absolute path breaks when the data folder moves (ST8-04)


def test_atomic_write_json_retries_permission_error(monkeypatch, tmp_path):
    path = tmp_path / "LATEST.json"
    original_replace = ph.os.replace
    sources = []

    def flaky_replace(source, destination):
        sources.append(Path(source))
        if len(sources) < 3:
            raise PermissionError("simulated OneDrive lock")
        original_replace(source, destination)

    monkeypatch.setattr(ph.os, "replace", flaky_replace)
    monkeypatch.setattr(ph.time, "sleep", lambda _: None)
    ph._atomic_write_json(path, {"ok": True}, permission_retries=2)
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True}
    assert len(sources) == 3
    assert len({source.name for source in sources}) == 1
    assert not list(tmp_path.glob(".*.tmp"))


def test_atomic_write_json_exhausted_retry_preserves_previous(monkeypatch, tmp_path):
    path = tmp_path / "LATEST.json"
    previous = '{"run_id": "previous"}'
    path.write_text(previous, encoding="utf-8")

    def always_fail_replace(*_):
        raise PermissionError("simulated OneDrive lock")

    monkeypatch.setattr(ph.os, "replace", always_fail_replace)
    monkeypatch.setattr(ph.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError, match="OneDrive"):
        ph._atomic_write_json(path, {"run_id": "new"}, permission_retries=2)
    assert path.read_text(encoding="utf-8") == previous
    assert not list(tmp_path.glob(".*.tmp"))


def test_completed_run_ignores_malformed_marker(tmp_path):
    run_dir = tmp_path / "v4_abcdef0123456789_attempt"
    run_dir.mkdir()
    (run_dir / ph.ARTIFACT_COMPLETE).write_text(
        json.dumps(
            {
                "schema_version": "not-an-integer",
                "analysis_id": "v4_abcdef0123456789",
                "execution_id": run_dir.name,
                "content_hash": "abcdef0123456789full",
                "completed_utc": "2026-10-11T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    assert ph._completed_run(tmp_path, "abcdef0123456789full") is None


def test_no_primary_cell_writes_attrition_and_fails(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    _plant_cohort(tmp_path, n=3, n_days=400)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    with pytest.raises(ph.PredictionHorizonError, match="month-12"):
        ph.run_prediction_horizon_cohort(
            overwrite=True,
            allow_non_thalamic=True,
            seed=1,
            n_permutations=3,
            data_root=tmp_path,
            patients_dir=tmp_path,
        )
    runs = list((tmp_path / "rns_net_reorg" / "prediction" / "runs").glob("v4_*"))
    assert runs
    preflight = pd.read_pickle(runs[0] / ph.ARTIFACT_PREFLIGHT)
    assert (preflight["is_primary_horizon"]).any()
    assert not (tmp_path / "rns_net_reorg" / "prediction" / "LATEST.json").exists()


def test_primary_fit_failure_preserves_latest(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    _plant_cohort(tmp_path, n=10)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    latest = ph.latest_manifest_path(tmp_path)
    latest.parent.mkdir(parents=True)
    previous = '{"run_id": "previous-success"}'
    latest.write_text(previous)
    monkeypatch.setattr(ph, "fit_binomial_glm", lambda *args: {
        "status": "fit_exception", "converged": False,
    })
    with pytest.raises(ph.PredictionHorizonError, match="No fitted outcome-12"):
        ph.run_prediction_horizon_cohort(
            allow_non_thalamic=True, n_permutations=2,
            data_root=tmp_path, patients_dir=tmp_path,
        )
    assert latest.read_text() == previous
    diagnostics = [
        path
        for path in (latest.parent / "runs").glob(f"v4_*/{ph.ARTIFACT_MODELS}")
        if not (path.parent / ph.ARTIFACT_COMPLETE).exists()
    ]
    assert diagnostics
    bundle = pd.read_pickle(diagnostics[0])
    assert set(bundle["outcomes"]) == {6, 12, 18}
    assert (bundle["outcomes"][12]["performance"]["status"] == "fit_exception").all()


def test_targets_build_features_once_and_isolate_missing_outcomes(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    rows = _plant_cohort(tmp_path, n=10, n_days=560)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    rows[0]["PctChangeInSeizureRate_6mo"] = np.nan
    rows[0]["PctChangeInSeizureRate_18mo"] = 17043.0
    for row in rows:
        row["Responder_Type"] = None
    point_reference_at(monkeypatch, _write_reference_csv(tmp_path, rows))
    calls = []
    original = ph.build_patient_clip_features

    def counted(patient_id, *args, **kwargs):
        calls.append(patient_id)
        return original(patient_id, *args, **kwargs)

    monkeypatch.setattr(ph, "build_patient_clip_features", counted)
    result = ph.run_prediction_horizon_cohort(
        allow_non_thalamic=True, n_permutations=2,
        data_root=tmp_path, patients_dir=tmp_path,
    )
    assert len(calls) == len(set(calls)) == 10
    features = pd.read_pickle(result.run_dir / ph.ARTIFACT_FEATURES)
    bundle = pd.read_pickle(result.run_dir / ph.ARTIFACT_MODELS)
    assert "2000" not in bundle["outcomes"][6]["source_patients"]
    assert "2000" in bundle["outcomes"][12]["source_patients"]
    h18 = features[(features["Outcome_Month"] == 18) & (features["Patient_ID"] == "2000")]
    assert (h18["Raw_Pct_Change"] == 17043).all()
    assert (h18["Outcome_Fraction"] == 0).all()
    assert h18["Worsening_Collapsed"].all()
    for h in ph.OUTCOME_COLUMNS:
        target = features[features["Outcome_Month"] == h]
        assert set(target["Months_Elapsed"]) == set(range(3, h + 1))
        assert target["LL_mean_N_Days"].le(target["Months_Elapsed"] * 30).all()
    attrition = json.loads((result.run_dir / ph.ARTIFACT_ATTRITION).read_text())
    assert attrition["outcomes"]["6"]["n_missing"] == 1
    assert attrition["outcomes"]["18"]["n_worsening_collapsed"] == 1
    ph.validate_run_dir(result.run_dir)
    bundle["outcomes"][6]["performance"].loc[:, "Months_Elapsed"] = 7
    pd.to_pickle(bundle, result.run_dir / ph.ARTIFACT_MODELS)
    with pytest.raises(ph.PredictionHorizonError, match="post-target"):
        ph.validate_run_dir(result.run_dir)


def test_empty_secondary_target_has_explicit_preflight(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    rows = _plant_cohort(tmp_path, n=10)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    for row in rows:
        row["PctChangeInSeizureRate_6mo"] = np.nan
    point_reference_at(monkeypatch, _write_reference_csv(tmp_path, rows))
    result = ph.run_prediction_horizon_cohort(
        allow_non_thalamic=True, n_permutations=2,
        data_root=tmp_path, patients_dir=tmp_path,
    )
    bundle = pd.read_pickle(result.run_dir / ph.ARTIFACT_MODELS)
    assert bundle["outcomes"][6]["performance"].empty
    preflight = pd.read_pickle(result.run_dir / ph.ARTIFACT_PREFLIGHT)
    assert (preflight.loc[preflight["Outcome_Month"] == 6, "status"] == "no_complete_cases").all()
    ph.validate_run_dir(result.run_dir)


def test_cli_rejects_patient_and_low_permutations(monkeypatch, tmp_path):
    script = _load_script("013_fit_prediction_horizon.py")
    monkeypatch.setattr(sys, "argv", ["013_fit_prediction_horizon.py", "--patient", "123"])
    with pytest.raises(SystemExit):
        script.main()
    monkeypatch.setattr(
        sys,
        "argv",
        ["013_fit_prediction_horizon.py", "--all", "--n-permutations", "10"],
    )
    with pytest.raises(SystemExit):
        script.main()


def test_cli_all_forwards_to_runner(monkeypatch, tmp_path):
    script = _load_script("013_fit_prediction_horizon.py")
    called = {}

    def fake_run(**kwargs):
        called.update(kwargs)
        return ph.PredictionHorizonResult(
            run_dir=tmp_path / "run",
            latest_path=tmp_path / "LATEST.json",
            written=True,
            reused=False,
            n_patients=1,
            n_eligible_primary_cells=1,
            content_hash="abc",
        )

    monkeypatch.setattr(script, "run_prediction_horizon_cohort", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "013_fit_prediction_horizon.py",
            "--all",
            "--overwrite",
            "--allow-non-thalamic",
            "--seed",
            "4",
            "--n-permutations",
            "999",
        ],
    )
    script.main()
    assert called["overwrite"] is True
    assert called["allow_non_thalamic"] is True
    assert called["seed"] == 4
    assert called["n_permutations"] == 999


def test_cli_exits_one_on_prediction_horizon_error(monkeypatch):
    script = _load_script("013_fit_prediction_horizon.py")

    def boom(**_kwargs):
        raise ph.PredictionHorizonError("cohort failed")

    monkeypatch.setattr(script, "run_prediction_horizon_cohort", boom)
    monkeypatch.setattr(sys, "argv", ["013_fit_prediction_horizon.py", "--all"])
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code == 1


def test_cli_propagates_runtime_error(monkeypatch):
    script = _load_script("013_fit_prediction_horizon.py")

    def boom(**_kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(script, "run_prediction_horizon_cohort", boom)
    monkeypatch.setattr(sys, "argv", ["013_fit_prediction_horizon.py", "--all"])
    with pytest.raises(RuntimeError, match="unexpected"):
        script.main()


_PATIENT_PIPELINE = [
    "001_load_raw_data.py",
    "002_stim_blanking.py",
    "003_extract_linelength.py",
    "004_extract_npspkdetect.py",
    "005_extract_ll_spikes.py",
    "006_aggregate_pretrigger_features.py",
    "007_extract_wavelets.py",
    "008_extract_plv.py",
    "009_aggregate_plv.py",
    "010_resample_daily_features.py",
    "011_factorize_ntf.py",
    "012_fit_poisson_glm.py",
]


def test_master_pipeline_step8_last_all_only(monkeypatch):
    script = _load_script("run_pipeline.py")
    captured = []
    monkeypatch.setattr(script, "run_step", lambda name, args: captured.append((name, args)))
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_pipeline.py", "--patient", "123", "--overwrite", "--horizon-seed", "8"],
    )
    script.main()
    names = [name for name, _args in captured]
    assert names == _PATIENT_PIPELINE

    captured.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_pipeline.py",
            "--all",
            "--overwrite",
            "--horizon-seed",
            "8",
            "--horizon-permutations",
            "999",
            "--glm-seed",
            "11",
        ],
    )
    script.main()
    names = [name for name, _args in captured]
    assert names == _PATIENT_PIPELINE + ["013_fit_prediction_horizon.py"]
    horizon_args = dict(captured)["013_fit_prediction_horizon.py"]
    assert horizon_args[:1] == ["--all"]
    assert "--overwrite" in horizon_args
    assert horizon_args[horizon_args.index("--seed") + 1] == "8"
    assert horizon_args[horizon_args.index("--n-permutations") + 1] == "999"
    glm_args = dict(captured)["012_fit_poisson_glm.py"]
    assert glm_args[glm_args.index("--seed") + 1] == "11"


def test_peak_uses_nanargmax_not_list_index():
    performance = pd.DataFrame(
        {
            "Model_Group": [ph.MODEL_GROUP_ALL] * 4,
            "predictor_set": ["IEA"] * 4,
            "Months_Elapsed": [3, 12, 14, 20],
            "r2_true": [0.1, 0.2, np.nan, 0.5],
            "status": ["fitted", "fitted", "fitted", "fitted"],
        }
    )
    assert ph.peak_horizon(performance, ph.MODEL_GROUP_ALL, "IEA") == 20


def test_peak_and_month_12_cells_skip_e003_list_offset():
    """ST8-13: e003 reads per-month lists by position; we select by month.

    e003's month list starts at 3 (months 0-2 have NaN slopes and are dropped),
    so `R2_all[11]` is month 14 and `R2_all_null[r2peak_month]` is the peak
    month plus 3. This records that offset as a deliberate difference.
    """
    months = list(ph.MONTHS)
    r2 = [0.1 + 0.01 * i for i in range(len(months))]
    r2[months.index(8)] = 0.9
    performance = pd.DataFrame(
        {
            "Model_Group": [ph.MODEL_GROUP_ALL] * len(months),
            "predictor_set": ["IEA"] * len(months),
            "Months_Elapsed": months,
            "r2_true": r2,
            "status": ["fitted"] * len(months),
        }
    )

    peak = ph.peak_horizon(performance, ph.MODEL_GROUP_ALL, "IEA")
    assert months[0] == 3
    assert peak == 8
    # e003's positional reads land 3 months late.
    assert months[11] == 14
    assert months[peak] == peak + 3
    # Ours reads each cell by its month value.
    cells = performance.set_index("Months_Elapsed")["r2_true"]
    assert cells[peak] == 0.9
    assert cells[ph.PRIMARY_HORIZON] == r2[months.index(12)]


def test_clip_failed_in_step2_with_old_features_is_excluded(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    patient_id = "1005"
    filenames, _timestamps = _plant_horizon_patient(tmp_path, patient_id, n_days=12, blank=[])
    _write_stim(tmp_path, patient_id, [filenames[0]], failed=[filenames[1]])

    assert ph.load_stim_filenames(patient_id, patients_dir=tmp_path).tolist() == sorted(filenames[:2])
    _daily, info = ph.build_patient_clip_features(patient_id, "2020-01-01", patients_dir=tmp_path)
    assert info["n_stim_plv_dropped"] == 2
    assert info["n_stim_ll_dropped"] == 2


def test_changing_only_the_stim_sidecar_changes_content_hash(monkeypatch, tmp_path):
    _patch_dirs(monkeypatch, tmp_path)
    rows = _plant_cohort(tmp_path, n=10, n_days=400)
    point_reference_at(monkeypatch, tmp_path / "NP_Reference.csv")
    kwargs = dict(allow_non_thalamic=True, seed=1, n_permutations=3, data_root=tmp_path, patients_dir=tmp_path)
    first = ph.run_prediction_horizon_cohort(overwrite=True, **kwargs)

    patient_id = str(rows[0]["Patient ID"])
    meta_path = tmp_path / patient_id / "rns_net_reorg" / "stim_detect" / f"Stim_Detect.Meta.{patient_id}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["clips"].append(
        {"filename": "not_in_features.dat", "status": "failed", "error": "no raw file",
         "n_samples": None, "sampling_rate": None, "stim_pad_sample": None}
    )
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    changed = ph.run_prediction_horizon_cohort(overwrite=False, **kwargs)

    assert changed.written
    assert changed.content_hash != first.content_hash


def test_ll_feat_path_explicit_patients_dir_preserves_module_global(tmp_path):
    before = line_length.PATIENTS_DIR
    path = ph.ll_feat_path("123", patients_dir=tmp_path)
    assert path == tmp_path / "123" / "rns_net_reorg" / "linelength" / "LL_FEAT.Pre_Trigger.123.npz"
    assert line_length.PATIENTS_DIR == before


def test_audit_cohort_labels_filters_thalamic_from_labels():
    labels = pd.DataFrame(
        {
            "Patient ID": ["1", "2"],
            "Date_First_Implant": ["2020-01-01", "2020-01-01"],
            "Localization": ["Thalamic", "Cortical"],
            "PctChangeInSeizureRate_6mo": [-50.0, -40.0],
            "PctChangeInSeizureRate_12mo": [-60.0, -50.0],
            "PctChangeInSeizureRate_18mo": [-70.0, -60.0],
        }
    )
    frame, _warnings, _prov = ph.audit_cohort_labels(
        labels, ["1", "2"], allow_non_thalamic=False
    )
    assert set(frame["Patient_ID"]) == {"1"}


def test_audit_cohort_labels_requires_localization_when_filtering():
    labels = pd.DataFrame(
        {
            "Patient ID": ["1"],
            "Date_First_Implant": ["2020-01-01"],
            "PctChangeInSeizureRate_6mo": [-50.0],
            "PctChangeInSeizureRate_12mo": [-60.0],
            "PctChangeInSeizureRate_18mo": [-70.0],
        }
    )
    with pytest.raises(ph.PredictionHorizonError, match="missing columns"):
        ph.audit_cohort_labels(labels, ["1"], allow_non_thalamic=False)


def test_write_figures_handles_all_nan_null_band_without_warning(tmp_path):
    performance = pd.DataFrame(
        {
            "Model_Group": [ph.MODEL_GROUP_ALL],
            "predictor_set": ["IEA"],
            "status": ["fitted"],
            "Months_Elapsed": [12],
            "r2_true": [0.25],
            "p_r2_cell": [0.5],
            "p_r2_fwer": [0.5],
        }
    )
    null_performance = pd.DataFrame(
        {
            "Model_Group": [ph.MODEL_GROUP_ALL],
            "predictor_set": ["IEA"],
            "Months_Elapsed": [12],
            "r2": [np.nan],
        }
    )
    empty = pd.DataFrame(columns=["Model_Group", "predictor_set", "Months_Elapsed"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        written = ph.write_figures(
            tmp_path,
            performance,
            empty,
            empty,
            null_performance,
            outcome_month=12,
        )
    assert any("TimePerformance" in path.name and path.is_file() for path in written)
