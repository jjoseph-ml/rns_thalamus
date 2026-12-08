"""Tests for the Step 7 Poisson GLM dashboard payload builder."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from rns_net_reorg.modeling import glm_dashboard, glm_poisson
from rns_net_reorg.modeling.glm_dashboard import (
    GLMDashboardError,
    build_therapy_glm_dashboard_payload,
    sanitize_json,
)


PATIENT_ID = "1234567"
WINDOWS = glm_poisson.CUMUL_DAYS


def _daily_frame(n_days=18, nan_last=False):
    index = pd.timedelta_range(start=0, periods=n_days, freq="D", name="time_since_implant")
    rng = np.linspace(0.2, 1.8, n_days)
    daily = pd.DataFrame(
        {
            "LL_mean": rng,
            "Fac_0": np.sin(np.linspace(0, 7, n_days)) + 1.5,
            "Fac_1": np.cos(np.linspace(0, 7, n_days)) + 1.5,
            "Fac_2": np.sin(np.linspace(0, 2.5, n_days)) + 1.4,
            "Tx_Current_Dose": np.linspace(2.0, 20.0, n_days),
            "Dx_Current_LE": [i % 4 for i in range(n_days)],
        },
        index=index,
    )
    if nan_last:
        daily.loc[daily.index[-1], ["LL_mean", "Fac_0"]] = np.nan
    daily.attrs["implant_date"] = "2020-01-01"
    daily.attrs["patient_id"] = PATIENT_ID
    return daily


def _glm_frame(peak_window=90, fail_perm_window=0, unavailable_window=None):
    rows = []
    for window in WINDOWS:
        r2 = 0.05 + (0.40 if window == peak_window else window / 10000.0)
        rows.append(
            {
                "patient_id": PATIENT_ID,
                "cumulative_days": window,
                "is_permuted": False,
                "permutation_index": 0,
                "r2": r2,
                "deviance_model": 80.0,
                "deviance_null": 100.0,
                "nobs": 16,
                "converged": True,
                "beta_LL_CoVR": 0.10,
                "beta_Fac_0": 0.20,
                "beta_Fac_1": -0.15,
                "beta_Fac_2": 0.05,
            }
        )
        n_perm = 6
        for i in range(1, n_perm + 1):
            perm_r2 = 0.01 + i * 0.001
            beta = 0.01 * i
            if window == fail_perm_window and i > 3:
                perm_r2 = np.nan
                beta = np.nan
            if window == unavailable_window:
                perm_r2 = np.nan
                beta = np.nan
            rows.append(
                {
                    "patient_id": PATIENT_ID,
                    "cumulative_days": window,
                    "is_permuted": True,
                    "permutation_index": i,
                    "r2": perm_r2,
                    "deviance_model": 95.0,
                    "deviance_null": 100.0,
                    "nobs": 16,
                    "converged": True,
                    "beta_LL_CoVR": beta,
                    "beta_Fac_0": -beta,
                    "beta_Fac_1": beta / 2.0,
                    "beta_Fac_2": -beta / 2.0,
                }
            )
    return pd.DataFrame.from_records(rows)


def test_payload_covers_all_windows_and_selects_peak_r2():
    daily = _daily_frame()
    glm = _glm_frame(peak_window=90)
    payload = build_therapy_glm_dashboard_payload(daily, glm, PATIENT_ID)
    assert payload["available"] is True
    assert payload["metadata"]["windows"] == list(WINDOWS)
    assert payload["metadata"]["default_window"] == 90
    assert set(payload["windows_data"]) == {str(w) for w in WINDOWS}
    assert payload["trajectories"]["windows"] == list(WINDOWS)
    assert len(payload["timeline"]["wce_smoothed"]) == len(WINDOWS)
    dose = daily["Tx_Current_Dose"].to_numpy(dtype=float)
    np.testing.assert_allclose(
        payload["timeline"]["wce_smoothed"]["7"],
        glm_poisson.weighted_cumulative_dose(dose, 7),
    )
    kernel = payload["windows_data"]["30"]["kernel"]
    assert kernel["window"] == 30
    assert kernel["half_life"] == pytest.approx(30.0 * np.log(2.0))
    assert kernel["k_days"][0] == 0
    assert kernel["k_weights"][0] > kernel["k_weights"][-1]


def test_plotted_kernel_matches_model_kernel_for_long_windows():
    payload = build_therapy_glm_dashboard_payload(_daily_frame(), _glm_frame(), PATIENT_ID)
    impulse = np.zeros(glm_poisson.WCE_KERNEL_LEN)
    impulse[0] = 1.0
    for window in (180, 360, 720):
        kernel = payload["windows_data"][str(window)]["kernel"]
        model_kernel = glm_poisson.weighted_cumulative_dose(impulse, window)
        np.testing.assert_allclose(
            kernel["k_weights"], model_kernel[kernel["k_days"]], rtol=1e-12
        )


def test_fitted_scatter_comes_from_true_refit():
    daily = _daily_frame()
    payload = build_therapy_glm_dashboard_payload(daily, _glm_frame(), PATIENT_ID)
    fitted = payload["windows_data"]["0"]["fitted"]
    assert fitted["corr_r"] is not None
    assert fitted["aic"] is not None
    assert len(fitted["observed"]) == len(fitted["predicted"])
    assert len(fitted["comp_dates"]) == len(fitted["observed"])
    assert all(value >= 0 for value in fitted["predicted"])


def test_failed_permutations_are_excluded_from_p_value():
    daily = _daily_frame()
    glm = _glm_frame(fail_perm_window=0)
    payload = build_therapy_glm_dashboard_payload(daily, glm, PATIENT_ID)
    window = payload["windows_data"]["0"]
    assert window["n_permutations_total"] == 6
    assert window["n_permutations_valid"] == 3
    assert len(window["perm_r2_values"]) == 3
    true_r2 = window["r2"]
    valid = np.array(window["perm_r2_values"], dtype=float)
    expected = (1.0 + float(np.sum(valid >= true_r2))) / (1.0 + 3.0)
    assert window["p_val"] == pytest.approx(expected)
    assert np.isfinite(window["perm_r2_p95"])
    assert np.isfinite(window["perm_betas_ci"]["Fac_0"]["p95"])


def test_unavailable_window_does_not_emit_zero_nulls():
    daily = _daily_frame()
    glm = _glm_frame(peak_window=90, unavailable_window=720)
    payload = build_therapy_glm_dashboard_payload(daily, glm, PATIENT_ID)
    window = payload["windows_data"]["720"]
    assert window["available"] is False
    assert window["p_val"] is None
    assert window["perm_r2_p95"] is None
    assert window["perm_betas_ci"] is None
    assert payload["trajectories"]["true_r2"][-1] is None
    assert payload["metadata"]["default_window"] == 90


def test_duplicate_and_missing_true_rows_raise():
    daily = _daily_frame()
    glm = _glm_frame()
    missing = glm[glm["cumulative_days"] != 14]
    with pytest.raises(GLMDashboardError, match="missing window 14"):
        build_therapy_glm_dashboard_payload(daily, missing, PATIENT_ID)
    extra = pd.concat([glm, glm[glm["cumulative_days"] == 0].iloc[[0]]], ignore_index=True)
    with pytest.raises(GLMDashboardError, match="exactly one true row"):
        build_therapy_glm_dashboard_payload(daily, extra, PATIENT_ID)


def test_malformed_daily_schema_raises():
    daily = _daily_frame().drop(columns=["Fac_2"])
    with pytest.raises(GLMDashboardError, match="missing columns"):
        build_therapy_glm_dashboard_payload(daily, _glm_frame(), PATIENT_ID)
    daily = _daily_frame()
    daily.attrs.pop("implant_date")
    with pytest.raises(GLMDashboardError, match="implant_date"):
        build_therapy_glm_dashboard_payload(daily, _glm_frame(), PATIENT_ID)


def test_sanitize_json_replaces_non_finite():
    cleaned = sanitize_json({"a": np.inf, "b": np.nan, "c": [np.float64(1.5)]})
    assert cleaned == {"a": None, "b": None, "c": [1.5]}
    json.dumps(cleaned, allow_nan=False)


def test_empty_glm_is_zero_therapy_without_refit(monkeypatch):
    daily = _daily_frame()

    def _boom(*_args, **_kwargs):
        raise AssertionError("true-model refit must not run for empty GLM")

    monkeypatch.setattr(glm_dashboard, "_fit_true_window", _boom)
    payload = build_therapy_glm_dashboard_payload(daily, pd.DataFrame(), PATIENT_ID)
    assert payload["available"] is False
    assert payload["reason"] == "zero_therapy_dose"
    assert payload["windows_data"] is None
    assert payload["timeline"] is None
    json.dumps(payload, allow_nan=False)


def test_blank_true_row_marks_window_unavailable_with_reason():
    daily = _daily_frame()
    glm = _glm_frame(peak_window=90, fail_perm_window=None)
    glm["failure_reason"] = ""
    mask = (glm["cumulative_days"] == 0) & (~glm["is_permuted"])
    glm.loc[
        mask,
        [
            "r2",
            "deviance_model",
            "deviance_null",
            "nobs",
            "beta_LL_CoVR",
            "beta_Fac_0",
            "beta_Fac_1",
            "beta_Fac_2",
        ],
    ] = np.nan
    glm.loc[mask, "converged"] = False
    glm.loc[mask, "failure_reason"] = "Null Poisson deviance is zero or non-finite"

    payload = build_therapy_glm_dashboard_payload(daily, glm, PATIENT_ID)
    assert payload["available"] is True
    assert payload["metadata"]["default_window"] == 90

    win0 = payload["windows_data"]["0"]
    assert win0["available"] is False
    assert win0["r2"] is None
    assert win0["p_val"] is None
    assert win0["fitted"] is None
    assert win0["n_permutations_valid"] == 6
    assert win0["failure_reason"] == "Null Poisson deviance is zero or non-finite"
    assert payload["windows_data"]["90"]["available"] is True
    assert payload["windows_data"]["90"]["failure_reason"] is None
    json.dumps(payload, allow_nan=False)


def test_all_blank_true_rows_raise_dashboard_error():
    daily = _daily_frame()
    glm = _glm_frame(peak_window=90)
    glm.loc[~glm["is_permuted"], "r2"] = np.nan
    with pytest.raises(GLMDashboardError, match="No WCE window"):
        build_therapy_glm_dashboard_payload(daily, glm, PATIENT_ID)
