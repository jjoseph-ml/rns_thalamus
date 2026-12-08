from datetime import date, timedelta
from html import unescape
import json
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient
import pandas as pd

from web_v2 import paper_viz
from web_v2.fig2_significance import (
    FIG2_DEFAULT_METHOD,
    FIG2_METHODS,
    parse_fig2_method,
)
from web_v2.paper_viz import (
    FIG2_BANDS,
    FIG2_BASELINE_OPTIONS,
    FIG2_DEFAULT_BASELINE,
    FIG2_FILL_SPAN_DAYS,
    _exponential_kernel_average,
    _fig2_fda,
    _fig2_kernel_week_pct,
    _fig2_line_week_pct,
    fig1d_payload,
    fig2_payload,
    fig3_payload,
    fig4_panel_b,
    fig4_panels_cd,
    fig4_payload,
    load_fig2_payload,
    load_fig3_payload,
)


@pytest.fixture(autouse=True)
def _fast_fig2_fda(request, monkeypatch):
    if request.node.get_closest_marker("full_fda") is not None:
        return
    real_fda = paper_viz._fig2_fda

    def fast_fda(values, is_responder, *args, **kwargs):
        if len(args) < 2 and "n_perms" not in kwargs:
            kwargs["n_perms"] = 200
        return real_fda(values, is_responder, *args, **kwargs)

    monkeypatch.setattr(paper_viz, "_fig2_fda", fast_fda)


def _fig1d_labels():
    return pd.DataFrame(
        {
            "Patient ID": ["a", "b", "c", "d", "e", "f", "g"],
            "ResponderStatus_6mo": [
                "Responders",
                "Non Responders",
                "Unclassified",
                None,
                "Responders",
                "Non Responders",
                "Responders",
            ],
            "ResponderStatus_12mo": [
                "Non Responders",
                "Responders",
                "Responders",
                "Responders",
                "Non Responders",
                "Unclassified",
                "Responders",
            ],
            "ResponderStatus_18mo": ["Responders"] * 7,
            "PctChangeInSeizureRate_6mo": [-100.0, -50.0, -80.0, -40.0, 0.0, 50.0, -150.0],
            "PctChangeInSeizureRate_12mo": [-20.0, -60.0, None, 10.0, 0.0, -30.0, np.nan],
            "PctChangeInSeizureRate_18mo": [-10.0] * 7,
        }
    )


def test_fig1d_payload_same_horizon_columns_and_signed_values():
    payload = fig1d_payload(_fig1d_labels(), horizon_months=6)
    by_key = {g["key"]: g for g in payload["groups"]}
    assert payload["horizon_months"] == 6
    assert payload["status_column"] == "ResponderStatus_6mo"
    assert payload["outcome_column"] == "PctChangeInSeizureRate_6mo"
    assert set(by_key) == {"Responders", "Non Responders"}
    assert sorted(by_key["Responders"]["y"]) == [-150.0, -100.0, 0.0]
    assert sorted(by_key["Non Responders"]["y"]) == [-50.0, 50.0]
    assert payload["n_plotted"] == 5
    assert payload["welch_p"] is not None
    skipped_ids = {row["patient_id"] for row in payload["skipped"]}
    assert skipped_ids == {"c", "d"}
    raw = {p["patient_id"]: p["pct_change"] for p in payload["patients"]}
    assert raw["a"] == -100.0
    assert raw["f"] == 50.0


def test_fig1d_payload_counts_off_scale_values_without_clipping():
    labels = pd.DataFrame(
        {
            "Patient ID": ["1", "2", "3"],
            "ResponderStatus_12mo": ["Non Responders", "Non Responders", "Responders"],
            "PctChangeInSeizureRate_12mo": [3796.1, 600.0, -20.0],
            "ResponderStatus_6mo": ["Responders"] * 3,
            "PctChangeInSeizureRate_6mo": [-10.0] * 3,
            "ResponderStatus_18mo": ["Responders"] * 3,
            "PctChangeInSeizureRate_18mo": [-10.0] * 3,
        }
    )
    payload = fig1d_payload(labels, horizon_months=12)
    by_key = {g["key"]: g for g in payload["groups"]}
    assert sorted(by_key["Non Responders"]["y"]) == [600.0, 3796.1]
    assert payload["y_cap"] == 500.0
    assert payload["n_off_scale"] == 2


def test_fig1d_payload_excludes_unclassified_and_missing_percent():
    payload = fig1d_payload(_fig1d_labels(), horizon_months=12)
    by_key = {g["key"]: g for g in payload["groups"]}
    assert payload["status_column"] == "ResponderStatus_12mo"
    assert by_key["Responders"]["n"] == 4
    assert sorted(by_key["Responders"]["y"]) == [-60.0, 10.0]
    assert sorted(by_key["Non Responders"]["y"]) == [-20.0, 0.0]
    reasons = {row["patient_id"]: row["reason"] for row in payload["skipped"]}
    assert "not Responders/Non Responders" in reasons["f"]
    assert "missing" in reasons["c"]
    assert "missing" in reasons["g"]
    assert "t_stat" not in payload
    one_group = fig1d_payload(
        pd.DataFrame(
            {
                "Patient ID": ["1", "2"],
                "ResponderStatus_12mo": ["Responders", "Responders"],
                "PctChangeInSeizureRate_12mo": [-50.0, -10.0],
                "ResponderStatus_6mo": ["Responders", "Responders"],
                "PctChangeInSeizureRate_6mo": [-50.0, -10.0],
                "ResponderStatus_18mo": ["Responders", "Responders"],
                "PctChangeInSeizureRate_18mo": [-50.0, -10.0],
            }
        ),
        horizon_months=12,
    )
    assert one_group["welch_p"] is None


def test_fig1d_payload_rejects_invalid_horizon():
    with pytest.raises(ValueError, match="6, 12, or 18"):
        fig1d_payload(_fig1d_labels(), horizon_months=24)


def test_api_paper_viz_fig1d(app_client: TestClient, monkeypatch):
    def fake_load():
        labels = _fig1d_labels()
        return {
            "figure": "1D",
            "artifact": "state.sqlite3/np_reference",
            "panels": [fig1d_payload(labels, horizon_months=month) for month in (6, 12, 18)],
        }

    monkeypatch.setattr("web_v2.routers.views.load_fig1d_payload", fake_load)
    response = app_client.get("/api/paper_viz/fig1d")
    assert response.status_code == 200
    data = response.json()
    assert data["figure"] == "1D"
    months = [panel["horizon_months"] for panel in data["panels"]]
    assert months == [6, 12, 18]
    assert all(set(g["key"] for g in panel["groups"]) == {"Responders", "Non Responders"} for panel in data["panels"])
    assert data["panels"][0]["n_plotted"] == 5


def _daily_plv(implant, baseline=1.0, later=1.0, extra_bands=False):
    rows = []
    bands = list(FIG2_BANDS)
    if extra_bands:
        bands.append("Broadband (4-100Hz)")
    for offset in (0, 30, 60, 91, 98, 105):
        value = baseline if offset < 90 else later
        for band in bands:
            rows.append(
                {
                    "date": implant + timedelta(days=offset),
                    "PLV_Band": band,
                    "PLV_Intra": value,
                    "PLV_Inter": value,
                }
            )
    return pd.DataFrame(rows).set_index("date")


def test_fig2_payload_responders_vs_non_responders_excludes_other_statuses():
    implant = date(2020, 1, 1)
    dailies = {
        "sr1": _daily_plv(implant, later=2.0),
        "sr2": _daily_plv(implant, later=2.0),
        "pr1": _daily_plv(implant, later=1.0),
        "pr2": _daily_plv(implant, later=1.0),
        "ir1": _daily_plv(implant, later=3.0),
        "un1": _daily_plv(implant, later=3.0),
    }
    labels = pd.DataFrame(
        {
            "Patient ID": ["sr1", "sr2", "pr1", "pr2", "ir1", "un1"],
            "ResponderStatus_6mo": [
                "Responders",
                "Responders",
                "Non Responders",
                "Non Responders",
                "Unclassified",
                None,
            ],
            "ResponderStatus_12mo": [
                "Responders",
                "Responders",
                "Non Responders",
                "Non Responders",
                "Unclassified",
                None,
            ],
            "ResponderStatus_18mo": [
                "Responders",
                "Responders",
                "Non Responders",
                "Non Responders",
                "Unclassified",
                None,
            ],
        }
    )
    implants = {pid: implant for pid in dailies}
    payload = fig2_payload(dailies, labels, implants)
    assert set(payload["included_patients"]) == {"sr1", "sr2", "pr1", "pr2"}
    assert payload["n_by_group"] == {"Responders": 2, "Non Responders": 2}
    assert payload["horizon_months"] == 12
    assert payload["status_column"] == "ResponderStatus_12mo"
    intra = next(p for p in payload["panels"] if p["metric"] == "PLV_Intra")
    theta = next(b for b in intra["bands"] if b["band"] == "Theta (4-8Hz)")
    assert set(b["band"] for b in intra["bands"]) == set(FIG2_BANDS)
    later_x = 91 // 7 * 7
    assert set(theta["groups"]) == {"Responders", "Non Responders"}
    responders_y = dict(
        zip(theta["groups"]["Responders"]["x"], theta["groups"]["Responders"]["y"])
    )
    non_responders_y = dict(
        zip(
            theta["groups"]["Non Responders"]["x"],
            theta["groups"]["Non Responders"]["y"],
        )
    )
    assert responders_y[later_x] == 100.0
    assert non_responders_y[later_x] == 0.0
    by_patient = {row["patient_id"]: row for row in theta["patients"]}
    assert set(by_patient) == {"sr1", "sr2", "pr1", "pr2"}
    assert by_patient["sr1"]["group"] == "Responders"
    assert by_patient["pr1"]["group"] == "Non Responders"
    assert by_patient["sr1"]["y"][by_patient["sr1"]["x"].index(later_x)] == 100.0
    assert by_patient["pr1"]["y"][by_patient["pr1"]["x"].index(later_x)] == 0.0
    raw = theta["raw_plv"]
    assert set(raw) == {"Responders", "Non Responders"}
    r_raw = dict(zip(raw["Responders"]["x"], raw["Responders"]["y"]))
    n_raw = dict(zip(raw["Non Responders"]["x"], raw["Non Responders"]["y"]))
    assert r_raw[later_x] == 2.0
    assert n_raw[later_x] == 1.0
    # Cross-check: raw weekly mean = baseline * (1 + pct/100) from the %Δ path.
    r_pct = dict(
        zip(theta["groups"]["Responders"]["x"], theta["groups"]["Responders"]["y"])
    )[later_x]
    assert r_raw[later_x] == pytest.approx(1.0 * (1 + r_pct / 100.0))
    json.dumps(payload, allow_nan=False)
    assert theta["fda_p"] is not None
    assert 0.0 <= theta["fda_p"] <= 1.0
    assert payload["baseline_mode"] == "first_90_recording_days"
    assert payload["x_max"] == 720
    assert intra["y_range"] == [-100.0, 100.0]


def test_fig2_raw_plv_equal_patient_weight():
    implant = date(2020, 1, 1)
    band = "Theta (4-8Hz)"

    def make(days_values):
        rows = [
            {
                "date": implant + timedelta(days=day),
                "PLV_Band": band,
                "PLV_Intra": value,
                "PLV_Inter": value,
            }
            for day, value in days_values
        ]
        return pd.DataFrame(rows).set_index("date")

    # a: three recorded days in week 91 (patient mean 1.0); b: one day (3.0).
    dailies = {
        "a": make([(0, 2.0), (91, 1.0), (92, 1.0), (93, 1.0)]),
        "b": make([(0, 2.0), (95, 3.0)]),
    }
    labels = pd.DataFrame(
        {
            "Patient ID": ["a", "b"],
            "ResponderStatus_6mo": ["Responders"] * 2,
            "ResponderStatus_12mo": ["Responders"] * 2,
            "ResponderStatus_18mo": ["Responders"] * 2,
        }
    )
    implants = {pid: implant for pid in dailies}
    payload = fig2_payload(dailies, labels, implants)
    intra = next(p for p in payload["panels"] if p["metric"] == "PLV_Intra")
    theta = next(b for b in intra["bands"] if b["band"] == band)
    raw = theta["raw_plv"]["Responders"]
    y91 = dict(zip(raw["x"], raw["y"]))[91]
    # Mean of patient weekly means (1.0, 3.0), not pooled daily values (1.5).
    assert y91 == pytest.approx(2.0)
    i91 = raw["x"].index(91)
    assert raw["n_recorded"][i91] == 2
    assert raw["n_filled"][i91] == 0


def test_fig2_raw_plv_includes_filled_weeks():
    implant = date(2020, 1, 1)
    dailies = {"sr1": _daily_plv(implant), "sr2": _daily_plv(implant)}
    labels = pd.DataFrame(
        {
            "Patient ID": ["sr1", "sr2"],
            "ResponderStatus_6mo": ["Responders"] * 2,
            "ResponderStatus_12mo": ["Responders"] * 2,
            "ResponderStatus_18mo": ["Responders"] * 2,
        }
    )
    implants = {pid: implant for pid in dailies}
    off = fig2_payload(dailies, labels, implants)
    ma = fig2_payload(dailies, labels, implants, fill_mode="ma")

    def raw_of(payload):
        intra = next(p for p in payload["panels"] if p["metric"] == "PLV_Intra")
        theta = next(b for b in intra["bands"] if b["band"] == FIG2_BANDS[0])
        return theta["raw_plv"]["Responders"]

    raw_off = raw_of(off)
    raw_ma = raw_of(ma)
    off_by_x = dict(zip(raw_off["x"], raw_off["y"]))
    filled_x = [x for x in raw_ma["x"] if x not in off_by_x]
    assert filled_x, "expected MA-filled weeks between day 60 and 91"
    for i, x in enumerate(raw_ma["x"]):
        if x in off_by_x:
            # Recorded weeks keep their raw average when fill is on.
            assert raw_ma["y"][i] == pytest.approx(off_by_x[x])
        else:
            assert raw_ma["n_recorded"][i] == 0
            assert raw_ma["n_filled"][i] >= 2


def test_fig2_raw_plv_line_fill_not_clipped():
    implant = date(2020, 1, 1)
    dailies = {
        "sr1": _daily_plv(implant, later=2.0),
        "sr2": _daily_plv(implant, later=2.0),
    }
    labels = pd.DataFrame(
        {
            "Patient ID": ["sr1", "sr2"],
            "ResponderStatus_6mo": ["Responders"] * 2,
            "ResponderStatus_12mo": ["Responders"] * 2,
            "ResponderStatus_18mo": ["Responders"] * 2,
        }
    )
    implants = {pid: implant for pid in dailies}
    off = fig2_payload(dailies, labels, implants)
    line = fig2_payload(dailies, labels, implants, fill_mode="line")

    def raw_of(payload):
        intra = next(p for p in payload["panels"] if p["metric"] == "PLV_Intra")
        theta = next(b for b in intra["bands"] if b["band"] == FIG2_BANDS[0])
        return theta["raw_plv"]["Responders"]

    raw_off = raw_of(off)
    raw_line = raw_of(line)
    off_by_x = dict(zip(raw_off["x"], raw_off["y"]))
    for i, x in enumerate(raw_line["x"]):
        if x in off_by_x:
            assert raw_line["y"][i] == pytest.approx(off_by_x[x])
    # Best fit runs to the plot end and extrapolates past [0, 1]; shown unclipped.
    assert max(raw_line["x"]) >= 700
    assert any(y > 1.0 for y in raw_line["y"])


def test_fig2_payload_uses_selected_horizon_status_column():
    implant = date(2020, 1, 1)
    dailies = {"p1": _daily_plv(implant, later=2.0), "p2": _daily_plv(implant)}
    labels = pd.DataFrame(
        {
            "Patient ID": ["p1", "p2", "p3"],
            "ResponderStatus_6mo": ["Responders", "Non Responders", "Responders"],
            "ResponderStatus_12mo": ["Non Responders", "Responders", "Unclassified"],
            "ResponderStatus_18mo": ["Unclassified", "Responders", "Responders"],
        }
    )
    implants = {pid: implant for pid in dailies}

    six_month = fig2_payload(dailies, labels, implants, horizon_months=6)
    twelve_month = fig2_payload(dailies, labels, implants, horizon_months=12)

    assert six_month["status_column"] == "ResponderStatus_6mo"
    assert twelve_month["status_column"] == "ResponderStatus_12mo"
    assert twelve_month["n_reference_patients"] == 3
    assert len(twelve_month["included_patients"]) == 2
    assert six_month["n_by_group"] == {"Responders": 1, "Non Responders": 1}
    assert twelve_month["n_by_group"] == {"Responders": 1, "Non Responders": 1}
    six_groups = next(
        b for p in six_month["panels"] for b in p["bands"] if b["band"] == FIG2_BANDS[0]
    )["groups"]
    twelve_groups = next(
        b
        for p in twelve_month["panels"]
        for b in p["bands"]
        if b["band"] == FIG2_BANDS[0]
    )["groups"]
    assert six_groups["Responders"]["n_patients"] == 1
    assert six_groups["Non Responders"]["n_patients"] == 1
    assert twelve_groups["Responders"]["n_patients"] == 1
    assert twelve_groups["Non Responders"]["n_patients"] == 1


def test_fig2_fda_skips_first_week_and_is_seeded():
    labels = np.array([True, True, True, True, False, False, False, False])
    first_week_only = np.zeros((8, 3))
    first_week_only[:4, 0] = 100.0
    skipped = _fig2_fda(first_week_only, labels, seed=0, n_perms=200)
    assert skipped["true_diff"] == 0.0
    assert skipped["p_value"] == 1.0

    later_weeks = np.zeros((8, 3))
    later_weeks[:4, 1:] = 100.0
    separated = _fig2_fda(later_weeks, labels, seed=0, n_perms=200)
    assert separated["true_diff"] > 0
    assert separated["p_value"] < 0.05
    again = _fig2_fda(later_weeks, labels, seed=0, n_perms=200)
    assert again["p_value"] == separated["p_value"]
    other_seed = _fig2_fda(later_weeks, labels, seed=1, n_perms=200)
    assert other_seed["true_diff"] == separated["true_diff"]


@pytest.mark.full_fda
def test_fig2_payload_fda_p_separated_vs_identical():
    implant = date(2020, 1, 1)
    responder_ids = [f"r{i}" for i in range(4)]
    non_responder_ids = [f"n{i}" for i in range(4)]
    separated_dailies = {
        **{pid: _daily_plv(implant, later=2.0) for pid in responder_ids},
        **{pid: _daily_plv(implant, later=1.0) for pid in non_responder_ids},
    }
    labels = pd.DataFrame(
        {
            "Patient ID": responder_ids + non_responder_ids,
            "ResponderStatus_12mo": (
                ["Responders"] * 4 + ["Non Responders"] * 4
            ),
        }
    )
    implants = {pid: implant for pid in separated_dailies}
    separated = fig2_payload(separated_dailies, labels, implants)
    intra = next(p for p in separated["panels"] if p["metric"] == "PLV_Intra")
    theta = next(b for b in intra["bands"] if b["band"] == FIG2_BANDS[0])
    assert theta["fda_p"] is not None
    assert theta["fda_p"] < 0.05
    assert theta["fda_true_diff"] is not None and theta["fda_true_diff"] > 0
    again = fig2_payload(separated_dailies, labels, implants)
    again_theta = next(
        b
        for p in again["panels"]
        if p["metric"] == "PLV_Intra"
        for b in p["bands"]
        if b["band"] == FIG2_BANDS[0]
    )
    assert again_theta["fda_p"] == theta["fda_p"]

    identical_dailies = {
        pid: _daily_plv(implant, later=1.0) for pid in separated_dailies
    }
    identical = fig2_payload(identical_dailies, labels, implants)
    identical_theta = next(
        b
        for p in identical["panels"]
        if p["metric"] == "PLV_Intra"
        for b in p["bands"]
        if b["band"] == FIG2_BANDS[0]
    )
    assert identical_theta["fda_p"] == 1.0
    assert identical_theta["fda_true_diff"] == 0.0


def test_fig2_payload_rejects_invalid_horizon():
    with pytest.raises(ValueError, match="6, 12, or 18"):
        fig2_payload(
            {},
            pd.DataFrame({"Patient ID": []}),
            {},
            horizon_months=24,
        )


def _fig2_labels(ids, groups):
    return pd.DataFrame(
        {
            "Patient ID": ids,
            "ResponderStatus_12mo": groups,
        }
    )


def _daily_at(implant, day_values):
    rows = []
    for offset, value in day_values:
        for band in FIG2_BANDS:
            rows.append(
                {
                    "date": implant + timedelta(days=offset),
                    "PLV_Band": band,
                    "PLV_Intra": value,
                    "PLV_Inter": value,
                }
            )
    return pd.DataFrame(rows).set_index("date")


def _theta_intra(payload):
    intra = next(p for p in payload["panels"] if p["metric"] == "PLV_Intra")
    return next(b for b in intra["bands"] if b["band"] == "Theta (4-8Hz)")


def test_exponential_kernel_matches_daily_plv_js():
    filled = _exponential_kernel_average(
        np.array([5.0, np.nan, 5.0, np.nan, 5.0]), span=7
    )
    assert filled == pytest.approx([5.0, 5.0, 5.0, 5.0, 5.0])

    window = _exponential_kernel_average(
        np.array([np.nan, np.nan, 8.0, np.nan, np.nan, np.nan, np.nan]), span=4
    )
    assert window[:5] == pytest.approx([8.0, 8.0, 8.0, 8.0, 8.0])
    assert np.isnan(window[5]) and np.isnan(window[6])

    tau = 6 / 6
    weight = np.exp(-2 / tau)
    mixed = _exponential_kernel_average(np.array([0.0, np.nan, 10.0]), span=6)
    assert mixed == pytest.approx(
        [(10.0 * weight) / (1 + weight), 5.0, 10.0 / (1 + weight)]
    )
    assert FIG2_FILL_SPAN_DAYS == 90


def test_fig2_fill_off_matches_recorded_weeks():
    implant = date(2020, 1, 1)
    dailies = {
        "sr1": _daily_plv(implant, later=2.0),
        "sr2": _daily_plv(implant, later=2.0),
        "pr1": _daily_plv(implant, later=1.0),
        "pr2": _daily_plv(implant, later=1.0),
    }
    labels = _fig2_labels(
        ["sr1", "sr2", "pr1", "pr2"],
        ["Responders", "Responders", "Non Responders", "Non Responders"],
    )
    implants = {pid: implant for pid in dailies}
    recorded = fig2_payload(dailies, labels, implants)
    filled = fig2_payload(dailies, labels, implants, fill_gaps=True)
    theta = _theta_intra(recorded)
    filled_theta = _theta_intra(filled)
    assert recorded["fill_gaps"] is False
    assert recorded["fill_mode"] == "off"
    assert filled["fill_gaps"] is True
    assert filled["fill_mode"] == "ma"
    assert filled["fill_span_days"] == 90
    rec = theta["groups"]["Responders"]
    fill = filled_theta["groups"]["Responders"]
    rec_y = dict(zip(rec["x"], rec["y"]))
    fill_y = dict(zip(fill["x"], fill["y"]))
    for day, value in rec_y.items():
        assert fill_y[day] == value
    assert set(rec["x"]).issubset(set(fill["x"]))
    assert len(fill["x"]) > len(rec["x"])


def test_fig2_fill_adds_kernel_patient_to_interior_hole():
    implant = date(2020, 1, 1)
    hole = [(0, 1.0), (30, 1.0), (60, 1.0), (105, 2.0)]
    dailies = {
        "sr1": _daily_plv(implant, later=2.0),
        "sr2": _daily_plv(implant, later=2.0),
        "sr3": _daily_at(implant, hole),
        "pr1": _daily_plv(implant, later=1.0),
        "pr2": _daily_plv(implant, later=1.0),
    }
    labels = _fig2_labels(
        ["sr1", "sr2", "sr3", "pr1", "pr2"],
        ["Responders"] * 3 + ["Non Responders"] * 2,
    )
    implants = {pid: implant for pid in dailies}
    recorded = fig2_payload(dailies, labels, implants)
    filled = fig2_payload(dailies, labels, implants, fill_gaps=True)
    week = 91
    rec = _theta_intra(recorded)["groups"]["Responders"]
    fill = _theta_intra(filled)["groups"]["Responders"]
    rec_y = dict(zip(rec["x"], rec["y"]))
    fill_y = dict(zip(fill["x"], fill["y"]))
    assert rec_y[week] == 100.0
    sr3 = _fig2_kernel_week_pct(
        np.array([0, 30, 60, 105]), np.array([1.0, 1.0, 1.0, 2.0]), 1.0
    )[week]
    assert fill_y[week] == pytest.approx((100.0 + 100.0 + sr3) / 3)
    idx = fill["x"].index(week)
    assert fill["n_real"][idx] == 2
    assert fill["n_contributing"][idx] == 3
    assert fill["imputed"][idx] is True
    by_patient = {row["patient_id"]: row for row in _theta_intra(filled)["patients"]}
    assert week in by_patient["sr3"]["x"]
    sr3_idx = by_patient["sr3"]["x"].index(week)
    assert by_patient["sr3"]["imputed"][sr3_idx] is True
    assert by_patient["sr1"]["imputed"][by_patient["sr1"]["x"].index(week)] is False
    assert _theta_intra(filled)["fda_true_diff"] != _theta_intra(recorded)["fda_true_diff"]


def test_fig2_best_fit_red_line_uses_filled_weeks():
    implant = date(2020, 1, 1)
    early = [(0, 1.0), (30, 1.0), (60, 1.0)]
    later = {
        "sr1": [(300, 1.6), (600, 2.2)],
        "sr2": [(310, 1.5), (610, 2.4)],
        "sr3": [(320, 1.7), (620, 2.0)],
        "sr4": [(330, 1.4), (630, 2.6)],
        "pr1": [(340, 1.05), (640, 1.0)],
        "pr2": [(350, 0.95), (650, 1.1)],
        "pr3": [(360, 1.0), (660, 0.85)],
        "pr4": [(370, 1.1), (670, 0.95)],
    }
    dailies = {pid: _daily_at(implant, early + points) for pid, points in later.items()}
    labels = _fig2_labels(list(later), ["Responders"] * 4 + ["Non Responders"] * 4)
    implants = {pid: implant for pid in dailies}
    recorded = _theta_intra(fig2_payload(dailies, labels, implants))
    lined = _theta_intra(fig2_payload(dailies, labels, implants, fill_mode="line"))
    assert recorded["first_sig_day"] is None
    assert recorded["sig_days"] == []
    day = lined["first_sig_day"]
    assert day >= 91
    assert lined["first_sig_p"] <= 2 / 70 + 1e-12
    assert lined["sig_days"][0] == day
    assert len(lined["sig_days"]) > 1
    for group in ("Responders", "Non Responders"):
        series = lined["groups"][group]
        assert series["n_real"][series["x"].index(day)] == 0
    assert lined["fda_true_diff"] != recorded["fda_true_diff"]


def _spread_cohort(implant, baseline=None):
    later = {"r1": 2.0, "r2": 2.2, "r3": 1.9, "r4": 2.1, "n1": 1.0, "n2": 1.1, "n3": 0.95, "n4": 1.05}
    dailies = {}
    for i, (pid, value) in enumerate(later.items()):
        points = baseline(pid, i) if baseline else [(0, 1.0), (30, 1.0), (60, 1.0)]
        dailies[pid] = _daily_at(implant, points + [(91, value), (98, value), (105, value)])
    labels = _fig2_labels(list(later), ["Responders"] * 4 + ["Non Responders"] * 4)
    return dailies, labels, {pid: implant for pid in dailies}


def _strip_markers(payload):
    out = {k: v for k, v in payload.items() if k not in FIG2_METHODS[0].metadata()}
    out["panels"] = [
        {
            **panel,
            "bands": [
                {k: v for k, v in band.items() if k not in ("first_sig_day", "first_sig_p", "sig_days")}
                for band in panel["bands"]
            ],
        }
        for panel in payload["panels"]
    ]
    return out


@pytest.mark.parametrize("fill_mode", ["off", "line"])
def test_fig2_method_changes_only_red_markers(fill_mode):
    dailies, labels, implants = _spread_cohort(date(2020, 1, 1))
    payloads = {
        method.id: fig2_payload(dailies, labels, implants, fill_mode=fill_mode, method=method.id)
        for method in FIG2_METHODS
    }
    if fill_mode == "off":
        assert fig2_payload(dailies, labels, implants) == payloads[FIG2_DEFAULT_METHOD]
    base = _strip_markers(payloads[FIG2_DEFAULT_METHOD])
    markers = set()
    for method in FIG2_METHODS:
        payload = payloads[method.id]
        json.dumps(payload, allow_nan=False)
        assert _strip_markers(payload) == base
        assert {k: payload[k] for k in method.metadata()} == method.metadata()
        assert payload["min_n_per_group"] == 2
        assert payload["test_min_n_per_group"] == 3
        assert payload["fill_mode"] == fill_mode
        theta = _theta_intra(payload)
        markers.add(json.dumps([theta["first_sig_day"], theta["first_sig_p"], theta["sig_days"]]))
        assert theta["sig_days"], method.id
    assert len(markers) > 1


def test_fig2_payload_rejects_unknown_method():
    dailies, labels, implants = _spread_cohort(date(2020, 1, 1))
    with pytest.raises(ValueError, match="cluster_welch"):
        fig2_payload(dailies, labels, implants, method="bogus")


@pytest.mark.parametrize("fill_mode", ["off", "locf"])
def test_fig2_markers_skip_each_patients_baseline_weeks(fill_mode):
    def swinging(pid, i):
        tilt = 0.02 * i
        if pid.startswith("r"):
            return [(0, 0.5 + tilt), (30, 1.0), (60, 1.5 - tilt)]
        return [(0, 1.5 - tilt), (30, 1.0), (60, 0.5 + tilt)]

    dailies, labels, implants = _spread_cohort(date(2020, 1, 1), swinging)
    for method in FIG2_METHODS:
        payload = fig2_payload(dailies, labels, implants, fill_mode=fill_mode, method=method.id)
        for panel in payload["panels"]:
            for band in panel["bands"]:
                assert all(day >= 91 for day in band["sig_days"]), (method.id, band["band"])
        if method.id == "weekly_welch":
            assert _theta_intra(payload)["first_sig_day"] == 91


def test_fig2_baseline_ends_follow_patient_ids_across_panels():
    implant = date(2020, 1, 1)
    other_bands = [band for band in FIG2_BANDS if band != "Theta (4-8Hz)"]
    late_rows = [
        {"date": implant + timedelta(days=day), "PLV_Band": band, "PLV_Intra": value, "PLV_Inter": value}
        for day, value in [(300, 1.0), (330, 1.0), (360, 1.0), (391, 2.0), (398, 2.0)]
        for band in other_bands
    ]
    dailies = {"late": pd.DataFrame(late_rows).set_index("date")}
    later = {"r1": 2.0, "r2": 2.2, "r3": 1.9, "n1": 1.0, "n2": 1.1, "n3": 0.95}
    for pid, value in later.items():
        dailies[pid] = _daily_at(implant, [(0, 1.0), (30, 1.0), (60, 1.0), (91, value), (98, value)])
    labels = _fig2_labels(
        list(dailies), ["Responders"] * 4 + ["Non Responders"] * 3
    )
    implants = {pid: implant for pid in dailies}
    payload = fig2_payload(dailies, labels, implants, method="weekly_welch")
    assert payload["included_patients"][0] == "late"
    theta = _theta_intra(payload)
    assert "late" not in {row["patient_id"] for row in theta["patients"]}
    assert theta["first_sig_day"] == 91
    assert theta["sig_days"] == [91, 98]


def _daily_by_band(implant, rows_by_band):
    rows = [
        {
            "date": implant + timedelta(days=day),
            "PLV_Band": band,
            "PLV_Intra": value,
            "PLV_Inter": value,
        }
        for band, day_values in rows_by_band.items()
        for day, value in day_values
    ]
    return pd.DataFrame(rows).set_index("date")


def _patient_row(band, pid):
    return next(row for row in band["patients"] if row["patient_id"] == pid)


def test_fig2_baseline_plv_averages_that_bands_rows_in_the_window():
    implant = date(2020, 1, 1)
    theta = "Theta (4-8Hz)"
    # a: t0 is day 10 (set by the other bands), but theta only starts on day 50.
    # Day 100 sits on the exclusive window end, so it is not averaged.
    a_other = [(10, 1.0), (40, 1.0), (70, 1.0), (100, 2.0), (107, 2.0)]
    a_theta = [(50, 3.0), (70, 5.0), (100, 9.0), (107, 9.0)]
    dailies = {
        "a": _daily_by_band(
            implant, {band: a_theta if band == theta else a_other for band in FIG2_BANDS}
        ),
        "b": _daily_at(implant, [(0, 1.0), (30, 1.0), (60, 1.0), (91, 2.0), (98, 2.0)]),
    }
    labels = _fig2_labels(["a", "b"], ["Responders", "Non Responders"])
    implants = {pid: implant for pid in dailies}
    payload = fig2_payload(dailies, labels, implants)
    json.dumps(payload, allow_nan=False)
    intra = next(p for p in payload["panels"] if p["metric"] == "PLV_Intra")
    by_band = {row["band"]: row for row in intra["bands"]}
    assert all(row["baseline_windows"] == {"a": [10, 100], "b": [0, 90]} for row in by_band.values())
    assert _patient_row(by_band[theta], "a")["baseline_plv"] == pytest.approx(4.0)
    assert _patient_row(by_band[theta], "b")["baseline_plv"] == pytest.approx(1.0)
    other = next(band for band in FIG2_BANDS if band != theta)
    assert _patient_row(by_band[other], "a")["baseline_plv"] == pytest.approx(1.0)


def _late_cohort(implant, late_days):
    dailies = {
        pid: _daily_at(implant, [(0, 1.0), (30, 1.0), (60, 1.0), (91, value), (98, value), (105, value)])
        for pid, value in {"r1": 2.0, "r2": 2.2, "n1": 1.0, "n2": 1.1}.items()
    }
    dailies["late"] = _daily_at(
        implant, [(late_days, 1.0), (late_days + 30, 1.0), (late_days + 60, 1.0), (late_days + 91, 2.0), (late_days + 98, 2.0)]
    )
    labels = _fig2_labels(list(dailies), ["Responders"] * 2 + ["Non Responders"] * 2 + ["Responders"])
    return dailies, labels, {pid: implant for pid in dailies}


def test_fig2_baseline_window_lists_a_patient_whose_window_is_beyond_the_plot():
    dailies, labels, implants = _late_cohort(date(2020, 1, 1), 759)
    off = fig2_payload(dailies, labels, implants)
    windows = _theta_intra(off)["baseline_windows"]
    assert windows["late"] == [759, 849]
    assert {pid: windows[pid] for pid in ("r1", "n2")} == {"r1": [0, 90], "n2": [0, 90]}
    assert set(windows) == set(off["included_patients"])
    assert "late" not in {row["patient_id"] for row in _theta_intra(off)["patients"]}

    line = fig2_payload(dailies, labels, implants, fill_mode="line")
    assert _theta_intra(line)["baseline_windows"] == windows
    row = _patient_row(_theta_intra(line), "late")
    assert row["baseline_plv"] == pytest.approx(1.0)
    assert all(row["imputed"])


def _ladder_cohort(implant, p_points):
    dailies = {
        "p": _daily_at(implant, p_points),
        "q": _daily_at(implant, [(0, 1.0), (30, 1.0), (60, 1.0), (91, 2.0), (98, 2.0)]),
    }
    labels = _fig2_labels(["p", "q"], ["Responders", "Non Responders"])
    return dailies, labels, {pid: implant for pid in dailies}


def _ladder_theta_row(p_points, baseline):
    payload = fig2_payload(*_ladder_cohort(date(2020, 1, 1), p_points), baseline=baseline)
    theta = _theta_intra(payload)
    return theta, _patient_row(theta, "p")


_LATE_FLAT_POINTS = [(200, 1.0), (230, 1.5), (260, 0.5), (291, 1.4), (298, 0.6), (330, 1.0)]
_LATE_STEEP_POINTS = [(200, 1.0), (215, 1.4), (230, 2.0), (260, 3.0), (291, 4.0), (320, 5.0)]
_SKIP_GUARD_POINTS = [(3, 1.9), (9, 1.9), (40, 1.0), (55, 1.9)] + [
    (300 + 10 * k, 3.0 + 0.3 * k) for k in range(20)
]


def test_fig2_baseline_default_is_the_first_90_recording_days():
    dailies, labels, implants = _spread_cohort(date(2020, 1, 1))
    default = fig2_payload(dailies, labels, implants, method="weekly_welch")
    named = fig2_payload(
        dailies, labels, implants, method="weekly_welch", baseline="first_90_recording_days"
    )
    assert FIG2_DEFAULT_BASELINE == "first_90_recording_days"
    assert default == named
    assert default["baseline_mode"] == "first_90_recording_days"
    assert default["baseline_label"] == FIG2_BASELINE_OPTIONS["first_90_recording_days"].label
    assert default["baseline_step_counts"] == {
        "Responders": {"first_90_recording_days": 4},
        "Non Responders": {"first_90_recording_days": 4},
    }
    row = _patient_row(_theta_intra(default), "r1")
    assert row["baseline_step"] == "first_90_recording_days"
    assert row["baseline_n_days"] == 3
    assert "baseline_days" not in default and "baseline_window" not in default


def test_fig2_ladder_first_month_averages_days_0_to_29():
    theta, row = _ladder_theta_row(
        [(0, 2.0), (8, 4.0), (15, 6.0), (29, 8.0), (30, 100.0), (91, 3.0)], "implant_ladder"
    )
    assert row["baseline_plv"] == pytest.approx(5.0)
    assert row["baseline_step"] == "month"
    assert row["baseline_n_days"] == 4
    assert theta["baseline_windows"]["p"] == [0, 30]


def test_fig2_ladder_skip_ignores_the_first_two_weeks():
    theta, row = _ladder_theta_row(
        [(0, 50.0), (5, 50.0), (13, 50.0), (14, 2.0), (20, 4.0), (28, 6.0), (43, 8.0), (44, 100.0)],
        "implant_ladder_skip14",
    )
    assert row["baseline_plv"] == pytest.approx(5.0)
    assert row["baseline_step"] == "month"
    assert theta["baseline_windows"]["p"] == [14, 44]


def test_fig2_ladder_falls_to_three_months_when_the_first_month_is_thin():
    theta, row = _ladder_theta_row(
        [(0, 2.0), (10, 4.0), (40, 6.0), (70, 8.0), (89, 10.0), (90, 100.0)], "implant_ladder"
    )
    assert row["baseline_plv"] == pytest.approx(6.0)
    assert row["baseline_step"] == "three_months"
    assert row["baseline_n_days"] == 5
    assert theta["baseline_windows"]["p"] == [0, 90]


def test_fig2_ladder_skip_shifts_the_three_month_window_too():
    theta, row = _ladder_theta_row(
        [(0, 50.0), (20, 2.0), (40, 4.0), (100, 6.0), (103, 8.0), (104, 100.0)],
        "implant_ladder_skip14",
    )
    assert row["baseline_plv"] == pytest.approx(5.0)
    assert row["baseline_step"] == "three_months"
    assert theta["baseline_windows"]["p"] == [14, 104]


def test_fig2_ladder_late_starter_gets_the_best_fit_line_over_the_first_month():
    theta, row = _ladder_theta_row(_LATE_FLAT_POINTS, "implant_ladder")
    days, plv = zip(*_LATE_FLAT_POINTS)
    slope, intercept = np.polyfit(days, plv, 1)
    assert row["baseline_plv"] == pytest.approx(float(np.mean(slope * np.arange(30) + intercept)))
    assert row["baseline_step"] == "best_fit"
    assert row["baseline_n_days"] == 0
    assert theta["baseline_windows"]["p"] == [0, 30]


def test_fig2_ladder_guard_uses_the_first_recorded_month_when_the_line_leaves_the_data():
    theta, row = _ladder_theta_row(_LATE_STEEP_POINTS, "implant_ladder")
    assert row["baseline_plv"] == pytest.approx(1.2)
    assert row["baseline_step"] == "first_recorded_month"
    assert row["baseline_n_days"] == 2
    assert theta["baseline_windows"]["p"] == [200, 230]


def test_fig2_ladder_guard_with_skip_starts_at_the_first_recorded_day_after_day_14():
    theta, row = _ladder_theta_row(_SKIP_GUARD_POINTS, "implant_ladder_skip14")
    assert row["baseline_plv"] == pytest.approx(1.45)
    assert row["baseline_step"] == "first_recorded_month"
    assert row["baseline_n_days"] == 2
    assert theta["baseline_windows"]["p"] == [40, 70]


def test_fig2_ladder_uses_one_step_for_every_band_of_a_patient():
    implant = date(2020, 1, 1)
    theta = "Theta (4-8Hz)"
    rows = {
        band: [(0, 2.0), (10, 4.0), (20, 6.0), (40, 8.0)] if band == theta else [(0, 2.0), (40, 8.0)]
        for band in FIG2_BANDS
    }
    dailies = {
        "p": _daily_by_band(implant, rows),
        "q": _daily_at(implant, [(0, 1.0), (30, 1.0), (60, 1.0), (91, 2.0), (98, 2.0)]),
    }
    payload = fig2_payload(
        dailies, _fig2_labels(["p", "q"], ["Responders", "Non Responders"]),
        {pid: implant for pid in dailies}, baseline="implant_ladder",
    )
    for panel in payload["panels"]:
        by_band = {band["band"]: _patient_row(band, "p") for band in panel["bands"]}
        assert {row["baseline_step"] for row in by_band.values()} == {"month"}
        assert by_band[theta]["baseline_n_days"] == 3
        assert {row["baseline_n_days"] for band, row in by_band.items() if band != theta} == {1}


def test_fig2_ladder_counts_each_patient_once_by_step():
    implant = date(2020, 1, 1)
    dailies = {
        "m": _daily_at(implant, [(0, 1.0), (10, 1.0), (20, 1.0), (91, 2.0)]),
        "b": _daily_at(implant, _LATE_FLAT_POINTS),
        "g": _daily_at(implant, _LATE_STEEP_POINTS),
    }
    labels = _fig2_labels(["m", "b", "g"], ["Responders", "Responders", "Non Responders"])
    payload = fig2_payload(
        dailies, labels, {pid: implant for pid in dailies}, baseline="implant_ladder"
    )
    assert payload["baseline_mode"] == "implant_ladder"
    assert payload["baseline_label"] == FIG2_BASELINE_OPTIONS["implant_ladder"].label
    assert payload["baseline_step_counts"] == {
        "Responders": {"month": 1, "best_fit": 1},
        "Non Responders": {"best_fit": 1},
    }


def test_fig2_ladder_never_skips_a_patient_but_a_one_day_band_has_no_baseline():
    implant = date(2020, 1, 1)
    theta = "Theta (4-8Hz)"
    dailies = {
        "late": _daily_by_band(
            implant,
            {band: [(200, 1.0)] if band == theta else _LATE_FLAT_POINTS for band in FIG2_BANDS},
        ),
        "q": _daily_at(implant, [(0, 1.0), (30, 1.0), (60, 1.0), (91, 2.0), (98, 2.0)]),
    }
    labels = _fig2_labels(["late", "q"], ["Responders", "Non Responders"])
    implants = {pid: implant for pid in dailies}
    for option in FIG2_BASELINE_OPTIONS:
        payload = fig2_payload(dailies, labels, implants, baseline=option)
        assert payload["skipped"] == []
        assert payload["included_patients"] == ["late", "q"]
    payload = fig2_payload(dailies, labels, implants, baseline="implant_ladder")
    for panel in payload["panels"]:
        by_band = {band["band"]: band for band in panel["bands"]}
        assert "late" not in {row["patient_id"] for row in by_band[theta]["patients"]}
        assert "late" not in by_band[theta]["baseline_windows"]
        for band, entry in by_band.items():
            if band != theta:
                assert _patient_row(entry, "late")["baseline_step"] == "best_fit"
                assert entry["baseline_windows"]["late"] == [0, 30]


@pytest.mark.parametrize(
    ("baseline", "first_testable", "first_sig_day"),
    [("implant_ladder", 30, 35), ("implant_ladder_skip14", 44, 49)],
)
def test_fig2_markers_skip_the_ladder_window(baseline, first_testable, first_sig_day):
    def swinging(pid, i):
        tilt = 0.02 * i
        later = 2.0 + 0.1 * i if pid.startswith("r") else 1.0 + 0.01 * i
        low, high = (0.5, 1.5) if pid.startswith("r") else (1.5, 0.5)
        if baseline == "implant_ladder":
            return [(0, low + tilt), (10, 1.0), (20, high - tilt), (35, later)]
        return [(0, low), (7, low), (14, low + tilt), (24, 1.0), (34, high - tilt), (50, later)]

    dailies, labels, implants = _spread_cohort(date(2020, 1, 1), swinging)
    for method in FIG2_METHODS:
        payload = fig2_payload(dailies, labels, implants, method=method.id, baseline=baseline)
        for panel in payload["panels"]:
            for band in panel["bands"]:
                assert all(day >= first_testable for day in band["sig_days"]), (method.id, band["band"])
        if method.id == "weekly_welch":
            assert _theta_intra(payload)["first_sig_day"] == first_sig_day


def test_fig2_markers_mask_each_band_to_the_window_its_baseline_used():
    implant = date(2020, 1, 1)
    theta = "Theta (4-8Hz)"
    theta_rows = [(200, 1.0), (215, 1.0), (230, 1.3), (260, 1.3), (290, 1.3), (320, 1.3), (350, 1.3)]
    other_rows = [(200, 1.3), (215, 1.3), (230, 0.7), (260, 1.5), (290, 0.8), (320, 1.6), (350, 0.7), (380, 1.5)]
    dailies = {
        "g": _daily_by_band(
            implant, {band: theta_rows if band == theta else other_rows for band in FIG2_BANDS}
        )
    }
    for pid, later in {"r2": 1.3, "r3": 1.31, "n1": 1.0, "n2": 1.01, "n3": 0.99}.items():
        dailies[pid] = _daily_at(implant, [(0, 1.0), (10, 1.0), (20, 1.0), (35, later)])
    labels = _fig2_labels(list(dailies), ["Responders"] * 3 + ["Non Responders"] * 3)
    payload = fig2_payload(
        dailies, labels, {pid: implant for pid in dailies},
        fill_mode="locf", method="weekly_welch", baseline="implant_ladder",
    )
    intra = next(p for p in payload["panels"] if p["metric"] == "PLV_Intra")
    by_band = {band["band"]: band for band in intra["bands"]}
    assert _patient_row(by_band[theta], "g")["baseline_step"] == "first_recorded_month"
    assert by_band[theta]["baseline_windows"]["g"] == [200, 230]
    assert by_band[theta]["first_sig_day"] == 231
    for band, entry in by_band.items():
        if band != theta:
            assert _patient_row(entry, "g")["baseline_step"] == "best_fit"
            assert entry["baseline_windows"]["g"] == [0, 30]
            assert entry["first_sig_day"] == 196


def test_fig2_patient_raw_y_uses_the_weekly_mean_of_several_recordings():
    implant = date(2020, 1, 1)
    points = [(0, 1.0), (30, 1.0), (60, 1.0), (91, 2.0), (93, 4.0), (98, 2.0)]
    dailies = {pid: _daily_at(implant, points) for pid in ("r1", "r2", "n1", "n2")}
    labels = _fig2_labels(list(dailies), ["Responders"] * 2 + ["Non Responders"] * 2)
    payload = fig2_payload(dailies, labels, {pid: implant for pid in dailies})
    theta = _theta_intra(payload)
    row = _patient_row(theta, "r1")
    assert dict(zip(row["x"], row["raw_y"]))[91] == pytest.approx(3.0)
    group = theta["raw_plv"]["Responders"]
    group_by_x = dict(zip(group["x"], group["y"]))
    # The two Responders are identical, so each patient line equals the group mean.
    for day, value in zip(row["x"], row["raw_y"]):
        assert group_by_x[day] == pytest.approx(value)


def test_fig2_best_fit_gives_raw_y_to_weeks_before_the_baseline_starts():
    implant = date(2020, 1, 1)
    dailies, labels, implants = _late_cohort(implant, 200)
    off_row = _patient_row(_theta_intra(fig2_payload(dailies, labels, implants)), "late")
    line_row = _patient_row(_theta_intra(fig2_payload(dailies, labels, implants, fill_mode="line")), "late")
    assert min(off_row["x"]) >= 196
    assert line_row["x"][0] == 0
    assert line_row["imputed"][0] is True
    assert line_row["raw_y"][0] == pytest.approx(line_row["baseline_plv"] * (1 + line_row["y"][0] / 100))


def test_fig2_reports_each_patients_line_slope_per_year_in_every_fill_mode():
    implant = date(2020, 1, 1)
    # Exactly on PLV = 1 + slope * day, with a point past the plot that the fit still uses.
    days = (0, 30, 60, 91, 98, 400, 800)
    slopes = {"r1": -0.0002, "r2": 0.0, "n1": 0.0005, "n2": 0.001}
    dailies = {pid: _daily_at(implant, [(d, 1.0 + s * d) for d in days]) for pid, s in slopes.items()}
    labels = _fig2_labels(list(dailies), ["Responders"] * 2 + ["Non Responders"] * 2)
    implants = {pid: implant for pid in dailies}

    for mode in ("line", "off", "ma", "locf"):
        payload = fig2_payload(dailies, labels, implants, fill_mode=mode)
        json.dumps(payload, allow_nan=False)
        for pid, slope in slopes.items():
            row = _patient_row(_theta_intra(payload), pid)
            assert row["fit_slope_per_year"] == pytest.approx(slope * 365, abs=1e-9)


def test_fig2_fill_is_mean_of_patient_kernels_not_group_kernel():
    implant = date(2020, 1, 1)
    dailies = {
        "sr1": _daily_at(implant, [(0, 1.0), (30, 1.0), (60, 1.0), (105, 1.0)]),
        "sr2": _daily_at(implant, [(0, 1.0), (30, 1.0), (60, 1.0), (105, 3.0)]),
        "pr1": _daily_plv(implant, later=1.0),
        "pr2": _daily_plv(implant, later=1.0),
    }
    labels = _fig2_labels(
        ["sr1", "sr2", "pr1", "pr2"],
        ["Responders", "Responders", "Non Responders", "Non Responders"],
    )
    implants = {pid: implant for pid in dailies}
    filled = fig2_payload(dailies, labels, implants, fill_gaps=True)
    week = 91
    y = dict(
        zip(
            _theta_intra(filled)["groups"]["Responders"]["x"],
            _theta_intra(filled)["groups"]["Responders"]["y"],
        )
    )
    k1 = _fig2_kernel_week_pct(
        np.array([0, 30, 60, 105]), np.array([1.0, 1.0, 1.0, 1.0]), 1.0
    )[week]
    k2 = _fig2_kernel_week_pct(
        np.array([0, 30, 60, 105]), np.array([1.0, 1.0, 1.0, 3.0]), 1.0
    )[week]
    assert y[week] == pytest.approx((k1 + k2) / 2)


def test_fig2_fill_does_not_extend_past_last_recording():
    implant = date(2020, 1, 1)
    dailies = {
        "sr1": _daily_plv(implant, later=2.0),
        "sr2": _daily_plv(implant, later=2.0),
        "sr3": _daily_at(implant, [(800, 1.0), (830, 1.0), (860, 2.0)]),
        "pr1": _daily_plv(implant, later=1.0),
        "pr2": _daily_plv(implant, later=1.0),
    }
    labels = _fig2_labels(
        ["sr1", "sr2", "sr3", "pr1", "pr2"],
        ["Responders"] * 3 + ["Non Responders"] * 2,
    )
    implants = {pid: implant for pid in dailies}
    recorded = fig2_payload(dailies, labels, implants)
    filled = fig2_payload(dailies, labels, implants, fill_gaps=True)
    rec = _theta_intra(recorded)["groups"]["Responders"]
    fill = _theta_intra(filled)["groups"]["Responders"]
    rec_y = dict(zip(rec["x"], rec["y"]))
    fill_y = dict(zip(fill["x"], fill["y"]))
    for day, value in rec_y.items():
        assert fill_y[day] == value
    idx = fill["x"].index(0)
    assert fill["n_real"][idx] == 2
    assert fill["n_contributing"][idx] == 2
    ma_ids = {row["patient_id"] for row in _theta_intra(filled)["patients"]}
    assert "sr3" not in ma_ids

    lined = fig2_payload(dailies, labels, implants, fill_mode="line")
    line_groups = _theta_intra(lined)["groups"]["Responders"]
    line_idx = line_groups["x"].index(0)
    assert line_groups["n_real"][line_idx] == 2
    assert line_groups["n_contributing"][line_idx] == 3
    by_patient = {row["patient_id"]: row for row in _theta_intra(lined)["patients"]}
    assert "sr3" in by_patient
    assert 0 in by_patient["sr3"]["x"]
    assert by_patient["sr3"]["imputed"][by_patient["sr3"]["x"].index(0)] is True
    expected = _fig2_line_week_pct(
        np.array([800, 830, 860], dtype=float),
        np.array([1.0, 1.0, 2.0]),
        (1.0 + 1.0 + 2.0) / 3.0,
    )[0]
    assert by_patient["sr3"]["y"][by_patient["sr3"]["x"].index(0)] == pytest.approx(
        expected
    )


def test_fig2_fill_one_point_does_not_invent_later_weeks():
    implant = date(2020, 1, 1)
    dailies = {
        "sr1": _daily_at(implant, [(0, 1.0)]),
        "sr2": _daily_plv(implant, later=2.0),
        "sr3": _daily_plv(implant, later=2.0),
        "pr1": _daily_plv(implant, later=1.0),
        "pr2": _daily_plv(implant, later=1.0),
    }
    labels = _fig2_labels(
        ["sr1", "sr2", "sr3", "pr1", "pr2"],
        ["Responders"] * 3 + ["Non Responders"] * 2,
    )
    implants = {pid: implant for pid in dailies}
    filled = fig2_payload(dailies, labels, implants, fill_gaps=True)
    responders = _theta_intra(filled)["groups"]["Responders"]
    later = 91 // 7 * 7
    idx = responders["x"].index(later)
    assert responders["n_real"][idx] == 2
    assert responders["n_contributing"][idx] == 2


def _locf_cohort(sr3_points):
    implant = date(2020, 1, 1)
    dailies = {
        "sr1": _daily_plv(implant, later=2.0),
        "sr2": _daily_plv(implant, later=2.0),
        "sr3": _daily_at(implant, sr3_points),
        "pr1": _daily_plv(implant, later=1.0),
        "pr2": _daily_plv(implant, later=1.0),
    }
    labels = _fig2_labels(
        ["sr1", "sr2", "sr3", "pr1", "pr2"],
        ["Responders"] * 3 + ["Non Responders"] * 2,
    )
    return dailies, labels, {pid: implant for pid in dailies}


def test_fig2_locf_fills_interior_hole_with_previous_recorded_week():
    hole = [(0, 1.0), (30, 1.0), (60, 1.0), (105, 2.0)]
    dailies, labels, implants = _locf_cohort(hole)
    recorded = fig2_payload(dailies, labels, implants)
    filled = fig2_payload(dailies, labels, implants, fill_mode="locf")
    assert filled["fill_mode"] == "locf"
    assert filled["fill_gaps"] is True
    assert filled["fill_span_days"] is None
    theta = _theta_intra(filled)
    week = 91
    fill = theta["groups"]["Responders"]
    fill_y = dict(zip(fill["x"], fill["y"]))
    assert fill_y[week] == pytest.approx((100.0 + 100.0 + 0.0) / 3)
    idx = fill["x"].index(week)
    assert fill["n_real"][idx] == 2
    assert fill["n_contributing"][idx] == 3
    assert fill["imputed"][idx] is True
    sr3 = {row["patient_id"]: row for row in theta["patients"]}["sr3"]
    sr3_idx = sr3["x"].index(week)
    assert sr3["y"][sr3_idx] == pytest.approx(0.0)
    assert sr3["imputed"][sr3_idx] is True
    real_idx = sr3["x"].index(105)
    assert sr3["y"][real_idx] == pytest.approx(100.0)
    assert sr3["imputed"][real_idx] is False

    rec_nr = _theta_intra(recorded)["groups"]["Non Responders"]
    fill_nr = theta["groups"]["Non Responders"]
    fill_nr_y = dict(zip(fill_nr["x"], fill_nr["y"]))
    for day, value in zip(rec_nr["x"], rec_nr["y"]):
        assert fill_nr_y[day] == value
    assert set(rec_nr["x"]).issubset(set(fill_nr["x"]))
    assert len(fill_nr["x"]) > len(rec_nr["x"])
    rec_sr3 = {r["patient_id"]: r for r in _theta_intra(recorded)["patients"]}["sr3"]
    locf_sr3_y = dict(zip(sr3["x"], sr3["y"]))
    for day, value in zip(rec_sr3["x"], rec_sr3["y"]):
        assert locf_sr3_y[day] == value


def test_fig2_locf_does_not_fill_before_first_recording():
    late = [(200, 1.0), (230, 1.0), (260, 1.0), (291, 2.0), (298, 2.0)]
    dailies, labels, implants = _locf_cohort(late)
    theta = _theta_intra(fig2_payload(dailies, labels, implants, fill_mode="locf"))
    sr3 = {row["patient_id"]: row for row in theta["patients"]}["sr3"]
    assert min(sr3["x"]) == 196
    responders = theta["groups"]["Responders"]
    idx = responders["x"].index(0)
    assert responders["n_real"][idx] == 2
    assert responders["n_contributing"][idx] == 2


def test_fig2_locf_carries_last_week_mean_to_end_of_axis():
    last_week = [(0, 1.0), (30, 1.0), (60, 1.0), (91, 2.0), (98, 1.5), (100, 2.5)]
    dailies, labels, implants = _locf_cohort(last_week)
    theta = _theta_intra(fig2_payload(dailies, labels, implants, fill_mode="locf"))
    sr3 = {row["patient_id"]: row for row in theta["patients"]}["sr3"]
    assert max(sr3["x"]) == 714
    carried = [y for x, y in zip(sr3["x"], sr3["y"]) if x > 98]
    assert len(carried) == (714 - 98) // 7
    assert carried == pytest.approx([100.0] * len(carried))
    responders = theta["groups"]["Responders"]
    idx = responders["x"].index(714)
    assert responders["n_real"][idx] == 0
    assert responders["n_contributing"][idx] == 3


def test_fig2_locf_ignores_recordings_after_the_axis():
    base = [(0, 1.0), (30, 1.0), (60, 1.0), (91, 2.0), (98, 2.0)]
    dailies, labels, implants = _locf_cohort(base)
    plain = _theta_intra(fig2_payload(dailies, labels, implants, fill_mode="locf"))
    dailies, labels, implants = _locf_cohort(base + [(800, 5.0)])
    beyond = _theta_intra(fig2_payload(dailies, labels, implants, fill_mode="locf"))
    # The per-patient fit slope uses every recorded day by design, so only it may differ.
    slopes = [
        (a.pop("fit_slope_per_year"), b.pop("fit_slope_per_year"))
        for a, b in zip(plain["patients"], beyond["patients"])
    ]
    assert beyond == plain
    assert any(p != b for p, b in slopes)


def test_paper_viz_page_has_fig2(app_client: TestClient):
    response = app_client.get("/paper_viz")
    assert response.status_code == 200
    assert "Paper Viz" in response.text
    assert 'href="/paper_viz"' in response.text
    assert "Khambati" in response.text
    assert 'id="fig1d-plot-6"' in response.text
    assert 'id="fig1d-plot-12"' in response.text
    assert 'id="fig1d-plot-18"' in response.text
    assert "Fig 1D analog" in response.text
    assert 'id="fig1d-horizon"' not in response.text
    assert "PctChangeInSeizureRate_*mo" in response.text
    assert "ResponderStatus_*mo" in response.text
    assert "LOCF % seizure change" not in response.text
    assert "Pct_Seizure_Reduction_Last_Visit" not in response.text

    assert 'id="fig2-grid"' in response.text
    assert "Fig 2 analog" in response.text
    assert "Weekly percent change in coupling after implant, Responders vs Non Responders." in response.text
    assert "90-calendar-day window" not in response.text
    assert "does not limit the recording timeline" not in response.text
    assert "hidden, not changed" in response.text
    assert "first 90 calendar days" in response.text
    assert "first 90 recording days" not in response.text
    details = response.text.split('<details id="fig2-details"', 1)[1].split("</details>", 1)[0]
    assert 'id="fig2-summary"' in details
    assert 'id="fig2-skipped"' in details
    assert 'id="fig2-status"' in response.text
    assert 'id="fig2-status"' not in details
    assert "#fig2-grid.is-loading" in response.text
    assert "/static/js/components/paper_viz.js?v=26" in response.text
    script = app_client.get("/static/js/components/paper_viz.js")
    assert script.status_code == 200
    assert "Loading plots. The charts below are still the previous result." in script.text
    assert "function openFig2Expand(" in script.text
    assert "fig2-expand-modal" in script.text
    assert 'id="fig2-horizon"' in response.text
    assert "ResponderStatus_*mo" in response.text
    assert 'id="fig2-help-open"' in response.text
    assert 'id="fig2-help-modal"' in response.text
    assert 'id="fig2-patients-modal"' in response.text
    assert 'id="fig2-patients-plot"' in response.text
    assert 'id="fig2-rawplv-modal"' in response.text
    assert 'id="fig2-rawplv-plot"' in response.text
    assert 'id="fig2-rawplv-view"' in response.text
    assert '<option value="patients">Patients</option>' in response.text
    assert "function fig2BaselineBar(" in script.text
    assert 'id="fig2-expand-modal"' in response.text
    assert 'id="fig2-expand-plot"' in response.text
    assert "#fig2-patients-plot,\n#fig2-rawplv-plot,\n#fig2-expand-plot" in response.text
    assert "does brain-wave coupling change differently" in response.text
    assert "What you are looking at" in response.text
    assert "How the y-axis is built" in response.text
    assert "The dropdown (6 / 12 / 18 months)" in response.text
    assert "The P" in response.text
    assert "FDA-style permutation" in response.text
    assert "10,000" in response.text
    assert "not the paper PDF" in response.text
    assert "The red vertical line" in response.text
    assert "independent of the corner" in response.text
    assert "same lead vs other lead" in response.text
    assert "How to read it in one sentence" in response.text
    assert "Why not Super vs Poor" not in response.text
    assert 'id="fig2-fill"' in response.text
    assert "Fill gaps" in response.text
    assert "MA (90 d)" in response.text
    assert "Best fit" in response.text
    assert "per-patient plot shows the filled weeks too" in response.text
    assert 'id="fig2-method"' in response.text
    assert "Uncorrected weekly tests — exploratory; not corrected for multiple weeks" in response.text
    assert "uncorrected t-test" not in response.text
    assert "The red line and the corner <em>P</em> use those" not in response.text
    assert "smallest <em>P</em>" in response.text
    assert "fixed primary method" in response.text
    assert "at least 3 patients" in response.text
    assert "an exact permutation can never reach" in response.text
    assert "The red line and P use those filled weeks too." not in script.text
    assert 'id="fig2-baseline"' in response.text
    assert "The Baseline dropdown" in response.text
    assert "fill modes, methods, or baseline options" in " ".join(response.text.split())
    assert "&baseline=" in script.text
    assert "band.baseline_windows" in script.text
    assert "baseline_step_counts" in script.text
    assert "data.baseline_window" not in script.text

    assert 'id="fig3-scatter"' in response.text
    assert 'id="fig3-horizon"' in response.text
    assert 'value="12" selected' in response.text
    assert "Fig 3 analog" in response.text
    assert 'id="fig3-help-modal"' in response.text
    assert "does how a person’s brain coupling is changing" in response.text
    assert "Each dot is one person." in response.text
    assert "Four stems: theta, alpha, beta, gamma." in response.text
    assert "gray band" in response.text
    assert "Binomial_Prediction_Horizon.pkl" not in response.text
    assert "IEA_Network" not in response.text

    assert 'id="fig4-dose"' in response.text
    assert 'id="fig4-r2"' in response.text
    assert 'id="fig4-heatmap"' in response.text
    assert 'id="fig4-help-modal"' in response.text
    assert 'id="fig4-patient"' in response.text


def test_fig2_method_options_match_backend_table(app_client: TestClient):
    html = app_client.get("/paper_viz").text
    select = re.search(r'<select id="fig2-method"[^>]*>(.*?)</select>', html, re.S).group(1)
    options = re.findall(r'<option value="([^"]+)"( selected)?>([^<]+)</option>', select)
    assert [(value, unescape(text)) for value, _sel, text in options] == [
        (method.id, method.label) for method in FIG2_METHODS
    ]
    assert [value for value, sel, _text in options if sel] == [FIG2_DEFAULT_METHOD]

    b_select = re.search(r'<select id="fig2-baseline"[^>]*>(.*?)</select>', html, re.S).group(1)
    b_options = re.findall(r'<option value="([^"]+)"( selected)?>([^<]+)</option>', b_select)
    assert [(value, unescape(text)) for value, _sel, text in b_options] == [
        (option_id, option.label) for option_id, option in FIG2_BASELINE_OPTIONS.items()
    ]
    assert [value for value, sel, _text in b_options if sel] == [FIG2_DEFAULT_BASELINE]
    assert html.index('id="fig2-horizon"') < html.index('id="fig2-baseline"') < html.index('id="fig2-fill"')


def _ten_vs_nine():
    implant = date(2020, 1, 1)
    ids = [f"r{i}" for i in range(10)] + [f"n{i}" for i in range(9)]
    dailies = {pid: _daily_plv(implant, later=1.0 + 0.1 * i) for i, pid in enumerate(ids)}
    return dailies, _fig2_labels(ids, ["Responders"] * 10 + ["Non Responders"] * 9), {
        pid: implant for pid in ids
    }


def test_api_paper_viz_fig2_method(app_client: TestClient, monkeypatch):
    seen = {}

    def fake_load_fig2_payload(
        horizon_months=12,
        fill_gaps=False,
        fill_mode=None,
        method=FIG2_DEFAULT_METHOD,
        baseline=FIG2_DEFAULT_BASELINE,
    ):
        seen["method"] = method
        if method == "cluster_welch" and horizon_months == 18:
            dailies, labels, implants = _ten_vs_nine()
            return fig2_payload(dailies, labels, implants, method=method)
        spec = parse_fig2_method(method)
        return {"figure": "2 analog", **spec.metadata(), "panels": []}

    monkeypatch.setattr("web_v2.routers.views.load_fig2_payload", fake_load_fig2_payload)
    default = app_client.get("/api/paper_viz/fig2")
    assert default.status_code == 200
    assert seen["method"] == "weekly_rank_sum"
    assert default.json()["test_method"] == "weekly_rank_sum"
    for method in FIG2_METHODS:
        response = app_client.get(f"/api/paper_viz/fig2?fill=line&method={method.id}")
        assert response.status_code == 200
        assert seen["method"] == method.id
        assert response.json()["test_method_label"] == method.label
    bad = app_client.get("/api/paper_viz/fig2?method=bogus")
    assert bad.status_code == 400
    assert "cluster_welch" in bad.json()["detail"]
    capped = app_client.get("/api/paper_viz/fig2?horizon=18&method=cluster_welch")
    assert capped.status_code == 400
    assert "92378" in capped.json()["detail"]


def test_api_paper_viz_fig2(app_client: TestClient, monkeypatch):
    seen = {}

    def fake_load_fig2_payload(
        horizon_months=12,
        fill_gaps=False,
        fill_mode=None,
        method=FIG2_DEFAULT_METHOD,
        baseline=FIG2_DEFAULT_BASELINE,
    ):
        seen["horizon_months"] = horizon_months
        seen["fill_mode"] = fill_mode
        return {
            "figure": "2 analog",
            "horizon_months": horizon_months,
            "fill_gaps": fill_mode not in (None, "off"),
            "fill_mode": fill_mode or "off",
            "included_patients": ["1"],
            "panels": [],
        }

    monkeypatch.setattr(
        "web_v2.routers.views.load_fig2_payload",
        fake_load_fig2_payload,
    )
    response = app_client.get("/api/paper_viz/fig2?horizon=6")
    assert response.status_code == 200
    assert response.json()["figure"] == "2 analog"
    assert response.json()["horizon_months"] == 6
    assert seen["horizon_months"] == 6
    assert seen["fill_mode"] == "off"

    filled = app_client.get("/api/paper_viz/fig2?horizon=12&fill=1")
    assert filled.status_code == 200
    assert filled.json()["fill_mode"] == "ma"
    assert seen["fill_mode"] == "ma"

    lined = app_client.get("/api/paper_viz/fig2?fill=line")
    assert lined.status_code == 200
    assert lined.json()["fill_mode"] == "line"
    assert seen["fill_mode"] == "line"

    locf = app_client.get("/api/paper_viz/fig2?fill=locf")
    assert locf.status_code == 200
    assert locf.json()["fill_mode"] == "locf"
    assert seen["fill_mode"] == "locf"

    bad = app_client.get("/api/paper_viz/fig2?fill=yes")
    assert bad.status_code == 400


def test_api_paper_viz_fig2_baseline(app_client: TestClient, monkeypatch):
    seen = {}

    def fake_load_fig2_payload(
        horizon_months=12,
        fill_gaps=False,
        fill_mode=None,
        method=FIG2_DEFAULT_METHOD,
        baseline=FIG2_DEFAULT_BASELINE,
    ):
        seen["baseline"] = baseline
        dailies, labels, implants = _ten_vs_nine()
        return fig2_payload(dailies, labels, implants, method="weekly_welch", baseline=baseline)

    monkeypatch.setattr("web_v2.routers.views.load_fig2_payload", fake_load_fig2_payload)
    default = app_client.get("/api/paper_viz/fig2")
    assert default.status_code == 200
    assert seen["baseline"] == "first_90_recording_days"
    assert default.json()["baseline_mode"] == "first_90_recording_days"
    ladder = app_client.get("/api/paper_viz/fig2?baseline=implant_ladder")
    assert ladder.status_code == 200
    assert seen["baseline"] == "implant_ladder"
    assert ladder.json()["baseline_mode"] == "implant_ladder"
    bad = app_client.get("/api/paper_viz/fig2?baseline=bogus")
    assert bad.status_code == 400
    assert "implant_ladder_skip14" in bad.json()["detail"]


def _fig3_bundle():
    perf = pd.DataFrame(
        [
            {
                "Model_Group": "All",
                "predictor_set": "IEA",
                "Months_Elapsed": 12,
                "nobs": 2,
                "r2_true": 0.5,
                "p_r2_cell": 0.04,
                "status": "fitted",
            },
            {
                "Model_Group": "All",
                "predictor_set": "IEA_Network",
                "Months_Elapsed": 9,
                "nobs": 4,
                "r2_true": 0.2,
                "p_r2_cell": 0.4,
                "status": "fitted",
            },
        ]
    )
    pred = pd.DataFrame(
        {
            "Patient_ID": ["a", "b"],
            "predictor_set": ["IEA_Network", "IEA_Network"],
            "Months_Elapsed": [9, 9],
            "observed": [0.5, 1.0],
            "predicted": [0.4, 0.8],
        }
    )
    coef = pd.DataFrame(
        {
            "predictor_set": ["IEA_Network"],
            "Months_Elapsed": [9],
            "parameter": ["Theta_Slope"],
            "z": [1.5],
            "p_two_sided_cell": [0.03],
        }
    )
    null = pd.DataFrame(
        {
            "predictor_set": ["IEA", "IEA"],
            "Months_Elapsed": [12, 12],
            "r2": [0.0, 0.1],
        }
    )
    return {
        "schema_version": 4,
        "outcomes": {12: {
            "performance": perf,
            "predictions": pred,
            "coefficients": coef,
            "null_performance": null,
        }},
    }


def test_fig3_payload_pooled_all_month12_iea_only():
    payload = fig3_payload(_fig3_bundle())
    assert payload["figure"] == "3 analog"
    assert payload["model_group"] == "All"
    assert [s["predictor_set"] for s in payload["scatters"]] == ["IEA_Network"]
    assert payload["scatters"][0]["month"] == 9
    assert payload["scatters"][0]["is_primary"] is False
    assert payload["scatters"][0]["observed_pct"] == [50.0, 100.0]
    theta = payload["coefs"][0]["weights"][0]
    assert theta["parameter"] == "Theta conn."
    assert theta["z_display"] == 1.5
    assert theta["significant"] is True
    assert any("peak" in n.lower() or "month-12" in n for n in payload["notes"])
    assert {s["predictor_set"] for s in payload["r2_series"]} == {"IEA", "IEA_Network"}


def test_load_fig3_payload_reads_the_run_under_the_current_data_root(monkeypatch, tmp_path):
    # bug: Fig 3 opened LATEST.json's absolute run_dir, which pointed into another data folder
    run_id = "v4_0123456789abcdef_000000000000"
    prediction = tmp_path / "rns_net_reorg" / "prediction"
    run_dir = prediction / "runs" / run_id
    run_dir.mkdir(parents=True)
    pd.to_pickle(_fig3_bundle(), run_dir / "Binomial_Prediction_Horizon.pkl")
    stale_dir = tmp_path / "old_data_root" / "runs" / run_id
    (prediction / "LATEST.json").write_text(
        json.dumps({"run_id": run_id, "run_dir": str(stale_dir)}), encoding="utf-8"
    )
    monkeypatch.setattr("web_v2.paper_viz.DATA_ROOT", tmp_path)

    payload = load_fig3_payload()

    assert payload["run_id"] == run_id
    assert payload["artifact"] == str(run_dir / "Binomial_Prediction_Horizon.pkl")
    assert payload["figure"] == "3 analog"


def test_api_paper_viz_fig3(app_client: TestClient, monkeypatch):
    monkeypatch.setattr(
        "web_v2.routers.views.load_fig3_payload",
        lambda horizon_months=12: {"figure": "3 analog", "scatters": [], "horizon_months": horizon_months},
    )
    response = app_client.get("/api/paper_viz/fig3")
    assert response.status_code == 200
    assert response.json()["figure"] == "3 analog"
    assert response.json()["horizon_months"] == 12
    for horizon in (6, 18):
        response = app_client.get(f"/api/paper_viz/fig3?horizon_months={horizon}")
        assert response.json()["horizon_months"] == horizon
    assert app_client.get("/api/paper_viz/fig3?horizon_months=bad").status_code == 422


def test_api_fig3_rejects_unsupported_horizon(app_client: TestClient):
    response = app_client.get("/api/paper_viz/fig3?horizon_months=9")
    assert response.status_code == 400
    assert "6, 12, or 18" in response.json()["detail"]


def test_fig3_target_selection_and_legacy_rejection():
    with pytest.raises(ValueError, match="Rerun Step 8"):
        fig3_payload({"schema_version": 3})
    with pytest.raises(ValueError, match="6, 12, or 18"):
        fig3_payload({}, horizon_months=9)
    perf = pd.DataFrame([{
        "predictor_set": "IEA_Network", "Months_Elapsed": 6,
        "status": "fitted", "r2_true": 0.3, "nobs": 10,
    }])
    predictions = pd.DataFrame({
        "predictor_set": ["IEA_Network"], "Months_Elapsed": [6],
        "Patient_ID": ["a"], "observed": [0.5], "predicted": [0.4],
    })
    coefficients = pd.DataFrame(columns=["predictor_set", "Months_Elapsed"])
    target = {"performance": perf, "predictions": predictions, "coefficients": coefficients}
    empty = {"performance": perf.iloc[:0], "predictions": predictions.iloc[:0], "coefficients": coefficients}
    bundle = {"schema_version": 4, "outcomes": {6: target, 12: empty, 18: empty}}
    selected = fig3_payload(bundle, 6)
    assert selected["horizon_months"] == 6
    assert selected["analysis_designation"] == "secondary descriptive"
    assert selected["scatters"][0]["is_endpoint"]
    assert not selected["scatters"][0]["is_primary"]
    assert selected["scatters"][0]["observed_pct"] == [50]
    assert selected["outcome_column"] == "PctChangeInSeizureRate_6mo"
    assert fig3_payload(bundle)["scatters"] == []
    assert fig3_payload(bundle, 18)["scatters"] == []
    perf.loc[:, "Months_Elapsed"] = 12
    with pytest.raises(ValueError, match="invalid recording windows"):
        fig3_payload(bundle, 6)


def _daily_fig4(n_days=10):
    idx = pd.TimedeltaIndex([pd.Timedelta(days=i) for i in range(n_days)])
    frame = pd.DataFrame(
        {
            "Tx_Current_Dose": [1.0] * n_days,
            "Fac_0": [float(i) for i in range(n_days)],
            "Fac_1": [float(2 * i) for i in range(n_days)],
            "Fac_2": [float(3 * i) for i in range(n_days)],
            "LL_mean": [float(i + 1) for i in range(n_days)],
        },
        index=idx,
    )
    frame.index.name = "time_since_implant"
    return frame


def _glm_frame_fig4(pid, windows, true_r2, perm_r2s, true_betas, perm_betas):
    rows = []
    for window in windows:
        rows.append(
            {
                "patient_id": pid,
                "cumulative_days": window,
                "is_permuted": False,
                "permutation_index": 0,
                "r2": true_r2[window],
                "beta_Fac_0": true_betas[0],
                "beta_Fac_1": true_betas[1],
                "beta_Fac_2": true_betas[2],
                "beta_LL_CoVR": true_betas[3],
            }
        )
        for perm_i, (r2_val, betas) in enumerate(
            zip(perm_r2s[window], perm_betas[window]), start=1
        ):
            rows.append(
                {
                    "patient_id": pid,
                    "cumulative_days": window,
                    "is_permuted": True,
                    "permutation_index": perm_i,
                    "r2": r2_val,
                    "beta_Fac_0": betas[0],
                    "beta_Fac_1": betas[1],
                    "beta_Fac_2": betas[2],
                    "beta_LL_CoVR": betas[3],
                }
            )
    return pd.DataFrame.from_records(rows)


def _labels_fig4():
    return pd.DataFrame(
        {
            "Patient ID": ["sr1", "pr1", "ir1"],
            "Responder_Type": ["SR", "PR", "IR"],
        }
    )


def _glms_fig4():
    windows = [0, 1, 7]
    perm_r2s = {w: [0.01, 0.05, 0.02] for w in windows}
    glms = {
        "sr1": _glm_frame_fig4(
            "sr1",
            windows,
            {0: 0.3, 1: 0.35, 7: 0.4},
            perm_r2s,
            (3.0, 1.0, 2.0, 0.5),
            {w: [(0.0, 0.0, 0.0, 0.0), (0.1, 0.1, 0.1, 0.1), (-0.1, -0.1, -0.1, -0.1)] for w in windows},
        ),
        "pr1": _glm_frame_fig4(
            "pr1",
            windows,
            {0: 0.1, 1: 0.12, 7: 0.15},
            perm_r2s,
            (3.0, 1.0, 2.0, 0.5),
            {w: [(0.0, 0.0, 0.0, 0.0), (0.1, 0.1, 0.1, 0.1), (-0.1, -0.1, -0.1, -0.1)] for w in windows},
        ),
        "ir1": _glm_frame_fig4(
            "ir1",
            windows,
            {0: 0.2, 1: 0.2, 7: 0.2},
            perm_r2s,
            (3.0, 1.0, 2.0, 0.5),
            {w: [(0.0, 0.0, 0.0, 0.0), (0.1, 0.1, 0.1, 0.1), (-0.1, -0.1, -0.1, -0.1)] for w in windows},
        ),
    }
    return glms, windows


def test_fig4_panel_b_unnormalized_wce_and_minmax():
    import numpy as np

    from rns_net_reorg.modeling.glm_poisson import weighted_cumulative_dose

    daily = _daily_fig4(10)
    panel = fig4_panel_b(daily)
    assert panel["tau_days"] == 180
    assert panel["x_max"] == 1000
    assert panel["days"] == list(range(10))
    expected_last = float(np.sum(np.exp(-np.arange(10) / 180.0)))
    assert panel["tx_wce"][-1] == pytest.approx(expected_last)
    normalized = weighted_cumulative_dose(np.ones(10), 180)
    assert panel["tx_wce"][-1] > normalized[-1] * 10
    for key in ("fac_0", "fac_1", "fac_2", "ll_mean"):
        finite = [v for v in panel[key] if v is not None]
        assert finite
        assert min(finite) >= 0.0
        assert max(finite) <= 1.0


def test_fig4_panels_cd_max_perm_sem_fda_and_heatmap_sort():
    glms, windows = _glms_fig4()
    out = fig4_panels_cd(glms, _labels_fig4())
    panel_c = out["panel_c"]
    panel_d = out["panel_d"]
    assert panel_c["windows"] == windows
    assert panel_c["log_x"][0] == 0.0
    # Chance uses the per-patient max of the 100 (here 3) permutations.
    assert panel_c["groups"]["chance"]["mean"] == pytest.approx([0.05, 0.05, 0.05])
    assert set(panel_c["groups"]) == {"SR", "PR", "chance"}
    sr_mean = panel_c["groups"]["SR"]["mean"]
    pr_mean = panel_c["groups"]["PR"]["mean"]
    assert sr_mean[2] > pr_mean[2]
    assert panel_c["groups"]["SR"]["sem"][2] is None
    assert panel_c["groups"]["chance"]["sem"][2] is not None
    for entry in panel_c["wilcoxon"]:
        assert "p_value" in entry
        assert isinstance(entry["starred"], bool)
    fda = panel_c["fda"]
    assert fda["n_permutations"] == 1000
    assert fda["seed"] == 0
    assert fda["p_value"] is not None
    assert 0.0 <= fda["p_value"] <= 1.0
    assert fda["true_diff"] is not None and fda["true_diff"] > 0
    # Heatmap: 4 rows x 3 windows, LL last, factor rows sorted ascending.
    assert panel_d["row_labels"] == ["Factor 1", "Factor 2", "Factor 3", "Line-length"]
    assert len(panel_d["values"]) == 4
    assert all(len(row) == len(windows) for row in panel_d["values"])
    for col in range(len(windows)):
        fac_col = [panel_d["values"][r][col] for r in range(3)]
        assert all(v is not None for v in fac_col)
        assert fac_col == sorted(fac_col)
        assert panel_d["values"][3][col] is not None


def test_fig4_payload_assembles():
    daily = _daily_fig4(6)
    glms, _ = _glms_fig4()
    patients_4b = [
        {"patient_id": "sr1", "responder_type": "SR"},
        {"patient_id": "pr1", "responder_type": "PR"},
    ]
    payload = fig4_payload("sr1", daily, glms, _labels_fig4(), patients_4b)
    assert payload["figure"] == "4 analog"
    assert payload["selected_patient_id"] == "sr1"
    assert payload["panel_b"]["patient_id"] == "sr1"
    assert payload["panel_c"]["windows"]
    assert payload["panel_d"]["values"]
    assert payload["notes"]


def test_api_paper_viz_fig4_forwards_patient_id(app_client: TestClient, monkeypatch):
    seen = {}

    def fake_loader(patient_id=None):
        seen["patient_id"] = patient_id
        return {"figure": "4 analog", "selected_patient_id": patient_id}

    monkeypatch.setattr("web_v2.routers.views.load_fig4_payload", fake_loader)
    response = app_client.get("/api/paper_viz/fig4?patient_id=abc")
    assert response.status_code == 200
    assert response.json()["figure"] == "4 analog"
    assert seen["patient_id"] == "abc"
    response = app_client.get("/api/paper_viz/fig4")
    assert response.status_code == 200
    assert seen["patient_id"] is None


def _write_patient_plv(path, implant, montage_by_day):
    """Write a tiny PLV.Pre_Trigger file: one clip per (day after implant, channel labels)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    freqs = np.arange(4.0, 100.0, 4.0)
    days = sorted(montage_by_day)
    np.savez(
        path,
        signal=np.full((len(days), freqs.size, 6), 0.5),
        freqs=freqs,
        clip_filename=np.array([f"c{day}.dat" for day in days]),
        clip_timestamp=np.array(
            [f"{implant + timedelta(days=day)} 12:00:00" for day in days]
        ),
        channel_label=np.array([montage_by_day[day] for day in days]),
    )


def test_load_fig2_payload_warns_on_mixed_montage_in_window(tmp_path, monkeypatch, caplog):
    # SH-11: Fig 2 pairs channels by position, so a montage change inside days 0-720 must not pass silently
    implant = date(2022, 1, 1)
    old = ["A1 - A2", "A3 - A4", "B1 - B2", "B3 - B4"]
    new = ["A1 - A2", "A3 - A4", "C1 - C2", "C3 - C4"]
    _write_patient_plv(tmp_path / "mixed" / "plv.npz", implant, {0: old, 10: new, 20: new})
    _write_patient_plv(tmp_path / "late" / "plv.npz", implant, {0: old, 10: old, 800: new})
    monkeypatch.setattr("web_v2.paper_viz.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(
        "web_v2.paper_viz.patient_plv_path",
        lambda pid, _epoch, despiked: tmp_path / pid / "plv.npz",
    )
    monkeypatch.setattr("web_v2.paper_viz.load_outcome_labels", lambda: pd.DataFrame())
    monkeypatch.setattr("web_v2.paper_viz.get_patient_implant_date", lambda _pid: implant)
    monkeypatch.setattr("web_v2.paper_viz.fig2_payload", lambda dailies, *_a, **_k: sorted(dailies))

    with caplog.at_level("WARNING", logger="web_v2.paper_viz"):
        assert load_fig2_payload() == ["late", "mixed"]

    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "patient mixed has 2 montages" in warnings[0]
