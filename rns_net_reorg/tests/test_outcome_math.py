"""Edge-case tests for rns_net_reorg.io.outcome_math."""

from __future__ import annotations

import math

import pytest

from rns_net_reorg.io.outcome_math import (
    HORIZONS,
    NON_RESPONDER_LABEL,
    RESPONDER_LABEL,
    assign_responder_labels,
    pct_change,
)


@pytest.mark.parametrize(
    "value, baseline",
    [
        pytest.param(None, 10.0, id="none_value"),
        pytest.param(5.0, None, id="none_baseline"),
        pytest.param(5.0, 0.0, id="zero_baseline"),
        pytest.param(5.0, -2.0, id="negative_baseline"),
        pytest.param(math.nan, 10.0, id="nan_value"),
        pytest.param(math.inf, 10.0, id="pos_inf_value"),
        pytest.param(-math.inf, 10.0, id="neg_inf_value"),
    ],
)
def test_pct_change_returns_none_for_invalid_inputs(value, baseline):
    assert pct_change(value, baseline) is None


def test_pct_change_infinite_baseline_returns_nan():
    # Pinned current behavior: (10 - inf) / inf * 100 -> NaN; real baselines are finite.
    assert math.isnan(pct_change(10.0, math.inf))


def test_pct_change_finite_values():
    assert pct_change(5.0, 10.0) == pytest.approx(-50.0)
    assert pct_change(15.0, 10.0) == pytest.approx(50.0)
    assert pct_change(0.0, 10.0) == pytest.approx(-100.0)


def test_assign_responder_labels_30pct_tails_across_horizons():
    patients = [
        {
            "patient_id": f"p{i:02d}",
            "pct_change_6mo": float(-90 + 20 * i),
            "pct_change_12mo": float(90 - 20 * i),
            "pct_change_18mo": float(-50 + 10 * i),
        }
        for i in range(10)
    ]
    assign_responder_labels(patients)

    # 10 ranked -> floor(0.3 * 10) = 3 Responders (lowest pct_change), 3 Non Responders (highest).
    for month in (6, 18):
        labels = [p[f"responder_{month}mo"] for p in patients]
        assert labels[:3] == [RESPONDER_LABEL] * 3
        assert labels[3:7] == [None] * 4
        assert labels[7:] == [NON_RESPONDER_LABEL] * 3

    # 12mo is reversed in pct_change order.
    labels_12 = [p["responder_12mo"] for p in patients]
    assert labels_12[:3] == [NON_RESPONDER_LABEL] * 3
    assert labels_12[3:7] == [None] * 4
    assert labels_12[7:] == [RESPONDER_LABEL] * 3


def test_assign_responder_labels_excludes_nan_from_ranking():
    # 4 finite patients (floor(0.3 * 4) = 1 per tail) + 6 NaN patients (if counted, k would be 3).
    patients = [
        {"patient_id": f"f{i}", "pct_change_6mo": val, "pct_change_12mo": val, "pct_change_18mo": val}
        for i, val in enumerate([-80.0, -20.0, 10.0, 60.0])
    ] + [
        {"patient_id": f"n{i}", "pct_change_6mo": math.nan, "pct_change_12mo": math.nan, "pct_change_18mo": math.nan}
        for i in range(6)
    ]
    assign_responder_labels(patients)

    for month in HORIZONS:
        key = f"responder_{month}mo"
        assert [p[key] for p in patients[:4]] == [RESPONDER_LABEL, None, None, NON_RESPONDER_LABEL]
        assert all(p[key] is None for p in patients[4:])


def test_assign_responder_labels_fewer_than_four_ranked_all_none():
    patients = [
        {"patient_id": f"p{i}", "pct_change_6mo": float(i), "pct_change_12mo": float(i), "pct_change_18mo": float(i)}
        for i in range(3)
    ]
    assign_responder_labels(patients)

    for month in HORIZONS:
        assert all(p[f"responder_{month}mo"] is None for p in patients)
