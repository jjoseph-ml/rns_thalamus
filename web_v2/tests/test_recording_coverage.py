from datetime import date

import pandas as pd
from fastapi.testclient import TestClient

from web_v2.recording_coverage import coverage_payload, load_coverage_payload


def _catalog(rows):
    return pd.DataFrame(rows)


def _labels(rows):
    return pd.DataFrame(rows)


def test_coverage_payload_uses_days_from_implant_not_calendar():
    implant = date(2020, 1, 1)
    catalogs = {
        "p1": _catalog(
            [
                {
                    "ECoG trigger": "Scheduled",
                    "Raw UTC Timestamp": "2020-01-01T18:00:00+00:00",
                },
                {
                    "ECoG trigger": "Scheduled",
                    "Raw UTC Timestamp": "2020-01-06T18:00:00+00:00",
                },
            ]
        )
    }
    labels = _labels(
        [{"Patient ID": "p1", "Localization": "Thalamic"}]
    )
    payload = coverage_payload(catalogs, {"p1": implant}, labels)
    patient = payload["patients"][0]
    assert patient["implant_date"] == "2020-01-01"
    assert patient["last_day"] == 5
    assert patient["covered"] == [{"start": 0, "end": 0}, {"start": 5, "end": 5}]
    assert patient["gaps"] == [{"start": 1, "end": 4}]
    assert payload["x_max"] == 5


def test_coverage_payload_detects_interior_gap():
    implant = date(2020, 1, 1)
    catalogs = {
        "p1": _catalog(
            [
                {
                    "ECoG trigger": "Scheduled",
                    "Raw UTC Timestamp": "2020-01-01T18:00:00+00:00",
                },
                {
                    "ECoG trigger": "Long_Episode",
                    "Raw UTC Timestamp": "2020-01-02T18:00:00+00:00",
                },
                {
                    "ECoG trigger": "Scheduled",
                    "Raw UTC Timestamp": "2020-01-03T18:00:00+00:00",
                },
            ]
        )
    }
    labels = _labels([{"Patient ID": "p1", "Localization": "Thalamic"}])
    payload = coverage_payload(catalogs, {"p1": implant}, labels)
    patient = payload["patients"][0]
    assert patient["covered"] == [{"start": 0, "end": 2}]
    assert patient["gaps"] == []
    assert patient["n_gap_days"] == 0


def test_coverage_payload_days_after_last_clip_are_not_gaps():
    implant = date(2020, 1, 1)
    catalogs = {
        "a": _catalog(
            [
                {
                    "ECoG trigger": "Scheduled",
                    "Raw UTC Timestamp": "2020-01-01T18:00:00+00:00",
                }
            ]
        ),
        "b": _catalog(
            [
                {
                    "ECoG trigger": "Scheduled",
                    "Raw UTC Timestamp": "2020-01-11T18:00:00+00:00",
                }
            ]
        ),
    }
    labels = _labels(
        [
            {"Patient ID": "a", "Localization": "Thalamic"},
            {"Patient ID": "b", "Localization": "Thalamic"},
        ]
    )
    payload = coverage_payload(
        catalogs, {"a": implant, "b": implant}, labels
    )
    by_id = {row["patient_id"]: row for row in payload["patients"]}
    assert by_id["a"]["last_day"] == 0
    assert by_id["a"]["gaps"] == []
    assert by_id["a"]["covered"] == [{"start": 0, "end": 0}]
    assert payload["x_max"] == 10
    assert by_id["b"]["gaps"] == [{"start": 0, "end": 9}]


def test_coverage_payload_excludes_non_thalamic():
    implant = date(2020, 1, 1)
    catalogs = {
        "thal": _catalog(
            [
                {
                    "ECoG trigger": "Scheduled",
                    "Raw UTC Timestamp": "2020-01-01T18:00:00+00:00",
                }
            ]
        ),
        "hipp": _catalog(
            [
                {
                    "ECoG trigger": "Scheduled",
                    "Raw UTC Timestamp": "2020-01-01T18:00:00+00:00",
                }
            ]
        ),
    }
    labels = _labels(
        [
            {"Patient ID": "thal", "Localization": "Cortico Thalamic"},
            {"Patient ID": "hipp", "Localization": "Hippocampal"},
        ]
    )
    payload = coverage_payload(
        catalogs, {"thal": implant, "hipp": implant}, labels
    )
    assert [row["patient_id"] for row in payload["patients"]] == ["thal"]
    assert payload["skipped"] == []


def test_scheduled_only_turns_detection_day_into_gap():
    implant = date(2020, 1, 1)
    catalogs = {
        "p1": _catalog(
            [
                {
                    "ECoG trigger": "Scheduled",
                    "Raw UTC Timestamp": "2020-01-01T18:00:00+00:00",
                },
                {
                    "ECoG trigger": "Long_Episode",
                    "Raw UTC Timestamp": "2020-01-02T18:00:00+00:00",
                },
                {
                    "ECoG trigger": "Scheduled",
                    "Raw UTC Timestamp": "2020-01-03T18:00:00+00:00",
                },
            ]
        )
    }
    labels = _labels([{"Patient ID": "p1", "Localization": "Thalamic"}])
    payload = coverage_payload(
        catalogs, {"p1": implant}, labels, trigger_types=["Scheduled"]
    )
    patient = payload["patients"][0]
    assert patient["covered"] == [{"start": 0, "end": 0}, {"start": 2, "end": 2}]
    assert patient["gaps"] == [{"start": 1, "end": 1}]
    assert patient["n_clips"] == 2
    assert payload["trigger_types"] == ["Scheduled", "Long_Episode"]


def test_empty_trigger_selection_uses_all_types():
    implant = date(2020, 1, 1)
    catalogs = {
        "p1": _catalog(
            [
                {
                    "ECoG trigger": "Long_Episode",
                    "Raw UTC Timestamp": "2020-01-02T18:00:00+00:00",
                }
            ]
        )
    }
    labels = _labels([{"Patient ID": "p1", "Localization": "Thalamic"}])
    payload = coverage_payload(
        catalogs, {"p1": implant}, labels, trigger_types=[]
    )
    patient = payload["patients"][0]
    assert patient["n_clips"] == 1
    assert patient["covered"] == [{"start": 1, "end": 1}]


def test_skips_missing_catalog_and_implant():
    catalogs = {
        "has_cat": _catalog(
            [
                {
                    "ECoG trigger": "Scheduled",
                    "Raw UTC Timestamp": "2019-12-31T18:00:00+00:00",
                }
            ]
        ),
        "no_imp": _catalog(
            [
                {
                    "ECoG trigger": "Scheduled",
                    "Raw UTC Timestamp": "2020-01-01T18:00:00+00:00",
                }
            ]
        ),
    }
    labels = _labels(
        [
            {"Patient ID": "no_cat", "Localization": "Thalamic"},
            {"Patient ID": "no_imp", "Localization": "Thalamic"},
            {"Patient ID": "has_cat", "Localization": "Thalamic"},
        ]
    )
    payload = coverage_payload(
        catalogs,
        {"no_cat": date(2020, 1, 1), "no_imp": None, "has_cat": date(2020, 1, 1)},
        labels,
    )
    reasons = {row["patient_id"]: row["reason"] for row in payload["skipped"]}
    assert reasons["no_cat"] == "no catalog"
    assert reasons["no_imp"] == "no implant date"
    assert reasons["has_cat"] == "no post-implant timestamps"
    assert payload["patients"] == []


def test_load_coverage_payload_reads_labels_then_catalogs(monkeypatch):
    labels = _labels(
        [
            {"Patient ID": "keep", "Localization": "Thalamic"},
            {"Patient ID": "drop", "Localization": "Neocortical"},
        ]
    )
    catalog = _catalog(
        [
            {
                "ECoG trigger": "Scheduled",
                "Raw UTC Timestamp": "2020-01-01T18:00:00+00:00",
            }
        ]
    )
    monkeypatch.setattr(
        "web_v2.recording_coverage.load_outcome_labels", lambda: labels
    )
    monkeypatch.setattr(
        "web_v2.recording_coverage.get_patient_implant_date",
        lambda pid: date(2020, 1, 1) if pid == "keep" else None,
    )

    def fake_catalog(pid):
        if pid != "keep":
            raise FileNotFoundError(pid)
        return catalog

    monkeypatch.setattr(
        "web_v2.recording_coverage.load_catalog_unfiltered", fake_catalog
    )
    payload = load_coverage_payload()
    assert [row["patient_id"] for row in payload["patients"]] == ["keep"]


def test_eda_page_and_nav(app_client: TestClient):
    response = app_client.get("/eda")
    assert response.status_code == 200
    assert "EDA" in response.text
    assert 'href="/eda"' in response.text
    assert 'id="gaps-plot"' in response.text
    assert 'id="gaps-triggers"' in response.text
    assert 'id="gaps-hide-phi"' in response.text
    assert 'id="gaps-filters"' in response.text
    assert "Hide PHI" in response.text
    assert "Recording gaps" in response.text
    assert "Days since implant" in response.text or "days since" in response.text.lower()
    assert "<iframe" not in response.text
    assert "<object" not in response.text
    assert "<embed" not in response.text
    assert "srcdoc" not in response.text
    assert "seizure_outcomes.js" in response.text
    assert 'id="seizure-outcomes"' in response.text


def test_api_eda_recording_gaps_forwards_triggers(app_client: TestClient, monkeypatch):
    seen = {}

    def fake_load(trigger_types=None):
        seen["trigger_types"] = trigger_types
        return {
            "patients": [],
            "x_max": 0,
            "trigger_types": ["Scheduled", "Long_Episode"],
            "skipped": [],
        }

    monkeypatch.setattr("web_v2.routers.views.load_coverage_payload", fake_load)
    response = app_client.get(
        "/api/eda/recording-gaps",
        params=[("trigger", "Scheduled"), ("trigger", "Long_Episode")],
    )
    assert response.status_code == 200
    assert seen["trigger_types"] == ["Scheduled", "Long_Episode"]
    assert response.json()["trigger_types"] == ["Scheduled", "Long_Episode"]
