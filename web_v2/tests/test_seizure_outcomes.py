from collections import defaultdict
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import web_v2.seizure_outcomes as so
from web_v2.main import app
from web_v2.routers import views


def _ref_row(pid, note="", implant=""):
    return {"patient_id": pid, "note_patient_id": note, "date_first_implant": implant}


def _note_row(pid, day, rate, encounter_id="1", frequency="x"):
    return {"pat_id": pid, "appt_time": f"{day}T00:00:00", "freq_per_month": rate,
            "seizure_frequency": frequency, "encounter_id": encounter_id}


def _enc(visit, est_avg=0, unit="monthly", encounter_id=1, pid="p1"):
    return so.Encounter(encounter_id, pid, visit, avail_szcount="Some estimate",
                        szcount_est_avg=est_avg, szcount_est_time=unit)


def test_read_cohort_rejects_duplicate_patient_ids():
    with pytest.raises(ValueError, match="duplicate"):
        so.read_cohort([_ref_row("1"), _ref_row("1")])


def test_read_notes_drops_missing_and_duplicate_dates():
    rows = [
        _note_row("A", "2020-01-01", "3"),
        _note_row("A", "2020-01-01", "4"),
        _note_row("A", "2020-02-01", ""),
        _note_row("A", "2020-03-01", "2", frequency="frequency not specified"),
        _note_row("A", "2020-04-01", "5"),
    ]
    notes = so.read_notes(rows)
    assert [(n["date"], n["rate"]) for n in notes["A"]] == [("2020-04-01", 5.0)]


def test_read_notes_zero_is_a_value_not_missing():
    notes = so.read_notes([_note_row("A", "2020-01-01", "0")])
    assert notes["A"][0]["rate"] == 0.0


def test_encounter_points_zero_rate_is_a_value():
    points = so.encounter_points([_enc(date(2020, 1, 20), est_avg=0)], date(2020, 1, 1))
    assert points == [{"date": "2020-01-20", "rate": 0.0}]


def test_encounter_points_duplicate_visit_dates_yield_no_points():
    encounters = [_enc(date(2020, 1, 20), encounter_id=1), _enc(date(2020, 1, 20), encounter_id=2)]
    assert so.encounter_points(encounters, date(2020, 1, 1)) == []


def test_resolve_implant_clock_reports_conflicts_and_gaps():
    ok = [so.ImplantRow(1, "p", rns_date=date(2020, 1, 1))]
    conflict = [so.ImplantRow(1, "p", rns_date=date(2020, 1, 1)), so.ImplantRow(2, "p", rns_date=date(2021, 1, 1))]
    assert so.resolve_implant_clock(ok) == (date(2020, 1, 1), "ok")
    assert so.resolve_implant_clock(conflict) == (None, "implant_date_conflict")
    assert so.resolve_implant_clock([]) == (None, "missing_implant_date")


class _FakeCursor:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.log.append(sql.strip())

    def fetchall(self):
        return []


class _FakeConn:
    def __init__(self, log):
        self.log = log

    def cursor(self):
        return _FakeCursor(self.log)

    def rollback(self):
        self.log.append("ROLLBACK")

    def close(self):
        self.log.append("CLOSE")


def test_fetch_db_runs_one_read_only_snapshot_and_closes(monkeypatch):
    import pymysql

    log = []
    monkeypatch.setattr(pymysql, "connect", lambda **kw: _FakeConn(log))
    so._fetch_db(["1"])
    assert log[0] == "START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY"
    assert log[-2:] == ["ROLLBACK", "CLOSE"]


def _patch_inputs(monkeypatch, reference_rows, implants):
    monkeypatch.setattr(so, "read_snapshot", lambda: (reference_rows, []))
    monkeypatch.setattr(so, "_fetch_db", lambda ids: (defaultdict(list, implants), defaultdict(list)))


def test_payload_uses_reference_implant_and_reports_mismatch(monkeypatch):
    reference = [
        _ref_row("1", implant="1/1/2020"),
        _ref_row("2", implant="3/3/2020"),
        _ref_row("3"),
    ]
    implants = {
        "1": [so.ImplantRow(1, "1", rns_date=date(2020, 1, 1))],
        "2": [so.ImplantRow(2, "2", rns_date=date(2020, 6, 1))],
        "3": [so.ImplantRow(3, "3", rns_date=date(2019, 12, 1))],
    }
    _patch_inputs(monkeypatch, reference, implants)
    payload, mismatches = so.load_seizure_outcomes()
    assert [p["implant"] for p in payload["patients"]] == ["2020-01-01", "2020-03-03", "2019-12-01"]
    assert mismatches == [{"patient_id": "2", "reference_implant": "2020-03-03", "mysql_implant": "2020-06-01"}]
    assert set(payload["patients"][0]) == {
        "patient_id", "implant", "db", "notes",
        "baseline",
        "fit_6mo", "fit_12mo", "fit_18mo",
        "pct_change_6mo", "pct_change_12mo", "pct_change_18mo",
        "responder_6mo", "responder_12mo", "responder_18mo",
        "slope", "slope_excluded", "slope_label", "month0",
    }
    assert payload["patients"][0]["pct_change_6mo"] is None
    assert payload["patients"][0]["responder_6mo"] is None


def test_payload_refuses_patient_without_mysql_implant(monkeypatch):
    _patch_inputs(monkeypatch, [_ref_row("1", implant="1/1/2020")], {})
    with pytest.raises(ValueError, match="implant"):
        so.load_seizure_outcomes()


def test_outcomes_component_includes_baseline_full_view():
    source = Path(__file__).resolve().parents[1] / "static/js/components/seizure_outcomes.js"
    text = source.read_text(encoding="utf-8")
    assert "baseline_full:" in text
    assert "Baseline fit (full timeline)" in text
    assert "aligned_balanced:" in text
    assert "Aligned % change (balanced)" in text
    assert "Implant date differs" not in text
    assert "Responder 6 mo" in text
    assert "EDA-calculated" in text
    assert "formatPctChange(pctNumber(analysis.v6, analysis.baseline))" in text
    assert "responderLabels" in text
    assert "Save to NP reference" in text
    assert "/api/eda/seizure-outcomes/pct-changes" in text
    assert "Writes fit rates, sets each stored baseline" in text
    assert "recomputes percent change and responder ranks" in text
    assert "slope_fit: {" in text
    assert "Slope fit" in text
    assert "zeroAtMonth0: true" in text
    assert "patient.slope_excluded" in text
    assert "patient.slope_label" in text


def test_endpoint_returns_json_payload_and_mismatches(monkeypatch):
    mismatch = [{"patient_id": "2", "reference_implant": "2020-03-03", "mysql_implant": "2020-06-01"}]
    monkeypatch.setattr(views, "load_seizure_outcomes", lambda: ({"snapshot_utc": "t", "patients": []}, mismatch))
    response = TestClient(app).get("/api/eda/seizure-outcomes")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "snapshot_utc": "t",
        "patients": [],
        "implant_mismatches": mismatch,
    }


def test_save_endpoint_writes_recomputed_rows(monkeypatch):
    monkeypatch.setattr(views, "save_eda_outcomes", lambda: {"updated": 27})
    response = TestClient(app).post("/api/eda/seizure-outcomes/pct-changes")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {"updated": 27}


def test_save_endpoint_missing_id_is_400(monkeypatch):
    def missing():
        raise ValueError("missing np_reference row for patient 999")

    monkeypatch.setattr(views, "save_eda_outcomes", missing)
    response = TestClient(app).post("/api/eda/seizure-outcomes/pct-changes")
    assert response.status_code == 400
    assert "missing" in response.json()["detail"]


def test_save_endpoint_database_unavailable_is_503(monkeypatch):
    def down():
        raise so.DatabaseUnavailable()

    monkeypatch.setattr(views, "save_eda_outcomes", down)
    assert TestClient(app).post("/api/eda/seizure-outcomes/pct-changes").status_code == 503


def test_save_eda_outcomes_writes_fits_fills_month0_baseline_and_recomputes(monkeypatch, tmp_path):
    import sqlite3
    from rns_net_reorg.io.reference_db import import_reference, read_snapshot as read_ref

    db = tmp_path / "state.sqlite3"
    ref = tmp_path / "ref.csv"
    notes = tmp_path / "notes.csv"
    ref.write_text(
        "Patient ID,Note_Pat_id,Date_First_Implant,Localization,"
        "PctChangeInSeizureRate_6mo,PctChangeInSeizureRate_12mo\n"
        "1,N1,1/1/2020,Thalamic,-99,\n"
        "2,N2,1/1/2020,Hippocampal,,\n",
        encoding="utf-8",
    )
    notes.write_text("pat_id,encounter_id,appt_time,seizure_frequency,freq_per_month\n", encoding="utf-8")
    import_reference(db, ref, notes)
    conn = sqlite3.connect(db)
    conn.execute(
        "UPDATE np_reference SET baseline=9.0, pct_change_6mo=-99.0, responder_6mo='Responders' "
        "WHERE patient_id='1'"
    )
    conn.execute(
        "UPDATE np_reference SET pct_change_12mo=3.0, responder_12mo='Non Responders' WHERE patient_id='2'"
    )
    conn.commit()
    conn.close()
    payload = {
        "snapshot_utc": "t",
        "patients": [
            {
                "patient_id": "1",
                "implant": "2020-01-01",
                "db": [],
                "notes": [],
                "baseline": None,
                "slope_excluded": False,
                "fit_6mo": 1.5,
                "fit_12mo": 2.5,
                "fit_18mo": 3.5,
                "pct_change_6mo": -12.5,
                "pct_change_12mo": None,
                "pct_change_18mo": 8.0,
                "responder_6mo": "Responders",
                "responder_12mo": None,
                "responder_18mo": "Non Responders",
            },
            {
                "patient_id": "2",
                "implant": "2020-01-01",
                "db": [],
                "notes": [],
                "baseline": 2.683,
                "month0": 2.683,
                "slope_excluded": False,
                "fit_6mo": 4.0,
                "fit_12mo": None,
                "fit_18mo": 6.0,
                "pct_change_6mo": 50.0,
                "pct_change_12mo": None,
                "pct_change_18mo": None,
                "responder_6mo": None,
                "responder_12mo": None,
                "responder_18mo": None,
            },
        ],
    }
    monkeypatch.setattr(so, "load_seizure_outcomes", lambda: (payload, []))
    assert so.save_eda_outcomes(db_path=db) == {"updated": 2}
    stored = {r["patient_id"]: r for r in read_ref(db)[0]}
    assert stored["1"]["baseline"] == 9.0
    assert stored["1"]["fit_6mo"] == 1.5
    assert stored["1"]["fit_12mo"] == 2.5
    assert stored["1"]["fit_18mo"] == 3.5
    assert stored["1"]["pct_change_6mo"] == pytest.approx((1.5 - 9.0) / 9.0 * 100)
    assert stored["1"]["responder_6mo"] == "Non Responders"
    assert stored["2"]["baseline"] == 2.683
    assert stored["2"]["fit_6mo"] == 4.0
    assert stored["2"]["fit_12mo"] is None
    assert stored["2"]["fit_18mo"] == 6.0
    assert stored["2"]["pct_change_12mo"] is None
    assert stored["2"]["responder_12mo"] == "Non Responders"
    assert stored["1"]["localization"] == "Thalamic"


def test_endpoint_database_unavailable_is_503(monkeypatch):
    def down():
        raise so.DatabaseUnavailable()

    monkeypatch.setattr(views, "load_seizure_outcomes", down)
    assert TestClient(app).get("/api/eda/seizure-outcomes").status_code == 503


def _patient(pid, implant="2020-01-01", notes=None, db=None):
    return {"patient_id": pid, "implant": implant, "db": db or [], "notes": notes or []}


def test_analyze_patient_matches_hand_computed_ols_percent():
    implant = date(2020, 1, 1)
    result = so.analyze_patient(_patient("1", notes=[
        {"date": "2020-01-01", "rate": 10.0},
        {"date": "2020-07-01", "rate": 20.0},
        {"date": "2021-01-01", "rate": 32.0},
    ]))
    month_days = 365.25 / 12
    x1 = (date(2020, 7, 1) - implant).days / month_days
    x2 = (date(2021, 1, 1) - implant).days / month_days
    mean_x = (x1 + x2) / 2
    mean_y = (20.0 + 32.0) / 2
    slope = ((x1 - mean_x) * (20.0 - mean_y) + (x2 - mean_x) * (32.0 - mean_y)) / (
        (x1 - mean_x) ** 2 + (x2 - mean_x) ** 2
    )
    intercept = mean_y - slope * mean_x
    for month in (6, 12, 18):
        expected_fit = slope * month + intercept
        assert result[f"fit_{month}mo"] == pytest.approx(expected_fit)
        expected = (expected_fit - 10.0) / 10.0 * 100
        assert result[f"pct_change_{month}mo"] == pytest.approx(expected)
    assert result["baseline"] == 10.0


def test_analyze_patient_means_same_date_and_skips_missing_rates():
    result = so.analyze_patient(_patient("1", notes=[
        {"date": "2020-01-01", "rate": 10.0},
        {"date": "2020-07-01", "rate": 20.0},
        {"date": "2021-01-01", "rate": 30.0},
    ], db=[
        {"date": "2020-01-01", "rate": 30.0},
        {"date": "2020-04-01", "rate": None},
    ]))
    # Baseline is the mean of 10 and 30 on implant day.
    assert result["pct_change_6mo"] is not None
    baseline_mean = 20.0
    month_days = 365.25 / 12
    x1 = (date(2020, 7, 1) - date(2020, 1, 1)).days / month_days
    x2 = (date(2021, 1, 1) - date(2020, 1, 1)).days / month_days
    mean_x = (x1 + x2) / 2
    mean_y = (20.0 + 30.0) / 2
    slope = ((x1 - mean_x) * (20.0 - mean_y) + (x2 - mean_x) * (30.0 - mean_y)) / (
        (x1 - mean_x) ** 2 + (x2 - mean_x) ** 2
    )
    intercept = mean_y - slope * mean_x
    expected = ((slope * 6 + intercept) - baseline_mean) / baseline_mean * 100
    assert result["pct_change_6mo"] == pytest.approx(expected)


def test_analyze_patient_drops_tukey_outlier_and_needs_fit_and_positive_baseline():
    dropped = so.analyze_patient(_patient("1", notes=[
        {"date": "2019-12-01", "rate": 1.0},
        {"date": "2020-01-01", "rate": 2.0},
        {"date": "2020-02-01", "rate": 3.0},
        {"date": "2020-03-01", "rate": 4.0},
        {"date": "2020-08-01", "rate": 100.0},
    ]))
    assert dropped["pct_change_6mo"] is None
    assert dropped["pct_change_12mo"] is None
    assert dropped["pct_change_18mo"] is None

    no_fit = so.analyze_patient(_patient("1", notes=[{"date": "2020-01-01", "rate": 10.0}]))
    assert no_fit["pct_change_6mo"] is None

    zero_baseline = so.analyze_patient(_patient("1", notes=[
        {"date": "2020-01-01", "rate": 0.0},
        {"date": "2020-07-01", "rate": 10.0},
        {"date": "2021-01-01", "rate": 20.0},
    ]))
    assert zero_baseline["baseline"] == 0.0
    assert zero_baseline["pct_change_6mo"] is None
    assert zero_baseline["fit_6mo"] is not None

    missing_implant = so.analyze_patient(_patient("1", implant=None, notes=[
        {"date": "2020-01-01", "rate": 10.0},
    ]))
    assert missing_implant["pct_change_6mo"] is None


def test_assign_responder_labels_thirty_percent_rank_tie_break_and_blanks():
    patients = [
        {"patient_id": pid, "pct_change_6mo": pct, "pct_change_12mo": None, "pct_change_18mo": None}
        for pid, pct in [
            ("b", -50.0), ("a", -50.0), ("c", -40.0), ("d", -30.0),
            ("e", -20.0), ("f", -10.0), ("g", 0.0), ("h", 10.0),
            ("i", 20.0), ("j", None),
        ]
    ]
    so.assign_responder_labels(patients)
    by_id = {p["patient_id"]: p for p in patients}
    # n=9 finite, k=floor(2.7)=2. Sort by pct then id: a, b, then ... i last, h second last.
    assert by_id["a"]["responder_6mo"] == "Responders"
    assert by_id["b"]["responder_6mo"] == "Responders"
    assert by_id["h"]["responder_6mo"] == "Non Responders"
    assert by_id["i"]["responder_6mo"] == "Non Responders"
    assert by_id["c"]["responder_6mo"] is None
    assert by_id["j"]["responder_6mo"] is None
    assert all(p["responder_12mo"] is None and p["responder_18mo"] is None for p in patients)


def test_assign_responder_labels_rank_only_when_all_worsen():
    patients = [
        {"patient_id": str(i), "pct_change_6mo": 10.0 * (i + 1),
         "pct_change_12mo": None, "pct_change_18mo": None}
        for i in range(10)
    ]
    so.assign_responder_labels(patients)
    # n=10, k=3. Lowest (still positive) 10,20,30 are Responders.
    responders = [p["patient_id"] for p in patients if p["responder_6mo"] == "Responders"]
    non = [p["patient_id"] for p in patients if p["responder_6mo"] == "Non Responders"]
    assert responders == ["0", "1", "2"]
    assert non == ["7", "8", "9"]


def test_slope_label_excludes_fit_starting_after_24_months():
    late = so.analyze_patient(_patient("late", notes=[
        {"date": "2024-08-01", "rate": 10.0},
        {"date": "2024-10-01", "rate": 4.0},
    ]))
    early = so.analyze_patient(_patient("early", notes=[
        {"date": "2020-07-01", "rate": 10.0},
        {"date": "2021-01-01", "rate": 4.0},
    ]))
    assert late["slope"] is not None and late["slope_excluded"] is True
    assert early["slope"] is not None and early["slope_excluded"] is False


def test_slope_label_is_sign_of_slope_and_skips_excluded_and_zero():
    patients = [
        {"patient_id": "a", "slope": -0.5, "slope_excluded": False},
        {"patient_id": "b", "slope": 0.2, "slope_excluded": False},
        {"patient_id": "c", "slope": 0.0, "slope_excluded": False},
        {"patient_id": "d", "slope": -9.0, "slope_excluded": True},
        {"patient_id": "e", "slope": None, "slope_excluded": False},
    ]
    so.assign_slope_labels(patients)
    assert [p["slope_label"] for p in patients] == [
        "Responders", "Non Responders", None, None, None,
    ]


def test_slope_label_is_unchanged_by_baseline_points():
    with_baseline = so.analyze_patient(_patient("1", notes=[
        {"date": "2020-01-01", "rate": 50.0},
        {"date": "2020-07-01", "rate": 10.0},
        {"date": "2021-01-01", "rate": 4.0},
    ]))
    without_baseline = so.analyze_patient(_patient("1", notes=[
        {"date": "2020-07-01", "rate": 10.0},
        {"date": "2021-01-01", "rate": 4.0},
    ]))
    assert with_baseline["baseline"] != without_baseline["baseline"]
    assert with_baseline["slope"] == pytest.approx(without_baseline["slope"])


def test_save_eda_outcomes_replaces_stored_baseline_with_month0_and_skips_non_positive(monkeypatch, tmp_path):
    from rns_net_reorg.io.reference_db import import_reference, read_snapshot as read_ref, save_np_baselines

    db = tmp_path / "state.sqlite3"
    ref = tmp_path / "ref.csv"
    notes = tmp_path / "notes.csv"
    ref.write_text(
        "Patient ID,Note_Pat_id,Date_First_Implant,Localization\n"
        "1,N1,1/1/2020,Thalamic\n"
        "2,N2,1/1/2020,Thalamic\n",
        encoding="utf-8",
    )
    notes.write_text("pat_id,encounter_id,appt_time,seizure_frequency,freq_per_month\n", encoding="utf-8")
    import_reference(db, ref, notes)
    save_np_baselines([{"patient_id": "1", "baseline": 9.0}], db_path=db)
    fits = {"fit_6mo": 5.0, "fit_12mo": 6.0, "fit_18mo": 7.0, "slope_excluded": False}
    payload = {"snapshot_utc": "t", "patients": [
        {"patient_id": "1", "implant": "2020-01-01", "db": [], "notes": [], "month0": 4.0, **fits},
        {"patient_id": "2", "implant": "2020-01-01", "db": [], "notes": [], "month0": -1.0, **fits},
    ]}
    monkeypatch.setattr(so, "load_seizure_outcomes", lambda: (payload, []))
    so.save_eda_outcomes(db_path=db)
    stored = {r["patient_id"]: r for r in read_ref(db)[0]}
    assert stored["1"]["baseline"] == 4.0
    assert "previous baseline 9.0" in stored["1"]["comment"]
    assert stored["1"]["pct_change_6mo"] == pytest.approx((5.0 - 4.0) / 4.0 * 100)
    assert stored["2"]["baseline"] is None
