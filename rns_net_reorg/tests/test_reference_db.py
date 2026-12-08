import sqlite3

import pytest

from rns_net_reorg.io.reference_db import (
    NOTES_DDL,
    import_reference,
    parse_reference_csv,
    read_ntf_clip_windows,
    read_snapshot,
    save_eda_fits,
    save_np_baselines,
    save_ntf_clip_windows,
)

REF_HEADER = (
    "Patient ID,Note_Pat_id,Date_First_Implant,Localization,"
    "PctChangeInSeizureRate_6mo,PctChangeInSeizureRate_12mo\n"
)
NOTES_HEADER = "pat_id,encounter_id,appt_time,seizure_frequency,freq_per_month\n"


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def _table_names(db):
    conn = sqlite3.connect(db)
    try:
        return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()


def test_reimport_replaces_rows_maps_note_ids_and_keeps_unrelated_tables(tmp_path):
    # bug: re-import appends instead of replacing, so withdrawn patients and notes survive
    db = tmp_path / "state.sqlite3"
    ref = _write(tmp_path / "ref.csv", REF_HEADER + "111,N1,03/15/2001,Thalamic,-50,\n222,N2,,Hippocampal,,\n")
    notes = _write(tmp_path / "notes.csv", NOTES_HEADER + "N1,e1,2020-01-01,2,1\nN9,e2,2020-01-02,,\n")
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE bookmarks (id INTEGER)")
    conn.execute("INSERT INTO bookmarks VALUES (7)")
    conn.commit()
    conn.close()

    counts = import_reference(db, ref, notes)
    assert counts == {"np_reference": 2, "seizure_freq_from_notes": 2, "unmapped_note_rows": 1}
    reference, note_rows = read_snapshot(db)
    assert {r["patient_id"]: r["pct_change_6mo"] for r in reference} == {"111": -50.0, "222": None}
    assert all(r["baseline"] is None and r["fit_6mo"] is None and r["fit_12mo"] is None and r["fit_18mo"] is None
               for r in reference)
    assert [(n["encounter_id"], n["patient_id"]) for n in note_rows] == [("e1", "111"), ("e2", None)]

    _write(ref, REF_HEADER + "333,,,Cortical,,\n")
    _write(notes, NOTES_HEADER)
    assert import_reference(db, ref, notes) == {"np_reference": 1, "seizure_freq_from_notes": 0, "unmapped_note_rows": 0}
    reference, note_rows = read_snapshot(db)
    assert [r["patient_id"] for r in reference] == ["333"]
    assert note_rows == []
    assert "bookmarks" in _table_names(db)
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT id FROM bookmarks").fetchall() == [(7,)]
    conn.close()


def test_failed_write_rolls_back_to_previous_reference_tables(tmp_path, monkeypatch):
    # bug: DROP/INSERT run outside the transaction, so a failed write leaves the store half-replaced
    db = tmp_path / "state.sqlite3"
    ref = _write(tmp_path / "ref.csv", REF_HEADER + "111,N1,,Thalamic,,\n")
    notes = _write(tmp_path / "notes.csv", NOTES_HEADER + "N1,e1,2020-01-01,2,1\n")
    import_reference(db, ref, notes)
    before = read_snapshot(db)

    # SQLite denies the notes INSERT after the reference table was already replaced inside the transaction
    real_connect = sqlite3.connect

    def connect_denying_notes_insert(*args, **kwargs):
        conn = real_connect(*args, **kwargs)

        def authorizer(action, arg1, arg2, db_name, source):
            if action == sqlite3.SQLITE_INSERT and arg1 == "seizure_freq_from_notes":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn.set_authorizer(authorizer)
        return conn

    monkeypatch.setattr("rns_net_reorg.io.reference_db.sqlite3.connect", connect_denying_notes_insert)
    _write(ref, REF_HEADER + "333,,,Cortical,,\n")
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        import_reference(db, ref, notes)
    monkeypatch.undo()

    assert read_snapshot(db) == before


def test_parse_reference_csv_rejects_duplicate_ids_with_location(tmp_path):
    # bug: duplicate Patient IDs or Note_Pat_ids silently overwrite each other in the lookup
    dup_patient = _write(tmp_path / "dup.csv", REF_HEADER + "111,N1,,,,\n\n222,N2,,,,\n111,N3,,,,\n")
    with pytest.raises(ValueError, match=r"dup\.csv:5: duplicate Patient ID '111'"):
        parse_reference_csv(dup_patient)

    dup_note = _write(tmp_path / "note.csv", REF_HEADER + "111,N1,,,,\n222,N1,,,,\n")
    with pytest.raises(ValueError, match=r"note\.csv:3: ambiguous Note_Pat_id 'N1'"):
        parse_reference_csv(dup_note)


def test_read_snapshot_raises_instead_of_returning_empty(tmp_path):
    # bug: a missing DB or missing tables reads as "no patients", so outcome lookups silently return nothing
    with pytest.raises(FileNotFoundError, match="run import_reference"):
        read_snapshot(tmp_path / "absent.sqlite3")

    empty_db = tmp_path / "empty.sqlite3"
    sqlite3.connect(empty_db).close()
    with pytest.raises(RuntimeError, match="Reference tables missing"):
        read_snapshot(empty_db)


def test_pct_change_values_round_trip_with_null_and_infinity_rules(tmp_path):
    # bug: blank/NaN coerced to 0 or infinities dropped, or REAL precision lost on readback
    db = tmp_path / "state.sqlite3"
    ref = _write(
        tmp_path / "ref.csv",
        REF_HEADER + "111,N1,,,-33.33333333333333,\n222,,,,nan,inf\n333,,,,,\n",
    )
    notes = _write(tmp_path / "notes.csv", NOTES_HEADER)
    import_reference(db, ref, notes)
    by_id = {r["patient_id"]: r for r in read_snapshot(db)[0]}
    assert by_id["111"]["pct_change_6mo"] == -33.33333333333333
    assert by_id["111"]["pct_change_12mo"] is None
    assert by_id["222"]["pct_change_6mo"] is None
    assert by_id["222"]["pct_change_12mo"] == float("inf")
    assert by_id["333"]["pct_change_6mo"] is None

    bad = _write(tmp_path / "bad.csv", REF_HEADER + "111,N1,,,abc,\n")
    with pytest.raises(ValueError, match=r"bad\.csv:2: not a number: 'abc'"):
        parse_reference_csv(bad)


def test_save_eda_fits_writes_fits_without_clearing_baseline_or_labels(tmp_path):
    db = tmp_path / "state.sqlite3"
    ref = _write(
        tmp_path / "ref.csv",
        REF_HEADER + "111,N1,03/15/2001,Thalamic,-50,\n222,N2,,Hippocampal,,\n",
    )
    notes = _write(tmp_path / "notes.csv", NOTES_HEADER)
    import_reference(db, ref, notes)
    conn = sqlite3.connect(db)
    conn.execute(
        "UPDATE np_reference SET baseline=9.0, pct_change_6mo=-99.0, responder_6mo='Responders' "
        "WHERE patient_id='111'"
    )
    conn.commit()
    conn.close()
    before = {r["patient_id"]: r for r in read_snapshot(db)[0]}

    assert save_eda_fits([
        {"patient_id": "111", "baseline": None, "fit_6mo": 1.5, "fit_12mo": 2.5, "fit_18mo": 3.5},
        {"patient_id": "222", "baseline": 4.0, "fit_6mo": 5.0, "fit_12mo": None, "fit_18mo": 6.0},
    ], db_path=db) == 2

    after = {r["patient_id"]: r for r in read_snapshot(db)[0]}
    assert after["111"]["baseline"] == 9.0
    assert after["111"]["fit_6mo"] == 1.5
    assert after["111"]["fit_12mo"] == 2.5
    assert after["111"]["fit_18mo"] == 3.5
    assert after["111"]["pct_change_6mo"] == -99.0
    assert after["111"]["responder_6mo"] == "Responders"
    assert after["222"]["baseline"] == 4.0
    assert after["222"]["fit_6mo"] == 5.0
    assert after["222"]["fit_12mo"] is None
    assert after["222"]["fit_18mo"] == 6.0
    assert after["222"]["pct_change_6mo"] is None
    assert after["222"]["responder_6mo"] is None
    assert after["111"]["note_patient_id"] == before["111"]["note_patient_id"]
    assert after["111"]["localization"] == before["111"]["localization"]

    with pytest.raises(ValueError, match="missing np_reference row for patient 999"):
        save_eda_fits([
            {"patient_id": "111", "baseline": 0.0, "fit_6mo": 0.0, "fit_12mo": 0.0, "fit_18mo": 0.0},
            {"patient_id": "999", "baseline": None, "fit_6mo": 0.0, "fit_12mo": 0.0, "fit_18mo": 0.0},
        ], db_path=db)
    rolled = {r["patient_id"]: r for r in read_snapshot(db)[0]}
    assert rolled["111"]["baseline"] == 9.0
    assert rolled["111"]["fit_6mo"] == 1.5
    assert rolled["111"]["pct_change_6mo"] == -99.0


def test_save_eda_fits_adds_fit_columns_on_existing_table(tmp_path):
    db = tmp_path / "state.sqlite3"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE np_reference (patient_id TEXT PRIMARY KEY, localization TEXT, "
        "pct_change_6mo REAL, pct_change_12mo REAL, pct_change_18mo REAL, "
        "responder_6mo TEXT, responder_12mo TEXT, responder_18mo TEXT)"
    )
    conn.execute("INSERT INTO np_reference (patient_id, localization) VALUES ('111', 'Thalamic')")
    conn.execute(NOTES_DDL)
    conn.commit()
    conn.close()
    save_eda_fits([{
        "patient_id": "111",
        "baseline": 4.0,
        "fit_6mo": 1.0,
        "fit_12mo": 2.0,
        "fit_18mo": 3.0,
    }], db_path=db)
    stored = {r["patient_id"]: r for r in read_snapshot(db)[0]}
    assert stored["111"]["baseline"] == 4.0
    assert stored["111"]["fit_6mo"] == 1.0
    assert stored["111"]["fit_12mo"] == 2.0
    assert stored["111"]["fit_18mo"] == 3.0
    assert stored["111"]["pct_change_6mo"] is None
    assert stored["111"]["localization"] == "Thalamic"


def test_save_np_baselines_fills_missing_rejects_overwrite_and_rolls_back(tmp_path):
    db = tmp_path / "state.sqlite3"
    ref = _write(
        tmp_path / "ref.csv",
        REF_HEADER + "111,N1,,Thalamic,,\n222,N2,,Hippocampal,,\n",
    )
    notes = _write(tmp_path / "notes.csv", NOTES_HEADER)
    import_reference(db, ref, notes)
    save_eda_fits([
        {"patient_id": "111", "baseline": None, "fit_6mo": 5.0, "fit_12mo": 4.0, "fit_18mo": 3.0},
        {"patient_id": "222", "baseline": None, "fit_6mo": 20.0, "fit_12mo": None, "fit_18mo": 8.0},
    ], db_path=db)

    assert save_np_baselines([{"patient_id": "111", "baseline": 10.0}], db_path=db) == 2
    after = {r["patient_id"]: r for r in read_snapshot(db)[0]}
    assert after["111"]["baseline"] == 10.0
    assert after["111"]["pct_change_6mo"] == -50.0
    assert after["111"]["pct_change_12mo"] == -60.0
    assert after["111"]["pct_change_18mo"] == -70.0
    assert after["222"]["baseline"] is None
    assert after["222"]["pct_change_6mo"] is None
    assert after["111"]["fit_6mo"] == 5.0

    with pytest.raises(ValueError, match="comment required to change stored baseline for patient 111"):
        save_np_baselines([{"patient_id": "111", "baseline": 99.0}], db_path=db)
    assert {r["patient_id"]: r for r in read_snapshot(db)[0]}["111"]["baseline"] == 10.0

    with pytest.raises(ValueError, match="missing np_reference row for patient 999"):
        save_np_baselines([
            {"patient_id": "222", "baseline": 10.0},
            {"patient_id": "999", "baseline": 1.0},
        ], db_path=db)
    rolled = {r["patient_id"]: r for r in read_snapshot(db)[0]}
    assert rolled["222"]["baseline"] is None
    assert rolled["111"]["pct_change_6mo"] == -50.0

    with pytest.raises(ValueError, match="greater than 0"):
        save_np_baselines([{"patient_id": "222", "baseline": 0}], db_path=db)


def test_save_np_baselines_labels_by_slope_sign_and_skips_excluded(tmp_path):
    db = tmp_path / "state.sqlite3"
    ref = _write(
        tmp_path / "ref.csv",
        REF_HEADER + "".join(f"{pid},N{pid},,Thalamic,,\n" for pid in "abcd"),
    )
    notes = _write(tmp_path / "notes.csv", NOTES_HEADER)
    import_reference(db, ref, notes)
    save_eda_fits([
        {"patient_id": "a", "baseline": None, "fit_6mo": 5.0, "fit_12mo": 4.0, "fit_18mo": 3.0},
        {"patient_id": "b", "baseline": None, "fit_6mo": 3.0, "fit_12mo": 4.0, "fit_18mo": 5.0},
        {"patient_id": "c", "baseline": None, "fit_6mo": 5.0, "fit_12mo": 5.0, "fit_18mo": 5.0},
        {"patient_id": "d", "baseline": None, "fit_6mo": 9.0, "fit_12mo": 6.0, "fit_18mo": 3.0,
         "slope_exclusion": "no kept fit point by month 24"},
    ], db_path=db)
    save_np_baselines([{"patient_id": "a", "baseline": 10.0}], db_path=db)
    stored = {r["patient_id"]: r for r in read_snapshot(db)[0]}
    assert stored["a"]["pct_change_6mo"] == -50.0
    assert stored["a"]["responder_6mo"] == stored["a"]["responder_18mo"] == "Responders"
    assert stored["b"]["responder_12mo"] == "Non Responders"
    assert stored["c"]["responder_6mo"] is None
    assert stored["d"]["responder_6mo"] is None


def test_save_np_baselines_tail_rule_labels_bottom_and_top_30_percent_of_slopes(tmp_path):
    db = tmp_path / "state.sqlite3"
    ids = "abcdefghij"
    ref = _write(tmp_path / "ref.csv", REF_HEADER + "".join(f"{pid},N{pid},,Thalamic,,\n" for pid in ids))
    notes = _write(tmp_path / "notes.csv", NOTES_HEADER)
    import_reference(db, ref, notes)
    # slope = (fit_18 - fit_6) / 12; 'i' has zero slope, 'j' is excluded despite a steep drop
    slopes = {"a": -3, "b": -2, "c": -1, "d": 0.5, "e": 1, "f": 2, "g": 3, "h": 4, "i": 0}
    fits = [
        {"patient_id": pid, "baseline": None, "fit_6mo": 10.0, "fit_12mo": 10.0, "fit_18mo": 10.0 + 12 * s}
        for pid, s in slopes.items()
    ]
    fits.append({"patient_id": "j", "baseline": None, "fit_6mo": 10.0, "fit_12mo": 10.0, "fit_18mo": -50.0,
                 "slope_exclusion": "no kept fit point by month 24"})
    save_eda_fits(fits, db_path=db)
    save_np_baselines([], db_path=db, rule="tail")
    stored = {r["patient_id"]: r for r in read_snapshot(db)[0]}
    # 8 valid slopes -> 30% = 2 per side; middle and unusable slopes stay blank
    assert {pid: stored[pid]["responder_6mo"] for pid in ids} == {
        "a": "Responders", "b": "Responders", "c": None, "d": None, "e": None,
        "f": None, "g": "Non Responders", "h": "Non Responders", "i": None, "j": None,
    }
    assert all(stored[pid][f"responder_{m}mo"] == stored[pid]["responder_6mo"] for pid in ids for m in (12, 18))
    assert stored["a"]["responder_rule"] == "tail"


def test_save_np_baselines_can_switch_rule_back_to_slope_sign(tmp_path):
    db = tmp_path / "state.sqlite3"
    ref = _write(tmp_path / "ref.csv", REF_HEADER + "".join(f"{pid},N{pid},,Thalamic,,\n" for pid in "abc"))
    notes = _write(tmp_path / "notes.csv", NOTES_HEADER)
    import_reference(db, ref, notes)
    save_eda_fits([
        {"patient_id": pid, "baseline": None, "fit_6mo": 10.0, "fit_12mo": 10.0, "fit_18mo": 10.0 + 12 * s}
        for pid, s in (("a", -1), ("b", 0.5), ("c", 2))
    ], db_path=db)
    save_np_baselines([], db_path=db, rule="tail")
    assert all(r["responder_6mo"] is None for r in read_snapshot(db)[0])  # 3 slopes -> 30% = 0 per side
    save_np_baselines([], db_path=db)
    stored = {r["patient_id"]: r for r in read_snapshot(db)[0]}
    assert stored["a"]["responder_6mo"] == "Responders"
    assert stored["b"]["responder_6mo"] == stored["c"]["responder_6mo"] == "Non Responders"
    assert stored["a"]["responder_rule"] == "slope"
    with pytest.raises(ValueError):
        save_np_baselines([], db_path=db, rule="bogus")


def _tail_fixture(tmp_path):
    """10 patients: tail rule labels a,b Responders and g,h Non Responders; c-f, i (zero) and j (excluded) blank."""
    db = tmp_path / "state.sqlite3"
    ids = "abcdefghij"
    ref = _write(tmp_path / "ref.csv", REF_HEADER + "".join(f"{pid},N{pid},,Thalamic,,\n" for pid in ids))
    notes = _write(tmp_path / "notes.csv", NOTES_HEADER)
    import_reference(db, ref, notes)
    slopes = {"a": -3, "b": -2, "c": -1, "d": 0.5, "e": 1, "f": 2, "g": 3, "h": 4, "i": 0}
    fits = [
        {"patient_id": pid, "baseline": None, "fit_6mo": 10.0, "fit_12mo": 10.0, "fit_18mo": 10.0 + 12 * s}
        for pid, s in slopes.items()
    ]
    fits.append({"patient_id": "j", "baseline": None, "fit_6mo": 10.0, "fit_12mo": 10.0, "fit_18mo": -50.0,
                 "slope_exclusion": "no kept fit point by month 24"})
    save_eda_fits(fits, db_path=db)
    return db, ids


def _labels(db, ids):
    stored = {r["patient_id"]: r for r in read_snapshot(db)[0]}
    assert all(stored[pid][f"responder_{m}mo"] == stored[pid]["responder_6mo"] for pid in ids for m in (12, 18))
    return {pid: stored[pid]["responder_6mo"] for pid in ids}, stored


def test_save_np_baselines_overrides_add_to_rule_labels_and_survive_rule_switch(tmp_path):
    db, ids = _tail_fixture(tmp_path)
    save_np_baselines([], db_path=db, rule="tail", overrides=[
        {"patient_id": "d", "override": "Responders"},
        {"patient_id": "e", "override": "Non Responders"},
        {"patient_id": "j", "override": "Responders"},
        {"patient_id": "a", "override": "Exclude"},
    ])
    labels, stored = _labels(db, ids)
    # Overrides do not move the 30% cut: b, g, h keep their rule labels; c, f, i stay blank.
    assert labels == {
        "a": None, "b": "Responders", "c": None, "d": "Responders", "e": "Non Responders",
        "f": None, "g": "Non Responders", "h": "Non Responders", "i": None, "j": "Responders",
    }
    assert stored["d"]["responder_override"] == "Responders"
    assert stored["a"]["responder_override"] == "Exclude"
    assert stored["c"]["responder_override"] is None

    # A later save that sends no overrides keeps the stored ones, also under another rule.
    save_np_baselines([], db_path=db)
    labels, _ = _labels(db, ids)
    assert labels == {
        "a": None, "b": "Responders", "c": "Responders", "d": "Responders", "e": "Non Responders",
        "f": "Non Responders", "g": "Non Responders", "h": "Non Responders", "i": None, "j": "Responders",
    }

    # Sending None returns a patient to the rule's label.
    save_np_baselines([], db_path=db, overrides=[{"patient_id": "d", "override": None}])
    labels, stored = _labels(db, ids)
    assert labels["d"] == "Non Responders"
    assert stored["d"]["responder_override"] is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ([{"patient_id": "a", "override": "Maybe"}], "override for patient a must be"),
        ([{"patient_id": "zzz", "override": "Responders"}], "missing np_reference row for patient zzz"),
        ([{"patient_id": "a", "override": None}, {"patient_id": "a", "override": "Exclude"}], "duplicate patient_id a"),
        ([{"override": "Exclude"}], "missing patient_id"),
    ],
)
def test_save_np_baselines_rejects_bad_overrides_and_writes_nothing(tmp_path, overrides, message):
    db, ids = _tail_fixture(tmp_path)
    save_np_baselines([], db_path=db, rule="tail", overrides=[{"patient_id": "c", "override": "Responders"}])
    before, _ = _labels(db, ids)
    with pytest.raises(ValueError, match=message):
        save_np_baselines([{"patient_id": "a", "baseline": 4.0}], db_path=db, rule="slope", overrides=overrides)
    after, stored = _labels(db, ids)
    assert after == before
    assert stored["a"]["baseline"] is None
    assert stored["a"]["responder_rule"] == "tail"


def test_save_np_baselines_edits_stored_baseline_only_with_comment(tmp_path):
    db = tmp_path / "state.sqlite3"
    ref = _write(tmp_path / "ref.csv", REF_HEADER + "111,N1,,Thalamic,,\n")
    notes = _write(tmp_path / "notes.csv", NOTES_HEADER)
    import_reference(db, ref, notes)
    save_eda_fits([
        {"patient_id": "111", "baseline": None, "fit_6mo": 5.0, "fit_12mo": 4.0, "fit_18mo": 3.0},
    ], db_path=db)
    save_np_baselines([{"patient_id": "111", "baseline": 10.0}], db_path=db)

    with pytest.raises(ValueError, match="comment required"):
        save_np_baselines([{"patient_id": "111", "baseline": 12.0}], db_path=db)
    assert {r["patient_id"]: r for r in read_snapshot(db)[0]}["111"]["baseline"] == 10.0

    save_np_baselines([{"patient_id": "111", "baseline": 12.0, "comment": "manual override"}], db_path=db)
    edited = {r["patient_id"]: r for r in read_snapshot(db)[0]}["111"]
    assert edited["baseline"] == 12.0
    assert edited["comment"] == "manual override"
    assert edited["pct_change_6mo"] == pytest.approx((5.0 - 12.0) / 12.0 * 100)


def test_save_eda_fits_fills_blank_baseline_but_keeps_stored_one(tmp_path):
    db = tmp_path / "state.sqlite3"
    ref = _write(tmp_path / "ref.csv", REF_HEADER + "111,N1,,Thalamic,,\n222,N2,,Thalamic,,\n")
    notes = _write(tmp_path / "notes.csv", NOTES_HEADER)
    import_reference(db, ref, notes)
    save_np_baselines([{"patient_id": "111", "baseline": 9.0}], db_path=db)
    save_eda_fits([
        {"patient_id": "111", "baseline": 2.0, "fit_6mo": 5.0, "fit_12mo": 4.0, "fit_18mo": 3.0},
        {"patient_id": "222", "baseline": 2.0, "fit_6mo": 5.0, "fit_12mo": 4.0, "fit_18mo": 3.0},
    ], db_path=db)
    stored = {r["patient_id"]: r for r in read_snapshot(db)[0]}
    assert stored["111"]["baseline"] == 9.0
    assert stored["222"]["baseline"] == 2.0


def test_ntf_clip_windows_round_trip_missing_errors_and_survives_reimport(tmp_path):
    db = tmp_path / "state.sqlite3"
    with pytest.raises(FileNotFoundError, match="ntf_clip_windows"):
        read_ntf_clip_windows(db)

    ref = _write(tmp_path / "ref.csv", REF_HEADER + "111,N1,,Thalamic,,\n")
    notes = _write(tmp_path / "notes.csv", NOTES_HEADER)
    import_reference(db, ref, notes)
    # import_reference must not auto-create ntf_clip_windows
    with pytest.raises(RuntimeError, match="ntf_clip_windows missing"):
        read_ntf_clip_windows(db)

    assert save_ntf_clip_windows({"111": (0, None), "222": (0, 3), "333": (1, None)}, db_path=db) == 3
    assert read_ntf_clip_windows(db) == {"111": (0, None), "222": (0, 3), "333": (1, None)}

    # Re-importing CSV reference tables leaves ntf_clip_windows intact
    import_reference(db, ref, notes)
    assert read_ntf_clip_windows(db) == {"111": (0, None), "222": (0, 3), "333": (1, None)}

    # Replacing with empty dict keeps the table present with zero rows
    assert save_ntf_clip_windows({}, db_path=db) == 0
    assert read_ntf_clip_windows(db) == {}


def test_save_ntf_clip_windows_rejects_bad_input(tmp_path):
    db = tmp_path / "state.sqlite3"
    with pytest.raises(ValueError, match="missing patient_id"):
        save_ntf_clip_windows({"  ": (0, None)}, db_path=db)
    with pytest.raises(ValueError, match="start_offset_days"):
        save_ntf_clip_windows({"111": (True, None)}, db_path=db)
    with pytest.raises(ValueError, match="end_years"):
        save_ntf_clip_windows({"111": (0, "3")}, db_path=db)
    assert not db.exists()
