"""Reference tables in state.sqlite3, imported from NP_Reference.csv and the seizure notes CSV.

Import parses and validates both CSVs before touching the database (so a bad file
changes nothing), then replaces the two tables in one transaction. Readers take one
snapshot of both tables. Raw values are stored as text, so existing reader rules
(date parsing, duplicate-date filtering) are unchanged.
"""
from __future__ import annotations

import csv
import math
import sqlite3
from pathlib import Path

from rns_net_reorg.config import STATE_DB
from rns_net_reorg.io.outcome_math import (
    RESPONDER_OVERRIDES,
    RESPONDER_RULES,
    RULE_SLOPE,
    apply_stored_fit_outcomes,
)

REFERENCE_DB = STATE_DB

# (SQL column, NP_Reference.csv header). Duplicate ResponderStatus headers: first occurrence wins.
REF_COLUMNS = [
    ("patient_id", "Patient ID"),
    ("note_patient_id", "Note_Pat_id"),
    ("date_first_implant", "Date_First_Implant"),
    ("implant_location", "Implant_Location"),
    ("localization", "Localization"),
    ("baseline", "Baseline"),
    ("pct_change_6mo", "PctChangeInSeizureRate_6mo"),
    ("pct_change_12mo", "PctChangeInSeizureRate_12mo"),
    ("pct_change_18mo", "PctChangeInSeizureRate_18mo"),
    ("responder_6mo", "ResponderStatus_6mo"),
    ("responder_12mo", "ResponderStatus_12mo"),
    ("responder_18mo", "ResponderStatus_18mo"),
]
PCT_COLUMNS = {"pct_change_6mo", "pct_change_12mo", "pct_change_18mo"}
FIT_COLUMNS = ("fit_6mo", "fit_12mo", "fit_18mo")
FLOAT_COLUMNS = PCT_COLUMNS | {"baseline"} | set(FIT_COLUMNS)

REF_DDL = """
CREATE TABLE np_reference (
    patient_id          TEXT PRIMARY KEY,
    note_patient_id     TEXT UNIQUE,
    date_first_implant  TEXT,
    implant_location    TEXT,
    localization        TEXT,
    baseline            REAL,
    fit_6mo             REAL,
    fit_12mo            REAL,
    fit_18mo            REAL,
    pct_change_6mo      REAL,
    pct_change_12mo     REAL,
    pct_change_18mo     REAL,
    responder_6mo       TEXT,
    responder_12mo      TEXT,
    responder_18mo      TEXT
)"""
NOTES_DDL = """
CREATE TABLE seizure_freq_from_notes (
    pat_id             TEXT NOT NULL,
    patient_id         TEXT,
    encounter_id       TEXT NOT NULL,
    appt_time          TEXT NOT NULL,
    seizure_frequency  TEXT,
    freq_per_month     TEXT,
    PRIMARY KEY (pat_id, encounter_id)
)"""
NTF_WINDOWS_DDL = """
CREATE TABLE ntf_clip_windows (
    patient_id        TEXT PRIMARY KEY,
    start_offset_days INTEGER NOT NULL,
    end_years         INTEGER
)"""


def _float_or_none(text: str, where: str):
    """Empty or NaN -> NULL. Infinities are kept: pandas reads them and the audit handles them."""
    if not text:
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"{where}: not a number: {text!r}") from exc
    return None if math.isnan(value) else value


def parse_reference_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    header = rows[0]
    if "Patient ID" not in header:
        raise ValueError(f"{path}: missing required column 'Patient ID'")
    # Only Patient ID is required; other columns that are absent are stored as NULL.
    index = {sql: (header.index(csv_name) if csv_name in header else None) for sql, csv_name in REF_COLUMNS}
    records, seen_ids, seen_notes = [], set(), set()
    for line_no, values in enumerate(rows[1:], start=2):
        if not any(v.strip() for v in values):
            continue
        rec = {sql: (values[i].strip() if i is not None and i < len(values) else "") for sql, i in index.items()}
        where = f"{path}:{line_no}"
        if not rec["patient_id"]:
            raise ValueError(f"{where}: missing Patient ID")
        if rec["patient_id"] in seen_ids:
            raise ValueError(f"{where}: duplicate Patient ID {rec['patient_id']!r}")
        seen_ids.add(rec["patient_id"])
        if rec["note_patient_id"]:
            if rec["note_patient_id"] in seen_notes:
                raise ValueError(f"{where}: ambiguous Note_Pat_id {rec['note_patient_id']!r}")
            seen_notes.add(rec["note_patient_id"])
        for sql in index:
            if sql in FLOAT_COLUMNS:
                rec[sql] = _float_or_none(rec[sql], where)
            else:
                rec[sql] = rec[sql] or None
        records.append(rec)
    return records


def parse_notes_csv(path: Path, note_to_patient: dict[str, str]) -> list[tuple]:
    seen = set()
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for line_no, row in enumerate(csv.DictReader(handle), start=2):
            pat_id = row["pat_id"].strip()
            encounter = row["encounter_id"].strip()
            if (pat_id, encounter) in seen:
                raise ValueError(f"{path}:{line_no}: duplicate encounter {pat_id}/{encounter}")
            seen.add((pat_id, encounter))
            rows.append((
                pat_id,
                note_to_patient.get(pat_id),  # None when the note ID is not in the cohort
                encounter,
                row["appt_time"].strip(),
                row["seizure_frequency"].strip() or None,
                row["freq_per_month"].strip() or None,
            ))
    return rows


def import_reference(db_path, reference_csv: Path, notes_csv: Path) -> dict:
    """Replace np_reference and seizure_freq_from_notes from the CSVs. All-or-nothing."""
    reference = parse_reference_csv(reference_csv)
    note_map = {r["note_patient_id"]: r["patient_id"] for r in reference if r["note_patient_id"]}
    notes = parse_notes_csv(notes_csv, note_map)

    conn = sqlite3.connect(db_path, timeout=5, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DROP TABLE IF EXISTS np_reference")
            conn.execute("DROP TABLE IF EXISTS seizure_freq_from_notes")
            conn.execute(REF_DDL)
            conn.execute(NOTES_DDL)
            conn.executemany(
                f"INSERT INTO np_reference ({', '.join(s for s, _ in REF_COLUMNS)}) "
                f"VALUES ({', '.join('?' for _ in REF_COLUMNS)})",
                [tuple(r[s] for s, _ in REF_COLUMNS) for r in reference],
            )
            conn.executemany("INSERT INTO seizure_freq_from_notes VALUES (?, ?, ?, ?, ?, ?)", notes)
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()
    return {
        "np_reference": len(reference),
        "seizure_freq_from_notes": len(notes),
        "unmapped_note_rows": sum(1 for n in notes if n[1] is None),
    }


OUTCOME_COLUMNS = (
    "baseline",
    "pct_change_6mo",
    "pct_change_12mo",
    "pct_change_18mo",
    "responder_6mo",
    "responder_12mo",
    "responder_18mo",
    "responder_rule",
)
PERSISTED_COLUMNS = FIT_COLUMNS + OUTCOME_COLUMNS + ("comment", "slope_exclusion", "responder_override")


def _ensure_outcome_columns(conn):
    existing = {row[1] for row in conn.execute("PRAGMA table_info(np_reference)")}
    types = {name: ("REAL" if name in FLOAT_COLUMNS else "TEXT") for name in PERSISTED_COLUMNS}
    for name in PERSISTED_COLUMNS:
        if name not in existing:
            conn.execute(f"ALTER TABLE np_reference ADD COLUMN {name} {types[name]}")


def _connect(db_path):
    db = Path(db_path) if db_path is not None else Path(REFERENCE_DB)
    if not db.is_file():
        raise FileNotFoundError(f"Reference database not found at {db}; run import_reference() first.")
    return sqlite3.connect(db, timeout=5, isolation_level=None)


def save_eda_fits(rows: list[dict], db_path=None) -> int:
    """Write fit rates and slope exclusion. Fill baseline only where none is stored. Does not write % or responder."""
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            _ensure_outcome_columns(conn)
            for row in rows:
                pid = row["patient_id"]
                fits = tuple(row[column] for column in FIT_COLUMNS)
                cursor = conn.execute(
                    "UPDATE np_reference SET fit_6mo=?, fit_12mo=?, fit_18mo=?, baseline=COALESCE(baseline, ?), slope_exclusion=? WHERE patient_id=?",
                    fits + (row.get("baseline"), row.get("slope_exclusion"), pid),
                )
                if cursor.rowcount != 1:
                    raise ValueError(f"missing np_reference row for patient {pid}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()
    return len(rows)


def _parse_new_baselines(new_baselines) -> dict[str, tuple[float, str | None]]:
    if not isinstance(new_baselines, list):
        raise ValueError("baselines must be a list")
    parsed = {}
    for item in new_baselines:
        if not isinstance(item, dict):
            raise ValueError("each baseline update must be an object")
        pid = str(item.get("patient_id") or "").strip()
        if not pid:
            raise ValueError("missing patient_id")
        if pid in parsed:
            raise ValueError(f"duplicate patient_id {pid}")
        baseline = item.get("baseline")
        if isinstance(baseline, bool) or not isinstance(baseline, (int, float)):
            raise ValueError(f"baseline for patient {pid} must be a number greater than 0")
        if not math.isfinite(baseline) or not (baseline > 0):
            raise ValueError(f"baseline for patient {pid} must be a number greater than 0")
        comment = str(item.get("comment") or "").strip() or None
        parsed[pid] = (float(baseline), comment)
    return parsed


def _parse_overrides(overrides) -> dict[str, str | None]:
    if not isinstance(overrides, list):
        raise ValueError("overrides must be a list")
    parsed = {}
    for item in overrides:
        if not isinstance(item, dict):
            raise ValueError("each override must be an object")
        pid = str(item.get("patient_id") or "").strip()
        if not pid:
            raise ValueError("missing patient_id")
        if pid in parsed:
            raise ValueError(f"duplicate patient_id {pid}")
        value = item.get("override")
        if value is not None and value not in RESPONDER_OVERRIDES:
            raise ValueError(f"override for patient {pid} must be one of {', '.join(RESPONDER_OVERRIDES)}, or null")
        parsed[pid] = value
    return parsed


def save_np_baselines(new_baselines, db_path=None, rule=RULE_SLOPE, overrides=()) -> int:
    """Merge new baselines and responder overrides, recompute % and labels for the whole table. All-or-nothing.

    Changing a stored baseline requires a comment, which is saved on the row.
    `overrides` lists only changed rows as {"patient_id", "override"}; override None returns the row to the
    rule label. Rows not listed keep their stored override.
    """
    if rule not in RESPONDER_RULES:
        raise ValueError(f"unknown responder rule {rule!r}")
    updates = _parse_new_baselines(new_baselines)
    override_updates = _parse_overrides(list(overrides))
    conn = _connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            _ensure_outcome_columns(conn)
            try:
                rows = [dict(r) for r in conn.execute("SELECT * FROM np_reference")]
            except sqlite3.OperationalError as exc:
                raise RuntimeError(
                    f"Reference tables missing in {Path(db_path) if db_path is not None else Path(REFERENCE_DB)}; "
                    "run import_reference() first."
                ) from exc
            by_id = {row["patient_id"]: row for row in rows}
            for pid, (baseline, comment) in updates.items():
                stored = by_id.get(pid)
                if stored is None:
                    raise ValueError(f"missing np_reference row for patient {pid}")
                previous = stored.get("baseline")
                if previous is not None and previous != baseline and comment is None:
                    raise ValueError(f"comment required to change stored baseline for patient {pid}")
                if comment is not None:
                    conn.execute("UPDATE np_reference SET comment=? WHERE patient_id=?", (comment, pid))
                stored["baseline"] = baseline
            for pid, override in override_updates.items():
                stored = by_id.get(pid)
                if stored is None:
                    raise ValueError(f"missing np_reference row for patient {pid}")
                conn.execute("UPDATE np_reference SET responder_override=? WHERE patient_id=?", (override, pid))
                stored["responder_override"] = override
            apply_stored_fit_outcomes(rows, rule)
            for row in rows:
                row["responder_rule"] = rule
            assignments = ", ".join(f"{column}=?" for column in OUTCOME_COLUMNS)
            for row in rows:
                cursor = conn.execute(
                    f"UPDATE np_reference SET {assignments} WHERE patient_id=?",
                    tuple(row[column] for column in OUTCOME_COLUMNS) + (row["patient_id"],),
                )
                if cursor.rowcount != 1:
                    raise ValueError(f"missing np_reference row for patient {row['patient_id']}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()
    return len(rows)


def read_snapshot(db_path=None) -> tuple[list[dict], list[dict]]:
    """Both reference tables in one read transaction. Missing DB or tables raise."""
    db = Path(db_path) if db_path is not None else Path(REFERENCE_DB)
    if not db.is_file():
        raise FileNotFoundError(f"Reference database not found at {db}; run import_reference() first.")
    conn = sqlite3.connect(db, timeout=5, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN")
        try:
            reference = [dict(r) for r in conn.execute("SELECT * FROM np_reference")]
            notes = [dict(r) for r in conn.execute("SELECT * FROM seizure_freq_from_notes")]
        except sqlite3.OperationalError as exc:
            raise RuntimeError(f"Reference tables missing in {db}; run import_reference() first.") from exc
        conn.execute("COMMIT")
        return reference, notes
    finally:
        conn.close()


def read_ntf_clip_windows(db_path=None) -> dict[str, tuple[int, int | None]]:
    """Read per-patient NTF clip windows from state.sqlite3. Missing DB or table raises."""
    db = Path(db_path) if db_path is not None else Path(REFERENCE_DB)
    if not db.is_file():
        raise FileNotFoundError(
            f"Reference database not found at {db}; populate ntf_clip_windows before running NTF."
        )
    conn = sqlite3.connect(db, timeout=5, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN")
        try:
            rows = conn.execute(
                "SELECT patient_id, start_offset_days, end_years FROM ntf_clip_windows"
            ).fetchall()
        except sqlite3.OperationalError as exc:
            raise RuntimeError(
                f"Table ntf_clip_windows missing in {db}; run save_ntf_clip_windows() first."
            ) from exc
        conn.execute("COMMIT")
        return {
            str(r["patient_id"]): (
                int(r["start_offset_days"]),
                None if r["end_years"] is None else int(r["end_years"]),
            )
            for r in rows
        }
    finally:
        conn.close()


def save_ntf_clip_windows(windows: dict[str, tuple[int, int | None]], db_path=None) -> int:
    """Replace ntf_clip_windows in state.sqlite3. All-or-nothing."""
    if not isinstance(windows, dict):
        raise ValueError("windows must be a dict mapping patient_id to (start_offset_days, end_years)")
    rows = []
    seen = set()
    for raw_pid, spec in windows.items():
        pid = str(raw_pid).strip()
        if not pid:
            raise ValueError("missing patient_id")
        if pid in seen:
            raise ValueError(f"duplicate patient_id {pid!r}")
        seen.add(pid)
        if not isinstance(spec, (tuple, list)) or len(spec) != 2:
            raise ValueError(f"window for patient {pid} must be (start_offset_days, end_years)")
        start_offset_days, end_years = spec
        if isinstance(start_offset_days, bool) or not isinstance(start_offset_days, int):
            raise ValueError(f"start_offset_days for patient {pid} must be an int")
        if end_years is not None and (isinstance(end_years, bool) or not isinstance(end_years, int)):
            raise ValueError(f"end_years for patient {pid} must be an int or None")
        rows.append((pid, start_offset_days, end_years))

    db = Path(db_path) if db_path is not None else Path(REFERENCE_DB)
    conn = sqlite3.connect(db, timeout=5, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DROP TABLE IF EXISTS ntf_clip_windows")
            conn.execute(NTF_WINDOWS_DDL)
            conn.executemany(
                "INSERT INTO ntf_clip_windows (patient_id, start_offset_days, end_years) VALUES (?, ?, ?)",
                rows,
            )
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()
    return len(rows)
