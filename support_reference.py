"""Test helper: point the reference store at a temp database built from a test CSV."""
from pathlib import Path

from rns_net_reorg.io.reference_db import import_reference


def point_reference_at(monkeypatch, reference_csv: Path) -> Path:
    reference_csv = Path(reference_csv)
    notes_csv = reference_csv.parent / "seizure_notes_empty.csv"
    notes_csv.write_text("pat_id,encounter_id,appt_time,seizure_frequency,freq_per_month\n", encoding="utf-8")
    db = reference_csv.parent / f"{reference_csv.stem}.sqlite3"
    import_reference(db, reference_csv, notes_csv)
    # Patch prediction_horizon BEFORE reference_db so importing prediction_horizon captures the real default for teardown.
    monkeypatch.setattr("rns_net_reorg.modeling.prediction_horizon.REFERENCE_DB", db)
    monkeypatch.setattr("rns_net_reorg.io.reference_db.REFERENCE_DB", db)
    return db
