"""Whole-ECoG spike identifications keyed by (patient_id, clip_index) in state.sqlite3."""
import json
from datetime import datetime, timezone
from typing import Dict, Optional

from web_v2.repositories.state_db import StateDB


class NetReorgSpikeBookmarkStore:
    def __init__(self, db: StateDB):
        self._db = db

    def load(self, patient_id: str) -> Dict[str, Dict]:
        with self._db.transaction() as conn:
            rows = conn.execute(
                "SELECT clip_index, payload FROM spike_annotations WHERE patient_id=?", (str(patient_id),)
            ).fetchall()
        return {str(r["clip_index"]): json.loads(r["payload"]) for r in rows}

    def get(self, patient_id: str, original_index: int) -> Optional[Dict]:
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT payload FROM spike_annotations WHERE patient_id=? AND clip_index=?",
                (str(patient_id), int(original_index)),
            ).fetchone()
        return json.loads(row["payload"]) if row else None

    def set_identified(
        self,
        patient_id: str,
        original_index: int,
        filename: str,
        identified: bool,
        context: Optional[Dict] = None,
    ) -> Optional[Dict]:
        pid, idx = str(patient_id), int(original_index)
        with self._db.transaction(write=True) as conn:
            if not identified:
                conn.execute("DELETE FROM spike_annotations WHERE patient_id=? AND clip_index=?", (pid, idx))
                return None
            row = conn.execute(
                "SELECT payload FROM spike_annotations WHERE patient_id=? AND clip_index=?", (pid, idx)
            ).fetchone()
            now = datetime.now(timezone.utc).isoformat()
            entry = {
                "original_index": idx,
                "filename": str(filename),
                # re-identifying keeps the original timestamp
                "identified_at": json.loads(row["payload"]).get("identified_at", now) if row else now,
            }
            if context:
                entry.update(context)
            conn.execute("INSERT OR REPLACE INTO spike_annotations VALUES (?,?,?)", (pid, idx, json.dumps(entry)))
        return entry

    def replace_all(self, patient_id: str, identified: Dict[str, Dict]) -> None:
        """Replace every identification for one patient (test reset and restore)."""
        pid = str(patient_id)
        with self._db.transaction(write=True) as conn:
            conn.execute("DELETE FROM spike_annotations WHERE patient_id=?", (pid,))
            conn.executemany(
                "INSERT INTO spike_annotations VALUES (?,?,?)",
                [(pid, int(k), json.dumps(v)) for k, v in identified.items()],
            )
