"""Bookmarks in state.sqlite3: row-level lookup, upsert, delete. Payload is the full dict."""
import json
import math
from typing import Dict, List, Optional

from web_v2.repositories.base import BookmarkRepository
from web_v2.repositories.state_db import StateDB

SESSION_TIME_MS = -1  # session bookmarks: empty channel + fixed sentinel time
MAX_TIME_SEC = 9e12  # keeps round(t * 1000) well inside int64


def normalize_time_sec(v) -> Optional[float]:
    """Round to milliseconds. None for missing, non-numeric, non-finite, or out-of-range values."""
    try:
        t = round(float(v), 3)
    except (TypeError, ValueError, OverflowError):
        return None
    return t if math.isfinite(t) and abs(t) <= MAX_TIME_SEC else None


def _key(bookmark_type, patient_id, session_id, channel=None, time_sec=None):
    """Identity (type, patient, session, channel, time_ms). None if an event lacks channel or time."""
    btype = (bookmark_type or "session").strip().lower()
    pid = str(patient_id).strip()
    sid = int(session_id)
    if btype == "event":
        ch = (channel or "").strip()
        t = normalize_time_sec(time_sec)
        if not ch or t is None:
            return None
        return (btype, pid, sid, ch, round(t * 1000))
    return ("session", pid, sid, "", SESSION_TIME_MS)


_WHERE = "bookmark_type=? AND patient_id=? AND session_id=? AND channel=? AND time_ms=?"


class SQLiteBookmarkRepository(BookmarkRepository):
    def __init__(self, db: StateDB):
        self._db = db

    def load_bookmarks(self) -> List[Dict]:
        with self._db.transaction() as conn:
            rows = conn.execute("SELECT payload FROM bookmarks").fetchall()
        return [json.loads(r["payload"]) for r in rows]

    def get_bookmark(self, bookmark_type, patient_id, session_id, channel=None, time_sec=None) -> Optional[Dict]:
        key = _key(bookmark_type, patient_id, session_id, channel, time_sec)
        if key is None:
            return None
        with self._db.transaction() as conn:
            row = conn.execute(f"SELECT payload FROM bookmarks WHERE {_WHERE}", key).fetchone()
        return json.loads(row["payload"]) if row else None

    def upsert_bookmark(self, entry: Dict) -> Dict:
        key = _key(entry.get("bookmark_type"), entry.get("patient_id"), entry.get("session_id"),
                   entry.get("channel"), entry.get("time_sec"))
        if key is None:
            raise ValueError("Event bookmark requires channel and a finite time_sec")
        payload = dict(entry)
        payload["bookmark_type"], payload["patient_id"], payload["session_id"] = key[0], key[1], key[2]
        if key[0] == "event":  # store the canonical channel and time, same as the identity columns
            payload["channel"], payload["time_sec"] = key[3], key[4] / 1000
        with self._db.transaction(write=True) as conn:
            row = conn.execute(f"SELECT payload FROM bookmarks WHERE {_WHERE}", key).fetchone()
            if row:  # updates keep the original creation timestamp
                payload["created_at"] = json.loads(row["payload"]).get("created_at") or entry.get("created_at")
            conn.execute("INSERT OR REPLACE INTO bookmarks VALUES (?,?,?,?,?,?)", (*key, json.dumps(payload)))
        return payload

    def delete_bookmark(self, bookmark_type, patient_id, session_id, channel=None, time_sec=None) -> None:
        key = _key(bookmark_type, patient_id, session_id, channel, time_sec)
        if key is None:
            return
        with self._db.transaction(write=True) as conn:
            conn.execute(f"DELETE FROM bookmarks WHERE {_WHERE}", key)
