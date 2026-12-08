"""state.sqlite3: stdlib sqlite3, short-lived connections, WAL, parameterized SQL.

Every failure raises StateStoreError (an OSError, so existing handlers map it to 500).
A failed read is never returned as empty state.
"""
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS bookmarks (
    bookmark_type TEXT NOT NULL,
    patient_id    TEXT NOT NULL,
    session_id    INTEGER NOT NULL,
    channel       TEXT NOT NULL,
    time_ms       INTEGER NOT NULL,
    payload       TEXT NOT NULL,
    PRIMARY KEY (bookmark_type, patient_id, session_id, channel, time_ms)
);
CREATE TABLE IF NOT EXISTS spike_annotations (
    patient_id TEXT NOT NULL,
    clip_index INTEGER NOT NULL,
    payload    TEXT NOT NULL,
    PRIMARY KEY (patient_id, clip_index)
);
"""

# WAL and schema are set up once per database file per process, shared by all StateDB instances.
_init_lock = threading.Lock()
_ready_paths = set()


class StateStoreError(OSError):
    """The state database could not be opened, read, or written."""


class StateDB:
    def __init__(self, path, busy_timeout_ms: int = 5000):
        self.path = Path(path)
        self._busy_timeout_ms = int(busy_timeout_ms)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=self._busy_timeout_ms / 1000, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
        return conn

    def _init(self, conn: sqlite3.Connection) -> None:
        key = os.path.abspath(self.path)
        with _init_lock:
            if key in _ready_paths:
                return
            # The busy handler does not cover the WAL switch: retry "locked" until the timeout
            deadline = time.monotonic() + self._busy_timeout_ms / 1000
            while True:
                try:
                    if conn.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
                        conn.execute("PRAGMA journal_mode=WAL")
                    conn.executescript(SCHEMA)
                    break
                except sqlite3.OperationalError as exc:
                    if "locked" not in str(exc) or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
            _ready_paths.add(key)

    @contextmanager
    def transaction(self, write: bool = False):
        """Yield a connection inside one transaction. BEGIN IMMEDIATE for writes."""
        try:
            conn = self._connect()
        except sqlite3.Error as exc:
            raise StateStoreError(f"Cannot open state database {self.path}: {exc}") from exc
        try:
            self._init(conn)
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        except sqlite3.Error as exc:
            raise StateStoreError(f"State database error at {self.path}: {exc}") from exc
        finally:
            conn.close()
