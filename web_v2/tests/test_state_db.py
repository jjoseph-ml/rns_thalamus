"""state.sqlite3: bookmark and spike repositories, identity, timestamps, errors, concurrency, HTTP shape."""
import math
import os
import subprocess
import sqlite3
import sys
import threading
import time
from pathlib import Path

import pytest

from web_v2.dependencies import get_bookmark_repo
from web_v2.main import app
from web_v2.repositories.net_reorg_spike_bookmark import NetReorgSpikeBookmarkStore
from web_v2.repositories.sqlite_bookmark import SQLiteBookmarkRepository, normalize_time_sec
from web_v2.repositories.state_db import StateDB, StateStoreError

EMPTY_EVENT = {"bookmarked": False, "comment": None, "created_at": None, "status": None, "waveform": None}


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "state.sqlite3"


@pytest.fixture
def repo(db_path):
    return SQLiteBookmarkRepository(StateDB(db_path))


def _event(channel="LCMN1 - LCMN2", t=12.345, **extra):
    return {"bookmark_type": "event", "patient_id": "7000001", "session_id": 100,
            "channel": channel, "time_sec": t, "comment": "x", "status": "UnVerified",
            "waveform": "", "created_at": "2026-01-01T00:00:00+00:00", **extra}


def test_session_and_event_crud_and_identity(repo):
    repo.upsert_bookmark({"bookmark_type": "session", "patient_id": "7000001", "session_id": 100,
                          "comment": "s", "created_at": "2026-01-01T00:00:00+00:00"})
    repo.upsert_bookmark(_event())

    assert repo.get_bookmark("session", "7000001", 100)["comment"] == "s"
    assert repo.get_bookmark("event", "7000001", 100, "LCMN1 - LCMN2", 12.345)["comment"] == "x"
    assert len(repo.load_bookmarks()) == 2

    repo.delete_bookmark("event", "7000001", 100, "LCMN1 - LCMN2", 12.345)
    assert repo.get_bookmark("event", "7000001", 100, "LCMN1 - LCMN2", 12.345) is None
    assert repo.get_bookmark("session", "7000001", 100) is not None  # session row untouched


def test_time_and_channel_canonical_in_identity_and_payload(repo):
    repo.upsert_bookmark(_event(channel="  LCMN1 - LCMN2 ", t=12.3449))
    assert repo.get_bookmark("event", "7000001", 100, "LCMN1 - LCMN2", 12.345) is not None
    stored = repo.load_bookmarks()[0]
    assert stored["channel"] == "LCMN1 - LCMN2"
    assert stored["time_sec"] == 12.345


def test_non_finite_and_out_of_range_times_rejected(repo):
    for bad in (float("nan"), float("inf"), 1e308, -1e308, 10 ** 400):
        assert normalize_time_sec(bad) is None
        assert repo.get_bookmark("event", "7000001", 100, "LCMN1 - LCMN2", bad) is None
        with pytest.raises(ValueError):
            repo.upsert_bookmark(_event(t=bad))
    assert repo.load_bookmarks() == []


def test_update_keeps_created_at_and_patient_isolation(repo):
    repo.upsert_bookmark(_event())
    repo.upsert_bookmark(_event(comment="edited", created_at="2030-01-01T00:00:00+00:00"))
    got = repo.get_bookmark("event", "7000001", 100, "LCMN1 - LCMN2", 12.345)
    assert got["comment"] == "edited"
    assert got["created_at"] == "2026-01-01T00:00:00+00:00"
    assert repo.get_bookmark("event", "1111111", 100, "LCMN1 - LCMN2", 12.345) is None


def _run_threads(target, n):
    errors = []

    def wrapped(worker):
        try:
            target(worker)
        except Exception as exc:  # collected and asserted below
            errors.append(exc)

    threads = [threading.Thread(target=wrapped, args=(w,)) for w in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


def test_concurrent_bookmark_writes_lose_no_updates(db_path):
    # Separate StateDB instances on purpose: first use races on WAL/schema setup too
    def writer(worker):
        repo = SQLiteBookmarkRepository(StateDB(db_path))
        for i in range(10):
            repo.upsert_bookmark(_event(channel=f"ch{worker}", t=float(i)))

    assert _run_threads(writer, 8) == []
    assert len(SQLiteBookmarkRepository(StateDB(db_path)).load_bookmarks()) == 80


def test_concurrent_spike_writes_lose_no_updates(db_path):
    def writer(worker):
        store = NetReorgSpikeBookmarkStore(StateDB(db_path))
        for i in range(10):
            store.set_identified("7000001", worker * 100 + i, f"clip_{worker}_{i}.dat", True)

    assert _run_threads(writer, 8) == []
    assert len(NetReorgSpikeBookmarkStore(StateDB(db_path)).load("7000001")) == 80


def test_locked_db_surfaces_error_instead_of_waiting_forever(db_path):
    repo = SQLiteBookmarkRepository(StateDB(db_path))
    repo.load_bookmarks()  # create the schema first
    blocker = sqlite3.connect(db_path, isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")
    try:
        impatient = SQLiteBookmarkRepository(StateDB(db_path, busy_timeout_ms=100))
        with pytest.raises(StateStoreError, match="locked"):
            impatient.upsert_bookmark(_event())
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()


def test_unreadable_db_raises_instead_of_empty(tmp_path):
    repo = SQLiteBookmarkRepository(StateDB(tmp_path / "no_such_dir" / "state.sqlite3"))
    with pytest.raises(StateStoreError):
        repo.load_bookmarks()


_CHILD = """
import os, sys, time
from web_v2.repositories.sqlite_bookmark import SQLiteBookmarkRepository
from web_v2.repositories.state_db import StateDB
db, go, name = sys.argv[1:4]
open(f"{go}.{name}", "w").close()  # ready: imports done
while not os.path.exists(go):
    time.sleep(0.005)
repo = SQLiteBookmarkRepository(StateDB(db))
for i in range(5):
    repo.upsert_bookmark({"bookmark_type": "event", "patient_id": "7000001", "session_id": 1,
                          "channel": name, "time_sec": float(i)})
"""


def test_cold_start_across_processes_loses_no_rows(tmp_path):
    """Eight processes do first use of a nonexistent DB at the same moment (threads can miss this)."""
    db, go = tmp_path / "state.sqlite3", tmp_path / "go"
    root = Path(__file__).resolve().parents[2]
    procs = [subprocess.Popen([sys.executable, "-c", _CHILD, str(db), str(go), f"p{n}"],
                              cwd=root, stderr=subprocess.PIPE, text=True) for n in range(8)]
    try:
        deadline = time.monotonic() + 120
        while sum(os.path.exists(f"{go}.p{n}") for n in range(8)) < 8 and time.monotonic() < deadline:
            time.sleep(0.05)
        go.touch()
        for p in procs:
            _, err = p.communicate(timeout=120)
            assert p.returncode == 0, err
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
    assert len(SQLiteBookmarkRepository(StateDB(db)).load_bookmarks()) == 40


def test_http_bookmark_round_trip_exact_responses(app_client, tmp_path):
    prev = app.dependency_overrides[get_bookmark_repo]
    app.dependency_overrides[get_bookmark_repo] = lambda: SQLiteBookmarkRepository(
        StateDB(tmp_path / "http.sqlite3"))
    base = "/api/patient/7000001/session/100/bookmark"
    event_q = {"bookmark_type": "event", "channel": "LCMN1 - LCMN2", "time_sec": 12.345}
    try:
        assert app_client.get(base, params=event_q).json() == EMPTY_EVENT

        r = app_client.post(base, json={"bookmark_type": "event", "channel": "LCMN1 - LCMN2",
                                        "time_sec": 12.345, "comment": "spike", "status": "Verified",
                                        "waveform": "Artifacts"})
        first = r.json()
        assert r.status_code == 200
        assert first["ok"] is True and first["bookmarked"] is True
        assert first["comment"] == "spike" and first["status"] == "Verified" and first["waveform"] == "Artifacts"

        got = app_client.get(base, params=event_q).json()
        assert got == {"bookmarked": True, "comment": "spike", "created_at": first["created_at"],
                       "status": "Verified", "waveform": "Artifacts"}

        # Update keeps created_at; defaults apply to unknown status/waveform
        r = app_client.post(base, json={"bookmark_type": "event", "channel": "LCMN1 - LCMN2",
                                        "time_sec": 12.345, "comment": "again", "status": "bogus",
                                        "waveform": "nope"})
        assert r.json()["created_at"] == first["created_at"]
        assert r.json()["status"] == "UnVerified" and r.json()["waveform"] == ""

        events = app_client.get(base, params={"bookmark_type": "event_list"}).json()
        assert events["ok"] is True and [e["channel"] for e in events["events"]] == ["LCMN1 - LCMN2"]

        r = app_client.post(base, json={"comment": "session note"})
        assert r.json()["bookmarked"] is True and r.json()["status"] is None
        assert app_client.get(base).json() == {"bookmarked": True, "comment": "session note",
                                               "created_at": r.json()["created_at"]}

        r = app_client.post(base, json={"bookmark_type": "event", "channel": "LCMN1 - LCMN2",
                                        "time_sec": 12.345, "remove": True})
        assert r.json() == {"ok": True, "bookmarked": False}
        assert app_client.get(base, params=event_q).json() == EMPTY_EVENT

        r = app_client.post(base, json={"bookmark_type": "event", "channel": "", "time_sec": 1})
        assert r.status_code == 400
        for bad in (1e308, 10 ** 400):
            r = app_client.post(base, json={"bookmark_type": "event", "channel": "LCMN1", "time_sec": bad})
            assert r.status_code == 400
    finally:
        app.dependency_overrides[get_bookmark_repo] = prev
