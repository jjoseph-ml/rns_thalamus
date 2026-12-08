"""Thumbnail cache: naming, hit/miss, source changes, failures, concurrency, nested files, CLI, HTTP."""
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from rns_ecog import thumbnails
from rns_ecog.thumbnails import SessionNotFound, cache_file, fresh_session_ids, session_thumbnail
from web_v2.dependencies import get_ecog_repo
from web_v2.main import app

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def patient(tmp_path):
    """Two scheduled sessions with tiny synthetic .dat files, in a throwaway patient folder."""
    folder = tmp_path / "patients" / "9000001"
    (folder / "metadata").mkdir(parents=True)
    (folder / "raw").mkdir()
    rows = [{"Filename": f"{name}.dat", "Sampling rate": 250, "ECoG length": 4,
             "ECoG pre-trigger length": 1, "Waveform count": 4,
             "Raw UTC Timestamp": f"2020-01-01T00:0{i}:00", "ECoG trigger": "Scheduled",
             **{f"Ch {c} name": f"MN{c} - MN{c + 1}" for c in range(1, 5)},
             **{f"Ch {c} enabled": "On" for c in range(1, 5)}}
            for i, name in enumerate(["a", "b"])]
    catalog = folder / "metadata" / "catalog.csv"
    pd.DataFrame(rows).to_csv(catalog, index=False)
    samples = np.random.default_rng(1).integers(450, 575, size=(250 * 4, 4), dtype=np.int16).tobytes()
    for name in ("a", "b"):
        (folder / "raw" / f"{name}.dat").write_bytes(samples)
    return folder, catalog, folder / "raw"


@pytest.fixture
def renders(monkeypatch):
    """Count real renders by wrapping the shared renderer."""
    calls = []
    real = thumbnails.render_session_png

    def spy(catalog_path, dat_folder, session_id):
        calls.append(session_id)
        return real(catalog_path, dat_folder, session_id)

    monkeypatch.setattr(thumbnails, "render_session_png", spy)
    return calls


def _get(patient, sid, **kw):
    folder, catalog, dat = patient
    return session_thumbnail(folder, catalog, dat, sid, **kw)


def _path(patient, sid):
    folder, catalog, dat = patient
    return cache_file(folder, catalog, dat, sid)


def _touch_mtime(path, offset_ns):
    t = os.stat(path).st_mtime_ns + offset_ns
    os.utime(path, ns=(t, t))


def test_miss_renders_then_hit_reads_cache(patient, renders):
    png, rendered = _get(patient, 0)
    assert rendered is True and png.startswith(PNG_MAGIC)
    assert _path(patient, 0).is_file()

    png2, rendered2 = _get(patient, 0)
    assert rendered2 is False and png2 == png
    assert renders == [0]  # the hit did not render


def test_catalog_change_alone_makes_stale(patient, renders):
    _, catalog, _ = patient
    _get(patient, 0)
    _touch_mtime(catalog, 5_000_000_000)
    assert _get(patient, 0)[1] is True
    assert renders == [0, 0]


def test_raw_change_below_catalog_mtime_still_makes_stale(patient, renders):
    """Regression: a max(catalog, raw) stamp would hide this when the catalog is newer."""
    folder, catalog, dat = patient
    _touch_mtime(catalog, 100_000_000_000)  # catalog far in the future
    _get(patient, 0)
    _touch_mtime(dat / "a.dat", 50_000_000_000)  # raw moves, still below the catalog
    assert _get(patient, 0)[1] is True
    assert renders == [0, 0]


def test_older_restored_source_makes_stale(patient, renders):
    folder, catalog, dat = patient
    _get(patient, 0)
    old = os.stat(catalog).st_mtime_ns - 100_000_000_000
    os.utime(dat / "a.dat", ns=(old, old))  # restored copy with an older mtime
    assert _get(patient, 0)[1] is True


def test_render_setting_change_misses_and_replaces_old_version(patient, renders, monkeypatch):
    folder = patient[0]
    _get(patient, 0)
    monkeypatch.setattr(thumbnails, "DPI", 50)
    assert _get(patient, 0)[1] is True
    versions = sorted(p.name for p in (folder / "cache" / "thumbnails").glob("0_*.png"))
    assert len(versions) == 2  # publishing never deletes
    assert thumbnails.prune_superseded(*patient[:3], 0) == 1  # the CLI prunes
    versions = sorted(p.name for p in (folder / "cache" / "thumbnails").glob("0_*.png"))
    assert versions == [_path(patient, 0).name]


def test_legacy_unversioned_png_is_left_alone_and_not_used(patient, renders):
    folder = patient[0]
    legacy = folder / "cache" / "thumbnails" / "0.png"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"legacy")
    png, rendered = _get(patient, 0)
    assert rendered is True and png != b"legacy"
    assert legacy.read_bytes() == b"legacy"


def test_storage_failure_returns_png_unless_strict(patient, renders, monkeypatch):
    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(thumbnails.os, "replace", boom)
    png, rendered = _get(patient, 1)
    assert rendered is True and png.startswith(PNG_MAGIC)
    assert not _path(patient, 1).exists()
    assert not list(_path(patient, 1).parent.glob("*.tmp")), "temp file leaked"
    with pytest.raises(OSError, match="disk full"):
        _get(patient, 1, strict=True)


def test_unreadable_or_removed_cache_file_renders(patient, renders, monkeypatch):
    _get(patient, 0)
    real_read = Path.read_bytes

    def flaky(self):
        if self.name.endswith(".png"):
            raise PermissionError("locked")
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", flaky)
    png, rendered = _get(patient, 0)
    assert rendered is True and png.startswith(PNG_MAGIC)
    assert renders == [0, 0]


def test_render_failure_propagates(patient, monkeypatch):
    def fail(*_a, **_k):
        raise RuntimeError("bad dat")

    monkeypatch.setattr(thumbnails, "render_session_png", fail)
    with pytest.raises(RuntimeError, match="bad dat"):
        _get(patient, 0)


def test_unknown_session_raises_not_found(patient):
    with pytest.raises(SessionNotFound):
        _get(patient, 99)


def test_concurrent_writes_to_one_session_are_atomic(patient, monkeypatch):
    """Eight threads store the same session at once: final file intact, no temp files left."""
    payloads = {}

    def fake_render(catalog_path, dat_folder, session_id):
        payload = PNG_MAGIC + bytes(threading.get_ident() % 251 for _ in range(50_000))
        payloads[threading.get_ident()] = payload
        return payload

    monkeypatch.setattr(thumbnails, "render_session_png", fake_render)
    errors = []

    def worker():
        try:
            _get(patient, 0, force=True, strict=True)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    final = _path(patient, 0)
    assert final.read_bytes() in payloads.values()
    assert list(final.parent.glob("*.tmp")) == []
    assert len(list(final.parent.glob("0_*.png"))) == 1


def test_two_publishers_with_different_versions_both_survive(patient, monkeypatch):
    """Deterministic: both writers reach publication before either finishes (no pruning on publish)."""
    folder = patient[0]
    cache = folder / "cache" / "thumbnails"
    names = ["0_key_sigA.png", "0_key_sigB.png"]
    barrier = threading.Barrier(2)
    real_replace = thumbnails._replace_with_retry

    def synced_replace(src, dst, attempts=10):
        barrier.wait(timeout=10)
        real_replace(src, dst, attempts)

    monkeypatch.setattr(thumbnails, "_replace_with_retry", synced_replace)
    errors = []

    def publish(name):
        try:
            thumbnails._store(cache / name, PNG_MAGIC + name.encode())
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=publish, args=(n,)) for n in names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert sorted(p.name for p in cache.glob("0_*.png")) == names


def test_batched_availability_follows_source_changes(patient, renders):
    folder, catalog, dat = patient
    assert fresh_session_ids(folder, catalog, dat) == set()
    _get(patient, 0)
    _get(patient, 1)
    assert fresh_session_ids(folder, catalog, dat) == {0, 1}
    _touch_mtime(dat / "b.dat", 10_000_000_000)
    assert fresh_session_ids(folder, catalog, dat) == {0}


def test_nested_recording_renders_is_available_and_is_not_regenerated(patient, renders):
    folder, catalog, dat = patient
    nested = dat / "sub"
    nested.mkdir()
    (dat / "b.dat").rename(nested / "b.dat")
    assert fresh_session_ids(folder, catalog, dat) == set()
    assert _get(patient, 1)[1] is True
    assert fresh_session_ids(folder, catalog, dat) == {1}
    assert _get(patient, 1)[1] is False


def test_cli_rerun_skips_nested_and_flat_recordings(tmp_path, patient):
    folder, catalog, dat = patient
    nested = dat / "sub"
    nested.mkdir()
    (dat / "b.dat").rename(nested / "b.dat")
    data_root = tmp_path / "cli_root"
    (data_root / "patients").mkdir(parents=True)
    folder.rename(data_root / "patients" / "9000001")
    env = {**os.environ, "RNS_DATA_PATH": str(data_root / "patients"), "MPLBACKEND": "Agg"}

    def run(*args):
        out = subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_thumbnails.py"), *args],
                             cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        return out.returncode, out.stdout.strip().splitlines()[-1]

    assert run() == (0, "Done: 2 generated, 0 skipped (cached), 0 errors, 0 superseded removed.")
    assert run() == (0, "Done: 0 generated, 2 skipped (cached), 0 errors, 0 superseded removed.")
    # a source change renders a new version; the default run keeps the old one, --prune removes it
    flat = data_root / "patients" / "9000001" / "raw" / "a.dat"
    t = os.stat(flat).st_mtime_ns + 10_000_000_000
    os.utime(flat, ns=(t, t))
    assert run() == (0, "Done: 1 generated, 1 skipped (cached), 0 errors, 0 superseded removed.")
    assert len(list((data_root / "patients" / "9000001" / "cache" / "thumbnails").glob("0_*.png"))) == 2
    assert run("--prune") == (0, "Done: 0 generated, 2 skipped (cached), 0 errors, 1 superseded removed.")
    assert len(list((data_root / "patients" / "9000001" / "cache" / "thumbnails").glob("0_*.png"))) == 1
    assert run("--force") == (0, "Done: 2 generated, 0 skipped (cached), 0 errors, 0 superseded removed.")


class _FakeRepo:
    def __init__(self, folder, catalog, dat):
        self._f, self._c, self._d = folder, catalog, dat

    def get_patient_folder(self, patient_id):
        return self._f

    def get_catalog_and_dat_folder(self, patient_id):
        return self._c, self._d


def test_http_routes_render_once_and_share_the_cache(app_client: TestClient, patient, renders):
    prev = app.dependency_overrides[get_ecog_repo]
    app.dependency_overrides[get_ecog_repo] = lambda: _FakeRepo(*patient)
    try:
        api = app_client.get("/api/patient/9000001/session/0/plot/raw?thumbnail=1")
        assert api.status_code == 200 and api.headers["content-type"] == "image/png"
        assert api.content.startswith(PNG_MAGIC)
        net = app_client.get("/api/net-reorg/patient/9000001/session/0/plot/raw?thumbnail=1")
        assert net.status_code == 200 and net.content == api.content
        assert renders == [0]  # the second route reused the first route's render
        assert app_client.get("/api/patient/9000001/session/99/plot/raw?thumbnail=1").status_code == 404
    finally:
        app.dependency_overrides[get_ecog_repo] = prev
