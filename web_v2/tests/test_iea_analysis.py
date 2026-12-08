"""Behavior checks for patient-wide IEA processing, using only synthetic recordings."""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from web_v2 import iea_analysis as analysis
from web_v2.dependencies import get_bookmark_repo, get_ecog_repo
from web_v2.main import app


@pytest.fixture
def recordings(tmp_path, monkeypatch):
    signals = {}
    for patient_id, scale in (("p1", 1), ("p2", 2)):
        folder = tmp_path / patient_id
        (folder / "metadata").mkdir(parents=True)
        (folder / "raw").mkdir()
        rows = []
        for i, trigger in enumerate(("Scheduled", "", "Scheduled", "Real_Time", "Scheduled")):
            signal = np.tile(np.arange(600) % 7, (4, 1)) * scale * (i + 1)
            signal[:, 300] += 500
            signals[patient_id, i] = signal.astype(float)
            filename = f"clip_{i}.dat"
            if i != 4:
                (signal.T + 512).astype(np.int16).tofile(folder / "raw" / filename)
            row = {"Filename": filename, "Sampling rate": 100, "ECoG length": 6,
                   "Waveform count": 4, "ECoG trigger": trigger}
            for ch in range(1, 5):
                row[f"Ch {ch} name"] = f"C{ch}"
                row[f"Ch {ch} enabled"] = "On"
            rows.append(row)
        pd.DataFrame(rows).to_csv(folder / "metadata" / "catalog.csv", index=False)

    repo = Mock()
    repo.list_patient_ids.return_value = ["p1", "p2", "missing_folders"]
    repo.get_patient_folder.side_effect = lambda pid: tmp_path / pid
    repo.get_catalog_and_dat_folder.side_effect = lambda pid: (
        (None, None) if pid == "missing_folders" else
        (tmp_path / pid / "metadata" / "catalog.csv", tmp_path / pid / "raw")
    )
    repo.load_stim_session_ids.return_value = {("p1", 0), ("p2", 2)}
    bookmarks = Mock()
    bookmarks.load_bookmarks.return_value = [
        {"patient_id": "p1", "session_id": 2, "bookmark_type": "event", "channel": "C1", "time_sec": 1},
        {"patient_id": "p2", "session_id": 2, "bookmark_type": "event", "channel": "C1", "time_sec": 1},
    ]
    monkeypatch.setitem(app.dependency_overrides, get_ecog_repo, lambda: repo)
    monkeypatch.setitem(app.dependency_overrides, get_bookmark_repo, lambda: bookmarks)
    # Exercise actual calculations cheaply; a separate test uses a real spawned process.
    monkeypatch.setattr(analysis, "ProcessPoolExecutor", ThreadPoolExecutor)
    return tmp_path, repo, bookmarks, signals


@pytest.mark.parametrize(
    ("patient_id", "endpoint"),
    [
        ("unknown", "run"),
        ("unknown", "z-histogram"),
        ("missing_folders", "trigger-types"),
        ("missing_folders", "run"),
        ("missing_folders", "global"),
    ],
)
def test_http_missing_patient_and_folders(app_client, recordings, endpoint, patient_id):
    url = "/api/iea-detection-global/run" if endpoint == "global" else f"/api/iea-detection/{endpoint}"
    response = app_client.get(url, params={"patient_id": patient_id})
    if endpoint == "z-histogram":
        assert response.status_code == 200
        assert response.json() == {"bin_edges": analysis.IEA_Z_HISTOGRAM_BIN_EDGES, "counts": []}
    else:
        assert response.status_code == 404
        detail = "Patient not found" if patient_id == "unknown" else (
            "Patient data folders missing" if endpoint == "trigger-types" else "Patient folders not found"
        )
        assert response.json() == {"detail": detail}


def test_http_filters_original_indices_and_patient_isolation(app_client, recordings):
    assert app_client.get("/api/iea-detection/trigger-types?patient_id=p1").json() == [
        "Real_Time", "Scheduled", "—"
    ]
    url = "/api/iea-detection/run"
    params = {"patient_id": "p1", "exclude_stim": True, "trigger_type": "Scheduled"}
    result = app_client.get(url, params=params).json()
    assert [r["session_id"] for r in result] == [2]
    assert result[0]["trigger"] == "Scheduled"
    assert result[0]["duration_sec"] == 6
    assert result[0]["bookmark_event_count"] == 1
    params["patient_id"] = "p2"
    assert [r["session_id"] for r in app_client.get(url, params=params).json()] == [0]
    assert [r["session_id"] for r in app_client.get(url, params={"patient_id": "p1", "trigger_type": "—"}).json()] == [1]
    assert app_client.get(url, params={"patient_id": "p1", "trigger_type": "absent"}).json() == []
    assert app_client.get("/api/iea-detection-global/run?patient_id=p1&trigger_type=absent").json() == []
    hist = app_client.get("/api/iea-detection/z-histogram?patient_id=p1&trigger_type=absent").json()
    assert hist["counts"] == [0] * (len(hist["bin_edges"]) - 1)


def test_http_numerical_results_and_global_baseline(app_client, recordings):
    _, _, _, signals = recordings
    ll = np.array([np.abs(np.diff(signals["p1", 0][0, j - 3:j + 1])).sum() / 4 for j in range(3, 600)])
    z = (ll - ll.mean()) / ll.std()
    result = app_client.get("/api/iea-detection/run?patient_id=p1&trigger_type=Scheduled").json()
    assert [r["session_id"] for r in result] == [0, 2]
    channel = result[0]["channels"][0]
    assert channel["channel_name"] == "C1"
    assert channel["base_ll"] == pytest.approx(ll.mean())
    assert channel["base_std"] == pytest.approx(ll.std())
    assert channel["max_ll"] == pytest.approx(ll.max())
    assert channel["max_z"] == pytest.approx(z.max())
    assert channel["max_z_time"] == pytest.approx((np.argmax(z) + 3) / 100)
    assert channel["sec_above_3sigma"] == pytest.approx(np.sum(z >= 3) / 100)
    assert result[0]["events_above_10_count"] == 4
    hist = app_client.get("/api/iea-detection/z-histogram?patient_id=p1&trigger_type=Scheduled&exclude_stim=true").json()
    other_ll = np.array([np.abs(np.diff(signals["p1", 2][0, j - 3:j + 1])).sum() / 4 for j in range(3, 600)])
    other_z = (other_ll - other_ll.mean()) / other_ll.std()
    assert hist["counts"] == (np.histogram(other_z, bins=hist["bin_edges"])[0] * 4).tolist()
    global_result = app_client.get("/api/iea-detection-global/run?patient_id=p1&trigger_type=Scheduled").json()
    combined = np.concatenate([ll, other_ll])
    for r in global_result:
        assert r["channels"][0]["base_ll"] == pytest.approx(combined.mean())
        assert r["channels"][0]["base_std"] == pytest.approx(combined.std())
        assert r["events_above_10_count"] == 0
        # Global mode currently omits per-recording display metadata; preserve its shape.
        assert "trigger" not in r and "bookmark_event_count" not in r


@pytest.mark.parametrize("window,clamped", [(0, 0.01), (20, 10.0)])
def test_http_window_limits(app_client, recordings, monkeypatch, window, clamped):
    worker = Mock(return_value={"session_id": 0, "filename": "clip_0.dat", "channels": [], "events_above_10_count": 0})
    monkeypatch.setattr(analysis, "_iea_detection_one_session", worker)
    response = app_client.get("/api/iea-detection/run", params={"patient_id": "p1", "window_sec": window})
    assert response.status_code == 200
    assert all(call.args[4] == clamped for call in worker.call_args_list)
    histogram_worker = Mock(return_value=[0] * 16)
    monkeypatch.setattr(analysis, "_iea_z_histogram_one_session", histogram_worker)
    app_client.get("/api/iea-detection/z-histogram", params={"patient_id": "p1", "window_sec": window, "z_window_sec": 999})
    assert all(call.args[4:6] == (clamped, 0) for call in histogram_worker.call_args_list)


def test_http_cache_backfill_refresh_corruption_and_storage_errors(app_client, recordings, monkeypatch):
    root, _, bookmarks, _ = recordings
    url = "/api/iea-detection/run?patient_id=p1&trigger_type=Scheduled"
    original = app_client.get(url).json()
    path = root / "p1/cache/iea_detect/window-0p04_trigger-scheduled_excludeStim-0.json"
    cached = json.loads(path.read_text())
    assert cached["meta"]["schema_version"] == 3
    assert all("bookmark_event_count" not in r for r in cached["results"])
    bookmarks.load_bookmarks.return_value = []
    with monkeypatch.context() as patch:
        patch.setattr(analysis, "_iea_detection_one_session", Mock(side_effect=AssertionError("cache miss")))
        fresh = app_client.get(url).json()
        assert [r["bookmark_event_count"] for r in fresh] == [0, 0]
        cached["meta"]["schema_version"] = 2
        for row in cached["results"]:
            row["events_above_10_count"] = 999
        path.write_text(json.dumps(cached))
        backfilled = app_client.get(url).json()
        assert [r["events_above_10_count"] for r in backfilled] == [r["events_above_10_count"] for r in original]
        assert json.loads(path.read_text())["meta"]["schema_version"] == 3
    path.write_text("not JSON")
    assert app_client.get(url).status_code == 200
    cached = json.loads(path.read_text())
    cached["meta"]["data_signature"] = "stale"
    path.write_text(json.dumps(cached))
    monkeypatch.setattr(analysis.os, "replace", Mock(side_effect=PermissionError("read-only cache")))
    assert app_client.get(url).status_code == 200
    bookmarks.load_bookmarks.side_effect = OSError("annotations unavailable")
    with pytest.raises(OSError, match="annotations unavailable"):
        app_client.get(url)


def test_public_operations_without_a_web_request(recordings):
    _, repo, bookmarks, _ = recordings
    options = {"trigger_type": "Scheduled", "exclude_stim": True}
    assert analysis.trigger_types(repo, "p1") == ["Real_Time", "Scheduled", "—"]
    result = analysis.run_detection(repo, bookmarks, "p1", **options)
    assert [r["session_id"] for r in result] == [2]
    assert result[0]["bookmark_event_count"] == 1
    assert sum(analysis.z_histogram(repo, "p1", **options)["counts"]) == 4 * 597
    assert [r["session_id"] for r in analysis.run_global_detection(repo, "p1", **options)] == [2]


def test_all_failed_recordings_keep_existing_empty_fallbacks(recordings, monkeypatch):
    _, repo, bookmarks, _ = recordings
    monkeypatch.setattr(analysis, "load_ecog_as_mne_raw", Mock(side_effect=OSError("unreadable")))
    assert analysis.run_detection(repo, bookmarks, "p1") == []
    assert analysis.run_global_detection(repo, "p1") == []
    assert analysis.z_histogram(repo, "p1")["counts"] == [0] * 16


def test_peak_boundaries_nonfinite_values_and_ties():
    z = np.array([10, 12, 12, np.nan, 11, 0, 11, np.inf, 10], dtype=float)
    ll = np.array([1, 2, 3, 1, 4, 1, 5, 1, 1], dtype=float)
    times = np.arange(len(z)) / 10
    peaks = analysis._indices_of_cluster_peaks_above_threshold(z, ll, 10)
    assert peaks == [1, 4, 6, 8]
    assert analysis._merge_nearby_peak_indices(peaks, times, z, ll, 0.5) == [1]
    assert analysis._merge_nearby_peak_indices([4, 6], times, z, ll, 0.5) == [6]
    assert analysis._merge_nearby_peak_indices([4, 6], times, z, np.ones(9), 0.5) == [4]
    assert analysis._count_cluster_peaks_above_threshold(z, ll, times, 10, 0) == 4
    assert analysis._indices_of_cluster_peaks_above_threshold(None, ll, 10) == []


def test_failed_recording_fallbacks(recordings):
    root, _, _, _ = recordings
    args = (root / "p1/metadata/catalog.csv", root / "p1/raw", 4, "clip_4.dat", 0.04)
    assert analysis._iea_detection_one_session(*args, 0) is None
    assert analysis._iea_ll_arrays_one_session(*args) is None
    assert analysis._iea_z_histogram_one_session(*args, 0, [0, 1, 2]) == [0, 0]
    assert analysis._iea_events_above_threshold_one_session(args[0], args[1], 4, 0.04) == (4, 0)


def test_real_spawn_worker(recordings):
    root, _, _, _ = recordings
    args = (root / "p1/metadata/catalog.csv", root / "p1/raw", 0, "clip_0.dat", 0.04, 0)
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        result = pool.submit(analysis._iea_detection_one_session, *args).result(timeout=60)
    assert result is not None
    assert result["events_above_10_count"] == 4
    assert [ch["channel_name"] for ch in result["channels"]] == ["C1", "C2", "C3", "C4"]
