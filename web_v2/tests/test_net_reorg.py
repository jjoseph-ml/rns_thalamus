from fastapi.testclient import TestClient
from unittest.mock import patch
import copy
import json
import pandas as pd
import numpy as np
import pytest

from web_v2.repositories.net_reorg_spike_bookmark import NetReorgSpikeBookmarkStore
from web_v2.repositories.state_db import StateDB, StateStoreError

def test_net_reorg_explorer_page_no_patient(app_client: TestClient):
    """Test that the Network Reorganization Explorer view loads with warning if no patient_id is supplied."""
    response = app_client.get("/net-reorg-explorer")
    assert response.status_code == 200
    assert "No Patient Selected" in response.text
    assert "Please select a patient from the Patient Directory page" in response.text

def test_net_reorg_explorer_page_with_patient(app_client: TestClient):
    """Test that the explorer page loads successfully when patient_id is supplied."""
    with patch("web_v2.routers.net_reorg.is_thalamic_patient", return_value=True):
        response = app_client.get("/net-reorg-explorer?patient_id=7000001")
    assert response.status_code == 200
    assert "Net Reorg Explorer" in response.text
    assert "7000001" in response.text
    assert "Thalamic Patient" in response.text
    assert "id=\"clipsGrid\"" in response.text
    assert "id=\"net-reorg-modal\"" in response.text
    # LL_DUR_EXPLORE
    assert 'id="modal-ll-window"' in response.text
    assert '<option value="0.04" selected>40 ms</option>' in response.text
    assert '<option value="0.32">320 ms</option>' in response.text
    # Spectrogram modal
    assert 'id="btn-view-spectrogram"' in response.text
    assert 'id="spectrogram-modal"' in response.text
    assert 'id="spec-mode"' in response.text
    assert 'id="spec-blank-stims"' in response.text
    assert "net_reorg_explorer.js" in response.text
    # PLV modal
    assert 'id="btn-view-plv"' in response.text
    assert 'id="plv-modal"' in response.text
    assert 'id="plv-epoch"' in response.text
    assert 'id="plv-despiked"' in response.text
    assert 'id="plv-view"' in response.text
    assert 'id="plv-band"' in response.text


def test_api_net_reorg_catalog_filename_filter(app_client: TestClient):
    """Filename stem filter returns only matching Scheduled clips and formats Central timestamps."""
    from web_v2.dependencies import get_ecog_repo
    from web_v2.main import app

    mock_cat = pd.DataFrame([
        {
            "Filename": "100000000000000005.dat",
            "original_index": 0,
            "Sampling rate": 250.0,
            "ECoG length": 90.0,
            "Raw UTC Timestamp": "2020-01-01T00:00:00",
        },
        {
            "Filename": "100000000000000006.dat",
            "original_index": 1,
            "Sampling rate": 250.0,
            "ECoG length": 90.0,
            "Raw UTC Timestamp": "2020-01-02T00:00:00",
        },
    ])

    class FakeEcogRepo:
        def get_catalog_and_dat_folder(self, patient_id):
            # No on-disk .dat filter so catalog rows are not dropped
            return None, None

    prev = app.dependency_overrides[get_ecog_repo]
    app.dependency_overrides[get_ecog_repo] = lambda: FakeEcogRepo()
    try:
        with patch("web_v2.routers.net_reorg.load_catalog", return_value=mock_cat), \
             patch("pathlib.Path.is_file", return_value=False):
            response = app_client.get(
                "/api/net-reorg/patient/7000001/catalog?page=1&per_page=25&filename=100000000000000005"
            )
            assert response.status_code == 200
            data = response.json()
            assert data["total_clips"] == 1
            assert "page" in data
            assert "total_pages" in data
            clip = data["clips"][0]
            assert clip["filename"] == "100000000000000005.dat"
            assert "original_index" in clip
            assert "duration" in clip
            assert "stim_count" in clip
            # 2020-01-01T00:00:00 UTC == Dec 31, 2019 18:00:00 CST
            assert clip["timestamp"] == "Dec 31, 2019 18:00:00"
    finally:
        app.dependency_overrides[get_ecog_repo] = prev


class _NoDatEcogRepo:
    def get_catalog_and_dat_folder(self, patient_id):
        return None, None


def test_api_net_reorg_catalog_date_filter_central(app_client: TestClient):
    """date_from/date_to keep America/Chicago thumbnail dates, not UTC calendar days."""
    from web_v2.dependencies import get_ecog_repo
    from web_v2.main import app

    mock_cat = pd.DataFrame(
        [
            {
                "Filename": "evening.dat",
                "original_index": 0,
                "Sampling rate": 250.0,
                "ECoG length": 90.0,
                "Raw UTC Timestamp": "2020-01-07T05:00:00",
            },
            {
                "Filename": "next_day.dat",
                "original_index": 1,
                "Sampling rate": 250.0,
                "ECoG length": 90.0,
                "Raw UTC Timestamp": "2020-01-07T14:00:00",
            },
        ]
    )
    prev = app.dependency_overrides[get_ecog_repo]
    app.dependency_overrides[get_ecog_repo] = lambda: _NoDatEcogRepo()
    try:
        with patch("web_v2.routers.net_reorg.load_catalog", return_value=mock_cat):
            evening = app_client.get(
                "/api/net-reorg/patient/7000001/catalog"
                "?date_from=2020-01-06&date_to=2020-01-06"
            )
            assert evening.status_code == 200
            evening_names = [c["filename"] for c in evening.json()["clips"]]
            assert evening_names == ["evening.dat"]

            next_day = app_client.get(
                "/api/net-reorg/patient/7000001/catalog"
                "?date_from=2020-01-07&date_to=2020-01-07"
            )
            assert next_day.status_code == 200
            assert [c["filename"] for c in next_day.json()["clips"]] == ["next_day.dat"]
    finally:
        app.dependency_overrides[get_ecog_repo] = prev


def test_api_net_reorg_catalog_rejects_invalid_date_filters(app_client: TestClient):
    bad = app_client.get(
        "/api/net-reorg/patient/7000001/catalog?date_from=2020-13-01&date_to=2020-01-01"
    )
    assert bad.status_code == 400
    reversed_range = app_client.get(
        "/api/net-reorg/patient/7000001/catalog?date_from=2020-01-08&date_to=2020-01-06"
    )
    assert reversed_range.status_code == 400
    incomplete = app_client.get(
        "/api/net-reorg/patient/7000001/catalog?date_from=2020-01-06"
    )
    assert incomplete.status_code == 400
    incomplete_analysis = app_client.get(
        "/api/net-reorg/patient/7000001/catalog?analysis_date=2020-01-06&analysis_bin=day"
    )
    assert incomplete_analysis.status_code == 400
    bad_bin = app_client.get(
        "/api/net-reorg/patient/7000001/catalog"
        "?analysis_date=2020-01-06&analysis_bin=month&clip_period=night"
    )
    assert bad_bin.status_code == 400
    incomplete_plv = app_client.get(
        "/api/net-reorg/patient/7000001/catalog?plv_epoch=pre_trigger"
    )
    assert incomplete_plv.status_code == 400


def test_net_reorg_explorer_page_filename_filter(app_client: TestClient):
    """Explorer page embeds filename filter for JS catalog fetch."""
    response = app_client.get(
        "/net-reorg-explorer?patient_id=7000001&filename=100000000000000005"
    )
    assert response.status_code == 200
    assert 'id="filename"' in response.text
    assert "100000000000000005" in response.text
    assert "NET_REORG_FILENAME" in response.text


def test_net_reorg_explorer_page_date_filter_echo(app_client: TestClient):
    response = app_client.get(
        "/net-reorg-explorer?patient_id=7000001&date_from=2020-01-06&date_to=2020-01-06"
    )
    assert response.status_code == 200
    assert 'id="date_from"' in response.text
    assert 'id="date_to"' in response.text
    assert 'id="clear-date-filters"' in response.text
    assert 'value="2020-01-06"' in response.text
    assert "NET_REORG_DATE_FROM" in response.text


def test_net_reorg_explorer_page_rejects_invalid_dates(app_client: TestClient):
    response = app_client.get(
        "/net-reorg-explorer?patient_id=7000001&date_from=2020-01-08&date_to=2020-01-06"
    )
    assert response.status_code == 400


def test_net_reorg_spike_bookmark_store_round_trip(tmp_path):
    """Spike identifications live in state.sqlite3 and retain display context."""
    store = NetReorgSpikeBookmarkStore(StateDB(tmp_path / "state.sqlite3"))
    assert store.load("7000001") == {}

    context = {
        "z_scale": "patient_wide",
        "ll_z_threshold": 8.0,
        "desai_z_threshold": 6.5,
        "ll_spikes_visible": True,
        "desai_spikes_visible": False,
    }
    entry = store.set_identified("7000001", 42, "clip.dat", True, context)

    assert entry["original_index"] == 42
    assert entry["filename"] == "clip.dat"
    assert entry["z_scale"] == "patient_wide"
    assert entry["ll_z_threshold"] == 8.0
    assert entry["desai_z_threshold"] == 6.5
    assert entry["ll_spikes_visible"] is True
    assert entry["desai_spikes_visible"] is False
    assert entry["identified_at"]
    assert store.get("7000001", 42) == entry
    assert store.load("7000001") == {"42": entry}
    assert store.load("1111111") == {}  # patient isolation

    # Re-identifying keeps the original timestamp
    again = store.set_identified("7000001", 42, "clip.dat", True, context)
    assert again["identified_at"] == entry["identified_at"]

    assert store.set_identified("7000001", 42, "clip.dat", False) is None
    assert store.get("7000001", 42) is None


def test_net_reorg_spike_bookmark_store_unreadable_db_raises(tmp_path):
    """A failed read is an error, never an empty set of identifications."""
    store = NetReorgSpikeBookmarkStore(StateDB(tmp_path / "missing_dir" / "state.sqlite3"))
    with pytest.raises(StateStoreError):
        store.load("7000001")


def test_api_net_reorg_spike_bookmark_and_filter_before_pagination(
    app_client: TestClient, tmp_path, monkeypatch
):
    """The API saves threshold metadata and filters bookmarked clips before paging."""
    from web_v2.dependencies import get_ecog_repo, get_spike_bookmark_store
    from web_v2.main import app

    mock_cat = pd.DataFrame([
        {
            "Filename": f"file_{i}.dat",
            "original_index": i,
            "Sampling rate": 250.0,
            "ECoG length": 90.0,
        }
        for i in range(3)
    ])

    class FakeEcogRepo:
        def get_catalog_and_dat_folder(self, patient_id):
            return None, None

    store = NetReorgSpikeBookmarkStore(StateDB(tmp_path / "state.sqlite3"))
    monkeypatch.setitem(app.dependency_overrides, get_spike_bookmark_store, lambda: store)
    prev = app.dependency_overrides[get_ecog_repo]
    app.dependency_overrides[get_ecog_repo] = lambda: FakeEcogRepo()
    try:
        with patch("web_v2.routers.net_reorg.load_catalog", return_value=mock_cat), \
             patch("pathlib.Path.is_file", return_value=False):
            for filename in ("file_1.dat", "file_2.dat"):
                response = app_client.post(
                    f"/api/net-reorg/patient/7000001/clip/{filename}/identified-spike",
                    json={
                        "identified": True,
                        "z_scale": "per_clip",
                        "ll_z_threshold": 9,
                        "desai_z_threshold": 7.5,
                        "ll_spikes_visible": True,
                        "desai_spikes_visible": True,
                    },
                )
                assert response.status_code == 200
                assert response.json()["spike_bookmarked"] is True

            response = app_client.get(
                "/api/net-reorg/patient/7000001/catalog"
                "?spike_bookmarked=1&page=1&per_page=1"
            )
            data = response.json()
            assert data["total_clips"] == 2
            assert data["total_pages"] == 2
            assert data["clips"][0]["filename"] == "file_1.dat"
            assert data["clips"][0]["spike_bookmarked"] is True

            saved = store.get("7000001", 1)
            assert saved["ll_z_threshold"] == 9.0
            assert saved["desai_z_threshold"] == 7.5

            response = app_client.post(
                "/api/net-reorg/patient/7000001/clip/file_1.dat/identified-spike",
                json={"identified": False},
            )
            assert response.status_code == 200
            assert response.json()["spike_bookmarked"] is False
            assert store.get("7000001", 1) is None
    finally:
        app.dependency_overrides[get_ecog_repo] = prev


def test_api_net_reorg_spike_bookmark_validation(app_client: TestClient, tmp_path, monkeypatch):
    from web_v2.dependencies import get_spike_bookmark_store
    from web_v2.main import app

    mock_cat = pd.DataFrame([
        {
            "Filename": "file.dat",
            "original_index": 0,
            "Sampling rate": 250.0,
            "ECoG length": 90.0,
        }
    ])
    store = NetReorgSpikeBookmarkStore(StateDB(tmp_path / "state.sqlite3"))
    monkeypatch.setitem(app.dependency_overrides, get_spike_bookmark_store, lambda: store)
    with patch("web_v2.routers.net_reorg.load_catalog", return_value=mock_cat):
        response = app_client.post(
            "/api/net-reorg/patient/7000001/clip/file.dat/identified-spike",
            json={"identified": "yes"},
        )
        assert response.status_code == 400

        response = app_client.post(
            "/api/net-reorg/patient/7000001/clip/missing.dat/identified-spike",
            json={"identified": False},
        )
        assert response.status_code == 404


def test_api_net_reorg_stimulation_merging(app_client: TestClient, monkeypatch):
    """Verify that catalog count and clip segments are correctly merged when overlapping."""
    from web_v2.dependencies import get_ecog_repo
    from web_v2.main import app

    # This catalog is mocked; unrelated on-disk fixture recordings must not filter it.
    monkeypatch.setitem(app.dependency_overrides, get_ecog_repo, lambda: _NoDatEcogRepo())
    # Mock data for Summary.Stim_Detect.7000001.pkl
    mock_df = pd.DataFrame([
        # File B has one stim
        {"NP_code": "7000001", "Filename": "file_b.dat", "StimOnset_ix": 1000, "StimOffset_ix": 1100},
        # File C has 8 raw stims that merge into 5:
        {"NP_code": "7000001", "Filename": "file_c.dat", "StimOnset_ix": 1000, "StimOffset_ix": 1100},
        {"NP_code": "7000001", "Filename": "file_c.dat", "StimOnset_ix": 1200, "StimOffset_ix": 1300},
        {"NP_code": "7000001", "Filename": "file_c.dat", "StimOnset_ix": 1250, "StimOffset_ix": 1350},  # overlaps with [1200, 1300] -> [1200, 1350]
        {"NP_code": "7000001", "Filename": "file_c.dat", "StimOnset_ix": 1500, "StimOffset_ix": 1600},
        {"NP_code": "7000001", "Filename": "file_c.dat", "StimOnset_ix": 1580, "StimOffset_ix": 1620},  # overlaps with [1500, 1600] -> [1500, 1620]
        {"NP_code": "7000001", "Filename": "file_c.dat", "StimOnset_ix": 1800, "StimOffset_ix": 1900},
        {"NP_code": "7000001", "Filename": "file_c.dat", "StimOnset_ix": 2000, "StimOffset_ix": 2100},
        {"NP_code": "7000001", "Filename": "file_c.dat", "StimOnset_ix": 2050, "StimOffset_ix": 2150},  # overlaps with [2000, 2100] -> [2000, 2150]
    ])
    
    with patch("pathlib.Path.is_file", return_value=True), \
         patch("pandas.read_pickle", return_value=mock_df), \
         patch("web_v2.routers.net_reorg.load_catalog") as mock_load_cat:
         
        mock_load_cat.return_value = pd.DataFrame([
            {"Filename": "file_a.dat", "original_index": 0, "Sampling rate": 250.0, "ECoG length": 120.0},
            {"Filename": "file_b.dat", "original_index": 1, "Sampling rate": 250.0, "ECoG length": 120.0},
            {"Filename": "file_c.dat", "original_index": 2, "Sampling rate": 250.0, "ECoG length": 120.0},
        ])
        
        response = app_client.get("/api/net-reorg/patient/7000001/catalog")
        assert response.status_code == 200
        data = response.json()
        
        clips = data["clips"]
        assert len(clips) == 3
        
        # file_a should have 0 stims
        clip_a = next(c for c in clips if c["filename"] == "file_a.dat")
        assert clip_a["stim_count"] == 0
        
        # file_b should have 1 stim
        clip_b = next(c for c in clips if c["filename"] == "file_b.dat")
        assert clip_b["stim_count"] == 1
        
        # file_c should have 5 stims (since 8 merged to 5)
        clip_c = next(c for c in clips if c["filename"] == "file_c.dat")
        assert clip_c["stim_count"] == 5
        
        # Test clip data endpoint
        with patch("web_v2.routers.net_reorg.build_data_dict") as mock_build_dict:
            mock_build_dict.return_value = {
                "signal": np.zeros((1000, 4)),
                "channel": {"label": ["Ch1", "Ch2", "Ch3", "Ch4"]}
            }
            
            response = app_client.get("/api/net-reorg/patient/7000001/clip/file_c.dat/data")
            assert response.status_code == 200
            clip_data = response.json()
            
            segments = clip_data["segments"]
            assert len(segments) == 5
            expected_segments = [
                {"onset_ix": 1000, "offset_ix": 1100},
                {"onset_ix": 1200, "offset_ix": 1350},
                {"onset_ix": 1500, "offset_ix": 1620},
                {"onset_ix": 1800, "offset_ix": 1900},
                {"onset_ix": 2000, "offset_ix": 2150},
            ]
            assert segments == expected_segments

def test_net_reorg_explorer_pregenerated_badge(app_client: TestClient, tmp_path):
    """The Thumbnails badge counts current-name cached thumbnails over resolvable recordings (one batched check)."""
    from rns_ecog.thumbnails import cache_file
    from web_v2.dependencies import get_ecog_repo
    from web_v2.main import app

    folder = tmp_path / "7000001"
    (folder / "raw").mkdir(parents=True)
    (folder / "metadata").mkdir()
    catalog = folder / "metadata" / "catalog.csv"
    # file_a flat, file_b nested, file_c listed in the catalog but missing on disk
    catalog.write_text("Filename\nfile_a.dat\nfile_b.dat\nfile_c.dat\n", encoding="utf-8")
    (folder / "raw" / "file_a.dat").write_bytes(b"")
    (folder / "raw" / "nested").mkdir()
    (folder / "raw" / "nested" / "file_b.dat").write_bytes(b"")

    class FakeRepo:
        """Real files for the patient in question; everything else from the session mock."""
        def __getattr__(self, name):
            return getattr(prev(), name)

        def get_patient_folder(self, patient_id):
            return folder

        def get_catalog_and_dat_folder(self, patient_id):
            return catalog, folder / "raw"

    def cache(session_id):
        path = cache_file(folder, catalog, folder / "raw", session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"png")
        return path

    mock_cat = pd.DataFrame([
        {"Filename": "file_a.dat", "original_index": 0},
        {"Filename": "file_b.dat", "original_index": 1},
        {"Filename": "file_c.dat", "original_index": 2},
    ])
    prev = app.dependency_overrides[get_ecog_repo]
    app.dependency_overrides[get_ecog_repo] = lambda: FakeRepo()
    try:
        with patch("web_v2.routers.net_reorg.load_catalog", return_value=mock_cat):
            response = app_client.get("/net-reorg-explorer?patient_id=7000001")
            assert 'class="badge badge-uncached"' in response.text
            assert "Thumbnails - 0%" in response.text  # file_c (missing raw) is not eligible

            cache(0)
            response = app_client.get("/net-reorg-explorer?patient_id=7000001")
            assert "Thumbnails - 50%" in response.text  # 1 of 2 eligible

            stale = cache(1)
            stale.rename(stale.with_name("1_deadbeef0000_deadbeef0000.png"))  # not the current name
            response = app_client.get("/net-reorg-explorer?patient_id=7000001")
            assert "Thumbnails - 50%" in response.text

            cache(1)  # the nested recording counts once its current thumbnail exists
            response = app_client.get("/net-reorg-explorer?patient_id=7000001")
            assert 'class="badge badge-cached"' in response.text
            assert "Thumbnails - 100%" in response.text
    finally:
        app.dependency_overrides[get_ecog_repo] = prev


def test_net_reorg_explorer_page_badge_states(app_client: TestClient):
    """Test Catalog Integrity and Stim Cache badges render with correct statuses under different conditions."""
    import pathlib
    
    # 1. Test when stim summary pickle exists (mocked or real) and all catalog files are on disk
    def is_file_all(self):
        return True
        
    with patch("pathlib.Path.is_file", new=is_file_all), \
         patch("web_v2.routers.net_reorg.load_catalog") as mock_load_cat, \
         patch("web_v2.routers.net_reorg.session_availability", return_value=(set(range(5)), True)):
         
        mock_load_cat.return_value = pd.DataFrame([
            {"Filename": f"file_{i}.dat", "original_index": i} for i in range(5)
        ])
        
        response = app_client.get("/net-reorg-explorer?patient_id=7000001")
        assert response.status_code == 200
        assert "class=\"badge badge-catalog-ok\"" in response.text
        assert "Catalog: 5/5 on disk (100%)" in response.text
        assert "class=\"badge badge-stim-cached\"" in response.text
        assert "Stim Cache: Present" in response.text
        
    # 2. Test when some files are missing and stim summary is missing
    def is_file_some(self):
        path_str = str(self)
        if "Summary.Stim_Detect" in path_str:
            return False
        return True
        
    # file_3 and file_4 missing on disk
    with patch("pathlib.Path.is_file", new=is_file_some), \
         patch("web_v2.routers.net_reorg.load_catalog") as mock_load_cat, \
         patch("web_v2.routers.net_reorg.session_availability", return_value=({0, 1, 2}, True)):
         
        mock_load_cat.return_value = pd.DataFrame([
            {"Filename": f"file_{i}.dat", "original_index": i} for i in range(5)
        ])
        
        response = app_client.get("/net-reorg-explorer?patient_id=7000001")
        assert response.status_code == 200
        assert "class=\"badge badge-catalog-warning\"" in response.text
        assert "Catalog: 3/5 on disk (60%)" in response.text
        assert "class=\"badge badge-stim-missing\"" in response.text
        assert "Stim Cache: Missing" in response.text


def test_api_net_reorg_clip_step3_data(app_client: TestClient):
    """Test that api_clip_data returns Step 3 data when NPZ files exist."""
    
    mock_cat = pd.DataFrame([
        {"Filename": "test_clip.dat", "original_index": 42, "Sampling rate": 250.0, "ECoG length": 120.0}
    ])
    
    mock_raw_data = {
        "signal": np.ones((200, 4)),
        "channel": {"label": np.array(["CH1", "CH2", "CH3", "CH4"])},
        "sample": {
            "timestamp": np.arange(200) / 250.0,
            "filename": np.array(["test_clip.dat"] * 200)
        }
    }
    
    mock_ll_data = {
        "signal": np.ones((100, 1, 4)) * 5.0,
        "sample": np.array(
            {"timestamp": 10.0 + np.arange(100) / 125.0}, dtype=object
        ),
        "kernel": np.array({"duration": np.array([0.08])}, dtype=object),
    }
    
    spk_sig = np.empty((20, 1, 4), dtype=object)
    for t in range(20):
        for c in range(4):
            spk_sig[t, 0, c] = np.array([1.5, 10.2])
            
    mock_spk_data = {
        "signal": spk_sig,
        "threshold": {"name": np.array(list(range(1, 21)))}
    }
    
    desai_sig = np.zeros((200, 39, 4), dtype=bool)
    desai_sig[10, 0, 0] = True
    desai_sig[50, 0, 0] = True
    
    mock_desai_data = {
        "signal": desai_sig,
        "kernel": {"threshold": np.array([t / 2.0 for t in range(2, 41)])}
    }
    
    loaded_paths = []

    def fake_np_load(filepath, *args, **kwargs):
        filepath = str(filepath)
        loaded_paths.append(filepath)
        if "LineLength" in filepath:
            class MockNPZ:
                def __getitem__(self, item):
                    return mock_ll_data[item]
                def __contains__(self, item):
                    return item in mock_ll_data
                def __enter__(self):
                    return self
                def __exit__(self, exc_type, exc, tb):
                    return False
            return MockNPZ()
        elif "SpikeTimes" in filepath:
            class MockNPZ:
                def __getitem__(self, item):
                    if item == "signal":
                        return mock_spk_data["signal"]
                    elif item == "threshold":
                        class MockThreshold:
                            def __getitem__(self, idx):
                                if idx == ():
                                    return {"name": np.array(list(range(1, 21)))}
                                raise KeyError(idx)
                        return MockThreshold()
                    elif item == "kernel":
                        return np.array(
                            {"duration": np.array([0.08])}, dtype=object
                        )
                    raise KeyError(item)
                def __contains__(self, item):
                    return item in ["signal", "threshold", "kernel"]
                def __enter__(self):
                    return self
                def __exit__(self, exc_type, exc, tb):
                    return False
            return MockNPZ()
        elif "NPSpkDetect" in filepath:
            class MockNPZ:
                def __getitem__(self, item):
                    if item == "signal":
                        return mock_desai_data["signal"]
                    elif item == "kernel":
                        class MockKernel:
                            def __getitem__(self, idx):
                                if idx == ():
                                    return {"threshold": np.array([t / 2.0 for t in range(2, 41)])}
                                raise KeyError(idx)
                        return MockKernel()
                    raise KeyError(item)
                def __contains__(self, item):
                    return item in ["signal", "kernel"]
                def __enter__(self):
                    return self
                def __exit__(self, exc_type, exc, tb):
                    return False
            return MockNPZ()
        raise FileNotFoundError(f"Mock np.load didn't match: {filepath}")
        
    # PATIENT_WIDE_EXPLORE — stub on-the-fly helpers (avoid scanning real patient data)
    mock_pw_ll = {ch: {"10": [2.0]} for ch in range(4)}
    mock_pw_desai = {ch: {"10.0": [0.08]} for ch in range(4)}

    with patch("web_v2.routers.net_reorg.load_catalog", return_value=mock_cat), \
         patch("web_v2.routers.net_reorg.build_data_dict", return_value=mock_raw_data), \
         patch("pathlib.Path.is_file", return_value=True), \
         patch("numpy.load", new=fake_np_load), \
         patch(
             "rns_net_reorg.preproc.patient_wide_spikes.build_patient_wide_ll_spikes",
             return_value=mock_pw_ll,
         ) as mock_build_pw_ll, \
         patch(
             "rns_net_reorg.preproc.patient_wide_spikes.build_patient_wide_desai_spikes",
             return_value=mock_pw_desai,
         ):
         
        response = app_client.get(
            "/api/net-reorg/patient/7000001/clip/test_clip.dat/data?ll_dur=0.08"
        )
        assert response.status_code == 200
        data = response.json()
        
        assert data["has_line_length"] is True
        assert data["has_spikes"] is True
        assert data["has_desai_spikes"] is True
        assert data["has_spikes_patient_wide"] is True
        assert data["has_desai_spikes_patient_wide"] is True
        
        assert "line_length_times" in data
        assert len(data["line_length_times"]) == 100
        assert np.isclose(data["line_length_times"][1], 1.0 / 125.0)
        assert data["ll_dur"] == 0.08
        assert any(
            "linelength/explore_0p08/LineLength" in path.replace("\\", "/")
            for path in loaded_paths
        )
        assert any(
            "linelength/explore_0p08/SpikeTimes" in path.replace("\\", "/")
            for path in loaded_paths
        )
        mock_build_pw_ll.assert_called_once_with(
            "7000001", "test_clip.dat", 0.08
        )
        
        channels = data["channels"]
        assert len(channels) == 4
        
        ch0 = channels[0]
        assert "line_length" in ch0
        assert ch0["line_length"] is not None
        assert len(ch0["line_length"]) == 100
        assert ch0["line_length"][0] == 5.0
        
        assert "spikes" in ch0
        assert "10" in ch0["spikes"]
        assert ch0["spikes"]["10"] == [1.5, 10.2]
        
        assert "desai_spikes" in ch0
        assert "1.0" in ch0["desai_spikes"]
        assert ch0["desai_spikes"]["1.0"] == [0.04, 0.2]

        assert ch0["spikes_patient_wide"]["10"] == [2.0]
        assert ch0["desai_spikes_patient_wide"]["10.0"] == [0.08]
        assert "has_wavelet" in data
        assert "wavelet_mag" not in ch0
        assert "mag" not in ch0


def test_api_net_reorg_rejects_unsupported_ll_duration(app_client: TestClient):
    response = app_client.get(
        "/api/net-reorg/patient/7000001/clip/test_clip.dat/data?ll_dur=0.1"
    )

    assert response.status_code == 400
    assert "Unsupported LL duration" in response.json()["detail"]


def _write_pretrigger_npz(path, signal, feature_names, feature_thresholds, channels, ll_duration=0.04):
    path.parent.mkdir(parents=True, exist_ok=True)
    n_clips = signal.shape[0]
    np.savez(
        path,
        signal=np.asarray(signal, dtype=float),
        feature_name=np.asarray(feature_names),
        feature_threshold=np.asarray(feature_thresholds, dtype=float),
        channel_label=np.tile(np.asarray(channels), (n_clips, 1)),
        epoch_sec=np.array(30.0),
        ll_duration=np.array(ll_duration, dtype=float),
        clip_filename=np.asarray([f"c{i}.dat" for i in range(n_clips)]),
    )


def test_api_pretrigger_features_missing_returns_empty(app_client: TestClient, tmp_path, monkeypatch):
    monkeypatch.setattr("web_v2.routers.net_reorg.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.preproc.line_length.PATIENTS_DIR", tmp_path)
    response = app_client.get("/api/net-reorg/patient/999/pretrigger-features")
    assert response.status_code == 200
    data = response.json()
    assert data["ll_present"] is False
    assert data["desai_present"] is False
    assert data["values_by_channel"] == []
    assert "006_aggregate_pretrigger_features" in data["message"]


def test_api_pretrigger_features_means_and_spike_rate(app_client: TestClient, tmp_path, monkeypatch):
    monkeypatch.setattr("web_v2.routers.net_reorg.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.preproc.line_length.PATIENTS_DIR", tmp_path)
    channels = ["A", "B", "C", "D"]
    # signal [clip, feature, channel]: features ll_mean, ll_variance, spike_rate_z1, spike_rate_z4
    ll_signal = np.array(
        [
            [[1.0, 2.0, 3.0, 4.0], [0.1, 0.2, 0.3, 0.4], [0.5, 0.0, 0.5, 0.0], [0.1, 0.2, 0.1, 0.2]],
            [[3.0, 4.0, 5.0, 6.0], [0.2, 0.3, 0.4, 0.5], [1.5, 1.0, 0.5, 0.0], [0.3, 0.4, 0.3, 0.4]],
        ]
    )
    ll_names = ["ll_mean", "ll_variance", "spike_rate_z1", "spike_rate_z4"]
    ll_thr = [np.nan, np.nan, 1.0, 4.0]
    ll_path = (
        tmp_path / "123" / "rns_net_reorg" / "linelength" / "LL_FEAT.Pre_Trigger.123.npz"
    )
    _write_pretrigger_npz(ll_path, ll_signal, ll_names, ll_thr, channels)

    desai_signal = np.array(
        [
            [[0.2, 0.4, 0.6, 0.8], [0.1, 0.1, 0.1, 0.1]],
            [[0.4, 0.6, 0.8, 1.0], [0.3, 0.3, 0.3, 0.3]],
        ]
    )
    desai_path = (
        tmp_path
        / "123"
        / "rns_net_reorg"
        / "npspkdetect"
        / "NPSPKDETECT_FEAT.Pre_Trigger.123.npz"
    )
    _write_pretrigger_npz(
        desai_path,
        desai_signal,
        ["frac_above_z1", "frac_above_z2"],
        [1.0, 2.0],
        channels,
    )

    mean_resp = app_client.get(
        "/api/net-reorg/patient/123/pretrigger-features?feature=ll_mean"
    )
    assert mean_resp.status_code == 200
    mean_data = mean_resp.json()
    assert mean_data["ll_present"] is True
    assert mean_data["desai_present"] is True
    assert mean_data["included"] == 2
    assert mean_data["channels"] == channels
    assert mean_data["values_by_channel"] == [2.0, 3.0, 4.0, 5.0]
    assert mean_data["available_features"] == [
        "ll_mean",
        "ll_variance",
        "ll_spike_rate",
        "desai_rate",
    ]

    rate_resp = app_client.get(
        "/api/net-reorg/patient/123/pretrigger-features?feature=ll_spike_rate&threshold=4"
    )
    assert rate_resp.status_code == 200
    rate_data = rate_resp.json()
    assert rate_data["threshold"] == 4.0
    assert rate_data["y_label"] == "spikes/sec"
    assert rate_data["values_by_channel"] == pytest.approx([0.2, 0.3, 0.2, 0.3])

    desai_resp = app_client.get(
        "/api/net-reorg/patient/123/pretrigger-features?feature=desai_rate&threshold=1"
    )
    assert desai_resp.status_code == 200
    desai_data = desai_resp.json()
    assert desai_data["values_by_channel"] == pytest.approx([0.3, 0.5, 0.7, 0.9])
    assert desai_data["feature_name"] == "frac_above_z1"
    assert desai_data["y_label"] == "fraction of samples"


def test_net_reorg_explorer_page_has_pretrigger_button(app_client: TestClient):
    with patch("web_v2.routers.net_reorg.is_thalamic_patient", return_value=True):
        with patch(
            "web_v2.routers.net_reorg._pretrigger_ll_path",
            return_value=type("P", (), {"is_file": lambda self: True})(),
        ), patch(
            "web_v2.routers.net_reorg._pretrigger_desai_path",
            return_value=type("P", (), {"is_file": lambda self: False})(),
        ):
            response = app_client.get("/net-reorg-explorer?patient_id=7000001")
    assert response.status_code == 200
    assert 'id="btn-pretrigger-features"' in response.text
    assert 'id="pretrigger-modal"' in response.text
    assert "LL only" in response.text


def _write_wavelet_npz(path, n_time=40, n_freq=25, n_chan=4, fs_output=62.5):
    path.parent.mkdir(parents=True, exist_ok=True)
    freqs = np.logspace(np.log10(96.0), np.log10(3.0), n_freq)
    signal = (
        np.arange(n_time * n_freq * n_chan, dtype=np.float64).reshape(
            n_time, n_freq, n_chan
        )
        + 1j * 0.5
    )
    timestamps = np.arange(n_time, dtype=float) / fs_output
    np.savez(
        path,
        signal=signal,
        axis_ord=np.array(["sample", "wavelet", "channel"], dtype=object),
        sample={
            "timestamp": timestamps,
            "filename": np.array(["clip.dat"] * n_time),
            "fs_input": np.array(250.0),
            "fs_target": np.array(64.0),
            "fs_output": np.array(fs_output),
            "decimation": np.array(4),
        },
        wavelet={
            "freqs": freqs,
            "cycles": np.full(n_freq, 6.0),
            "n_win": np.array(7.0),
        },
        channel={"label": np.array(["CH1", "CH2", "CH3", "CH4"])},
    )


def test_api_clip_wavelet_missing_returns_flag(app_client: TestClient, tmp_path, monkeypatch):
    monkeypatch.setattr("web_v2.routers.net_reorg.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.preproc.wavelet.PATIENTS_DIR", tmp_path)
    mock_cat = pd.DataFrame(
        [{"Filename": "missing.dat", "original_index": 1, "Sampling rate": 250.0}]
    )
    with patch("web_v2.routers.net_reorg.load_catalog", return_value=mock_cat):
        response = app_client.get(
            "/api/net-reorg/patient/999/clip/missing.dat/wavelet"
        )
    assert response.status_code == 200
    data = response.json()
    assert data["has_wavelet"] is False
    assert data["channels"] == []
    assert "007_extract_wavelets" in data["message"]


def test_api_clip_wavelet_payload_shapes(app_client: TestClient, tmp_path, monkeypatch):
    monkeypatch.setattr("web_v2.routers.net_reorg.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.preproc.wavelet.PATIENTS_DIR", tmp_path)
    patient_id = "123"
    filename = "clip.dat"
    path = (
        tmp_path
        / patient_id
        / "rns_net_reorg"
        / "wavelets"
        / f"Wavelet.{patient_id}.{filename}.npz"
    )
    _write_wavelet_npz(path, n_time=40, n_freq=25, n_chan=4, fs_output=62.5)
    mock_cat = pd.DataFrame(
        [{"Filename": filename, "original_index": 1, "Sampling rate": 250.0}]
    )
    with patch("web_v2.routers.net_reorg.load_catalog", return_value=mock_cat):
        response = app_client.get(
            f"/api/net-reorg/patient/{patient_id}/clip/{filename}/wavelet"
        )
    assert response.status_code == 200
    data = response.json()
    assert data["has_wavelet"] is True
    assert len(data["freqs"]) == 25
    assert len(data["times"]) == 40
    assert np.isclose(data["times"][1], 1.0 / 62.5)
    assert len(data["channels"]) == 4
    mag = data["channels"][0]["mag"]
    assert len(mag) == 25
    assert len(mag[0]) == 40
    # signal[0,0,0] = 0+0.5j from arange/complex construction
    assert mag[0][0] == pytest.approx(float(np.abs(0 + 0.5j)))


def _write_plv_npz(
    path,
    *,
    epoch="Pre_Trigger",
    despiked=False,
    n_freq=25,
    value=0.5,
    channels=None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    channels = np.array(["A", "B", "C", "D"]) if channels is None else np.asarray(channels)
    freqs = np.logspace(np.log10(96.0), np.log10(3.0), n_freq)
    triu_ix, triu_iy = np.triu_indices(4, k=1)
    pairs = np.array(
        [f"{channels[i]}.{channels[j]}" for i, j in zip(triu_ix, triu_iy)]
    )
    signal = np.full((n_freq, 6), value, dtype=float)
    signal[0, 0] = np.nan
    np.savez(
        path,
        signal=signal,
        freqs=freqs,
        pair_label=pairs.astype(str),
        channel_label=channels.astype(str),
        epoch=np.array(epoch),
        epoch_sec=np.array(30.0 if epoch == "Pre_Trigger" else 90.0),
        fs_output=np.array(62.5),
        filename=np.array(path.name.split(".", 3)[-1].removesuffix(".npz")),
        timestamp=np.array("2020-01-01 00:00:00"),
        patient_id=np.array("123"),
        despiked=np.array(bool(despiked)),
        n_samples=np.array(1875 if epoch == "Pre_Trigger" else 5625, dtype=int),
        masked_fraction_channel=np.array([0.1, 0.0, 0.0, 0.0]),
        masked_fraction_pair=np.array([0.1, 0.1, 0.1, 0.0, 0.0, 0.0]),
        axis_ord=np.array(["wavelet", "pair"]),
    )


def test_api_clip_data_has_wavelet_without_mag_payload(
    app_client: TestClient, tmp_path, monkeypatch
):
    monkeypatch.setattr("web_v2.routers.net_reorg.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.preproc.wavelet.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.connectivity.plv.PATIENTS_DIR", tmp_path)
    patient_id = "123"
    filename = "clip.dat"
    path = (
        tmp_path
        / patient_id
        / "rns_net_reorg"
        / "wavelets"
        / f"Wavelet.{patient_id}.{filename}.npz"
    )
    _write_wavelet_npz(path)
    conn = tmp_path / patient_id / "rns_net_reorg" / "connectivity"
    _write_plv_npz(conn / f"PLV.Full.{patient_id}.{filename}.npz", epoch="Full")

    mock_cat = pd.DataFrame(
        [
            {
                "Filename": filename,
                "original_index": 1,
                "Sampling rate": 250.0,
                "ECoG length": 1.0,
            }
        ]
    )
    n = 50
    mock_raw = {
        "signal": np.ones((n, 4)),
        "channel": {"label": np.array(["A", "B", "C", "D"])},
        "sample": {
            "timestamp": np.arange(n) / 250.0,
            "filename": np.array([filename] * n),
        },
    }
    with patch("web_v2.routers.net_reorg.load_catalog", return_value=mock_cat), patch(
        "web_v2.routers.net_reorg.build_data_dict", return_value=mock_raw
    ), patch(
        "web_v2.routers.net_reorg.nan_hold_sample", return_value=None
    ), patch(
        "rns_net_reorg.preproc.patient_wide_spikes.build_patient_wide_ll_spikes",
        return_value=None,
    ), patch(
        "rns_net_reorg.preproc.patient_wide_spikes.build_patient_wide_desai_spikes",
        return_value=None,
    ):
        response = app_client.get(
            f"/api/net-reorg/patient/{patient_id}/clip/{filename}/data"
        )
    assert response.status_code == 200
    data = response.json()
    assert data["has_wavelet"] is True
    assert "wavelet_mag" not in data
    assert "freqs" not in data
    assert all("mag" not in ch for ch in data["channels"])
    assert data["has_plv"] is True
    assert "plv" not in data
    assert "pair_labels" not in data


def test_api_clip_stft_blanked_unblanked_and_cache(
    app_client: TestClient, tmp_path, monkeypatch
):
    import web_v2.routers.net_reorg as net_reorg_mod

    monkeypatch.setattr(net_reorg_mod, "PATIENTS_DIR", tmp_path)
    net_reorg_mod._STFT_CACHE.clear()

    patient_id = "123"
    filename = "clip.dat"
    mock_cat = pd.DataFrame(
        [
            {
                "Filename": filename,
                "original_index": 1,
                "Sampling rate": 250.0,
                "ECoG length": 2.0,
            }
        ]
    )
    n = 500
    t = np.arange(n) / 250.0
    # Strong 20 Hz tone; blanking path will zero NaNs before STFT
    tone = np.sin(2 * np.pi * 20.0 * t)
    signal = np.column_stack([tone, tone, tone, tone])
    mock_raw = {
        "signal": signal.copy(),
        "channel": {"label": np.array(["A", "B", "C", "D"])},
        "sample": {
            "timestamp": t.copy(),
            "filename": np.array([filename] * n),
        },
    }

    def fake_blank(data_dict, hold_sample=10, pad_sample=250):
        data_dict["signal"][100:150, :] = np.nan
        return {"onset_ix": [100], "offset_ix": [150]}

    with patch("web_v2.routers.net_reorg.load_catalog", return_value=mock_cat), patch(
        "web_v2.routers.net_reorg.build_data_dict",
        side_effect=lambda pid, row: copy.deepcopy(mock_raw),
    ), patch(
        "web_v2.routers.net_reorg.nan_hold_sample", side_effect=fake_blank
    ):
        blanked = app_client.get(
            f"/api/net-reorg/patient/{patient_id}/clip/{filename}/stft?blank_stims=true"
        )
        unblanked = app_client.get(
            f"/api/net-reorg/patient/{patient_id}/clip/{filename}/stft?blank_stims=false"
        )
        blanked_again = app_client.get(
            f"/api/net-reorg/patient/{patient_id}/clip/{filename}/stft?blank_stims=true"
        )

    assert blanked.status_code == 200
    assert unblanked.status_code == 200
    b = blanked.json()
    u = unblanked.json()
    assert b["blank_stims"] is True
    assert u["blank_stims"] is False
    assert b["freq_low"] == 3.0
    assert b["freq_high"] == 96.0
    assert b["freqs"][0] >= 3.0 - 1e-6
    assert b["freqs"][-1] <= 96.0 + 1e-6
    assert len(b["channels"]) == 4
    assert len(b["channels"][0]["mag"]) == len(b["freqs"])
    assert len(b["channels"][0]["mag"][0]) == len(b["times"])
    assert len(u["times"]) == len(b["times"])
    # Cache hit returns identical payload for same key
    assert blanked_again.json() == b
    assert len(net_reorg_mod._STFT_CACHE) == 2


def test_api_clip_plv_missing_returns_flag(app_client: TestClient, tmp_path, monkeypatch):
    monkeypatch.setattr("web_v2.routers.net_reorg.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.connectivity.plv.PATIENTS_DIR", tmp_path)
    mock_cat = pd.DataFrame(
        [{"Filename": "missing.dat", "original_index": 1, "Sampling rate": 250.0}]
    )
    with patch("web_v2.routers.net_reorg.load_catalog", return_value=mock_cat):
        response = app_client.get(
            "/api/net-reorg/patient/999/clip/missing.dat/plv?epoch=pre_trigger"
        )
    assert response.status_code == 200
    data = response.json()
    assert data["has_plv"] is False
    assert data["plv"] == []
    assert "008_extract_plv" in data["message"]


def test_api_clip_plv_rejects_invalid_epoch(app_client: TestClient, tmp_path, monkeypatch):
    monkeypatch.setattr("web_v2.routers.net_reorg.PATIENTS_DIR", tmp_path)
    mock_cat = pd.DataFrame(
        [{"Filename": "clip.dat", "original_index": 1, "Sampling rate": 250.0}]
    )
    with patch("web_v2.routers.net_reorg.load_catalog", return_value=mock_cat):
        response = app_client.get(
            "/api/net-reorg/patient/123/clip/clip.dat/plv?epoch=wrong"
        )
    assert response.status_code == 400


def test_api_clip_plv_payload_raw_and_despiked(
    app_client: TestClient, tmp_path, monkeypatch
):
    monkeypatch.setattr("web_v2.routers.net_reorg.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.connectivity.plv.PATIENTS_DIR", tmp_path)
    patient_id = "123"
    filename = "clip.dat"
    conn = tmp_path / patient_id / "rns_net_reorg" / "connectivity"
    _write_plv_npz(
        conn / f"PLV.Pre_Trigger.{patient_id}.{filename}.npz",
        epoch="Pre_Trigger",
        despiked=False,
        value=0.4,
    )
    _write_plv_npz(
        conn / f"PLVDespiked.Full.{patient_id}.{filename}.npz",
        epoch="Full",
        despiked=True,
        value=0.7,
        channels=np.array(["W", "X", "Y", "Z"]),
    )
    mock_cat = pd.DataFrame(
        [{"Filename": filename, "original_index": 1, "Sampling rate": 250.0}]
    )
    with patch("web_v2.routers.net_reorg.load_catalog", return_value=mock_cat):
        raw = app_client.get(
            f"/api/net-reorg/patient/{patient_id}/clip/{filename}/plv"
            "?epoch=pre_trigger&despiked=false"
        )
        despiked = app_client.get(
            f"/api/net-reorg/patient/{patient_id}/clip/{filename}/plv"
            "?epoch=full&despiked=true"
        )
    assert raw.status_code == 200
    assert despiked.status_code == 200
    raw_data = raw.json()
    despiked_data = despiked.json()

    assert raw_data["has_plv"] is True
    assert raw_data["epoch"] == "Pre_Trigger"
    assert raw_data["despiked"] is False
    assert len(raw_data["freqs"]) == 25
    assert len(raw_data["pair_labels"]) == 6
    assert raw_data["channel_labels"] == ["A", "B", "C", "D"]
    assert len(raw_data["plv"]) == 25
    assert len(raw_data["plv"][0]) == 6
    assert raw_data["plv"][0][0] is None
    assert raw_data["plv"][1][0] == pytest.approx(0.4)
    assert raw_data["n_samples"] == 1875
    assert raw_data["masked_fraction_channel"][0] == pytest.approx(0.1)
    assert raw_data["masked_fraction_pair"][0] == pytest.approx(0.1)

    assert despiked_data["has_plv"] is True
    assert despiked_data["epoch"] == "Full"
    assert despiked_data["despiked"] is True
    assert despiked_data["channel_labels"] == ["W", "X", "Y", "Z"]
    assert despiked_data["pair_labels"][0] == "W.X"
    assert despiked_data["plv"][1][0] == pytest.approx(0.7)


def test_api_clip_plv_malformed_returns_unavailable(
    app_client: TestClient, tmp_path, monkeypatch
):
    monkeypatch.setattr("web_v2.routers.net_reorg.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.connectivity.plv.PATIENTS_DIR", tmp_path)
    patient_id = "123"
    filename = "clip.dat"
    path = (
        tmp_path
        / patient_id
        / "rns_net_reorg"
        / "connectivity"
        / f"PLV.Pre_Trigger.{patient_id}.{filename}.npz"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, signal=np.ones((10, 2)), freqs=np.arange(10))
    mock_cat = pd.DataFrame(
        [{"Filename": filename, "original_index": 1, "Sampling rate": 250.0}]
    )
    with patch("web_v2.routers.net_reorg.load_catalog", return_value=mock_cat):
        response = app_client.get(
            f"/api/net-reorg/patient/{patient_id}/clip/{filename}/plv"
            "?epoch=pre_trigger"
        )
    assert response.status_code == 200
    data = response.json()
    assert data["has_plv"] is False
    assert "Failed to load PLV NPZ" in data["message"]


def _patch_plv_dirs(monkeypatch, tmp_path):
    monkeypatch.setattr("rns_net_reorg.config.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.connectivity.plv.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.connectivity.aggregate.PATIENTS_DIR", tmp_path)


def _write_patient_plv_npz(
    root, patient_id, clips, epoch="Pre_Trigger", despiked=False, pair_label=None
):
    conn = root / patient_id / "rns_net_reorg" / "connectivity"
    conn.mkdir(parents=True, exist_ok=True)
    freqs = np.logspace(np.log10(96), np.log10(3), 25)
    n = len(clips)
    signal = np.zeros((n, 25, 6), dtype=float)
    alpha_ix = np.flatnonzero((freqs >= 8) & (freqs < 15))
    filenames = []
    timestamps = []
    for i, clip in enumerate(clips):
        signal[i, alpha_ix, :] = clip["value"]
        filenames.append(clip["filename"])
        timestamps.append(clip["timestamp"])
    prefix = "PLVDespiked" if despiked else "PLV"
    path = conn / f"{prefix}.{epoch}.{patient_id}.npz"
    if pair_label is None:
        pair_label = np.tile(
            np.array(["A.B", "A.C", "A.D", "B.C", "B.D", "C.D"]), (n, 1)
        )
    np.savez(
        path,
        signal=signal,
        freqs=freqs,
        clip_filename=np.asarray(filenames),
        clip_timestamp=np.asarray(timestamps),
        channel_label=np.tile(np.array(["A", "B", "C", "D"]), (n, 1)),
        pair_label=pair_label,
        axis_ord=np.array(["clip", "wavelet", "pair"]),
    )
    catalog = pd.DataFrame(
        [
            {
                "Filename": clip["filename"],
                "ECoG pre-trigger length": 30.0,
                "Raw UTC Timestamp": clip.get(
                    "utc_timestamp", clip["timestamp"]
                ),
                "original_index": i,
                "Sampling rate": 250.0,
                "ECoG length": 90.0,
            }
            for i, clip in enumerate(clips)
        ]
    )
    return path, catalog


def test_api_daily_plv_features_missing_returns_empty(app_client: TestClient, tmp_path, monkeypatch):
    _patch_plv_dirs(monkeypatch, tmp_path)
    response = app_client.get("/api/net-reorg/patient/999/daily-plv-features")
    assert response.status_code == 200
    data = response.json()
    assert data["plv_present"] is False
    assert data["plv_despiked_present"] is False
    assert data["dates"] == []
    assert data["values"] == []
    assert "009_aggregate_plv" in data["message"]

    pair_resp = app_client.get(
        "/api/net-reorg/patient/123/daily-plv-features?metric=pair_0"
    )
    assert pair_resp.status_code == 200
    pair_data = pair_resp.json()
    labels = {item["value"]: item["label"] for item in pair_data["metric_options"]}
    assert labels["pair_0"] == "Pair 1"
    assert labels["pair_5"] == "Pair 6"
    assert pair_data["dates"] == []
    assert "009_aggregate_plv" in pair_data["message"]


def test_api_daily_plv_features_series_and_epoch_selection(
    app_client: TestClient, tmp_path, monkeypatch
):
    _patch_plv_dirs(monkeypatch, tmp_path)
    patient_id = "123"
    _write_patient_plv_npz(
        tmp_path,
        patient_id,
        [
            {
                "filename": "pre1.dat",
                "timestamp": "2020-01-01 08:00:00",
                "utc_timestamp": "2020-01-01T14:00:00",
                "value": 0.4,
            },
            {
                "filename": "pre2.dat",
                "timestamp": "2020-01-02 08:00:00",
                "utc_timestamp": "2020-01-02T14:00:00",
                "value": 0.6,
            },
        ],
    )
    _write_patient_plv_npz(
        tmp_path,
        patient_id,
        [
            {
                "filename": "d1.dat",
                "timestamp": "2020-01-01 08:00:00",
                "utc_timestamp": "2020-01-01T14:00:00",
                "value": 0.5,
            },
            {
                "filename": "d3.dat",
                "timestamp": "2020-01-03 08:00:00",
                "utc_timestamp": "2020-01-03T14:00:00",
                "value": 0.7,
            },
        ],
        despiked=True,
    )
    _write_patient_plv_npz(
        tmp_path,
        patient_id,
        [
            {
                "filename": "full1.dat",
                "timestamp": "2020-02-01 08:00:00",
                "utc_timestamp": "2020-02-01T14:00:00",
                "value": 0.55,
            },
        ],
        epoch="Full",
    )
    catalog = pd.DataFrame(
        [
            {
                "Filename": name,
                "ECoG pre-trigger length": 30.0,
                "Raw UTC Timestamp": utc,
                "original_index": i,
            }
            for i, (name, utc) in enumerate(
                [
                    ("pre1.dat", "2020-01-01T14:00:00"),
                    ("pre2.dat", "2020-01-02T14:00:00"),
                    ("d1.dat", "2020-01-01T14:00:00"),
                    ("d3.dat", "2020-01-03T14:00:00"),
                    ("full1.dat", "2020-02-01T14:00:00"),
                ]
            )
        ]
    )
    monkeypatch.setattr(
        "web_v2.plv_trends.load_catalog", lambda _pid: catalog
    )

    pre_resp = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-features"
        "?epoch=pre_trigger&band=Alpha%20(8-15Hz)&metric=global&bin=day&split=all"
    )
    assert pre_resp.status_code == 200
    pre = pre_resp.json()
    assert pre["plv_present"] is True
    assert pre["plv_despiked_present"] is True
    assert pre["epoch"] == "pre_trigger"
    assert pre["epoch_label"] == "Pre-trigger (30 s)"
    assert pre["metric_column"] == "PLV_Global"
    assert pre["metric_label"] == "Global"
    assert pre["dates"] == ["2020-01-01", "2020-01-02"]
    assert pre["values"] == pytest.approx([0.4, 0.6])
    assert pre["n_calendar_days"] == 2
    assert pre["n_observed_days"] == 2
    assert "Alpha (8-15Hz)" in pre["available_bands"]
    assert "pair_0" in pre["available_metrics"]
    option_values = [item["value"] for item in pre["metric_options"]]
    assert option_values[:3] == ["global", "intra", "inter"]
    assert option_values[3:] == [f"pair_{i}" for i in range(6)]

    despiked_resp = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-features"
        "?epoch=pre_trigger&band=Alpha%20(8-15Hz)&metric=intra&despiked=true"
    )
    assert despiked_resp.status_code == 200
    despiked = despiked_resp.json()
    assert despiked["despiked"] is True
    assert despiked["metric_column"] == "PLV_Intra"
    assert despiked["dates"] == ["2020-01-01", "2020-01-02", "2020-01-03"]
    assert despiked["values"][0] == pytest.approx(0.5)
    assert despiked["values"][1] is None
    assert despiked["values"][2] == pytest.approx(0.7)

    full_resp = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-features"
        "?epoch=full&band=Alpha%20(8-15Hz)&metric=global"
    )
    assert full_resp.status_code == 200
    full = full_resp.json()
    assert full["epoch"] == "full"
    assert full["epoch_label"] == "Full clip"
    assert full["plv_present"] is True
    assert full["plv_despiked_present"] is False
    assert full["dates"] == ["2020-02-01"]
    assert full["values"] == pytest.approx([0.55])

    missing_variant = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-features"
        "?epoch=full&band=Alpha%20(8-15Hz)&metric=global&despiked=true"
    )
    assert missing_variant.status_code == 200
    missing = missing_variant.json()
    assert missing["plv_present"] is True
    assert missing["plv_despiked_present"] is False
    assert missing["dates"] == []
    assert missing["values"] == []
    assert "despiked" in missing["message"].lower()
    assert "009_aggregate_plv" in missing["message"]


def test_api_daily_plv_features_pair_metric(
    app_client: TestClient, tmp_path, monkeypatch
):
    _patch_plv_dirs(monkeypatch, tmp_path)
    patient_id = "123"
    _, catalog = _write_patient_plv_npz(
        tmp_path,
        patient_id,
        [
            {
                "filename": "a.dat",
                "timestamp": "2020-01-01 08:00:00",
                "utc_timestamp": "2020-01-01T14:00:00",
                "value": 0.41,
            },
            {
                "filename": "b.dat",
                "timestamp": "2020-01-02 08:00:00",
                "utc_timestamp": "2020-01-02T14:00:00",
                "value": 0.63,
            },
        ],
    )
    monkeypatch.setattr(
        "web_v2.plv_trends.load_catalog", lambda _pid: catalog
    )

    response = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-features"
        "?epoch=pre_trigger&band=Alpha%20(8-15Hz)&metric=pair_2"
    )
    assert response.status_code == 200
    data = response.json()
    assert data["metric"] == "pair_2"
    assert data["metric_column"] == "PLV_Pair_2"
    assert data["metric_label"] == "A / D"
    assert data["y_label"] == "Daily PLV A / D"
    labels = {item["value"]: item["label"] for item in data["metric_options"]}
    assert labels["pair_0"] == "A / B"
    assert labels["pair_5"] == "C / D"
    assert data["dates"] == ["2020-01-01", "2020-01-02"]
    assert data["values"] == pytest.approx([0.41, 0.63])


def test_api_daily_plv_grid_series_and_shared_dates(
    app_client: TestClient, tmp_path, monkeypatch
):
    _patch_plv_dirs(monkeypatch, tmp_path)
    patient_id = "123"
    _, catalog = _write_patient_plv_npz(
        tmp_path,
        patient_id,
        [
            {
                "filename": "d1.dat",
                "timestamp": "2020-01-01 08:00:00",
                "utc_timestamp": "2020-01-01T14:00:00",
                "value": 0.4,
            },
            {
                "filename": "d2.dat",
                "timestamp": "2020-01-02 08:00:00",
                "utc_timestamp": "2020-01-02T14:00:00",
                "value": np.nan,
            },
        ],
    )
    monkeypatch.setattr(
        "web_v2.plv_trends.load_catalog", lambda _pid: catalog
    )

    response = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-grid"
        "?epoch=pre_trigger"
    )
    assert response.status_code == 200
    data = response.json()
    assert data["dates"] == ["2020-01-01", "2020-01-02"]
    assert "Alpha (8-15Hz)" in data["bands"]
    assert "Theta (4-8Hz)" in data["bands"]
    assert data["bands"].index("Theta (4-8Hz)") < data["bands"].index(
        "Alpha (8-15Hz)"
    )
    assert list(data["values"]["Alpha (8-15Hz)"].keys()) == [
        "global",
        "intra",
        "inter",
        "pair_0",
        "pair_1",
        "pair_2",
        "pair_3",
        "pair_4",
        "pair_5",
    ]
    assert data["values"]["Alpha (8-15Hz)"]["global"][0] == pytest.approx(0.4)
    assert data["values"]["Alpha (8-15Hz)"]["global"][1] is None
    assert data["values"]["Theta (4-8Hz)"]["global"] == pytest.approx([0.0, 0.0])
    assert data["values"]["Alpha (8-15Hz)"]["pair_0"][0] == pytest.approx(0.4)
    labels = {item["value"]: item for item in data["metric_options"]}
    assert labels["pair_0"]["label"] == "A / B"
    assert labels["pair_0"]["montage_varies"] is False
    assert data["montage_note"] is None
    assert data["n_calendar_days"] == 2
    assert data["n_observed_days"] == 2


def test_api_daily_plv_grid_missing_returns_empty(
    app_client: TestClient, tmp_path, monkeypatch
):
    _patch_plv_dirs(monkeypatch, tmp_path)
    response = app_client.get("/api/net-reorg/patient/999/daily-plv-grid")
    assert response.status_code == 200
    data = response.json()
    assert data["plv_present"] is False
    assert data["dates"] == []
    assert data["values"] == {}
    assert "009_aggregate_plv" in data["message"]

    patient_id = "123"
    _, catalog = _write_patient_plv_npz(
        tmp_path,
        patient_id,
        [
            {
                "filename": "full1.dat",
                "timestamp": "2020-02-01 08:00:00",
                "utc_timestamp": "2020-02-01T14:00:00",
                "value": 0.55,
            },
        ],
        epoch="Full",
    )
    monkeypatch.setattr(
        "web_v2.plv_trends.load_catalog", lambda _pid: catalog
    )
    variant_resp = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-grid"
        "?epoch=full&despiked=true"
    )
    assert variant_resp.status_code == 200
    variant_data = variant_resp.json()
    assert variant_data["plv_present"] is True
    assert variant_data["plv_despiked_present"] is False
    assert variant_data["dates"] == []
    assert variant_data["values"] == {}
    assert "despiked" in variant_data["message"].lower()


def test_api_daily_plv_pair_labels_montage_varies(
    app_client: TestClient, tmp_path, monkeypatch
):
    _patch_plv_dirs(monkeypatch, tmp_path)
    patient_id = "123"
    _, catalog = _write_patient_plv_npz(
        tmp_path,
        patient_id,
        [
            {
                "filename": "a.dat",
                "timestamp": "2020-01-01 08:00:00",
                "utc_timestamp": "2020-01-01T14:00:00",
                "value": 0.4,
            },
            {
                "filename": "b.dat",
                "timestamp": "2020-01-02 08:00:00",
                "utc_timestamp": "2020-01-02T14:00:00",
                "value": 0.5,
            },
        ],
        pair_label=np.array(
            [
                ["A.B", "A.C", "A.D", "B.C", "B.D", "C.D"],
                ["W.X", "A.C", "A.D", "B.C", "B.D", "C.D"],
            ]
        ),
    )
    monkeypatch.setattr(
        "web_v2.plv_trends.load_catalog", lambda _pid: catalog
    )
    response = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-grid?epoch=pre_trigger"
    )
    assert response.status_code == 200
    labels = {item["value"]: item for item in response.json()["metric_options"]}
    assert labels["pair_0"]["label"] == "Pair 1 (montage varies)"
    assert labels["pair_0"]["montage_varies"] is True
    assert labels["pair_1"]["label"] == "A / C"
    assert labels["pair_1"]["montage_varies"] is False
    assert "positional" in response.json()["montage_note"]


def test_api_daily_plv_features_invalid_metric_and_band(
    app_client: TestClient, tmp_path, monkeypatch
):
    _patch_plv_dirs(monkeypatch, tmp_path)
    patient_id = "123"
    _, catalog = _write_patient_plv_npz(
        tmp_path,
        patient_id,
        [
            {
                "filename": "a.dat",
                "timestamp": "2020-01-01 08:00:00",
                "utc_timestamp": "2020-01-01T14:00:00",
                "value": 0.4,
            },
        ],
    )
    monkeypatch.setattr(
        "web_v2.plv_trends.load_catalog", lambda _pid: catalog
    )

    bad_metric = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-features?metric=mean"
    )
    assert bad_metric.status_code == 400
    assert "metric" in bad_metric.json()["detail"]

    bad_band = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-features"
        "?band=NotABand"
    )
    assert bad_band.status_code == 400
    assert "band" in bad_band.json()["detail"]


def test_api_daily_plv_features_malformed_npz_returns_400(
    app_client: TestClient, tmp_path, monkeypatch
):
    _patch_plv_dirs(monkeypatch, tmp_path)
    patient_id = "123"
    conn = tmp_path / patient_id / "rns_net_reorg" / "connectivity"
    conn.mkdir(parents=True, exist_ok=True)
    np.savez(conn / f"PLV.Pre_Trigger.{patient_id}.npz", clip_filename=np.array(["a.dat"]))
    monkeypatch.setattr(
        "web_v2.plv_trends.load_catalog",
        lambda _pid: pd.DataFrame(
            [
                {
                    "Filename": "a.dat",
                    "ECoG pre-trigger length": 30.0,
                    "Raw UTC Timestamp": "2020-01-01T14:00:00",
                    "original_index": 0,
                }
            ]
        ),
    )

    response = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-features"
    )
    assert response.status_code == 400
    assert response.json()["detail"]


def test_api_daily_plv_week_and_day_night(
    app_client: TestClient, tmp_path, monkeypatch
):
    monkeypatch.setattr("rns_net_reorg.config.PATIENTS_DIR", tmp_path)
    monkeypatch.setattr("rns_net_reorg.connectivity.plv.PATIENTS_DIR", tmp_path)
    patient_id = "123"
    _write_patient_plv_npz(
        tmp_path,
        patient_id,
        [
            {
                "filename": "mon.dat",
                "timestamp": "2020-01-06 08:00:00",
                "utc_timestamp": "2020-01-06T14:00:00",
                "value": 0.2,
            },
            {
                "filename": "fri.dat",
                "timestamp": "2020-01-10 08:00:00",
                "utc_timestamp": "2020-01-10T14:00:00",
                "value": 0.6,
            },
            {
                "filename": "day.dat",
                "timestamp": "2020-06-15 08:00:00",
                "utc_timestamp": "2020-06-15T13:00:00",
                "value": 0.4,
            },
            {
                "filename": "night.dat",
                "timestamp": "2020-06-15 22:00:00",
                "utc_timestamp": "2020-06-16T03:00:00",
                "value": 0.7,
            },
            {
                "filename": "bad.dat",
                "timestamp": "2020-01-08 08:00:00",
                "utc_timestamp": "",
                "value": 0.99,
            },
        ],
    )
    catalog = pd.DataFrame(
        [
            {
                "Filename": clip["filename"],
                "ECoG pre-trigger length": 30.0,
                "Raw UTC Timestamp": clip.get("utc_timestamp", clip["timestamp"]),
                "original_index": i,
            }
            for i, clip in enumerate(
                [
                    {
                        "filename": "mon.dat",
                        "timestamp": "2020-01-06 08:00:00",
                        "utc_timestamp": "2020-01-06T14:00:00",
                    },
                    {
                        "filename": "fri.dat",
                        "timestamp": "2020-01-10 08:00:00",
                        "utc_timestamp": "2020-01-10T14:00:00",
                    },
                    {
                        "filename": "day.dat",
                        "timestamp": "2020-06-15 08:00:00",
                        "utc_timestamp": "2020-06-15T13:00:00",
                    },
                    {
                        "filename": "night.dat",
                        "timestamp": "2020-06-15 22:00:00",
                        "utc_timestamp": "2020-06-16T03:00:00",
                    },
                    {
                        "filename": "bad.dat",
                        "timestamp": "2020-01-08 08:00:00",
                        "utc_timestamp": "",
                    },
                ]
            )
        ]
    )
    monkeypatch.setattr(
        "web_v2.plv_trends.load_catalog", lambda _pid: catalog
    )

    week_resp = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-features"
        "?bin=week&band=Alpha%20(8-15Hz)&metric=global"
    )
    assert week_resp.status_code == 200
    week = week_resp.json()
    assert week["bin"] == "week"
    assert week["period_label"] == "week"
    assert week["y_label"].startswith("Weekly PLV")
    assert "2020-01-06" in week["dates"]
    assert week["values"][week["dates"].index("2020-01-06")] == pytest.approx(0.4)
    assert week["n_calendar_bins"] == len(week["dates"])
    assert week["n_observed_bins"] == 2
    assert week["n_calendar_days"] == 0

    split_resp = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-features"
        "?split=day_night&band=Alpha%20(8-15Hz)&metric=global"
    )
    assert split_resp.status_code == 200
    split = split_resp.json()
    assert split["split"] == "day_night"
    assert len(split["series"]) == 2
    day_series = next(item for item in split["series"] if item["id"] == "day")
    night_series = next(item for item in split["series"] if item["id"] == "night")
    assert len(day_series["values"]) == len(split["dates"])
    assert len(night_series["values"]) == len(split["dates"])
    june_idx = split["dates"].index("2020-06-15")
    assert day_series["values"][june_idx] == pytest.approx(0.4)
    assert night_series["values"][june_idx] == pytest.approx(0.7)
    assert split["n_unclassified_clips"] == 1

    grid_resp = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-grid?bin=week"
    )
    assert grid_resp.status_code == 200
    grid = grid_resp.json()
    assert grid["bin"] == "week"
    assert grid["dates"]
    assert "Alpha (8-15Hz)" in grid["values"]

    invalid_bin = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-features?bin=month"
    )
    assert invalid_bin.status_code == 400
    invalid_split = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-features?split=invalid"
    )
    assert invalid_split.status_code == 400


def test_net_reorg_daily_plv_page_renders(app_client: TestClient):
    response = app_client.get("/net-reorg/daily-plv?patient_id=7000001")
    assert response.status_code == 200
    assert "Daily PLV" in response.text
    assert 'name="plv-bin"' in response.text
    assert 'name="plv-split"' in response.text
    assert 'value="week"' in response.text
    assert 'value="day_night"' in response.text
    assert 'id="split-note"' in response.text
    assert 'id="daily-slope-summary"' in response.text
    assert 'id="patient-select"' in response.text
    assert 'id="epoch-select"' in response.text
    assert 'id="band-select"' in response.text
    assert 'id="metric-select"' in response.text
    assert 'id="overview-open"' in response.text
    assert 'id="overview-checkbox"' not in response.text
    assert 'id="overview-modal"' in response.text
    assert 'id="overview-table"' in response.text
    assert 'id="overview-zoom"' in response.text
    assert 'id="overview-zoom-fit"' in response.text
    assert 'id="overview-download-html"' in response.text
    assert 'id="overview-download-png"' in response.text
    assert 'id="daily-plv-modal"' in response.text
    assert 'role="dialog"' in response.text
    assert 'value="pair_0"' in response.text
    assert "Channel pairs" in response.text
    assert 'id="despiked-checkbox"' in response.text
    assert 'id="daily-plotly-container"' in response.text
    assert 'value="7000001" selected' in response.text
    assert 'id="plv-bin-week"' in response.text
    assert 'id="plv-split-day-night"' in response.text
    assert "Time bin" in response.text
    assert "trend-plot-header" in response.text
    assert "net_reorg_daily_plv.js" in response.text


def test_net_reorg_daily_plv_page_unknown_patient_unselected(app_client: TestClient):
    response = app_client.get("/net-reorg/daily-plv?patient_id=9999999")
    assert response.status_code == 200
    assert 'id="patient-select"' in response.text
    assert 'value="9999999" selected' not in response.text
    assert "Select a patient to load daily PLV trends." in response.text


def test_net_reorg_explorer_page_has_daily_plv_link(app_client: TestClient):
    presence = {
        "pre_trigger": True,
        "pre_trigger_despiked": False,
        "full": True,
        "full_despiked": False,
        "present_count": 2,
        "any": True,
        "all": False,
        "missing_labels": ["Pre-trigger despiked", "Full despiked"],
    }
    with patch("web_v2.routers.net_reorg.is_thalamic_patient", return_value=True), patch(
        "web_v2.routers.net_reorg._daily_plv_presence",
        return_value=presence,
    ), patch(
        "web_v2.routers.net_reorg._pretrigger_ll_path",
        return_value=type("P", (), {"is_file": lambda self: True})(),
    ), patch(
        "web_v2.routers.net_reorg._pretrigger_desai_path",
        return_value=type("P", (), {"is_file": lambda self: False})(),
    ):
        response = app_client.get("/net-reorg-explorer?patient_id=7000001")
    assert response.status_code == 200
    assert 'id="btn-daily-plv"' in response.text
    assert "/net-reorg/daily-plv?patient_id=7000001" in response.text
    assert "Missing: Pre-trigger despiked, Full despiked" in response.text
    assert "#ffedd5" in response.text


def test_api_daily_plv_all_uses_central_thumbnail_date(
    app_client: TestClient, tmp_path, monkeypatch
):
    _patch_plv_dirs(monkeypatch, tmp_path)
    patient_id = "123"
    _, catalog = _write_patient_plv_npz(
        tmp_path,
        patient_id,
        [
            {
                "filename": "evening.dat",
                "timestamp": "2020-01-07 05:00:00",
                "utc_timestamp": "2020-01-07T05:00:00",
                "value": 0.4,
            },
        ],
    )
    monkeypatch.setattr(
        "web_v2.plv_trends.load_catalog", lambda _pid: catalog
    )
    response = app_client.get(
        f"/api/net-reorg/patient/{patient_id}/daily-plv-features"
        "?bin=day&split=all&band=Alpha%20(8-15Hz)&metric=global"
    )
    assert response.status_code == 200
    data = response.json()
    assert data["dates"] == ["2020-01-06"]
    assert data["values"] == pytest.approx([0.4])


def test_api_net_reorg_catalog_analysis_and_plv_membership(
    app_client: TestClient, tmp_path, monkeypatch
):
    from web_v2.dependencies import get_ecog_repo
    from web_v2.main import app

    _patch_plv_dirs(monkeypatch, tmp_path)
    patient_id = "123"
    clips = [
        {
            "filename": "evening.dat",
            "timestamp": "2020-01-06 23:00:00",
            "utc_timestamp": "2020-01-07T05:00:00",
            "value": 0.4,
        },
        {
            "filename": "morning_night.dat",
            "timestamp": "2020-01-07 01:00:00",
            "utc_timestamp": "2020-01-07T07:00:00",
            "value": 0.5,
        },
        {
            "filename": "day.dat",
            "timestamp": "2020-01-06 08:00:00",
            "utc_timestamp": "2020-01-06T14:00:00",
            "value": 0.3,
        },
    ]
    _write_patient_plv_npz(tmp_path, patient_id, clips)
    catalog = pd.DataFrame(
        [
            {
                "Filename": "evening.dat",
                "original_index": 0,
                "Sampling rate": 250.0,
                "ECoG length": 90.0,
                "Raw UTC Timestamp": "2020-01-07T05:00:00",
            },
            {
                "Filename": "morning_night.dat",
                "original_index": 1,
                "Sampling rate": 250.0,
                "ECoG length": 90.0,
                "Raw UTC Timestamp": "2020-01-07T07:00:00",
            },
            {
                "Filename": "day.dat",
                "original_index": 2,
                "Sampling rate": 250.0,
                "ECoG length": 90.0,
                "Raw UTC Timestamp": "2020-01-06T14:00:00",
            },
            {
                "Filename": "extra.dat",
                "original_index": 3,
                "Sampling rate": 250.0,
                "ECoG length": 90.0,
                "Raw UTC Timestamp": "2020-01-06T14:00:00",
            },
        ]
    )
    monkeypatch.setattr(
        "web_v2.routers.net_reorg.load_catalog", lambda _pid: catalog
    )
    prev = app.dependency_overrides[get_ecog_repo]
    app.dependency_overrides[get_ecog_repo] = lambda: _NoDatEcogRepo()
    try:
        night = app_client.get(
            f"/api/net-reorg/patient/{patient_id}/catalog"
            "?analysis_date=2020-01-06&analysis_bin=day&clip_period=night"
            "&plv_epoch=pre_trigger&plv_despiked=false"
        )
        assert night.status_code == 200
        night_names = [c["filename"] for c in night.json()["clips"]]
        assert night_names == ["evening.dat", "morning_night.dat"]

        day = app_client.get(
            f"/api/net-reorg/patient/{patient_id}/catalog"
            "?analysis_date=2020-01-06&analysis_bin=day&clip_period=day"
            "&plv_epoch=pre_trigger&plv_despiked=false"
        )
        assert day.status_code == 200
        assert [c["filename"] for c in day.json()["clips"]] == ["day.dat"]

        calendar = app_client.get(
            f"/api/net-reorg/patient/{patient_id}/catalog"
            "?date_from=2020-01-06&date_to=2020-01-06"
            "&plv_epoch=pre_trigger&plv_despiked=false"
        )
        assert calendar.status_code == 200
        calendar_names = [c["filename"] for c in calendar.json()["clips"]]
        assert "extra.dat" not in calendar_names
        assert "day.dat" in calendar_names
        assert "evening.dat" in calendar_names

        missing_npz = app_client.get(
            f"/api/net-reorg/patient/{patient_id}/catalog"
            "?plv_epoch=full&plv_despiked=false"
        )
        assert missing_npz.status_code == 400
        assert "009_aggregate_plv" in missing_npz.json()["detail"]
    finally:
        app.dependency_overrides[get_ecog_repo] = prev


def test_net_reorg_explorer_page_analysis_filter_label(app_client: TestClient):
    response = app_client.get(
        "/net-reorg-explorer?patient_id=7000001"
        "&analysis_date=2020-01-06&analysis_bin=day&clip_period=night"
    )
    assert response.status_code == 200
    assert "Monday night" in response.text
    assert "analysis date" in response.text
    assert 'name="analysis_date"' in response.text


def _glm_daily_frame(n_days=18):
    index = pd.timedelta_range(start=0, periods=n_days, freq="D", name="time_since_implant")
    rng = np.linspace(0.2, 1.8, n_days)
    daily = pd.DataFrame(
        {
            "LL_mean": rng,
            "Fac_0": np.sin(np.linspace(0, 7, n_days)) + 1.5,
            "Fac_1": np.cos(np.linspace(0, 7, n_days)) + 1.5,
            "Fac_2": np.sin(np.linspace(0, 2.5, n_days)) + 1.4,
            "Tx_Current_Dose": np.linspace(2.0, 20.0, n_days),
            "Dx_Current_LE": [i % 4 for i in range(n_days)],
        },
        index=index,
    )
    daily.attrs["implant_date"] = "2020-01-01"
    daily.attrs["patient_id"] = "123"
    return daily


def _glm_model_frame(peak_window=90):
    from rns_net_reorg.modeling import glm_poisson

    rows = []
    for window in glm_poisson.CUMUL_DAYS:
        r2 = 0.05 + (0.40 if window == peak_window else window / 10000.0)
        rows.append(
            {
                "patient_id": "123",
                "cumulative_days": window,
                "is_permuted": False,
                "permutation_index": 0,
                "r2": r2,
                "deviance_model": 80.0,
                "deviance_null": 100.0,
                "nobs": 16,
                "converged": True,
                "beta_LL_CoVR": 0.10,
                "beta_Fac_0": 0.20,
                "beta_Fac_1": -0.15,
                "beta_Fac_2": 0.05,
            }
        )
        for i in range(1, 7):
            rows.append(
                {
                    "patient_id": "123",
                    "cumulative_days": window,
                    "is_permuted": True,
                    "permutation_index": i,
                    "r2": 0.01 + i * 0.001,
                    "deviance_model": 95.0,
                    "deviance_null": 100.0,
                    "nobs": 16,
                    "converged": True,
                    "beta_LL_CoVR": 0.01 * i,
                    "beta_Fac_0": -0.01 * i,
                    "beta_Fac_1": 0.005 * i,
                    "beta_Fac_2": -0.005 * i,
                }
            )
    return pd.DataFrame.from_records(rows)


def _patch_poisson_glm_paths(monkeypatch, tmp_path):
    def daily_path(pid):
        return tmp_path / str(pid) / f"Daily_NTF_Clinical.{pid}.pkl"

    def glm_path(pid):
        return tmp_path / str(pid) / f"Poisson_Therapy_GLM.{pid}.pkl"

    monkeypatch.setattr("web_v2.routers.net_reorg.daily_ntf_clinical_path", daily_path)
    monkeypatch.setattr("web_v2.routers.net_reorg.poisson_therapy_glm_path", glm_path)
    return daily_path, glm_path


def _write_poisson_glm_pickles(tmp_path, patient_id, daily=None, glm=None, empty_glm=False):
    daily_path = tmp_path / str(patient_id) / f"Daily_NTF_Clinical.{patient_id}.pkl"
    glm_path = tmp_path / str(patient_id) / f"Poisson_Therapy_GLM.{patient_id}.pkl"
    daily_path.parent.mkdir(parents=True, exist_ok=True)
    (daily if daily is not None else _glm_daily_frame()).to_pickle(daily_path)
    if empty_glm:
        pd.DataFrame().to_pickle(glm_path)
    else:
        (glm if glm is not None else _glm_model_frame()).to_pickle(glm_path)
    return daily_path, glm_path


def test_net_reorg_poisson_glm_page_renders(app_client: TestClient):
    response = app_client.get("/net-reorg/poisson-glm?patient_id=7000001")
    assert response.status_code == 200
    assert "Poisson GLM" in response.text
    assert 'id="patient-select"' in response.text
    assert 'value="7000001" selected' in response.text
    assert 'id="window-pills"' in response.text
    assert 'id="kpi-r2"' in response.text
    assert 'id="plot-timeline"' in response.text
    assert "net_reorg_poisson_glm.js" in response.text
    assert "How it works" in response.text
    assert "What Fac_0, Fac_1, and Fac_2 are" in response.text
    assert "What it produces." in response.text
    assert "<b>Purpose:</b>" in response.text
    assert "in-sample Poisson GLM" in response.text
    assert "WCE kernel decay" in response.text
    assert "Permutation null histogram" in response.text
    assert 'aria-label="Explain factor beta trajectories"' in response.text


def test_net_reorg_poisson_glm_page_unknown_patient_unselected(app_client: TestClient):
    response = app_client.get("/net-reorg/poisson-glm?patient_id=9999999")
    assert response.status_code == 200
    assert 'id="patient-select"' in response.text
    assert 'value="9999999" selected' not in response.text
    assert "Select a patient to load Poisson GLM results." in response.text


def test_net_reorg_explorer_page_has_poisson_glm_link(app_client: TestClient):
    complete = {
        "daily": True,
        "glm": True,
        "state": "complete",
        "missing_labels": [],
    }
    partial = {
        "daily": True,
        "glm": False,
        "state": "partial",
        "missing_labels": ["Poisson_Therapy_GLM"],
    }
    missing = {
        "daily": False,
        "glm": False,
        "state": "missing",
        "missing_labels": ["Daily_NTF_Clinical", "Poisson_Therapy_GLM"],
    }
    for presence, color, title_part in (
        (complete, "#dcfce7", "Daily_NTF_Clinical and Poisson_Therapy_GLM"),
        (partial, "#ffedd5", "Missing: Poisson_Therapy_GLM"),
        (missing, "#fef9c3", "012_fit_poisson_glm.py"),
    ):
        with patch("web_v2.routers.net_reorg.is_thalamic_patient", return_value=True), patch(
            "web_v2.routers.net_reorg._poisson_glm_presence",
            return_value=presence,
        ):
            response = app_client.get("/net-reorg-explorer?patient_id=7000001")
        assert response.status_code == 200
        assert 'id="btn-poisson-glm"' in response.text
        assert "/net-reorg/poisson-glm?patient_id=7000001" in response.text
        assert color in response.text
        assert title_part in response.text


def test_api_poisson_glm_missing_and_partial(app_client: TestClient, tmp_path, monkeypatch):
    daily_path, glm_path = _patch_poisson_glm_paths(monkeypatch, tmp_path)
    response = app_client.get("/api/net-reorg/patient/123/poisson-glm")
    assert response.status_code == 200
    data = response.json()
    assert data["available"] is False
    assert data["reason"] == "missing_artifacts"
    assert data["missing"] == ["Daily_NTF_Clinical", "Poisson_Therapy_GLM"]

    daily_path("123").parent.mkdir(parents=True, exist_ok=True)
    _glm_daily_frame().to_pickle(daily_path("123"))
    response = app_client.get("/api/net-reorg/patient/123/poisson-glm")
    assert response.status_code == 200
    data = response.json()
    assert data["reason"] == "missing_artifacts"
    assert data["missing"] == ["Poisson_Therapy_GLM"]


def test_api_poisson_glm_zero_therapy(app_client: TestClient, tmp_path, monkeypatch):
    _patch_poisson_glm_paths(monkeypatch, tmp_path)
    _write_poisson_glm_pickles(tmp_path, "123", empty_glm=True)
    response = app_client.get("/api/net-reorg/patient/123/poisson-glm")
    assert response.status_code == 200
    data = response.json()
    assert data["available"] is False
    assert data["reason"] == "zero_therapy_dose"
    assert data["windows_data"] is None


def test_api_poisson_glm_unreadable_and_invalid(app_client: TestClient, tmp_path, monkeypatch):
    daily_path, glm_path = _patch_poisson_glm_paths(monkeypatch, tmp_path)
    daily_file = daily_path("123")
    glm_file = glm_path("123")
    daily_file.parent.mkdir(parents=True, exist_ok=True)
    daily_file.write_text("not a pickle", encoding="utf-8")
    glm_file.write_text("not a pickle", encoding="utf-8")
    response = app_client.get("/api/net-reorg/patient/123/poisson-glm")
    assert response.status_code == 422
    assert "unreadable" in response.json()["detail"]

    daily = _glm_daily_frame()
    daily.attrs.pop("implant_date")
    daily.to_pickle(daily_file)
    _glm_model_frame().to_pickle(glm_file)
    response = app_client.get("/api/net-reorg/patient/123/poisson-glm")
    assert response.status_code == 422
    assert "implant_date" in response.json()["detail"]


def test_api_poisson_glm_valid_payload(app_client: TestClient, tmp_path, monkeypatch):
    _patch_poisson_glm_paths(monkeypatch, tmp_path)
    _write_poisson_glm_pickles(tmp_path, "123", glm=_glm_model_frame(peak_window=90))
    response = app_client.get("/api/net-reorg/patient/123/poisson-glm")
    assert response.status_code == 200
    data = response.json()
    assert data["available"] is True
    assert data["metadata"]["windows"] == [0, 1, 2, 3, 4, 7, 14, 30, 90, 180, 360, 720]
    assert data["metadata"]["default_window"] == 90
    assert data["windows_data"]["0"]["n_permutations_valid"] == 6
    assert data["timeline"]["dates"]
    assert "wce_smoothed" in data["timeline"]


def test_api_clip_stft_recomputes_after_padding_change(
    app_client: TestClient, tmp_path, monkeypatch
):
    import rns_net_reorg.config
    import web_v2.routers.net_reorg as net_reorg_mod

    monkeypatch.setattr(net_reorg_mod, "PATIENTS_DIR", tmp_path)
    monkeypatch.setattr(net_reorg_mod, "_reload_stim_config", lambda: None)
    net_reorg_mod._STFT_CACHE.clear()

    patient_id = "123"
    filename = "clip.dat"
    mock_cat = pd.DataFrame(
        [{"Filename": filename, "original_index": 1, "Sampling rate": 250.0, "ECoG length": 4.0}]
    )
    t = np.arange(1000) / 250.0
    tone = np.sin(2 * np.pi * 20.0 * t)
    mock_raw = {
        "signal": np.column_stack([tone, tone, tone, tone]),
        "channel": {"label": np.array(["A", "B", "C", "D"])},
        "sample": {"timestamp": t, "filename": np.array([filename] * len(t))},
    }
    pads = []

    def fake_blank(data_dict, hold_sample=10, pad_sample=250):
        pads.append(pad_sample)
        data_dict["signal"][100 : 100 + pad_sample, :] = np.nan
        return {"onset_ix": [100], "offset_ix": [99 + pad_sample]}

    url = f"/api/net-reorg/patient/{patient_id}/clip/{filename}/stft?blank_stims=true"
    with patch("web_v2.routers.net_reorg.load_catalog", return_value=mock_cat), patch(
        "web_v2.routers.net_reorg.build_data_dict",
        side_effect=lambda pid, row: copy.deepcopy(mock_raw),
    ), patch("web_v2.routers.net_reorg.nan_hold_sample", side_effect=fake_blank):
        monkeypatch.setattr(rns_net_reorg.config, "STIM_PAD_SAMPLE_SEC", 0.2)
        first = app_client.get(url).json()
        monkeypatch.setattr(rns_net_reorg.config, "STIM_PAD_SAMPLE_SEC", 1.0)
        second = app_client.get(url).json()

    assert pads == [50, 250]
    assert first["segments"] == [{"onset_ix": 100, "offset_ix": 149}]
    assert second["segments"] == [{"onset_ix": 100, "offset_ix": 349}]
    assert first["channels"][0]["mag"] != second["channels"][0]["mag"]
