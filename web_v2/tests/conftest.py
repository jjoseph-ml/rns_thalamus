import pytest
import socket
import threading
import time
import uvicorn
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Set
from fastapi.testclient import TestClient
from web_v2.config import Config
from web_v2.main import app
from web_v2.dependencies import get_patient_repo, get_bookmark_repo, get_ecog_repo
from web_v2.repositories.base import PatientRepository, ECoGRepository
from web_v2.repositories.sqlite_bookmark import SQLiteBookmarkRepository
from web_v2.repositories.state_db import StateDB

class MockPatientRepository(PatientRepository):
    def __init__(self):
        self.patients = [
            {
                "patient_id": "7000001",
                "first_name": "John",
                "middle_name": "M",
                "last_name": "Doe",
                "localization": "Hippocampal",
            },
            {
                "patient_id": "1111111",
                "first_name": "Alice",
                "middle_name": "",
                "last_name": "Smith",
                "localization": "Neocortical",
            },
            {
                "patient_id": "9999999",
                "first_name": "Bob",
                "middle_name": "T",
                "last_name": "Jones",
                "localization": "Hippocampal",
            },
            {
                "patient_id": "5555555",
                "first_name": "Charlie",
                "middle_name": "",
                "last_name": "Brown",
                "localization": None,
            },
            {
                "patient_id": "2222222",
                "first_name": "Dave",
                "middle_name": "K",
                "last_name": "Miller",
                "localization": "Thalamic",
            },
        ]

    def list_patients(self, ids_with_data: Set[str]) -> List[Dict]:
        result = []
        for p in self.patients:
            p_copy = p.copy()
            p_copy["has_data"] = p["patient_id"] in ids_with_data
            result.append(p_copy)
        return result

    def get_patient_by_id(self, patient_id: str) -> Optional[Dict]:
        for p in self.patients:
            if p["patient_id"] == patient_id:
                return p
        return None


class MockECoGRepository(ECoGRepository):
    def list_patient_ids(self) -> List[str]:
        # Only 7000001, 1111111 and 2222222 have data in our mock setup
        return ["7000001", "1111111", "2222222"]

    def get_patient_folder(self, patient_id: str) -> Optional[Path]:
        if patient_id in ["7000001", "1111111", "2222222", "2500001"]:
            from web_v2.config import Config
            return Config.get_patients_dir() / patient_id
        return None

    def get_catalog_and_dat_folder(self, patient_id: str) -> Tuple[Optional[Path], Optional[Path]]:
        folder = self.get_patient_folder(patient_id)
        if folder is not None:
            return folder / "metadata" / "catalog.csv", folder / "raw"
        return None, None

    def get_hvlt_dates(self, patient_id: str) -> List[str]:
        return ["2026-06-19"]

    def get_session_info(self, patient_id: str, session_id: int) -> Optional[Dict]:
        catalog_path, dat_folder = self.get_catalog_and_dat_folder(patient_id)
        if catalog_path is None or not catalog_path.is_file():
            return None
        from rns_ecog import list_available_sessions
        sessions = list_available_sessions(str(catalog_path), str(dat_folder))
        return next((s for s in sessions if s["index"] == session_id), None)

    def load_stim_session_ids(self) -> Set[Tuple[str, int]]:
        return {
            ("7000001", 0),
            ("1111111", 0),
            ("2222222", 0),
            ("7000001", 2),
        }


@pytest.fixture(scope="session")
def synthetic_recordings():
    """Small deterministic recordings, with missing catalog entries to exercise badges."""
    import numpy as np
    import pandas as pd
    from rns_net_reorg.config import PATIENTS_DIR

    filenames = [
        "100000000000000001.dat",
        "real_time.dat",
        "100000000000000002.dat",
        "100000000000000003.dat",
        "100000000000000004.dat",
    ] + [f"synthetic_{i}.dat" for i in range(5, 30)]
    sfreq, duration = 250, 90
    samples = np.random.default_rng(42).integers(
        450, 575, size=(sfreq * duration, 4), dtype=np.int16
    ).tobytes()
    rows = []
    for i, filename in enumerate(filenames + ["missing_1.dat", "missing_2.dat"]):
        row = {
            "Filename": filename,
            "Sampling rate": sfreq,
            "ECoG length": duration,
            "ECoG pre-trigger length": 30,
            "Waveform count": 4,
            "Raw UTC Timestamp": f"2020-01-01T00:{i:02d}:00",
            "ECoG trigger": "Real_Time" if i == 1 else "Scheduled",
        }
        for ch in range(1, 5):
            row[f"Ch {ch} name"] = f"MN{ch} - MN{ch + 1}"
            row[f"Ch {ch} enabled"] = "On"
        rows.append(row)

    for patient_id, patient_rows in (("7000001", rows), ("2500001", rows[-2:])):
        folder = PATIENTS_DIR / patient_id
        (folder / "metadata").mkdir(parents=True)
        (folder / "raw").mkdir()
        pd.DataFrame(patient_rows).to_csv(folder / "metadata" / "catalog.csv", index=False)
        if patient_id == "7000001":
            for filename in filenames:
                (folder / "raw" / filename).write_bytes(samples)
    return {"sessions": len(filenames), "scheduled": len(rows) - 1,
            "scheduled_on_disk": len(filenames) - 1, "missing_only": 2}


SEED_BOOKMARKS = [
    {
        "patient_id": "7000001",
        "session_id": 100,
        "bookmark_type": "event",
        "channel": "LCMN1 - LCMN2",
        "time_sec": 12.345,
        "z_value": 4.5,
        "ll_value": 150.2,
        "status": "Verified",
        "waveform": "Epileptiform",
        "comment": "Typical spike",
        "created_at": "2026-06-19T10:00:00+00:00"
    },
    {
        "patient_id": "7000001",
        "session_id": 100,
        "bookmark_type": "session",
        "comment": "",
        "created_at": "2026-06-19T10:05:00+00:00"
    },
    {
        "patient_id": "1111111",
        "session_id": 200,
        "bookmark_type": "event",
        "channel": "RMN1 - RMN2",
        "time_sec": 45.678,
        "z_value": 7.8,
        "ll_value": 310.5,
        "status": "Reviewed",
        "waveform": "Artifacts",
        "comment": "Sharp wave",
        "created_at": "2026-06-19T10:10:00+00:00"
    }
]


@pytest.fixture(scope="session", autouse=True)
def apply_dependency_overrides(synthetic_recordings):
    mock_patient_repo = MockPatientRepository()
    # Real SQLite repository on the temp state DB (never real annotations), seeded with synthetic rows
    mock_bookmark_repo = SQLiteBookmarkRepository(StateDB(Config.get_state_db_path()))
    for entry in SEED_BOOKMARKS:
        mock_bookmark_repo.upsert_bookmark(dict(entry))
    mock_ecog_repo = MockECoGRepository()

    app.dependency_overrides[get_patient_repo] = lambda: mock_patient_repo
    app.dependency_overrides[get_bookmark_repo] = lambda: mock_bookmark_repo
    app.dependency_overrides[get_ecog_repo] = lambda: mock_ecog_repo

    yield

    app.dependency_overrides.clear()


@pytest.fixture
def app_client():
    with TestClient(app) as client:
        yield client


def get_free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="session")
def test_server():
    port = get_free_port()
    
    # Configure and start Uvicorn server in a background thread
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    
    # Wait until the socket accepts connections
    start_time = time.time()
    while time.time() - start_time < 5.0:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                break
        except OSError:
            time.sleep(0.05)
    else:
        raise RuntimeError(f"FastAPI test server failed to start on port {port}")
        
    base_url = f"http://127.0.0.1:{port}"
    yield base_url
    
    # Signal exit and join server thread
    server.should_exit = True
    thread.join(timeout=2.0)
