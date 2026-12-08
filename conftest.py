"""Test isolation: every test session uses an empty temp data root outside the project.

data_ecog exists but has no patients/, so dataset-dependent tests skip and the web
startup check passes. Set once here (rootdir conftest loads before all test modules).
"""
import atexit
import os
import shutil
import tempfile
from pathlib import Path

_TEST_ROOT = Path(tempfile.mkdtemp(prefix="rns_tests_"))
atexit.register(shutil.rmtree, _TEST_ROOT, ignore_errors=True)
_DATA_ROOT = _TEST_ROOT / "data_ecog"
_DATA_ROOT.mkdir()
os.environ["RNS_DATA_PATH"] = str(_DATA_ROOT)  # must precede any rns_net_reorg import
os.environ.setdefault("MPLBACKEND", "Agg")  # avoid TkAgg background-thread teardown crashes in tests

# Header-only reference tables in state.sqlite3: pages read them, and no patients means no outcome data is ever invented.
from rns_net_reorg.io.reference_db import (  # noqa: E402
    REF_COLUMNS,
    import_reference,
    save_ntf_clip_windows,
)

_REF_CSV = _TEST_ROOT / "NP_Reference.csv"
_REF_CSV.write_text(",".join(csv_name for _, csv_name in REF_COLUMNS) + "\n", encoding="utf-8")
_NOTES_CSV = _TEST_ROOT / "notes.csv"
_NOTES_CSV.write_text("pat_id,encounter_id,appt_time,seizure_frequency,freq_per_month\n", encoding="utf-8")
import_reference(_TEST_ROOT / "state.sqlite3", _REF_CSV, _NOTES_CSV)
save_ntf_clip_windows({}, _TEST_ROOT / "state.sqlite3")


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "full_fda: run Fig 2 FDA permutation tests with the real 10,000 permutations",
    )
