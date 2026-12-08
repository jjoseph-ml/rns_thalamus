from support_reference import point_reference_at
"""Shared data-path resolution (rns_net_reorg.config), restructure safety, and npref error handling.

Subprocess probes are used where behavior depends on import-time configuration.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from rns_net_reorg import config
from rns_net_reorg.io import npref

PROJECT = config.WORKSPACE_ROOT
RESTRUCTURE = PROJECT / "scripts" / "000_restructure_data.py"


def _probe(code, env_updates, cwd):
    env = dict(os.environ)
    env.update(env_updates)
    env["PYTHONPATH"] = str(PROJECT)
    return subprocess.run(
        [sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True, check=True
    ).stdout.strip()


def test_default_root_is_external(monkeypatch):
    monkeypatch.delenv("RNS_DATA_PATH", raising=False)
    expected = PROJECT.parent / "RNS_Thalamus_data" / "data_ecog"
    assert config.resolve_data_root() == expected.resolve()


def test_env_override_and_patient_folder_normalization(monkeypatch, tmp_path):
    root = tmp_path / "RNS_Thalamus_data" / "data_ecog"
    monkeypatch.setenv("RNS_DATA_PATH", str(root / "patients" / "7000002"))
    assert config.resolve_data_root() == root.resolve()
    monkeypatch.setenv("RNS_DATA_PATH", str(root / "patients"))
    assert config.resolve_data_root() == root.resolve()


def test_project_local_root_rejected(monkeypatch):
    monkeypatch.setenv("RNS_DATA_PATH", str(PROJECT / "data_ecog"))
    with pytest.raises(ValueError, match="inside the project"):
        config.resolve_data_root()


def test_resolve_writes_nothing(monkeypatch, tmp_path):
    root = tmp_path / "ext" / "data_ecog"
    monkeypatch.setenv("RNS_DATA_PATH", str(root))
    config.resolve_data_root()
    assert not root.exists()
    monkeypatch.setattr(config, "DATA_ROOT", root)
    with pytest.raises(FileNotFoundError):
        config.ensure_data_root()


def test_relative_path_is_project_relative_and_cwd_independent(tmp_path):
    code = "from rns_net_reorg.config import DATA_ROOT; print(DATA_ROOT)"
    expected = (PROJECT / ".." / "ext" / "data_ecog").resolve()
    for cwd in (tmp_path, PROJECT):
        out = _probe(code, {"RNS_DATA_PATH": "../ext/data_ecog"}, cwd)
        assert Path(out) == expected


def test_tilde_expands_to_home(tmp_path):
    home = tmp_path / "home"
    out = _probe(
        "from rns_net_reorg.config import DATA_ROOT; print(DATA_ROOT)",
        {"RNS_DATA_PATH": "~/rns/data_ecog", "HOME": str(home), "USERPROFILE": str(home)},
        tmp_path,
    )
    assert Path(out) == (home / "rns" / "data_ecog").resolve()


def test_process_env_beats_dotenv_and_import_writes_nothing(tmp_path):
    # .env in the project sets RNS_DATA_PATH; the process env must win, and import must create nothing
    target = tmp_path / "from_process_env" / "data_ecog"
    out = _probe(
        "from rns_net_reorg.config import DATA_ROOT; import os; print(DATA_ROOT, os.path.exists(DATA_ROOT))",
        {"RNS_DATA_PATH": str(target)},
        tmp_path,
    )
    assert out == f"{target.resolve()} False"
    assert not target.exists()


def test_restructure_dry_run_writes_nothing_for_populated_source(tmp_path):
    src = tmp_path / "src"
    patient = src / "City_XXX_7000003 EXTERNAL #PHI"
    (patient / "Data EXTERNAL #PHI").mkdir(parents=True)
    (patient / "Data EXTERNAL #PHI" / "XXX_7000003_session.dat").write_bytes(b"\0" * 16)
    (patient / "XXX_7000003_ECoG_Catalog.csv").write_text("a,b\n1,2\n")
    target = tmp_path / "out" / "patients"
    proc = subprocess.run(
        [sys.executable, str(RESTRUCTURE), "--dry-run", "--skip-cache", "--source", str(src), "--target", str(target)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "7000003" in proc.stdout
    assert not target.parent.exists()


@pytest.mark.parametrize("kind", ["target_inside_source", "project_local_target"])
def test_restructure_refuses_unsafe_targets(tmp_path, kind):
    src = tmp_path / "src"
    src.mkdir()
    target = src / "nested" if kind == "target_inside_source" else PROJECT / "data_ecog" / "patients"
    proc = subprocess.run(
        [sys.executable, str(RESTRUCTURE), "--source", str(src), "--target", str(target)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert proc.returncode == 1
    assert not target.exists()


def test_restructure_copies_files_and_reports_missing_data_without_changing_source(tmp_path):
    src = tmp_path / "src"
    patient = src / "City_XXX_7000003 EXTERNAL #PHI"
    raw = patient / "Data EXTERNAL #PHI"
    raw.mkdir(parents=True)
    (raw / "session.dat").write_bytes(b"\0" * 16)
    catalog = patient / "XXX_7000003_ECoG_Catalog.csv"
    catalog.write_text("Filename\nsession.dat\nmissing.dat\n", encoding="utf-8")
    histograms = patient / "Histograms EXTERNAL #PHI"
    histograms.mkdir()
    (histograms / "Histogram_Daily.csv").write_text("day,count\n", encoding="utf-8")
    before = {p.relative_to(src): p.read_bytes() for p in src.rglob("*") if p.is_file()}
    target = tmp_path / "out" / "patients"
    proc = subprocess.run(
        [sys.executable, str(RESTRUCTURE), "--skip-cache", "--source", str(src), "--target", str(target)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Done." in proc.stdout
    copied = target / "7000003"
    for source_file, copied_file in (
        (raw / "session.dat", copied / "raw/session.dat"),
        (catalog, copied / "metadata/catalog.csv"),
        (histograms / "Histogram_Daily.csv", copied / "derived/histograms_daily.csv"),
    ):
        assert copied_file.read_bytes() == source_file.read_bytes()
    assert (copied / "metadata/missing_dat_files.txt").read_text() == "missing.dat\n"
    assert before == {p.relative_to(src): p.read_bytes() for p in src.rglob("*") if p.is_file()}


@pytest.mark.parametrize("failure", ["catalog", "histogram", "cache", "listing"])
def test_restructure_failures_propagate_without_reporting_done(monkeypatch, tmp_path, capsys, failure):
    import runpy
    from concurrent.futures import ThreadPoolExecutor

    main = runpy.run_path(str(RESTRUCTURE))["main"]
    script_globals = main.__globals__
    src = tmp_path / "src"
    patient = src / "City_XXX_7000003 EXTERNAL #PHI"
    raw = patient / "Data EXTERNAL #PHI"
    raw.mkdir(parents=True)
    (raw / "session.dat").write_bytes(b"\0" * 16)
    catalog = patient / "XXX_7000003_ECoG_Catalog.csv"
    catalog.write_text("Filename\nsession.dat\n", encoding="utf-8")
    histograms = patient / "Histograms EXTERNAL #PHI"
    histograms.mkdir()
    (histograms / "Histogram_Daily.csv").write_text("day,count\n", encoding="utf-8")
    target = tmp_path / "out" / "patients"
    argv = [str(RESTRUCTURE), "--source", str(src), "--target", str(target)]
    if failure != "cache":
        argv.append("--skip-cache")
    monkeypatch.setattr(sys, "argv", argv)

    def fail(*args, **kwargs):
        raise OSError("injected failure")

    if failure == "catalog":
        monkeypatch.setitem(script_globals, "open", fail)
    elif failure == "histogram":
        original_copy2 = script_globals["shutil"].copy2

        def copy_with_histogram_failure(src, dest):
            if "Histogram_Daily" in str(src):
                fail()
            return original_copy2(src, dest)

        monkeypatch.setattr(script_globals["shutil"], "copy2", copy_with_histogram_failure)
    elif failure == "cache":
        # Threads keep the injected loader failure in this process.
        monkeypatch.setitem(script_globals, "ProcessPoolExecutor", ThreadPoolExecutor)
        monkeypatch.setitem(script_globals, "list_available_sessions", lambda *args: [{"index": 0}])
        monkeypatch.setitem(script_globals, "load_ecog_as_mne_raw", fail)
    else:
        monkeypatch.setattr(script_globals["os"], "listdir", fail)
        monkeypatch.setattr(Path, "iterdir", fail)
        with pytest.raises(OSError, match="injected failure"):
            script_globals["_list_dir"](histograms)
        return

    with pytest.raises((OSError, RuntimeError), match="failure|failed"):
        main()
    assert "Done." not in capsys.readouterr().out


def test_reference_store_is_state_db_and_sources_are_processed_reference():
    from rns_net_reorg.io import reference_db

    assert Path(reference_db.REFERENCE_DB) == config.STATE_DB


def test_npref_missing_patient_is_empty_but_read_error_raises(monkeypatch, tmp_path):
    ref = tmp_path / "NP_Reference.csv"
    pd.DataFrame(
        {"Patient ID": ["111"], "Date_First_Implant": ["2020-01-02"], "Localization": ["Thalamic"]}
    ).to_csv(ref, index=False)
    point_reference_at(monkeypatch, ref)
    assert npref.is_thalamic_patient("999") is False
    assert npref.get_patient_implant_date("999") is None

    monkeypatch.setattr("rns_net_reorg.io.reference_db.REFERENCE_DB", tmp_path / "missing.sqlite3")
    with pytest.raises(FileNotFoundError):
        npref.is_thalamic_patient("111")


def test_web_and_scientific_roots_agree(tmp_path):
    # Both layers read one import-time snapshot, so web and pipeline readers cannot diverge
    code = (
        "from web_v2.config import Config\n"
        "from rns_net_reorg import config as c\n"
        "print(Config.get_data_root() == c.DATA_ROOT, Config.get_patients_dir() == c.DATA_ROOT, "
        "c.PATIENTS_DIR == c.DATA_ROOT / 'patients', c.HVLT_CSV.parent.parent == c.EXTERNAL_ROOT)"
    )
    out = _probe(code, {"RNS_DATA_PATH": str(tmp_path / "ext" / "data_ecog")}, tmp_path)
    assert out == "True True True True"
