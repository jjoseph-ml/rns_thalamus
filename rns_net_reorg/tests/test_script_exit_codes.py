import importlib.util
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from support_reference import point_reference_at

from rns_net_reorg import batch
from rns_net_reorg.io.reference_db import REF_COLUMNS


WORKSPACE = Path(__file__).resolve().parents[2]

SCRIPT_FUNCTIONS = {
    "001_load_raw_data.py": "run_for_patient",
    "002_stim_blanking.py": "process_patient",
    "003_extract_linelength.py": "process_patient",
    "004_extract_npspkdetect.py": "process_patient",
    "005_extract_ll_spikes.py": "process_patient",
    "006_aggregate_pretrigger_features.py": "process_patient",
    "007_extract_wavelets.py": "process_patient",
    "008_extract_plv.py": "process_patient",
    "009_aggregate_plv.py": "process_patient",
    "010_resample_daily_features.py": "process_patient",
    "011_factorize_ntf.py": "process_patient",
    "012_fit_poisson_glm.py": "process_patient",
}

SWALLOW = [
    ("001_load_raw_data.py", "load_catalog", FileNotFoundError),
    ("002_stim_blanking.py", "run_stim_detection_patient", RuntimeError),
    ("003_extract_linelength.py", "run_linelength_patient", RuntimeError),
    ("004_extract_npspkdetect.py", "run_npspkdetect_patient", RuntimeError),
    ("005_extract_ll_spikes.py", "run_spiketimes_patient", RuntimeError),
]


def _load_script(name):
    path = WORKSPACE / "scripts" / name
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _two_patients(tmp_path, monkeypatch, script):
    (tmp_path / "111").mkdir()
    (tmp_path / "222").mkdir()
    monkeypatch.setattr(script, "PATIENTS_DIR", tmp_path)


def _ok_result():
    return SimpleNamespace(skipped_reason=None)


@pytest.mark.parametrize("script_name", list(SCRIPT_FUNCTIONS))
def test_all_exits_nonzero_after_every_patient(script_name, tmp_path, monkeypatch, capsys, caplog):
    script = _load_script(script_name)
    _two_patients(tmp_path, monkeypatch, script)
    called = []
    concat_calls = []
    if script_name == "012_fit_poisson_glm.py":
        monkeypatch.setattr(
            script,
            "concat_cohort_results",
            lambda patient_ids, overwrite=True: concat_calls.append(
                (list(patient_ids), overwrite)
            )
            or (tmp_path / "cohort.pkl"),
        )

    def process(patient_id, **_kwargs):
        called.append(patient_id)
        if patient_id == "111":
            raise RuntimeError("boom")
        return _ok_result()

    monkeypatch.setattr(script, SCRIPT_FUNCTIONS[script_name], process)
    monkeypatch.setattr(sys, "argv", [script_name, "--all"])
    with caplog.at_level(logging.ERROR):
        with pytest.raises(SystemExit) as exc:
            script.main()
    assert exc.value.code == 1
    assert called == ["111", "222"]
    assert "111" in capsys.readouterr().out
    assert "boom" in caplog.text
    assert "Traceback" in caplog.text
    if script_name == "012_fit_poisson_glm.py":
        assert concat_calls == []


def test_run_patients_prints_nothing_when_every_patient_succeeds(capsys):
    failed = batch.run_patients(["111", "222"], lambda _patient_id: None)
    assert failed == []
    assert capsys.readouterr().out == ""


def test_run_patients_prints_failed_ids_and_logs_traceback(capsys, caplog):
    def process(patient_id):
        if patient_id == "111":
            raise RuntimeError("boom")

    with caplog.at_level(logging.ERROR):
        failed = batch.run_patients(["111", "222"], process)
    assert failed == ["111"]
    out = capsys.readouterr().out
    assert "111" in out
    assert "222" not in out.split("Failed patient IDs: ", 1)[-1]
    assert "boom" in caplog.text
    assert "Traceback" in caplog.text


def test_run_patients_does_not_swallow_keyboard_interrupt():
    def process(_patient_id):
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        batch.run_patients(["111"], process)


def test_run_patients_does_not_swallow_system_exit():
    def process(_patient_id):
        raise SystemExit(2)

    with pytest.raises(SystemExit) as exc:
        batch.run_patients(["111"], process)
    assert exc.value.code == 2


@pytest.mark.parametrize("script_name", list(SCRIPT_FUNCTIONS))
def test_all_returns_when_nothing_fails(script_name, tmp_path, monkeypatch):
    script = _load_script(script_name)
    _two_patients(tmp_path, monkeypatch, script)
    called = []
    concat_calls = []
    if script_name == "012_fit_poisson_glm.py":
        monkeypatch.setattr(
            script,
            "concat_cohort_results",
            lambda patient_ids, overwrite=True: concat_calls.append(
                (list(patient_ids), overwrite)
            )
            or (tmp_path / "cohort.pkl"),
        )

    def process(patient_id, **_kwargs):
        called.append(patient_id)
        return _ok_result()

    monkeypatch.setattr(script, SCRIPT_FUNCTIONS[script_name], process)
    monkeypatch.setattr(sys, "argv", [script_name, "--all"])
    script.main()
    assert called == ["111", "222"]
    if script_name == "012_fit_poisson_glm.py":
        assert concat_calls == [(["111", "222"], True)]


@pytest.mark.parametrize(
    "script_name",
    [name for name in SCRIPT_FUNCTIONS if name not in {n for n, _, _ in SWALLOW}],
)
def test_patient_failure_propagates(script_name, monkeypatch):
    script = _load_script(script_name)

    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(script, SCRIPT_FUNCTIONS[script_name], boom)
    monkeypatch.setattr(sys, "argv", [script_name, "--patient", "123"])
    with pytest.raises(RuntimeError, match="boom"):
        script.main()


@pytest.mark.parametrize("script_name,inner,exc_type", SWALLOW)
def test_inner_failure_is_not_swallowed(script_name, inner, exc_type, monkeypatch):
    script = _load_script(script_name)
    monkeypatch.setattr(script, "is_thalamic_patient", lambda _patient_id: True)

    def boom(*_args, **_kwargs):
        raise exc_type("boom")

    monkeypatch.setattr(script, inner, boom)
    monkeypatch.setattr(sys, "argv", [script_name, "--patient", "123"])
    with pytest.raises(exc_type):
        script.main()


def test_run_pipeline_stops_after_a_failed_step(monkeypatch):
    script = _load_script("run_pipeline.py")
    calls = []
    envs = []

    class FakePopen:
        def __init__(self, cmd, *args, **kwargs):
            calls.append(list(cmd))
            envs.append(dict(kwargs.get("env") or {}))
            self.stdout = iter(["step 1 output\n"])
            self.returncode = 1

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def wait(self):
            return self.returncode

    monkeypatch.setattr(script.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", "--patient", "123"])
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code == 1
    assert len(calls) == 1
    assert calls[0][1] == "-u"
    assert calls[0][2].endswith("001_load_raw_data.py")
    assert envs[0]["RNS_PIPELINE_LOG_ACTIVE"] == "1"
    assert envs[0]["PYTHONUNBUFFERED"] == "1"
    assert envs[0]["PYTHONIOENCODING"] == "utf-8"


def test_run_pipeline_kills_child_on_keyboard_interrupt(monkeypatch):
    script = _load_script("run_pipeline.py")
    events = []

    def interrupting_stdout():
        yield "partial output\n"
        raise KeyboardInterrupt()

    class FakePopen:
        def __init__(self, cmd, *args, **kwargs):
            self.stdout = interrupting_stdout()
            self.returncode = None

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            events.append("exit")
            return False

        def kill(self):
            events.append("kill")

        def wait(self):
            return 0

    monkeypatch.setattr(script.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", "--patient", "123"])
    with pytest.raises(KeyboardInterrupt):
        script.main()
    assert events == ["kill", "exit"]


@pytest.fixture
def reference_three_patients(monkeypatch, tmp_path):
    columns = [csv_name for _, csv_name in REF_COLUMNS]
    rows = []
    for pid, loc in [("101", "Thalamic"), ("102", "Cortico Thalamic"), ("103", "Cortical")]:
        row = {col: "" for col in columns}
        row["Patient ID"] = pid
        row["Localization"] = loc
        rows.append(row)
    ref_csv = tmp_path / "NP_Reference.csv"
    pd.DataFrame(rows, columns=columns).to_csv(ref_csv, index=False)
    point_reference_at(monkeypatch, ref_csv)
    return tmp_path


def test_step2_all_gate_and_allow_non_thalamic(reference_three_patients, monkeypatch):
    patients_dir = reference_three_patients / "patients"
    patients_dir.mkdir()
    for name in ("101", "102", "103", "non_numeric"):
        (patients_dir / name).mkdir()
    (patients_dir / "stray_file.txt").write_text("ignore", encoding="utf-8")

    script = _load_script("002_stim_blanking.py")
    monkeypatch.setattr(script, "PATIENTS_DIR", patients_dir)
    called = []
    monkeypatch.setattr(
        script,
        "run_stim_detection_patient",
        lambda patient_id: called.append(patient_id) or pd.DataFrame(),
    )

    monkeypatch.setattr(sys, "argv", ["002_stim_blanking.py", "--all"])
    script.main()
    assert called == ["101", "102"]

    called.clear()
    monkeypatch.setattr(sys, "argv", ["002_stim_blanking.py", "--all", "--allow-non-thalamic"])
    script.main()
    assert called == ["101", "102", "103"]


def test_ll_dur_rejects_invalid_choice(monkeypatch):
    script = _load_script("003_extract_linelength.py")
    monkeypatch.setattr(sys, "argv", ["003_extract_linelength.py", "--patient", "101", "--ll-dur", "0.5"])
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code == 2
