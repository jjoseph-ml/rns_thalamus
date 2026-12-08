import io
import logging
import os
from pathlib import Path
import subprocess
import sys

import pytest

from rns_net_reorg import config, run_log

WORKSPACE = Path(__file__).resolve().parents[2]


def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(run_log.ACTIVE_ENV_VAR, raising=False)
    monkeypatch.delenv(run_log.LOG_DIR_ENV_VAR, raising=False)


def test_tees_stdout_stderr_and_root_stream_handler_without_duplication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clean_env(monkeypatch)
    fake_out = io.StringIO()
    fake_err = io.StringIO()
    monkeypatch.setattr(sys, "stdout", fake_out)
    monkeypatch.setattr(sys, "stderr", fake_err)
    monkeypatch.setattr(sys, "argv", ["007_extract_wavelets.py", "--patient", "123"])

    root = logging.getLogger()
    orig_level = root.level
    stream_handler = logging.StreamHandler(fake_out)
    stream_handler.setFormatter(logging.Formatter("[LOG] %(message)s"))
    other_log_path = tmp_path / "patient_sidecar.log"
    file_handler = logging.FileHandler(other_log_path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("[FILE] %(message)s"))
    root.addHandler(stream_handler)
    root.addHandler(file_handler)
    root.setLevel(logging.INFO)
    try:
        with run_log.tee_run_log("scripts/007_extract_wavelets.py", log_dir=tmp_path) as log_path:
            assert log_path is not None
            assert file_handler.stream is not sys.stdout
            print("hello stdout")
            sys.stdout.writelines(["line a\n", "line b\n"])
            logging.getLogger("rns_net_reorg.test").info("logged line")
            print("hello stderr", file=sys.stderr)
            # Calling close() on the tee must not close the underlying console stream.
            sys.stdout.close()
            assert not fake_out.closed

        assert sys.stdout is fake_out
        assert sys.stderr is fake_err
        assert stream_handler.stream is fake_out
    finally:
        root.removeHandler(stream_handler)
        root.removeHandler(file_handler)
        file_handler.close()
        root.setLevel(orig_level)

    screen_out = fake_out.getvalue()
    screen_err = fake_err.getvalue()
    saved = log_path.read_text(encoding="utf-8")

    assert screen_out.count("hello stdout") == 1
    assert screen_out.count("[LOG] logged line") == 1
    assert screen_out.count("line a\n") == 1
    assert screen_out.count("line b\n") == 1
    assert screen_err.count("hello stderr") == 1
    assert f"Logging output to: {log_path}" in screen_out
    assert f"Log saved to: {log_path}" in screen_out

    assert "hello stdout" in saved
    assert "line a\nline b\n" in saved
    assert "[LOG] logged line" in saved
    assert "hello stderr" in saved
    assert "exit_code: 0" in saved
    assert "[FILE] logged line" in other_log_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("exc_cls", [RuntimeError, KeyboardInterrupt])
def test_records_uncaught_exception_and_keyboard_interrupt(
    exc_cls: type[BaseException], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clean_env(monkeypatch)
    fake_out = io.StringIO()
    fake_err = io.StringIO()
    monkeypatch.setattr(sys, "stdout", fake_out)
    monkeypatch.setattr(sys, "stderr", fake_err)
    monkeypatch.setattr(sys, "argv", ["002_stim_blanking.py", "--all"])

    captured_path: list[Path] = []
    with pytest.raises(exc_cls):
        with run_log.tee_run_log("scripts/002_stim_blanking.py", log_dir=tmp_path) as log_path:
            assert log_path is not None
            captured_path.append(log_path)
            print("before crash")
            raise exc_cls("boom")

    assert sys.stdout is fake_out
    assert sys.stderr is fake_err
    saved = captured_path[0].read_text(encoding="utf-8")
    assert "before crash" in saved
    assert "Traceback (most recent call last):" in saved
    assert f"{exc_cls.__name__}: boom" in saved
    assert f"exception: {exc_cls.__name__}" in saved
    assert f"Log saved to: {captured_path[0]}" in fake_out.getvalue()


def test_records_text_system_exit_and_preserves_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clean_env(monkeypatch)
    fake_out = io.StringIO()
    fake_err = io.StringIO()
    monkeypatch.setattr(sys, "stdout", fake_out)
    monkeypatch.setattr(sys, "stderr", fake_err)
    monkeypatch.setattr(sys, "argv", ["012_fit_poisson_glm.py", "--all"])

    captured_path: list[Path] = []
    with pytest.raises(SystemExit) as exc:
        with run_log.tee_run_log("scripts/012_fit_poisson_glm.py", log_dir=tmp_path) as log_path:
            assert log_path is not None
            captured_path.append(log_path)
            raise SystemExit("Patients directory not found at /missing")

    assert exc.value.code == "Patients directory not found at /missing"
    assert sys.stdout is fake_out
    assert sys.stderr is fake_err
    saved = captured_path[0].read_text(encoding="utf-8")
    assert "Patients directory not found at /missing" in saved
    assert "exit_code: 1" in saved


def test_records_int_system_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clean_env(monkeypatch)
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    monkeypatch.setattr(sys, "argv", ["001_load_raw_data.py", "--all"])

    captured_path: list[Path] = []
    with pytest.raises(SystemExit) as exc:
        with run_log.tee_run_log("scripts/001_load_raw_data.py", log_dir=tmp_path) as log_path:
            assert log_path is not None
            captured_path.append(log_path)
            raise SystemExit(2)

    assert exc.value.code == 2
    saved = captured_path[0].read_text(encoding="utf-8")
    assert "exit_code: 2" in saved


@pytest.mark.parametrize(
    ("argv", "env_active"),
    [
        (["001_load_raw_data.py", "--help"], None),
        (["001_load_raw_data.py", "-h"], None),
        (["001_load_raw_data.py", "--all"], "1"),
    ],
)
def test_skips_log_creation_for_help_or_active_parent(
    argv: list[str],
    env_active: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_env(monkeypatch)
    if env_active is not None:
        monkeypatch.setenv(run_log.ACTIVE_ENV_VAR, env_active)
    monkeypatch.setattr(sys, "argv", argv)

    with run_log.tee_run_log("scripts/001_load_raw_data.py", log_dir=tmp_path) as log_path:
        assert log_path is None

    assert list(tmp_path.glob("*.log")) == []


@pytest.mark.parametrize(
    ("argv", "expected_suffix"),
    [
        (["007_extract_wavelets.py", "--all"], "_007_extract_wavelets_all.log"),
        (["007_extract_wavelets.py", "--patient", "123"], "_007_extract_wavelets_123.log"),
        (["007_extract_wavelets.py", "--patient=123"], "_007_extract_wavelets_123.log"),
        (["007_extract_wavelets.py", "--patient"], "_007_extract_wavelets.log"),
        (["007_extract_wavelets.py", "--patient", "../a/b"], "_007_extract_wavelets_a_b.log"),
    ],
)
def test_filename_scope_parsing(
    argv: list[str],
    expected_suffix: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_env(monkeypatch)
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    monkeypatch.setattr(sys, "argv", argv)

    with run_log.tee_run_log("scripts/007_extract_wavelets.py", log_dir=tmp_path) as log_path:
        assert log_path is not None
        assert log_path.name.endswith(expected_suffix)


def test_same_second_runs_create_distinct_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clean_env(monkeypatch)
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    monkeypatch.setattr(sys, "argv", ["002_stim_blanking.py", "--all"])

    class FixedDatetime:
        @classmethod
        def now(cls):
            from datetime import datetime

            return datetime(2026, 11, 27, 1, 2, 3)

    monkeypatch.setattr(run_log, "datetime", FixedDatetime)

    paths: list[Path] = []
    for idx in range(3):
        with run_log.tee_run_log("scripts/002_stim_blanking.py", log_dir=tmp_path) as log_path:
            assert log_path is not None
            print(f"run {idx}")
            paths.append(log_path)

    assert len(set(paths)) == 3
    pid = os.getpid()
    assert paths[0].name == "20261127_010203_002_stim_blanking_all.log"
    assert paths[1].name == f"20261127_010203_002_stim_blanking_all_{pid}.log"
    assert paths[2].name == f"20261127_010203_002_stim_blanking_all_{pid}_2.log"
    for idx, path in enumerate(paths):
        assert f"run {idx}" in path.read_text(encoding="utf-8")


def test_defaults_to_data_root_parent_logs_and_ignores_blank_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clean_env(monkeypatch)
    monkeypatch.setenv(run_log.LOG_DIR_ENV_VAR, "   ")
    fake_data_root = tmp_path / "snapshot" / "data_ecog"
    monkeypatch.setattr(config, "DATA_ROOT", fake_data_root)
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    monkeypatch.setattr(sys, "argv", ["001_load_raw_data.py", "--all"])

    with run_log.tee_run_log("scripts/001_load_raw_data.py") as log_path:
        assert log_path is not None
        assert log_path.parent == fake_data_root.parent / "logs"
    assert log_path.is_file()


def test_subprocess_step_script_saves_log_and_prints_output(tmp_path: Path) -> None:
    data_root = tmp_path / "data_ecog"
    (data_root / "patients").mkdir(parents=True)
    log_dir = tmp_path / "logs"

    env = os.environ.copy()
    env.pop(run_log.ACTIVE_ENV_VAR, None)
    env["RNS_DATA_PATH"] = str(data_root)
    env[run_log.LOG_DIR_ENV_VAR] = str(log_dir)

    res = subprocess.run(
        [sys.executable, str(WORKSPACE / "scripts" / "001_load_raw_data.py"), "--all"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(WORKSPACE),
    )

    assert res.returncode == 0
    assert "No numeric patient subdirectories found" in res.stdout
    logs = list(log_dir.glob("*.log"))
    assert len(logs) == 1
    assert "_001_load_raw_data_all.log" in logs[0].name
    saved = logs[0].read_text(encoding="utf-8")
    assert "No numeric patient subdirectories found" in saved
    assert "exit_code: 0" in saved


def test_subprocess_run_pipeline_creates_single_combined_log(tmp_path: Path) -> None:
    # Missing patients/ makes Step 1 fail fast with exit code 1 after printing an error.
    data_root = tmp_path / "data_ecog"
    data_root.mkdir(parents=True)
    log_dir = tmp_path / "logs"

    env = os.environ.copy()
    env.pop(run_log.ACTIVE_ENV_VAR, None)
    env["RNS_DATA_PATH"] = str(data_root)
    env[run_log.LOG_DIR_ENV_VAR] = str(log_dir)

    res = subprocess.run(
        [sys.executable, str(WORKSPACE / "scripts" / "run_pipeline.py"), "--all"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(WORKSPACE),
    )

    assert res.returncode == 1
    logs = list(log_dir.glob("*.log"))
    assert len(logs) == 1
    assert "_run_pipeline_all.log" in logs[0].name
    saved = logs[0].read_text(encoding="utf-8")
    assert "001_load_raw_data.py" in saved
    assert "Patients directory not found" in saved
    assert "[Error] 001_load_raw_data.py failed with exit code 1" in saved
    assert "exit_code: 1" in saved
    assert "Patients directory not found" in res.stdout
