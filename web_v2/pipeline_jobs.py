"""One-at-a-time pipeline job runner wrapping the existing step CLI scripts."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from web_v2.config import Config

PATIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
STATE_FILENAME = "current.json"
LOG_FILENAME = "current.log"
MAX_INITIAL_LOG_BYTES = 512 * 1024


class PipelineJobError(Exception):
    """Invalid pipeline job request."""


class JobBusyError(PipelineJobError):
    """A pipeline job is already running."""


class JobIdleError(PipelineJobError):
    """Cancel requested when no job is running."""


@dataclass(frozen=True)
class StepSpec:
    id: str
    label: str
    script: str
    supports_overwrite: bool
    needs: str
    in_table: bool = True
    cohort_only: bool = False


STEPS: tuple[StepSpec, ...] = (
    StepSpec("all", "Run all steps (1–7)", "run_pipeline.py", True, "catalog.csv + raw .dat", False),
    StepSpec("1", "Load catalog", "001_load_raw_data.py", False, "catalog.csv + raw .dat"),
    StepSpec("2", "Stim detection", "002_stim_blanking.py", False, "raw .dat"),
    StepSpec("3a", "Line-length", "003_extract_linelength.py", True, "raw .dat + Step 2"),
    StepSpec("3b", "NPSpikeDetect", "004_extract_npspkdetect.py", True, "raw .dat"),
    StepSpec("3c", "LL spikes", "005_extract_ll_spikes.py", True, "Step 3a LineLength"),
    StepSpec("3d", "Pre-trigger aggregate", "006_aggregate_pretrigger_features.py", True, "Steps 3a–3c"),
    StepSpec("4", "Wavelets", "007_extract_wavelets.py", True, "raw .dat + Step 2"),
    StepSpec("5ab", "Per-clip PLV", "008_extract_plv.py", True, "Step 4 wavelets; 3c for despiked"),
    StepSpec("5c", "Aggregate PLV", "009_aggregate_plv.py", True, "Step 5a/5b per-clip PLV"),
    StepSpec("5d", "Daily features", "010_resample_daily_features.py", True, "Steps 3d + 5c"),
    StepSpec("6", "NTF", "011_factorize_ntf.py", True, "Step 5c PLV.Pre_Trigger"),
    StepSpec("7", "Poisson GLM", "012_fit_poisson_glm.py", True, "Step 6 NTF_Optimal + 3d LL_FEAT + hourly counts"),
    StepSpec(
        "8",
        "Prediction-horizon GLM",
        "013_fit_prediction_horizon.py",
        True,
        "Step 5c PLV + 3d LL_FEAT + NP_Reference (cohort)",
        False,
        True,
    ),
)

STEP_BY_ID = {step.id: step for step in STEPS}
_ALLOWED_SCRIPTS = frozenset(step.script for step in STEPS)

_lock = threading.Lock()
_proc: Optional[subprocess.Popen] = None
_log_file = None
_runs_dir_override: Optional[Path] = None
_cancel_requested = False


def python_info() -> Dict[str, str]:
    """Return the interpreter that will run pipeline scripts."""
    return {
        "python": sys.executable,
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV") or "",
    }


def list_table_steps() -> List[Dict[str, Any]]:
    """Step rows shown on the pipeline page (excludes the Run-all action)."""
    return [
        {
            "id": step.id,
            "label": step.label,
            "script": step.script,
            "supports_overwrite": step.supports_overwrite,
            "needs": step.needs,
        }
        for step in STEPS
        if step.in_table
    ]


def get_runs_dir() -> Path:
    if _runs_dir_override is not None:
        return _runs_dir_override
    if sys.platform == "win32":
        # Runtime state must not inherit OneDrive workspace replacement restrictions.
        return Path(os.environ["LOCALAPPDATA"]) / Config.REPO_ROOT.name / "pipeline_runs"
    return Config.get_data_root() / ".pipeline_runs"


def reset_for_tests(runs_dir: Optional[Path] = None) -> None:
    """Clear in-memory job state. Tests only."""
    global _proc, _log_file, _runs_dir_override, _cancel_requested
    with _lock:
        _close_log_file()
        if _proc is not None:
            try:
                _proc.poll()
            except Exception:
                pass
        _proc = None
        _cancel_requested = False
        _runs_dir_override = Path(runs_dir) if runs_dir is not None else None


def validate_patient_id(patient_id: str) -> str:
    cleaned = (patient_id or "").strip()
    if not PATIENT_ID_RE.fullmatch(cleaned):
        raise PipelineJobError("Invalid patient id")
    return cleaned


def start_job(
    step_id: str,
    patient_id: str = "",
    overwrite: bool = False,
    allow_non_thalamic: bool = False,
) -> Dict[str, Any]:
    """Start one allowlisted step script (per-patient, or cohort --all)."""
    global _proc, _log_file, _cancel_requested
    spec = STEP_BY_ID.get(step_id)
    if spec is None:
        raise PipelineJobError(f"Unknown step: {step_id}")
    if spec.cohort_only:
        patient_id = ""
    else:
        patient_id = validate_patient_id(patient_id)

    argv = _build_argv(spec, patient_id, overwrite=overwrite, allow_non_thalamic=allow_non_thalamic)
    runs_dir = get_runs_dir()
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = runs_dir / LOG_FILENAME
    state_path = runs_dir / STATE_FILENAME
    started_at = datetime.now(timezone.utc).isoformat()

    with _lock:
        if _proc is not None and _proc.poll() is None:
            raise JobBusyError("A pipeline job is already running")
        current = _refresh_locked()
        if current is not None and current.get("status") == "running":
            raise JobBusyError("A pipeline job is already running")

        _close_log_file()
        _log_file = open(log_path, "wb")
        header = (
            f"python: {sys.executable}\n"
            f"argv: {' '.join(argv)}\n"
            f"started: {started_at}\n"
            f"{'-' * 60}\n"
        )
        _log_file.write(header.encode("utf-8"))
        _log_file.flush()

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        popen_kwargs: Dict[str, Any] = {
            "stdout": _log_file,
            "stderr": subprocess.STDOUT,
            "cwd": str(Config.REPO_ROOT),
            "env": env,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        _cancel_requested = False
        try:
            _proc = subprocess.Popen(argv, **popen_kwargs)
        except OSError as exc:
            _close_log_file()
            raise PipelineJobError(f"Could not launch pipeline job: {exc}") from exc
        state = {
            "status": "running",
            "pid": _proc.pid,
            "patient_id": patient_id,
            "step_id": spec.id,
            "label": spec.label,
            "script": spec.script,
            "argv": argv,
            "python": sys.executable,
            "conda_env": os.environ.get("CONDA_DEFAULT_ENV") or "",
            "started_at": started_at,
            "finished_at": None,
            "exit_code": None,
            "overwrite": bool(overwrite),
            "allow_non_thalamic": bool(allow_non_thalamic),
        }
        try:
            _write_json(state_path, state)
        except OSError as exc:
            _kill_process_tree(_proc.pid)
            _proc.wait(timeout=5)
            _proc = None
            _close_log_file()
            raise PipelineJobError(
                f"Could not save pipeline job state; launched job stopped: {exc}"
            ) from exc
        return dict(state)


def job_status() -> Dict[str, Any]:
    """Return idle/running/finished job metadata plus interpreter info."""
    info = python_info()
    with _lock:
        state = _refresh_locked()
    if state is None:
        return {"status": "idle", "job": None, **info}
    return {"status": state.get("status") or "idle", "job": state, **info}


def job_logs(since: int = 0) -> Dict[str, Any]:
    """Return a log-file slice starting at byte offset `since`."""
    status = job_status()
    log_path = get_runs_dir() / LOG_FILENAME
    if not log_path.is_file():
        return {"text": "", "next": 0, "truncated": False, **status}

    size = log_path.stat().st_size
    start = max(0, int(since))
    truncated = False
    if start == 0 and size > MAX_INITIAL_LOG_BYTES:
        start = size - MAX_INITIAL_LOG_BYTES
        truncated = True
    if start > size:
        start = size

    with open(log_path, "rb") as handle:
        handle.seek(start)
        chunk = handle.read()
    text = chunk.decode("utf-8", errors="replace")
    if truncated:
        text = "[log truncated to last 512 KiB]\n" + text
    return {"text": text, "next": size, "truncated": truncated, **status}


def cancel_job() -> Dict[str, Any]:
    """Kill the running job's process tree."""
    global _cancel_requested
    with _lock:
        state = _refresh_locked()
        if state is None or state.get("status") != "running":
            raise JobIdleError("No pipeline job is running")
        pid = int(state["pid"])
        _cancel_requested = True

    _kill_process_tree(pid)

    with _lock:
        exit_code = None
        if _proc is not None:
            try:
                _proc.wait(timeout=5)
            except Exception:
                pass
            exit_code = _proc.poll()
        _finalize_locked(exit_code=exit_code, cancelled=True)
    return job_status()


def inspect_outputs(patient_id: str) -> List[Dict[str, Any]]:
    """Lightweight presence badges for canonical step artifacts."""
    patient_id = validate_patient_id(patient_id)
    root = Config.get_patients_dir() / patient_id
    reorg = root / "rns_net_reorg"
    ll_dir = reorg / "linelength"
    np_dir = reorg / "npspkdetect"
    conn_dir = reorg / "connectivity"
    glm_dir = reorg / "glm"
    ntf_dir = reorg / "ntf"

    catalog = root / "metadata" / "catalog.csv"
    stim = reorg / "stim_detect" / f"Summary.Stim_Detect.{patient_id}.pkl"
    stim_meta = reorg / "stim_detect" / f"Stim_Detect.Meta.{patient_id}.json"
    ll_feat = ll_dir / f"LL_FEAT.Pre_Trigger.{patient_id}.npz"
    np_feat = np_dir / f"NPSPKDETECT_FEAT.Pre_Trigger.{patient_id}.npz"
    plv_patient = conn_dir / f"PLV.Pre_Trigger.{patient_id}.npz"
    ntf_optimal = ntf_dir / f"NTF_Optimal.{patient_id}.pkl"
    daily_files = [
        glm_dir / f"Daily_LL_Features.{patient_id}.pkl",
        glm_dir / f"Daily_PLV_Features.{patient_id}.pkl",
        glm_dir / f"Daily_PLVDespiked_Features.{patient_id}.pkl",
        glm_dir / f"Daily_PLV_Full_Features.{patient_id}.pkl",
        glm_dir / f"Daily_PLVDespiked_Full_Features.{patient_id}.pkl",
    ]

    return [
        _badge_file("1", catalog.is_file(), present_text="catalog", missing_text="missing"),
        _badge_file("2", stim.is_file() and stim_meta.is_file()),
        _badge_count("3a", _count_glob(ll_dir, f"LineLength.{patient_id}.*.npz")),
        _badge_count("3b", _count_glob(np_dir, f"NPSpkDetect.{patient_id}.*.npz")),
        _badge_count("3c", _count_glob(ll_dir, f"SpikeTimes.{patient_id}.*.npz")),
        _badge_pair("3d", ll_feat.is_file(), np_feat.is_file()),
        _badge_count("4", _count_glob(reorg / "wavelets", f"Wavelet.{patient_id}.*.npz")),
        _badge_count("5ab", _count_glob(conn_dir, f"PLV.Pre_Trigger.{patient_id}.*.npz")),
        _badge_file("5c", plv_patient.is_file()),
        _badge_count("5d", sum(1 for path in daily_files if path.is_file()), expected=len(daily_files)),
        _badge_file("6", ntf_optimal.is_file()),
        _badge_file("7", (glm_dir / f"Poisson_Therapy_GLM.{patient_id}.pkl").is_file()),
    ]


def _build_argv(spec: StepSpec, patient_id: str, overwrite: bool, allow_non_thalamic: bool) -> List[str]:
    scripts_dir = (Config.REPO_ROOT / "scripts").resolve()
    script_path = (scripts_dir / spec.script).resolve()
    if script_path.name not in _ALLOWED_SCRIPTS or script_path.parent != scripts_dir:
        raise PipelineJobError("Refusing to run a non-allowlisted script")
    argv = [sys.executable, "-u", str(script_path)]
    if spec.cohort_only:
        argv.append("--all")
    else:
        argv.extend(["--patient", patient_id])
    if overwrite and spec.supports_overwrite:
        argv.append("--overwrite")
    if allow_non_thalamic:
        argv.append("--allow-non-thalamic")
    return argv


def _count_glob(directory: Path, pattern: str) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for path in directory.glob(pattern) if path.is_file())


def _badge_file(step_id: str, present: bool, present_text: str = "present", missing_text: str = "missing") -> Dict[str, Any]:
    return {
        "id": step_id,
        "present": present,
        "badge": present_text if present else missing_text,
        "kind": "success" if present else "warning",
    }


def _badge_count(step_id: str, count: int, expected: Optional[int] = None) -> Dict[str, Any]:
    if expected is not None:
        if count <= 0:
            badge, kind, present = "missing", "warning", False
        elif count >= expected:
            badge, kind, present = f"{count}/{expected}", "success", True
        else:
            badge, kind, present = f"{count}/{expected}", "warning", False
        return {"id": step_id, "present": present, "badge": badge, "kind": kind, "count": count}

    if count <= 0:
        return {"id": step_id, "present": False, "badge": "missing", "kind": "warning", "count": 0}
    return {"id": step_id, "present": True, "badge": f"{count} clips", "kind": "success", "count": count}


def _badge_pair(step_id: str, first: bool, second: bool) -> Dict[str, Any]:
    if first and second:
        return {"id": step_id, "present": True, "badge": "present", "kind": "success"}
    if first or second:
        return {"id": step_id, "present": False, "badge": "partial", "kind": "warning"}
    return {"id": step_id, "present": False, "badge": "missing", "kind": "warning"}


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(process_query_limited_information, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _kill_process_tree(pid: int) -> None:
    if pid <= 0:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            text=True,
            check=False,
        )
        return
    try:
        os.killpg(pid, 15)
    except OSError:
        try:
            os.kill(pid, 15)
        except OSError:
            pass


def _close_log_file() -> None:
    global _log_file
    if _log_file is not None:
        try:
            _log_file.close()
        except Exception:
            pass
        _log_file = None


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_state() -> Optional[Dict[str, Any]]:
    path = get_runs_dir() / STATE_FILENAME
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def _refresh_locked() -> Optional[Dict[str, Any]]:
    global _proc
    state = _load_state()
    if state is None:
        return None
    if state.get("status") != "running":
        return state

    exit_code = None
    finished = False
    if _proc is not None:
        exit_code = _proc.poll()
        finished = exit_code is not None
    else:
        pid = int(state.get("pid") or 0)
        finished = not _pid_alive(pid)
        exit_code = None

    if finished:
        return _finalize_locked(exit_code=exit_code, cancelled=_cancel_requested)
    return state


def _finalize_locked(exit_code: Optional[int], cancelled: bool = False) -> Dict[str, Any]:
    global _proc, _cancel_requested
    state = _load_state() or {}
    if cancelled:
        status = "cancelled"
    elif exit_code == 0:
        status = "succeeded"
    else:
        status = "failed"
    state.update(
        {
            "status": status,
            "exit_code": exit_code,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    _close_log_file()
    _proc = None
    _cancel_requested = False
    runs_dir = get_runs_dir()
    runs_dir.mkdir(parents=True, exist_ok=True)
    _write_json(runs_dir / STATE_FILENAME, state)
    return state
