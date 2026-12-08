"""Default tee-to-file logging for pipeline CLI scripts."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import itertools
import logging
import os
from pathlib import Path
import re
import sys
import time
import traceback
from typing import Any, Iterator, Optional, Sequence, TextIO, Union

from rns_net_reorg import config

ACTIVE_ENV_VAR = "RNS_PIPELINE_LOG_ACTIVE"
LOG_DIR_ENV_VAR = "RNS_LOG_DIR"
_UNSAFE_SCOPE_RE = re.compile(r"[^A-Za-z0-9_-]+")


class _TeeStream:
    """Mirror text writes to both the original console stream and a log file."""

    def __init__(self, orig: TextIO, log_file: TextIO) -> None:
        self._orig = orig
        self._log = log_file

    def write(self, data: str) -> int:
        written = self._orig.write(data)
        self._orig.flush()
        self._log.write(data)
        self._log.flush()
        return written

    def writelines(self, lines: Sequence[str]) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        self._orig.flush()
        self._log.flush()

    def close(self) -> None:
        # Never let callers close the underlying console stream through the tee.
        self.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


def _should_skip(argv: Sequence[str]) -> bool:
    if os.environ.get(ACTIVE_ENV_VAR) == "1":
        return True
    args = argv[1:]
    return "-h" in args or "--help" in args


def _extract_scope(argv: Sequence[str]) -> Optional[str]:
    args = list(argv[1:])
    if "--all" in args:
        return "all"
    raw_patient: Optional[str] = None
    for i, arg in enumerate(args):
        if arg == "--patient":
            if i + 1 < len(args):
                raw_patient = args[i + 1]
            break
        if arg.startswith("--patient="):
            raw_patient = arg.split("=", 1)[1]
            break
    if raw_patient is None:
        return None
    cleaned = _UNSAFE_SCOPE_RE.sub("_", raw_patient).strip("_")
    return cleaned or None


def _resolve_log_dir(log_dir: Optional[Union[str, Path]]) -> Path:
    if log_dir is not None:
        return Path(log_dir)
    env_dir = os.environ.get(LOG_DIR_ENV_VAR, "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(config.DATA_ROOT).parent / "logs"


def _open_unique_log(
    log_dir: Path,
    stem: str,
    scope: Optional[str],
    timestamp: str,
) -> tuple[Path, TextIO]:
    log_dir.mkdir(parents=True, exist_ok=True)
    base = f"{timestamp}_{stem}_{scope}" if scope else f"{timestamp}_{stem}"
    pid = os.getpid()
    names = itertools.chain(
        (f"{base}.log", f"{base}_{pid}.log"),
        (f"{base}_{pid}_{n}.log" for n in itertools.count(2)),
    )
    for name in names:
        path = log_dir / name
        try:
            handle = open(path, "x", encoding="utf-8")
            return path, handle
        except FileExistsError:
            continue
    raise RuntimeError("Unreachable")


@contextmanager
def tee_run_log(
    script_path: Union[str, Path],
    log_dir: Optional[Union[str, Path]] = None,
) -> Iterator[Optional[Path]]:
    """Tee stdout, stderr, and root StreamHandlers to a timestamped log file."""
    if _should_skip(sys.argv):
        yield None
        return

    now = datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    stem = Path(script_path).stem
    scope = _extract_scope(sys.argv)
    target_dir = _resolve_log_dir(log_dir)
    log_path, log_fp = _open_unique_log(target_dir, stem, scope, timestamp)

    orig_stdout = sys.stdout
    orig_stderr = sys.stderr

    log_fp.write(
        f"started: {now.isoformat(timespec='seconds')}\n"
        f"python: {sys.executable}\n"
        f"argv: {' '.join(sys.argv)}\n"
        f"log: {log_path}\n"
        f"{'-' * 60}\n"
    )
    log_fp.flush()

    orig_stdout.write(f"Logging output to: {log_path}\n")
    orig_stdout.flush()

    stdout_tee = _TeeStream(orig_stdout, log_fp)
    stderr_tee = _TeeStream(orig_stderr, log_fp)

    redirected: list[tuple[logging.StreamHandler, Any]] = []
    for handler in logging.getLogger().handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(
            handler, logging.FileHandler
        ):
            if handler.stream is orig_stdout:
                handler.setStream(stdout_tee)
                redirected.append((handler, orig_stdout))
            elif handler.stream is orig_stderr:
                handler.setStream(stderr_tee)
                redirected.append((handler, orig_stderr))

    sys.stdout = stdout_tee  # type: ignore[assignment]
    sys.stderr = stderr_tee  # type: ignore[assignment]

    restored = False

    def _restore() -> None:
        nonlocal restored
        if restored:
            return
        restored = True
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        for handler, orig_stream in redirected:
            handler.setStream(orig_stream)

    start_mono = time.monotonic()
    try:
        yield log_path
    except SystemExit as exc:
        elapsed = time.monotonic() - start_mono
        code = exc.code
        if code is None:
            exit_code = 0
        elif isinstance(code, int):
            exit_code = int(code)
        else:
            log_fp.write(f"{code}\n")
            exit_code = 1
        log_fp.write(
            f"{'-' * 60}\n"
            f"finished: {datetime.now().isoformat(timespec='seconds')}\n"
            f"exit_code: {exit_code}\n"
            f"elapsed_sec: {elapsed:.2f}\n"
        )
        log_fp.flush()
        _restore()
        orig_stdout.write(f"Log saved to: {log_path}\n")
        orig_stdout.flush()
        raise
    except BaseException as exc:
        elapsed = time.monotonic() - start_mono
        _restore()
        log_fp.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
        log_fp.write(
            f"{'-' * 60}\n"
            f"finished: {datetime.now().isoformat(timespec='seconds')}\n"
            f"exception: {type(exc).__name__}\n"
            f"elapsed_sec: {elapsed:.2f}\n"
        )
        log_fp.flush()
        orig_stdout.write(f"Log saved to: {log_path}\n")
        orig_stdout.flush()
        raise
    else:
        elapsed = time.monotonic() - start_mono
        log_fp.write(
            f"{'-' * 60}\n"
            f"finished: {datetime.now().isoformat(timespec='seconds')}\n"
            f"exit_code: 0\n"
            f"elapsed_sec: {elapsed:.2f}\n"
        )
        log_fp.flush()
        _restore()
        orig_stdout.write(f"Log saved to: {log_path}\n")
        orig_stdout.flush()
    finally:
        _restore()
        log_fp.close()
