"""Targeted mutation runs (cosmic-ray) against a scratch copy of the working tree.

Example:
    python tools/mutation.py --module rns_net_reorg/connectivity/plv.py \
        --function masked_fractions --tests rns_net_reorg/tests/test_plv.py

The repo is never mutated: the source is copied to a scratch directory, and
results (config, session DB, report JSON) are kept under results/mutation/.
Survivors are triage candidates, not verdicts; equivalent mutants need review.
Requires the dev dependencies in requirements-mutation.txt in the same
interpreter that runs the project tests.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT / "results" / "mutation"
# Only what the tests need. .env, data directories, web_v2 and .git stay out of the scratch tree.
SNAPSHOT_ITEMS = ("rns_net_reorg", "conftest.py", "support_reference.py")
EXIT_USAGE, EXIT_INFRA = 2, 3


class MutationToolError(Exception):
    """Bad target or invalid input (exit 2)."""


class InfraError(MutationToolError):
    """Baseline, cosmic-ray init, or exec failed (exit 3)."""


def validate_module(module: str, project: Path = PROJECT) -> Path:
    """Return the module path if it is a .py file inside the project, else raise."""
    path = (project / module).resolve()
    if not path.is_relative_to(project.resolve()):
        raise MutationToolError(f"module is outside the project: {module}")
    if path.suffix != ".py" or not path.is_file():
        raise MutationToolError(f"module is not an existing .py file: {module}")
    return path


def module_definitions(path: Path) -> list[str]:
    """Names of top-level functions and classes in a module."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]


def check_function(path: Path, function: str | None) -> None:
    if function is not None and function not in module_definitions(path):
        raise MutationToolError(f"function {function!r} is not defined at top level in {path.name}")


def mutant_matches(module_path: str, definition_name, module: str, function: str | None) -> bool:
    """Predicate for keeping a mutant: same module file, and the function when one is named."""
    if Path(module_path).as_posix() != Path(module).as_posix():
        return False
    return function is None or definition_name == function


def build_test_command(python: str, tests: list[str]) -> str:
    """POSIX-quoted command string for cosmic-ray, which splits it with shlex.

    Paths are converted to forward slashes so Windows backslashes are not treated as escapes.
    """
    parts = [Path(python).as_posix(), "-m", "pytest", *tests, "-x", "-q", "-p", "no:cacheprovider"]
    return " ".join(shlex.quote(part) for part in parts)


def cr_config_text(module: str, timeout: float, test_command: str) -> str:
    # json.dumps yields a valid TOML basic string for these values.
    return (
        "[cosmic-ray]\n"
        f"module-path = {json.dumps(Path(module).as_posix())}\n"
        f"timeout = {float(timeout)}\n"
        "excluded-modules = []\n"
        f"test-command = {json.dumps(test_command)}\n\n"
        "[cosmic-ray.distributor]\n"
        'name = "local"\n'
    )


_SUMMARY = re.compile(r"(\d+) (passed|failed|error|errors|skipped)")


def parse_pytest_summary(output: str, returncode: int) -> dict[str, int]:
    """Baseline must pass with at least one test collected and no errors."""
    counts = {kind: 0 for kind in ("passed", "failed", "error", "errors", "skipped")}
    for number, kind in _SUMMARY.findall(output):
        counts[kind] += int(number)
    if returncode != 0 or counts["failed"] or counts["error"] or counts["errors"]:
        raise InfraError(f"baseline tests are not green (exit {returncode}); fix them before mutating")
    if counts["passed"] == 0:
        raise InfraError("baseline collected no passing tests; check the --tests selectors")
    return counts


def snapshot(dest: Path) -> None:
    ignore = shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc")
    for item in SNAPSHOT_ITEMS:
        src = PROJECT / item
        if src.is_dir():
            shutil.copytree(src, dest / item, ignore=ignore)
        else:
            shutil.copy2(src, dest / item)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cr(python: str, *args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([python, "-m", "cosmic_ray.cli", *args], cwd=cwd, capture_output=True, text=True)


def filter_session(session: Path, module: str, function: str | None) -> int:
    """Keep only the mutants for the target through the public WorkDB API. Returns the count."""
    from cosmic_ray.work_db import WorkDB, use_db

    with use_db(str(session), WorkDB.Mode.open) as db:
        keep = [w for w in db.work_items if all(mutant_matches(m.module_path, m.definition_name, module, function) for m in w.mutations)]
        db.clear()
        db.add_work_items(keep)
    return len(keep)


def classify(result) -> str:
    if result.worker_outcome.value != "normal":
        return "worker_problem"
    return {"killed": "killed", "survived": "survived", "incompetent": "incompetent"}[result.test_outcome.value]


def collect_report(session: Path) -> dict:
    from cosmic_ray.work_db import WorkDB, use_db

    survivors, counts = [], Counter()
    with use_db(str(session), WorkDB.Mode.open) as db:
        items = {w.job_id: w for w in db.work_items}
        for job_id, result in db.results:
            kind = classify(result)
            counts[kind] += 1
            if kind == "survived":
                spec = items[job_id].mutations[0]
                survivors.append({
                    "module": Path(spec.module_path).as_posix(),
                    "definition": spec.definition_name,
                    "line": spec.start_pos[0],
                    "column": spec.start_pos[1],
                    "operator": spec.operator_name,
                    "diff": result.diff,
                })
    return {"counts": dict(counts), "survivors": survivors, "unrun": len(items) - sum(counts.values())}


def run(module: str, function: str | None, tests: list[str], timeout: float, python: str) -> tuple[Path, dict]:
    source = validate_module(module)
    check_function(source, function)
    for test in tests:
        if not (PROJECT / test).exists():
            raise MutationToolError(f"test path does not exist: {test}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    label = f"{Path(module).stem}{'-' + function if function else ''}"
    out_dir = RESULTS_ROOT / f"{stamp}_{label}"
    out_dir.mkdir(parents=True)
    scratch = Path(tempfile.mkdtemp(prefix="mutation_"))
    try:
        snapshot(scratch)
        scratch_module = scratch / module
        test_command = build_test_command(python, tests)

        baseline = subprocess.run([python, "-m", "pytest", *tests, "-q", "-p", "no:cacheprovider"],
                                  cwd=scratch, capture_output=True, text=True)
        (out_dir / "baseline.log").write_text(baseline.stdout + baseline.stderr, encoding="utf-8")
        baseline_counts = parse_pytest_summary(baseline.stdout + baseline.stderr, baseline.returncode)

        config = scratch / "cr.toml"
        config.write_text(cr_config_text(module, timeout, test_command), encoding="utf-8")
        session = scratch / "session.sqlite"
        proc = _cr(python, "init", "cr.toml", "session.sqlite", cwd=scratch)
        if proc.returncode != 0:
            raise InfraError(f"cosmic-ray init failed: {proc.stderr.strip()}")
        mutants = filter_session(session, module, function)
        if mutants == 0:
            raise MutationToolError(f"no mutants matched module={module} function={function}")

        proc = _cr(python, "exec", "cr.toml", "session.sqlite", cwd=scratch)
        (out_dir / "exec.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            raise InfraError(f"cosmic-ray exec failed (exit {proc.returncode}); see exec.log")

        report = collect_report(session)
        report.update({
            "module": module,
            "function": function,
            "tests": tests,
            "test_command": test_command,
            "timeout": timeout,
            "python": python,
            "python_version": sys.version.split()[0],
            "module_sha256": sha256(scratch_module),
            "module_sha256_project": sha256(PROJECT / module),
            "baseline_counts": baseline_counts,
            "mutants": mutants,
        })
        shutil.copy2(config, out_dir / "cr.toml")
        shutil.copy2(session, out_dir / "session.sqlite")
        (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return out_dir, report
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def list_mutants(module: str, function: str | None, python: str) -> dict[str, int]:
    source = validate_module(module)
    check_function(source, function)
    scratch = Path(tempfile.mkdtemp(prefix="mutation_list_"))
    try:
        snapshot(scratch)
        config = scratch / "cr.toml"
        config.write_text(cr_config_text(module, 1.0, "true"), encoding="utf-8")
        proc = _cr(python, "init", "cr.toml", "session.sqlite", cwd=scratch)
        if proc.returncode != 0:
            raise InfraError(f"cosmic-ray init failed: {proc.stderr.strip()}")
        from cosmic_ray.work_db import WorkDB, use_db
        with use_db(str(scratch / "session.sqlite"), WorkDB.Mode.open) as db:
            counts = Counter(w.mutations[0].definition_name for w in db.work_items
                             if mutant_matches(w.mutations[0].module_path, w.mutations[0].definition_name, module, function))
        return dict(counts)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--module", required=True, help="project-relative .py path")
    parser.add_argument("--function", help="top-level function or class name; omit for the whole module")
    parser.add_argument("--tests", action="append", required=False, default=[],
                        help="project-relative test file or directory (repeatable)")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds per mutant test run")
    parser.add_argument("--list", action="store_true", help="show mutant counts per definition; run nothing")
    args = parser.parse_args(argv)
    python = sys.executable
    try:
        if args.list:
            for name, count in sorted(list_mutants(args.module, args.function, python).items(), key=lambda kv: str(kv[0])):
                print(f"{count:5d}  {name}")
            return 0
        if not args.tests:
            raise MutationToolError("--tests is required for a mutation run")
        out_dir, report = run(args.module, args.function, args.tests, args.timeout, python)
    except InfraError as exc:
        print(f"infrastructure error: {exc}", file=sys.stderr)
        return EXIT_INFRA
    except MutationToolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    print(f"results: {out_dir}")
    print(f"mutants: {report['mutants']}  counts: {report['counts']}  unrun: {report['unrun']}")
    for s in report["survivors"]:
        print(f"SURVIVED {s['module']}:{s['line']}:{s['column']} {s['definition']} {s['operator']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
