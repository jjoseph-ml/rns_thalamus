import shlex
import tomllib
from pathlib import Path

import pytest

from tools import mutation as mt


def test_validate_module_rejects_outside_project_and_non_python(tmp_path):
    # bug: the runner accepts paths outside the project, so it could mutate or copy unrelated files
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pkg" / "notes.txt").write_text("x", encoding="utf-8")
    assert mt.validate_module("pkg/mod.py", project=tmp_path) == (tmp_path / "pkg" / "mod.py").resolve()
    with pytest.raises(mt.MutationToolError, match="outside the project"):
        mt.validate_module("../elsewhere.py", project=tmp_path)
    with pytest.raises(mt.MutationToolError, match="existing .py file"):
        mt.validate_module("pkg/notes.txt", project=tmp_path)
    with pytest.raises(mt.MutationToolError, match="existing .py file"):
        mt.validate_module("pkg/missing.py", project=tmp_path)


def test_unknown_function_is_rejected_not_silently_zero(tmp_path):
    # bug: a misspelled --function matches zero mutants and reports a clean run
    src = tmp_path / "mod.py"
    src.write_text("def alpha():\n    return 1\n\nclass Beta:\n    pass\n", encoding="utf-8")
    assert mt.module_definitions(src) == ["alpha", "Beta"]
    mt.check_function(src, "alpha")
    mt.check_function(src, "Beta")
    with pytest.raises(mt.MutationToolError, match="'alph' is not defined"):
        mt.check_function(src, "alph")


def test_mutant_filter_matches_windows_paths_and_only_the_target_function():
    # bug: cosmic-ray stores Windows backslash paths, so the filter drops every mutant and runs nothing
    assert mt.mutant_matches(r"rns_net_reorg\connectivity\plv.py", "masked_fractions",
                             "rns_net_reorg/connectivity/plv.py", "masked_fractions")
    assert not mt.mutant_matches(r"rns_net_reorg\connectivity\plv.py", "subset_epoch",
                                 "rns_net_reorg/connectivity/plv.py", "masked_fractions")
    assert not mt.mutant_matches(r"rns_net_reorg\preproc\wavelet.py", "masked_fractions",
                                 "rns_net_reorg/connectivity/plv.py", "masked_fractions")
    assert mt.mutant_matches(r"rns_net_reorg\connectivity\plv.py", None,
                             "rns_net_reorg/connectivity/plv.py", None)


def test_test_command_survives_shlex_split_with_spaces_and_no_backslashes():
    # bug: cosmic-ray splits the command with shlex (POSIX); backslashes or unquoted spaces break the test run
    python = r"C:\Program Files\Python\python.exe"
    tests = ["rns_net_reorg/tests/test_plv.py", "my tests/test x.py"]
    command = mt.build_test_command(python, tests)
    assert "\\" not in command
    assert shlex.split(command) == [
        "C:/Program Files/Python/python.exe", "-m", "pytest", *tests, "-x", "-q", "-p", "no:cacheprovider",
    ]


def test_generated_config_is_valid_toml_with_exact_test_command():
    # bug: quotes inside the test command corrupt the generated cosmic-ray config
    command = mt.build_test_command("py.exe", ['tests/with "quotes".py'])
    config = tomllib.loads(mt.cr_config_text("rns_net_reorg/connectivity/plv.py", 90, command))
    assert config["cosmic-ray"]["test-command"] == command
    assert config["cosmic-ray"]["module-path"] == "rns_net_reorg/connectivity/plv.py"
    assert config["cosmic-ray"]["timeout"] == 90.0


def test_baseline_must_be_green_and_non_empty():
    # bug: a failing or empty baseline still produces a "survived"/"killed" report, making results meaningless
    counts = mt.parse_pytest_summary("....\n113 passed, 6 skipped in 6.2s\n", returncode=0)
    assert counts["passed"] == 113 and counts["skipped"] == 6
    with pytest.raises(mt.InfraError, match="not green"):
        mt.parse_pytest_summary("1 failed, 113 passed in 2s", returncode=1)
    with pytest.raises(mt.InfraError, match="not green"):
        mt.parse_pytest_summary("1 error in 0.5s", returncode=2)
    with pytest.raises(mt.InfraError, match="no passing tests"):
        mt.parse_pytest_summary("no tests ran in 0.01s", returncode=0)
