"""The test-running checks (`code_quality.py coverage` / `mutate`), run for real
against a tiny git repository: real pytest subprocesses, real tracing, real
mutants. Nothing is stubbed between the CLI and the result."""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import changed_coverage, mutation, testcli  # noqa: E402
from quality.testrun import changed_lines, executable_lines, select_tests  # noqa: E402

LIMITS = textwrap.dedent('''\
    """Two rules, one tested at its boundary and one not tested at all."""


    def is_adult(age: int) -> bool:
        return age >= 18


    def discount(price: int, member: bool) -> int:
        if member and price > 100:
            return price - 10
        return price
    ''')

LIMITS_TEST = textwrap.dedent('''\
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

    from limits import is_adult


    def test_the_boundary():
        assert is_adult(18) and not is_adult(17)
    ''')


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", *args],
                   cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "limits.py").write_text(LIMITS, encoding="utf-8")
    (tmp_path / "tests" / "test_limits.py").write_text(LIMITS_TEST, encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[tool.pytest.ini_options]\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "start")
    return tmp_path


# ── the shared pieces ────────────────────────────────────────────────────────

def test_executable_lines_are_the_code_not_the_annotations_or_blank_lines():
    lines = executable_lines(LIMITS)
    assert {1, 4, 5, 8, 9, 10, 11} <= lines
    assert not lines & {2, 3, 6, 7}


def test_changed_lines_are_what_the_working_tree_changed(repo: Path):
    target = repo / "src" / "limits.py"
    assert changed_lines(repo, target) == set()
    target.write_text(LIMITS.replace("price - 10", "price - 15") + "\n\ndef extra():\n    return 1\n", encoding="utf-8")
    assert changed_lines(repo, target) == {10, 12, 13, 14, 15}


def test_a_file_git_does_not_know_is_all_new(repo: Path):
    new = repo / "src" / "fresh.py"
    new.write_text("x = 1\n", encoding="utf-8")
    assert changed_lines(repo, new) is None


def test_tests_are_chosen_by_what_they_import(repo: Path):
    (repo / "tests" / "test_other.py").write_text("def test_x():\n    assert True\n", encoding="utf-8")
    assert select_tests(repo, repo / "src" / "limits.py") == [repo / "tests" / "test_limits.py"]


def test_with_no_importer_tests_are_chosen_by_the_names_they_call(repo: Path):
    # Loaded by path, so no import line names the module; the call to is_adult still ties it.
    (repo / "tests" / "test_limits.py").write_text(
        LIMITS_TEST.replace("from limits import is_adult", "is_adult = __import__('limits').is_adult"),
        encoding="utf-8")
    (repo / "tests" / "test_other.py").write_text("def test_x():\n    assert True\n", encoding="utf-8")
    assert select_tests(repo, repo / "src" / "limits.py") == [repo / "tests" / "test_limits.py"]


# ── mutants ──────────────────────────────────────────────────────────────────

def test_every_operator_has_a_mutant_and_docstrings_and_annotations_have_none():
    changes = sorted(m.change for m in mutation.mutants(LIMITS))
    assert changes == sorted([
        ">= -> >",                      # age >= 18
        "18 -> 19",
        "return x -> return None",      # return age >= 18
        "and -> or",
        "> -> >=", "100 -> 101",
        "return x -> return None", "- -> +", "10 -> 11",   # return price - 10
        "return x -> return None",      # return price
    ])


def test_applying_a_mutant_changes_exactly_that_operator():
    boundary = next(m for m in mutation.mutants(LIMITS) if m.change == ">= -> >")
    mutated = mutation.apply(LIMITS, boundary)
    assert "age > 18" in mutated and "age >= 18" not in mutated
    assert "price > 100" in mutated            # the other comparison untouched


# ── end to end ───────────────────────────────────────────────────────────────

def test_mutation_kills_what_the_tests_check_and_reports_what_they_do_not(repo: Path):
    report = mutation.run(repo, repo / "src" / "limits.py", [repo / "tests" / "test_limits.py"], all_lines=True)

    by_change = {(r.mutant.line, r.mutant.change): r.outcome for r in report.results}
    assert by_change[(5, ">= -> >")] == "killed", "the boundary test must catch the boundary moving"
    assert by_change[(5, "18 -> 19")] == "killed"
    # discount() is never called, so its lines are untested and not mutated at all.
    assert report.untested == [9, 10, 11]
    assert all(r.mutant.line == 5 for r in report.results)
    assert (repo / "src" / "limits.py").read_text(encoding="utf-8") == LIMITS, "the original was edited"


def test_a_survivor_is_a_change_no_test_notices(repo: Path):
    (repo / "tests" / "test_limits.py").write_text(
        LIMITS_TEST.replace("assert is_adult(18) and not is_adult(17)", "assert is_adult(40) and not is_adult(3)"),
        encoding="utf-8")
    report = mutation.run(repo, repo / "src" / "limits.py", [repo / "tests" / "test_limits.py"], all_lines=True)
    survived = {(r.mutant.line, r.mutant.change) for r in report.survivors()}
    assert survived == {(5, ">= -> >"), (5, "18 -> 19")}, "far-from-the-edge tests miss both boundary mutants"
    assert "survived  src/limits.py:5" in mutation.render(report, LIMITS.splitlines())


def test_changed_lines_limit_the_mutants(repo: Path):
    target = repo / "src" / "limits.py"
    target.write_text(LIMITS.replace("price - 10", "price - 15"), encoding="utf-8")
    report = mutation.run(repo, target, [repo / "tests" / "test_limits.py"])
    assert report.results == [] and report.untested == [10]


def test_lines_narrow_a_run_to_the_survivors_being_rechecked(repo: Path):
    report = mutation.run(repo, repo / "src" / "limits.py", [repo / "tests" / "test_limits.py"],
                          all_lines=True, only_lines={5, 10})
    assert {r.mutant.line for r in report.results} == {5} and report.untested == [10]
    assert testcli._line_set("5, 9-11,") == {5, 9, 10, 11}
    with pytest.raises(SystemExit):
        testcli.main(["mutate", "src/limits.py", "--lines", "five"], root=repo)


def test_a_failing_baseline_is_refused_rather_than_judged(repo: Path):
    (repo / "tests" / "test_limits.py").write_text(LIMITS_TEST.replace("not is_adult(17)", "is_adult(17)"),
                                                   encoding="utf-8")
    with pytest.raises(mutation.BaselineFailed):
        mutation.run(repo, repo / "src" / "limits.py", [repo / "tests" / "test_limits.py"], all_lines=True)


def test_changed_line_coverage_names_the_changed_lines_no_test_ran(repo: Path):
    target = repo / "src" / "limits.py"
    target.write_text(LIMITS.replace("age >= 18", "age >= 18 and age < 200").replace("price - 10", "price - 15"),
                      encoding="utf-8")
    report = changed_coverage.run(repo, [target], [repo / "tests" / "test_limits.py"])
    assert report.passed
    assert [(f.target, f.changed, f.untested) for f in report.files] == [("src/limits.py", 2, [10])]
    assert "1/2 changed lines run; not run: 10" in changed_coverage.render(report)


def test_the_command_line_runs_both(repo: Path, capsys):
    target = repo / "src" / "limits.py"
    target.write_text(LIMITS.replace("price - 10", "price - 15"), encoding="utf-8")
    assert testcli.main(["coverage"], root=repo) == 0           # finds the changed file and its test
    assert "src/limits.py: 0/1 changed lines run; not run: 10" in capsys.readouterr().out
    assert testcli.main(["mutate", "src/limits.py", "--all-lines"], root=repo) == 0
    out = capsys.readouterr().out
    assert "score 100%" in out and "untested  3 changed line(s)" in out
