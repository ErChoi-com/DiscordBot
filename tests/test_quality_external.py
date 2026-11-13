"""ruff and vulture through scripts/quality, and what a run does when a tool cannot run.

The tool tests run the real tools from requirements-dev.txt and are skipped
when they are not installed for this interpreter.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from quality_repo_fixture import make_repo, rules_of

from quality import external
from quality.external import ToolError, run_module
from quality.runner import collect

needs = {name: pytest.mark.skipif(importlib.util.find_spec(name) is None, reason=f"{name} is not installed")
         for name in ("ruff", "vulture", "mypy")}


@needs["mypy"]
def test_mypy_checks_only_its_configured_files_whatever_the_run_is_narrowed_to(tmp_path: Path) -> None:
    # The whole-repo run checks [tool.mypy] files and the baseline counts
    # only those. A run narrowed to tests/ once handed tests/ to mypy, and
    # every error there read as a regression against a baseline of nothing.
    bad = 'def f() -> int:\n    return "x"\n'
    cfg = make_repo(tmp_path, {"src/app.py": bad, "tests/test_app.py": bad},
                    config='\n[tool.mypy]\nfiles = ["src"]\n')
    assert cfg.type_roots == ("src",)

    whole = collect(cfg, ["types"]).findings
    assert rules_of(whole) == [("QT001", "src/app.py", 2)]
    assert collect(cfg, ["types"], ["tests"]).findings == []
    assert rules_of(collect(cfg, ["types"], ["src/app.py"]).findings) == [("QT001", "src/app.py", 2)]


_SPREAD = '''\
import subprocess
def opts() -> dict[str, object]:
    return {}
def run(cmd: list[str], flag: dict[str, int]) -> None:
    subprocess.run(cmd, check=False, **opts())
    subprocess.run(cmd, check=flag)
    subprocess.run(
        cmd,
        **opts(),
    )
'''


def test_mypy_output_keeps_defects_and_drops_what_is_not_one(tmp_path: Path) -> None:
    from quality.sources import SourceCache
    cfg = make_repo(tmp_path, {"src/m.py": _SPREAD})
    union = 'Item "{0}" of "A | B | C" has no attribute "send"  [union-attr]'
    out = "\n".join([
        f"src/m.py:5: error: {union.format('B')}",
        f"src/m.py:5: error: {union.format('C')}",  # same defect, next union member
        'src/m.py:5: error: No overload variant of "run" matches argument types "list[str]", "bool", '
        '"dict[str, object]"  [call-overload]',  # the ** spread of a dict[str, object]
        'src/m.py:6: error: No overload variant of "run" matches argument types "list[str]", '
        '"dict[str, int]"  [call-overload]',  # no spread: a real mismatch
        'src/m.py:9: error: Argument 2 to "run" has incompatible type "**dict[str, object]"; expected "bool"  '
        '[arg-type]',  # reported on the spread's own line, not the call's first
        'src/m.py:3: error: Need type annotation for "x"  [var-annotated]',
        'src/m.py:2: error: Incompatible return value type (got "int", expected "str")  [return-value]',
        "src/m.py:2: note: see https://mypy.readthedocs.io",
    ])
    kept = [(f.line, f.message) for f in external.mypy_findings(out, cfg, SourceCache(cfg.root))]
    assert kept == [(5, union.format("B")),
                    (6, kept[1][1]),
                    (2, 'Incompatible return value type (got "int", expected "str")  [return-value]')]
    assert "dict[str, int]" in kept[1][1]


def test_the_ignored_mypy_codes_are_a_project_setting(tmp_path: Path) -> None:
    from quality.sources import SourceCache
    cfg = make_repo(tmp_path, {"src/m.py": _SPREAD}, config='[types]\nignore_codes = []\n')
    out = 'src/m.py:3: error: Need type annotation for "x"  [var-annotated]'
    assert [f.line for f in external.mypy_findings(out, cfg, SourceCache(cfg.root))] == [3]
    extra = make_repo(tmp_path / "extra", {"src/m.py": _SPREAD}, config='[types]\nextra_ignore_codes = ["misc"]\n')
    assert extra.type_ignore_codes == ("var-annotated", "misc")


def test_type_targets_keep_the_configured_roots_under_a_wider_target() -> None:
    assert external.type_targets((), ("src",)) == []
    assert external.type_targets(("src/a.py", "tests"), ("src",)) == ["src/a.py"]
    assert external.type_targets(("tests",), ("src",)) is None
    assert external.type_targets(("scripts",), ("src", "scripts/lib")) == ["scripts/lib"]


def test_a_missing_tool_is_an_error_not_a_clean_result(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="not installed"):
        run_module("no_such_checker_module_xyz", ["--version"], tmp_path, 30)


def test_a_family_whose_tool_fails_is_skipped_and_reports_nothing(tmp_path: Path, monkeypatch) -> None:
    cfg = make_repo(tmp_path, {"src/a.py": b"\xef\xbb\xbfimport os\n"})

    def broken(*_args, **_kwargs):
        raise ToolError("ruff timed out after 120s")

    monkeypatch.setattr(external, "run_module", broken)
    result = collect(cfg, ["hygiene", "lint"])
    assert result.ran == ["hygiene"] and result.skipped == {"lint": "ruff timed out after 120s"}
    assert {f.rule for f in result.findings} == {"QH002"}


@needs["ruff"]
def test_ruff_findings_carry_repo_relative_paths(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {
        "src/a.py": "import os\n\n\ndef f():\n    return undefined_name\n",
        "src/ok.py": "x = 1\n",
    })
    result = collect(cfg, ["lint"])
    assert ("F401", "src/a.py", 1) in rules_of(result.findings)
    assert ("F821", "src/a.py", 5) in rules_of(result.findings)
    assert not any(f.path == "src/ok.py" for f in result.findings)
    assert result.tools["ruff"][0].isdigit()


@needs["vulture"]
def test_vulture_reports_dead_code_but_not_registered_entry_points(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {
        "src/mod.py": (
            "def used():\n    return 1\n\n"
            "def unused():\n    return used()\n\n"               # 4
            "@bot.command()\ndef registered():\n    return 2\n\n"
            "class Handler:\n    def on_message(self):\n        return 3\n\n"
            "def after_return():\n    return 1\n    print('never')\n"   # 17 is unreachable
        ),
        "tests/test_mod.py": "from mod import Handler\n\ndef test_handler():\n    assert Handler()\n",
    }, config=(
        "[dead_code]\nroots = ['src']\nmin_confidence = 60\n"
        "ignore_decorators = ['@*.command']\nignore_names = ['on_*']\n"
    ))
    found = rules_of(collect(cfg, ["dead"]).findings)
    assert ("QV001", "src/mod.py", 4) in found
    assert ("QV005", "src/mod.py", 17) in found
    assert not any(line in (8, 12) for _rule, _path, line in found), "framework entry points are not dead"
    assert not any(rule == "QV002" for rule, _path, _line in found), "a class tests use is not dead"


@needs["vulture"]
def test_a_path_filter_still_lets_vulture_see_every_caller(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {
        "src/lib.py": "def helper():\n    return 1\n\ndef orphan():\n    return 2\n",
        "src/main.py": "from lib import helper\nprint(helper())\n",
    }, config="[dead_code]\nroots = ['src']\n")
    found = rules_of(collect(cfg, ["dead"], targets=["src/lib.py"]).findings)
    assert found == [("QV001", "src/lib.py", 4)]


@needs["vulture"]
def test_vulture_reads_only_files_git_knows_about(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {
        ".gitignore": "src/local_*.py\n",
        "src/lib.py": "def helper():\n    return 1\n",
        "src/local_scratch.py": "from lib import helper\nprint(helper())\n",
    }, config="[dead_code]\nroots = ['src']\n")
    found = rules_of(collect(cfg, ["dead"]).findings)
    assert found == [("QV001", "src/lib.py", 1)], "an ignored local script does not keep code alive"
