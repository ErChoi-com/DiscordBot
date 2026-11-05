"""quality.api, the read-only entry points the MCP tools call, on temporary repos."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from quality_repo_fixture import make_repo

from quality import api
from quality.cli import main

BOM = b"\xef\xbb\xbf"
DESIGN = "[design]\nroots = ['src']\nfunction_line_limit = 5\n"


def test_check_reports_regressions_against_the_baseline_without_writing_it(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {"src/a.py": BOM + b"x = 1\n"})
    assert api.check(families="hygiene", cfg=cfg)["verdict"] == "no baseline"

    assert main(["--only", "hygiene", "--update"], root=tmp_path) == 0
    before = (tmp_path / "quality_baseline.json").read_bytes()
    (tmp_path / "src" / "b.py").write_bytes(BOM + b"y = 2\n")

    result = api.check(families="hygiene", cfg=cfg)
    assert result["verdict"] == "regressed"
    assert result["regressions"] == [{"path": "src/b.py", "rule": "QH002", "baseline": 0, "now": 1, "zero_tolerance": False}]
    assert {f["at"] for f in result["findings"]} == {"src/a.py:1", "src/b.py:1"}
    assert (tmp_path / "quality_baseline.json").read_bytes() == before, "a check never touches the baseline"

    narrowed = api.check(path="src/a.py", families="hygiene", cfg=cfg)
    assert narrowed["verdict"] == "ok" and narrowed["target"] == "src/a.py"


def test_check_rule_filter_narrows_the_list_but_not_the_verdict(tmp_path: Path) -> None:
    body = "def long():\n" + "".join(f"    x{i} = {i}\n" for i in range(8))
    cfg = make_repo(tmp_path, {"src/a.py": BOM + body.encode()}, config=DESIGN)
    result = api.check(families="hygiene,design", rule="qd", limit=1, cfg=cfg)
    assert [f["rule"] for f in result["findings"]] == ["QD002"]
    assert result["by_rule"] == {"QD002": 1} and result["counts"] == 2 and result["more_findings"] == 0


def test_check_rejects_unknown_families(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {}, git=False)
    with pytest.raises(ValueError, match="unknown families nope"):
        api.check(families="hygiene,nope", cfg=cfg)


def test_reports_cover_design_complexity_and_rules(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {
        "src/a.py": "def f(x):\n    if x:\n        return 1\n    return 2\n\ndef g():\n    return 3\n",
        "src/b.py": "import a\n",
    }, config=DESIGN + "[layers]\nroot = 'src'\n")
    folder = api.report("design", cfg=cfg)
    assert [r["file"] for r in folder["rows"]] == ["src/a.py", "src/b.py"]
    one = api.report("design", path="src/a.py", cfg=cfg)
    assert one["functions"] == 2 and one["imported_by"] == ["b"]

    hot = api.report("complexity", min_complexity=2, cfg=cfg)
    assert [(r["name"], r["complexity"]) for r in hot["rows"]] == [("f", 2)]

    rules = api.report("rules", cfg=cfg)["rules"]
    assert {"rule": "QL001", "family": "layers"}.items() <= next(r for r in rules if r["rule"] == "QL001").items()
    with pytest.raises(ValueError, match="unknown kind"):
        api.report("everything", cfg=cfg)
    for result in (folder, one, hot):
        assert json.loads(json.dumps(result)) == result, "MCP sends these as JSON"
