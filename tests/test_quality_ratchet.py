"""The baseline ratchet and the command line of scripts/quality, end to end on temporary repos."""
from __future__ import annotations

import json
from pathlib import Path

from quality_repo_fixture import make_repo

from quality.cli import main
from quality.config import load_config
from quality.ratchet import compare, scope, tally, updated_counts
from quality.rules import Finding, rule_matches
from quality.runner import normalise_targets

BOM = b"\xef\xbb\xbf"


def test_rule_matches_prefixes_without_swallowing_other_codes() -> None:
    assert rule_matches("F401", "F") and rule_matches("E999", "E9") and rule_matches("QH001", "QH001")
    assert not rule_matches("BLE001", "B"), "B is flake8-bugbear, not BLE"
    assert not rule_matches("PLW0603", "PLE")
    assert rule_matches("B006", "B")


def test_tally_sums_weights_per_file_and_rule() -> None:
    counts = tally([
        Finding("QD001", "a.py", 1, "", weight=3),
        Finding("F401", "a.py", 2, ""),
        Finding("F401", "a.py", 9, ""),
        Finding("F401", "b.py", 1, ""),
    ])
    assert counts == {"a.py": {"F401": 2, "QD001": 3}, "b.py": {"F401": 1}}


def test_compare_and_update_respect_scope_and_zero_tolerance(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {}, config='zero_tolerance = ["F"]\n', git=False)
    baseline = {"a.py": {"BLE001": 2, "F401": 1}, "b.py": {"QH006": 4}, "vendor/x.py": {"BLE001": 7}}
    current = {"a.py": {"BLE001": 3, "F401": 2}, "b.py": {"QH006": 1}}
    in_scope = scope(["lint"], ["a.py", "b.py"])

    regressions, improvements = compare(baseline, current, in_scope)
    assert regressions == [("a.py", "BLE001", 2, 3), ("a.py", "F401", 1, 2)]
    assert improvements == [], "QH006 is hygiene, which this lint-only run did not look at"

    counts, refused = updated_counts(baseline, current, in_scope, cfg, allow_increase=False)
    assert refused == [("a.py", "BLE001", 2, 3), ("a.py", "F401", 1, 2)]
    assert counts["a.py"] == {"BLE001": 2, "F401": 1}, "a refused increase keeps the old ceiling"
    assert counts["b.py"] == {"QH006": 4} and counts["vendor/x.py"] == {"BLE001": 7}, "out of scope: kept as recorded"

    counts, refused = updated_counts(baseline, current, in_scope, cfg, allow_increase=True)
    assert refused == [("a.py", "F401", 1, 2)], "zero tolerance cannot be raised even when asked"
    assert counts["a.py"] == {"BLE001": 3, "F401": 1}


def test_update_drops_entries_that_reached_zero(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {}, git=False)
    counts, refused = updated_counts({"a.py": {"F401": 2}}, {}, scope(["lint"], []), cfg, allow_increase=False)
    assert (counts, refused) == ({}, [])


def test_targets_are_relative_to_where_they_were_typed(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {"src/a/b.py": ""}, git=False)
    assert normalise_targets(cfg, ["b.py", "."], cwd=tmp_path / "src" / "a") == ["src/a/b.py", "src/a"]
    assert normalise_targets(cfg, [str(tmp_path / "src")]) == ["src"]
    assert normalise_targets(cfg, ["."], cwd=tmp_path) == []


def test_config_reads_nested_tables_and_strips_trailing_slashes(tmp_path: Path) -> None:
    make_repo(tmp_path, {}, config=(
        'baseline = "q/b.json"\npython_roots = ["src/", "tools"]\n'
        '[layers]\nroot = "pkg/"\norder = [["top"], ["low", "peer"]]\n'
        '[design]\nfunction_line_limit = 80\n'
        '[dead_code]\nignore_names = ["on_*"]\n'
    ), git=False)
    cfg = load_config(tmp_path)
    assert cfg.baseline == tmp_path / "q" / "b.json"
    assert cfg.python_roots == ("src", "tools") and cfg.layer_root == "pkg"
    assert cfg.layer_rank() == {"top": 0, "low": 1, "peer": 1}
    assert cfg.function_line_limit == 80 and cfg.dead_code_ignore_names == ("on_*",)
    assert cfg.module_line_soft_limit == 1500, "unset keys keep their defaults"


def test_cli_records_blocks_and_tightens(tmp_path: Path, capsys) -> None:
    make_repo(tmp_path, {"src/a.py": BOM + b"x = 1\n", "src/b.py": BOM + b"y = 2\n"})
    only = ["--only", "hygiene"]

    assert main([*only], root=tmp_path) == 2, "no baseline yet"
    assert main([*only, "--update"], root=tmp_path) == 0
    recorded = json.loads((tmp_path / "quality_baseline.json").read_text(encoding="utf-8"))
    assert recorded["counts"] == {"src/a.py": {"QH002": 1}, "src/b.py": {"QH002": 1}}
    assert main(only, root=tmp_path) == 0

    (tmp_path / "src" / "c.py").write_bytes(BOM + b"z = 3\n")
    capsys.readouterr()
    assert main(only, root=tmp_path) == 1
    assert "src/c.py QH002: 0 -> 1" in capsys.readouterr().out
    assert main([*only, "--update"], root=tmp_path) == 1, "--update will not record a new finding"
    assert main([*only, "--update", "--allow-increase"], root=tmp_path) == 0
    (tmp_path / "src" / "c.py").write_bytes(b"z = 3\n")

    (tmp_path / "src" / "a.py").write_bytes(b"x = 1\n")
    assert main(only, root=tmp_path) == 0, "fewer findings never fail"
    assert main([*only, "--update"], root=tmp_path) == 0
    recorded = json.loads((tmp_path / "quality_baseline.json").read_text(encoding="utf-8"))
    assert recorded["counts"] == {"src/b.py": {"QH002": 1}}


def test_cli_path_filter_keeps_other_entries(tmp_path: Path) -> None:
    make_repo(tmp_path, {"src/a.py": BOM + b"x = 1\n", "lib/b.py": BOM + b"y = 2\n"})
    assert main(["--only", "hygiene", "--update"], root=tmp_path) == 0
    (tmp_path / "src" / "a.py").write_bytes(b"x = 1\n")
    assert main(["--only", "hygiene", "--update", "src"], root=tmp_path) == 0
    recorded = json.loads((tmp_path / "quality_baseline.json").read_text(encoding="utf-8"))
    assert recorded["counts"] == {"lib/b.py": {"QH002": 1}}, "a run over src/ cannot speak for lib/"


def test_cli_lists_every_own_rule(capsys) -> None:
    assert main(["--list-rules"]) == 0
    out = capsys.readouterr().out
    assert "QH001" in out and "QI004" in out and "QV005" in out
