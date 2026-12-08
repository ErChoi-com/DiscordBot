"""The language-agnostic core: text mutants, LCOV, and any test command."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import agnostic as G  # noqa: E402
from quality import properties as P  # noqa: E402


def _changes(source, lines=None):
    return [(m.line, m.change) for m in G.text_mutants(source, lines)]


def test_operators_words_and_numbers_are_swapped_outside_strings_and_comments():
    src = 'if (a <= b && x === "a<b") { // c < d\n  n = n + 1; ok = true; /* a || b */ y = a-1;\n}'
    assert _changes(src) == [(1, "<= -> <"), (1, "&& -> ||"), (1, "=== -> !=="),
                             (2, "+ -> -"), (2, "1 -> 2"), (2, "true -> false"), (2, "- -> +"), (2, "1 -> 2")]


def test_longer_operators_are_left_whole():
    for src in ("i++;", "i--;", "a += 1;", "f = (x) => x;", "s = a << 2;", "t = a >> 2;", "a -= b;", "p->q;"):
        assert not [c for c in _changes(src) if not c[1][0].isdigit()], src


def test_a_block_comment_spans_lines_and_only_the_chosen_lines_are_mutated():
    src = "/* a < b\n   c && d */ x = y > 1;\nz = 2;"
    assert _changes(src) == [(2, "> -> >="), (2, "1 -> 2"), (3, "2 -> 3")]
    assert _changes(src, {3}) == [(3, "2 -> 3")]


def test_each_mutant_changes_exactly_its_own_token():
    def sources(rng):
        tokens = ["a", "<", "<=", "===", "&&", "||", "+", "-", "1", "true", '"<"', "x"]
        return " ".join(rng.choice(tokens) for _ in range(rng.randint(1, 12)))

    def holds(src, mutants):
        for m in mutants:
            out = G.apply_text(src, m)
            assert out[:m.col] == src[:m.col] and out[m.col:].startswith(m.new), m
            assert out[m.col + len(m.new):] == src[m.col + len(m.old):], m
    P.postcondition(lambda s: G.text_mutants(s), sources, holds)


def test_lcov_reads_instrumented_and_run_lines(tmp_path):
    (tmp_path / "lib").mkdir()
    (tmp_path / "cov.info").write_text(
        "TN:\nSF:lib/a.js\nDA:1,3\nDA:2,0\nDA:5,1\nend_of_record\n"
        f"SF:{tmp_path / 'lib' / 'b.js'}\nDA:7,0\nend_of_record\n", encoding="utf-8")
    table = G.lcov_lines(tmp_path / "cov.info", tmp_path)
    assert table == {"lib/a.js": ({1, 2, 5}, {1, 5}), "lib/b.js": ({7}, set())}


@pytest.fixture
def node_project(tmp_path):
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    (tmp_path / "package.json").write_text("{}", encoding="utf-8")
    (tmp_path / "lib.js").write_text(
        "exports.clamp = (x) => (x < 0 ? 0 : x);\n"
        "exports.never = (x) => {\n  return x + 1;\n};\n", encoding="utf-8")
    (tmp_path / "lib.test.js").write_text(
        'const t = require("node:test"); const a = require("node:assert");\n'
        't("clamp", () => { a.equal(require("./lib").clamp(-2), 0); a.equal(require("./lib").clamp(3), 3); });\n',
        encoding="utf-8")
    return tmp_path


def test_a_tested_line_kills_its_mutants_and_an_untested_one_lets_them_through(node_project):
    report = G.mutate_any(node_project, node_project / "lib.js", "node --test lib.test.js", all_lines=True)
    by_line = {}
    for m, outcome in report.results:
        by_line.setdefault(m.line, set()).add(outcome)
    assert "killed" in by_line[1] and by_line[3] == {"survived"}
    assert (node_project / "lib.js").read_text(encoding="utf-8").startswith("exports.clamp = (x) => (x < 0")


def test_a_command_that_already_fails_judges_nothing(node_project):
    with pytest.raises(G.CommandFailed):
        G.mutate_any(node_project, node_project / "lib.js", "node -e process.exit(3)", all_lines=True)


def test_coverage_any_names_the_lines_no_test_ran(node_project):
    cmd = ("node --test --experimental-test-coverage --test-reporter=lcov "
           "--test-reporter-destination=lcov.info lib.test.js")
    got = G.coverage_any(node_project, [node_project / "lib.js"], cmd, Path("lcov.info"), all_lines=True)
    assert got["passed"] and got["files"][0]["in_lcov"]
    assert got["files"][0]["not_run"] == [3]           # the body; the assignment runs at load
