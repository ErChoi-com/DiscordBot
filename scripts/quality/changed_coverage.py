"""Changed-line coverage: which lines changed since HEAD did no test run?

A line that changed and that no test executes is the cheapest strong signal
there is: whatever it does, nothing checks it. Unlike a whole-file coverage
percentage, it says nothing about old code and cannot be raised by testing
something else.

Runs the chosen tests once in place (reading code, writing nothing), traced
by quality.linecov. Advisory, like the mutation report: a line can be fine
untested (a log message, a defensive branch) and that takes reading it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from quality.mutation import ranges
from quality.testrun import changed_lines, executable_lines, norm, run_traced


@dataclass
class FileCoverage:
    target: str
    changed: int            # changed lines that hold code
    untested: list[int]


@dataclass
class Report:
    tests: list[str]
    passed: bool
    seconds: float
    files: list[FileCoverage]
    output: str


def run(root: Path, targets: list[Path], tests: list[Path], all_lines: bool = False) -> Report:
    root = root.resolve()
    targets = [t.resolve() for t in targets]
    got = run_traced(root, tests, trace=targets)
    files = []
    for target in targets:
        code = executable_lines(target.read_text(encoding="utf-8"), str(target))
        lines = None if all_lines else changed_lines(root, target)
        wanted = code if lines is None else code & lines
        ran = got.lines.get(norm(target), set())
        files.append(FileCoverage(target.relative_to(root).as_posix(), len(wanted), sorted(wanted - ran)))
    return Report([t.resolve().relative_to(root).as_posix() for t in tests], got.passed, got.seconds,
                  files, got.output)


def render(report: Report) -> str:
    out = [f"changed-line coverage from {len(report.tests)} test file(s), {report.seconds:.1f}s"
           + ("" if report.passed else "  (SOME TESTS FAILED: coverage is of a failing run)")]
    for f in report.files:
        if not f.changed:
            out.append(f"  {f.target}: no changed code")
            continue
        covered = f.changed - len(f.untested)
        line = f"  {f.target}: {covered}/{f.changed} changed lines run"
        if f.untested:
            line += f"; not run: {ranges(f.untested)}"
        out.append(line)
    return "\n".join(out)
