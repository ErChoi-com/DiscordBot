"""Mutation testing: change the code a little and see whether the tests notice.

Each mutant is one small edit to one line: `<` becomes `<=`, `and` becomes
`or`, `+` becomes `-`, a number gains one, True becomes False, `return x`
becomes `return None`, `not x` becomes `x`. The chosen tests run against it.
A failing test kills the mutant. A mutant that passes every test survived:
that line's behaviour could change and no test would say so.

Only lines that matter are mutated: by default the lines changed since HEAD,
and of those only lines the tests actually run. A changed line no test runs
is reported as untested instead, since every mutant on it would survive.

The work happens in a scratch copy of the repository (src, scripts, tests,
pyproject.toml), so the files the bot imports are never edited, even for a
moment. One test process at a time.

Advisory, not a gate: some survivors are equivalent mutants (an edit that
cannot change behaviour, like `<` to `<=` on values that are never equal),
and judging them takes reading the line.
"""
from __future__ import annotations

import ast
import shutil
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from quality.testrun import changed_lines, executable_lines, norm, run_traced

_SWAP_CMP: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.In: ast.NotIn, ast.NotIn: ast.In,
    ast.Is: ast.IsNot, ast.IsNot: ast.Is,
}
_SWAP_BIN: dict[type[ast.operator], type[ast.operator]] = {
    ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv, ast.FloorDiv: ast.Mult,
}
_SYMBOL = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
           ast.In: "in", ast.NotIn: "not in", ast.Is: "is", ast.IsNot: "is not",
           ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "//", ast.And: "and", ast.Or: "or"}
_COPY = ("src", "scripts", "tests")
_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", ".mypy_cache", "*.log")


@dataclass(frozen=True)
class Mutant:
    index: int          # position of the node in ast.walk order, stable across parses
    slot: int           # which operator of a Compare
    line: int
    change: str         # human-readable: "< -> <="


@dataclass
class Result:
    mutant: Mutant
    outcome: str        # killed | survived | timeout | error


def _skip_zones(tree: ast.AST) -> set[int]:
    """ids of nodes that are not behaviour: annotations, docstrings, f-string format specs."""
    skip: set[int] = set()

    def mark(node: ast.AST | None) -> None:
        if node is not None:
            skip.update(id(n) for n in ast.walk(node))

    for node in ast.walk(tree):
        if isinstance(node, (ast.arg, ast.AnnAssign)):
            mark(node.annotation)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            mark(node.returns)
        elif isinstance(node, ast.FormattedValue):
            mark(node.format_spec)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                mark(first)
    return skip


def mutants(source: str, lines: set[int] | None = None) -> Iterator[Mutant]:
    """Every mutant of `source`, limited to `lines` when given."""
    tree = ast.parse(source)
    skip = _skip_zones(tree)
    for index, node in enumerate(ast.walk(tree)):
        line = getattr(node, "lineno", None)
        if line is None or id(node) in skip or (lines is not None and line not in lines):
            continue
        if isinstance(node, ast.Compare):
            for slot, op in enumerate(node.ops):
                if type(op) in _SWAP_CMP:
                    yield Mutant(index, slot, line, f"{_SYMBOL[type(op)]} -> {_SYMBOL[_SWAP_CMP[type(op)]]}")
        elif isinstance(node, (ast.BinOp, ast.AugAssign)) and type(node.op) in _SWAP_BIN:
            yield Mutant(index, 0, line, f"{_SYMBOL[type(node.op)]} -> {_SYMBOL[_SWAP_BIN[type(node.op)]]}")
        elif isinstance(node, ast.BoolOp):
            other = ast.Or if isinstance(node.op, ast.And) else ast.And
            yield Mutant(index, 0, line, f"{_SYMBOL[type(node.op)]} -> {_SYMBOL[other]}")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            yield Mutant(index, 0, line, "not x -> x")
        elif isinstance(node, ast.Constant) and type(node.value) is bool:
            yield Mutant(index, 0, line, f"{node.value} -> {not node.value}")
        elif isinstance(node, ast.Constant) and type(node.value) is int:
            yield Mutant(index, 0, line, f"{node.value} -> {node.value + 1}")
        elif isinstance(node, ast.Return) and node.value is not None and not (
                isinstance(node.value, ast.Constant) and node.value.value is None):
            yield Mutant(index, 0, line, "return x -> return None")


def apply(source: str, mutant: Mutant) -> str:
    """`source` with one mutant applied, as code (comments and layout are not kept)."""
    tree = ast.parse(source)
    node = list(ast.walk(tree))[mutant.index]
    if isinstance(node, ast.Compare):
        node.ops[mutant.slot] = _SWAP_CMP[type(node.ops[mutant.slot])]()
    elif isinstance(node, (ast.BinOp, ast.AugAssign)):
        node.op = _SWAP_BIN[type(node.op)]()
    elif isinstance(node, ast.BoolOp):
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
    elif isinstance(node, ast.UnaryOp):
        replacement = node.operand
        for parent in ast.walk(tree):
            for field, value in ast.iter_fields(parent):
                if value is node:
                    setattr(parent, field, replacement)
                elif isinstance(value, list):
                    value[:] = [replacement if v is node else v for v in value]
    elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
        node.value = not node.value
    elif isinstance(node, ast.Constant) and isinstance(node.value, int):
        node.value = node.value + 1
    elif isinstance(node, ast.Return):
        node.value = ast.Constant(value=None)
    else:
        raise ValueError(f"no mutation for {type(node).__name__} at line {mutant.line}")
    return ast.unparse(ast.fix_missing_locations(tree))


@dataclass
class Report:
    target: str
    tests: list[str]
    baseline_seconds: float
    untested: list[int]          # changed executable lines no test runs
    results: list[Result]
    capped: int                  # mutants left out by max_mutants

    def survivors(self) -> list[Result]:
        return [r for r in self.results if r.outcome == "survived"]

    def score(self) -> float | None:
        judged = [r for r in self.results if r.outcome in ("killed", "survived", "timeout")]
        return None if not judged else sum(r.outcome != "survived" for r in judged) / len(judged)


class BaselineFailed(RuntimeError):
    """The chosen tests do not pass on the unmutated copy; nothing can be judged."""


def _scratch_copy(root: Path, into: Path) -> None:
    for name in _COPY:
        if (root / name).is_dir():
            shutil.copytree(root / name, into / name, ignore=_IGNORE)
    for name in ("pyproject.toml", "pytest.ini", "conftest.py", "setup.cfg"):
        if (root / name).is_file():
            shutil.copy2(root / name, into / name)


def run(root: Path, target: Path, tests: list[Path], *, all_lines: bool = False,
        max_mutants: int = 200, progress=None, only_lines: set[int] | None = None) -> Report:
    """Mutate `target` (changed lines unless all_lines) and run `tests` against each mutant.

    `only_lines` narrows that further, e.g. to re-check last run's survivors.
    """
    root, target = root.resolve(), target.resolve()
    rel = target.relative_to(root)
    source = target.read_text(encoding="utf-8")
    lines = None if all_lines else changed_lines(root, target)
    code = executable_lines(source, str(target))
    wanted = code if lines is None else (code & lines)
    if only_lines is not None:
        wanted &= only_lines

    with tempfile.TemporaryDirectory(prefix="quality-mutate-") as scratch:
        work = Path(scratch)
        _scratch_copy(root, work)
        copy = work / rel
        copied_tests = [work / t.resolve().relative_to(root) for t in tests]

        base = run_traced(work, copied_tests, trace=[copy])
        if not base.passed:
            raise BaselineFailed(base.output[-3000:])
        ran = base.lines.get(norm(copy), set())
        untested = sorted(wanted - ran)
        chosen = [m for m in mutants(source, wanted & ran)]
        capped = max(0, len(chosen) - max_mutants)
        chosen = chosen[:max_mutants]

        timeout = base.seconds * 3 + 10
        results: list[Result] = []
        try:
            for i, mutant in enumerate(chosen, 1):
                copy.write_text(apply(source, mutant), encoding="utf-8")
                got = run_traced(work, copied_tests, timeout=timeout, stop_first=True)
                if got.timed_out:
                    outcome = "timeout"
                elif got.passed:
                    outcome = "survived"
                elif got.returncode in (1,):
                    outcome = "killed"
                else:
                    outcome = "error"      # collection error, interrupted: the mutant broke import
                results.append(Result(mutant, outcome))
                if progress:
                    progress(i, len(chosen), mutant, outcome)
        finally:
            copy.write_text(source, encoding="utf-8")

    return Report(rel.as_posix(), [t.resolve().relative_to(root).as_posix() for t in tests],
                  base.seconds, untested, results, capped)


def render(report: Report, source_lines: list[str]) -> str:
    """Compact text: score, then each survivor and untested range with its source line."""
    out = [f"{report.target}: {len(report.results)} mutants against {len(report.tests)} test file(s), "
           f"baseline {report.baseline_seconds:.1f}s"]
    score = report.score()
    counts = {k: sum(r.outcome == k for r in report.results) for k in ("killed", "survived", "timeout", "error")}
    out.append("  " + ", ".join(f"{v} {k}" for k, v in counts.items() if v)
               + (f"; score {score:.0%}" if score is not None else "")
               + (f"; {report.capped} more left out (max_mutants)" if report.capped else ""))
    for r in report.survivors():
        text = source_lines[r.mutant.line - 1].strip() if r.mutant.line <= len(source_lines) else ""
        out.append(f"  survived  {report.target}:{r.mutant.line}  {r.mutant.change:<24} {text[:90]}")
    if report.untested:
        out.append(f"  untested  {len(report.untested)} changed line(s) no chosen test runs: "
                   + ranges(report.untested))
    return "\n".join(out)


def ranges(lines: list[int]) -> str:
    """[3, 4, 5, 9] -> "3-5, 9"."""
    if not lines:
        return ""
    spans: list[str] = []
    start = prev = lines[0]
    for n in lines[1:]:
        if n == prev + 1:
            prev = n
            continue
        spans.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = n
    spans.append(str(start) if start == prev else f"{start}-{prev}")
    return ", ".join(spans)
