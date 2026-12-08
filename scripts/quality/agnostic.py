"""The language-agnostic core of `coverage` and `mutate`, for code that is not Python.

    python scripts/code_quality.py mutate-any FILE --cmd "node --test tests/" [--root DIR]
                                              [--lines 10-40] [--all-lines] [--max-mutants N]
    python scripts/code_quality.py coverage-any FILE... --cmd "node --test --experimental-test-coverage
                                              --test-reporter=lcov --test-reporter-destination=lcov.info tests/"
                                              --lcov lcov.info [--root DIR] [--all-lines]

What every language shares, kept here once:
  - changed lines come from git (quality.testrun.changed_lines), whatever the file;
  - a test run is any shell command, judged by its exit code;
  - coverage is read from LCOV, which nearly every language's tool writes
    (node --test, c8, nyc, jest, gcov/lcov, cargo-llvm-cov, coverage.py);
  - a mutant is a token swapped in the text (< for <=, && for ||, true for
    false, a number plus one), outside strings and comments.

The Python commands (`coverage`, `mutate`) are the Python adapter over the
same ideas: they trace with sys.monitoring and mutate the AST, which is more
precise than text. Use those for Python; these for everything else.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from quality.testrun import changed_lines

# (pattern, replacement), tried in order at each position; the first that
# matches there wins, so longer operators come before their prefixes.
_SWAPS: list[tuple[str, str]] = [
    ("===", "!=="), ("!==", "==="), ("==", "!="), ("!=", "=="),
    ("<=", "<"), (">=", ">"), ("&&", "||"), ("||", "&&"),
    ("<", "<="), (">", ">="),
    ("+", "-"), ("-", "+"),
]
_WORDS = {"true": "false", "false": "true", "True": "False", "False": "True", "null": "undefined"}
_SKIP_AFTER = {"+": "+=", "-": "-=>"}       # leave ++, +=, --, -=, -> and => alone
_TOKEN = re.compile(r"[A-Za-z_$][\w$]*|\d+(?:\.\d+)?|\S")


@dataclass(frozen=True)
class TextMutant:
    line: int
    col: int
    old: str
    new: str

    @property
    def change(self) -> str:
        return f"{self.old} -> {self.new}"


def _code_spans(source: str) -> list[list[tuple[int, int]]]:
    """Per line, the (start, end) columns that are code: not inside a string,
    a template literal, a // or # comment, or a /* */ block."""
    spans: list[list[tuple[int, int]]] = []
    in_block = False
    for text in source.split("\n"):
        line_spans: list[tuple[int, int]] = []
        i, start, quote = 0, 0, ""
        while i < len(text):
            ch, two = text[i], text[i:i + 2]
            if in_block:
                if two == "*/":
                    in_block, i, start = False, i + 2, i + 2
                    continue
            elif quote:
                if ch == "\\":
                    i += 2
                    continue
                if ch == quote:
                    quote, start = "", i + 1
            elif two == "/*":
                line_spans.append((start, i))
                in_block = True
                i += 2
                continue
            elif two == "//" or ch == "#":
                line_spans.append((start, i))
                start = len(text)
                break
            elif ch in "\"'`":
                line_spans.append((start, i))
                quote = ch
            i += 1
        if not in_block and not quote:
            line_spans.append((start, len(text)))
        spans.append([(a, b) for a, b in line_spans if b > a])
    return spans


def _operator_at(text: str, pos: int, end: int) -> tuple[str, str] | None:
    """The swap for the operator starting at `pos`, or None for one that is
    part of a longer operator (++, +=, =>, <<) or no operator at all."""
    before = text[pos - 1:pos] if pos else ""
    for old, new in _SWAPS:
        if not text.startswith(old, pos) or pos + len(old) > end:
            continue
        after = text[pos + len(old):pos + len(old) + 1]
        if old in _SKIP_AFTER and (after in _SKIP_AFTER[old] or before == old):
            return None
        if old in ("<", ">") and (after in "=<>" and after or before in ("<", ">", "=", "-")):
            return None
        return old, new
    return None


def text_mutants(source: str, lines: set[int] | None = None) -> list[TextMutant]:
    """Every token swap on the given lines (1-based; None: all), in reading order."""
    found: list[TextMutant] = []
    rows = source.split("\n")
    for number, spans in enumerate(_code_spans(source), 1):
        if lines is not None and number not in lines:
            continue
        text = rows[number - 1]
        for a, b in spans:
            pos = a
            while pos < b:
                m = _TOKEN.match(text, pos)
                if m is None:
                    pos += 1
                    continue
                tok = m.group()
                if tok in _WORDS:
                    found.append(TextMutant(number, pos, tok, _WORDS[tok]))
                elif tok[0].isdigit():
                    found.append(TextMutant(number, pos, tok, str(int(float(tok)) + 1)))
                elif (swap := _operator_at(text, pos, b)) is not None:
                    found.append(TextMutant(number, pos, *swap))
                    pos += len(swap[0])
                    continue
                pos = m.end()
    return found


def apply_text(source: str, mutant: TextMutant) -> str:
    rows = source.split("\n")
    row = rows[mutant.line - 1]
    assert row[mutant.col:mutant.col + len(mutant.old)] == mutant.old, "mutant does not match its source"
    rows[mutant.line - 1] = row[:mutant.col] + mutant.new + row[mutant.col + len(mutant.old):]
    return "\n".join(rows)


def lcov_lines(path: Path, root: Path) -> dict[str, tuple[set[int], set[int]]]:
    """LCOV -> {path relative to root: (lines instrumented, lines run)}."""
    out: dict[str, tuple[set[int], set[int]]] = {}
    current: tuple[set[int], set[int]] | None = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith("SF:"):
            source = Path(raw[3:].strip())
            source = source if source.is_absolute() else root / source
            try:
                key = source.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                key = source.as_posix()
            current = out.setdefault(key, (set(), set()))
        elif raw.startswith("DA:") and current is not None:
            number, _, hits = raw[3:].partition(",")
            current[0].add(int(number))
            if int(hits.split(",")[0] or 0) > 0:
                current[1].add(int(number))
        elif raw.startswith("end_of_record"):
            current = None
    return out


@dataclass
class CommandRun:
    passed: bool
    seconds: float
    output: str
    timed_out: bool = False


def run_command(cmd: str, cwd: Path, timeout: float | None = None) -> CommandRun:
    t0 = time.monotonic()
    try:
        done = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired as exc:
        return CommandRun(False, time.monotonic() - t0, str(exc.stdout or ""), timed_out=True)
    return CommandRun(done.returncode == 0, time.monotonic() - t0, (done.stdout or "") + (done.stderr or ""))


@dataclass
class AnyReport:
    target: str
    cmd: str
    baseline_seconds: float
    results: list[tuple[TextMutant, str]]      # killed | survived | timeout
    untested: list[int]                        # chosen lines LCOV says no test ran ([] without --lcov)
    capped: int

    def survivors(self) -> list[TextMutant]:
        return [m for m, outcome in self.results if outcome == "survived"]


class CommandFailed(RuntimeError):
    """The test command fails on the unmutated copy; nothing can be judged."""


_IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", ".mypy_cache")


def mutate_any(root: Path, target: Path, cmd: str, *, lines: set[int] | None = None, all_lines: bool = False,
               max_mutants: int = 100, progress=None) -> AnyReport:
    """Mutate `target` (its changed lines, `lines`, or every line) in a scratch
    copy of `root` and run `cmd` there against each mutant."""
    root, target = root.resolve(), target.resolve()
    rel = target.relative_to(root)
    source = target.read_text(encoding="utf-8")
    wanted = None if all_lines else changed_lines(root, target)
    if lines is not None:
        wanted = lines if wanted is None else wanted & lines
    chosen = text_mutants(source, wanted)
    capped = max(0, len(chosen) - max_mutants)
    chosen = chosen[:max_mutants]
    with tempfile.TemporaryDirectory(prefix="quality-mutate-any-") as scratch:
        work = Path(scratch) / root.name
        shutil.copytree(root, work, ignore=_IGNORE)
        copy = work / rel
        base = run_command(cmd, work)
        if not base.passed:
            raise CommandFailed(base.output[-3000:])
        results: list[tuple[TextMutant, str]] = []
        try:
            for i, mutant in enumerate(chosen, 1):
                copy.write_text(apply_text(source, mutant), encoding="utf-8")
                got = run_command(cmd, work, timeout=base.seconds * 3 + 10)
                outcome = "timeout" if got.timed_out else "survived" if got.passed else "killed"
                results.append((mutant, outcome))
                if progress:
                    progress(i, len(chosen), mutant, outcome)
        finally:
            copy.write_text(source, encoding="utf-8")
    return AnyReport(rel.as_posix(), cmd, base.seconds, results, [], capped)


def coverage_any(root: Path, targets: list[Path], cmd: str, lcov: Path, all_lines: bool = False) -> dict:
    """Run `cmd` in place, read the LCOV it wrote, and say which changed lines
    (or every instrumented line) of each target no test ran."""
    root = root.resolve()
    got = run_command(cmd, root)
    lcov = lcov if lcov.is_absolute() else root / lcov
    if not lcov.is_file():
        return {"passed": got.passed, "error": f"the command wrote no LCOV at {lcov}", "output": got.output[-1500:]}
    table = lcov_lines(lcov, root)
    files = []
    for target in targets:
        key = target.resolve().relative_to(root).as_posix()
        instrumented, ran = table.get(key, (set(), set()))
        changed = None if all_lines else changed_lines(root, target)
        wanted = instrumented if changed is None else instrumented & changed
        files.append({"target": key, "lines": len(wanted), "not_run": sorted(wanted - ran),
                      "in_lcov": key in table})
    return {"passed": got.passed, "seconds": round(got.seconds, 1), "files": files}


def main(argv: list[str], root: Path | None = None) -> int:
    import argparse

    from quality.mutation import ranges
    from quality.testcli import _line_set

    parser = argparse.ArgumentParser(prog=f"code_quality.py {argv[0]}", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+" if argv[0] == "coverage-any" else 1)
    parser.add_argument("--cmd", required=True, help="the test command, run from --root")
    parser.add_argument("--root", help="the project folder the command runs in and mutate-any copies "
                                       "(default: the nearest folder above the file with a package.json, "
                                       "else the file's own folder)")
    parser.add_argument("--lcov", help="coverage-any: the LCOV file the command writes, relative to --root")
    parser.add_argument("--all-lines", action="store_true")
    parser.add_argument("--lines", type=_line_set)
    parser.add_argument("--max-mutants", type=int, default=100)
    args = parser.parse_args(argv[1:])

    targets = [Path(f).resolve() for f in args.files]
    if args.root:
        project = Path(args.root).resolve()
    else:
        project = next((p for p in targets[0].parents if (p / "package.json").is_file()), targets[0].parent)

    if argv[0] == "coverage-any":
        if not args.lcov:
            parser.error("coverage-any needs --lcov")
        got = coverage_any(project, targets, args.cmd, Path(args.lcov), args.all_lines)
        if "error" in got:
            print(got["error"] + "\n" + got["output"])
            return 2
        print(f"coverage from `{args.cmd}`, {got['seconds']}s" + ("" if got["passed"] else "  (TESTS FAILED)"))
        for f in got["files"]:
            if not f["in_lcov"]:
                print(f"  {f['target']}: not in the LCOV (no test loads it)")
            elif not f["lines"]:
                print(f"  {f['target']}: no changed code")
            else:
                ran = f["lines"] - len(f["not_run"])
                print(f"  {f['target']}: {ran}/{f['lines']} lines run"
                      + (f"; not run: {ranges(f['not_run'])}" if f["not_run"] else ""))
        return 0

    def progress(i: int, total: int, mutant: TextMutant, outcome: str) -> None:
        if outcome == "survived" or i == total or i % 25 == 0:
            print(f"  [{i}/{total}] line {mutant.line} {mutant.change}: {outcome}", flush=True)

    print(f"mutating {targets[0].name} in a copy of {project} with `{args.cmd}`...", flush=True)
    try:
        report = mutate_any(project, targets[0], args.cmd, lines=args.lines,
                            all_lines=args.all_lines or args.lines is not None,
                            max_mutants=args.max_mutants, progress=progress)
    except CommandFailed as exc:
        print("The test command fails on the unmutated copy, so no mutant can be judged:\n" + str(exc))
        return 2
    source = targets[0].read_text(encoding="utf-8").split("\n")
    counts = {k: sum(o == k for _, o in report.results) for k in ("killed", "survived", "timeout")}
    judged = sum(counts.values())
    print(f"{report.target}: {judged} mutants, baseline {report.baseline_seconds:.1f}s")
    print("  " + ", ".join(f"{v} {k}" for k, v in counts.items() if v)
          + (f"; score {(judged - counts['survived']) / judged:.0%}" if judged else "")
          + (f"; {report.capped} more left out (max_mutants)" if report.capped else ""))
    for m in report.survivors():
        print(f"  survived  {report.target}:{m.line}:{m.col + 1}  {m.change:<16} {source[m.line - 1].strip()[:90]}")
    return 0
