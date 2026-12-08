"""`code_quality.py coverage` and `code_quality.py mutate`: the checks that run tests.

    python scripts/code_quality.py coverage                     changed src files, their tests
    python scripts/code_quality.py coverage src/x.py --tests tests/test_x.py
    python scripts/code_quality.py mutate src/x.py              changed lines of x.py
    python scripts/code_quality.py mutate src/x.py --all-lines --max-mutants 50

Tests default to the test files that import the target module. Both print a
report and exit 0: they are advisory, not part of the baseline ratchet.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from quality import changed_coverage, mutation
from quality.testrun import select_tests


def _changed_sources(root: Path) -> list[Path]:
    """Python files under src/ that differ from HEAD, plus untracked ones."""
    names: set[str] = set()
    for cmd in (["git", "diff", "--name-only", "HEAD", "--", "src"],
                ["git", "ls-files", "--others", "--exclude-standard", "--", "src"]):
        done = subprocess.run(cmd, cwd=root, capture_output=True, text=True, encoding="utf-8")
        names.update(n for n in done.stdout.splitlines() if n.endswith(".py"))
    return sorted(root / n for n in names if (root / n).is_file())


def _tests_for(root: Path, targets: list[Path], given: list[str] | None) -> list[Path]:
    if given:
        return [Path(t) if Path(t).is_absolute() else root / t for t in given]
    found: dict[Path, None] = {}
    for target in targets:
        found.update(dict.fromkeys(select_tests(root, target)))
    return list(found)


def _line_set(text: str) -> set[int]:
    """'81,179,303-311' -> {81, 179, 303, ..., 311}"""
    lines: set[int] = set()
    try:
        for part in filter(None, (p.strip() for p in text.split(","))):
            lo, _, hi = part.partition("-")
            lines.update(range(int(lo), int(hi or lo) + 1))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a line list: {text!r}") from None
    return lines


def main(argv: list[str], root: Path | None = None) -> int:
    root = (root or Path.cwd()).resolve()
    parser = argparse.ArgumentParser(prog=f"code_quality.py {argv[0]}", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*" if argv[0] == "coverage" else 1)
    parser.add_argument("--tests", nargs="+", help="test files to run (default: those importing the target)")
    parser.add_argument("--all-lines", action="store_true", help="every line, not only lines changed since HEAD")
    parser.add_argument("--max-mutants", type=int, default=200)
    parser.add_argument("--lines", type=_line_set, help="mutate only these lines, e.g. 81,179,303-311 "
                                                         "(to re-check the last run's survivors)")
    args = parser.parse_args(argv[1:])

    targets = [root / f for f in args.files] if args.files else _changed_sources(root)
    if not targets:
        print("No changed Python files under src/; name a file to check.")
        return 0
    tests = _tests_for(root, targets, args.tests)
    if not tests:
        print("No test file imports or names " + ", ".join(t.name for t in targets) + "; pass --tests.")
        return 0

    if argv[0] == "coverage":
        print(changed_coverage.render(changed_coverage.run(root, targets, tests, args.all_lines)))
        return 0

    target = targets[0]
    print(f"mutating {target.relative_to(root).as_posix()} against {len(tests)} test file(s)...", flush=True)

    def progress(i: int, total: int, mutant: mutation.Mutant, outcome: str) -> None:
        if outcome == "survived" or i == total or i % 25 == 0:
            print(f"  [{i}/{total}] line {mutant.line} {mutant.change}: {outcome}", flush=True)

    try:
        report = mutation.run(root, target, tests, all_lines=args.all_lines,
                              max_mutants=args.max_mutants, progress=progress, only_lines=args.lines)
    except mutation.BaselineFailed as exc:
        print("The chosen tests fail on the unmutated scratch copy, so no mutant can be judged:")
        print(str(exc))
        return 2
    print(mutation.render(report, target.read_text(encoding="utf-8").splitlines()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
