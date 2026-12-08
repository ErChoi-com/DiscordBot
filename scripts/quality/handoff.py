"""`code_quality.py handoff`: the checks to run before handing a change back.

    python scripts/code_quality.py handoff            ratchet + affected tests + changed-line coverage
    python scripts/code_quality.py handoff --no-types  without mypy

One command, in the order a reviewer would ask:
  1. the ratchet over the whole repo (no (file, rule) count may rise);
  2. the tests the change touches -- every changed or new test file, and every
     test file that imports a changed src file -- run once, traced;
  3. which changed src lines those tests never ran.

Exits 1 when the ratchet regressed or a test failed, 0 otherwise. Untested
lines are listed but never fail it: some lines are fine untested, and that
takes reading them.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from quality import api, changed_coverage
from quality.config import load_config
from quality.mutation import ranges
from quality.testcli import _changed_sources, _tests_for


def _changed_tests(root: Path) -> list[Path]:
    names: set[str] = set()
    for cmd in (["git", "diff", "--name-only", "HEAD", "--", "tests"],
                ["git", "ls-files", "--others", "--exclude-standard", "--", "tests"]):
        done = subprocess.run(cmd, cwd=root, capture_output=True, text=True, encoding="utf-8")
        names.update(n for n in done.stdout.splitlines()
                     if Path(n).name.startswith("test_") and n.endswith(".py"))
    return sorted(root / n for n in names if (root / n).is_file())


def main(argv: list[str], root: Path | None = None) -> int:
    parser = argparse.ArgumentParser(prog="code_quality.py handoff", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-types", action="store_true", help="skip mypy")
    args = parser.parse_args(argv[1:])
    cfg = load_config()
    root = (root or cfg.root).resolve()
    failed = False

    families = "hygiene,layers,design,invariants,lint,dead" + ("" if args.no_types else ",types")
    ratchet = api.check("", families, limit=0, cfg=cfg)
    print(f"1. ratchet: {ratchet['verdict']} ({sum(ratchet['seconds'].values()):.0f}s)")
    for r in ratchet["regressions"]:
        print(f"   {r['path']} {r['rule']}: {r['baseline']} -> {r['now']}")
    for name in ratchet["skipped"]:
        print(f"   skipped: {name}")
    failed |= ratchet["verdict"] == "regressed"

    sources = _changed_sources(root)
    tests = dict.fromkeys(_changed_tests(root))
    tests.update(dict.fromkeys(_tests_for(root, sources, None)))
    if not tests:
        print("2. tests: no changed test file, and no test imports a changed src file")
        return int(failed)
    got = changed_coverage.run(root, sources, list(tests)) if sources else None
    if got is None:                                   # only tests changed: run them, nothing to trace
        from quality.testrun import run_traced
        plain = run_traced(root, list(tests))
        passed, seconds, output = plain.passed, plain.seconds, plain.output
    else:
        passed, seconds, output = got.passed, got.seconds, got.output
    print(f"2. tests: {len(tests)} file(s) {'passed' if passed else 'FAILED'} ({seconds:.0f}s)")
    if not passed:
        print("   " + "\n   ".join(output.strip().splitlines()[-15:]))
    failed |= not passed

    if got is not None:
        untested = [f for f in got.files if f.untested]
        print(f"3. changed-line coverage: {len(got.files) - len(untested)}/{len(got.files)} changed file(s) fully run")
        for f in untested:
            print(f"   {f.target}: {f.changed - len(f.untested)}/{f.changed} run; not run: {ranges(f.untested)}")
    print("handoff: " + ("NOT READY" if failed else "ready"))
    return int(failed)
