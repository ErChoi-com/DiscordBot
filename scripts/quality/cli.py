"""Command line for scripts/code_quality.py: check, report, update, list rules."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from quality.config import Config, load_config
from quality.ratchet import (
    Carry,
    Counts,
    InScope,
    carried,
    compare,
    load_baseline,
    scope,
    tally,
    updated_counts,
    write_baseline,
)
from quality.rules import FAMILIES, RULES, Finding, family_of
from quality.runner import DEFAULT_FAMILIES, RunResult, collect, normalise_targets

USAGE = """\
    python scripts/code_quality.py                 check against the baseline
    python scripts/code_quality.py --report        list every finding, not only regressions
    python scripts/code_quality.py --update        lower the baseline to today's counts
    python scripts/code_quality.py --no-types      skip mypy (about two minutes with no cache, seconds after)
    python scripts/code_quality.py src/services    only these paths
    python scripts/code_quality.py coverage        changed lines no test runs (runs the tests)
    python scripts/code_quality.py mutate FILE     mutants the tests miss, on changed lines (runs the tests)
    python scripts/code_quality.py --list-rules    what each rule checks

Exit status: 0 clean, 1 a count rose above its baseline, 2 a checker could not run.
"""


def _print_report(run: RunResult) -> None:
    by_rule: dict[str, list[Finding]] = defaultdict(list)
    for f in run.findings:
        by_rule[f.rule].append(f)
    for rule in sorted(by_rule):
        items = by_rule[rule]
        print(f"\n{rule} ({sum(f.weight for f in items)}): {RULES.get(rule, 'ruff rule')}")
        for f in items:
            print(f"  {f.text()}")


def _effective(baseline: dict | None, run: RunResult, cfg: Config, in_scope: InScope,
               targets: list[str]) -> tuple[Counts, list[Carry]]:
    """The baseline counts, with ceilings carried to moved code on a whole-repo run."""
    counts = (baseline or {}).get("counts", {})
    return carried(counts, tally(run.findings), in_scope, cfg) if not targets else (counts, [])


def _print_moves(moves: list[Carry]) -> None:
    for path, rule, count, donors in moves:
        shown = ", ".join(donors[:3]) + (f" and {len(donors) - 3} more" if len(donors) > 3 else "")
        print(f"MOVED {count} {rule} to {path}, from counts freed in {shown}")


def _print_check(run: RunResult, baseline: dict, cfg: Config, in_scope: InScope, report: bool,
                 targets: list[str]) -> int:
    current = tally(run.findings)
    counts, moves = _effective(baseline, run, cfg, in_scope, targets)
    regressions, improvements = compare(counts, current, in_scope)
    timing = ", ".join(f"{fam} {sec:.1f}s" for fam, sec in run.seconds.items())
    print(f"code quality: {sum(f.weight for f in run.findings)} counts in {len(current)} files [{timing}]")
    for family, reason in run.skipped.items():
        print(f"SKIPPED {family}: {reason}")
    _print_moves(moves)
    for tool, version in run.tools.items():
        recorded = baseline.get("tools", {}).get(tool)
        if recorded and recorded != version:
            print(f"WARNING {tool} {version} is not the {recorded} the baseline was recorded with; counts may move")
    if report:
        _print_report(run)
    if regressions:
        print(f"\nREGRESSIONS ({len(regressions)}): these counts went up")
        index = defaultdict(list)
        for f in run.findings:
            index[(f.path, f.rule)].append(f)
        for path, rule, old, new in regressions:
            tag = "  (zero tolerance)" if cfg.is_zero_tolerance(rule) else ""
            print(f"  {path} {rule}: {old} -> {new}{tag}")
            for f in index[(path, rule)][:10]:
                print(f"    {f.text()}")
    if improvements:
        print(f"\n{len(improvements)} counts went down; run with --update to lock them in.")
    if not regressions:
        print("OK: no count above its baseline.")
    return 1 if regressions else (2 if run.skipped else 0)


def _update(run: RunResult, baseline: dict | None, cfg: Config, in_scope: InScope, allow_increase: bool,
            targets: list[str]) -> int:
    current = tally(run.findings)
    if baseline is None:
        write_baseline(cfg, current, run.tools)
        print(f"Recorded a first baseline: {sum(f.weight for f in run.findings)} counts -> {cfg.baseline}")
        return 0
    effective, moves = _effective(baseline, run, cfg, in_scope, targets)
    _print_moves(moves)
    counts, refused = updated_counts(effective, current, in_scope, cfg, allow_increase)
    if refused:
        print("Not updated. These counts went up:")
        for path, rule, old, new in refused:
            why = "zero tolerance" if cfg.is_zero_tolerance(rule) else "pass --allow-increase if this is intended"
            print(f"  {path} {rule}: {old} -> {new} ({why})")
        return 1
    write_baseline(cfg, counts, dict(baseline.get("tools", {})) | run.tools)
    print(f"Baseline updated for {', '.join(run.ran)}: {sum(sum(r.values()) for r in counts.values())} counts.")
    if run.skipped:
        print(f"Kept as they were (could not run): {', '.join(run.skipped)}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="code_quality.py", description="Structure, hygiene and dead-code checks held to a per-file ratchet.",
        epilog=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("paths", nargs="*", help="limit the check to these files or folders")
    parser.add_argument("--only", help=f"comma-separated families: {','.join(FAMILIES)}")
    parser.add_argument("--no-types", action="store_true", help="skip mypy")
    # mypy used to be opt-in; the old flag is still accepted and changes nothing.
    parser.add_argument("--with-types", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report", action="store_true", help="list every finding")
    parser.add_argument("--update", action="store_true", help="record current counts; refuses increases")
    parser.add_argument("--allow-increase", action="store_true",
                        help="with --update: let counts rise (never for zero-tolerance rules)")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--list-rules", action="store_true")
    return parser


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("coverage", "mutate"):
        from quality import testcli  # runs tests; kept out of the static check's imports

        return testcli.main(argv, root)
    if argv and argv[0] in ("mutate-any", "coverage-any"):
        from quality import agnostic

        return agnostic.main(argv, root)
    if argv and argv[0] == "handoff":
        from quality import handoff

        return handoff.main(argv, root)
    parser = _parser()
    args = parser.parse_args(argv)

    if args.list_rules:
        for rule, about in RULES.items():
            print(f"{rule}  {family_of(rule):10} {about}")
        print("Other codes are ruff rules; see [tool.ruff.lint] in pyproject.toml.")
        return 0

    cfg = load_config(root) if root else load_config()
    families = [f.strip() for f in args.only.split(",")] if args.only else list(DEFAULT_FAMILIES)
    if args.no_types:
        families = [f for f in families if f != "types"]
    unknown = sorted(set(families) - set(FAMILIES))
    if unknown:
        parser.error(f"unknown families: {', '.join(unknown)}")

    targets = normalise_targets(cfg, args.paths, cwd=root)
    run = collect(cfg, families, targets)
    in_scope = scope(run.ran, targets, run.failed)
    baseline = load_baseline(cfg)

    if args.format == "json":
        counts, moves = _effective(baseline, run, cfg, in_scope, targets)
        regressions, improvements = compare(counts, tally(run.findings), in_scope)
        print(json.dumps({
            "ran": run.ran, "skipped": run.skipped, "failed": run.failed, "tools": run.tools,
            "seconds": run.seconds, "moved": moves,
            "regressions": regressions, "improvements": improvements,
            "findings": [f.__dict__ for f in run.findings],
        }, indent=1))
        return 1 if regressions else (2 if run.skipped else 0)
    if args.update:
        return _update(run, baseline, cfg, in_scope, args.allow_increase, targets)
    if baseline is None:
        print(f"No baseline at {cfg.baseline}; record one with --update.")
        return 2
    return _print_check(run, baseline, cfg, in_scope, args.report, targets)
