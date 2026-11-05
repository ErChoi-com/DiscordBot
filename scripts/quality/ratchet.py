"""The baseline: per-(file, rule) ceilings that may fall but never rise."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable

from quality.config import Config
from quality.rules import Finding, family_of
from quality.sources import under

Counts = dict[str, dict[str, int]]
# (path, rule, baseline count, current count)
Change = tuple[str, str, int, int]
InScope = Callable[[str, str], bool]


def tally(findings: Iterable[Finding]) -> Counts:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for f in findings:
        counts[f.path][f.rule] += f.weight
    return {path: dict(sorted(rules.items())) for path, rules in sorted(counts.items())}


def scope(families: Iterable[str], targets: Iterable[str]) -> InScope:
    """Which baseline entries a run can speak for: only rules it ran, only paths it looked at."""
    fams, tgts = set(families), list(targets)
    return lambda path, rule: family_of(rule) in fams and (not tgts or under(path, tgts))


def compare(baseline: Counts, current: Counts, in_scope: InScope) -> tuple[list[Change], list[Change]]:
    """(regressions, improvements)."""
    regressions, improvements = [], []
    keys = {(p, r) for p, rules in current.items() for r in rules} | {(p, r) for p, rules in baseline.items() for r in rules}
    for path, rule in sorted(keys):
        if not in_scope(path, rule):
            continue
        old = baseline.get(path, {}).get(rule, 0)
        new = current.get(path, {}).get(rule, 0)
        if new > old:
            regressions.append((path, rule, old, new))
        elif new < old:
            improvements.append((path, rule, old, new))
    return regressions, improvements


def updated_counts(baseline: Counts, current: Counts, in_scope: InScope, cfg: Config,
                   allow_increase: bool) -> tuple[Counts, list[Change]]:
    """The new baseline, and the increases that were refused.

    Out-of-scope entries are kept as they were. An increase needs
    allow_increase, and a zero-tolerance rule cannot be raised at all.
    """
    new: dict[str, dict[str, int]] = defaultdict(dict)
    for path, rules in baseline.items():
        for rule, count in rules.items():
            if not in_scope(path, rule):
                new[path][rule] = count
    refused = []
    for path, rules in current.items():
        for rule, count in rules.items():
            if not in_scope(path, rule):
                continue
            old = baseline.get(path, {}).get(rule, 0)
            if count > old and (not allow_increase or cfg.is_zero_tolerance(rule)):
                refused.append((path, rule, old, count))
                if old:
                    new[path][rule] = old
            else:
                new[path][rule] = count
    return {p: dict(sorted(r.items())) for p, r in sorted(new.items()) if r}, refused


def load_baseline(cfg: Config) -> dict | None:
    if not cfg.baseline.is_file():
        return None
    return json.loads(cfg.baseline.read_text(encoding="utf-8"))


def write_baseline(cfg: Config, counts: Counts, tools: dict[str, str]) -> None:
    cfg.baseline.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "about": "Ceilings per (file, rule) for scripts/code_quality.py. Lower them with --update; never raise them by hand.",
        "tools": dict(sorted(tools.items())),
        "counts": counts,
    }
    with cfg.baseline.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=1)
        fh.write("\n")
