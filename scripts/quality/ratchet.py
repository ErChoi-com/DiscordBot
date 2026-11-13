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


def scope(families: Iterable[str], targets: Iterable[str], failed: dict[str, list[str]] | None = None) -> InScope:
    """Which baseline entries a run can speak for: only rules it ran, only paths it looked at,
    and not the files a family's checker crashed on."""
    fams, tgts, crashed = set(families), list(targets), failed or {}

    def in_scope(path: str, rule: str) -> bool:
        family = family_of(rule)
        return family in fams and (not tgts or under(path, tgts)) and path not in crashed.get(family, ())

    return in_scope


# (path, rule, count carried, the paths it came from)
Carry = tuple[str, str, int, tuple[str, ...]]


def carried(baseline: Counts, current: Counts, in_scope: InScope, cfg: Config) -> tuple[Counts, list[Carry]]:
    """The baseline with ceilings moved to new files, for code that moved rather than grew.

    Splitting or renaming a file moves its findings to a path the baseline has
    never seen, where every count reads as new. Here a path missing from the
    baseline may take up to what the same rule freed elsewhere in this run
    (baseline minus current, over the files that dropped), so the total for a
    rule still cannot rise. Only for a whole-repo run, which sees both ends of
    the move; never for a zero-tolerance rule, which has no ceiling to move.
    """
    freed: dict[str, int] = defaultdict(int)
    donors: dict[str, list[str]] = defaultdict(list)
    for path, rules in baseline.items():
        for rule, old in rules.items():
            drop = old - current.get(path, {}).get(rule, 0)
            if drop > 0 and in_scope(path, rule):
                freed[rule] += drop
                donors[rule].append(path)
    effective: dict[str, dict[str, int]] = {p: dict(r) for p, r in baseline.items()}
    moves: list[Carry] = []
    for path, rules in sorted(current.items()):
        if path in baseline:
            continue
        for rule, count in sorted(rules.items()):
            take = min(count, freed.get(rule, 0))
            if take <= 0 or not in_scope(path, rule) or cfg.is_zero_tolerance(rule):
                continue
            freed[rule] -= take
            effective.setdefault(path, {})[rule] = take
            moves.append((path, rule, take, tuple(donors[rule])))
    return effective, moves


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
