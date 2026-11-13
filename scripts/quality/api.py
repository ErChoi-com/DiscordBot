"""Plain-data entry points for callers other than the command line, such as the MCP server.

Both functions only read: they never edit code and never write the baseline.
"""
from __future__ import annotations

from collections import Counter

from quality.config import Config, load_config
from quality.ratchet import carried, compare, load_baseline, scope, tally
from quality.reports import complexity_rows, design_summary
from quality.rules import FAMILIES, RULES, family_of, rule_matches
from quality.runner import DEFAULT_FAMILIES, collect, normalise_targets

REPORT_KINDS = ("design", "complexity", "rules")


def _families(spec: str) -> list[str]:
    names = [f.strip().lower() for f in spec.replace(";", ",").split(",") if f.strip()]
    if not names or names == ["default"]:
        return list(DEFAULT_FAMILIES)
    if "all" in names:
        return list(FAMILIES)
    unknown = sorted(set(names) - set(FAMILIES))
    if unknown:
        raise ValueError(f"unknown families {', '.join(unknown)}; choose from {', '.join(FAMILIES)}")
    return names


def check(path: str = "", families: str = "", rule: str = "", limit: int = 20,
          timeouts: dict[str, float] | None = None, cfg: Config | None = None) -> dict:
    """Run the checks and compare them with the baseline, as `code_quality.py` does without --update.

    'rule' narrows the listed findings to one rule or prefix ('QD', 'F401');
    the regression verdict always covers everything that ran.
    """
    cfg = cfg or load_config()
    targets = normalise_targets(cfg, [path] if path else [], cwd=cfg.root)
    run = collect(cfg, _families(families), targets, timeouts)
    current = tally(run.findings)
    baseline = load_baseline(cfg)
    in_scope = scope(run.ran, targets, run.failed)
    counts = (baseline or {}).get("counts", {})
    # A whole-repo run lets moved code keep its ceilings (see ratchet.carried).
    counts, moves = carried(counts, current, in_scope, cfg) if not targets else (counts, [])
    regressions, improvements = compare(counts, current, in_scope)
    shown = [f for f in run.findings if not rule or rule_matches(f.rule, rule.strip().upper())]
    by_rule = Counter()
    for f in shown:
        by_rule[f.rule] += f.weight
    return {
        "verdict": ("no baseline" if baseline is None else "regressed" if regressions
                    else "incomplete" if run.skipped else "ok"),
        "target": "/".join(targets) or "whole repo",
        "ran": run.ran,
        "skipped": run.skipped,
        "failed": run.failed,
        "moved": [{"path": p, "rule": r, "count": n, "from": list(d)} for p, r, n, d in moves],
        "seconds": run.seconds,
        "counts": sum(f.weight for f in run.findings),
        "regressions": [
            {"path": p, "rule": r, "baseline": old, "now": new, "zero_tolerance": cfg.is_zero_tolerance(r)}
            for p, r, old, new in regressions
        ],
        "improvements": len(improvements),
        "by_rule": dict(by_rule.most_common()),
        "findings": [{"at": f"{f.path}:{f.line}", "rule": f.rule, "message": f.message} for f in shown[:limit]],
        "more_findings": max(0, len(shown) - limit),
    }


def report(kind: str = "design", path: str = "", top: int = 15, min_complexity: int = 10,
           cfg: Config | None = None) -> dict:
    """Design shape of a file or folder, the most complex functions, or what each rule means."""
    cfg = cfg or load_config()
    kind = kind.strip().lower()
    if kind not in REPORT_KINDS:
        raise ValueError(f"unknown kind '{kind}'; choose from {', '.join(REPORT_KINDS)}")
    if kind == "rules":
        return {"note": "Other codes are ruff rules; see [tool.ruff.lint] in pyproject.toml.",
                "rules": [{"rule": rule, "family": family_of(rule), "checks": about} for rule, about in RULES.items()]}
    target = (normalise_targets(cfg, [path], cwd=cfg.root) or [""])[0] if path else ""
    if kind == "design":
        return design_summary(cfg, target, top)
    rows = complexity_rows(cfg, target, min_complexity)
    return {"target": target or ",".join(cfg.design_roots), "min_complexity": min_complexity,
            "functions": len(rows), "rows": rows[:top]}
