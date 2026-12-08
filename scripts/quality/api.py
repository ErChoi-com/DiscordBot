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


def _targets_and_tests(cfg: Config, path: str, tests: str) -> tuple[list, list]:
    from quality.testcli import _changed_sources, _tests_for

    root = cfg.root
    targets = [root / p.strip() for p in path.split(",") if p.strip()] if path else _changed_sources(root)
    missing = [t for t in targets if not t.is_file()]
    if missing:
        raise ValueError("no such file: " + ", ".join(str(t.relative_to(root)) for t in missing))
    given = [t.strip() for t in tests.split(",") if t.strip()] or None
    return targets, (_tests_for(root, targets, given) if targets else [])


def coverage(path: str = "", tests: str = "", all_lines: bool = False, cfg: Config | None = None) -> dict:
    """Which changed lines (or every line) of `path` the chosen tests never run.

    `path` and `tests` are comma lists; with no path, every src file changed
    since HEAD. Runs the tests once, in place, reading only.
    """
    from quality import changed_coverage

    cfg = cfg or load_config()
    targets, chosen = _targets_and_tests(cfg, path, tests)
    if not targets:
        return {"note": "no changed Python files under src/; name a file"}
    if not chosen:
        return {"note": "no test file imports " + ", ".join(t.name for t in targets) + "; pass tests"}
    got = changed_coverage.run(cfg.root, targets, chosen, all_lines)
    return {"tests": got.tests, "passed": got.passed, "seconds": round(got.seconds, 1),
            "files": [{"target": f.target, "changed_lines": f.changed, "not_run": mutation_ranges(f.untested)}
                      for f in got.files],
            **({} if got.passed else {"output": got.output[-1500:]})}


def mutate(path: str, tests: str = "", lines: str = "", max_mutants: int = 30, all_lines: bool = False,
           cfg: Config | None = None) -> dict:
    """Mutate one file's changed lines (or `lines`, or every line) in a scratch
    copy and say which mutants the tests let through. Never touches the tree."""
    from quality import mutation
    from quality.testcli import _line_set

    cfg = cfg or load_config()
    if not path.strip() or "," in path:
        raise ValueError("name exactly one file to mutate")
    targets, chosen = _targets_and_tests(cfg, path, tests)
    if not chosen:
        return {"note": f"no test file imports {targets[0].name}; pass tests"}
    try:
        only = _line_set(lines) if lines.strip() else None
    except Exception as exc:
        raise ValueError(str(exc)) from None
    try:
        got = mutation.run(cfg.root, targets[0], chosen, all_lines=all_lines or only is not None,
                           max_mutants=max_mutants, only_lines=only)
    except mutation.BaselineFailed as exc:
        return {"error": "the chosen tests fail on the unmutated copy", "output": str(exc)[-1500:]}
    source = targets[0].read_text(encoding="utf-8").splitlines()
    counts = {k: sum(r.outcome == k for r in got.results) for k in ("killed", "survived", "timeout", "error")}
    score = got.score()
    return {"target": got.target, "tests": got.tests, "baseline_seconds": round(got.baseline_seconds, 1),
            **{k: v for k, v in counts.items() if v}, "score": None if score is None else round(score, 2),
            "left_out": got.capped,
            "survivors": [{"at": f"{got.target}:{r.mutant.line}", "change": r.mutant.change,
                           "code": source[r.mutant.line - 1].strip()[:100]} for r in got.survivors()],
            "untested_lines": mutation_ranges(got.untested)}


def mutation_ranges(lines: list[int]) -> str:
    from quality.mutation import ranges
    return ranges(lines)
