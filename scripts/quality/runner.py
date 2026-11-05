"""The family registry and collect(), which runs the families a caller asks for."""
from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from quality import external
from quality.checks import design, hygiene, invariants, layers
from quality.config import Config
from quality.external import ToolError
from quality.rules import FAMILIES, Finding
from quality.sources import SourceCache, list_files, under

_CODE = r"(?:Q[A-Z]\d{3}|[A-Z]+\d+)"
_PRAGMA = re.compile(rf"quality:\s*allow\s+({_CODE}(?:[\s,]+{_CODE})*)")


@dataclass(frozen=True)
class RunContext:
    """What one run looks at; every family reads from the same files and sources."""

    cfg: Config
    files: list[str]
    sources: SourceCache
    targets: tuple[str, ...] = ()
    timeouts: dict[str, float] = field(default_factory=dict)
    # Every file git knows about, before the targets narrow `files`;
    # whole-program tools need all of it to see every caller.
    repo_files: tuple[str, ...] = ()

    def timeout(self, family: str, default: float) -> float:
        return self.timeouts.get(family, default)


@dataclass(frozen=True)
class Family:
    name: str
    run: Callable[[RunContext], list[Finding]]
    # The external tool whose version the baseline records, if any.
    tool: str | None = None
    # Whether a plain run includes it; mypy takes minutes and runs on request.
    default: bool = True


REGISTRY: dict[str, Family] = {f.name: f for f in (
    Family("hygiene", hygiene.run),
    Family("layers", layers.run),
    Family("design", design.run),
    Family("invariants", invariants.run),
    Family("lint", external.ruff, tool="ruff"),
    Family("dead", external.vulture, tool="vulture"),
    Family("types", external.mypy, tool="mypy", default=False),
)}
assert tuple(REGISTRY) == FAMILIES, "rules.FAMILIES and the registry must list the same families in order"

DEFAULT_FAMILIES = tuple(name for name, fam in REGISTRY.items() if fam.default)


@dataclass
class RunResult:
    findings: list[Finding]
    ran: list[str]
    skipped: dict[str, str] = field(default_factory=dict)
    tools: dict[str, str] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)


def normalise_targets(cfg: Config, targets: Iterable[str], cwd: Path | None = None) -> list[str]:
    """Command-line paths, relative to wherever they were typed, as posix paths from the root."""
    base = cwd or Path.cwd()
    out = []
    for target in targets:
        path = Path(target)
        rel = external.rel_to_root(cfg.root, str(path if path.is_absolute() else (base / path).resolve())).strip("/")
        if rel and rel != ".":
            out.append(rel)
    return out


def allowed_by_pragma(finding: Finding, sources: SourceCache) -> bool:
    """A line may waive a rule with a 'quality: allow <RULE>' comment, which reviewers see."""
    match = _PRAGMA.search(sources.line(finding.path, finding.line))
    return bool(match) and finding.rule in re.split(r"[\s,]+", match.group(1))


def collect(cfg: Config, families: Iterable[str] = DEFAULT_FAMILIES, targets: Iterable[str] = (),
            timeouts: dict[str, float] | None = None) -> RunResult:
    """Run the requested families; a tool that cannot run is reported as skipped, never as clean."""
    wanted = set(families)
    unknown = wanted - set(REGISTRY)
    if unknown:
        raise ValueError(f"unknown families: {', '.join(sorted(unknown))}")
    targets = tuple(targets)
    repo_files = tuple(list_files(cfg.root))
    files = [f for f in repo_files if not targets or under(f, targets)]
    ctx = RunContext(cfg, files, SourceCache(cfg.root), targets, dict(timeouts or {}), repo_files)
    result = RunResult(findings=[], ran=[])
    for family in (fam for name, fam in REGISTRY.items() if name in wanted):
        started = time.perf_counter()
        try:
            found = family.run(ctx)
        except ToolError as exc:
            result.skipped[family.name] = str(exc)
            continue
        result.seconds[family.name] = round(time.perf_counter() - started, 2)
        result.ran.append(family.name)
        # Whole-program tools (vulture) report outside the targets; keep the run's scope.
        result.findings.extend(
            f for f in found if (not targets or under(f.path, targets)) and not allowed_by_pragma(f, ctx.sources)
        )
        if family.tool:
            result.tools[family.tool] = external.tool_version(family.tool, cfg.root) or "unknown"
    result.findings.sort(key=lambda f: (f.path, f.line, f.rule))
    return result
