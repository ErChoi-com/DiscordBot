"""ruff, vulture and mypy, run as subprocesses of this interpreter and parsed into Findings.

They are never imported: a crash or a slow run stays in the child process,
and each one gets its own timeout.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from quality.rules import Finding
from quality.sources import ARG_BUDGET, no_window, python_files, under

if TYPE_CHECKING:
    from quality.config import Config
    from quality.runner import RunContext
    from quality.sources import SourceCache

_VULTURE_LINE = re.compile(r"^(?P<path>.+?):(?P<line>\d+): (?P<msg>.+?) \((?P<conf>\d+)% confidence")
_MYPY_LINE = re.compile(r"^(?P<path>.+?):(?P<line>\d+):(?:\d+:)? error: (?P<msg>.*)$")
_MYPY_CODE = re.compile(r"\[(?P<code>[a-z0-9-]+)\]\s*$")


class ToolError(RuntimeError):
    """An external checker could not run (missing, timed out or crashed)."""


def run_module(module: str, args: list[str], root: Path, timeout: float) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", module, *args], cwd=root, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout, env=env, creationflags=no_window(),
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"{module} timed out after {timeout:.0f}s") from exc
    except OSError as exc:
        raise ToolError(f"{module} could not start: {exc}") from exc
    if f"No module named {module}" in proc.stderr:
        raise ToolError(f"{module} is not installed for {sys.executable}; pip install -r requirements-dev.txt")
    return proc


def tool_version(module: str, root: Path) -> str | None:
    try:
        proc = run_module(module, ["--version"], root, 30)
    except ToolError:
        return None
    match = re.search(r"\d+\.\d+(?:\.\d+)?", proc.stdout + proc.stderr)
    return match.group() if proc.returncode == 0 and match else None


def rel_to_root(root: Path, name: str) -> str:
    path = Path(name)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()
    return path.as_posix()


def _existing(root: Path, roots: tuple[str, ...]) -> list[str]:
    return [r for r in roots if (root / r).exists()]


# ---------------------------------------------------------------------------
# ruff: lint rules selected in [tool.ruff.lint]
# ---------------------------------------------------------------------------

def ruff(ctx: RunContext) -> list[Finding]:
    cfg = ctx.cfg
    paths = list(ctx.targets) or _existing(cfg.root, cfg.python_roots)
    if not paths:
        return []
    proc = run_module("ruff", [
        "check", "--no-cache", "--no-fix", "--exit-zero", "--force-exclude", "--output-format", "json", *paths,
    ], cfg.root, ctx.timeout("lint", 120))
    # --exit-zero keeps findings from failing the run, so any other exit (a bad
    # config, a crash) is ruff not running. Read as "[]" it would be zero
    # findings, and --update would then lower every ruff ceiling to zero.
    if proc.returncode != 0:
        raise ToolError(f"ruff exited {proc.returncode}: {proc.stderr.strip()[:300]}")
    try:
        items = json.loads(proc.stdout or "[]")
    except json.JSONDecodeError as exc:
        raise ToolError(f"ruff failed: {proc.stderr.strip()[:300]}") from exc
    findings = []
    for item in items:
        code = item.get("code") or "E999"  # ruff leaves syntax errors without a code
        row = (item.get("location") or {}).get("row") or 1
        findings.append(Finding(code, rel_to_root(cfg.root, item["filename"]), int(row), item.get("message", "")))
    return findings


# ---------------------------------------------------------------------------
# vulture: unused functions and classes, unreachable code
# ---------------------------------------------------------------------------

def vulture_rule(message: str) -> str | None:
    if message.startswith(("unused function", "unused method")):
        return "QV001"
    if message.startswith("unused class"):
        return "QV002"
    if message.startswith(("unreachable code", "redundant if-condition", "redundant while-condition")):
        return "QV005"
    # Variables, attributes, imports and properties: ruff covers the first
    # three, and vulture cannot see dataclass fields or getattr() use.
    return None


def vulture(ctx: RunContext) -> list[Finding]:
    cfg = ctx.cfg
    roots = _existing(cfg.root, cfg.dead_code_roots)
    if not roots:
        return []
    # vulture needs the whole program to know what is used, so it always scans
    # every root and the run filters to its targets afterwards. Tests count as
    # callers, so a helper only tests use is not reported. It reads the files
    # git knows about, not whole folders, so a gitignored local script cannot
    # keep code alive here that is dead in a clean checkout.
    dirs = roots + [r for r in _existing(cfg.root, cfg.test_roots) if r not in roots]
    known = list(python_files(ctx.repo_files, dirs))
    scan = list(known) if known and sum(len(f) + 3 for f in known) < ARG_BUDGET else list(dirs)
    if cfg.dead_code_whitelist and (cfg.root / cfg.dead_code_whitelist).is_file():
        scan.append(cfg.dead_code_whitelist)
    args = [*scan, "--min-confidence", str(cfg.dead_code_min_confidence)]
    if cfg.dead_code_ignore_decorators:
        args += ["--ignore-decorators", ",".join(cfg.dead_code_ignore_decorators)]
    if cfg.dead_code_ignore_names:
        args += ["--ignore-names", ",".join(cfg.dead_code_ignore_names)]
    proc = run_module("vulture", args, cfg.root, ctx.timeout("dead", 180))
    if proc.returncode not in (0, 3):  # 3 means "found dead code"
        raise ToolError(f"vulture failed: {(proc.stderr or proc.stdout).strip()[:300]}")
    known_set = set(known)
    findings = []
    for line in proc.stdout.splitlines():
        match = _VULTURE_LINE.match(line.strip())
        if not match:
            continue
        rule = vulture_rule(match["msg"])
        rel = rel_to_root(cfg.root, match["path"])
        if rule and under(rel, roots) and (not ctx.repo_files or rel in known_set):
            findings.append(Finding(rule, rel, int(match["line"]), f"{match['msg']} ({match['conf']}%)"))
    return findings


# ---------------------------------------------------------------------------
# mypy: settings in [tool.mypy]
# ---------------------------------------------------------------------------

def type_targets(targets: tuple[str, ...], type_roots: tuple[str, ...]) -> list[str] | None:
    """What mypy checks for these run targets: only what [tool.mypy] files covers.

    Handing it tests/ would type-check files the whole-repo run never does,
    and every count there would read as a regression against a baseline of
    nothing. [] means no targets, so mypy reads its configured files; None
    means the targets hold nothing mypy checks.
    """
    if not targets:
        return []
    picked = [t for t in targets if under(t, type_roots)]
    picked += [r for r in type_roots if r not in picked and any(under(r, [t]) for t in targets)]
    return picked or None


def mypy(ctx: RunContext) -> list[Finding]:
    cfg = ctx.cfg
    targets = type_targets(ctx.targets, cfg.type_roots)
    if targets is None:
        return []
    # The cache lives outside the repo: the run stays read-only, and a warm run takes seconds.
    cache = Path(tempfile.gettempdir()) / f"code-quality-mypy-{cfg.root.name}"
    proc = run_module("mypy", [
        "--no-error-summary", "--show-error-codes", "--no-pretty", "--no-color-output",
        "--cache-dir", str(cache), *targets,
    ], cfg.root, ctx.timeout("types", 600))
    if proc.returncode not in (0, 1):
        raise ToolError(f"mypy failed: {(proc.stderr or proc.stdout).strip()[:300]}")
    return mypy_findings(proc.stdout, cfg, ctx.sources)


def mypy_findings(stdout: str, cfg: Config, sources: SourceCache) -> list[Finding]:
    """mypy's errors as findings, less the ones that say nothing about the code being wrong.

    - A code in [types] ignore_codes (by default var-annotated: mypy asking for
      an annotation it could not infer, not a defect).
    - The same code again on the same line: one defect, which mypy repeats for
      each member of a union or each parameter a `**` spread could fill.
    - arg-type or call-overload on a call that spreads a `**dict`: mypy checks
      the dict's declared value type against every parameter, so a
      `dict[str, object]` of options fails whatever keys it really holds.
    """
    findings: list[Finding] = []
    seen: set[tuple[str, int, str]] = set()
    for raw in stdout.splitlines():
        match = _MYPY_LINE.match(raw.strip())
        if not match:
            continue
        path, line, msg = rel_to_root(cfg.root, match["path"]), int(match["line"]), match["msg"]
        found = _MYPY_CODE.search(msg)
        code = found["code"] if found else ""
        if code in cfg.type_ignore_codes or (path, line, code) in seen:
            continue
        if code in ("arg-type", "call-overload") and "dict[" in msg and _spreads_dict(sources.tree(path), line):
            continue
        seen.add((path, line, code))
        findings.append(Finding("QT001", path, line, msg))
    return findings


def _spreads_dict(tree: ast.Module | None, line: int) -> bool:
    """Whether a call passes `**something` that mypy would report on this line.

    mypy puts call-overload on the line the call starts, and arg-type on the
    line of the `**` argument itself, which in a call over several lines is
    not the first.
    """
    if tree is None:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            spreads = [k for k in node.keywords if k.arg is None]
            if spreads and (node.lineno == line or any(k.value.lineno == line for k in spreads)):
                return True
    return False
