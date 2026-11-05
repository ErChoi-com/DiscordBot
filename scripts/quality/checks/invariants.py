"""Project rules declared in [tool.code_quality.invariants] (QI).

Each rule is a generic check with its target named in configuration: which
databases must be opened read-only, which decorator marks a tool function and
what its format default must be, which file names may only be tailed.
"""
from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from typing import TYPE_CHECKING

from quality.astutil import dotted, has_decorator, param_default
from quality.config import Config
from quality.rules import Finding
from quality.sources import python_files, under

if TYPE_CHECKING:
    from quality.runner import RunContext


def run(ctx: RunContext) -> list[Finding]:
    cfg = ctx.cfg
    tail_only = re.compile(cfg.tail_only_names) if cfg.tail_only_names else None
    findings = []
    for rel in python_files(ctx.files, cfg.python_roots):
        text, tree = ctx.sources.text(rel), ctx.sources.tree(rel)
        if text is None or tree is None:
            continue
        findings.extend(_read_only(cfg, rel, text, tree))
        for node in ast.walk(tree):
            if cfg.tool_decorator and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    and has_decorator(node, cfg.tool_decorator):
                findings.extend(_tool_contract(cfg, rel, node))
            elif tail_only and not under(rel, cfg.test_roots) and _reads_whole(node, text, tail_only):
                findings.append(Finding("QI004", rel, node.lineno, "read_text() on a file that must be tailed"))
    return findings


def _read_only(cfg: Config, rel: str, text: str, tree: ast.Module) -> Iterator[Finding]:
    databases = [db for db in cfg.read_only_databases if db in text]
    if databases and not under(rel, cfg.read_only_exempt_roots):
        for line in writable_connects(tree, text):
            yield Finding("QI001", rel, line, f"sqlite3.connect without ?mode=ro in a file that opens {databases[0]}")


def writable_connects(tree: ast.Module, text: str) -> Iterator[int]:
    """sqlite3.connect calls with no ?mode=ro in the call or in the variable it is given."""
    read_only_names = {
        t.id
        for node in ast.walk(tree) if isinstance(node, ast.Assign)
        for t in node.targets if isinstance(t, ast.Name) and "mode=ro" in (ast.get_source_segment(text, node) or "")
    }
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and dotted(node.func) == "sqlite3.connect"):
            continue
        if "mode=ro" in (ast.get_source_segment(text, node) or ""):
            continue
        first = node.args[0] if node.args else None
        if isinstance(first, ast.Name) and first.id in read_only_names:
            continue
        yield node.lineno


def _tool_contract(cfg: Config, rel: str, node: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[Finding]:
    if node.args.kwarg is not None:
        yield Finding("QI002", rel, node.lineno, f"{node.name} takes **{node.args.kwarg.arg}")
    if cfg.tool_format_default:
        param = cfg.tool_format_param
        has_format, default = param_default(node.args, param)
        if not has_format:
            yield Finding("QI003", rel, node.lineno, f"{node.name} has no {param} parameter")
        elif not (isinstance(default, ast.Constant) and default.value == cfg.tool_format_default):
            yield Finding("QI003", rel, node.lineno, f"{node.name} {param} default is not {cfg.tool_format_default!r}")


def _reads_whole(node: ast.AST, text: str, names: re.Pattern[str]) -> bool:
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "read_text"
            and bool(names.search(ast.get_source_segment(text, node.func.value) or "")))
