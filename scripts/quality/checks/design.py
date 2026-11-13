"""Module size, function length, complexity and module-level state (QD)."""
from __future__ import annotations

import ast
import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from quality.astutil import dotted
from quality.checks import growth
from quality.rules import Finding
from quality.sources import python_files, under

if TYPE_CHECKING:
    from quality.runner import RunContext

_MUTABLE_CALLS = frozenset({"dict", "list", "set", "defaultdict", "OrderedDict", "deque", "Counter"})


@dataclass(frozen=True)
class FunctionInfo:
    qualname: str
    line: int
    end_line: int
    complexity: int
    args: int

    @property
    def length(self) -> int:
        return self.end_line - self.line + 1


def run(ctx: RunContext) -> list[Finding]:
    cfg = ctx.cfg
    findings = []
    limit, step = cfg.module_line_soft_limit, max(1, cfg.module_line_step)
    # QD004 needs every `.X` in the repo's code, not only the run's targets,
    # or a narrowed run would report what the whole run does not.
    outside = growth.outside_attributes(
        tree for rel in python_files(ctx.repo_files or ctx.files, cfg.design_roots)
        if (tree := ctx.sources.tree(rel)) is not None)
    for rel in python_files(ctx.files, cfg.design_roots):
        text, tree = ctx.sources.text(rel), ctx.sources.tree(rel)
        if text is None or tree is None:
            continue
        lines = len(text.splitlines())
        if lines > limit:
            findings.append(Finding("QD001", rel, 1, f"{lines} lines (soft limit {limit})", weight=math.ceil((lines - limit) / step)))
        for fn in function_metrics(tree):
            if fn.length > cfg.function_line_limit:
                findings.append(Finding("QD002", rel, fn.line, f"{fn.qualname} is {fn.length} lines (limit {cfg.function_line_limit})"))
        if under(rel, cfg.shared_state_roots):
            for line, name in module_mutable_globals(tree):
                findings.append(Finding("QD003", rel, line, f"module-level '{name}' is mutated from functions; give the state an owner"))
            # The same roots: code that lives as long as the bot, where growth adds up.
            for line, message in growth.findings(tree, outside):
                findings.append(Finding("QD004", rel, line, message))
    return findings


def cyclomatic(func: ast.AST) -> int:
    """Decision points + 1, as mccabe counts them; nested defs score on their own."""
    score = 1
    stack = list(ast.iter_child_nodes(func))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.match_case)):
            score += 1
        elif isinstance(node, ast.BoolOp):
            score += len(node.values) - 1
        elif isinstance(node, ast.comprehension):
            score += 1 + len(node.ifs)
        stack.extend(ast.iter_child_nodes(node))
    return score


def function_metrics(tree: ast.AST) -> list[FunctionInfo]:
    out: list[FunctionInfo] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = prefix + child.name
                a = child.args
                n_args = len(a.posonlyargs) + len(a.args) + len(a.kwonlyargs)
                out.append(FunctionInfo(qualname, child.lineno, child.end_lineno or child.lineno, cyclomatic(child), n_args))
                visit(child, qualname + ".")
            elif isinstance(child, ast.ClassDef):
                visit(child, prefix + child.name + ".")
            else:
                visit(child, prefix)

    visit(tree, "")
    return out


def module_mutable_globals(tree: ast.Module) -> Iterator[tuple[int, str]]:
    """Module-level containers that a function mutates in place: state shared by every caller.

    What counts is the mutation, not the name: a lookup table only read is
    fine in any case, and an UPPER_CASE dict written from a function is not
    a constant.
    """
    containers: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if _is_mutable(value):
            for target in targets:
                if isinstance(target, ast.Name) and not target.id.startswith("__"):
                    containers.setdefault(target.id, node.lineno)
    mutated: set[str] = set()
    for func in ast.walk(tree):
        if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            mutated |= _mutated_globals(func, containers.keys() - _local_names(func))
    for name in sorted(mutated, key=containers.__getitem__):
        yield containers[name], name


_MUTATORS = frozenset({
    "append", "extend", "insert", "remove", "pop", "popitem", "clear", "update", "setdefault",
    "add", "discard", "difference_update", "intersection_update", "symmetric_difference_update",
    "appendleft", "extendleft", "popleft", "sort", "reverse",
})


def _local_names(func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Names the function binds itself, so a same-named local is not the module's."""
    declared = {n for node in ast.walk(func) if isinstance(node, (ast.Global, ast.Nonlocal)) for n in node.names}
    args = func.args
    bound = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    bound |= {a.arg for a in (args.vararg, args.kwarg) if a}
    for node in ast.walk(func):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
    return bound - declared


def _mutated_globals(func: ast.FunctionDef | ast.AsyncFunctionDef, names: set[str]) -> set[str]:
    def base(expr: ast.expr) -> str | None:
        return expr.id if isinstance(expr, ast.Name) and expr.id in names else None

    found = set()
    for node in ast.walk(func):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            found |= {n for t in targets if isinstance(t, ast.Subscript) and (n := base(t.value))}
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _MUTATORS:
            if name := base(node.func.value):
                found.add(name)
    return found


def _is_mutable(value: ast.expr) -> bool:
    if isinstance(value, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)):
        return True
    return isinstance(value, ast.Call) and dotted(value.func).rpartition(".")[2] in _MUTABLE_CALLS
