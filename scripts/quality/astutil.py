"""AST helpers shared by more than one check."""
from __future__ import annotations

import ast
from collections.abc import Iterator


def dotted(node: ast.AST) -> str:
    """'a.b.c' for a Name/Attribute chain, '' for anything else."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ""
    parts.append(node.id)
    return ".".join(reversed(parts))


def _is_type_checking(test: ast.expr) -> bool:
    return dotted(test).rpartition(".")[2] == "TYPE_CHECKING"


def runtime_imports(tree: ast.AST) -> Iterator[tuple[int, int, str, tuple[str, ...]]]:
    """(line, level, module, names) for every import that runs, at any depth.

    Imports under ``if TYPE_CHECKING:`` exist for annotations only and are skipped.
    """
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.If) and _is_type_checking(node.test):
            stack.extend(node.orelse)
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, 0, alias.name, ()
        elif isinstance(node, ast.ImportFrom):
            yield node.lineno, node.level, node.module or "", tuple(a.name for a in node.names)
        stack.extend(ast.iter_child_nodes(node))


def has_decorator(func: ast.AST, name: str) -> bool:
    """Whether a def carries @name or @name(...)."""
    return any(dotted(d.func if isinstance(d, ast.Call) else d) == name for d in getattr(func, "decorator_list", ()))


def param_default(args: ast.arguments, name: str) -> tuple[bool, ast.expr | None]:
    """(has the parameter, its default or None)."""
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    for arg, default in zip(positional, defaults, strict=True):
        if arg.arg == name:
            return True, default
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        if arg.arg == name:
            return True, default
    return False, None
