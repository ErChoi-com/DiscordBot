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


def import_aliases(tree: ast.AST) -> dict[str, str]:
    """Local name -> the dotted name it was imported as ('np' -> 'numpy', 'sleep' -> 'time.sleep')."""
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    out[alias.asname] = alias.name
                else:
                    head = alias.name.partition(".")[0]
                    out.setdefault(head, head)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                out[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return out


def canonical(node: ast.AST, aliases: dict[str, str]) -> str:
    """The dotted name of a Name/Attribute chain with its first part resolved through the imports."""
    name = dotted(node)
    if not name:
        return ""
    head, dot, rest = name.partition(".")
    full = aliases.get(head)
    return f"{full}{dot}{rest}" if full else name


def name_matches(name: str, patterns: tuple[str, ...] | frozenset[str]) -> bool:
    """'time.sleep' matches 'time.sleep'; '*.execute' matches any 'x.execute' and 'execute'."""
    if not name:
        return False
    for pattern in patterns:
        if pattern.startswith("*."):
            if name == pattern[2:] or name.endswith(pattern[1:]):
                return True
        elif name == pattern:
            return True
    return False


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
