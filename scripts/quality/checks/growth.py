"""Containers that only ever grow (QD004): the memory leak a garbage-collected language still has.

A dict on a long-lived object that methods add to and nothing removes from
holds every key it was ever given until the object dies. In a bot that runs
for weeks that is a leak, whatever the language. The seen-link list evicted
the wrong end for months because nothing looked at this.

What is checked, all from the source alone:
  - an attribute self.X set to a new container, which a method other than
    __init__ adds to (append, add, update, setdefault, x[k] = v, a defaultdict
    read), while nothing in the class removes from it (pop, clear, del, a
    reassignment outside __init__);
  - a module-level container that a function adds to and nothing removes from;
  - functools.cache, or lru_cache(maxsize=None), on a function or method.

It stays quiet whenever it cannot see the whole life of the container: one
passed to a call, aliased, returned, or reached from outside its class (any
other `.X` in the repo's code) may be trimmed out of sight. deque(maxlen=n)
is bounded. A container filled only in __init__ or at import is a table, not
a leak. What it reports is a lead to read, not a proof: a dict keyed by a
fixed set of channels grows only as far as that set, and then the line gets
a `# quality: allow QD004 (bounded by ...)` saying so.
"""
from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from quality.astutil import dotted

_CONTAINER_CALLS = frozenset({"dict", "list", "set", "defaultdict", "OrderedDict", "deque", "Counter"})
_GROW = frozenset({"append", "extend", "insert", "add", "update", "setdefault", "appendleft", "extendleft"})
_SHRINK = frozenset({
    "pop", "popitem", "clear", "remove", "discard", "popleft",
    "difference_update", "intersection_update", "symmetric_difference_update",
})
_READ_METHODS = frozenset({
    "get", "keys", "values", "items", "copy", "count", "index", "most_common", "elements", "total",
    "issubset", "issuperset", "isdisjoint", "union", "intersection", "difference",
    "__contains__", "__len__", "__iter__",
})
# Builtins that read a container and keep no hold on it.
_PURE_CALLS = frozenset({
    "len", "list", "sorted", "set", "frozenset", "tuple", "dict", "iter", "any", "all", "sum",
    "min", "max", "enumerate", "zip", "reversed", "bool", "str", "repr", "isinstance",
})
_GROW_AUG = (ast.BitOr, ast.Add)


@dataclass
class _Life:
    """What the code does to one container over its life."""

    line: int
    defaultdict: bool
    grown_in: set[str] = field(default_factory=set)
    shrinks: bool = False
    escapes: bool = False

    def leaks(self, filled_once: str) -> bool:
        return bool(self.grown_in - {filled_once}) and not self.shrinks and not self.escapes


def findings(tree: ast.Module, outside: set[str]) -> Iterator[tuple[int, str]]:
    """(line, message) for every container in this module that only grows.

    `outside` is every attribute name the repo's code reaches through
    something other than `self`; a container with one of those names may be
    managed out of sight.
    """
    yield from _module_level(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            yield from _class_level(node, outside)
    yield from _unbounded_caches(tree)


def outside_attributes(trees: Iterable[ast.AST]) -> set[str]:
    names: set[str] = set()
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and not (isinstance(node.value, ast.Name) and node.value.id == "self"):
                names.add(node.attr)
    return names


def _new_container(value: ast.expr | None) -> tuple[bool, bool] | None:
    """(is_defaultdict, bounded) for an expression that builds a new container, else None."""
    if isinstance(value, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)):
        return False, False
    if isinstance(value, ast.Call):
        name = dotted(value.func).rpartition(".")[2]
        if name in _CONTAINER_CALLS:
            bounded = name == "deque" and (len(value.args) > 1 or any(k.arg == "maxlen" for k in value.keywords))
            return name == "defaultdict", bounded
    return None


def _parents(root: ast.AST) -> dict[ast.AST, ast.AST]:
    return {child: node for node in ast.walk(root) for child in ast.iter_child_nodes(node)}


def _record(use: ast.expr, parents: dict[ast.AST, ast.AST], life: _Life, where: str) -> None:
    """Classify one use of the container's expression (self.X, or the module name)."""
    parent = parents.get(use)
    if isinstance(parent, ast.Attribute) and parent.value is use:
        _record_method(parent, parents, life, where)
    elif isinstance(parent, ast.Subscript) and parent.value is use:
        if isinstance(parent.ctx, ast.Del) or (isinstance(parent.ctx, ast.Store) and isinstance(parent.slice, ast.Slice)):
            life.shrinks = True
        elif isinstance(parent.ctx, ast.Store) or life.defaultdict:
            life.grown_in.add(where)  # x[k] = v, x[k] += 1, or a defaultdict read that inserts k
    elif isinstance(parent, ast.AugAssign) and parent.target is use:
        if isinstance(parent.op, _GROW_AUG):
            life.grown_in.add(where)
        else:
            life.shrinks = True
    elif isinstance(parent, ast.Call) and use in parent.args:
        if not (isinstance(parent.func, ast.Name) and parent.func.id in _PURE_CALLS):
            life.escapes = True
    elif isinstance(parent, (ast.Compare, ast.BoolOp, ast.UnaryOp, ast.If, ast.While, ast.IfExp, ast.FormattedValue)):
        pass
    elif isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)) and parent.iter is use:
        pass
    elif isinstance(parent, ast.Delete):
        life.shrinks = True
    else:
        life.escapes = True  # returned, aliased, stored, yielded, passed by keyword: out of sight


def _record_method(attr: ast.Attribute, parents: dict[ast.AST, ast.AST], life: _Life, where: str) -> None:
    """Classify `x.name`: a call that grows, shrinks or only reads it, else an escape."""
    call = parents.get(attr)
    if not (isinstance(call, ast.Call) and call.func is attr):
        life.escapes = True  # a bound method kept for later
    elif attr.attr in _GROW:
        life.grown_in.add(where)
    elif attr.attr in _SHRINK:
        life.shrinks = True
    elif attr.attr not in _READ_METHODS:
        life.escapes = True


# ---------------------------------------------------------------------------
# self.X
# ---------------------------------------------------------------------------

def _methods(cls: ast.ClassDef) -> Iterator[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]]:
    for node in cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args.posonlyargs + node.args.args
            if args and not any(dotted(d) in ("staticmethod", "classmethod") for d in node.decorator_list):
                yield node, args[0].arg


def _is_self_attr(node: ast.AST, self_name: str) -> bool:
    return isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == self_name


def _class_level(cls: ast.ClassDef, outside: set[str]) -> Iterator[tuple[int, str]]:
    lives: dict[str, _Life] = {}
    for method, me in _methods(cls):
        for node in ast.walk(method):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                made = _new_container(node.value)
                for target in targets:
                    if isinstance(target, ast.Attribute) and _is_self_attr(target, me) and made and not made[1]:
                        lives.setdefault(target.attr, _Life(node.lineno, made[0]))
    lives = {name: life for name, life in lives.items() if name not in outside}
    if not lives:
        return
    for method, me in _methods(cls):
        parents = _parents(method)
        for node in ast.walk(method):
            if not (isinstance(node, ast.Attribute) and _is_self_attr(node, me) and node.attr in lives):
                continue
            life, parent = lives[node.attr], parents.get(node)
            if isinstance(parent, (ast.Assign, ast.AnnAssign)) and node in (
                    parent.targets if isinstance(parent, ast.Assign) else [parent.target]):
                if method.name != "__init__":
                    life.shrinks = True  # reset to a new value
                continue
            _record(node, parents, life, method.name)
    for name, life in sorted(lives.items(), key=lambda kv: kv[1].line):
        if life.leaks("__init__"):
            where = ", ".join(sorted(life.grown_in - {"__init__"}))
            yield life.line, f"self.{name} in {cls.name} only grows ({where} add to it, nothing removes)"


# ---------------------------------------------------------------------------
# module-level names
# ---------------------------------------------------------------------------

def _module_level(tree: ast.Module) -> Iterator[tuple[int, str]]:
    lives: dict[str, _Life] = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            made = _new_container(node.value)
            for target in targets:
                if isinstance(target, ast.Name) and made and not made[1] and not target.id.startswith("__"):
                    lives.setdefault(target.id, _Life(node.lineno, made[0]))
    if not lives:
        return
    parents = _parents(tree)
    owner = _enclosing_functions(tree)
    local = {fn: _locals(fn) for fn in set(owner.values())}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Name) and node.id in lives):
            continue
        fn = owner.get(node)
        if fn is not None and node.id in local[fn]:
            continue  # a local of the same name
        life, where = lives[node.id], getattr(fn, "name", "<lambda>") if fn is not None else "<module>"
        if isinstance(node.ctx, ast.Store):
            if fn is not None:
                life.shrinks = True  # global X; X = ... starts it again
            continue
        if isinstance(node.ctx, ast.Del):
            life.shrinks = True
            continue
        _record(node, parents, life, where)
    for name, life in sorted(lives.items(), key=lambda kv: kv[1].line):
        if life.leaks("<module>"):
            where = ", ".join(sorted(life.grown_in - {"<module>"}))
            yield life.line, f"module-level '{name}' only grows ({where} add to it, nothing removes)"


_Fn = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda


def _enclosing_functions(tree: ast.Module) -> dict[ast.AST, _Fn]:
    """The innermost function around each node; module-level nodes are left out."""
    owner: dict[ast.AST, _Fn] = {}

    def visit(node: ast.AST, fn: _Fn | None) -> None:
        for child in ast.iter_child_nodes(node):
            if fn is not None:
                owner[child] = fn
            visit(child, child if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) else fn)

    visit(tree, None)
    return owner


def _locals(fn: _Fn) -> set[str]:
    """Names fn binds itself (arguments and assignments), less those it declares global."""
    declared = {n for node in ast.walk(fn) if isinstance(node, (ast.Global, ast.Nonlocal)) for n in node.names}
    args = fn.args
    bound = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if a}
    bound |= {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    return bound - declared


# ---------------------------------------------------------------------------
# functools.cache and lru_cache(maxsize=None)
# ---------------------------------------------------------------------------

def _unbounded_caches(tree: ast.Module) -> Iterator[tuple[int, str]]:
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for deco in node.decorator_list:
            name = dotted(deco.func if isinstance(deco, ast.Call) else deco).rpartition(".")[2]
            unbounded = name == "cache" or (
                name == "lru_cache" and isinstance(deco, ast.Call) and any(
                    k.arg == "maxsize" and isinstance(k.value, ast.Constant) and k.value.value is None
                    for k in deco.keywords))
            if unbounded:
                yield deco.lineno, f"{node.name} has an unbounded cache (every distinct argument is kept forever)"
