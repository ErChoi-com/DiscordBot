"""One module's functions, locks and calls, as the concurrency and flow checks see them.

Everything comes from the module's own source, so it holds for any program:

  - a function is every def, keyed by its qualified name ('C.m', 'f.<locals>.g');
  - a lock is a module name or a self attribute assigned from a Lock, RLock,
    Condition, Semaphore or BoundedSemaphore factory (threading, asyncio,
    multiprocessing), or any expression whose text matches the configured
    lock-name pattern (a lock passed in as a parameter, say);
  - the locks held at a node are the `with lock:` blocks around it, plus a
    `lock.acquire()` followed by a try whose finally releases it;
  - the locks held on entry to a function are the ones every in-module caller
    holds at the call. A function nothing in the module calls, or that is used
    as a value (a callback, a thread target, a decorator's subject), holds
    none. A name matching the configured suffix (default `_locked`) declares
    that its callers hold a lock.

What it cannot see -- a caller in another module, a lock reached through an
alias -- it treats as "no lock held", so the checks that rely on it report
leads to read, never proofs.
"""
from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from quality.astutil import canonical, dotted, import_aliases

FnNode = ast.FunctionDef | ast.AsyncFunctionDef
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
LOCK_FACTORIES = {"Lock": "lock", "RLock": "rlock", "Condition": "condition",
                  "Semaphore": "semaphore", "BoundedSemaphore": "semaphore"}
_LOCK_MODULES = ("threading", "asyncio", "multiprocessing")
_NOT_ENTRY_DECORATORS = frozenset({"staticmethod", "classmethod"})
# Stands for "some lock the caller holds" in a function named *_locked.
ANY_LOCK = "*"


@dataclass
class Function:
    qual: str
    node: FnNode
    cls: str | None
    self_name: str | None
    local: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class Lock:
    key: str
    kind: str
    line: int


def _first_arg(fn: FnNode) -> str | None:
    args = fn.args.posonlyargs + fn.args.args
    decorated = {dotted(d) for d in fn.decorator_list}
    return args[0].arg if args and not decorated & _NOT_ENTRY_DECORATORS else None


def local_names(fn: FnNode) -> set[str]:
    """Names a function binds itself, less those it declares global or nonlocal."""
    declared = {n for node in walk_scope(fn) if isinstance(node, (ast.Global, ast.Nonlocal)) for n in node.names}
    args = fn.args
    bound = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if a}
    for node in walk_scope(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not fn:
            bound.add(node.name)
    return bound - declared


def _is_main_guard(stmt: ast.stmt) -> bool:
    """`if __name__ == "__main__":` -- what runs there is the program, not set-up."""
    return isinstance(stmt, ast.If) and any(isinstance(n, ast.Name) and n.id == "__name__" for n in ast.walk(stmt.test))


def walk_scope(root: ast.AST) -> Iterator[ast.AST]:
    """Every node under root that runs in root's own scope (nested defs, lambdas and classes are left out)."""
    stack = list(ast.iter_child_nodes(root))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _SCOPES):
            stack.extend(ast.iter_child_nodes(node))


def module_level_names(tree: ast.Module) -> set[str]:
    names = set()
    for node in walk_scope(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return names


class ModuleModel:
    def __init__(self, tree: ast.Module, lock_pattern: str = "", locked_suffix: str = "") -> None:
        self.tree = tree
        self.aliases = import_aliases(tree)
        self.lock_pattern = re.compile(lock_pattern) if lock_pattern else None
        self.locked_suffix = re.compile(locked_suffix) if locked_suffix else None
        self.module_names = module_level_names(tree)
        self.classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        self.functions: dict[str, Function] = {}
        self._index(tree, "", None, None)
        self.locks: dict[str, Lock] = {}
        self._aliases_of_lock: dict[str, str] = {}
        self._find_locks()
        self._held: dict[str, list[tuple[ast.AST, frozenset[str]]]] = {}
        self.acquires: dict[str, list[tuple[str, frozenset[str], int]]] = {}
        self.sites: dict[str, list[tuple[str, frozenset[str], int]]] = {}
        self.entry: dict[str, frozenset[str]] = {}
        self._calls()
        self._propagate()

    # -- index ---------------------------------------------------------------

    def _index(self, node: ast.AST, prefix: str, cls: str | None, self_name: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                self._index(child, f"{prefix}{child.name}.", child.name, None)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = prefix + child.name
                if qual in self.functions:
                    qual = f"{qual}@{child.lineno}"
                me = _first_arg(child) if isinstance(node, ast.ClassDef) else self_name
                self.functions[qual] = Function(qual, child, cls, me, local_names(child))
                self._index(child, f"{qual}.<locals>.", cls, me)
            else:
                self._index(child, prefix, cls, self_name)

    # -- names ---------------------------------------------------------------

    def state_key(self, expr: ast.AST, fn: Function | None) -> str | None:
        """'X' for a module name, 'C.X' for self.X in class C, else None."""
        if isinstance(expr, ast.Name):
            if expr.id in self.module_names and (fn is None or expr.id not in fn.local):
                return expr.id
            return None
        if (isinstance(expr, ast.Attribute) and fn is not None and fn.self_name and fn.cls
                and isinstance(expr.value, ast.Name) and expr.value.id == fn.self_name):
            return f"{fn.cls}.{expr.attr}"
        return None

    def lock_key(self, expr: ast.AST, fn: Function | None) -> str | None:
        key = self.state_key(expr, fn)
        if key in self.locks:
            return self._aliases_of_lock.get(key, key)
        text = dotted(expr)
        if self.lock_pattern and text and self.lock_pattern.search(text):
            return key or text
        return None

    def lock_kind(self, key: str) -> str:
        lock = self.locks.get(key)
        return lock.kind if lock else "named"

    def _lock_factory(self, value: ast.AST | None) -> str | None:
        if not isinstance(value, ast.Call):
            return None
        name = canonical(value.func, self.aliases)
        module, _, last = name.rpartition(".")
        if last in LOCK_FACTORIES and (module in _LOCK_MODULES or not module):
            return LOCK_FACTORIES[last]
        return None

    def _bindings(self) -> list[tuple[ast.AST, ast.Call, Function | None]]:
        """(target, call) for module names and self attributes assigned from a call."""
        out: list[tuple[ast.AST, ast.Call, Function | None]] = []
        for node in walk_scope(self.tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                out += [(t, node.value, None) for t in node.targets]
        for fn in self.functions.values():
            for node in walk_scope(fn.node):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                    out += [(t, node.value, fn) for t in node.targets if isinstance(t, ast.Attribute)]
        return out

    def _find_locks(self) -> None:
        bindings = self._bindings()
        for target, call, fn in bindings:
            kind = self._lock_factory(call)
            key = self.state_key(target, fn)
            if kind and key:
                self.locks.setdefault(key, Lock(key, kind, call.lineno))
        self._class_locks()
        for target, call, fn in bindings:
            key = self.state_key(target, fn)
            if key and self.locks.get(key, Lock("", "", 0)).kind == "condition" and call.args:
                under = self.lock_key(call.args[0], fn)
                if under and under != key:
                    self._aliases_of_lock[key] = under

    def _class_locks(self) -> None:
        """A lock in a class body is shared by every instance and read as self.X."""
        for cls in (n for n in ast.walk(self.tree) if isinstance(n, ast.ClassDef)):
            for stmt in cls.body:
                if not (isinstance(stmt, ast.Assign) and (kind := self._lock_factory(stmt.value))):
                    continue
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        key = f"{cls.name}.{target.id}"
                        self.locks.setdefault(key, Lock(key, kind, stmt.lineno))

    # -- locks held ----------------------------------------------------------

    def held(self, fn: Function) -> list[tuple[ast.AST, frozenset[str]]]:
        """Every node in fn's own scope with the locks held there by fn itself."""
        if fn.qual not in self._held:
            out: list[tuple[ast.AST, frozenset[str]]] = []
            self.acquires[fn.qual] = []
            self._visit_list(fn.node.body, fn, frozenset(), out)
            self._held[fn.qual] = out
        return self._held[fn.qual]

    def effective(self, fn: Function, held: frozenset[str]) -> frozenset[str]:
        return held | self.entry.get(fn.qual, frozenset())

    def _visit_list(self, stmts: list[ast.stmt], fn: Function, held: frozenset[str], out: list) -> None:
        pending: str | None = None
        for stmt in stmts:
            if isinstance(stmt, ast.Try) and pending and self._releases(stmt.finalbody, pending, fn):
                self._visit_try(stmt, fn, held, pending, out)
                pending = None
                continue
            pending = self._acquired_by(stmt, fn)
            if pending:
                self.acquires[fn.qual].append((pending, held, stmt.lineno))
            self._visit(stmt, fn, held, out)

    def _visit_try(self, stmt: ast.Try, fn: Function, held: frozenset[str], key: str, out: list) -> None:
        out.append((stmt, held))
        self._visit_list(stmt.body, fn, held | {key}, out)
        for handler in stmt.handlers:
            self._visit(handler, fn, held | {key}, out)
        self._visit_list(stmt.orelse, fn, held | {key}, out)
        self._visit_list(stmt.finalbody, fn, held, out)

    def _acquired_by(self, stmt: ast.stmt, fn: Function) -> str | None:
        call = stmt.value if isinstance(stmt, ast.Expr) else None
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "acquire" and not call.args and not call.keywords):
            return self.lock_key(call.func.value, fn)
        return None

    def _releases(self, body: list[ast.stmt], key: str, fn: Function) -> bool:
        for stmt in body:
            for node in ast.walk(stmt):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "release" and self.lock_key(node.func.value, fn) == key):
                    return True
        return False

    def _visit(self, node: ast.AST, fn: Function, held: frozenset[str], out: list) -> None:
        out.append((node, held))
        if isinstance(node, _SCOPES):
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            inner = held
            for item in node.items:
                self._visit(item, fn, inner, out)
                key = self.lock_key(item.context_expr, fn)
                if key:
                    self.acquires[fn.qual].append((key, inner, node.lineno))
                    inner = inner | {key}
            self._visit_list(node.body, fn, inner, out)
            return
        for _name, value in ast.iter_fields(node):
            if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                self._visit_list(value, fn, held, out)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        self._visit(item, fn, held, out)
            elif isinstance(value, ast.AST):
                self._visit(value, fn, held, out)

    # -- calls ---------------------------------------------------------------

    def resolve(self, expr: ast.AST, fn: Function | None) -> str | None:
        """The qualified name of the module's own function an expression names, if any."""
        if isinstance(expr, ast.Name):
            scope = fn.qual if fn else ""
            while scope:
                candidate = f"{scope}.<locals>.{expr.id}"
                if candidate in self.functions:
                    return candidate
                scope = scope.rpartition(".<locals>.")[0]
            if expr.id in self.functions and (fn is None or expr.id not in fn.local):
                return expr.id
            return None
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            owner = expr.value.id
            if fn is not None and fn.self_name == owner and fn.cls:
                owner = fn.cls
            if owner in self.classes:
                qual = f"{owner}.{expr.attr}"
                return qual if qual in self.functions else None
        return None

    def _calls(self) -> None:
        called: set[int] = set()
        for fn in self.functions.values():
            for node, held in self.held(fn):
                if isinstance(node, ast.Call):
                    callee = self.resolve(node.func, fn)
                    if callee:
                        self.sites.setdefault(callee, []).append((fn.qual, held, node.lineno))
                        called.add(id(node.func))
        # Functions the module body itself calls at import time (they also count
        # as used as values below: those calls hold no lock).
        self.module_calls: set[str] = set()
        script = {id(n) for top in self.tree.body if _is_main_guard(top) for n in ast.walk(top)}
        for node in walk_scope(self.tree):
            if isinstance(node, ast.Call) and id(node) not in script:
                callee = self.resolve(node.func, None)
                if callee:
                    self.module_calls.add(callee)
                    called.add(id(node.func))
        self.passed: set[str] = set()  # handed out as a value (a callback, a thread target, ...)
        self.used_as_value: set[str] = set(self.module_calls)
        for fn in [None, *self.functions.values()]:
            for node in walk_scope(fn.node if fn else self.tree):
                if (isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load)
                        and id(node) not in called):
                    qual = self.resolve(node, fn)
                    if qual:
                        self.used_as_value.add(qual)
                        self.passed.add(qual)
        for fn in self.functions.values():
            if any(dotted(d.func if isinstance(d, ast.Call) else d) not in _NOT_ENTRY_DECORATORS
                   for d in fn.node.decorator_list):
                self.used_as_value.add(fn.qual)
                self.passed.add(fn.qual)

    def setup_only(self, setup_names: frozenset[str]) -> set[str]:
        """Functions that run only while an object or the module is being built.

        A helper called only from __init__ (or the like), or only from the
        module body at import time, runs before any other thread can see the
        state it fills, so its writes need no lock.
        """
        out = {q for q, fn in self.functions.items() if fn.node.name in setup_names}
        grown = True
        while grown:
            grown = False
            for qual, fn in self.functions.items():
                # Public functions may be called again later from anywhere.
                if qual in out or qual in self.passed or not fn.node.name.startswith("_"):
                    continue
                callers = {c for c, _h, _l in self.sites.get(qual, ())}
                if (callers or qual in self.module_calls) and callers <= out:
                    out.add(qual)
                    grown = True
        return out

    def _propagate(self) -> None:
        """Greatest fixed point of: entry(f) = the locks held at every in-module call of f."""
        fixed: dict[str, frozenset[str]] = {}
        for qual, fn in self.functions.items():
            if self.locked_suffix and self.locked_suffix.search(fn.node.name):
                fixed[qual] = frozenset({ANY_LOCK})
            elif qual in self.used_as_value or not any(c != qual for c, _h, _l in self.sites.get(qual, ())):
                fixed[qual] = frozenset()
        entry: dict[str, frozenset[str] | None] = {q: fixed.get(q) for q in self.functions}
        for _round in range(len(self.functions) + 1):
            changed = False
            for qual in self.functions:
                if qual in fixed:
                    continue
                acc: frozenset[str] | None = None
                for caller, held, _line in self.sites.get(qual, ()):
                    caller_entry = entry.get(caller)
                    if caller == qual or caller_entry is None:
                        continue
                    here = held | caller_entry
                    acc = here if acc is None else acc & here
                if acc is not None and acc != entry[qual]:
                    entry[qual] = acc
                    changed = True
            if not changed:
                break
        self.entry = {q: (e if e is not None else frozenset()) for q, e in entry.items()}
