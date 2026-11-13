"""Where values go inside a function (QF).

  QF001  untrusted data reaches a dangerous call: a value from a configured
         source (input(), sys.argv, sys.stdin, a requests/httpx response,
         socket.recv(), or parameters whose
         names match [flow] taint_parameters) flows, through assignments,
         f-strings, concatenation, containers and calls, into a sink such as
         eval(), os.system(), subprocess(..., shell=True), pickle.loads() or the
         query argument of cursor.execute(), with no sanitizer (int(),
         shlex.quote(), ...) on the way
  QF002  a resource (connection, socket, executor, process, temporary file)
         created in a function and not closed on every path: neither in a
         `with`, nor closed in a `finally`, nor handed to anything else

QF001 is intraprocedural, plus one summary: a function of the same module
whose return value comes from a source is a source itself. ruff's S rules
flag the sinks alone; this reports only a sink that a source reaches. QF002
leaves open() to ruff's SIM115, and anything stored on self, at module level,
returned, or passed to another call, since its owner may close it out of sight.
"""
from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from quality.astutil import canonical, name_matches
from quality.checks.model import Function, ModuleModel, walk_scope
from quality.rules import Finding
from quality.sources import python_files, under

if TYPE_CHECKING:
    from quality.config import Config
    from quality.runner import RunContext

_CLOSERS = frozenset({"close", "shutdown", "terminate", "kill", "cleanup", "wait", "communicate", "__exit__"})
# Popen keywords that start a child meant to outlive this process, or hide what was passed.
_DETACH = frozenset({"start_new_session", "process_group", "creationflags", "preexec_fn"})
_GROWS = frozenset({"append", "extend", "insert", "add", "update", "setdefault", "appendleft", "extendleft"})


@dataclass(frozen=True)
class Settings:
    sources: tuple[str, ...]
    sinks: tuple[str, ...]
    sanitizers: tuple[str, ...]
    taint_parameters: str
    resource_factories: tuple[str, ...]

    @classmethod
    def of(cls, cfg: Config) -> Settings:
        return cls(cfg.taint_sources, cfg.taint_sinks, cfg.taint_sanitizers, cfg.taint_parameters,
                   cfg.resource_factories)


def roots(cfg: Config) -> tuple[str, ...]:
    return cfg.flow_roots or tuple(r for r in cfg.python_roots if r not in cfg.test_roots)


def run(ctx: RunContext) -> list[Finding]:
    cfg = ctx.cfg
    settings = Settings.of(cfg)
    findings: list[Finding] = []
    for rel in python_files(ctx.files, roots(cfg)):
        if under(rel, cfg.test_roots):
            continue
        tree = ctx.sources.tree(rel)
        if tree is not None:
            findings.extend(Finding(rule, rel, line, msg) for rule, line, msg in check_module(tree, settings))
    return findings


def check_module(tree: ast.Module, settings: Settings) -> Iterator[tuple[str, int, str]]:
    model = ModuleModel(tree)
    yield from Taint(model, settings).findings()
    yield from _resources(model, settings)


# ---------------------------------------------------------------------------
# QF001: taint
# ---------------------------------------------------------------------------

def _sink_spec(entry: str) -> tuple[str, bool]:
    """'subprocess.run@shell' -> ('subprocess.run', True): a sink only with shell=True."""
    name, _, flag = entry.partition("@")
    return name, flag == "shell"


def _shell_true(call: ast.Call) -> bool:
    return any(k.arg == "shell" and not (isinstance(k.value, ast.Constant) and not k.value.value)
               for k in call.keywords)


class Taint:
    def __init__(self, model: ModuleModel, settings: Settings) -> None:
        self.model = model
        self.settings = settings
        self.params = re.compile(settings.taint_parameters) if settings.taint_parameters else None
        self.sinks = [_sink_spec(s) for s in settings.sinks]
        self.returns_source: dict[str, str] = {}
        for _round in range(3):  # helpers that return a source, and helpers of those
            before = dict(self.returns_source)
            for fn in model.functions.values():
                origin = self._scan(fn, report=None)
                if origin:
                    self.returns_source[fn.qual] = origin
            if before == self.returns_source:
                break

    def findings(self) -> Iterator[tuple[str, int, str]]:
        found: list[tuple[str, int, str]] = []
        for fn in self.model.functions.values():
            self._scan(fn, report=found)
        seen: set[tuple[int, str]] = set()
        for rule, line, msg in sorted(found, key=lambda f: f[1]):
            sink = msg.partition(" gets ")[0]  # a loop walked twice may name another origin
            if (line, sink) not in seen:
                seen.add((line, sink))
                yield rule, line, msg

    def _scan(self, fn: Function, report: list | None) -> str | None:
        """Walk fn in source order; returns where its return value comes from, if a source."""
        tainted: dict[str, str] = {}
        if self.params:
            args = fn.node.args
            for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
                if self.params.search(arg.arg):
                    tainted[arg.arg] = f"parameter {arg.arg}"
        returned: list[str] = []
        self._block(fn.node.body, fn, tainted, returned, report)
        return returned[0] if returned else None

    def _block(self, stmts: list[ast.stmt], fn: Function, tainted: dict[str, str], returned: list[str],
               report: list | None) -> None:
        """Source order, with a clean reassignment clearing a name.

        The two arms of an if are walked apart and joined, so a name clean in
        one arm and tainted in the other stays tainted. A loop body is walked
        twice, so what its later lines taint reaches its earlier ones.
        """
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue  # its own scope, scanned as its own function
            self._statement(stmt, fn, tainted, returned)
            if report is not None:
                self._sinks(stmt, fn, tainted, report)
            if isinstance(stmt, ast.If):
                other = dict(tainted)
                self._block(stmt.body, fn, tainted, returned, report)
                self._block(stmt.orelse, fn, other, returned, report)
                for name, origin in other.items():
                    tainted.setdefault(name, origin)
                continue
            loops = 2 if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)) else 1
            for _pass in range(loops):
                self._nested(stmt, fn, tainted, returned, report)

    def _nested(self, stmt: ast.stmt, fn: Function, tainted: dict[str, str], returned: list[str],
                report: list | None) -> None:
        for _name, value in ast.iter_fields(stmt):
            if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                self._block(value, fn, tainted, returned, report)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, (ast.ExceptHandler, ast.match_case)):
                        self._block(item.body, fn, tainted, returned, report)

    def _flows(self, stmt: ast.stmt) -> list[tuple[ast.AST | None, list[ast.AST]]]:
        """(value, targets it is bound to) for each binding a statement makes."""
        if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and stmt.value is not None:
            return [(stmt.value, stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target])]
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            return [(stmt.iter, [stmt.target])]
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            return [(i.context_expr, [i.optional_vars]) for i in stmt.items if i.optional_vars is not None]
        call = stmt.value if isinstance(stmt, ast.Expr) else None
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr in _GROWS
                and isinstance(call.func.value, ast.Name)):  # box.append(value) taints box
            return [(arg, [call.func.value]) for arg in call.args]
        return []

    def _statement(self, stmt: ast.stmt, fn: Function, tainted: dict[str, str], returned: list[str]) -> None:
        # `x = clean` replaces x; `x += clean` and `box.append(clean)` keep what was there.
        replaces = isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.For, ast.AsyncFor, ast.With, ast.AsyncWith))
        for value, targets in self._flows(stmt):
            origin = self.origin(value, fn, tainted)
            for target in targets:
                whole = isinstance(target, (ast.Name, ast.Tuple, ast.List, ast.Starred))
                # box[i] = v and box.attr = v put v into box; they do not replace box.
                names = [n.id for n in ast.walk(target) if isinstance(n, ast.Name)] if whole else _root(target)
                for name in names:
                    if origin and replaces and whole:
                        tainted[name] = origin
                    elif origin:
                        tainted.setdefault(name, origin)
                    elif replaces and whole:
                        tainted.pop(name, None)
        if isinstance(stmt, ast.Return) and stmt.value is not None:
            # Only a real source makes the function one; a tainted parameter is its caller's business.
            origin = self.origin(stmt.value, fn, tainted)
            if origin and not origin.startswith("parameter "):
                returned.append(origin)

    def origin(self, expr: ast.AST | None, fn: Function, tainted: dict[str, str]) -> str | None:
        """Where a tainted value in expr comes from, or None if it is clean."""
        if expr is None or isinstance(expr, (ast.Constant, ast.Compare, ast.Lambda)):
            return None
        if isinstance(expr, ast.Name):
            if expr.id in tainted:
                return tainted[expr.id]
            return self._source_name(expr)
        if isinstance(expr, (ast.Attribute, ast.Subscript)):
            return self._source_name(expr) or self.origin(expr.value, fn, tainted)
        if isinstance(expr, ast.Call):
            return self._call_origin(expr, fn, tainted)
        for child in ast.iter_child_nodes(expr):
            if isinstance(child, (ast.expr, ast.comprehension, ast.keyword, ast.FormattedValue)):
                found = self.origin(child, fn, tainted)
                if found:
                    return found
        return None

    def _source_name(self, expr: ast.AST) -> str | None:
        name = canonical(expr, self.model.aliases)
        return f"{name} (line {expr.lineno})" if name_matches(name, self.settings.sources) else None

    def _call_origin(self, call: ast.Call, fn: Function, tainted: dict[str, str]) -> str | None:
        name = canonical(call.func, self.model.aliases)
        if name_matches(name, self.settings.sanitizers):
            return None
        if name_matches(name, self.settings.sources):
            return f"{name}() (line {call.lineno})"
        callee = self.model.resolve(call.func, fn)
        if callee in self.returns_source:
            return f"{callee}() (line {call.lineno}), which returns {self.returns_source[callee]}"
        if isinstance(call.func, ast.Attribute):
            found = self.origin(call.func.value, fn, tainted)
            if found:
                return found
        for arg in [*call.args, *(k.value for k in call.keywords)]:
            found = self.origin(arg, fn, tainted)
            if found:
                return found
        return None

    def _sinks(self, stmt: ast.stmt, fn: Function, tainted: dict[str, str], report: list) -> None:
        for node in _own_nodes(stmt):
            if not isinstance(node, ast.Call):
                continue
            name = canonical(node.func, self.model.aliases)
            for sink, needs_shell in self.sinks:
                if not name_matches(name, (sink,)) or (needs_shell and not _shell_true(node)):
                    continue
                first = node.args[0] if node.args else (node.keywords[0].value if node.keywords else None)
                origin = self.origin(first, fn, tainted)
                if origin:
                    report.append(("QF001", node.lineno, f"{name}() gets data from {origin} with no sanitizer"))


def _root(target: ast.AST) -> list[str]:
    """The name a subscript or attribute target hangs from: ['box'] for box.items[i]."""
    while isinstance(target, (ast.Subscript, ast.Attribute, ast.Starred)):
        target = target.value
    return [target.id] if isinstance(target, ast.Name) else []


def _own_nodes(stmt: ast.stmt) -> list[ast.AST]:
    """The nodes of one statement, without the statements nested in it (they are visited on their own)."""
    out: list[ast.AST] = []
    stack: list[ast.AST] = [stmt]
    while stack:
        node = stack.pop()
        out.append(node)
        for _name, value in ast.iter_fields(node):
            items = value if isinstance(value, list) else [value]
            for item in items:
                if isinstance(item, ast.AST) and not isinstance(item, (ast.stmt, ast.ExceptHandler, ast.match_case)) \
                        and not isinstance(item, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef)):
                    stack.append(item)
    return out


# ---------------------------------------------------------------------------
# QF002: resources
# ---------------------------------------------------------------------------

def _resources(model: ModuleModel, settings: Settings) -> Iterator[tuple[str, int, str]]:
    for fn in model.functions.values():
        parents = {child: node for node in walk_scope(fn.node) for child in ast.iter_child_nodes(node)}
        for node in fn.node.body:
            parents.setdefault(node, fn.node)
        for node in walk_scope(fn.node):
            if not isinstance(node, ast.Call):
                continue
            name = canonical(node.func, model.aliases)
            if name_matches(name, settings.resource_factories) and not _detached(name, node):
                verdict = _fate(node, parents, fn, model, process=name.endswith("Popen"))
                if verdict:
                    yield "QF002", node.lineno, f"{name}() {verdict}"


def _detached(name: str, call: ast.Call) -> bool:
    """A process started to outlive this one (its own session or group), or with options not visible here."""
    if not name.endswith("Popen"):
        return False
    return any(k.arg is None or k.arg in _DETACH for k in call.keywords)


def _fate(call: ast.Call, parents: dict[ast.AST, ast.AST], fn: Function, model: ModuleModel,
          process: bool = False) -> str | None:
    """Why this resource can be left open, or None when something closes or owns it."""
    parent = parents.get(call)
    if isinstance(parent, ast.withitem):
        return None
    if isinstance(parent, ast.Attribute) and parent.value is call:
        outer = parents.get(parent)
        if isinstance(outer, ast.Call) and outer.func is parent and parent.attr in _CLOSERS:
            return None
        return "is used inline and never closed (bind it in a with block)"
    target = (parent.targets[0] if isinstance(parent, ast.Assign) and len(parent.targets) == 1
              else parent.target if isinstance(parent, ast.AnnAssign) else None)
    if isinstance(target, ast.Name) and isinstance(parent, (ast.Assign, ast.AnnAssign)):
        name = target.id
        if name not in fn.local:
            return None  # a global: it lives on purpose
        return _named_fate(name, parent, parents, fn, process)
    if isinstance(parent, ast.Expr):
        return "is created and dropped without being closed"
    return None  # returned, passed on, stored on self or in a container: its owner closes it


def _named_fate(name: str, assign: ast.stmt, parents: dict[ast.AST, ast.AST], fn: Function,
                process: bool = False) -> str | None:
    """How a resource bound to a local name ends. A process is done with once
    it is waited for or killed anywhere: an exception before that leaves a
    child running, which no finally would stop either."""
    closed_safely = closed = False
    for node in walk_scope(fn.node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and _mentions(node, name):
            return None  # a closure holds it
        if not (isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load)):
            continue
        use = parents.get(node)
        if _inside_return(node, parents):
            return None  # it, or something reading from it, goes back to the caller
        if isinstance(use, ast.Attribute) and use.value is node:
            call = parents.get(use)
            if isinstance(call, ast.Call) and call.func is use and use.attr in _CLOSERS:
                closed = True
                closed_safely = closed_safely or process or _in_finally(call, parents)
            elif use.attr in _CLOSERS:
                return None  # atexit.register(conn.close), stack.callback(conn.close): closed later
            continue
        if isinstance(use, (ast.withitem, ast.Return, ast.Yield, ast.Call, ast.keyword, ast.Assign,
                            ast.Tuple, ast.List, ast.Dict, ast.Set, ast.Starred, ast.YieldFrom)):
            return None  # managed, or handed to something else that may close it
    if closed_safely:
        return None
    if closed:
        return f"(line {assign.lineno}) is closed only if nothing raises first (use with, or close it in finally)"
    return f"(line {assign.lineno}) is never closed"


def _inside_return(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    """Whether the resource, or a handle made from it (`zf.open(name)`), goes back to the caller.

    `conn.execute(q).fetchall()` returns data read through it, not a handle:
    a result used further (`.fetchall()`) leaves the resource behind.
    """
    while node in parents and not isinstance(node, ast.stmt):
        parent = parents[node]
        if isinstance(parent, ast.Attribute) and isinstance(node, ast.Call):
            return False
        if isinstance(parent, (ast.Return, ast.Yield, ast.YieldFrom)):
            return True
        node = parent
    return False


def _mentions(scope: ast.AST, name: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(scope))


def _in_finally(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    child = node
    while child in parents:
        parent = parents[child]
        if isinstance(parent, ast.Try) and any(child is stmt for stmt in parent.finalbody):
            return True
        child = parent
    return False
