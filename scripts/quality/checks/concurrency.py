"""Races, deadlocks and starvation that show in the source (QC).

  QC001  shared state changed under a lock in one place and with none in another
  QC002  a blocking call made while a lock is held: every thread that wants the
         lock waits behind the I/O
  QC003  a wait with no timeout (future.result(), thread.join(), event.wait(),
         queue.get(), ...): if the other side never finishes, neither does this
  QC004  two locks taken in opposite orders, or a plain Lock taken again by a
         thread that already holds it: a deadlock waiting for the right timing
  QC005  work running on an executor that waits for work it queued on the same
         executor: with every worker doing that, the pool deadlocks (starvation)
  QC006  a container guarded by a lock handed out while the lock is held: the
         caller then reads or changes it with no lock
  QC007  a configured blocking call, or a thread-side wait, inside `async def`:
         it stops the event loop (ruff's ASYNC rules cover the stdlib calls)

Receivers are resolved before a method counts: `.result()` is a wait only on a
name bound from `.submit(...)`, `.join()` only on one bound from Thread(...),
and so on, so `", ".join(parts)` is never one. A future taken from
as_completed() or the done set of wait() is already finished. Everything is
read from one module at a time; see model.py for what that cannot see.
"""
from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from quality.astutil import canonical, name_matches
from quality.checks.model import ANY_LOCK, Function, ModuleModel, walk_scope
from quality.rules import Finding
from quality.sources import python_files, under

if TYPE_CHECKING:
    from quality.config import Config
    from quality.runner import RunContext

# What a constructor's last name makes of the value it returns.
_KIND_OF = {
    "submit": "future", "run_coroutine_threadsafe": "future", "Future": "future",
    "Thread": "thread", "Process": "thread", "Timer": "thread",
    "Event": "event", "Barrier": "event", "Condition": "condition",
    "Popen": "popen",
    "Queue": "queue", "SimpleQueue": "queue", "LifoQueue": "queue", "PriorityQueue": "queue",
    "JoinableQueue": "queue",
}
_DB_CONNECT = ("sqlite3.connect", "psycopg.connect", "psycopg2.connect", "pymysql.connect",
               "mysql.connector.connect", "duckdb.connect")
# kind -> method -> index of its timeout among the positional arguments (None: it has none).
_WAITS: dict[str, dict[str, int | None]] = {
    "future": {"result": 0, "exception": 0},
    "thread": {"join": 0},
    "event": {"wait": 0},
    "condition": {"wait": 0, "wait_for": 1},
    "popen": {"wait": 0, "communicate": 1},
    "queue": {"get": 1, "join": None},
}
# A worker loop parked on its queue or condition until there is work is the design, not a hang.
_IDLE_WAITS = frozenset({"queue", "condition"})
_DB_CALLS = frozenset({"execute", "executemany", "executescript", "commit", "fetchall", "fetchone", "fetchmany"})
_MUTATORS = frozenset({
    "append", "extend", "insert", "add", "update", "setdefault", "appendleft", "extendleft",
    "pop", "popitem", "clear", "remove", "discard", "popleft", "sort", "reverse",
    "difference_update", "intersection_update", "symmetric_difference_update",
})
_SETUP = frozenset({"__init__", "__new__", "__post_init__", "setUp", "setUpClass"})


@dataclass(frozen=True)
class Binding:
    kind: str           # future, thread, event, condition, popen, queue, db, done, doneset, executor
    executor: str = ""  # for a future: the executor key it was submitted to


@dataclass(frozen=True)
class Settings:
    lock_pattern: str
    locked_suffix: str
    blocking_calls: tuple[str, ...]
    async_blocking_calls: tuple[str, ...]
    executor_factories: tuple[str, ...]

    @classmethod
    def of(cls, cfg: Config) -> Settings:
        return cls(cfg.lock_name_pattern, cfg.locked_suffix, cfg.blocking_calls,
                   cfg.async_blocking_calls, cfg.executor_factories)


def roots(cfg: Config) -> tuple[str, ...]:
    return cfg.concurrency_roots or tuple(r for r in cfg.python_roots if r not in cfg.test_roots)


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
    model = ModuleModel(tree, settings.lock_pattern, settings.locked_suffix)
    binder = Binder(model, settings)
    yield from _mixed_locking(model)
    yield from _blocking(model, binder, settings)
    yield from _lock_order(model)
    yield from _self_pool_waits(model, binder)


# ---------------------------------------------------------------------------
# receivers
# ---------------------------------------------------------------------------

class Binder:
    """What each name or self attribute was bound from, per function and per module."""

    def __init__(self, model: ModuleModel, settings: Settings) -> None:
        self.model = model
        self.executors = settings.executor_factories
        self.module: dict[str, Binding] = {}
        self.local: dict[str, dict[str, Binding]] = {}
        for node in walk_scope(model.tree):
            self._bind_node(node, None, self.module)
        for fn in model.functions.values():
            here: dict[str, Binding] = {}
            for node in walk_scope(fn.node):
                self._bind_node(node, fn, here)
            self.local[fn.qual] = here
            declared = {n for node in walk_scope(fn.node) if isinstance(node, ast.Global) for n in node.names}
            for key, binding in list(here.items()):
                # Self attributes belong to the class, and `global X; X = ...` to the module.
                if "." in key or key in declared:
                    self.module.setdefault(key, binding)

    def _bind_node(self, node: ast.AST, fn: Function | None, into: dict[str, Binding]) -> None:
        if isinstance(node, ast.Assign):
            self._bind_targets(node.targets, node.value, fn, into)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            self._bind_targets([node.target], node.value, fn, into)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    self._bind_targets([item.optional_vars], item.context_expr, fn, into)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            if self._finished_futures(node.iter, fn, into):
                for name in _names(node.target):
                    into[name] = Binding("done")

    def _bind_targets(self, targets: list[ast.expr], value: ast.expr, fn: Function | None,
                      into: dict[str, Binding]) -> None:
        call = value if isinstance(value, ast.Call) else None
        if call is not None and canonical(call.func, self.model.aliases).rpartition(".")[2] == "wait" and any(
                isinstance(t, ast.Tuple) for t in targets):
            for target in targets:
                if isinstance(target, ast.Tuple) and target.elts:
                    for name in _names(target.elts[0]):
                        into[name] = Binding("doneset")
            return
        binding = self.classify(value, fn)
        if binding is None:
            return
        for target in targets:
            key = self._key(target, fn)
            if key:
                into[key] = binding

    def _key(self, target: ast.AST, fn: Function | None) -> str | None:
        if isinstance(target, ast.Name):
            return target.id
        return self.model.state_key(target, fn) if fn else None

    def classify(self, value: ast.expr, fn: Function | None) -> Binding | None:
        if not isinstance(value, ast.Call):
            return None
        name = canonical(value.func, self.model.aliases)
        if name.startswith("asyncio.") or (isinstance(value.func, ast.Attribute)
                                            and value.func.attr in ("create_task", "run_in_executor")):
            return None  # awaited, not waited on
        if name_matches(name, self.executors):
            return Binding("executor")
        if name in _DB_CONNECT:
            return Binding("db")
        last = name.rpartition(".")[2]
        if isinstance(value.func, ast.Attribute):
            receiver = self.of(value.func.value, fn)
            if last == "cursor" and receiver and receiver.kind == "db":
                return Binding("db")
            if last == "submit":
                return Binding("future", self.executor_key(value.func.value, fn) or "")
        kind = _KIND_OF.get(last)
        return Binding(kind) if kind and last != "submit" else None

    def _finished_futures(self, iterable: ast.expr, fn: Function | None, into: dict[str, Binding]) -> bool:
        if isinstance(iterable, ast.Call):
            return canonical(iterable.func, self.model.aliases).rpartition(".")[2] == "as_completed"
        return isinstance(iterable, ast.Name) and into.get(iterable.id, Binding("")).kind == "doneset"

    def of(self, expr: ast.AST, fn: Function | None) -> Binding | None:
        if isinstance(expr, ast.Call):  # pool.submit(work).result()
            return self.classify(expr, fn)
        if isinstance(expr, ast.Name):
            if fn is not None:
                scope = fn.qual
                while scope:  # a closure reads its enclosing function's names
                    found = self.local.get(scope, {}).get(expr.id)
                    if found or expr.id in self.model.functions.get(scope, fn).local:
                        return found
                    scope = scope.rpartition(".<locals>.")[0]
            return self.module.get(expr.id)
        key = self.model.state_key(expr, fn)
        return self.module.get(key) if key else None

    def executor_key(self, expr: ast.AST, fn: Function | None) -> str | None:
        """A module or self executor's key; local executors cannot be shared with submitted work."""
        key = self.model.state_key(expr, fn)
        binding = self.module.get(key) if key else None
        return key if binding and binding.kind == "executor" else None


def _names(target: ast.AST) -> Iterator[str]:
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            yield from _names(elt)


def _timed(call: ast.Call, index: int | None) -> bool:
    if any(k.arg == "timeout" for k in call.keywords):
        return True
    return index is not None and len(call.args) > index


def _nonblocking_get(call: ast.Call) -> bool:
    first = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "block"), None)
    return isinstance(first, ast.Constant) and first.value is False


def wait_of(call: ast.Call, fn: Function, binder: Binder) -> tuple[Binding, str] | None:
    """(binding, method) when this call waits on another thread's work, else None."""
    if not isinstance(call.func, ast.Attribute):
        return None
    binding = binder.of(call.func.value, fn)
    method = call.func.attr
    if binding is None or method not in _WAITS.get(binding.kind, {}):
        return None
    if binding.kind == "queue" and method == "get" and _nonblocking_get(call):
        return None
    return binding, method


# ---------------------------------------------------------------------------
# QC001, QC006: shared state and its lock
# ---------------------------------------------------------------------------

def _writes(model: ModuleModel, fn: Function) -> Iterator[tuple[str, int, frozenset[str], str]]:
    """(state key, line, locks held, how it writes) per write.

    How: "container" for a mutator call or an item store, "update" for
    `x += ...` or `x = f(x)` (both read the old value: two threads doing it at
    once lose one), "rebind" for a plain `x = value`, which swaps the
    reference in one step and loses nothing.
    """
    declared = {n for node in walk_scope(fn.node) if isinstance(node, ast.Global) for n in node.names}
    rebuilt = _read_modify_write(model, fn)
    for node, held in model.held(fn):
        target = _written(node, declared)
        key = model.state_key(target, fn) if target is not None else None
        if key and key not in model.locks:
            how = ("container" if isinstance(node, (ast.Call, ast.Subscript))
                   else "update" if id(node) in rebuilt else "rebind")
            yield key, node.lineno, model.effective(fn, held), how


def _read_modify_write(model: ModuleModel, fn: Function) -> set[int]:
    """Targets of `x += ...` and of `x = <something reading x>`."""
    out: set[int] = set()
    for node in walk_scope(fn.node):
        if isinstance(node, ast.AugAssign):
            out.add(id(node.target))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                key = model.state_key(target, fn)
                if key and any(model.state_key(n, fn) == key for n in ast.walk(node.value)):
                    out.add(id(target))
    return out


def _written(node: ast.AST, declared: set[str]) -> ast.AST | None:
    """The state expression a node changes, if it changes one."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _MUTATORS:
        return node.func.value
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
        return node.value
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
        return node
    if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)) and node.id in declared:
        return node
    return None


def _mixed_locking(model: ModuleModel) -> Iterator[tuple[str, int, str]]:
    locked: dict[str, dict[str, int]] = {}
    # Containers changed in place under a lock: handing one out shares the live object.
    guarded: dict[str, set[str]] = {}
    bare: dict[str, list[tuple[int, str]]] = {}
    setup = model.setup_only(_SETUP)
    for fn in model.functions.values():
        if fn.qual in setup:
            continue  # nothing else can see the object or module yet
        for key, line, held, how in _writes(model, fn):
            if held:
                for lock in held:
                    locked.setdefault(key, {}).setdefault(lock, line)
                if how == "container":
                    guarded.setdefault(key, set()).update(held)
            elif how != "rebind":
                bare.setdefault(key, []).append((line, fn.node.name))
    for key in sorted(set(locked) & set(bare)):
        # Named locks first; "the lock a *_locked helper's caller holds" says least.
        ordered = sorted(locked[key].items(), key=lambda kv: (kv[0] == ANY_LOCK, kv[0]))
        guards = ", ".join(_lock_text(lock, line) for lock, line in ordered)
        for line, where in bare[key]:
            yield "QC001", line, f"{key} changed in {where}() with no lock; it is changed under {guards}"
    yield from _escapes(model, guarded)


def _lock_text(lock: str, line: int) -> str:
    return f"a *_locked helper's caller's lock (line {line})" if lock == ANY_LOCK else f"{lock} (line {line})"


def _escapes(model: ModuleModel, guarded: dict[str, set[str]]) -> Iterator[tuple[str, int, str]]:
    for fn in model.functions.values():
        for node, held in model.held(fn):
            if not isinstance(node, (ast.Return, ast.Yield)) or node.value is None or not held:
                continue
            key = model.state_key(node.value, fn)
            guards = guarded.get(key or "", set()) & held
            if key and guards:
                yield ("QC006", node.lineno,
                       f"{key} is returned while {sorted(guards)[0]} is held; the caller uses it after the "
                       "lock is released (return a copy)")


# ---------------------------------------------------------------------------
# QC002, QC003, QC007: blocking and waiting
# ---------------------------------------------------------------------------

def _blocking(model: ModuleModel, binder: Binder, settings: Settings) -> Iterator[tuple[str, int, str]]:
    single = _single_section_locks(model)
    for fn in model.functions.values():
        is_async = isinstance(fn.node, ast.AsyncFunctionDef)
        in_loop = {id(n) for loop in walk_scope(fn.node) if isinstance(loop, ast.While) for n in walk_scope(loop)}
        settled = _settled(fn)
        for node, held in model.held(fn):
            if not isinstance(node, ast.Call) or _polls(node) or _receiver_settled(node, settled):
                continue
            locks = model.effective(fn, held)
            what = _blocking_call(node, fn, binder, model, locks, settings)
            waited = wait_of(node, fn, binder)
            if waited and not (waited[0].kind in _IDLE_WAITS and id(node) in in_loop) \
                    and not _own_child(node, fn, binder, waited[0]):
                binding, method = waited
                if not _timed(node, _WAITS[binding.kind][method]):
                    yield "QC003", node.lineno, f"{binding.kind}.{method}() with no timeout waits forever if it never finishes"
            if what and locks and not locks <= single:
                yield "QC002", node.lineno, f"{what} while holding {_held_text(locks)}"
            if is_async and (waited or name_matches(canonical(node.func, model.aliases), settings.async_blocking_calls)):
                label = f"{waited[0].kind}.{waited[1]}()" if waited else f"{canonical(node.func, model.aliases)}()"
                yield "QC007", node.lineno, f"{label} blocks the event loop inside async def {fn.node.name}"


def _single_section_locks(model: ModuleModel) -> frozenset[str]:
    """Module or class locks taken in one function only.

    Such a lock exists to let one thread at a time do that one thing (start a
    browser, build an index), helpers it calls included: the others are meant
    to wait behind the slow work, so blocking under it is the point, not a
    stall of unrelated work. A lock passed in as a parameter could be any
    caller's, so it never counts as one.
    """
    users: dict[str, set[str]] = {}
    for fn in model.functions.values():
        model.held(fn)
        for key, _before, _line in model.acquires.get(fn.qual, ()):
            users.setdefault(key, set()).add(fn.qual)
    return frozenset(k for k, quals in users.items() if len(quals) == 1 and _identified(model, k))


def _polls(call: ast.Call) -> bool:
    """sleep(0), wait(0), result(timeout=0), get(timeout=0): a check that returns at once."""
    zero = [k.value for k in call.keywords if k.arg == "timeout"] or call.args[-1:]
    name = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")
    if name not in ("sleep", "wait", "result", "exception", "join", "get", "wait_for", "communicate"):
        return False
    return bool(zero) and isinstance(zero[0], ast.Constant) and zero[0].value == 0 \
        and not isinstance(zero[0].value, bool)


def _settled(fn: Function) -> dict[str, list[tuple[int, int]]]:
    """name -> line spans where that future is known to be finished.

    Inside `if f.done():`, and anywhere after an `await` that names it
    (`await asyncio.wrap_future(f)`, `await asyncio.wait([f])`).
    """
    out: dict[str, list[tuple[int, int]]] = {}
    end = getattr(fn.node, "end_lineno", None) or fn.node.lineno
    for node in walk_scope(fn.node):
        if isinstance(node, ast.If) and node.body:
            for call in ast.walk(node.test):
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                        and call.func.attr == "done" and isinstance(call.func.value, ast.Name)):
                    span = (node.body[0].lineno, node.body[-1].end_lineno or node.body[-1].lineno)
                    out.setdefault(call.func.value.id, []).append(span)
        elif isinstance(node, ast.Await):
            for name in (n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)):
                out.setdefault(name, []).append((node.lineno + 1, end))
    return out


def _receiver_settled(call: ast.Call, settled: dict[str, list[tuple[int, int]]]) -> bool:
    if not (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)):
        return False
    return any(lo <= call.lineno <= hi for lo, hi in settled.get(call.func.value.id, ()))


def _own_child(call: ast.Call, fn: Function, binder: Binder, binding: Binding) -> bool:
    """A thread, process or future this function started itself and now waits for.

    Start-then-join in one function is structured: the work that can hang is
    right there to read. The wait worth reporting is on something shared.
    """
    if binding.kind not in ("thread", "popen", "future") or not isinstance(call.func, ast.Attribute):
        return False
    receiver = call.func.value
    return isinstance(receiver, ast.Name) and receiver.id in binder.local.get(fn.qual, {})


def _held_text(locks: frozenset[str]) -> str:
    named = sorted(lock for lock in locks if lock != ANY_LOCK)
    return ", ".join(named) if named else "the lock its *_locked name says the caller holds"


def _blocking_call(call: ast.Call, fn: Function, binder: Binder, model: ModuleModel,
                   locks: frozenset[str], settings: Settings) -> str | None:
    name = canonical(call.func, model.aliases)
    if name_matches(name, settings.blocking_calls):
        return f"{name}()"
    if not isinstance(call.func, ast.Attribute):
        return None
    lock = model.lock_key(call.func.value, fn)
    if lock and call.func.attr in ("wait", "wait_for") and lock in locks:
        return None  # Condition.wait releases the lock it waits under
    waited = wait_of(call, fn, binder)
    if waited:
        return None if waited[0].kind == "done" else f"{waited[0].kind}.{waited[1]}()"
    binding = binder.of(call.func.value, fn)
    # A shared connection used under a lock is what the lock is for; a private one is I/O held under it.
    shared = model.state_key(call.func.value, fn) is not None
    if binding and binding.kind == "db" and call.func.attr in _DB_CALLS and not shared:
        return f"database {call.func.attr}()"
    return None


# ---------------------------------------------------------------------------
# QC004: lock order
# ---------------------------------------------------------------------------

def _lock_order(model: ModuleModel) -> Iterator[tuple[str, int, str]]:
    edges: dict[tuple[str, str], int] = {}
    for fn in model.functions.values():
        model.held(fn)
        for key, before, line in model.acquires.get(fn.qual, ()):
            if not _identified(model, key):
                continue
            holding = {k for k in model.effective(fn, before) - {ANY_LOCK} if _identified(model, k)}
            if key in holding and model.lock_kind(key) == "lock":
                yield "QC004", line, f"{key} is a plain Lock and is already held here: this thread deadlocks itself"
            for other in holding - {key}:
                edges.setdefault((other, key), line)
    for (first, second), line in sorted(edges.items(), key=lambda kv: kv[1]):
        back = _path(edges, second, first)
        if back is not None:
            yield ("QC004", line,
                   f"takes {second} while holding {first}; line {back} takes them the other way round, "
                   "so two threads can deadlock")


def _identified(model: ModuleModel, key: str) -> bool:
    """Whether a lock key names one object: a module lock or a class's self lock.

    A parameter or local called `lock` is whatever each caller passes, so the
    same name in two functions says nothing about taking the same lock.
    """
    return key in model.locks or key in model.module_names or key.partition(".")[0] in model.classes


def _path(edges: dict[tuple[str, str], int], start: str, goal: str) -> int | None:
    """The line of the first edge on a path start -> ... -> goal, if there is one."""
    seen, stack = {start}, [(start, None)]
    while stack:
        node, first_line = stack.pop()
        for (a, b), line in edges.items():
            if a != node or b in seen:
                continue
            hop = first_line if first_line is not None else line
            if b == goal:
                return hop
            seen.add(b)
            stack.append((b, hop))
    return None


# ---------------------------------------------------------------------------
# QC005: work that waits on its own pool
# ---------------------------------------------------------------------------

def _self_pool_waits(model: ModuleModel, binder: Binder) -> Iterator[tuple[str, int, str]]:
    runs_on: dict[str, set[str]] = {}
    for fn in model.functions.values():
        for node, _held in model.held(fn):
            for executor, target in _submissions(node, fn, binder, model):
                runs_on.setdefault(target, set()).add(executor)
    callees: dict[str, set[str]] = {}
    for callee, sites in model.sites.items():
        for caller, _held, _line in sites:
            callees.setdefault(caller, set()).add(callee)
    for _round in range(len(model.functions)):
        grown = False
        for qual, pools in list(runs_on.items()):
            for callee in callees.get(qual, ()):
                if not pools <= runs_on.setdefault(callee, set()):
                    runs_on[callee] |= pools
                    grown = True
        if not grown:
            break
    for qual, pools in sorted(runs_on.items()):
        fn = model.functions.get(qual)
        if fn is None:
            continue
        for node, _held in model.held(fn):
            pool = _waits_on_pool(node, fn, binder, model)
            if pool in pools:
                yield ("QC005", node.lineno,
                       f"{fn.node.name}() runs on {pool} and waits for work it queued on {pool}: "
                       "once every worker does this, nothing is left to run that work")


def _submissions(node: ast.AST, fn: Function, binder: Binder, model: ModuleModel) -> Iterator[tuple[str, str]]:
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args):
        return
    if node.func.attr in ("submit", "map"):
        executor, target = binder.executor_key(node.func.value, fn), node.args[0]
    elif node.func.attr == "run_in_executor" and len(node.args) > 1:
        executor, target = binder.executor_key(node.args[0], fn), node.args[1]
    else:
        return
    qual = model.resolve(target, fn)
    if executor and qual:
        yield executor, qual


def _waits_on_pool(node: ast.AST, fn: Function, binder: Binder, model: ModuleModel) -> str | None:
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return None
    if node.func.attr == "map":
        return binder.executor_key(node.func.value, fn)
    waited = wait_of(node, fn, binder)
    if waited and waited[0].kind == "future" and waited[0].executor:
        return waited[0].executor
    return None
