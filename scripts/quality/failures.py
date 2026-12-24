"""Failure templates: what must stay true when something goes wrong, or goes on for long.

    survives_faults     for every step i and fault:     all or nothing, and no error
                        load after a save that went     is hidden
                        wrong at i is old or new
    resources_returned  held after use(x) == held       what is taken is given back,
                        before, also if it raises       whichever way out
    no_leak             after a warm-up, memory per     used for days, it does not
                        use <= allow                    grow and grow
    spares_the_rest     run(w, X) == {x: w(x) for x     one bad item costs only itself
                        in X where w(x) succeeds}
    calls_at_most       for every args: number of       asked often, worked out once
                        calls f(args) <= times

A template knows only the rule. What a "save" or a "resource" is, the test
fills in with the program's own functions.

Built on `properties.for_all`: cases are generated, and a failure names the
template, the seed and the case. Standard library only, like properties.py.
"""
from __future__ import annotations

import asyncio
import builtins
import copy
import errno
import gc
import io
import os
import random
import tempfile
import time
import tracemalloc
from collections import Counter
from collections.abc import Callable, Hashable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from quality import properties as P

Gen = Callable[[random.Random], Any]

#: What a failing item raises in spares_the_rest: common kinds, so code that
#: catches only the one its author thought of is found out.
_ERRORS = (ValueError, KeyError, OSError, TimeoutError, RuntimeError)


class _Killed(BaseException):
    """The process died here. Not an Exception, so no handler can carry on."""


class _FaultyFile:
    """A file open for writing where each write may be cut off halfway."""

    def __init__(self, real: Any, disk: _FaultyDisk) -> None:
        self._real = real
        self._disk = disk

    def write(self, data: Any) -> Any:
        fault = self._disk.fault_at("write")
        if fault is not None:
            self._real.write(data[:len(data) // 2])
            raise fault
        return self._real.write(data)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._real)

    def __enter__(self) -> _FaultyFile:
        return self

    def __exit__(self, *exc: object) -> None:
        self._real.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


#: The ways a step can go wrong, one per run of a save.
_KILLED = "the process killed"          # that step and every later one: a dead process does not clean up
_DISK_FULL = "the disk full"            # every write from that step on
_FILE_BUSY = "the file held open"       # that step only, when it opens, renames or removes a file


class _FaultyDisk:
    """Counts the steps a save takes on files in `folder`; `kind` goes wrong from step `at`.

    A step is opening a file, one write, or one rename or removal.
    """

    def __init__(self, folder: Path, kind: str, at: int | None) -> None:
        self.folder = folder.resolve()
        self.kind = kind
        self.at = at
        self.steps = 0
        self.changes = 0
        self.dead = False
        self._opened: list[Any] = []

    def fault_at(self, action: str) -> BaseException | None:
        """Count a step; what it must raise, or None when it works."""
        self.steps += 1
        self.changes += action != "read"
        if self.at is None or self.steps < self.at:
            return None
        if self.kind == _KILLED:
            self.dead = True
            return _Killed()
        if self.kind == _DISK_FULL and action == "write":
            return OSError(errno.ENOSPC, "planted: no space left on device")
        if self.kind == _FILE_BUSY and action != "write" and self.steps == self.at:
            return PermissionError(errno.EACCES, "planted: the file is in use by another process")
        return None

    def _covers(self, path: Any) -> bool:
        return isinstance(path, (str, os.PathLike)) and self.folder in Path(os.fspath(path)).resolve().parents

    @contextmanager
    def installed(self) -> Iterator[None]:
        real_open = builtins.open
        names = ("replace", "rename", "remove", "unlink")
        real_calls = {name: getattr(os, name) for name in names}

        def faulty_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            writes = bool(set(mode) & set("wax+"))
            if not self._covers(file) or not (writes or os.path.exists(file)):
                return real_open(file, mode, *args, **kwargs)
            was_dead = self.dead
            fault = self.fault_at("open" if writes else "read")
            if fault is not None and (was_dead or not writes or not isinstance(fault, _Killed)):
                raise fault
            real = real_open(file, mode, *args, **kwargs)
            self._opened.append(real)
            if fault is not None:  # killed just after the open: "w" has already emptied the file
                raise fault
            return _FaultyFile(real, self) if writes else real

        def faulty(call: Callable[..., Any]) -> Callable[..., Any]:
            def step(*args: Any, **kwargs: Any) -> Any:
                path = args[0] if args else kwargs.get("src", kwargs.get("path"))
                fault = self.fault_at("move") if self._covers(path) else None
                if fault is not None:
                    raise fault
                return call(*args, **kwargs)
            return step

        try:
            builtins.open = io.open = faulty_open  # type: ignore[assignment]  # pathlib opens through io.open
            for name, call in real_calls.items():
                setattr(os, name, faulty(call))
            yield
        finally:
            builtins.open = io.open = real_open
            for name, call in real_calls.items():
                setattr(os, name, call)
            for real in self._opened:
                real.close()


def survives_faults(save: Callable[[Path, Any], Any], load: Callable[[Path], Any], cases: Gen, *,
                    reports: bool = True, **opts: Any) -> int:
    """For each generated (old, new): whatever goes wrong at any step of
    save(folder, new), load(folder) reads the old contents or the new, and a
    save that ended without an exception did save the new.

    The save runs once per step it takes and per kind of fault, each time in
    a new temporary folder that holds the old contents: the process is killed
    there, the disk is full from there on, or that one file is held open by
    another program. reports=False is for a save that may fail in silence;
    say in the test why nobody needs to know. After the fault, saving once
    more must not raise: nothing left behind may block it, and `save` must
    accept the same value twice.

    Seen are open(), pathlib and os.replace, rename and remove. Not seen are
    file descriptors (os.open, os.fdopen, most of tempfile), flush, fsync and
    close, shutil and databases, nor what a disk loses in a power cut. Faults
    come one at a time: a crash while another fault is handled is not tried.
    A fault during the very first save, with no old contents, is not tried
    either. The same save must write the same contents each time, so replace
    a new id or the clock in the test, or leave it out of what `load` returns.
    """
    def attempt(old: Any, new: Any, kind: str, at: int | None) -> tuple[Any, Any, _FaultyDisk, bool]:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            save(folder, old)
            before = load(folder)
            disk = _FaultyDisk(folder, kind, at)
            ended = False
            with disk.installed():
                try:
                    save(folder, new)
                    ended = not disk.dead
                except _Killed:
                    pass
                except Exception:
                    if at is None:
                        raise
            doing = "load"
            try:
                got = load(folder)
                if at is not None:
                    doing = "saving again"
                    save(folder, new)
                return before, got, disk, ended
            except Exception as exc:
                raise AssertionError(f"with {kind} at step {at}, {doing} then raised "
                                     f"{type(exc).__name__}: {exc}") from exc

    def check(case: tuple[Any, Any]) -> None:
        old, new = case
        before, after, disk, _ = attempt(old, new, _KILLED, None)
        if not disk.changes:
            raise AssertionError("the save wrote no file this template can see, so nothing was tested")
        if before == after:
            raise AssertionError("the old and new contents load the same, so nothing was tested")
        for kind in (_KILLED, _DISK_FULL, _FILE_BUSY):
            for step in range(1, disk.steps + 1):
                _, got, _, ended = attempt(old, new, kind, step)
                where = f"with {kind} at step {step} of {disk.steps}"
                if got != before and got != after:
                    raise AssertionError(f"{where}, it loads {got!r:.200}; old {before!r:.200}, new {after!r:.200}")
                if reports and ended and got != after:
                    raise AssertionError(f"{where}, the save hid the error: it raised nothing, but it loads "
                                         f"{got!r:.200}")

    opts.setdefault("seeds", range(10))
    return P.for_all(cases, check, template="survives_faults", **opts)


def resources_returned(use: Callable[[Any], Any], held: Callable[[], Any], cases: Gen, *,
                       settle: float = 0.0, **opts: Any) -> int:
    """For each case: held() is the same after use(case) as before it, also when use raises.

    `held` counts what is taken: free slots, open handles, live threads.
    Generate the ways out that differ: success, an error, a time limit, a
    cancellation. `settle` allows that many seconds for work still running in
    the background to give its share back. The template cannot tell whether
    use took anything, so check once that `held` changes while it is taken.
    Any error from use is a way out, so a mistake in the test's own `use`
    counts as one too.
    """
    def check(x: Any) -> None:
        before = P._own(held())  # held() may hand out the live collection itself
        how, result = "returned", None
        try:
            result = use(x)
        except (Exception, asyncio.CancelledError) as exc:  # a cancellation is not an Exception
            how = f"raised {type(exc).__name__}"
        P._expect_ran(result)
        deadline = time.monotonic() + settle
        while (after := held()) != before and time.monotonic() < deadline:
            time.sleep(0.001)
        if after != before:
            raise AssertionError(f"held {before!r} before and {after!r} after the use {how}")
    return P.for_all(cases, check, template="resources_returned", **opts)


def no_leak(use: Callable[[Any], Any], cases: Gen, *, allow: float = 16.0, warm_up: int = 200, uses: int = 200,
            rounds: int = 4, **opts: Any) -> int:
    """Called again and again with generated cases, use(case) does not keep
    more than `allow` bytes per call.

    Each seed is one long run: `warm_up` calls to fill caches, then `rounds`
    of `uses` calls. The round that grew least decides, so that one late
    allocation is no leak; a real leak rarer than once a round is missed. A
    cache with a limit must reach it during the warm-up. Seen is only memory
    that Python allocates, not that of a C library.
    """
    used = 0

    def measured(rng: random.Random) -> tuple[list[float], tracemalloc.Snapshot, tracemalloc.Snapshot]:
        def run(n: int) -> int:
            nonlocal used
            before = used
            for _ in range(n):
                case = cases(rng)
                if case is not P.SKIP:
                    used += 1
                    P._expect_ran(use(case))
            return used - before

        def size() -> int:
            gc.collect()
            return tracemalloc.get_traced_memory()[0]

        run(warm_up)
        first = tracemalloc.take_snapshot()
        kept = []
        for _ in range(rounds):
            before = size()
            if calls := run(uses):  # skipped cases are no calls
                kept.append((size() - before) / calls)
        return kept, first, tracemalloc.take_snapshot()

    def check(seed: int) -> None:
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            kept, first, last = measured(random.Random(seed))
        finally:
            if not was_tracing:
                tracemalloc.stop()
        per_use = min(kept, default=0.0)
        if per_use > allow:
            grown = max(last.compare_to(first, "lineno"), key=lambda line: line.size_diff)
            raise AssertionError(f"each use keeps about {per_use:.0f} bytes, at most {allow:.0f} allowed; "
                                 f"most of it was allocated at {grown.traceback}. If it is a cache that is "
                                 f"still filling, raise warm_up.")

    opts.setdefault("seeds", range(2))
    ran = P.for_all(lambda rng: rng.randrange(1 << 30), check, template="no_leak", **opts)
    if not used:
        raise P.PropertyFailure("no_leak: every generated case was skipped, so nothing was tested")
    return ran


def spares_the_rest(run: Callable[[Callable[[Any], Any], list[Any]], Mapping[Any, Any]], cases: Gen,
                    **opts: Any) -> int:
    """For each generated list of distinct items, some of which fail:
    run(work, items) returns {item: work(item)} for exactly the ones that do not.

    The template picks the failing items and what each raises, and supplies
    `work`. A `run` that returns another shape is adapted in the test.
    """
    planted = 0

    def with_failures(rng: random.Random) -> Any:
        items = cases(rng)
        if items is P.SKIP:
            return P.SKIP
        return items, {item: rng.choice(_ERRORS) for item in rng.sample(items, rng.randint(0, len(items)))}

    def check(case: tuple[list[Hashable], dict[Hashable, type[Exception]]]) -> None:
        nonlocal planted
        items, failing = case
        planted += len(failing)

        def work(item: Hashable) -> Any:
            if item in failing:
                raise failing[item]("planted by spares_the_rest")
            return ("done", item)

        got = dict(run(work, list(items)))
        want = {item: ("done", item) for item in items if item not in failing}
        lost = [item for item in want if item not in got]
        wrong = [item for item in got if item not in want or got[item] != want[item]]
        if lost:
            raise AssertionError(f"lost the results of {lost!r:.300}")
        if wrong:
            raise AssertionError(f"wrong or invented results for {wrong!r:.300}")

    ran = P.for_all(with_failures, check, template="spares_the_rest", **opts)
    if not planted:
        raise P.PropertyFailure("spares_the_rest: no item ever failed, so nothing was tested")
    return ran


def _equal_only_to_itself(value: Any) -> bool:
    """An object without __eq__, unless it is one of a kind (None, a class, an enum member)."""
    if type(value).__eq__ is not object.__eq__:
        return False
    try:
        return copy.copy(value) is not value
    except Exception:  # cannot be copied, such as a lock
        return True


def _most_repeated(calls: list[Any]) -> tuple[Any, int]:
    """Compared by equality, since arguments need not be hashable and a repr need not tell them apart."""
    groups: list[list[Any]] = []
    for call in calls:
        group = next((g for g in groups if g[0] == call), None)
        if group is None:
            groups.append([call])
        else:
            group.append(call)
    most = max(groups, key=len)
    return most[0], len(most)


def calls_at_most(use: Callable[[Any, Callable[[Callable[..., Any]], Callable[..., Any]]], Any], cases: Gen, *,
                  times: int = 1, key: Callable[..., Any] | None = None, **opts: Any) -> int:
    """For each case: use(case, counted) makes each distinct call at most `times` times.

    `counted(f)` is f with its calls counted, by their arguments; `use` puts
    it in place of the expensive call (a request, a query, a model) and then
    asks for answers as a caller would: again, or all at once. The rule of a
    cache, and of a retry limit. Generate cases that ask for the same thing
    more than once, or a missing cache goes unseen.

    Calls are the same when their arguments are equal. `key(*args, **kwargs)`
    says what counts instead, for objects that are equal only to themselves
    (also inside a list, where they go unnoticed).
    """
    total = 0

    def check(x: Any) -> None:
        nonlocal total
        calls: list[Any] = []  # list.append is safe from several threads
        loners: list[Any] = []  # arguments equal only to themselves, kept alive so that no id is used twice

        def counted(f: Callable[..., Any]) -> Callable[..., Any]:
            def call(*args: Any, **kwargs: Any) -> Any:
                if key is None:
                    loners.extend(a for a in (*args, *kwargs.values()) if _equal_only_to_itself(a))
                    calls.append((f, P._own(args), P._own(kwargs)))
                else:
                    calls.append((f, key(*args, **kwargs)))
                return f(*args, **kwargs)
            return call

        P._expect_ran(use(x, counted))
        total += len(calls)
        kinds = Counter(type(one) for one in {id(one): one for one in loners}.values())
        for kind, n in kinds.items():
            if n > 1:
                raise AssertionError(f"called with {n} {kind.__name__} objects, which are equal only to themselves; "
                                     "pass key= to say which calls are the same")
        if calls:
            (f, *what), n = _most_repeated(calls)
            if n > times:
                raise AssertionError(f"called {n} times, at most {times} allowed: "
                                     f"{getattr(f, '__name__', f)}, args {what!r:.300}")

    ran = P.for_all(cases, check, template="calls_at_most", **opts)
    if not total:
        raise P.PropertyFailure("calls_at_most: the counted call was never made, so nothing was tested")
    return ran
