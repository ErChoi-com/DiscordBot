"""Failure templates: what must stay true when something goes wrong.

    crash_safe          for every step i: load after    all or nothing: never half
                        a save killed at i is old
                        or new
    resources_returned  held after use(x) == held       what is taken is given back,
                        before, also if it raises       whichever way out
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
import io
import os
import random
import tempfile
import time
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


class _DyingFile:
    """A file open for writing whose process may die at each write."""

    def __init__(self, real: Any, disk: _DyingDisk) -> None:
        self._real = real
        self._disk = disk

    def write(self, data: Any) -> Any:
        if self._disk.dies_now():
            self._real.write(data[:len(data) // 2])
            raise _Killed
        return self._real.write(data)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._real)

    def __enter__(self) -> _DyingFile:
        return self

    def __exit__(self, *exc: object) -> None:
        self._real.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


class _DyingDisk:
    """Counts the steps a save takes on files in `folder` and dies at step `die_at`.

    A step is opening a file to write, one write, or one rename or removal.
    Once dead, every later step dies too: a killed process does not clean up.
    """

    def __init__(self, folder: Path, die_at: int | None) -> None:
        self.folder = folder.resolve()
        self.die_at = die_at
        self.steps = 0
        self.dead = False
        self._opened: list[Any] = []

    def dies_now(self) -> bool:
        self.steps += 1
        self.dead = self.dead or self.steps == self.die_at
        return self.dead

    def _covers(self, path: Any) -> bool:
        return isinstance(path, (str, os.PathLike)) and self.folder in Path(os.fspath(path)).resolve().parents

    @contextmanager
    def installed(self) -> Iterator[None]:
        real_open = builtins.open
        names = ("replace", "rename", "remove", "unlink")
        real_calls = {name: getattr(os, name) for name in names}

        def dying_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if not set(mode) & set("wax+") or not self._covers(file):
                return real_open(file, mode, *args, **kwargs)
            if self.dead:
                raise _Killed
            real = real_open(file, mode, *args, **kwargs)
            self._opened.append(real)
            if self.dies_now():  # after the open: "w" has already emptied the file
                raise _Killed
            return _DyingFile(real, self)

        def dying(call: Callable[..., Any]) -> Callable[..., Any]:
            def step(*args: Any, **kwargs: Any) -> Any:
                path = args[0] if args else kwargs.get("src", kwargs.get("path"))
                if self._covers(path) and self.dies_now():
                    raise _Killed
                return call(*args, **kwargs)
            return step

        try:
            builtins.open = io.open = dying_open  # type: ignore[assignment]  # pathlib opens through io.open
            for name, call in real_calls.items():
                setattr(os, name, dying(call))
            yield
        finally:
            builtins.open = io.open = real_open
            for name, call in real_calls.items():
                setattr(os, name, call)
            for real in self._opened:
                real.close()


def crash_safe(save: Callable[[Path, Any], Any], load: Callable[[Path], Any], cases: Gen, **opts: Any) -> int:
    """For each generated (old, new): killing save(folder, new) at any step
    leaves a folder that load(folder) reads as the old contents or the new.

    The save runs once per step it takes, each time in a new temporary folder
    that holds the old contents, and dies one step later than the time before.
    Seen are open(), pathlib and os.replace, rename and remove. Not seen are
    os.open, shutil and databases, nor what the disk loses in a power cut.
    """
    def attempt(old: Any, new: Any, die_at: int | None) -> tuple[Any, Any, _DyingDisk]:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            save(folder, old)
            before = load(folder)
            disk = _DyingDisk(folder, die_at)
            with disk.installed():
                try:
                    save(folder, new)
                except _Killed:
                    pass
            try:
                return before, load(folder), disk
            except Exception as exc:
                raise AssertionError(f"killed at step {die_at}, load then raised "
                                     f"{type(exc).__name__}: {exc}") from exc

    def check(case: tuple[Any, Any]) -> None:
        old, new = case
        before, after, disk = attempt(old, new, None)
        if not disk.steps:
            raise AssertionError("the save wrote no file this template can see, so nothing was tested")
        if before == after:
            raise AssertionError("the old and new contents load the same, so nothing was tested")
        for step in range(1, disk.steps + 1):
            _, got, _ = attempt(old, new, step)
            if got != before and got != after:
                raise AssertionError(f"killed at step {step} of {disk.steps}, it loads {got!r:.200}; "
                                     f"old {before!r:.200}, new {after!r:.200}")

    opts.setdefault("seeds", range(20))
    return P.for_all(cases, check, template="crash_safe", **opts)


def resources_returned(use: Callable[[Any], Any], held: Callable[[], Any], cases: Gen, *,
                       settle: float = 0.0, **opts: Any) -> int:
    """For each case: held() is the same after use(case) as before it, also when use raises.

    `held` counts what is taken: free slots, open handles, live threads.
    Generate the ways out that differ: success, an error, a time limit, a
    cancellation. `settle` allows that many seconds for work still running in
    the background to give its share back. The template cannot tell whether
    use took anything, so check once that `held` changes while it is taken.
    """
    def check(x: Any) -> None:
        before = P._own(held())  # held() may hand out the live collection itself
        how = "returned"
        try:
            use(x)
        except (Exception, asyncio.CancelledError) as exc:  # a cancellation is not an Exception
            how = f"raised {type(exc).__name__}"
        deadline = time.monotonic() + settle
        while (after := held()) != before and time.monotonic() < deadline:
            time.sleep(0.001)
        if after != before:
            raise AssertionError(f"held {before!r} before and {after!r} after the use {how}")
    return P.for_all(cases, check, template="resources_returned", **opts)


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


def calls_at_most(use: Callable[[Any, Callable[[Callable[..., Any]], Callable[..., Any]]], Any], cases: Gen, *,
                  times: int = 1, **opts: Any) -> int:
    """For each case: use(case, counted) makes each distinct call at most `times` times.

    `counted(f)` is f with its calls counted, by their arguments; `use` puts
    it in place of the expensive call (a request, a query, a model) and then
    asks for answers as a caller would: again, or all at once. The rule of a
    cache, and of a retry limit.
    """
    total = 0

    def check(x: Any) -> None:
        nonlocal total
        calls: list[tuple[Any, str]] = []  # list.append is safe from several threads, += on a Counter is not

        def counted(f: Callable[..., Any]) -> Callable[..., Any]:
            def call(*args: Any, **kwargs: Any) -> Any:
                calls.append((f, f"{getattr(f, '__name__', f)}, args {args!r} {sorted(kwargs.items())}"))
                return f(*args, **kwargs)
            return call

        use(x, counted)
        total += len(calls)
        for (_, what), n in Counter(calls).most_common(1):
            if n > times:
                raise AssertionError(f"called {n} times, at most {times} allowed: {what:.300}")

    ran = P.for_all(cases, check, template="calls_at_most", **opts)
    if not total:
        raise P.PropertyFailure("calls_at_most: the counted call was never made, so nothing was tested")
    return ran
