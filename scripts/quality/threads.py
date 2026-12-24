"""Thread and time templates: what must stay true when things run at once.

    safe_under_threads  every thread ends; holds(end);     no deadlock, nothing lost,
                        threads inside <= at_most          the limit is kept
    linearizable        some order of the steps, one at    at once looks the same as
                        a time on a model, gives the       one after the other
                        same answers
    no_starvation       rivals served before the waiting   everyone gets a turn
                        task < patience
    finishes_within     time of f(x) <= seconds            an answer, or giving up,
                                                           in time

A template knows only the rule. What the shared thing and its steps are, the
test fills in with the program's own functions.

A race shows only when threads meet at the wrong moment. So the threads of
the first two start together, and each pauses at random points, also within a
line, which makes them meet far more often than in normal use. Threads that
the code under test starts itself get no pauses, so a race between those shows
rarely. A long calculation in Python gets many pauses; raise `timeout` for it.
Still, a pass means no error was found, not that there is none, and a failing
seed may need several runs to fail again: the seed fixes the steps, not the
timing.

A thread that never finishes is left behind as a daemon, so a deadlock fails
the test instead of hanging it. Standard library only, like properties.py.
"""
from __future__ import annotations

import asyncio
import copy
import itertools
import random
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from quality import properties as P

Gen = Callable[[random.Random], Any]

#: Chance of a pause at each bytecode instruction a thread runs, and its length.
#: Instructions, not lines: `d[k] = d[k] + 1` is a race inside one line. The
#: pause must be real: with sleep(0) the same thread often just carries on.
_PAUSE_CHANCE = 0.02
_PAUSE_SECONDS = 1e-6

#: How long a thread stays in the limited part. Long against the pauses, which
#: slow the threads down on their way in: too short, and they never meet there.
_STAY_SECONDS = 0.002


def _pausing(rng: random.Random) -> Callable[..., Any]:
    def trace(frame: Any, event: str, arg: Any) -> Any:
        frame.f_trace_opcodes = True
        if event == "opcode" and rng.random() < _PAUSE_CHANCE:
            time.sleep(_PAUSE_SECONDS)
        return trace
    return trace


def _raise(error: BaseException) -> None:
    """Pass on what a thread raised; a cancellation as a failure, or it would end the test without a word."""
    if isinstance(error, asyncio.CancelledError):
        raise AssertionError("a thread raised CancelledError") from error
    raise error


def _finishes(job: Callable[[], Any], seconds: float) -> bool:
    """Run `job` on a thread of its own; whether it ended in time. Raises what it raised."""
    errors: list[BaseException] = []

    def body() -> None:
        try:
            job()
        except BaseException as exc:  # handed to the calling thread, which raises it
            errors.append(exc)

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    thread.join(seconds)
    if errors:
        _raise(errors[0])
    return not thread.is_alive()


def _run_together(jobs: Sequence[Callable[[], Any]], seed: int, timeout: float) -> None:
    """Run every job on its own thread, started together; raise the first error,
    or AssertionError when one is not finished after `timeout` seconds."""
    start = threading.Barrier(len(jobs))
    errors: list[BaseException] = []

    def body(job: Callable[[], Any], rng: random.Random) -> None:
        try:
            start.wait(timeout)
            sys.settrace(_pausing(rng))
            job()
        except BaseException as exc:  # handed to the calling thread, which raises it
            errors.append(exc)
        finally:
            sys.settrace(None)

    threads = [threading.Thread(target=body, args=(job, random.Random(seed + i)), daemon=True)
               for i, job in enumerate(jobs)]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + timeout
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    if errors:
        _raise(errors[0])
    stuck = sum(thread.is_alive() for thread in threads)
    if stuck:
        raise AssertionError(f"{stuck} of {len(threads)} threads not finished after {timeout}s: "
                             "a deadlock, or work that is too slow")


class Inside:
    """Counts how many threads are in a limited part at once: `with inside:`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._now = 0
        self.most = 0

    def __enter__(self) -> Inside:
        with self._lock:
            self._now += 1
            self.most = max(self.most, self._now)
        time.sleep(_STAY_SECONDS)
        return self

    def __exit__(self, *exc: object) -> None:
        with self._lock:
            self._now -= 1


def safe_under_threads(make: Callable[[], Any], act: Callable[[Any, Any, Inside], Any], cases: Gen, *,
                       holds: Callable[[Any, list[Any], list[Any]], Any], at_most: int | None = None,
                       threads: int = 4, timeout: float = 10.0, **opts: Any) -> int:
    """For each generated list of items: threads share make() and call
    act(system, item, inside) once per item; all finish, none raises, and
    holds(system, items, results) is true at the end.

    `holds` states what may not be lost or doubled; it fails as a `for_all`
    check does. Results come in the order of the items. With `at_most`, act wraps the limited part in `with inside:` and
    never more than that many threads may be in it.
    """
    if at_most is not None and at_most >= threads:
        raise ValueError(f"{threads} threads cannot exceed a limit of {at_most}; give more threads")

    def generate(rng: random.Random) -> Any:
        items = cases(rng)
        return P.SKIP if items is P.SKIP or not items else (items, rng.randrange(1 << 30))

    def check(case: tuple[list[Any], int]) -> None:
        items, seed = case
        system, inside = make(), Inside()
        results: list[Any] = [None] * len(items)

        def share(first: int) -> Callable[[], None]:
            def job() -> None:
                for i in range(first, len(items), threads):
                    results[i] = act(system, items[i], inside)
            return job

        _run_together([share(i) for i in range(threads)], seed, timeout)
        if at_most is not None:
            if not inside.most:
                raise AssertionError("no thread entered `inside`, so the limit was never tested")
            if inside.most > at_most:
                raise AssertionError(f"{inside.most} threads inside at once, at most {at_most} allowed")
        try:
            P._judge(holds(system, items, results))
        except AssertionError as exc:
            raise AssertionError(f"the result is wrong after {threads} threads: {exc}; "
                                 f"results {results!r:.300}") from exc

    opts.setdefault("seeds", range(50))
    return P.for_all(generate, check, template="safe_under_threads", **opts)


@dataclass(frozen=True)
class _Call:
    """One step a thread made, with when it began and ended on a shared clock of ticks."""

    thread: int
    step: P.Step
    args: tuple[Any, ...]
    began: int
    ended: int
    result: Any

    def __str__(self) -> str:
        return f"thread {self.thread} [{self.began}-{self.ended}] {self.step.name}{self.args!r} -> {self.result!r}"


def linearizable(make_real: Callable[[], Any], make_model: Callable[[], Any], steps: Sequence[P.Step], *,
                 agree: Callable[[Any, Any], Any] | None = None, threads: int = 3, length: int = 4,
                 timeout: float = 10.0, **opts: Any) -> int:
    """Threads make random steps on one real thing at once, and some order of
    those steps, made one at a time on the model, gives every thread the
    answers it got.

    The steps and the model are those of `properties.stateful`; the model must
    be copyable. A step that ended before another began must come first in the
    order. With `agree`, the model must also agree with the real thing at the
    end. The number of orders grows very fast with `threads` and `length`, so
    keep both small and run more seeds instead. A model class needs __eq__ and
    a __repr__ that shows its state, or a wrong result takes long to reject.
    A `structures.Textbook` brings both: `linearizable(make, book.model, book.steps)`.
    """
    P._expect_comparison(steps, agree)

    def generate(rng: random.Random) -> tuple[list[list[tuple[P.Step, tuple[Any, ...]]]], int]:
        def plan() -> list[tuple[P.Step, tuple[Any, ...]]]:
            chosen = [rng.choice(list(steps)) for _ in range(length)]
            return [(step, step.args(rng)) for step in chosen]
        return [plan() for _ in range(threads)], rng.randrange(1 << 30)

    def check(case: tuple[list[list[tuple[P.Step, tuple[Any, ...]]]], int]) -> None:
        plans, seed = case
        real = make_real()
        clock = itertools.count()
        calls: list[_Call] = []

        def job(thread: int) -> Callable[[], None]:
            def run() -> None:
                for step, args in plans[thread]:
                    own = P._own_args(args)  # before the clock: copying is not part of the step
                    began = next(clock)
                    result = P._outcome(step.real, real, *own)
                    calls.append(_Call(thread, step, args, began, next(clock), result))
            return run

        _run_together([job(i) for i in range(threads)], seed, timeout)
        if not _some_order_fits(calls, make_model(), None if agree is None else lambda model: agree(real, model)):
            made = "\n    ".join(str(call) for call in sorted(calls, key=lambda call: call.began))
            raise AssertionError(f"no one-at-a-time order gives these results:\n    {made}")

    return P.for_all(generate, check, template="linearizable", **opts)


def _some_order_fits(calls: list[_Call], model: Any, agrees: Callable[[Any], Any] | None) -> bool:
    """Search depth first for an order of `calls` that the model answers the same way."""
    tried: dict[frozenset[int], list[Any]] = {}

    def fits_from(left: frozenset[int], model: Any) -> bool:
        if not left:
            return agrees is None or _holds(agrees, model)
        # The same steps done in another order often reach the same model, whose rest is searched already.
        # The text must match too: two dicts are equal whatever order they were filled in.
        if any(model == seen and repr(model) == repr(seen) for seen in tried.setdefault(left, [])):
            return False
        tried[left].append(copy.deepcopy(model))
        first_end = min(calls[i].ended for i in left)
        for i in left:
            if calls[i].began > first_end:
                continue  # another step ended before this one began, so it cannot be next
            after = copy.deepcopy(model)
            want = P._outcome(calls[i].step.model, after, *P._own_args(calls[i].args))
            if _same_answer(calls[i], want) and fits_from(left - {i}, after):
                return True
        return False

    return fits_from(frozenset(range(len(calls))), model)


def _same_answer(call: _Call, want: Any) -> bool:
    if call.step.compare or isinstance(call.result, P.Raised) or isinstance(want, P.Raised):
        return bool(call.result == want)
    return True


def _holds(agrees: Callable[[Any], Any], model: Any) -> bool:
    try:
        P._judge(agrees(model))
    except AssertionError:
        return False
    return True


def no_starvation(make: Callable[[], Any], *, wait: Callable[[Any, Callable[[], None], random.Random], Any],
                  rival: Callable[[Any, Callable[[], None], random.Random], Any], patience: int,
                  backlog: int = 20, close: Callable[[Any], Any] | None = None, timeout: float = 10.0,
                  **opts: Any) -> int:
    """A waiting task runs before `patience` rivals have, while new rivals keep coming.

    `wait(system, task, rng)` submits the one task that must not be
    forgotten, and `rival(system, task, rng)` one that competes with it; both
    return without waiting for the task to run. The task comes once rivals
    are running, and turns count from when it is in.
    `backlog` rivals are always in the system: each one that runs submits the
    next. Keep it well above the number of workers, or the queue runs empty
    and the waiting task gets a turn that nobody gave it. A fair queue serves
    the rivals ahead of the task first, so `patience` must be above `backlog`.
    Counts turns, not seconds, so a slow machine does not change the answer.
    """
    if patience <= backlog:
        raise ValueError(f"patience {patience} must be above the backlog of {backlog}")

    @contextmanager
    def system() -> Iterator[Any]:
        made = make()
        closed = True
        try:
            yield made
        finally:
            if close is not None:
                closed = _finishes(lambda: close(made), timeout)  # a stuck worker must not hang the test
        if not closed:
            raise AssertionError(f"close did not return in {timeout}s")

    def check(seed: int) -> None:
        rng = random.Random(seed)
        lock, busy, over = threading.Lock(), threading.Event(), threading.Event()
        served = 0  # rivals that ran since the task began to wait
        asked = had_its_turn = False

        with system() as real:
            def rival_task() -> None:
                nonlocal served
                busy.set()
                with lock:
                    served += asked
                    if served >= patience:
                        over.set()
                if not over.is_set():
                    rival(real, rival_task, rng)

            def waiting_task() -> None:
                nonlocal had_its_turn
                with lock:  # after the rivals stop it does get to run, which is too late
                    had_its_turn = not over.is_set()
                    over.set()

            for _ in range(backlog):
                rival(real, rival_task, rng)
            busy.wait(timeout)
            if not _finishes(lambda: wait(real, waiting_task, rng), timeout):
                raise AssertionError(f"wait did not return in {timeout}s; it must submit the task, not wait for it")
            asked = True
            ended = over.wait(timeout)
            over.set()
        if not had_its_turn:
            raise AssertionError(f"still waiting after {patience} rivals ran" if ended else
                                 f"neither the task nor {patience} rivals ran in {timeout}s; {served} rivals did")

    opts.setdefault("seeds", range(10))
    return P.for_all(lambda rng: rng.randrange(1 << 30), check, template="no_starvation", **opts)


def finishes_within(f: Callable[[Any], Any], cases: Gen, *, seconds: float,
                    allowed: tuple[type[BaseException], ...] = (), **opts: Any) -> int:
    """For each case: f(case) returns, or raises one of `allowed`, within `seconds`.

    For a promised time limit: generate the slow and stuck cases, not only
    the quick ones. Leave room above the promise for a busy machine.
    """
    def check(x: Any) -> None:
        def call() -> None:
            try:
                result = f(x)
            except allowed:
                return
            P._expect_ran(result)

        if not _finishes(call, seconds):
            raise AssertionError(f"not finished after {seconds}s")

    opts.setdefault("seeds", range(20))
    return P.for_all(cases, check, template="finishes_within", **opts)
