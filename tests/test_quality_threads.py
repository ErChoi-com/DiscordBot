"""The thread and time templates themselves: each passes a rule that holds
and catches a planted bug, naming what went wrong."""
from __future__ import annotations

import heapq
import asyncio
import itertools
import sys
import threading
import time
from collections import deque
from contextlib import nullcontext
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import properties as P  # noqa: E402
from quality import threads as T  # noqa: E402


@pytest.fixture(autouse=True)
def _no_seed_offset(monkeypatch):
    monkeypatch.delenv("PROPERTY_SEED_OFFSET", raising=False)


def _broken(fn, *args, **kwargs) -> str:
    with pytest.raises(P.PropertyFailure) as caught:
        fn(*args, **kwargs)
    return str(caught.value)


class Tally:
    """A total that threads add to; without its lock, adds get lost."""

    def __init__(self, locked=True):
        self.total = 0
        self.lock = threading.Lock() if locked else nullcontext()

    def add(self, n):
        with self.lock:
            before = self.total
            self.total = before + n
            return before + n


def numbers(rng):
    return [rng.randint(1, 9) for _ in range(12)]


def right_total(tally, items, results):
    return tally.total == sum(items)


# ----------------------------------------------------- safe_under_threads

def test_a_locked_tally_is_safe_and_an_unlocked_one_is_caught():
    def add(tally, n, inside):
        return tally.add(n)
    T.safe_under_threads(Tally, add, numbers, holds=right_total)
    msg = _broken(T.safe_under_threads, lambda: Tally(locked=False), add, numbers, holds=right_total)
    assert "safe_under_threads broken at seed" in msg and "the result is wrong" in msg


def test_a_race_inside_one_line_is_caught():
    def add(counts, n, inside):
        counts["sum"] = counts.get("sum", 0) + n
    _broken(T.safe_under_threads, dict, add, numbers, holds=lambda counts, items, _: counts["sum"] == sum(items))
    step = P.Step("add", lambda rng: (rng.randint(1, 9),), lambda c, n: add(c, n, None), lambda c, n: add(c, n, None))
    _broken(T.linearizable, dict, dict, [step], agree=lambda real, model: real == model)


def test_a_deadlock_is_caught_and_does_not_hang_the_test():
    def make():
        return threading.Lock(), threading.Lock()

    def both(locks, n, inside):
        first, second = locks if n % 2 else reversed(locks)
        with first, second:
            pass

    msg = _broken(T.safe_under_threads, make, both, numbers, holds=lambda *a: True, timeout=1)
    assert "threads not finished after 1s" in msg


def test_a_limit_is_kept_or_caught():
    def use(slots, n, inside):
        with slots, inside:
            pass
    T.safe_under_threads(lambda: threading.Semaphore(2), use, numbers, holds=lambda *a: True, at_most=2)
    msg = _broken(T.safe_under_threads, lambda: threading.Semaphore(3), use, numbers, holds=lambda *a: True,
                  at_most=2)
    assert "3 threads inside at once, at most 2" in msg
    with pytest.raises(ValueError, match="cannot exceed"):
        T.safe_under_threads(lambda: None, use, numbers, holds=lambda *a: True, at_most=4)
    assert "never tested" in _broken(T.safe_under_threads, Tally, lambda t, n, inside: t.add(n), numbers,
                                     holds=right_total, at_most=2)


def test_an_error_in_a_thread_reaches_the_test():
    assert "ZeroDivisionError" in _broken(T.safe_under_threads, Tally, lambda t, n, inside: n / 0, numbers,
                                          holds=right_total)


# ----------------------------------------------------------- linearizable

TALLY_STEPS = [
    P.Step("add", lambda rng: (rng.randint(1, 9),), Tally.add, Tally.add),
    P.Step("total", lambda rng: (), lambda t: t.total, lambda t: t.total),
]


class ModelTally(Tally):
    def __init__(self):
        super().__init__(locked=False)

    def __eq__(self, other):
        return self.total == other.total

    def __repr__(self):  # lets the search see that it has been in this state before
        return f"ModelTally({self.total})"


def test_a_locked_tally_fits_some_order_and_an_unlocked_one_does_not():
    T.linearizable(Tally, ModelTally, TALLY_STEPS)
    msg = _broken(T.linearizable, lambda: Tally(locked=False), ModelTally, TALLY_STEPS)
    assert "no one-at-a-time order" in msg and "add(" in msg


def test_a_stale_answer_is_caught_even_when_the_end_result_is_right():
    class Stale(Tally):
        """Loses nothing, but total() may answer with what was true before a finished add."""

        def __init__(self):
            super().__init__()
            self.copy = 0
            self.asked = 0

        def read(self):
            self.asked += 1
            if self.asked % 2:
                self.copy = self.total
            return self.copy

    steps = [TALLY_STEPS[0], P.Step("total", lambda rng: (), Stale.read, lambda t: t.total)]
    T.safe_under_threads(Stale, lambda t, n, inside: (t.add(n), t.read()), numbers, holds=right_total)
    assert "no one-at-a-time order" in _broken(T.linearizable, Stale, ModelTally, steps)


def test_an_update_nobody_read_back_is_caught_by_agree():
    silent = [P.Step("add", lambda rng: (rng.randint(1, 9),), Tally.add, Tally.add, compare=False)]
    opts = {"agree": lambda real, model: real.total == model.total}
    T.linearizable(Tally, ModelTally, silent, **opts)
    assert "no one-at-a-time order" in _broken(T.linearizable, lambda: Tally(locked=False), ModelTally, silent, **opts)


def test_a_model_whose_order_matters_is_not_mistaken_for_another():
    """Two dicts filled in another order are equal, but the first one in differs."""
    class Line:
        def __init__(self):
            self.names, self.lock = [], threading.Lock()

        def join(self, name):
            with self.lock:
                if name not in self.names:
                    self.names.append(name)

        def leave(self):
            with self.lock:
                return self.names.pop(0) if self.names else None

    def first_out(line):
        name = next(iter(line), None)
        line.pop(name, None)
        return name

    T.linearizable(Line, dict, [
        P.Step("join", lambda rng: (rng.choice("abc"),), Line.join, lambda line, name: line.setdefault(name) and None),
        P.Step("leave", lambda rng: (), Line.leave, first_out)])


def _call(thread, step, args, began, ended, result):
    return T._Call(thread, step, args, began, ended, result)


def test_the_order_search_respects_what_ended_first():
    add, total = TALLY_STEPS
    overlapping = [_call(0, add, (5,), 0, 3, 5), _call(1, total, (), 1, 2, 0)]
    one_after_the_other = [_call(0, add, (5,), 0, 1, 5), _call(1, total, (), 2, 3, 0)]
    assert T._some_order_fits(overlapping, ModelTally(), None)
    assert not T._some_order_fits(one_after_the_other, ModelTally(), None)


def test_a_refusal_must_fit_too():
    class Queue(deque):
        def take(self):
            if len(self):
                return self.popleft()
            raise IndexError
    steps = [P.Step("put", lambda rng: (rng.randint(0, 3),), Queue.append, Queue.append),
             P.Step("take", lambda rng: (), Queue.take, Queue.take)]

    class Racy(Queue):
        def take(self):
            if not len(self):
                raise IndexError
            first = self[0]
            self.remove(first)
            return first

    T.linearizable(Queue, Queue, steps[:1] + [P.Step("take", steps[1].args, deque.popleft, deque.popleft)])
    racy = [steps[0], P.Step("take", steps[1].args, Racy.take, Queue.take)]
    _broken(T.linearizable, Racy, Queue, racy, seeds=range(1000))


# ----------------------------------------------------------- no_starvation

class Worker:
    """One thread that runs the queued task with the lowest rank first."""

    def __init__(self, age=False):
        self.age, self.heap, self.order = age, [], itertools.count()
        self.ready = threading.Condition()
        self.stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, rank, task):
        with self.ready:
            n = next(self.order)
            heapq.heappush(self.heap, (rank + (n if self.age else 0), n, task))
            self.ready.notify()

    def _run(self):
        while True:
            with self.ready:
                self.ready.wait_for(lambda: self.heap or self.stop)
                if self.stop:
                    return
                _, _, task = heapq.heappop(self.heap)
            task()

    def close(self):
        with self.ready:
            self.stop = True
            self.ready.notify()
        self.thread.join()


def test_a_fair_queue_serves_the_waiting_task_and_a_strict_one_is_caught():
    rules = {"wait": lambda w, task, rng: w.submit(rng.randint(10, 20), task),
             "rival": lambda w, task, rng: w.submit(0, task), "patience": 200, "close": Worker.close}
    T.no_starvation(lambda: Worker(age=True), **rules)
    assert "still waiting after 200 rivals ran" in _broken(T.no_starvation, Worker, **rules)


def test_a_queue_that_stops_is_caught():
    msg = _broken(T.no_starvation, list, wait=lambda q, t, rng: q.append(t), rival=lambda q, t, rng: q.append(t),
                  patience=5, backlog=2, timeout=0.05)
    assert "neither the task nor 5 rivals ran" in msg
    with pytest.raises(ValueError, match="above the backlog"):
        T.no_starvation(list, wait=list.append, rival=list.append, patience=5, backlog=5)


# --------------------------------------------------------- finishes_within

def test_finishes_within():
    T.finishes_within(lambda x: x, numbers, seconds=5)
    never = threading.Event()
    assert "not finished after 0.05s" in _broken(T.finishes_within, lambda x: never.wait(), numbers, seconds=0.05)
    never.set()

    def gives_up(x):
        time.sleep(0.001)
        raise TimeoutError
    T.finishes_within(gives_up, numbers, seconds=5, allowed=(TimeoutError,))
    assert "raised TimeoutError" in _broken(T.finishes_within, gives_up, numbers, seconds=5)
    async def slow(x):
        await asyncio.sleep(60)
    assert "ran none of it" in _broken(T.finishes_within, slow, numbers, seconds=0.1)


def test_a_last_in_first_out_queue_starves():
    class Stack(Worker):
        def submit(self, rank, task):
            super().submit(-next(self.stamps), task)

        stamps = itertools.count()

    rules = {"wait": lambda w, task, rng: w.submit(0, task), "rival": lambda w, task, rng: w.submit(0, task),
             "patience": 200, "close": Worker.close, "seeds": range(5)}
    assert "still waiting" in _broken(T.no_starvation, Stack, **rules)


def test_a_fair_queue_with_slow_submission_is_accepted():
    def slowly(w, task, rng):
        time.sleep(0.01)
        w.submit(0, task)
    T.no_starvation(Worker, wait=slowly, rival=lambda w, task, rng: w.submit(0, task), patience=50,
                    close=Worker.close, seeds=range(5))


def test_a_stuck_close_and_a_wait_that_never_returns_do_not_hang():
    never = threading.Event()
    began = time.monotonic()
    _broken(T.no_starvation, list, wait=lambda q, t, rng: None, rival=lambda q, t, rng: None, patience=5, backlog=2,
            timeout=0.05, close=lambda q: never.wait(30), seeds=[0])
    assert "did not return" in _broken(T.no_starvation, list, wait=lambda q, t, rng: never.wait(30),
                                       rival=lambda q, t, rng: None, patience=5, backlog=2, timeout=0.05, seeds=[0])
    assert time.monotonic() - began < 5


def test_a_close_that_hangs_is_reported():
    class Unstoppable(Worker):
        def close(self):
            threading.Event().wait(30)
    assert "close did not return in 0.2s" in _broken(
        T.no_starvation, Unstoppable, wait=lambda w, t, rng: w.submit(0, t), rival=lambda w, t, rng: w.submit(0, t),
        patience=50, close=Unstoppable.close, timeout=0.2, seeds=[0])


def test_no_items_and_no_comparison_are_no_test():
    assert "only 0 cases ran" in _broken(T.safe_under_threads, list, lambda s, x, inside: 1 / 0, lambda rng: [],
                                         holds=lambda s, items, results: True)
    with pytest.raises(ValueError):
        T.linearizable(list, list, [P.Step("x", lambda rng: (), len, len, compare=False)])


def test_what_holds_says_is_in_the_message():
    assert "two are gone" in _broken(T.safe_under_threads, list, lambda s, x, inside: s.append(x), numbers_list,
                                     holds=lambda s, items, results: "two are gone")


def numbers_list(rng):
    return [rng.randint(0, 9) for _ in range(4)]
