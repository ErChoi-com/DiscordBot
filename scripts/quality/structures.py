"""Data-structure templates: the real thing against the textbook one.

Most state a program keeps is one of a few abstract data types wearing
program-specific names: a set (dead slugs, seen links), a map (settings,
caches keyed by URL), a queue (work waiting its turn), a counter (quotas,
streaks). The rules of each type are known before the program is written: a
member added is a member, a key put is the key got, the first in is the first
out. These templates state those rules once.

It is `properties.stateful` with the model chosen for you: the model
of a set is Python's `set`, of a map `dict`, of a queue `deque` or `heapq`.
The test supplies how to build the real thing and how each operation is
spelled on it, and random sequences of operations are run on both and
compared after every step.

    behaves_like(make, a_set(...))      add / remove / contains [/ members]
    behaves_like(make, a_map(...))      put / get [/ delete, items]
    behaves_like(make, a_queue(...))    push / pop [/ size]   fifo, lifo or priority
    behaves_like(make, a_counter(...))  add / get [/ reset]   counts never go missing

There is one template, `behaves_like`; a textbook type is its argument. For
another type, describe it as a `Textbook`: its model and its steps. The same
description tests it under threads: `threads.linearizable(make, book.model,
book.steps)`.

Reads mostly use a key the sequence drew before and writes mostly a new one,
so a wide generator still finds what it stored, and the structure still grows.

`behaves_like` takes `reopen`: a function from the real thing to a new one
read back from wherever the first one stores itself (a file, a database).
With it, a "reopen" step is mixed into the sequence, and the structure must
come back holding what it held: the persistence rule, checked at random
points of a random history instead of once after a hand-written save.

Every operation callable takes the real thing first: `add(real, item)`.
Standard library only, like properties.py.
"""
from __future__ import annotations

import heapq
import random
import weakref
from collections import Counter, deque
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, replace
from typing import Any

from quality import properties as P

Gen = Callable[[random.Random], Any]


def _reusing(keys: Gen) -> Callable[[float], Gen]:
    """`keys`, but with the given chance one that this sequence drew before."""
    drawn: weakref.WeakKeyDictionary[random.Random, list[Any]] = weakref.WeakKeyDictionary()

    def with_chance(chance: float) -> Gen:
        def draw(rng: random.Random) -> Any:
            known = drawn.setdefault(rng, [])
            if known and rng.random() < chance:
                return rng.choice(known)
            known.append(keys(rng))
            return known[-1]
        return draw
    return with_chance


_WRITE, _ADD_UP, _REMOVE, _READ = 0.1, 0.5, 0.3, 0.7  # chance of a key drawn before


class _Box:
    """The real thing, held so a reopen step can replace it in place."""

    def __init__(self, real: Any) -> None:
        self.real = real


@dataclass(frozen=True)
class Textbook:
    """An abstract data type: its model and the steps that real thing and model both make.

    A step's `real` takes the real thing first. `agree(real, model)`, when
    given, is checked after every step.
    """

    name: str
    model: Callable[[], Any]
    steps: tuple[P.Step, ...]
    agree: Callable[[Any, Any], Any] | None = None


def behaves_like(make: Callable[[], Any], textbook: Textbook, *, reopen: Callable[[Any], Any] | None = None,
                 **opts: Any) -> int:
    """make() answers random sequences of operations as the textbook type does."""
    def on_box(step: P.Step) -> P.Step:
        return replace(step, real=lambda box, *args: step.real(box.real, *args))

    steps = [on_box(step) for step in textbook.steps]
    if reopen is not None:
        def real_reopen(box: _Box) -> None:
            box.real = reopen(box.real)
        steps.append(P.Step("reopen", lambda rng: (), real_reopen, lambda model: None, compare=False))
    agree = textbook.agree
    return P.stateful(lambda: _Box(make()), textbook.model, steps,
                      agree=None if agree is None else lambda box, model: agree(box.real, model),
                      template=f"behaves_like({textbook.name})", **opts)


def a_set(items: Gen, *, add: Callable[[Any, Hashable], Any],
          remove: Callable[[Any, Hashable], Any], contains: Callable[[Any, Hashable], bool],
          members: Callable[[Any], Iterable[Hashable]] | None = None) -> Textbook:
    """Answers membership as a `set` given the same adds and removes would.

    Removing an item that is not there is allowed and changes nothing.
    `members`, when given, is checked after every step and must list each of
    the set's items once.
    """
    draw = _reusing(items)
    steps = [
        P.Step("add", lambda rng: (draw(_WRITE)(rng),), add, lambda s, x: s.add(x), compare=False),
        P.Step("remove", lambda rng: (draw(_REMOVE)(rng),), remove, lambda s, x: s.discard(x), compare=False),
        P.Step("contains", lambda rng: (draw(_READ)(rng),), lambda r, x: bool(contains(r, x)),
               lambda s, x: x in s),
    ]
    agree = None
    if members is not None:
        def agree(real: Any, model: set[Hashable]) -> None:
            got = list(members(real))
            if set(got) != model or len(got) != len(model):
                raise AssertionError(f"members {sorted(map(repr, got))} but the set holds "
                                     f"{sorted(map(repr, model))}")
    return Textbook("set", set, tuple(steps), agree)


_MISSING: Any = object()


def a_map(keys: Gen, values: Gen, *, put: Callable[[Any, Any, Any], Any],
          get: Callable[[Any, Any], Any], delete: Callable[[Any, Any], Any] | None = None,
          items: Callable[[Any], Iterable[tuple[Any, Any]]] | None = None, missing: Any = None) -> Textbook:
    """Maps keys to values as a `dict` would.

    `get` of a key never put (or deleted) must return `missing`; a get that
    raises KeyError counts as missing too. The last put wins. `items`, when
    given, is checked after every step and must list each key once.
    """
    draw = _reusing(keys)

    def real_get(real: Any, key: Any) -> Any:
        try:
            return get(real, key)
        except KeyError:
            return missing

    steps = [
        P.Step("put", lambda rng: (draw(_WRITE)(rng), values(rng)), put,
               lambda d, k, v: d.__setitem__(k, v), compare=False),
        P.Step("get", lambda rng: (draw(_READ)(rng),), real_get, lambda d, k: d.get(k, missing)),
    ]
    if delete is not None:
        steps.append(P.Step("delete", lambda rng: (draw(_REMOVE)(rng),), delete,
                            lambda d, k: d.pop(k, None), compare=False))
    agree = None
    if items is not None:
        def agree(real: Any, model: dict[Any, Any]) -> None:
            got = list(items(real))
            if dict(got) != model or len(got) != len(model):
                raise AssertionError(f"items {got!r} but the map holds {model!r}")
    return Textbook("map", dict, tuple(steps), agree)


class _QueueModel:
    def __init__(self, order: str) -> None:
        self.order = order
        self.items: deque[Any] = deque()
        self.heap: list[tuple[Any, int, Any]] = []
        self.n = 0

    def push(self, item: Any, key: Callable[[Any], Any]) -> None:
        if self.order == "priority":
            heapq.heappush(self.heap, (key(item), self.n, item))
            self.n += 1
        else:
            self.items.append(item)

    def pop(self) -> Any:
        if self.order == "priority":
            if not self.heap:
                raise IndexError("pop from an empty queue")
            return heapq.heappop(self.heap)[2]
        if not self.items:
            raise IndexError("pop from an empty queue")
        return self.items.popleft() if self.order == "fifo" else self.items.pop()

    def size(self) -> int:
        return len(self.heap) if self.order == "priority" else len(self.items)


def a_queue(items: Gen, *, push: Callable[[Any, Any], Any],
            pop: Callable[[Any], Any], size: Callable[[Any], int] | None = None,
            order: str = "fifo", key: Callable[[Any], Any] = lambda item: item,
            empty: Any = _MISSING) -> Textbook:
    """Hands items back in `order`: fifo, lifo, or priority
    (smallest `key` first, ties first-in first-out).

    Popping an empty queue must raise, whatever the exception type; pass
    `empty` when the real thing returns a value instead, such as None.
    """
    if order not in ("fifo", "lifo", "priority"):
        raise ValueError(f"order must be fifo, lifo or priority, not {order!r}")

    def model_pop(m: _QueueModel) -> Any:
        if empty is not _MISSING and m.size() == 0:
            return empty
        return m.pop()

    def real_pop(real: Any) -> Any:
        try:
            return pop(real)
        except IndexError:
            raise
        except Exception as exc:  # a refusal under another name is still a refusal
            raise IndexError(str(exc)) from exc

    steps = [
        P.Step("push", lambda rng: (items(rng),), push, lambda m, x: m.push(x, key), compare=False),
        P.Step("pop", lambda rng: (), real_pop, model_pop),
    ]
    if size is not None:
        steps.append(P.Step("size", lambda rng: (), size, lambda m: m.size()))
    return Textbook(f"{order} queue", lambda: _QueueModel(order), tuple(steps))


def a_counter(keys: Gen, *, add: Callable[[Any, Any, int], Any],
              get: Callable[[Any, Any], int], amounts: Gen = lambda rng: rng.randint(1, 5),
              reset: Callable[[Any, Any], Any] | None = None) -> Textbook:
    """Counts as a `Counter` would: a key never added reads 0,
    every add is counted, and a reset key reads 0 again."""
    draw = _reusing(keys)
    steps = [
        P.Step("add", lambda rng: (draw(_ADD_UP)(rng), amounts(rng)), add,
               lambda c, k, n: c.update({k: n}), compare=False),
        P.Step("get", lambda rng: (draw(_READ)(rng),), get, lambda c, k: c[k]),
    ]
    if reset is not None:
        steps.append(P.Step("reset", lambda rng: (draw(_REMOVE)(rng),), reset,
                            lambda c, k: c.pop(k, None), compare=False))
    return Textbook("counter", Counter, tuple(steps))
