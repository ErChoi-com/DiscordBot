"""Data-structure templates: the real thing against the textbook one.

Most state a program keeps is one of a few abstract data types wearing
program-specific names: a set (dead slugs, seen links), a map (settings,
caches keyed by URL), a queue (work waiting its turn), a counter (quotas,
streaks). The rules of each type are known before the program is written: a
member added is a member, a key put is the key got, the first in is the first
out. These templates state those rules once.

Each one is `properties.stateful` with the model chosen for you: the model
of a set is Python's `set`, of a map `dict`, of a queue `deque` or `heapq`.
The test supplies how to build the real thing and how each operation is
spelled on it, and random sequences of operations are run on both and
compared after every step.

    behaves_like_set     add / remove / contains [/ members]
    behaves_like_map     put / get / delete [/ items]
    behaves_like_queue   push / pop [/ size]       fifo, lifo or priority
    behaves_like_counter add / get [/ reset]       counts never go missing

Every template takes `reopen`: a function from the real thing to a new one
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
from collections import deque
from collections.abc import Callable, Hashable, Iterable
from typing import Any

from quality import properties as P

Gen = Callable[[random.Random], Any]


class _Box:
    """The real thing, held so a reopen step can replace it in place."""

    def __init__(self, real: Any) -> None:
        self.real = real


def _reopen_step(reopen: Callable[[Any], Any] | None) -> list[P.Step]:
    if reopen is None:
        return []

    def real_reopen(box: _Box) -> None:
        box.real = reopen(box.real)

    return [P.Step("reopen", lambda rng: (), real_reopen, lambda model: None, compare=False)]


def _run(make: Callable[[], Any], model: Callable[[], Any], steps: list[P.Step],
         agree: Callable[[Any, Any], Any] | None, template: str, **opts: Any) -> int:
    opts.setdefault("template", template)
    check = None if agree is None else (lambda box, m: agree(box.real, m))
    return P.stateful(lambda: _Box(make()), model, steps, agree=check, **opts)


def _on_real(op: Callable[..., Any]) -> Callable[..., Any]:
    return lambda box, *args: op(box.real, *args)


def behaves_like_set(make: Callable[[], Any], items: Gen, *, add: Callable[[Any, Hashable], Any],
                     remove: Callable[[Any, Hashable], Any], contains: Callable[[Any, Hashable], bool],
                     members: Callable[[Any], Iterable[Hashable]] | None = None,
                     reopen: Callable[[Any], Any] | None = None, **opts: Any) -> int:
    """The real thing answers membership as a `set` given the same adds and removes would.

    Removing an item that is not there is allowed and changes nothing.
    `contains` is compared after every step; `members`, when given, must list
    exactly the set's items.
    """
    steps = [
        P.Step("add", lambda rng: (items(rng),), _on_real(add), lambda s, x: s.add(x), compare=False),
        P.Step("remove", lambda rng: (items(rng),), _on_real(remove), lambda s, x: s.discard(x), compare=False),
        P.Step("contains", lambda rng: (items(rng),), _on_real(lambda r, x: bool(contains(r, x))),
               lambda s, x: x in s),
        *_reopen_step(reopen),
    ]
    agree = None
    if members is not None:
        def agree(real: Any, model: set[Hashable]) -> None:
            got = set(members(real))
            if got != model:
                raise AssertionError(f"members {sorted(map(repr, got))} but the set holds "
                                     f"{sorted(map(repr, model))}")
    return _run(make, set, steps, agree, "behaves_like_set", **opts)


_MISSING: Any = object()


def behaves_like_map(make: Callable[[], Any], keys: Gen, values: Gen, *, put: Callable[[Any, Any, Any], Any],  # noqa: PLR0913 (a keyword hook per dict operation)
                     get: Callable[[Any, Any], Any], delete: Callable[[Any, Any], Any] | None = None,
                     items: Callable[[Any], Iterable[tuple[Any, Any]]] | None = None, missing: Any = None,
                     reopen: Callable[[Any], Any] | None = None, **opts: Any) -> int:
    """The real thing maps keys to values as a `dict` would.

    `get` of a key never put (or deleted) must return `missing`; a get that
    raises KeyError counts as missing too. The last put wins.
    """
    def real_get(real: Any, key: Any) -> Any:
        try:
            return get(real, key)
        except KeyError:
            return missing

    steps = [
        P.Step("put", lambda rng: (keys(rng), values(rng)), _on_real(put),
               lambda d, k, v: d.__setitem__(k, v), compare=False),
        P.Step("get", lambda rng: (keys(rng),), _on_real(real_get), lambda d, k: d.get(k, missing)),
        *_reopen_step(reopen),
    ]
    if delete is not None:
        steps.append(P.Step("delete", lambda rng: (keys(rng),), _on_real(delete),
                            lambda d, k: d.pop(k, None), compare=False))
    agree = None
    if items is not None:
        def agree(real: Any, model: dict[Any, Any]) -> None:
            got = dict(items(real))
            if got != model:
                raise AssertionError(f"items {got!r} but the map holds {model!r}")
    return _run(make, dict, steps, agree, "behaves_like_map", **opts)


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


def behaves_like_queue(make: Callable[[], Any], items: Gen, *, push: Callable[[Any, Any], Any],  # noqa: PLR0913 (a keyword hook per queue operation)
                       pop: Callable[[Any], Any], size: Callable[[Any], int] | None = None,
                       order: str = "fifo", key: Callable[[Any], Any] = lambda item: item,
                       empty: Any = _MISSING, reopen: Callable[[Any], Any] | None = None, **opts: Any) -> int:
    """The real thing hands items back in `order`: fifo, lifo, or priority
    (smallest `key` first, ties first-in first-out).

    Popping an empty queue must raise, as the model's IndexError does (any
    exception type counts as a refusal only if it is IndexError; pass `empty`
    when the real thing returns a value instead, such as None).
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
        P.Step("push", lambda rng: (items(rng),), _on_real(push), lambda m, x: m.push(x, key), compare=False),
        P.Step("pop", lambda rng: (), _on_real(real_pop), model_pop),
        *_reopen_step(reopen),
    ]
    if size is not None:
        steps.append(P.Step("size", lambda rng: (), _on_real(size), lambda m: m.size()))
    return _run(make, lambda: _QueueModel(order), steps, None, f"behaves_like_queue({order})", **opts)


def behaves_like_counter(make: Callable[[], Any], keys: Gen, *, add: Callable[[Any, Any, int], Any],
                         get: Callable[[Any, Any], int], amounts: Gen = lambda rng: rng.randint(1, 5),
                         reset: Callable[[Any, Any], Any] | None = None,
                         reopen: Callable[[Any], Any] | None = None, **opts: Any) -> int:
    """The real thing counts as a `Counter` would: a key never added reads 0,
    every add is counted, and a reset key reads 0 again."""
    from collections import Counter

    steps = [
        P.Step("add", lambda rng: (keys(rng), amounts(rng)), _on_real(add),
               lambda c, k, n: c.update({k: n}), compare=False),
        P.Step("get", lambda rng: (keys(rng),), _on_real(get), lambda c, k: c[k]),
        *_reopen_step(reopen),
    ]
    if reset is not None:
        steps.append(P.Step("reset", lambda rng: (keys(rng),), _on_real(reset),
                            lambda c, k: c.pop(k, None), compare=False))
    return _run(make, Counter, steps, None, "behaves_like_counter", **opts)
