"""Property templates: a rule stated once and checked over many generated cases.

A template is the shape of a rule that many programs share. A test fills it
in with the program's own function and a generator of inputs to try, and the
template checks the rule against every case instead of the one example its
author thought of.

    idempotent          f(f(x)) == f(x)            doing it twice is doing it once
    idempotent_in_place act; act changes nothing   the same for a poll, a save or a
                        the first act did not      cursor move: side effects, no f(f(x))
    round_trip          decode(encode(x)) == x     nothing lost in storage
    bounded             lo(x) <= f(x) <= hi(x)     stays inside its limits
    monotonic           a <= b  =>  f(a) <= f(b)   more in is never less out
    order_independent   f(shuffle(x)) == f(x)      input order does not matter
    deterministic       f(x) == f(x)               same input, same answer
    nothing_lost        f(x) is x rearranged       nothing dropped, nothing invented
    postcondition       holds(x, f(x))             every answer passes a check that
                                                   is easier than computing it
    in_order            a resumable walk, joined   nothing skipped, nothing repeated
                        up across cycles, reads
                        its order round and round
    metamorphic         change x in a known way,   for when the right answer is
                        f changes in a known way   unknown but its direction is not
    undoes              do then undo on a state    restores it exactly
                        leaves it as it was
    matches_reference   f(x) == reference(x)       a rewrite against the slow,
                                                   obvious or old version
    never_crashes       f(x) raises nothing        hostile input is handled, not fatal
                        outside `allowed`
    equivalence_relation  a ~ a; a ~ b => b ~ a;   "the same as" can be trusted to
                        a ~ b ~ c => a ~ c         group things, whatever comes first
    stateful            random steps on the real   after every step, the real thing
                        thing and a simple model   agrees with the model

structures.py has the templates for data structures, failures.py those for
what happens when something goes wrong, and threads.py those for several
threads at once and for time.

`for_all` is the general form the others are built on: any rule about one
case. Reach for it only when no template states the rule; a rule that keeps
coming up in `for_all` checks is a template missing from this file.
`stateful` is a `for_all` whose case is a whole generated history of
steps, checked after every step; `in_order` checks the walks a generated
history made.

Cases come from `random.Random(seed)` for each seed in `seeds`, so every run
checks the same cases, and a failure names the template, the seed and the
case. A generator may return `SKIP` for a case the rule does not cover;
`min_cases` then guards against a generator that stopped producing any.

The function under test gets a copy of each case. Without that, one that
changes its input in place is compared with its own change and always agrees.

PROPERTY_SEED_OFFSET (an integer, default 0) shifts every seed by that much,
so a scheduled run can search cases no local run has tried while a local run
stays the same every time. A failure names the shifted seed; set the same
offset to replay it.

Standard library only, so another program can take this file as it is.
"""
from __future__ import annotations

import copy
import operator
import os
import random
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_SEEDS = range(200)


def _seed_offset() -> int:
    try:
        return int(os.environ.get("PROPERTY_SEED_OFFSET", "0") or 0)
    except ValueError:
        return 0


class _Skip:
    def __repr__(self) -> str:
        return "SKIP"


SKIP: Any = _Skip()

Gen = Callable[[random.Random], Any]


class PropertyFailure(AssertionError):
    """A template's rule broke; the message names the template, seed and case."""


def _short(value: Any, limit: int = 400) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + f"... ({len(text)} chars)"


def for_all(
    cases: Gen,
    check: Callable[[Any], Any],
    *,
    seeds: Iterable[int] = DEFAULT_SEEDS,
    min_cases: int = 1,
    template: str = "for_all",
) -> int:
    """Run `check(case)` on every generated case; returns how many ran.

    `check` fails by raising AssertionError or by returning False. Any other
    return, None included, is a pass. A stateful generator may assert its
    invariant after every step; that failure is reported against its seed too.
    """
    ran = 0
    offset = _seed_offset()
    for seed in (s + offset for s in seeds):
        try:
            case = cases(random.Random(seed))
        except PropertyFailure:
            raise
        except AssertionError as exc:
            raise PropertyFailure(f"{template} broken at seed {seed}, while generating: {exc}") from exc
        if case is SKIP:
            continue
        ran += 1
        try:
            verdict = check(case)
        except PropertyFailure:
            raise
        except AssertionError as exc:
            raise PropertyFailure(f"{template} broken at seed {seed}: {exc}\n  case: {_short(case)}") from exc
        except Exception as exc:
            # An error the rule did not expect is a failure too, and it needs
            # the same seed and case to be replayed.
            raise PropertyFailure(f"{template} broken at seed {seed}: raised {type(exc).__name__}: {exc}\n"
                                  f"  case: {_short(case)}") from exc
        if verdict is False:
            raise PropertyFailure(f"{template} broken at seed {seed}\n  case: {_short(case)}")
    if ran < min_cases:
        raise PropertyFailure(f"{template}: only {ran} cases ran, wanted at least {min_cases}; "
                              "the generator is skipping almost everything")
    return ran


def _expect(ok: bool, detail: Callable[[], str]) -> None:
    if not ok:
        raise AssertionError(detail())


def _own(x: Any) -> Any:
    """A copy of `x` for the function under test to change as it likes.

    Where a full copy fails (a lock inside) or is not equal to `x` (objects
    compared by identity), only the outer container is copied. Failing that
    too, it is `x` itself, and a change made in place goes unseen.
    """
    for copier in (copy.deepcopy, copy.copy):
        try:
            own = copier(x)
            if own == x:
                return own
        except Exception:
            continue
    return x


def idempotent(f: Callable[[Any], Any], cases: Gen, *, eq: Callable[[Any, Any], bool] = operator.eq,
               **opts: Any) -> int:
    """f(f(x)) == f(x)."""
    def check(x: Any) -> None:
        once = f(_own(x))
        twice = f(_own(once))
        _expect(eq(twice, once), lambda: f"f(f(x)) = {_short(twice)} but f(x) = {_short(once)}")
    return for_all(cases, check, template="idempotent", **opts)


def idempotent_in_place(act: Callable[[Any], Any], cases: Gen, *, observe: Callable[[Any], Any] | None = None,
                        same_result: bool = True, **opts: Any) -> int:
    """For a generated system: act(system) twice changes nothing the first did not.

    `idempotent` for operations with side effects (a poll, a save, a cursor
    move), where f(f(x)) has no meaning. With `observe`, what it sees of the
    system after the second act must equal what it saw after the first; with
    `same_result`, the second act must also return what the first did. A
    report that is news once and silent after (a poll) wants the state
    observed and same_result=False.
    """
    def check(system: Any) -> None:
        first = act(system)
        seen = observe(system) if observe is not None else None
        again = act(system)
        if same_result:
            _expect(again == first, lambda: f"acting again returned {_short(again)}, the first time {_short(first)}")
        if observe is not None:
            after = observe(system)
            _expect(after == seen, lambda: f"acting again left {_short(after)}, the first time {_short(seen)}")
    return for_all(cases, check, template="idempotent_in_place", **opts)


def round_trip(encode: Callable[[Any], Any], decode: Callable[[Any], Any], cases: Gen, *,
               eq: Callable[[Any, Any], bool] = operator.eq, **opts: Any) -> int:
    """decode(encode(x)) == x."""
    def check(x: Any) -> None:
        back = decode(encode(_own(x)))
        _expect(eq(back, x), lambda: f"came back as {_short(back)}")
    return for_all(cases, check, template="round_trip", **opts)


def bounded(f: Callable[[Any], Any], cases: Gen, *, lo: Callable[[Any], Any] | None = None,
            hi: Callable[[Any], Any] | None = None, **opts: Any) -> int:
    """lo(x) <= f(x) <= hi(x); either bound may be left out."""
    def check(x: Any) -> None:
        got = f(_own(x))
        if lo is not None:
            low = lo(x)
            _expect(low <= got, lambda: f"{_short(got)} is below the lower bound {_short(low)}")
        if hi is not None:
            high = hi(x)
            _expect(got <= high, lambda: f"{_short(got)} is above the upper bound {_short(high)}")
    return for_all(cases, check, template="bounded", **opts)


def monotonic(f: Callable[[Any], Any], pairs: Gen, **opts: Any) -> int:
    """For each generated (a, b) with a <= b: f(a) <= f(b)."""
    def check(pair: tuple[Any, Any]) -> None:
        a, b = pair
        fa, fb = f(_own(a)), f(_own(b))
        _expect(fa <= fb, lambda: f"f(a) = {_short(fa)} > f(b) = {_short(fb)} for a <= b")
    return for_all(pairs, check, template="monotonic", **opts)


def order_independent(f: Callable[[list[Any]], Any], cases: Gen, **opts: Any) -> int:
    """f(shuffled x) == f(x) for a list x; the shuffle is seeded by the case."""
    def check(x: list[Any]) -> None:
        shuffled = list(x)
        random.Random(len(x)).shuffle(shuffled)
        a, b = f(_own(list(x))), f(_own(shuffled))
        _expect(a == b, lambda: f"{_short(a)} != {_short(b)} after a shuffle")
    return for_all(cases, check, template="order_independent", **opts)


def deterministic(f: Callable[[Any], Any], cases: Gen, **opts: Any) -> int:
    """f(x) == f(x) across two calls."""
    def check(x: Any) -> None:
        a, b = f(_own(x)), f(_own(x))
        _expect(a == b, lambda: f"{_short(a)} then {_short(b)}")
    return for_all(cases, check, template="deterministic", **opts)


def postcondition(f: Callable[[Any], Any], cases: Gen, holds: Callable[[Any, Any], Any], **opts: Any) -> int:
    """holds(x, f(x)) for every case: the answer passes a check that is easier
    than computing it (a piece is found in the text, a share is in range, a
    match on one path is a match on the other). `holds` fails by returning
    False or by raising AssertionError with its own message."""
    def check(x: Any) -> None:
        out = f(_own(x))
        try:
            verdict = holds(x, out)
        except AssertionError as exc:
            raise AssertionError(f"f(x) = {_short(out)}: {exc}") from exc
        _expect(verdict is not False, lambda: f"f(x) = {_short(out)} fails the postcondition")
    return for_all(cases, check, template="postcondition", **opts)


def nothing_lost(f: Callable[[Any], Sequence[Hashable]], cases: Gen, *,
                 expected: Callable[[Any], Iterable[Hashable]] = lambda x: x, **opts: Any) -> int:
    """f(x) holds exactly the items of expected(x) (default x), each as often."""
    def check(x: Any) -> None:
        check_nothing_lost(f(_own(x)), expected(x))
    return for_all(cases, check, template="nothing_lost", **opts)


def check_nothing_lost(got: Iterable[Hashable], want: Iterable[Hashable]) -> None:
    """Raise AssertionError unless `got` is `want` rearranged."""
    have, need = Counter(got), Counter(want)
    if have != need:
        lost = list((need - have).elements())[:10]
        extra = list((have - need).elements())[:10]
        raise AssertionError(f"lost {_short(lost)}, invented or repeated {_short(extra)}")


def in_order(walks: Callable[[Any], Mapping[str, tuple[Sequence[Hashable], Sequence[Hashable]]]], cases: Gen,
             **opts: Any) -> int:
    """Every named walk of a generated history reads its order round and round.

    `cases` generates a whole history (cycles, cut-offs, restarts) and keeps
    what was reached; `walks(history)` names each walk in it as
    (reached, order). A failure names the walk and the position.
    """
    def check(history: Any) -> None:
        for name, (reached, order) in walks(history).items():
            try:
                check_in_order(reached, order)
            except AssertionError as exc:
                raise AssertionError(f"walk {name!r}: {exc}") from exc
    return for_all(cases, check, template="in_order", **opts)


def check_in_order(reached: Sequence[Hashable], order: Sequence[Hashable]) -> None:
    """Raise AssertionError unless `reached` is `order` read from the top, wrapping round.

    The invariant for a resumable walk: join what every cycle actually
    reached, in cycle order. A skipped item and a repeated one both break it,
    and the message says which position went wrong.
    """
    if not order:
        if reached:
            raise AssertionError(f"reached {len(reached)} items of an empty order")
        return
    for i, item in enumerate(reached):
        want = order[i % len(order)]
        if item != want:
            raise AssertionError(f"position {i}: reached {item!r}, expected {want!r} "
                                 f"(pass {i // len(order) + 1}, step {i % len(order) + 1} of {len(order)})")


def metamorphic(f: Callable[[Any], Any], cases: Gen, *, change: Callable[[Any], Any],
                expect: Callable[[Any, Any], bool], **opts: Any) -> int:
    """expect(f(x), f(change(x))) for every case.

    For code whose right answer cannot be written down (a search, a ranking,
    a classifier) but whose response to a change can: adding a filter term
    never adds results, widening a radius never loses them.
    """
    def check(x: Any) -> None:
        before, after = f(_own(x)), f(change(_own(x)))
        _expect(expect(before, after), lambda: f"before the change {_short(before)}, after {_short(after)}")
    return for_all(cases, check, template="metamorphic", **opts)


def undoes(do: Callable[[Any, Any], Any], undo: Callable[[Any, Any], Any], cases: Gen, *,
           snapshot: Callable[[Any], Any] = copy.deepcopy, **opts: Any) -> int:
    """For each generated (state, arg): undo(state, do(state, arg)) leaves state as it was.

    `round_trip` is the pure form (decode(encode(x)) == x); this one is for
    operations that change a state in place: add then remove, open then close.
    The undo gets what the do returned, its receipt: the id an add handed
    out, the handle an open made.
    """
    def check(case: tuple[Any, Any]) -> None:
        state, arg = case
        before = snapshot(state)
        undo(state, do(state, arg))
        after = snapshot(state)
        _expect(after == before, lambda: f"left {_short(after)}, was {_short(before)}")
    return for_all(cases, check, template="undoes", **opts)


def matches_reference(f: Callable[[Any], Any], reference: Callable[[Any], Any], cases: Gen, *,
                      eq: Callable[[Any, Any], bool] = operator.eq, **opts: Any) -> int:
    """f(x) == reference(x): a rewrite against the old version, a fast path against the obvious one."""
    def check(x: Any) -> None:
        got, want = f(_own(x)), reference(_own(x))
        _expect(eq(got, want), lambda: f"got {_short(got)}, the reference gives {_short(want)}")
    return for_all(cases, check, template="matches_reference", **opts)


def never_crashes(f: Callable[[Any], Any], cases: Gen, *,
                  allowed: tuple[type[BaseException], ...] = (), **opts: Any) -> int:
    """f(x) returns, or raises only one of `allowed`, for every generated input.

    The fuzz template: generate hostile input (empty, huge, wrong types,
    unicode, truncated JSON) and check only that nothing escapes.
    """
    def check(x: Any) -> None:
        try:
            f(x)
        except allowed:
            return
        except AssertionError:
            raise
        except Exception as exc:
            raise AssertionError(f"raised {type(exc).__name__}: {exc}") from exc
    return for_all(cases, check, template="never_crashes", **opts)


def equivalence_relation(same: Callable[[Any, Any], bool], triples: Gen, *, transitive: bool = True,
                         **opts: Any) -> int:
    """For each generated (a, b, c): a is the same as itself, a ~ b says what
    b ~ a does, and a ~ b with b ~ c gives a ~ c.

    A relation that breaks the last rule groups things differently depending
    on which it meets first. transitive=False drops that rule, for a
    likeness that is not meant to chain; say in the test why that is safe.
    With it on, some generated triple must chain, or the rule went untested.
    """
    chains = 0

    def alike(x: Any, y: Any) -> bool:
        return bool(same(_own(x), _own(y)))

    def check(triple: tuple[Any, Any, Any]) -> None:
        nonlocal chains
        a, b, c = triple
        _expect(alike(a, a), lambda: f"{_short(a)} is not the same as itself")
        ab = alike(a, b)
        _expect(ab == alike(b, a), lambda: f"{_short(a)} ~ {_short(b)} is {ab}, but the other way round {not ab}")
        if transitive and ab and alike(b, c) and a != b and b != c and a != c:
            chains += 1
            _expect(alike(a, c), lambda: f"{_short(a)} ~ {_short(b)} ~ {_short(c)}, but the first and last differ")

    ran = for_all(triples, check, template="equivalence_relation", **opts)
    if transitive and not chains:
        raise PropertyFailure("equivalence_relation: no generated triple had a ~ b ~ c with different items, "
                              "so the chain rule was never tested")
    return ran


@dataclass(frozen=True)
class Step:
    """One kind of step for `stateful`: the same call made on the real thing and on the model.

    `args` draws the step's arguments. `real(system, *args)` and
    `model(state, *args)` each perform it and return a result; with
    `compare`, the two results must be equal. A step that raises (other than
    AssertionError) has `Raised(<exception type>)` as its result, so a model
    states a refusal by raising the same type: the real thing must refuse
    exactly when the model does.
    """

    name: str
    args: Callable[[random.Random], tuple[Any, ...]]
    real: Callable[..., Any]
    model: Callable[..., Any]
    compare: bool = True


@dataclass(frozen=True)
class Raised:
    """A step's result when it raised: compared by exception type, not message."""

    kind: type[BaseException]

    def __repr__(self) -> str:
        return f"raised {self.kind.__name__}"


def _own_args(args: tuple[Any, ...]) -> tuple[Any, ...]:
    """Step arguments, copied: the real thing and the model must not see each other's changes to them."""
    return tuple(_own(arg) for arg in args)


def _outcome(call: Callable[..., Any], *args: Any) -> Any:
    try:
        return call(*args)
    except AssertionError:
        raise
    except Exception as exc:
        return Raised(type(exc))


def stateful(make_real: Callable[[], Any], make_model: Callable[[], Any], steps: Sequence[Step], *,
             length: tuple[int, int] = (1, 30), agree: Callable[[Any, Any], Any] | None = None,
             template: str = "stateful", **opts: Any) -> int:
    """Random sequences of steps on the real thing and on a simple model, compared after every step.

    The model is the obvious version (a list, a dict, a set) of what the real
    thing promises. Each case builds both fresh, applies `length` random
    steps to each, and fails at the first step where their results differ or
    `agree(real, model)` is False or raises. The failure lists the steps that
    led there, so the history is the reproduction.
    """
    def history(rng: random.Random) -> int:
        real, model = make_real(), make_model()
        done: list[str] = []
        for _ in range(rng.randint(*length)):
            step = rng.choice(list(steps))
            args = step.args(rng)
            done.append(f"{step.name}{_short(args, 80)}")
            got = _outcome(step.real, real, *_own_args(args))
            want = _outcome(step.model, model, *_own_args(args))
            if not step.compare and (isinstance(got, Raised) or isinstance(want, Raised)) and got != want:
                raise AssertionError(f"{step.name}: real {_short(got)}, model {_short(want)}; "
                                     f"steps: {' -> '.join(done)}")
            if step.compare and got != want:
                raise AssertionError(f"{step.name} returned {_short(got)}, the model {_short(want)}; "
                                     f"steps: {' -> '.join(done)}")
            if agree is not None:
                try:
                    verdict = agree(real, model)
                except AssertionError as exc:
                    raise AssertionError(f"{exc}; steps: {' -> '.join(done)}") from exc
                if verdict is False:
                    raise AssertionError(f"real and model disagree; steps: {' -> '.join(done)}")
        return len(done)

    return for_all(history, lambda n: None, template=template, **opts)
