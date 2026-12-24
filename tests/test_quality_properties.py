"""The property templates themselves: each passes a rule that holds and
catches one that does not, naming the seed that broke it."""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import properties as P  # noqa: E402


@pytest.fixture(autouse=True)
def _no_seed_offset(monkeypatch):
    """These tests are about the templates: they read the seeds a failure names."""
    monkeypatch.delenv("PROPERTY_SEED_OFFSET", raising=False)


def ints(rng):
    return rng.randint(-1_000, 1_000)


def int_lists(rng):
    return [rng.randint(-50, 50) for _ in range(rng.randint(0, 30))]


def _broken(fn, *args, **kwargs) -> str:
    with pytest.raises(P.PropertyFailure) as caught:
        fn(*args, **kwargs)
    return str(caught.value)


def test_idempotent():
    assert P.idempotent(abs, ints) == len(P.DEFAULT_SEEDS)
    assert "idempotent broken at seed" in _broken(P.idempotent, lambda x: x + 1, ints)


def _sorts_its_input(xs):
    xs.sort()
    return xs


def _drops_one(xs):
    xs.pop()
    return xs


def two_or_more(rng):
    return [rng.randint(-50, 50) for _ in range(rng.randint(2, 30))]


@pytest.mark.parametrize("run", [
    lambda: P.idempotent(lambda xs: xs.append(1) or xs, two_or_more),
    lambda: P.round_trip(_sorts_its_input, lambda xs: xs, two_or_more),
    lambda: P.nothing_lost(_drops_one, two_or_more),
    lambda: P.matches_reference(_sorts_its_input, lambda xs: xs, two_or_more),
    lambda: P.postcondition(_drops_one, two_or_more, lambda xs, out: len(out) == len(xs)),
    lambda: P.stateful(list, list, [P.Step("add", lambda rng: (two_or_more(rng),),
                                           lambda real, xs: real.append(_sorts_its_input(xs)),
                                           lambda model, xs: model.append(xs))], agree=lambda a, b: a == b),
    lambda: P.equivalence_relation(lambda a, b: _sorts_its_input(a) == b,
                                   lambda rng: tuple(two_or_more(rng) for _ in range(3)), transitive=False),
])
def test_a_function_that_changes_its_input_is_not_compared_with_its_own_change(run):
    _broken(run)


def test_correct_code_on_things_that_cannot_be_copied_still_passes():
    class Thing:
        """Compared by identity, so a copy of it is another thing."""

    P.nothing_lost(lambda xs: xs[::-1], lambda rng: [Thing() for _ in range(3)])
    P.matches_reference(lambda x: x, lambda x: x, lambda rng: Thing())
    locked = lambda rng: [threading.Lock(), rng.randint(0, 9)]  # noqa: E731
    P.nothing_lost(lambda xs: xs[::-1], locked)
    _broken(P.nothing_lost, lambda xs: xs.pop() is None or xs, locked)


def test_equivalence_relation():
    def triples(rng):
        return tuple(rng.randint(0, 30) for _ in range(3))
    P.equivalence_relation(lambda a, b: a % 3 == b % 3, triples)
    assert "not the same as itself" in _broken(P.equivalence_relation, lambda a, b: a != b, triples)
    assert "the other way round" in _broken(P.equivalence_relation, lambda a, b: a <= b, triples)

    def close(a, b):
        return abs(a - b) <= 3
    assert "the first and last differ" in _broken(P.equivalence_relation, close, triples)
    P.equivalence_relation(close, triples, transitive=False)
    assert "never tested" in _broken(P.equivalence_relation, close, lambda rng: (5, 6, 5))


def test_round_trip():
    P.round_trip(json.dumps, json.loads, int_lists)
    assert "came back as" in _broken(P.round_trip, json.dumps, lambda s: json.loads(s)[:1], int_lists)


def test_bounded():
    P.bounded(abs, ints, lo=lambda x: 0, hi=lambda x: 1_000)
    assert "below the lower bound" in _broken(P.bounded, lambda x: x, ints, lo=lambda x: 0)
    assert "above the upper bound" in _broken(P.bounded, lambda x: x * 2, ints, hi=lambda x: 1_000)


def test_monotonic():
    def pairs(rng):
        a, b = sorted((ints(rng), ints(rng)))
        return a, b
    P.monotonic(lambda x: x ** 3, pairs)
    assert "monotonic broken" in _broken(P.monotonic, lambda x: x * x, pairs)


def test_order_independent():
    P.order_independent(sorted, int_lists)
    assert "after a shuffle" in _broken(P.order_independent, lambda xs: xs[:1], lambda rng: [1, 2, 3, rng.randint(4, 9)])


def test_a_function_against_itself_shows_whether_it_is_deterministic():
    P.matches_reference(sorted, sorted, int_lists)
    calls = iter(range(10**6))

    def count(x):
        return next(calls)
    _broken(P.matches_reference, count, count, ints)


# -------------------------------------------------- a pass that checked nothing

@pytest.mark.parametrize("verdict", [False, 0, [], "what is wrong"])
def test_anything_false_or_a_message_fails_a_check(verdict):
    step = P.Step("noop", lambda rng: (), lambda real: None, lambda model: None)
    for run in (lambda: P.for_all(ints, lambda x: verdict),
                lambda: P.postcondition(abs, ints, lambda x, out: verdict),
                lambda: P.metamorphic(abs, ints, change=abs, expect=lambda a, b: verdict),
                lambda: P.stateful(list, list, [step], agree=lambda real, model: verdict)):
        assert (verdict or "the check failed") in _broken(run)


class Pile:
    def __init__(self):
        self.items = []

    def grow(self):
        self.items.append(1)
        return self.items


def test_live_state_is_not_compared_with_itself():
    pile = Pile()
    _broken(P.idempotent_in_place, Pile.grow, lambda rng: Pile())
    _broken(P.idempotent_in_place, Pile.grow, lambda rng: Pile(), observe=lambda p: p.items, same_result=False)
    _broken(P.idempotent, lambda x: pile.grow(), ints)
    _broken(P.order_independent, lambda x: pile.grow(), lambda rng: [1, 2, 3])
    _broken(P.matches_reference, lambda x: pile.grow(), lambda x: pile.grow(), ints)
    _broken(P.undoes, lambda p, arg: p.grow(), lambda p, got: None, lambda rng: (Pile(), 0), snapshot=lambda p: p.items)


def test_a_state_that_equals_no_copy_of_itself_asks_for_a_snapshot():
    msg = _broken(P.undoes, lambda p, arg: p.grow(), lambda p, got: p.items.pop(), lambda rng: (Pile(), 0))
    assert "pass snapshot=" in msg


def test_an_act_that_returns_nothing_needs_observe():
    assert "pass observe" in _broken(P.idempotent_in_place, lambda p: p.items.append(1), lambda rng: Pile())
    with pytest.raises(ValueError):
        P.idempotent_in_place(Pile.grow, lambda rng: Pile(), same_result=False)


def test_a_walk_that_reached_nothing_went_untested():
    assert "'w'" in _broken(P.in_order, lambda h: {"v": ([1], [1, 2]), "w": ([], [1, 2])}, ints)
    _broken(P.in_order, lambda h: {}, ints)


def test_code_that_was_never_run_did_not_survive_anything():
    async def bad(x):
        raise ValueError

    def lazy(x):
        yield int("zz")
    for f in (bad, lazy):
        assert "ran none of it" in _broken(P.never_crashes, f, ints)
    _broken(P.never_crashes, lambda x: list(lazy(x)), ints)


def test_nothing_to_compare_is_refused():
    with pytest.raises(ValueError):
        P.bounded(abs, ints)
    with pytest.raises(ValueError):
        P.stateful(list, list, [P.Step("x", lambda rng: (), len, len, compare=False)])


def test_an_expect_that_forgot_to_answer_is_caught():
    assert "neither yes nor no" in _broken(P.metamorphic, abs, ints, change=abs, expect=lambda a, b: None)


def test_every_position_gets_shuffled():
    _broken(P.order_independent, lambda x: x[0], lambda rng: rng.sample(range(100), 5))


def test_an_error_while_generating_or_agreeing_names_the_seed():
    assert "seed 0" in _broken(P.for_all, lambda rng: {}["x"], abs)
    step = P.Step("noop", lambda rng: (), lambda real: None, lambda model: None)
    msg = _broken(P.stateful, list, list, [step], agree=lambda real, model: real[0])
    assert "seed 0" in msg and "IndexError" in msg and "steps: noop" in msg
    step = P.Step("add", lambda rng: "ab", list.append, list.append)
    assert "must return a tuple" in _broken(P.stateful, list, list, [step])


def test_nothing_lost():
    P.nothing_lost(sorted, int_lists)
    assert "lost" in _broken(P.nothing_lost, lambda xs: sorted(set(xs)), lambda rng: [1, 1, rng.randint(2, 9)])
    assert "invented or repeated [99]" in _broken(P.nothing_lost, lambda xs: xs + [99], int_lists)


def test_postcondition():
    P.postcondition(sorted, int_lists, lambda xs, out: all(a <= b for a, b in zip(out, out[1:])))
    assert "fails the postcondition" in _broken(P.postcondition, lambda xs: xs[::-1], lambda rng: [1, 2, rng.randint(3, 9)],
                                                lambda xs, out: out[0] <= out[-1])

    def first_is_smallest(xs, out):
        assert out[0] == min(xs), f"{out[0]} is not the smallest"
    assert "is not the smallest" in _broken(P.postcondition, lambda xs: xs, lambda rng: [5, rng.randint(0, 4)],
                                            first_is_smallest)


def test_check_in_order_names_the_position_that_went_wrong():
    order = ["a", "b", "c"]
    P.check_in_order(["a", "b", "c", "a"], order)            # round and round
    P.check_in_order([], order)
    with pytest.raises(AssertionError, match=r"position 2: reached 'a', expected 'c' \(pass 1, step 3 of 3\)"):
        P.check_in_order(["a", "b", "a"], order)            # skipped c
    with pytest.raises(AssertionError, match="position 1"):
        P.check_in_order(["a", "a"], order)                 # repeated a
    with pytest.raises(AssertionError, match="empty order"):
        P.check_in_order(["a"], [])


def test_for_all_reports_the_seed_for_a_failure_while_generating():
    def generator(rng):
        assert rng.random() < 0.9, "step invariant broke"
        return 1
    message = _broken(P.for_all, generator, lambda case: None)
    assert "while generating: step invariant broke" in message


def test_for_all_treats_false_as_a_failure_and_none_as_a_pass():
    P.for_all(ints, lambda x: None)
    assert "for_all broken at seed 0" in _broken(P.for_all, ints, lambda x: False)


def test_a_generator_that_skips_everything_is_itself_a_failure():
    assert P.for_all(lambda rng: P.SKIP if rng.random() < 0.5 else 1, lambda x: True, min_cases=50) >= 50
    assert "only 0 cases ran" in _broken(P.for_all, lambda rng: P.SKIP, lambda x: True)


def test_the_same_seeds_give_the_same_cases():
    seen: list[list[int]] = []
    for _ in range(2):
        cases: list[int] = []
        P.for_all(ints, cases.append, seeds=range(20))
        seen.append(cases)
    assert seen[0] == seen[1]


def test_metamorphic():
    def search(case):
        words, query = case
        return [w for w in words if all(term in w for term in query)]

    def cases(rng):
        words = ["".join(rng.choice("abc") for _ in range(rng.randint(1, 5))) for _ in range(20)]
        return words, [rng.choice("abc")]

    def narrower(case):
        return case[0], case[1] + ["c"]

    P.metamorphic(search, cases, change=narrower, expect=lambda before, after: set(after) <= set(before))
    message = _broken(P.metamorphic, search, cases, change=narrower,
                      expect=lambda before, after: len(after) == len(before))
    assert "before the change" in message


def test_undoes():
    def cases(rng):
        return set(rng.sample(range(50), rng.randint(0, 10))), rng.randint(0, 60)

    def add(s, x):
        s.add(x)
        return x                        # the receipt: what to take back out

    P.undoes(add, lambda s, x: s.discard(x),
             lambda rng: (lambda st, x: (st - {x}, x))(*cases(rng)))       # x not already in s
    # Adding something already present and then removing it loses it: a real undo bug.
    assert "left" in _broken(P.undoes, add, lambda s, x: s.discard(x),
                             lambda rng: ({1, 2, 3}, rng.choice([1, 2, 3])))


def test_matches_reference():
    def fast_sum(xs):
        return sum(xs)

    def obvious_sum(xs):
        total = 0
        for x in xs:
            total += x
        return total

    P.matches_reference(fast_sum, obvious_sum, int_lists)
    assert "the reference gives" in _broken(P.matches_reference, lambda xs: sum(xs[1:]), obvious_sum,
                                            lambda rng: [rng.randint(1, 9)] + int_lists(rng))


def test_never_crashes():
    def hostile(rng):
        return rng.choice(["", "{", "[1,", "null", "\x00", "é" * 5, '{"a": 1}', "9" * 400])

    def parse_or_none(text):
        try:
            return json.loads(text)
        except ValueError:
            return None

    P.never_crashes(parse_or_none, hostile)
    P.never_crashes(json.loads, hostile, allowed=(ValueError,))
    assert "raised JSONDecodeError" in _broken(P.never_crashes, json.loads, hostile)


class _BoundedQueue:
    """Keeps the newest `size` items. The buggy one forgets to drop the oldest."""

    def __init__(self, size=3, buggy=False):
        self.items, self.size, self.buggy = [], size, buggy

    def push(self, x):
        self.items.append(x)
        if len(self.items) > self.size and not (self.buggy and x == 7):
            self.items.pop(0)

    def pop(self):
        return self.items.pop(0) if self.items else None


def _queue_steps():
    def model_push(m, x):
        m.append(x)
        del m[:-3]

    return [
        P.Step("push", lambda rng: (rng.randint(0, 9),), lambda q, x: q.push(x), model_push),
        P.Step("pop", lambda rng: (), lambda q: q.pop(), lambda m: m.pop(0) if m else None),
    ]


def test_stateful_agrees_with_the_model_after_every_step():
    assert P.stateful(_BoundedQueue, list, _queue_steps(), agree=lambda q, m: q.items == m) == len(P.DEFAULT_SEEDS)


def test_stateful_names_the_steps_that_lead_to_the_bug():
    message = _broken(P.stateful, lambda: _BoundedQueue(buggy=True), list, _queue_steps(),
                      agree=lambda q, m: q.items == m)
    assert "stateful broken at seed" in message and "push(7,)" in message and "steps:" in message


def test_idempotent_in_place():
    class Cursor:
        def __init__(self, pending):
            self.at, self.pending = 0, pending

        def apply_pending(self):            # right: a record is used once
            self.at, self.pending = self.at + self.pending, 0
            return self.at

        def apply_again(self):              # the walk bug: the old record re-applied
            self.at += self.pending
            return self.at

    def cursors(rng):
        return Cursor(rng.randint(1, 9))

    P.idempotent_in_place(Cursor.apply_pending, cursors, observe=lambda c: c.at)
    assert "acting again returned" in _broken(P.idempotent_in_place, Cursor.apply_again, cursors)
    assert "acting again left" in _broken(P.idempotent_in_place, Cursor.apply_again, cursors,
                                          observe=lambda c: c.at, same_result=False)


def test_in_order_names_the_walk_that_jumped():
    order = list("abcdef")

    def history(rng):
        k = rng.randint(1, 5)
        return {"good": order[:k] + order[k:] + order[:2], "skips": order[:k] + order[k + 1:]}

    P.in_order(lambda h: {"good": (h["good"], order)}, history)
    assert "walk 'skips': position" in _broken(P.in_order, lambda h: {"skips": (h["skips"], order)}, history)


def test_stateful_compares_refusals_by_their_type():
    def model_take(m, n):
        if n > len(m):
            raise ValueError(n)
        del m[:n]

    def right_take(q, n):
        if n > len(q.items):
            raise ValueError("not enough")
        del q.items[:n]

    def lax_take(q, n):                     # takes what is there instead of refusing
        del q.items[:n]

    push = P.Step("push", lambda rng: (rng.randint(0, 9),), lambda q, x: q.items.append(x), lambda m, x: m.append(x))

    def steps(take):
        return [push, push, P.Step("take", lambda rng: (rng.randint(0, 3),), take, model_take)]

    agree = lambda q, m: q.items == m  # noqa: E731
    P.stateful(lambda: _BoundedQueue(size=99), list, steps(right_take), agree=agree)
    message = _broken(P.stateful, lambda: _BoundedQueue(size=99), list, steps(lax_take), agree=agree)
    assert "the model raised ValueError" in message


def test_an_unexpected_error_in_a_check_is_reported_with_its_seed_and_case():
    message = _broken(P.round_trip, json.dumps, lambda s: json.loads(s[:-1]), lambda rng: [rng.randint(0, 9)])
    assert "round_trip broken at seed 0: raised JSONDecodeError" in message and "case: [" in message


def test_a_seed_offset_tries_new_cases_and_names_the_seed_it_broke_at(monkeypatch):
    plain: list[int] = []
    P.for_all(ints, plain.append, seeds=range(20))
    monkeypatch.setenv("PROPERTY_SEED_OFFSET", "1000")
    shifted: list[int] = []
    P.for_all(ints, shifted.append, seeds=range(20))
    assert shifted != plain
    assert shifted == [ints(__import__("random").Random(s)) for s in range(1000, 1020)]
    assert "broken at seed 1000" in _broken(P.for_all, ints, lambda x: False)
