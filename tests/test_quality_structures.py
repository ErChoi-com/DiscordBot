"""The data-structure templates themselves: each passes a correct structure
and catches a broken one, naming the template and the steps that broke it."""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import properties as P  # noqa: E402
from quality import structures as S  # noqa: E402


@pytest.fixture(autouse=True)
def _no_seed_offset(monkeypatch):
    monkeypatch.delenv("PROPERTY_SEED_OFFSET", raising=False)


def small(rng):
    return rng.randint(0, 6)


def _broken(fn, *args, **kwargs) -> str:
    with pytest.raises(P.PropertyFailure) as caught:
        fn(*args, **kwargs)
    return str(caught.value)


# ------------------------------------------------------------------ set

def test_a_set_behaves_like_a_set():
    S.behaves_like(set, S.a_set(
        small, add=set.add, remove=set.discard, contains=set.__contains__, members=iter))


def test_a_set_that_forgets_on_a_second_add_is_caught():
    class Toggle(set):
        def add(self, x):
            super().discard(x) if x in self else super().add(x)
    msg = _broken(S.behaves_like, Toggle, S.a_set(
              small, add=Toggle.add, remove=Toggle.discard, contains=Toggle.__contains__))
    assert "behaves_like(set) broken at seed" in msg and "add" in msg


def test_a_set_that_lists_a_removed_member_is_caught():
    class Lazy:
        def __init__(self):
            self.live, self.ever = set(), set()

        def add(self, x):
            self.live.add(x)
            self.ever.add(x)

    msg = _broken(S.behaves_like, Lazy, S.a_set(
              small, add=Lazy.add, remove=lambda s, x: s.live.discard(x), contains=lambda s, x: x in s.live,
              members=lambda s: s.ever))
    assert "members" in msg


def test_a_set_that_loses_members_on_reopen_is_caught(tmp_path):
    path = tmp_path / "set.json"

    def reopen_dropping_one(real):
        path.write_text(json.dumps(sorted(real)[1:]), encoding="utf-8")
        return set(json.loads(path.read_text(encoding="utf-8")))

    S.behaves_like(set, S.a_set(
        small, add=set.add, remove=set.discard, contains=set.__contains__),
        reopen=lambda real: set(json.loads(json.dumps(sorted(real)))))
    msg = _broken(S.behaves_like, set, S.a_set(
              small, add=set.add, remove=set.discard, contains=set.__contains__, members=iter),
              reopen=reopen_dropping_one)
    assert "reopen" in msg


# ------------------------------------------------------------------ map

def test_a_dict_behaves_like_a_map():
    S.behaves_like(dict, S.a_map(
        small, small, put=dict.__setitem__, get=dict.get, delete=lambda d, k: d.pop(k, None), items=dict.items))


def test_a_map_where_the_first_put_wins_is_caught():
    msg = _broken(S.behaves_like, dict, S.a_map(small, small, put=dict.setdefault, get=dict.get))
    assert "get returned" in msg


def test_a_get_that_raises_keyerror_reads_as_missing():
    S.behaves_like(dict, S.a_map(
        small, small, put=dict.__setitem__, get=dict.__getitem__, delete=lambda d, k: d.pop(k, None)))


# ------------------------------------------------------------------ queue

def test_a_deque_is_a_fifo_and_a_list_is_a_lifo():
    S.behaves_like(deque, S.a_queue(small, push=deque.append, pop=deque.popleft, size=len))
    S.behaves_like(list, S.a_queue(small, push=list.append, pop=list.pop, size=len, order="lifo"))


def test_a_stack_passed_off_as_a_fifo_is_caught():
    msg = _broken(S.behaves_like, list, S.a_queue(small, push=list.append, pop=list.pop))
    assert "behaves_like(fifo queue)" in msg and "pop returned" in msg


def test_a_sorted_list_is_a_priority_queue_with_ties_in_arrival_order():
    def push(q, item):
        q.append(item)
        q.sort(key=lambda x: x[0])        # stable: equal priorities keep arrival order

    S.behaves_like(list, S.a_queue(
        lambda rng: (rng.randint(0, 3), rng.randint(0, 99)), push=push, pop=lambda q: q.pop(0),
        order="priority", key=lambda item: item[0]))


def test_a_queue_that_returns_none_when_empty_says_so():
    def pop(q):
        return q.popleft() if q else None

    S.behaves_like(deque, S.a_queue(small, push=deque.append, pop=pop, empty=None))
    assert "pop returned" in _broken(S.behaves_like, deque, S.a_queue(small, push=deque.append, pop=pop))


# ------------------------------------------------------------------ counter

def test_a_dict_of_ints_is_a_counter():
    S.behaves_like(dict, S.a_counter(
        small, add=lambda d, k, n: d.__setitem__(k, d.get(k, 0) + n), get=lambda d, k: d.get(k, 0),
        reset=lambda d, k: d.pop(k, None)))


def test_a_counter_that_overwrites_is_caught():
    assert "get returned" in _broken(S.behaves_like, dict, S.a_counter(
                                 small, add=dict.__setitem__, get=lambda d, k: d.get(k, 0)))
