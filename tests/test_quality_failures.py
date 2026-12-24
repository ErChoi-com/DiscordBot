"""The failure templates themselves: each passes a rule that holds and
catches a planted bug, naming what went wrong."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import failures as F  # noqa: E402
from quality import properties as P  # noqa: E402


@pytest.fixture(autouse=True)
def _no_seed_offset(monkeypatch):
    monkeypatch.delenv("PROPERTY_SEED_OFFSET", raising=False)


def _broken(fn, *args, **kwargs) -> str:
    with pytest.raises(P.PropertyFailure) as caught:
        fn(*args, **kwargs)
    return str(caught.value)


# -------------------------------------------------------- survives_faults

def old_and_new(rng):
    old = {"n": rng.randint(0, 99)}
    return old, {**old, "more": "x" * rng.randint(1, 40)}


def load(folder):
    try:
        return json.loads((folder / "s.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_by_rename(folder, value):
    tmp = folder / "s.tmp"
    tmp.write_text(json.dumps(value), encoding="utf-8")
    os.replace(src=tmp, dst=folder / "s.json")


def test_a_save_that_writes_aside_and_renames_survives_every_fault():
    F.survives_faults(save_by_rename, load, old_and_new)


def _write_text(folder, value):
    (folder / "s.json").write_text(json.dumps(value), encoding="utf-8")


def _open_and_dump(folder, value):
    with open(folder / "s.json", "w", encoding="utf-8") as f:
        json.dump(value, f)


def _remove_then_rename(folder, value):
    tmp = folder / "s.tmp"
    tmp.write_text(json.dumps(value), encoding="utf-8")
    (folder / "s.json").unlink(missing_ok=True)
    tmp.rename(folder / "s.json")


def _swallows_every_error(folder, value):
    try:
        _write_text(folder, value)
    except Exception:
        _write_text(folder, value)


@pytest.mark.parametrize("save", [_write_text, _open_and_dump, _remove_then_rename, _swallows_every_error])
def test_a_save_that_can_lose_the_old_contents_is_caught(save):
    msg = _broken(F.survives_faults, save, load, old_and_new)
    assert "survives_faults broken at seed" in msg and "killed at step" in msg


def test_a_dead_process_does_not_clean_up():
    def save(folder, value):
        try:
            _write_text(folder, value)
        except BaseException:
            _write_text(folder, value)  # a killed process never gets here
            raise
    assert "killed at step" in _broken(F.survives_faults, save, load, old_and_new)


def test_a_load_that_raises_on_half_a_file_is_caught():
    msg = _broken(F.survives_faults, _write_text, lambda folder: json.loads((folder / "s.json").read_text("utf-8")),
                  old_and_new)
    assert "load then raised JSONDecodeError" in msg


def test_survives_faults_refuses_to_pass_on_nothing():
    kept = {}
    assert "wrote no file" in _broken(F.survives_faults, kept.__setitem__, kept.get, old_and_new)
    assert "load the same" in _broken(F.survives_faults, save_by_rename, load, lambda rng: ({}, {}))


def test_a_save_that_tries_again_survives():
    def save(folder, value):
        for tries_left in (1, 0):
            try:
                return save_by_rename(folder, value)
            except PermissionError:
                if not tries_left:
                    raise
    F.survives_faults(save, load, old_and_new)


@pytest.mark.parametrize("hidden, fault", [(OSError, "disk full"), (PermissionError, "held open")])
def test_a_hidden_error_is_caught_unless_the_save_may_be_silent(hidden, fault):
    def save(folder, value):
        try:
            save_by_rename(folder, value)
        except hidden:
            pass
    msg = _broken(F.survives_faults, save, load, old_and_new)
    assert fault in msg and "hid the error" in msg
    F.survives_faults(save, load, old_and_new, reports=False)


def test_a_cleanup_that_deletes_the_original_is_caught():
    """Safe when killed, which runs no cleanup, but not when the error is handled."""
    def save(folder, value):
        try:
            save_by_rename(folder, value)
        except OSError:
            for path in folder.iterdir():
                path.unlink()
            raise
    assert "disk full" in _broken(F.survives_faults, save, load, old_and_new)


def test_an_unreadable_file_taken_for_an_empty_one_is_caught():
    def add(folder, name):
        save_by_rename(folder, {**load(folder), name: 1})

    msg = _broken(F.survives_faults, add, load, lambda rng: ("a", "b"))
    assert "held open" in msg and "it loads {'b': 1}" in msg


def test_survives_faults_puts_the_real_file_functions_back():
    before = open, os.replace, os.unlink
    _broken(F.survives_faults, _write_text, load, old_and_new)
    assert before == (open, os.replace, os.unlink)


# ----------------------------------------------------- resources_returned

def way_out(rng):
    return rng.choice([None, ValueError, TimeoutError, asyncio.CancelledError])


def test_a_slot_given_back_in_a_finally_is_returned():
    slots = threading.Semaphore(3)

    def use(error):
        with slots:
            if error:
                raise error
    F.resources_returned(use, lambda: slots._value, way_out)


def test_a_slot_lost_only_when_the_work_raises_is_caught():
    slots = threading.Semaphore(300)

    def use(error):
        slots.acquire()
        if error:
            raise error
        slots.release()
    msg = _broken(F.resources_returned, use, lambda: slots._value, way_out)
    assert "held 300 before and 299 after the use raised" in msg


def test_a_leak_seen_through_a_live_collection_is_caught():
    handles = set()
    assert "after the use returned" in _broken(F.resources_returned, handles.add, lambda: handles,
                                               lambda rng: rng.random())


def test_background_work_gets_time_to_give_back():
    slots = threading.Semaphore(3)

    def use(_):
        slots.acquire()
        threading.Timer(0.02, slots.release).start()
    F.resources_returned(use, lambda: slots._value, way_out, settle=5, seeds=range(3))
    assert "after the use returned" in _broken(F.resources_returned, use, lambda: slots._value, way_out)
    time.sleep(0.05)


# --------------------------------------------------------------- no_leak

def number(rng):
    return rng.randint(0, 10**6)


def test_a_bounded_cache_and_code_that_keeps_nothing_do_not_leak():
    cache = {}
    F.no_leak(lambda x: cache.__setitem__(x % 50, str(x)), number)
    F.no_leak(lambda x: [x] * 1000, number)
    assert "nothing was tested" in _broken(F.no_leak, lambda x: 1 / 0, lambda rng: P.SKIP)


def test_skipped_cases_do_not_hide_a_leak():
    kept = []
    _broken(F.no_leak, lambda x: kept.append(bytes(100)), lambda rng: rng.random() if rng.random() < 0.1 else P.SKIP)


def test_a_leak_is_caught_and_points_at_its_line():
    kept = []
    msg = _broken(F.no_leak, lambda x: kept.append("x" * 50 + str(x)), number)
    assert "each use keeps about" in msg and "test_quality_failures.py" in msg


def test_a_leak_on_some_calls_only_and_a_growing_cache_are_caught():
    kept, cache = [], {}
    _broken(F.no_leak, lambda x: kept.append("x" * 2000 + str(x)) if x % 10 == 0 else None, number)
    assert "raise warm_up" in _broken(F.no_leak, lambda x: cache.setdefault(x, str(x)), number)
    _broken(F.no_leak, lambda x: kept.append(float(x)), number)


def test_a_cycle_that_the_collector_frees_is_not_a_leak():
    def use(x):
        a, b = [x], [x]
        a.append(b)
        b.append(a)
    F.no_leak(use, number)


# -------------------------------------------------------- spares_the_rest

def names(rng):
    return rng.sample("abcdefgh", rng.randint(1, 8))


def _each(work, items, catch=Exception, on_error=lambda out: False):
    out = {}
    for item in items:
        try:
            out[item] = work(item)
        except catch:
            if on_error(out):
                break
    return out


def test_a_loop_that_skips_the_bad_item_spares_the_rest():
    F.spares_the_rest(_each, names)


def test_a_loop_that_loses_neighbours_is_caught():
    assert "lost" in _broken(F.spares_the_rest, lambda w, i: _each(w, i, on_error=lambda out: True), names)
    assert "lost" in _broken(F.spares_the_rest, lambda w, i: _each(w, i, on_error=dict.clear), names)
    assert "raised" in _broken(F.spares_the_rest, lambda w, i: _each(w, i, catch=ValueError), names)


def test_a_loop_that_makes_up_a_result_for_the_bad_item_is_caught():
    def run(work, items):
        return {**dict.fromkeys(items), **_each(work, items)}
    assert "wrong or invented" in _broken(F.spares_the_rest, run, names)
    assert "no item ever failed" in _broken(F.spares_the_rest, _each, lambda rng: [])


# ---------------------------------------------------------- calls_at_most

def keys(rng):
    return [rng.randint(0, 5) for _ in range(rng.randint(1, 20))]


def test_a_cache_calls_once_per_key():
    def use(ks, counted):
        slow, cache = counted(abs), {}
        for k in ks:
            if k not in cache:
                cache[k] = slow(k)
    F.calls_at_most(use, keys)


def test_a_cache_that_forgets_is_caught():
    def use(ks, counted):
        slow, last = counted(abs), None
        for k in ks:
            if k != last:
                slow(k)
            last = k
    assert "at most 1 allowed" in _broken(F.calls_at_most, use, keys)


def test_calls_are_told_apart_by_function_and_not_by_the_order_of_names():
    def use(ks, counted):
        counted(abs)(1)
        counted(str)(1)
    F.calls_at_most(use, keys)

    def twice(ks, counted):
        f = counted(lambda **names: None)
        f(x=1, y=2)
        f(y=2, x=1)
    assert "called 2 times" in _broken(F.calls_at_most, twice, keys)

    text = "abc"

    def wrapped_each_time(ks, counted):
        counted(text.upper)()
        counted(text.upper)()
    assert "called 2 times" in _broken(F.calls_at_most, wrapped_each_time, keys)


def test_a_retry_limit_and_a_call_never_made():
    def use(_, counted):
        attempt = counted(lambda: None)
        for _ in range(3):
            attempt()
    F.calls_at_most(use, keys, times=3)
    assert "called 3 times, at most 2" in _broken(F.calls_at_most, use, keys, times=2)
    assert "never made" in _broken(F.calls_at_most, lambda ks, counted: None, keys)


class Request:
    """Equal only to itself, as urllib's is."""

    def __init__(self, url):
        self.url = url


def _same_urls(rng):
    return [rng.choice("abc") for _ in range(10)]


def test_calls_with_objects_that_equal_nothing_need_a_key():
    def uncached(urls, counted):
        fetch = counted(lambda request: request.url)
        for url in urls:
            fetch(Request(url))

    def cached(urls, counted):
        uncached(dict.fromkeys(urls), counted)
    for use in (uncached, cached):
        assert "pass key=" in _broken(F.calls_at_most, use, _same_urls)
    F.calls_at_most(cached, _same_urls, key=lambda request: request.url)
    assert "at most 1 allowed" in _broken(F.calls_at_most, uncached, _same_urls, key=lambda request: request.url)


def test_one_shared_object_among_the_arguments_needs_no_key():
    session = Request("shared")

    def use(ks, counted):
        fetch = counted(lambda session, k, flag=None: k)
        for k in dict.fromkeys(ks):
            fetch(session, k, flag=None)
    F.calls_at_most(use, keys)


def test_a_coroutine_nobody_ran_is_refused():
    async def takes_and_keeps(x):
        raise ValueError
    assert "ran none of it" in _broken(F.resources_returned, takes_and_keeps, lambda: 0, lambda rng: 1)
    assert "ran none of it" in _broken(F.no_leak, takes_and_keeps, lambda rng: 1)


def test_a_leftover_that_blocks_every_later_save_is_caught():
    def save(folder, value):
        temporary = folder / "s.tmp"
        with open(temporary, "x", encoding="utf-8") as f:
            f.write(json.dumps(value))
        os.replace(temporary, folder / "s.json")
    assert "saving again then raised FileExistsError" in _broken(F.survives_faults, save, load, old_and_new)
