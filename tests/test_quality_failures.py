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


# ------------------------------------------------------------- crash_safe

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


def test_a_save_that_writes_aside_and_renames_is_crash_safe():
    F.crash_safe(save_by_rename, load, old_and_new)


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
    msg = _broken(F.crash_safe, save, load, old_and_new)
    assert "crash_safe broken at seed" in msg and "killed at step" in msg


def test_a_dead_process_does_not_clean_up():
    def save(folder, value):
        try:
            _write_text(folder, value)
        except BaseException:
            _write_text(folder, value)  # a killed process never gets here
            raise
    assert "killed at step" in _broken(F.crash_safe, save, load, old_and_new)


def test_a_load_that_raises_on_half_a_file_is_caught():
    msg = _broken(F.crash_safe, _write_text, lambda folder: json.loads((folder / "s.json").read_text("utf-8")),
                  old_and_new)
    assert "load then raised JSONDecodeError" in msg


def test_crash_safe_refuses_to_pass_on_nothing():
    kept = {}
    assert "wrote no file" in _broken(F.crash_safe, kept.__setitem__, kept.get, old_and_new)
    assert "load the same" in _broken(F.crash_safe, save_by_rename, load, lambda rng: ({}, {}))


def test_crash_safe_puts_the_real_file_functions_back():
    before = open, os.replace, os.unlink
    _broken(F.crash_safe, _write_text, load, old_and_new)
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
