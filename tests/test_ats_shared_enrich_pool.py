"""_enrich_map runs per-company enrichment on one long-lived pool.

Per-company `with ThreadPoolExecutor(5)` pools started and joined thousands of
threads per scrape wave. Every thread start holds concurrent.futures'
module-global _global_shutdown_lock, which the event loop's own submit (aiohttp
DNS) then queued behind for seconds. These tests pin the replacement's
contract: same results and bounds as a private pool, no thread churn.
"""
from __future__ import annotations

import threading
import time

from services import ats_service


def test_results_match_and_failures_are_skipped():
    def fn(key):
        if key == 3:
            raise RuntimeError("refused")
        return key * 10

    got = ats_service._enrich_map(fn, list(range(6)), width=2, timeout=5)
    assert got == {0: 0, 1: 10, 2: 20, 4: 40, 5: 50}


def test_never_more_than_width_in_flight():
    lock = threading.Lock()
    live = peak = 0

    def fn(key):
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        time.sleep(0.02)
        with lock:
            live -= 1
        return key

    got = ats_service._enrich_map(fn, list(range(20)), width=3, timeout=10)
    assert len(got) == 20
    assert peak <= 3


def test_deadline_keeps_partials_and_never_starts_the_rest(capsys):
    started = []

    def fn(key):
        started.append(key)
        if key >= 2:
            time.sleep(0.5)
        return key

    t0 = time.monotonic()
    got = ats_service._enrich_map(fn, list(range(10)), width=2, timeout=0.15)
    assert time.monotonic() - t0 < 0.45
    assert got == {0: 0, 1: 1}
    assert len(started) <= 4
    assert "timed out waiting on 8 of 10 fetches" in capsys.readouterr().out


def test_threads_are_reused_across_companies():
    names = set()

    def fn(key):
        names.add(threading.current_thread().name)
        return key

    for _ in range(50):
        ats_service._enrich_map(fn, list(range(5)), width=5, timeout=5)
    assert all(name.startswith("ats-enrich") for name in names)
    assert len(names) <= ats_service._shared_enrich_pool()._max_workers


def _small_pool(monkeypatch, n):
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix="ats-enrich-test")
    monkeypatch.setattr(ats_service, "_enrich_pool", pool)
    return pool


def test_a_saturated_vendor_cannot_starve_another_of_pool_threads(monkeypatch):
    """The gate slot is taken before submit, so tasks parked on one vendor's
    gate never hold shared threads. Before, platform A's backlog filled a
    4-thread pool and platform B, whose own gate was free, got nothing."""
    pool = _small_pool(monkeypatch, 4)
    gate_a = threading.Semaphore(1)
    release = threading.Event()

    def slow_a(key):
        release.wait(5)
        return key

    a_done = {}
    runner = threading.Thread(
        target=lambda: a_done.update(ats_service._enrich_map(slow_a, list(range(4)), 4, 10, gate=gate_a)))
    runner.start()
    time.sleep(0.1)
    try:
        got = ats_service._enrich_map(lambda k: k, list(range(5)), 2, 2,
                                      gate=threading.Semaphore(2))
        assert got == {k: k for k in range(5)}
    finally:
        release.set()
        runner.join(10)
        pool.shutdown(wait=True)
    assert a_done == {k: k for k in range(4)}


def test_unstarted_fetches_are_cancelled_at_the_deadline_and_slots_return(monkeypatch):
    pool = _small_pool(monkeypatch, 1)
    gate = threading.Semaphore(3)
    ran = []

    def fn(key):
        ran.append(key)
        time.sleep(0.3)
        return key

    started = time.monotonic()
    got = ats_service._enrich_map(fn, list(range(6)), 3, 0.1, gate=gate)
    assert time.monotonic() - started < 0.3
    pool.shutdown(wait=True)
    assert got == {}
    assert ran == [0], "only the fetch already running may finish after the deadline"
    assert gate._value == 3, "every slot comes back, cancelled or finished"


def test_the_gate_bounds_in_flight_across_concurrent_callers(monkeypatch):
    _small_pool(monkeypatch, 16)
    gate = threading.Semaphore(2)
    lock = threading.Lock()
    now = peak = 0

    def fn(key):
        nonlocal now, peak
        with lock:
            now += 1
            peak = max(peak, now)
        time.sleep(0.01)
        with lock:
            now -= 1
        return key

    results = []
    callers = [threading.Thread(target=lambda: results.append(
        ats_service._enrich_map(fn, list(range(8)), 5, 10, gate=gate))) for _ in range(4)]
    for t in callers:
        t.start()
    for t in callers:
        t.join(10)
    assert peak <= 2
    assert all(r == {k: k for k in range(8)} for r in results)
    assert gate._value == 2


def test_no_free_slot_before_the_deadline_times_out(capsys):
    gate = threading.Semaphore(1)
    gate.acquire()
    try:
        got = ats_service._enrich_map(lambda k: k, [1, 2, 3], 2, 0.1, gate=gate)
    finally:
        gate.release()
    assert got == {}
    assert "timed out waiting on 3 of 3 fetches" in capsys.readouterr().out


def test_a_finished_fetch_has_given_its_slot_back_before_the_caller_sees_it(monkeypatch):
    # The release used to run in a done callback, after Future.set_result had
    # already woken wait(): a worker preempted in between left the caller's
    # non-blocking acquire failing on a slot that had just finished, idle
    # until the next completion. A slow release() stands in for that gap.
    _small_pool(monkeypatch, 4)

    class SlowRelease(threading.Semaphore):
        def release(self, n=1):
            time.sleep(0.05)
            super().release(n)

    gate = SlowRelease(2)
    started = {}
    t0 = time.monotonic()

    def fn(key):
        started[key] = time.monotonic() - t0
        time.sleep(1.0 if key == "long" else 0.05)
        return key

    got = ats_service._enrich_map(fn, ["long", "short", "next"], 2, 10, gate=gate)
    assert got == {"long": "long", "short": "short", "next": "next"}
    assert started["next"] < 0.5, f"'next' waited for 'long' to finish: {started}"
    assert gate._value == 2
