"""The loop's default executor hands off work without the pools' shared lock.

loop_watch caught the live bot's loop stalled for 7s at a time inside
`ThreadPoolExecutor.submit`, waiting on the module-global
`_global_shutdown_lock` that a scraper pool held while it started a thread.
"""
from __future__ import annotations

import asyncio
import concurrent.futures.thread as cft
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services import loop_executor as le  # noqa: E402


@pytest.fixture
def executor():
    ex = le.LoopExecutor(max_workers=4, thread_name_prefix="t-loop-exec")
    yield ex
    ex.shutdown(wait=True)


def test_results_and_exceptions_come_back(executor):
    assert executor.submit(lambda x, y=0: x + y, 2, y=3).result(timeout=5) == 5

    def boom():
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"):
        executor.submit(boom).result(timeout=5)


def test_all_threads_exist_before_the_first_submit(executor):
    names = {t.name for t in threading.enumerate()}
    assert {f"t-loop-exec_{i}" for i in range(4)} <= names


def test_work_runs_concurrently_up_to_the_width(executor):
    barrier = threading.Barrier(4, timeout=5)
    futures = [executor.submit(barrier.wait) for _ in range(4)]
    for f in futures:
        f.result(timeout=5)


def test_submit_does_not_wait_for_the_lock_every_pool_shares(executor):
    held = threading.Event()
    release = threading.Event()

    def hog():
        with cft._global_shutdown_lock:
            held.set()
            release.wait(10)

    hogger = threading.Thread(target=hog, daemon=True)
    hogger.start()
    assert held.wait(5)
    try:
        started = time.perf_counter()
        assert executor.submit(lambda: "ran").result(timeout=5) == "ran"
        assert time.perf_counter() - started < 2
    finally:
        release.set()
        hogger.join(5)


def test_a_cancelled_future_is_skipped():
    ex = le.LoopExecutor(max_workers=1, thread_name_prefix="t-cancel")
    try:
        gate = threading.Event()
        ran: list[str] = []
        blocker = ex.submit(gate.wait, 5)
        queued = ex.submit(ran.append, "x")
        assert queued.cancel()
        gate.set()
        blocker.result(timeout=5)
        ex.submit(lambda: None).result(timeout=5)
        assert ran == []
    finally:
        ex.shutdown(wait=True)


def test_shutdown_refuses_new_work_and_joins():
    ex = le.LoopExecutor(max_workers=2, thread_name_prefix="t-shut")
    ex.submit(lambda: None).result(timeout=5)
    ex.shutdown(wait=True)
    assert not any(t.is_alive() for t in ex._workers)
    with pytest.raises(RuntimeError):
        ex.submit(lambda: None)


def test_shutdown_can_cancel_what_is_still_queued():
    ex = le.LoopExecutor(max_workers=1, thread_name_prefix="t-cancel-q")
    gate = threading.Event()
    ex.submit(gate.wait, 5)
    queued = ex.submit(lambda: "late")
    ex._closed = True  # stop new work, then cancel the backlog
    threading.Timer(0.2, gate.set).start()
    ex.shutdown(wait=True, cancel_futures=True)
    assert queued.cancelled()


def test_install_makes_to_thread_use_it_and_is_idempotent():
    async def main():
        first = le.install()
        second = le.install()
        name = await asyncio.to_thread(lambda: threading.current_thread().name)
        return first, second, name

    first, second, name = asyncio.run(main())
    assert first is second
    assert name.startswith("loop-exec_")


def test_asyncio_run_shuts_it_down_cleanly():
    holder: dict = {}

    async def main():
        holder["ex"] = le.install()
        await asyncio.to_thread(time.sleep, 0)

    asyncio.run(main())
    assert holder["ex"]._closed
    assert not any(t.is_alive() for t in holder["ex"]._workers)


def test_a_submit_racing_shutdown_is_not_left_behind_the_stop_sentinels():
    # Force the interleaving: the submit has passed the closed check and is
    # just about to queue its job when shutdown runs. Unordered, the job lands
    # behind the sentinels, no worker ever takes it, and its future hangs.
    ex = le.LoopExecutor(max_workers=1, thread_name_prefix="t-race")
    real = ex._jobs
    in_put = threading.Event()

    class _SlowPut:
        def put(self, item):
            if item is not None:
                in_put.set()
                time.sleep(0.3)
            real.put(item)

        def __getattr__(self, name):
            return getattr(real, name)

    ex._jobs = _SlowPut()
    future: list = []
    submitter = threading.Thread(target=lambda: future.append(ex.submit(lambda: "ran")))
    submitter.start()
    assert in_put.wait(5)
    ex.shutdown(wait=False)
    submitter.join(5)
    assert future[0].result(timeout=5) == "ran"
    ex.shutdown(wait=True)


def test_a_second_shutdown_queues_no_more_sentinels_and_still_cancels():
    ex = le.LoopExecutor(max_workers=1, thread_name_prefix="t-twice")
    gate = threading.Event()
    ex.submit(gate.wait, 5)
    queued = ex.submit(lambda: "late")
    ex.shutdown(wait=False)
    ex.shutdown(wait=False, cancel_futures=True)
    assert queued.cancelled()
    gate.set()
    ex.shutdown(wait=True)
    assert not any(t.is_alive() for t in ex._workers)
    assert ex._jobs.qsize() == 0


def test_a_cancel_callback_that_submits_gets_an_error_not_a_hang():
    ex = le.LoopExecutor(max_workers=1)
    gate = threading.Event()
    ex.submit(gate.wait)
    queued = ex.submit(lambda: None)
    errors = []

    def resubmit(_future):
        try:
            ex.submit(lambda: None)
        except RuntimeError as exc:
            errors.append(exc)

    queued.add_done_callback(resubmit)
    stopper = threading.Thread(target=lambda: ex.shutdown(wait=False, cancel_futures=True))
    stopper.start()
    stopper.join(5)
    gate.set()
    assert not stopper.is_alive(), "shutdown hung on its own lock"
    assert queued.cancelled() and len(errors) == 1
    ex.shutdown(wait=True)
