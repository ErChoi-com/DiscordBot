"""The event loop's default executor, with no lock shared with other pools.

`asyncio.to_thread` and `loop.run_in_executor(None, ...)` hand work to the
loop's default ThreadPoolExecutor, and ThreadPoolExecutor.submit takes the
module-global `concurrent.futures.thread._global_shutdown_lock` -- held by
*every* pool in the process while it starts a worker thread, and starting a
thread waits until the new thread has run, i.e. until it got the GIL. During a
scrape wave that is a convoy: some scraper pool is always starting a thread,
the new thread waits behind hundreds of others for the GIL, and the loop's
own submit waits behind that. loop_watch caught exactly this in the live bot,
7 of 9 late ticks in one window and two 7s stalls an hour apart, all at

    submit (thread.py:200) <- run_in_executor <- to_thread
        with self._shutdown_lock, _global_shutdown_lock:

This executor starts all of its threads up front and its submit is one
SimpleQueue.put, which is C code with no Python-level lock: the loop can hand
off work no matter what any other pool is doing. (Its one lock, below, is
private to this executor and only ever contended by shutdown.) It subclasses
ThreadPoolExecutor only because loop.set_default_executor insists on one; none
of the base class's machinery runs.
"""
from __future__ import annotations

import asyncio
import os
import queue
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

# The size asyncio's own default would pick (min(32, cpu + 4)), so moving off
# the stock executor changes how work is handed over and nothing else.
DEFAULT_WORKERS = min(32, (os.cpu_count() or 1) + 4)


class LoopExecutor(ThreadPoolExecutor):
    def __init__(self, max_workers: int | None = None, thread_name_prefix: str = "loop-exec") -> None:
        workers = int(max_workers or DEFAULT_WORKERS)
        if workers <= 0:
            raise ValueError("max_workers must be greater than 0")
        # Base state only, so attributes other code may read (_max_workers,
        # _shutdown) exist. The base class never starts a thread here: that
        # only happens in its submit, which this class replaces.
        super().__init__(max_workers=workers, thread_name_prefix=thread_name_prefix)
        self._jobs: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._closed = False
        # Orders submit against shutdown: without it a submit that passed the
        # _closed check could queue its job behind the stop sentinels, where no
        # worker would ever take it and its future would never complete.
        self._close_lock = threading.Lock()
        self._stopped = False  # the workers' stop sentinels are queued
        # Daemon threads, as the stock executor's are not: an interpreter exit
        # must not wait on a blocking call some to_thread() caller left running.
        self._workers = [
            threading.Thread(target=self._run, name=f"{thread_name_prefix}_{i}", daemon=True)
            for i in range(workers)
        ]
        for thread in self._workers:
            thread.start()

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future:
        future: Future = Future()
        with self._close_lock:
            if self._closed:
                raise RuntimeError("cannot schedule new futures after shutdown")
            self._jobs.put((future, fn, args, kwargs))
        return future

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            future, fn, args, kwargs = job
            del job
            if not future.set_running_or_notify_cancel():
                continue
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:
                future.set_exception(exc)
                del exc
            else:
                future.set_result(result)
                del result
            del future, fn, args, kwargs

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        dropped: list[Future] = []
        with self._close_lock:
            self._closed = True
            self._shutdown = True
            if cancel_futures:
                sentinels = 0
                while True:
                    try:
                        job = self._jobs.get_nowait()
                    except queue.Empty:
                        break
                    if job is None:
                        sentinels += 1  # an earlier shutdown's
                    else:
                        dropped.append(job[0])
                for _ in range(sentinels):
                    self._jobs.put(None)
            if not self._stopped:
                self._stopped = True
                for _ in self._workers:
                    self._jobs.put(None)
        # Outside the lock: cancel() runs done callbacks, and one that calls
        # submit() must get its RuntimeError, not wait on this lock forever.
        for future in dropped:
            future.cancel()
        if wait:
            for thread in self._workers:
                if thread is not threading.current_thread():
                    thread.join()


def install(loop: asyncio.AbstractEventLoop | None = None) -> LoopExecutor:
    """Make a LoopExecutor the running loop's default executor; idempotent."""
    loop = loop or asyncio.get_running_loop()
    current = getattr(loop, "_default_executor", None)
    if isinstance(current, LoopExecutor):
        return current
    executor = LoopExecutor()
    loop.set_default_executor(executor)
    if current is not None:
        # Work already handed to the stock executor finishes there.
        current.shutdown(wait=False)
    return executor
