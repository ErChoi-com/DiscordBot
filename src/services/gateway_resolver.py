"""DNS for the Discord connection that never touches concurrent.futures.

aiohttp's default ThreadedResolver calls loop.getaddrinfo, which goes through
run_in_executor -> ThreadPoolExecutor.submit. Every submit, in every pool in
the process, takes concurrent.futures' module-global _global_shutdown_lock, and
a submit that starts a worker holds it until the new thread gets the GIL. During
an ATS scrape wave (hundreds of threads) loop-watch caught the event loop parked
there for up to 11.8s, mid-reconnect -- the gateway fell 42s behind and
interactions expired with 10062 Unknown interaction.

This resolver keeps the loop off that lock entirely:
  - lookups run on its own daemon threads, fed by a SimpleQueue, and hand their
    answer back with call_soon_threadsafe;
  - answers are cached; a stale answer is served at once (and refreshed in the
    background) rather than making a reconnect wait on DNS. Discord's gateway
    and API addresses are anycast and long-lived, so a day-old answer is far
    better than no connection.

Cache and in-flight maps are only touched on the loop thread, so they need no
lock. Only the Discord client's connector uses this; scrapers keep their own
HTTP stacks.
"""
from __future__ import annotations

import asyncio
import queue
import socket
import threading
import time
from typing import Any

from aiohttp.abc import AbstractResolver, ResolveResult

FRESH_S = 300.0
# How old an answer may be and still be served while a refresh runs.
MAX_STALE_S = 86_400.0
# Upper bound on one lookup as seen by the caller. Windows getaddrinfo can sit
# 10-15s on a dead DNS server; past this, a stale answer (if any) wins.
LOOKUP_TIMEOUT_S = 10.0
_WORKERS = 2

_NUMERIC_FLAGS = socket.AI_NUMERICHOST | socket.AI_NUMERICSERV
_AI_ADDRCONFIG = socket.AI_ADDRCONFIG
if hasattr(socket, "AI_MASK"):
    _AI_ADDRCONFIG &= socket.AI_MASK

_Key = tuple[str, int, int]


def _to_results(host: str, infos: list[tuple[Any, ...]]) -> list[ResolveResult]:
    """getaddrinfo output in the shape aiohttp's ThreadedResolver returns."""
    results: list[ResolveResult] = []
    for family, _type, proto, _canon, address in infos:
        if family == socket.AF_INET6:
            # No scope tuple: IPv6 unsupported by this build/host. A non-zero
            # scope id is link-local, which Discord never resolves to.
            if len(address) < 3 or address[3]:
                continue
        elif family != socket.AF_INET:
            continue
        results.append(ResolveResult(
            hostname=host, host=address[0], port=address[1],
            family=family, proto=proto, flags=_NUMERIC_FLAGS,
        ))
    return results


def _deliver(future: asyncio.Future, result: Any, error: BaseException | None) -> None:
    # The awaiting connect may have timed out and cancelled the future already.
    if future.done():
        return
    if error is not None:
        future.set_exception(error)
    else:
        future.set_result(result)


class CachingResolver(AbstractResolver):
    def __init__(self) -> None:
        self._cache: dict[_Key, tuple[list[ResolveResult], float]] = {}  # quality: allow QD004 (bounded: one per host the bot connects to)
        self._in_flight: dict[_Key, asyncio.Future] = {}
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._threads: list[threading.Thread] = []
        self._threads_lock = threading.Lock()

    async def resolve(self, host: str, port: int = 0,
                      family: socket.AddressFamily = socket.AF_INET) -> list[ResolveResult]:
        key: _Key = (host, int(port), int(family))
        cached = self._cache.get(key)
        now = time.monotonic()
        if cached is not None:
            results, at = cached
            age = now - at
            if age < FRESH_S:
                return list(results)
            if age < MAX_STALE_S:
                self._lookup(key)  # refresh in the background; don't wait for it
                return list(results)
        try:
            return list(await asyncio.wait_for(
                asyncio.shield(self._lookup(key)), LOOKUP_TIMEOUT_S,
            ))
        except (OSError, asyncio.TimeoutError) as exc:
            if cached is not None:
                return list(cached[0])
            # Timeout first: asyncio.TimeoutError is the builtin TimeoutError
            # since 3.11, itself an OSError, so testing OSError first would
            # re-raise the bare timeout and this message would never be used.
            if isinstance(exc, asyncio.TimeoutError):
                raise OSError(f"DNS lookup for {host} timed out after {LOOKUP_TIMEOUT_S:.0f}s") from exc
            raise

    def _lookup(self, key: _Key) -> asyncio.Future:
        """The pending lookup for *key*, starting one if none is running."""
        loop = asyncio.get_running_loop()
        pending = self._in_flight.get(key)
        # A lookup started under an earlier event loop (a client run again in
        # the same process) can never be awaited from this one, and if that
        # loop closed first its answer was dropped, so it never settles either.
        if pending is not None and pending.get_loop() is loop:
            return pending
        future = loop.create_future()
        self._in_flight[key] = future

        def _settle(done: asyncio.Future) -> None:
            if self._in_flight.get(key) is done:
                del self._in_flight[key]
            if not done.cancelled() and done.exception() is None:
                self._cache[key] = (done.result(), time.monotonic())

        future.add_done_callback(_settle)
        self._ensure_workers()
        self._jobs.put((loop, key, future))
        return future

    def _ensure_workers(self) -> None:
        with self._threads_lock:
            self._threads = [t for t in self._threads if t.is_alive()]
            while len(self._threads) < _WORKERS:
                thread = threading.Thread(target=self._work, name="gateway-dns", daemon=True)
                thread.start()
                self._threads.append(thread)

    def _work(self) -> None:
        while True:
            loop, (host, port, family), future = self._jobs.get()
            result: Any = None
            error: BaseException | None = None
            try:
                infos = socket.getaddrinfo(host, port, family=family,
                                           type=socket.SOCK_STREAM, flags=_AI_ADDRCONFIG)
                result = _to_results(host, infos)
                if not result:
                    error = OSError(f"DNS lookup for {host} returned no usable addresses")
            except OSError as exc:
                error = exc
            except Exception as exc:  # never let the worker die
                error = OSError(f"DNS lookup for {host} failed: {type(exc).__name__}: {exc}")
            try:
                loop.call_soon_threadsafe(_deliver, future, result, error)
            except RuntimeError:
                pass  # loop closed; nobody is waiting

    async def close(self) -> None:
        # Daemon workers idle on the queue and cost nothing. The connector only
        # closes resolvers it created, and a later login may reuse this one.
        return None
