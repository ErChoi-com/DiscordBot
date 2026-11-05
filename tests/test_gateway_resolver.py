"""The Discord connector's resolver: off concurrent.futures, cached, stale-tolerant."""
from __future__ import annotations

import asyncio
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services import gateway_resolver  # noqa: E402
from services.gateway_resolver import CachingResolver  # noqa: E402

_V4 = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("162.159.135.232", 443))
_V6 = (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:4700::6810:1", 443, 0, 0))


class _FakeDNS:
    def __init__(self, answers=(_V4,), delay=0.0):
        self.answers = list(answers)
        self.delay = delay
        self.calls = 0
        self.threads: set[str] = set()
        self.error: BaseException | None = None
        self._lock = threading.Lock()

    def __call__(self, host, port, family=0, type=0, proto=0, flags=0):
        with self._lock:
            self.calls += 1
        self.threads.add(threading.current_thread().name)
        if self.delay:
            time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return list(self.answers)


@pytest.fixture
def dns(monkeypatch):
    fake = _FakeDNS()
    monkeypatch.setattr(gateway_resolver.socket, "getaddrinfo", fake)
    return fake


def _run(coro):
    return asyncio.run(coro)


def test_shape_matches_threaded_resolver(dns):
    dns.answers = [_V4, _V6]
    got = _run(CachingResolver().resolve("gateway.discord.gg", 443, family=socket.AF_UNSPEC))
    assert [r["host"] for r in got] == ["162.159.135.232", "2606:4700::6810:1"]
    assert got[0] == {
        "hostname": "gateway.discord.gg", "host": "162.159.135.232", "port": 443,
        "family": socket.AF_INET, "proto": 6,
        "flags": socket.AI_NUMERICHOST | socket.AI_NUMERICSERV,
    }


def test_lookup_runs_on_its_own_thread_not_an_executor(dns):
    _run(CachingResolver().resolve("discord.com", 443))
    assert dns.threads == {"gateway-dns"}


def test_concurrent_misses_share_one_lookup(dns):
    dns.delay = 0.1
    resolver = CachingResolver()

    async def main():
        return await asyncio.gather(*(resolver.resolve("discord.com", 443) for _ in range(10)))

    results = _run(main())
    assert dns.calls == 1
    assert all(r == results[0] for r in results)


def test_fresh_answer_is_cached(dns):
    resolver = CachingResolver()

    async def main():
        await resolver.resolve("discord.com", 443)
        await resolver.resolve("discord.com", 443)

    _run(main())
    assert dns.calls == 1


def test_stale_answer_served_immediately_and_refreshed(dns, monkeypatch):
    resolver = CachingResolver()

    async def main():
        await resolver.resolve("discord.com", 443)
        key = ("discord.com", 443, int(socket.AF_INET))
        results, at = resolver._cache[key]
        resolver._cache[key] = (results, at - gateway_resolver.FRESH_S - 1)
        dns.delay = 0.3
        t0 = time.monotonic()
        got = await resolver.resolve("discord.com", 443)
        assert time.monotonic() - t0 < 0.1
        assert got == results
        await asyncio.sleep(0.5)
        assert resolver._cache[key][1] > at

    _run(main())
    assert dns.calls == 2


def test_failure_falls_back_to_stale_answer(dns):
    resolver = CachingResolver()

    async def main():
        first = await resolver.resolve("discord.com", 443)
        key = ("discord.com", 443, int(socket.AF_INET))
        resolver._cache[key] = (first, time.monotonic() - gateway_resolver.MAX_STALE_S - 1)
        dns.error = socket.gaierror(11001, "getaddrinfo failed")
        assert await resolver.resolve("discord.com", 443) == first

    _run(main())


def test_failure_without_cache_raises_oserror(dns):
    dns.error = socket.gaierror(11001, "getaddrinfo failed")
    with pytest.raises(OSError):
        _run(CachingResolver().resolve("discord.com", 443))


def test_empty_answer_raises_oserror(dns):
    dns.answers = []
    with pytest.raises(OSError):
        _run(CachingResolver().resolve("discord.com", 443))


def test_worker_survives_an_unexpected_error(dns):
    resolver = CachingResolver()
    dns.error = ValueError("boom")
    with pytest.raises(OSError):
        _run(resolver.resolve("discord.com", 443))
    dns.error = None
    assert _run(resolver.resolve("discord.com", 443))


def test_cancelled_caller_does_not_break_delivery(dns):
    dns.delay = 0.2
    resolver = CachingResolver()
    errors = []

    async def main():
        asyncio.get_running_loop().set_exception_handler(lambda _l, ctx: errors.append(ctx))
        task = asyncio.create_task(resolver.resolve("discord.com", 443))
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.sleep(0.4)
        # The shielded lookup finished and cached its answer anyway.
        assert ("discord.com", 443, int(socket.AF_INET)) in resolver._cache

    _run(main())
    assert errors == []


def test_slow_lookup_times_out_to_oserror(dns, monkeypatch):
    monkeypatch.setattr(gateway_resolver, "LOOKUP_TIMEOUT_S", 0.1)
    dns.delay = 0.5
    with pytest.raises(OSError):
        _run(CachingResolver().resolve("discord.com", 443))


def test_bot_login_installs_the_resolver(monkeypatch):
    import discord
    import app

    seen = {}

    async def fake_login(self, token):
        seen["connector"] = self.http.connector

    monkeypatch.setattr(discord.ext.commands.Bot, "login", fake_login)

    async def main():
        client = app.create_client()
        await client.login("token")
        connector = seen["connector"]
        assert isinstance(connector._resolver, CachingResolver)
        await connector.close()

    _run(main())


def test_timeout_without_cache_says_it_timed_out(dns, monkeypatch):
    monkeypatch.setattr(gateway_resolver, "LOOKUP_TIMEOUT_S", 0.1)
    dns.delay = 0.5
    with pytest.raises(OSError, match="timed out after"):
        _run(CachingResolver().resolve("discord.com", 443))


def test_a_lookup_orphaned_by_a_closed_loop_does_not_block_the_next_one(dns, monkeypatch):
    monkeypatch.setattr(gateway_resolver, "LOOKUP_TIMEOUT_S", 0.2)
    resolver = CachingResolver()
    dns.delay = 0.5
    # The first loop gives up and closes while its lookup is still running, so
    # the answer is dropped and that future never settles.
    with pytest.raises(OSError):
        _run(resolver.resolve("discord.com", 443))
    dns.delay = 0.0
    results = _run(resolver.resolve("discord.com", 443))
    assert results and results[0]["host"] == "162.159.135.232"
