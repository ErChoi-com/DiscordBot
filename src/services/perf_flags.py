"""One off switch per runtime optimization, so each can be measured alone.

The optimizations that change *how* the bot runs -- rather than computing the
same result faster, which the tests pin as identical -- were found from live
profiles and shipped together, so a before/after of the whole set cannot say
which one mattered. Each is gated here instead: set BOT_PERF_<NAME>=0 in the
environment or .env, restart, and compare stalls.py / loop_watch against the
run with it on. Everything defaults to on.

Read on every call rather than cached, so a test can flip one with
monkeypatch.setenv; the cost is a dict lookup.
"""
from __future__ import annotations

import os

# name -> what turning it off restores
FLAGS: dict[str, str] = {
    "LOOP_EXECUTOR": "asyncio's stock ThreadPoolExecutor as the loop's default executor",
    "GATEWAY_RESOLVER": "aiohttp's default resolver (getaddrinfo via the default executor)",
    "HEARTBEAT_STAMP": "discord.py stamping heartbeat sends only from its keep-alive thread",
    "COOKIE_JAR": "requests' unbounded cookie jar on each scraper session",
    "CERT_FASTPATH": "requests' per-request CA bundle lookup in cert_verify",
    "ICIMS_LISTING": "one iCIMS job-page fetch per posting to learn its location",
}

_OFF = {"0", "false", "no", "off"}


def enabled(name: str) -> bool:
    if name not in FLAGS:
        raise KeyError(f"unknown perf flag {name!r}")
    return (os.environ.get(f"BOT_PERF_{name}") or "").strip().lower() not in _OFF


def describe() -> str:
    """`[perf] on: A, B; off: C` -- printed once at login."""
    on = [n for n in FLAGS if enabled(n)]
    off = [n for n in FLAGS if not enabled(n)]
    return f"[perf] on: {', '.join(on) or '-'}; off: {', '.join(off) or '-'}"
