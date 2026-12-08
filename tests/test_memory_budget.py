"""Memory that long-lived objects keep after thousands of cycles of real use.

The bot runs for weeks, so anything a cycle adds and nothing removes is a
leak however small each step is. Each test drives the real code path for two
equal phases and measures, with tracemalloc, the memory that src/ code
allocated and still holds. A bounded structure holds the same amount after
the second phase as after the first; a leak holds more in proportion to
the work.

Only allocations made from src/ files are counted, so pytest, the test's own
locals and interpreter caches do not move the number.
"""
from __future__ import annotations

import gc
import os
import sys
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from services import gateway_watch as gw  # noqa: E402
from services.health import WatcherHealthTracker  # noqa: E402

# Far below what any of these leaked before: 5000 kept events or tuples are
# hundreds of KB, and a bounded structure moves by a few hundred bytes.
BUDGET_BYTES = 16 * 1024


def held_by_src(snapshot: tracemalloc.Snapshot) -> int:
    traces = snapshot.filter_traces([tracemalloc.Filter(True, os.path.join(str(SRC), "*"))])
    return sum(stat.size for stat in traces.statistics("filename"))


def growth_between_phases(step: Callable[[int], None], cycles: int, warmup: int = 500) -> int:
    """Bytes src/ code still holds after phase two, beyond what it held after phase one."""
    for i in range(warmup):
        step(i)
    gc.collect()
    tracemalloc.start()
    try:
        for i in range(cycles):
            step(warmup + i)
        gc.collect()
        first = held_by_src(tracemalloc.take_snapshot())
        for i in range(cycles):
            step(warmup + cycles + i)
        gc.collect()
        second = held_by_src(tracemalloc.take_snapshot())
    finally:
        tracemalloc.stop()
    return second - first


def _silent_watch() -> gw.GatewayWatch:
    return gw.GatewayWatch(client=None, log=lambda _msg: None, locate=lambda: "here")


def _silence_cycle(watch: gw.GatewayWatch) -> Callable[[int], None]:
    """One gateway silence opened and closed per call, through GatewayWatch.step."""
    interval = 41.25

    def step(i: int) -> None:
        now = 1000.0 + i * 200.0
        watch.step(now, {"recv_gap": 60.0 + (i % 7), "outstanding": 50.0, "interval": interval})
        watch.step(now + 1.0, {"recv_gap": 0.5, "outstanding": 0.0, "interval": interval})

    return step


def test_gateway_silences_stay_bounded_over_thousands_of_silences() -> None:
    watch = _silent_watch()
    growth = growth_between_phases(_silence_cycle(watch), cycles=5000)
    assert len(watch.silences) == watch.silences.maxlen
    assert growth < BUDGET_BYTES, f"{growth} bytes more after the second 5000 silences"


def test_the_budget_catches_the_list_that_kept_every_silence() -> None:
    # The same cycle against the old unbounded list: the measurement has to
    # see it, or the bounded test above proves nothing.
    watch = _silent_watch()
    watch.silences = []  # type: ignore[assignment]
    growth = growth_between_phases(_silence_cycle(watch), cycles=5000)
    assert len(watch.silences) == 500 + 2 * 5000  # warmup and both phases, every one kept
    assert growth > 10 * BUDGET_BYTES, f"a list of every silence held only {growth} more bytes"


def test_watcher_health_keeps_a_fixed_amount_per_channel_however_many_scrapes() -> None:
    tracker = WatcherHealthTracker()
    channels = [1000 + n for n in range(20)]
    platforms = ["greenhouse", "lever", "ashby", "workday"]

    def step(i: int) -> None:
        channel = channels[i % len(channels)]
        start = tracker.begin_scrape()
        if i % 5:
            tracker.record_scrape_success(channel, start, raw_count=i % 90, filtered_count=i % 30, sent_count=i % 3)
        else:
            tracker.record_scrape_error(channel, start, f"HTTP 429 on attempt {i}")
        tracker.record_ats_platform_result(platforms[i % len(platforms)], job_count=i % 50, new_count=i % 4,
                                           submitted=100, completed=90)

    growth = growth_between_phases(step, cycles=5000)
    assert all(len(h.recent_events) <= tracker.MAX_RECENT_EVENTS for h in tracker.all_job_health().values())
    assert growth < BUDGET_BYTES, f"{growth} bytes more after the second 5000 scrapes"


def test_country_lookups_of_endless_location_text_stay_under_the_cache_cap(monkeypatch) -> None:
    pytest.importorskip("pycountry")
    from services import ats_service

    monkeypatch.setattr(ats_service, "_COUNTRY_LOOKUP_CACHE_MAX", 50)
    monkeypatch.setattr(ats_service, "_country_lookup_cache", {})

    def step(i: int) -> None:
        # Location fragments from postings: a new string nearly every time.
        ats_service._lookup_country(f"Building {i}, Floor {i % 9}")

    growth = growth_between_phases(step, cycles=400, warmup=100)
    assert len(ats_service._country_lookup_cache) <= 50
    assert ats_service._lookup_country("Canada") == "CA"
    assert growth < BUDGET_BYTES, f"{growth} bytes more after the second 400 lookups"
