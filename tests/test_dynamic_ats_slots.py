import asyncio
import os
import pytest
from config import AppConfig, load_config
from watchers.manager import (
    dynamic_ats_platform_slots,
    ats_platform_slots,
    ats_cycle_timeout,
    ATS_PLATFORM_TIMEOUT_S,
    ATS_PLATFORM_FANOUT_BUDGET_S,
)


def test_dynamic_ats_platform_slots_idle():
    # 12 workers, 2 reserved -> 10 general. Idle: other_in_flight=0, queued=0
    stats = {
        "workers": 12,
        "reserved_interactive": 2,
        "active": 0,
        "in_flight": [],
        "queued_interactive": 0,
        "queued_promoted": 0,
        "queued_background": 0,
    }
    slots = dynamic_ats_platform_slots(stats)
    # Ceiling leaves watcher headroom of max(2, general // 4) = 2, so 10 - 2 = 8.
    # Not general - 1: the gate only decides who STARTS, and a platform holds
    # its slot for the full per-platform budget, so a token single free worker
    # would leave the whole watcher fleet queued behind a 30-minute scrape.
    assert slots == 8


def test_dynamic_ats_platform_slots_with_active_watchers():
    # 12 workers, 2 reserved -> 10 general. 3 channel watchers in flight, 2 queued
    stats = {
        "workers": 12,
        "reserved_interactive": 2,
        "active": 3,
        # Exactly the shape PriorityWorkScheduler.stats() emits: dicts, not tuples.
        "in_flight": [
            {"label": "job_scrape:123", "age_seconds": 10.0},
            {"label": "job_scrape:456", "age_seconds": 12.0},
            {"label": "reddit_scrape:wallpapers", "age_seconds": 5.0},
            {"label": "ats_scrape:greenhouse", "age_seconds": 20.0},  # must not count against itself
        ],
        "queued_interactive": 0,
        "queued_promoted": 1,
        "queued_background": 1,
        "queued_labels": ["semantic_filter:9", "ats_scrape:lever"],
    }
    slots = dynamic_ats_platform_slots(stats)
    # 10 general - 3 other in flight - 1 competing queued (lever is ours) = 6
    assert slots == 6


def test_dynamic_ats_platform_slots_heavy_load_respects_floor():
    # 12 workers, 2 reserved -> 10 general. 8 other watchers running, 5 queued
    stats = {
        "workers": 12,
        "reserved_interactive": 2,
        "active": 8,
        "in_flight": [{"label": f"job_scrape:{i}", "age_seconds": 5.0} for i in range(8)],
        "queued_interactive": 2,
        "queued_promoted": 1,
        "queued_background": 2,
        "queued_labels": ["job_scrape:a", "job_scrape:b", "job_scrape:c", "job_scrape:d", "job_scrape:e"],
    }
    slots = dynamic_ats_platform_slots(stats)
    # floor is max(1, 10 // 3) = 3
    assert slots == 3


def test_dynamic_ats_platform_slots_override():
    stats = {"workers": 12, "reserved_interactive": 2}
    assert dynamic_ats_platform_slots(stats, override=7) == 7


def test_ats_cycle_timeout_adaptation():
    # 18 platforms with 9 workers -> 2 waves. 1800s per platform -> 3600s
    t = ats_cycle_timeout(18, 9, platform_timeout=1800)
    assert t == 3600

    # Custom timeout: 600s
    t_fast = ats_cycle_timeout(18, 6, platform_timeout=600)
    assert t_fast == 1800


def test_app_config_ats_timeouts(tmp_path, monkeypatch):
    monkeypatch.setenv("ATS_PLATFORM_TIMEOUT_SECONDS", "2400")
    monkeypatch.setenv("ATS_PLATFORM_DRAIN_MARGIN_SECONDS", "200")

    cfg = load_config()
    assert cfg.ats_platform_timeout_seconds == 2400
    assert cfg.ats_platform_drain_margin_seconds == 200
    assert cfg.ats_platform_fanout_budget_seconds == 2200


def test_dynamic_gating_simulation():
    async def _runner():
        active_ats = 0
        max_concurrent_seen = 0
        cond = asyncio.Condition()
        current_allowed = 4

        async def worker(pid):
            nonlocal active_ats, max_concurrent_seen
            async with cond:
                while True:
                    if active_ats < current_allowed:
                        active_ats += 1
                        if active_ats > max_concurrent_seen:
                            max_concurrent_seen = active_ats
                        break
                    await cond.wait()
            try:
                await asyncio.sleep(0.01)
            finally:
                async with cond:
                    active_ats -= 1
                    cond.notify_all()

        tasks = [asyncio.create_task(worker(i)) for i in range(8)]
        await asyncio.gather(*tasks)
        assert max_concurrent_seen <= 4
        assert active_ats == 0

    asyncio.run(_runner())


def test_dynamic_slots_reads_a_real_scheduler_not_an_invented_shape():
    """Regression: the slot maths used to read in_flight as tuples.

    stats() has always emitted dicts, so every running ATS platform fell
    through the label check and was scored as a competitor -- the pool
    throttled itself to the floor the moment it started working. The other
    tests hand-build stats dicts, which is exactly how that drift survived;
    this one drives the real scheduler so the shapes cannot diverge again.
    """
    import threading
    from services import scheduler_labels
    from services.priority_scheduler import PriorityWorkScheduler

    sched = PriorityWorkScheduler(max_workers=12, reserved_interactive=2)
    general = 12 - 2
    try:
        ceiling = general - max(2, general // 4)
        idle = dynamic_ats_platform_slots(sched)
        assert idle == ceiling, f"idle pool should reach the ceiling, got {idle}"

        release = threading.Event()
        running = threading.Semaphore(0)

        def _hold() -> None:
            running.release()
            release.wait(10.0)

        # Three genuine ATS platform tasks, labelled the way the cycle labels them.
        for platform in ("greenhouse", "lever", "ashby"):
            sched.submit(_hold, label=scheduler_labels.ats_scrape_label(platform))
        for _ in range(3):
            assert running.acquire(timeout=10.0), "ATS tasks never started"

        live = sched.stats()
        assert live["in_flight"], "expected ATS work in flight"
        assert all(isinstance(e, dict) for e in live["in_flight"]), (
            "stats() emits dicts; a reader assuming tuples silently matches nothing"
        )

        busy = dynamic_ats_platform_slots(sched)
        assert busy == ceiling, (
            f"ATS must not count its own {len(live['in_flight'])} platforms as "
            f"competitors, but slots dropped to {busy}"
        )
    finally:
        release.set()
        sched.shutdown() if hasattr(sched, "shutdown") else None
