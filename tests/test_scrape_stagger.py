"""How far apart job watcher scrapes start, and how that follows the load.

The sizing runs on a real RuntimeStore and WatcherHealthTracker, with scrape
timings recorded the way the watcher records them. The turns run on a real
event loop with real sleeps, shrunk to fractions of a second.
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.health import WatcherHealthTracker
from state.store import RuntimeStore
from watchers import scrape_stagger
from watchers.manager import WatcherManager
from watchers.scrape_stagger import ScrapeStagger, stagger_gap

# The live channels on 2026-11-10: three at 15 min, one hourly, six at 2 h.
LIVE_REFRESHES = [900, 900, 900, 3600] + [7200] * 6


def _load(gap: float, refreshes: list[float], scrape_s: float) -> float:
    """Share of the clock the turns book: turns per second times the gap."""
    return gap * sum(1.0 / (max(60.0, r) + scrape_s) for r in refreshes)


def _manager(tmp_path: Path, refreshes: dict[int, float], *, disabled: tuple[int, ...] = ()) -> WatcherManager:
    store = RuntimeStore(tmp_path / ".bot_state.json")
    store.channel_job_settings = {
        cid: {"enabled": cid not in disabled, "refresh_seconds": r} for cid, r in refreshes.items()
    }
    config = SimpleNamespace(base_dir=tmp_path, dedup_months_threshold=2,
                             discord_history_check_limit=5, jobspy_python_exe=None)
    return WatcherManager(client=SimpleNamespace(), config=config, store=store, health=WatcherHealthTracker())


def _record_scrapes(manager: WatcherManager, channel_id: int, *durations: float) -> None:
    for seconds in durations:
        manager.health.record_scrape_success(channel_id, time.time() - seconds, 10, 5, 1)


# ── sizing ───────────────────────────────────────────────────────────────────

def test_before_any_scrape_is_timed_the_live_mix_gets_the_default_length():
    gap = stagger_gap(LIVE_REFRESHES, [])
    assert gap == scrape_stagger.DEFAULT_SCRAPE_S
    assert _load(gap, LIVE_REFRESHES, gap) < scrape_stagger.TARGET_LOAD, "the live mix is far from the cap"


def test_the_gap_follows_how_long_scrapes_actually_take():
    assert stagger_gap(LIVE_REFRESHES, [100.0, 102.0, 98.0]) == pytest.approx(100.0)
    assert stagger_gap(LIVE_REFRESHES, [120.0, 118.0, 122.0]) == pytest.approx(120.0)


def test_scrapes_cut_short_by_throttling_do_not_shrink_the_gap():
    # 2026-12-04: 429s ended searches early, scrapes took ~24 s, and a gap
    # that followed them invited more 429s. The floor holds the spacing.
    assert stagger_gap(LIVE_REFRESHES, [24.0, 27.0, 20.0]) == scrape_stagger.MIN_GAP_S == 90.0


def test_one_timed_out_scrape_does_not_stretch_the_gap():
    # The median, not the mean: a single 10-minute timeout among normal runs.
    assert stagger_gap(LIVE_REFRESHES, [100.0, 110.0, 120.0, 600.0, 105.0]) == pytest.approx(110.0)


def test_the_scrape_length_part_is_bounded_both_ways():
    assert stagger_gap(LIVE_REFRESHES, [0.5, 0.4, 0.6]) == scrape_stagger.MIN_GAP_S
    assert stagger_gap(LIVE_REFRESHES, [600.0, 590.0]) == scrape_stagger.MAX_GAP_S


@pytest.mark.parametrize("watchers,refresh", [(20, 300), (40, 60), (100, 900)])
def test_a_crowded_fleet_shrinks_the_gap_so_the_queue_cannot_grow(watchers, refresh):
    refreshes = [refresh] * watchers
    gap = stagger_gap(refreshes, [90.0])
    assert gap < 90.0, "a fixed 90 s gap would book more than the clock has"
    assert _load(gap, refreshes, 90.0) == pytest.approx(scrape_stagger.TARGET_LOAD)


def test_the_load_cap_wins_over_the_floor():
    refreshes = [60] * 200   # far past what MIN_GAP_S could serve
    gap = stagger_gap(refreshes, [90.0])
    assert gap < scrape_stagger.MIN_GAP_S
    assert _load(gap, refreshes, 90.0) <= scrape_stagger.TARGET_LOAD + 1e-9


def test_a_refresh_below_the_watchers_own_floor_counts_as_the_floor():
    assert stagger_gap([5] * 30, [90.0]) == pytest.approx(stagger_gap([60] * 30, [90.0]))


def test_the_manager_sizes_from_enabled_watchers_and_recorded_scrapes(tmp_path):
    manager = _manager(tmp_path, dict(enumerate(LIVE_REFRESHES, start=1)))
    assert manager.job_scrape_gap() == scrape_stagger.DEFAULT_SCRAPE_S

    _record_scrapes(manager, 1, 121.0, 119.0)
    _record_scrapes(manager, 4, 120.0)
    assert manager.job_scrape_gap() == pytest.approx(120.0, abs=0.5)


def test_disabled_watchers_take_no_turns(tmp_path):
    crowd = {cid: 300 for cid in range(1, 21)}
    busy = _manager(tmp_path / "busy", crowd)
    quiet = _manager(tmp_path / "quiet", crowd, disabled=tuple(range(2, 21)))
    assert busy.job_scrape_gap() < quiet.job_scrape_gap() == scrape_stagger.DEFAULT_SCRAPE_S


# ── turns ────────────────────────────────────────────────────────────────────

SLACK = 0.05   # Windows timer resolution


def test_turns_go_a_gap_apart_and_a_new_gap_applies_from_the_next_booking():
    async def _scenario() -> list[float]:
        stagger = ScrapeStagger()
        starts: list[float] = []

        async def _take(gap: float) -> None:
            await stagger.wait_turn(gap)
            starts.append(time.monotonic())

        # Three book at 0.3 s; the fourth books after the load changed.
        await asyncio.gather(_take(0.3), _take(0.3), _take(0.3), _take(0.05), _take(0.05))
        return starts

    starts = asyncio.run(_scenario())
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert all(g >= 0.3 - SLACK for g in gaps[:3]), gaps
    assert 0.05 - SLACK <= gaps[3] < 0.3 - SLACK, gaps


def test_a_free_turn_starts_without_yielding_to_the_loop():
    async def _scenario() -> tuple[float, bool]:
        stagger = ScrapeStagger()
        other_ran = False

        async def _other() -> None:
            nonlocal other_ran
            other_ran = True

        task = asyncio.create_task(_other())
        waited = await stagger.wait_turn(10.0)
        ran_before = other_ran
        await task
        return waited, ran_before

    waited, ran_before = asyncio.run(_scenario())
    assert waited == 0.0
    assert not ran_before, "an empty queue must not cost a loop tick"
