from __future__ import annotations

import asyncio
import contextlib
import itertools
import math
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Awaitable, Callable, Coroutine, Iterator, Sequence, TypeVar, cast

_T = TypeVar("_T")

import discord

from config import AppConfig
from services import apply_endpoint, ats_run_log
from services import board_descriptions
from services import capacity
from services import job_service, reddit_service
from services import memory_soak
from services import platform_support
from services.ats_service import ATS_PLATFORMS as _ATS_PLATFORMS, BAMBOOHR as _BAMBOOHR, scrape_ats_platform as _scrape_ats_platform
from services.health import WatcherHealthTracker, compact_age
from services.priority_scheduler import BACKGROUND, PriorityWorkScheduler
from services import scheduler_labels
from state.store import RuntimeStore
from watchers import feedback_hooks, scrape_stagger


def _sync_geonames() -> bool:
    """Refresh data/geonames_raw and rebuild geo.db when new data is published.

    A no-op on the vast majority of runs: the script compares the published
    manifest against the local one and exits immediately when they match.

    Off when GEONAMES_AUTO_SYNC is set to 0/false -- a host on a metered link,
    or one that manages data/ itself, should be able to opt out. Never raises:
    stale geo data degrades location matching, it does not break the scrape,
    and this must not be able to kill the loop that calls it.
    """
    if os.environ.get("GEONAMES_AUTO_SYNC", "1").strip().lower() in {"0", "false", "no"}:
        return False
    script = Path(__file__).resolve().parents[2] / "scripts" / "sync_geonames.py"
    if not script.exists():
        return False
    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True, text=True, timeout=900,
            **platform_support.no_window_kwargs(),
        )
    except Exception as exc:
        print(f"[geonames-sync] skipped: {exc}")
        return False
    # The script prefixes its own lines, so echo the last one verbatim.
    tail = (result.stdout or result.stderr or "").strip().splitlines()
    if tail:
        print(tail[-1])
    return result.returncode == 0


# Where the ATS fleet rotation left off, per platform. Matches the existing
# `.bot_state*.json` ignore rule because that is what it is -- runtime state,
# not data: losing it costs one repeated rotation, never a missed company.
# How long one platform's fan-out may run, and how long the whole cycle may.
#
# These two and the scheduler's width decide, between them, whether every
# platform gets asked at all. Each platform is one scheduler submission, so at
# most `scheduler workers` platforms run at once and the rest queue: sixteen
# platforms across twelve workers is two waves, and two waves of 600s fits
# inside 1800s. Adding a platform is therefore free until it pushes the wave
# count up -- which is why `test_ats_cycle_budget.py` checks the arithmetic
# rather than leaving it to be rediscovered when a platform silently stops
# being reached.
#
# Worst case by construction: almost every platform finishes in seconds, and
# only the largest fleets approach their bound at all.
ATS_PLATFORM_TIMEOUT_S = 1800
ATS_PLATFORM_DRAIN_MARGIN_S = 180
ATS_PLATFORM_FANOUT_BUDGET_S = ATS_PLATFORM_TIMEOUT_S - ATS_PLATFORM_DRAIN_MARGIN_S

# How much more of its fleet a platform is offered after a cycle in which it
# finished everything it was given. The fan-out is sized to what the last
# cycle actually completed (see ats_fanout_cap), so this is the only way the
# ask ever grows; a cut-off shrinks it straight back to what fit. Gentle,
# because the price of overshooting is not the cancelled queue -- that is
# free -- but the in-flight slugs the pool must still drain past the budget,
# each a board fetch plus an enrichment pass over its postings.
ATS_FANOUT_GROWTH = 1.25

# Absolute ceiling on a cycle however narrow the host. The loop scrapes four
# times a day, so a cycle has six hours of room; this leaves it most of that
# while still guaranteeing the loop returns to its own scheduling.
ATS_CYCLE_TIMEOUT_CAP_S = 14400

# Wall clock the daily slug validation may spend, shared across every platform
# still to go. It runs once a day and delays that day's first scrape by at most
# this, against six hours of room -- and what it buys that scrape is a fleet
# with the morning's dead boards already suppressed. Deliberately far short of
# a full sweep: the validator's TTL means each run probes what has gone stale,
# so daily runs converge on the fleet rather than re-asking it.
ATS_VALIDATION_BUDGET_S = 900.0

# Wall clock the daily company harvest may spend. The same size as validation
# above, and for the stronger reason: harvesting is what finds companies nobody
# has heard of yet, so it is tempting to let it run long. It must not. It sits
# ahead of validation in the rollover, so its budget and validation's are spent
# back to back before the day's first scrape.
#
# A short budget costs nothing here because the harvester resumes. A run cut
# off part way leaves its crawl unrecorded, so the next day starts the same
# crawl again and reaches further into the fleet; a new Common Crawl snapshot
# appears roughly monthly, which is weeks of daily runs to work through one.
ATS_HARVEST_BUDGET_S = 900.0

# Hard ceiling on each daily maintenance child. The budgets above are the
# scripts' own promises; this is what happens when one is broken (a network
# read with no timeout, a git fetch waiting on a dead remote): the child is
# killed rather than holding a scheduler worker for the rest of the process.
MAINTENANCE_CHILD_GRACE_S = 600.0


# Smallest per-platform budget the shrink below may hand out. Under this a
# platform cannot finish even a small fleet, so a cycle that reached every
# platform for 200s each would be worse than one that reached most of them
# properly -- past here, truncation is the better trade.
ATS_PLATFORM_TIMEOUT_FLOOR_S = 300

def ats_effective_platform_timeout(
    platform_count: int,
    workers: int,
    platform_timeout: int | float | None = None,
) -> float:
    """The per-platform budget that actually lets every wave run on THIS host.

    Raising the configured budget to 1800s bought each platform far more of
    its fleet, but it also broke the invariant the cycle bound exists to hold:
    18 platforms one-at-a-time is 18 waves, and 18 x 1800s is well past the
    four-hour cap, so the last waves were cancelled wholesale and the cycle
    still returned looking like a success.

    Shrinking the per-platform budget to fit is the honest trade. A wide host
    is untouched -- 18 platforms over 12 workers is two waves, and two times
    1800s is comfortably inside the cap -- so this only binds where the host
    genuinely cannot afford the full budget, and there it hands every platform
    a smaller turn rather than handing some of them none at all.
    """
    configured = platform_timeout or ATS_PLATFORM_TIMEOUT_S
    waves = max(1, math.ceil(max(platform_count, 1) / max(workers, 1)))
    # Whole seconds, rounded down: 14400 / 27 is 533.33..., and 27 of those
    # come to 14400.0000000002, just past the cap they were cut to fit.
    affordable = ATS_CYCLE_TIMEOUT_CAP_S // waves
    # The floor bounds the SHRINK; it must never raise a budget that was
    # deliberately configured lower, or a caller asking for a short bound
    # (a test, or a host tuned down on purpose) would silently get 300s.
    return min(configured, max(ATS_PLATFORM_TIMEOUT_FLOOR_S, affordable))


def ats_cycle_timeout(
    platform_count: int,
    workers: int,
    platform_timeout: int | float | None = None,
) -> float:
    """Long enough for every platform to get a turn on THIS host.

    A fixed 1800s assumed the roster fits in three waves, which was true at
    twelve workers and fifteen platforms. It is not true everywhere: at five
    workers, fifteen platforms fill 1800s exactly and sixteen need 2400s, so
    the sixteenth platform pushes a whole wave past the bound. That wave is
    cancelled wholesale -- those platforms are never asked, and the cycle still
    returns what it gathered and reports success.

    Deriving the bound instead means adding a platform can never silently cost
    a wave, on any host, which is the failure mode this codebase keeps finding:
    something stops happening and nothing says so.
    """
    per_platform = ats_effective_platform_timeout(platform_count, workers, platform_timeout)
    waves = max(1, math.ceil(max(platform_count, 1) / max(workers, 1)))
    return min(waves * per_platform, ATS_CYCLE_TIMEOUT_CAP_S)

def ats_fanout_cap(
    fleet_size: int,
    head_size: int,
    floor: int,
    last_submitted: int,
    last_completed: int,
    growth: float = ATS_FANOUT_GROWTH,
    min_tail: int | None = None,
) -> int:
    """How many of a platform's boards to ask this cycle.

    The fan-out used to be handed the whole fleet and cut off at its budget.
    That is the right shape when a fleet nearly fits and the wrong one when
    it does not: 135,475 slugs across eighteen platforms, of which 1,633 are
    known to post in a wanted country, meant every cycle submitted ~98% work
    it would cancel, the cancelled tail's in-flight survivors held their
    scheduler workers for 3-4x the budget, and the next cycle's platforms
    queued behind them until their own bound expired before they started --
    "timed out (0/0 companies reached)" on all eighteen, every cycle.

    So the ask is sized to what fits, from the only evidence there is:

    - The geo-preferred head is always asked whole. It is the head because it
      is the part that yields.
    - No cycle recorded yet: head plus *floor*, where the floor is what the
      pool is guaranteed to drain inside its budget even if every fetch hangs
      (fanout_capacity). Pessimistic on purpose; it is a first guess.
    - The last cycle was cut off: ask what it completed. That is a direct
      measurement of what the budget affords on this host against this
      vendor today, and it overrides the floor: the floor assumes one request
      per board, and a board on icims is a sitemap plus a page per posting.
      Measured on the first capped cycle, icims completed 103 of the 600 the
      floor had promised would fit. Only *min_tail* (one wave of the pool)
      is kept under the ask, so discovery never stops entirely.
    - The last cycle finished everything it was given: ask for *growth* more,
      so a platform that fits keeps widening until it finds its edge.

    Never below the head, never above the fleet. The tail slice this leaves
    is still rotated by _rotate_tail, so a smaller ask does not mean the same
    companies each cycle -- it means the whole fleet is walked in more,
    shorter steps, each of which actually completes.
    """
    fleet_size = max(0, int(fleet_size))
    head_size = max(0, min(int(head_size), fleet_size))
    floor = max(0, int(floor))
    min_tail = floor if min_tail is None else max(0, min(int(min_tail), floor))
    if last_submitted <= 0:
        target = head_size + floor
    elif last_completed >= last_submitted:
        target = max(head_size + floor, math.ceil(last_completed * max(1.0, growth)))
    else:
        target = max(head_size + min_tail, int(last_completed))
    return max(head_size, min(target, fleet_size))


def _with_stamp(source: Mapping[str, Any], counts: dict[str, Any]) -> dict[str, Any]:
    """`counts`, plus the fan-out record's stamp when `source` carries one."""
    if source.get("stamp") is not None:
        counts["stamp"] = int(source["stamp"])
    return counts


def _fanout_applied(entry: Mapping[str, Any], key: str, fan: Mapping[str, Any]) -> bool:
    """True when this fan-out record already moved the cursor stored under `key`.

    Each record (ats_service.record_fanout) must move a cursor once. A cycle
    that ends without a new record leaves the old one readable, from
    LAST_FANOUT in this process or from the saved state after a restart, and
    moving by it again jumps over that many companies. A record with no stamp
    (state written before stamps existed) is treated as new, as it always was.
    """
    stamp = fan.get("stamp")
    return stamp is not None and entry.get(key) == stamp


def fanout_reached(fan: dict[str, int]) -> str:
    """Coverage for a log line, distinguishing "reached nothing" from
    "never got as far as fanning out".

    Zero submitted means the platform's thread had not reached its fan-out
    when the bound expired: still queued behind other work, or still ordering
    its fleet. Printing that as "0/0 companies reached" made it read as a
    scrape that ran and found no one, which is the opposite of what happened
    and sent the last diagnosis looking inside the scraper for an hour that
    was spent in the scheduler queue.
    """
    submitted = int(fan.get("submitted", 0))
    completed = int(fan.get("completed", 0))
    if submitted <= 0:
        return "no fan-out recorded: still queued or still ordering the fleet when the bound expired"
    return f"{completed:,}/{submitted:,} companies reached"


def exception_text(exc: BaseException) -> str:
    """A never-empty description of *exc*.

    str() on a timeout is the empty string, so every place that logged or
    recorded one produced a blank: the log read "timed out or errored: " with
    nothing after the colon, and health recorded an error whose message was
    falsy. Both readers then had to guess. Rendering goes through here so a
    new call site cannot reintroduce it by writing the obvious str(exc).
    """
    return str(exc) or type(exc).__name__


def ats_platform_slots(workers: int, reserved_interactive: int = 0) -> int:
    """Static fallback for ATS platform slots: half of general workers."""
    general = max(1, workers - max(0, reserved_interactive))
    return max(1, general // 2)


def _iter_task_labels(entries: Any) -> Iterator[str]:
    """Yield a task label from each scheduler entry, whatever shape it arrives in.

    stats() gives in_flight as {"label": ..., "age_seconds": ...} and
    queued_labels as bare strings; tests have historically passed tuples.
    Reading only one of those shapes is what broke the slot maths, so read
    all three rather than trusting any single one.
    """
    for item in entries or []:
        if isinstance(item, dict):
            label = item.get("label")
        elif isinstance(item, (tuple, list)):
            label = item[0] if item else None
        else:
            label = item
        if label:
            yield str(label)


def _describe_then_judge(channel_id: int, items: list[dict[str, Any]], settings: dict[str, Any]) -> list[dict[str, Any]]:
    """The semantic gate, after board postings that came without a description
    get the posting's own text (board_descriptions): judged on their title
    alone, a hardware internship scored like a marketing one. Blocking --
    network and one model call -- so it runs on a worker thread."""
    report = board_descriptions.fill_board_descriptions(items)
    if report.wanted:
        print(f"[watcher] channel {channel_id} board descriptions: {report.summary()}")
    board_descriptions.attach_content(items)  # the gate judges duty/requirement pieces, every source
    kept = job_service.channel_semantic_filter(items, settings)
    for item in items:
        item.pop(job_service.SEMANTIC_CONTENT_KEY, None)  # the gate's input only: never archived or sent
    return kept


def _is_ats_label(label: str) -> bool:
    return label.startswith(scheduler_labels.ATS_SCRAPE)


def dynamic_ats_platform_slots(
    scheduler_or_stats: Any,
    override: int | None = None,
    min_slots: int | None = None,
    max_slots: int | None = None,
) -> int:
    """Dynamically recalculate how many ATS platforms may run concurrently.

    Instead of a fixed static split, this recalculates from live scheduler state:
    - If other background tasks (job watcher scraping, reddit scraping) or user commands
      are queued or in-flight, ATS yields workers and throttles back down to its floor.
    - If the scheduler is otherwise idle (no competing tasks queued or active), ATS dynamically
      expands up to `general - 1` (or max_slots) to drain the fleet much faster.
    """
    if override is not None and override > 0:
        return override

    if hasattr(scheduler_or_stats, "stats") and callable(scheduler_or_stats.stats):
        stats = scheduler_or_stats.stats()
    elif isinstance(scheduler_or_stats, dict):
        stats = scheduler_or_stats
    else:
        workers = int(scheduler_or_stats or 1)
        return max(1, workers // 2)

    workers = max(1, int(stats.get("workers", 1) or 1))
    reserved = max(0, int(stats.get("reserved_interactive", 0) or 0))
    general = max(1, workers - reserved)

    # Count active non-ATS work currently holding workers. stats() reports
    # in_flight as dicts; a tuple/str reader silently matched none of them and
    # scored every running ATS platform as a competitor, so the pool throttled
    # itself to the floor the moment it started working.
    other_in_flight = sum(
        1 for label in _iter_task_labels(stats.get("in_flight")) if not _is_ats_label(label)
    )

    # Count competing tasks waiting in queue. Same trap on the queue side: the
    # tier totals include ATS's own backlog, so a saturated pool subtracted
    # ATS's waiting platforms from ATS's own budget. Prefer real labels.
    queued_labels = stats.get("queued_labels")
    if queued_labels is None:
        queued_competing = (
            int(stats.get("queued_interactive", 0) or 0)
            + int(stats.get("queued_promoted", 0) or 0)
            + int(stats.get("queued_background", 0) or 0)
        )
    else:
        queued_competing = sum(
            1 for label in _iter_task_labels(queued_labels) if not _is_ats_label(label)
        )

    # Floor: safe minimum so ATS never completely stalls (at least general // 3, min 1)
    floor = min_slots if min_slots is not None else max(1, general // 3)
    # Ceiling: leave real room for the watcher fleet, not a token single slot.
    #
    # `general - 1` looks safe and is not, because this gate only decides who
    # STARTS. A platform holds its slot for up to the full per-platform budget
    # -- half an hour now, up from ten minutes -- and nothing reclaims it when
    # a watcher wakes. So a cycle that happens to begin while the pool is idle
    # pins 9 of 10 general workers for thirty minutes, and the nine channel and
    # reddit watchers behind it share the one that is left. The recalculation
    # reads as if it throttles back under load; for the life of a platform it
    # cannot.
    #
    # Reserving a quarter of the general pool (floored at 2) keeps a couple of
    # watchers able to start at any point in a cycle while still letting ATS
    # take most of an otherwise idle host -- the expansion this is for.
    watcher_headroom = max(2, general // 4)
    ceiling = max_slots if max_slots is not None else max(1, general - watcher_headroom)

    # Dynamic available: general workers minus competing demand
    dynamic_available = general - other_in_flight - queued_competing
    return max(floor, min(dynamic_available, ceiling))



_ATS_ROTATION_STATE = ".bot_state.ats_rotation.json"
# The last four ATS cycle times (services.ats_run_log), so a restart keeps the
# day's count.
_ATS_RUNS_STATE = ".bot_state.ats_runs.json"

# Platforms are scraped concurrently and share one state file, so the
# read-modify-write has to be serialised or two platforms landing together lose
# one of the two cursors.
_ATS_ROTATION_LOCK = threading.Lock()


class WatcherManager:
    def __init__(
        self,
        client: discord.Client,
        config: AppConfig,
        store: RuntimeStore,
        health: WatcherHealthTracker,
        scheduler: PriorityWorkScheduler | None = None,
    ) -> None:
        self.client = client
        self.config = config
        self.store = store
        self.health = health
        # Callers (app.py) should pass a shared scheduler so interactive
        # commands and background watcher work actually arbitrate against
        # each other; a private one here is only a safety net for callers
        # (tests) that don't care about cross-domain prioritization.
        self.scheduler = scheduler or PriorityWorkScheduler()

        self.channel_job_tasks: dict[int, asyncio.Task[Any]] = {}
        self.channel_reddit_tasks: dict[int, asyncio.Task[Any]] = {}
        self.channel_active_process: dict[int, str] = {}
        self.channel_recent_messages: dict[tuple[int, str], str] = {}
        self.channel_listing_files: dict[tuple[int, str], Path] = {}
        self.channel_send_locks: dict[tuple[int, str], asyncio.Lock] = {}  # quality: allow QD004 (bounded: one per channel)
        self.cheatsheet_ensurer: Callable[[int, str], Coroutine[Any, Any, None]] | None = None
        self._ats_scrape_task: asyncio.Task[Any] | None = None
        self._watchdog_task: asyncio.Task[Any] | None = None
        # The loop keeps only weak references to tasks, so a fire-and-forget
        # task with no other owner can be collected before it finishes.
        self._detached_tasks: set[asyncio.Task[Any]] = set()
        self.feedback = feedback_hooks.FeedbackRecorder(client, self.spawn_detached)
        # Job watcher scrapes take turns, a load-sized gap apart (see
        # watchers/scrape_stagger.py). Only touched on the event loop.
        self.scrape_stagger = scrape_stagger.ScrapeStagger()

        self._active_send_cycles: int = 0
        self._send_idle_event: asyncio.Event = asyncio.Event()
        self._send_idle_event.set()

        self._active_work_cycles: int = 0
        self._work_idle_event: asyncio.Event = asyncio.Event()
        self._work_idle_event.set()

    @contextlib.asynccontextmanager
    async def work_guard(self):
        """Acquire while any significant work is running. Shutdown waits for all guards to release."""
        self._active_work_cycles += 1
        self._work_idle_event.clear()
        try:
            yield
        finally:
            self._active_work_cycles = max(0, self._active_work_cycles - 1)
            if self._active_work_cycles == 0:
                self._work_idle_event.set()

    async def _tracked_to_thread(
        self,
        fn: Callable[..., _T],
        *args: Any,
        cost: float | None = None,
        label: str | None = None,
        **kwargs: Any,
    ) -> _T:
        """Run fn on the shared priority scheduler (background tier) and hold
        a work_guard for the duration. Pass `label` so the scheduler can
        derive `cost` from that label's actual measured median duration
        (rolling two-day window) instead of a static guess; pass an explicit
        `cost` only to override that."""
        async with self.work_guard():
            return await self.scheduler.run(fn, *args, tier=BACKGROUND, cost=cost, label=label, **kwargs)

    async def drain_active_work(self, timeout: float = 120.0) -> bool:
        """Block until all work_guard holders have released. Returns False on timeout or cancellation."""
        if self._work_idle_event.is_set():
            return True
        print(f"[shutdown] Waiting up to {timeout:.0f}s for {self._active_work_cycles} active operation(s) to finish...")
        try:
            await asyncio.wait_for(self._work_idle_event.wait(), timeout=timeout)
            return True
        except BaseException:
            return False

    def _enter_send_cycle(self) -> None:
        self._active_send_cycles += 1
        self._send_idle_event.clear()

    def _exit_send_cycle(self) -> None:
        self._active_send_cycles = max(0, self._active_send_cycles - 1)
        if self._active_send_cycles == 0:
            self._send_idle_event.set()

    async def drain_active_sends(self, timeout: float = 30.0) -> bool:
        """Block until no watcher is mid-send. Returns False on timeout."""
        if self._send_idle_event.is_set():
            return True
        print(f"[shutdown] Waiting up to {timeout:.0f}s for {self._active_send_cycles} active send cycle(s)...")
        try:
            await asyncio.wait_for(self._send_idle_event.wait(), timeout=timeout)
            return True
        except BaseException:
            return False

    def set_cheatsheet_ensurer(self, ensurer: Callable[[int, str], Coroutine[Any, Any, None]] | None) -> None:
        self.cheatsheet_ensurer = ensurer

    def _schedule_cheatsheet_check(self, channel_id: int, sheet_kind: str) -> None:
        if self.cheatsheet_ensurer is None:
            return
        task = asyncio.create_task(self.cheatsheet_ensurer(channel_id, sheet_kind))
        self._detached_tasks.add(task)
        task.add_done_callback(self._detached_tasks.discard)

    def dedup_months_threshold(self) -> int:
        return int(getattr(self.config, "dedup_months_threshold", job_service.DEDUP_MONTHS_THRESHOLD))

    def dedup_job_window_days(self) -> int:
        return int(getattr(self.config, "dedup_job_window_days", job_service.DEDUP_JOB_WINDOW_DAYS))

    def dedup_cross_platform_window_days(self) -> int:
        return int(getattr(
            self.config, "dedup_cross_platform_window_days", job_service.DEDUP_CROSS_PLATFORM_WINDOW_DAYS
        ))

    def _dedup_listing_file(self, channel_id: int, watcher_type: str) -> Path:
        """Canonical per-watcher listing key used to derive dedup storage namespace."""
        return self.config.base_dir / f".message_listing_{channel_id}_{watcher_type}.json"

    def _attached_listing_file(self, channel_id: int, watcher_type: str) -> Path:
        """Return channel/watcher dedup listing file attached at watcher startup."""
        key = (channel_id, watcher_type)
        attached = self.channel_listing_files.get(key)
        if attached is not None:
            return attached
        fallback = self._dedup_listing_file(channel_id, watcher_type)
        self.channel_listing_files[key] = fallback
        return fallback

    def _ensure_watcher_dedup_directory(self, channel_id: int, watcher_type: str) -> None:
        listing_file = self._attached_listing_file(channel_id, watcher_type)
        try:
            job_service.ensure_dedup_directory_for_listing_file(listing_file)
            changed = job_service.normalize_dedup_storage_for_listing_file(listing_file)
            if changed:
                print(f"Watcher dedup normalized for {channel_id}/{watcher_type}")
        except Exception as exc:
            print(f"Watcher dedup directory init failed for {channel_id}/{watcher_type}: {exc}")

    async def _channel_exists(self, channel_id: int) -> bool:
        cached = self.client.get_channel(channel_id)
        if cached is not None:
            return True
        try:
            fetched = await self.client.fetch_channel(channel_id)
        except discord.NotFound:
            return False
        except discord.Forbidden:
            return False
        except discord.HTTPException as exc:
            # Fail open on transient API/network issues to avoid purging valid watchers.
            print(f"Channel existence probe failed for {channel_id}: {exc}")
            return True
        except Exception as exc:
            # Unexpected failures should not trigger destructive state cleanup.
            print(f"Unexpected channel probe failure for {channel_id}: {exc}")
            return True
        if fetched is None:
            return False
        return True

    def _purge_deleted_job_channel(self, channel_id: int) -> None:
        self.store.remove_job_channel(channel_id)
        self.channel_job_tasks.pop(channel_id, None)
        self.channel_active_process.pop(channel_id, None)
        self.channel_recent_messages.pop((channel_id, "job"), None)
        listing_file = self._attached_listing_file(channel_id, "job")
        self.channel_listing_files.pop((channel_id, "job"), None)
        dedup_dir = job_service.dedup_directory_for_listing_file(listing_file)
        if dedup_dir.exists():
            try:
                for child in dedup_dir.glob("*"):
                    if child.is_file():
                        child.unlink(missing_ok=True)
                dedup_dir.rmdir()
            except Exception as exc:
                print(f"Could not remove dedup directory for deleted channel {channel_id}: {exc}")


    def remember_message(self, channel_id: int, content: str, watcher_type: str = "job") -> None:
        key = (channel_id, watcher_type)
        self.channel_recent_messages[key] = content.strip()

    async def should_skip_duplicate_message(self, channel_id: int, channel: Any, content: str, watcher_type: str = "job") -> bool:
        normalized = content.strip()
        key = (channel_id, watcher_type)
        remembered = self.channel_recent_messages.get(key)
        if remembered == normalized:
            return True

        if not hasattr(channel, "history"):
            return False

        try:
            async for recent in channel.history(limit=self.config.discord_history_check_limit):
                if recent is None:
                    continue

                recent_author = getattr(recent, "author", None)
                current_user = getattr(self.client, "user", None)
                if recent_author is None:
                    continue
                if current_user is not None:
                    if getattr(recent_author, "id", None) != getattr(current_user, "id", None):
                        continue
                elif not bool(getattr(recent_author, "bot", False)):
                    continue

                # Only suppress if the most recent bot-authored message is identical.
                if str(getattr(recent, "content", "")).strip() == normalized:
                    self.remember_message(channel_id, normalized, watcher_type=watcher_type)
                    return True
                return False
        except Exception as exc:
            print(f"Watcher dedupe check failed: {exc}")


        return False

    async def _is_duplicate_message(self, channel_id: int, channel: Any, content: str, watcher_type: str = "job") -> bool:
        listing_file = self._attached_listing_file(channel_id, watcher_type)
        # Off the loop: the check globs the dedup directory and parses up to
        # six FIFO files of five hundred rows, per message. loop_watch caught
        # the loop thread inside exactly that (scandir, read_text) on the
        # ticks that ran late; the per-channel send lock still serialises
        # check, send and record, so nothing about ordering changes.
        if await asyncio.to_thread(
            job_service.is_message_duplicate,
            content,
            listing_file,
            months_threshold=self.dedup_months_threshold(),
            days_threshold=self.dedup_job_window_days() if watcher_type == "job" else None,
        ):
            return True

        return await self.should_skip_duplicate_message(channel_id, channel, content, watcher_type=watcher_type)


    async def _is_cross_platform_duplicate(self, channel_id: int, cross_platform_key: str) -> bool:
        """Repeats: Blocked check -- same "[Company] Title" sent off any platform
        inside the cross-platform window (the job window unless configured)."""
        listing_file = self._attached_listing_file(channel_id, "job")
        return await asyncio.to_thread(
            job_service.is_message_duplicate,
            cross_platform_key,
            listing_file,
            days_threshold=self.dedup_cross_platform_window_days(),
        )

    async def _record_dedup_after_send(self, channel_id: int, watcher_type: str, content: str) -> bool:
        """Persist watcher dedup record only after a successful message send.

        Off the loop for the same reason as the check: recording rewrites the
        FIFO files (loop_watch caught _write_fifo_rows on the loop thread).
        """
        listing_file = self._attached_listing_file(channel_id, watcher_type)
        recorded = await asyncio.to_thread(job_service.record_message_for_dedup, content, listing_file)
        if not recorded:
            print(f"Watcher dedup record failed for {channel_id}/{watcher_type}")
        return recorded

    def _channel_send_lock(self, channel_id: int, watcher_type: str) -> asyncio.Lock:
        key = (channel_id, watcher_type)
        lock = self.channel_send_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self.channel_send_locks[key] = lock
        return lock


    async def send_watcher_message(
        self,
        channel_id: int,
        content: str,
        check_duplicate: bool = True,
        watcher_type: str = "job",
        dedup_key: str | None = None,
        cross_platform_key: str | None = None,
        on_sent: Callable[[discord.Message], None] | None = None,
    ) -> bool:
        """Send unless already sent; record the dedup rows only after the send.
        `on_sent` gets the sent message (the job watcher records it for feedback).

        dedup_key is held for the watcher's full window (45 days for jobs).
        cross_platform_key, passed only by job channels with Repeats: Blocked,
        is the platform-free "[Company] Title" line and is held for the
        cross-platform window (45 days, same as the job window) on top of that.
        """
        channel = self.client.get_channel(channel_id)
        if channel is None or not hasattr(channel, "send"):  # a forum or category takes no messages
            return False
        sender = cast(discord.abc.Messageable, channel)

        text = content[:1900]
        key = (dedup_key or text)[:1900]
        cross_key = cross_platform_key[:1900] if cross_platform_key else None

        async with self._channel_send_lock(channel_id, watcher_type):
            if check_duplicate:
                if await self._is_duplicate_message(channel_id, channel, key, watcher_type=watcher_type):
                    return False
                if cross_key and await self._is_cross_platform_duplicate(channel_id, cross_key):
                    return False

            message = await sender.send(text)
            if on_sent is not None:
                on_sent(message)
            await self._record_dedup_after_send(channel_id, watcher_type, key)
            if cross_key:
                await self._record_dedup_after_send(channel_id, watcher_type, cross_key)
            self.remember_message(channel_id, key, watcher_type=watcher_type)
            return True

    async def send_reddit_gallery_message(self, channel_id: int, item: dict[str, Any]) -> bool:
        channel = self.client.get_channel(channel_id)
        if channel is None or not hasattr(channel, "send"):  # a forum or category takes no messages
            return False
        sender = cast(discord.abc.Messageable, channel)

        title = str(item.get("title") or "(untitled)")
        permalink = str(item.get("permalink") or item.get("link") or "")
        print(f"[watcher][diag] gallery msg ch={channel_id} id={item.get('id')} title={title[:60]} gallery={len(item.get('gallery_links',[]))}")
        gallery_links = [
            str(url).strip()
            for url in item.get("gallery_links", [])
            if str(url).strip().startswith("http")
        ]
        stable_key = f"{title}\n{permalink}".strip()
        if len(gallery_links) <= 1:
            return await self.send_watcher_message(
                channel_id,
                f"{title}\n{str(item.get('link') or '')}".strip(),
                watcher_type="reddit",
                dedup_key=stable_key,
            )

        dedupe_key = stable_key

        async with self._channel_send_lock(channel_id, "reddit"):
            if await self._is_duplicate_message(channel_id, channel, dedupe_key, watcher_type="reddit"):
                return False

            embeds: list[discord.Embed] = []
            for index, url in enumerate(gallery_links[:10]):
                if index == 0:
                    embed = discord.Embed(title=title, url=permalink or None)
                else:
                    embed = discord.Embed(url=permalink or None)
                embed.set_image(url=url)
                embeds.append(embed)

            text = f"{title}\n{permalink}".strip()
            await sender.send(content=(text or None), embeds=embeds)
            await self._record_dedup_after_send(channel_id, "reddit", dedupe_key)
            self.remember_message(channel_id, dedupe_key, watcher_type="reddit")
            return True

    @staticmethod
    def format_job_watcher_message(item: dict[str, Any]) -> str:
        site_label = str(item.get("site_label") or "Unknown site")
        # shape_job_item already ended the title with its location; reading
        # the location again here printed it twice: "(Philippines) (Philippines)".
        title = str(item.get("title") or "(job)").strip()
        if len(title) > 220:
            title = f"{title[:217].rstrip()}..."

        link = str(item.get("link") or "").strip()

        lines = [f"[{site_label}] {title}"]
        if link:
            lines.append(link)

        # Only a link that goes somewhere the posting's does not. Lever's is the
        # posting's own URL plus "/apply" -- the same page's form, said twice.
        apply_link = str(item.get("apply_link") or "").strip()
        if apply_link:
            from services.job_service import canonicalize_job_link
            posting = (canonicalize_job_link(link) or link).rstrip("/")
            if not posting or not (canonicalize_job_link(apply_link) or apply_link).startswith(posting):
                lines.append(f"Apply: {apply_link}")

        contact_emails = [str(value).strip() for value in item.get("contact_emails", []) if str(value).strip()]
        contact_emails = list(dict.fromkeys(contact_emails))
        if contact_emails:
            lines.append(f"Email: {', '.join(contact_emails[:2])}")

        contact_phones = [str(value).strip() for value in item.get("contact_phones", []) if str(value).strip()]
        contact_phones = list(dict.fromkeys(contact_phones))
        if contact_phones:
            lines.append(f"Phone: {', '.join(contact_phones[:2])}")

        return "\n".join(lines).strip()

    @classmethod
    def job_dedup_keys(
        cls, item: dict[str, Any], formatted_msg: str, allow_repeats: bool = False
    ) -> tuple[str, str | None]:
        """(platform key, cross-platform key or None) for one job message.

        The platform key is the message itself ("[Platform/Company] Title"),
        held for the full job window whatever the Repeats toggle says. With
        Repeats: Blocked there is also the "[Company] Title" key, held for the
        cross-platform window (45 days by default). None when the toggle is Allowed or when
        the message carries no company to key on.
        """
        if allow_repeats:
            return formatted_msg, None
        cross = cls.format_job_dedup_key(item, formatted_msg, allow_repeats=False)
        if job_service.dedup_line_from_message(cross) == job_service.dedup_line_from_message(formatted_msg):
            return formatted_msg, None
        return formatted_msg, cross

    @staticmethod
    def format_job_dedup_key(item: dict[str, Any], formatted_msg: str, allow_repeats: bool = False) -> str:
        """Derive the dedup key for a job message.

        When allow_repeats is False (the default), normalizes the "[Platform/Company]"
        prefix to "[Company]" so the same job reposted by the same employer on different
        platforms generates an identical key and is deduplicated.
        When allow_repeats is True, keeps the platform in the prefix so repeated postings
        across different platforms are allowed and sent.
        """
        if allow_repeats:
            return formatted_msg

        lines = formatted_msg.strip().split("\n")
        if not lines:
            return formatted_msg
        first_line = lines[0].strip()
        m = re.match(r"^\[[^/\]]+/([^\]]+)\]\s*(.*)$", first_line)
        if m:
            raw_comp = m.group(1).strip()
            norm_comp = job_service.normalize_company_name(raw_comp) or raw_comp
            normalized_first_line = f"[{norm_comp}] {m.group(2).strip()}"
            return "\n".join([normalized_first_line] + lines[1:])
        company = str(item.get("company") or "").strip()
        if company:
            norm_comp = job_service.normalize_company_name(company) or company
            m_site = re.match(r"^\[[^\]]+\]\s*(.*)$", first_line)
            title_rest = m_site.group(1).strip() if m_site else first_line
            normalized_first_line = f"[{norm_comp}] {title_rest}"
            return "\n".join([normalized_first_line] + lines[1:])
        return formatted_msg

    @staticmethod
    def format_reddit_watcher_message(item: dict[str, Any], max_len: int = 1850) -> str:
        title = str(item.get("title") or "(untitled)")
        link = str(item.get("link") or "")
        permalink = str(item.get("permalink") or link)
        gallery_links = [
            str(url).strip()
            for url in item.get("gallery_links", [])
            if str(url).strip().startswith("http")
        ]

        if len(gallery_links) <= 1:
            return f"{title}\n{link}".strip()

        lines = [title, f"Gallery post: {permalink}"]
        for url in gallery_links:
            candidate = "\n".join(lines + [url])
            if len(candidate) > max_len:
                break
            lines.append(url)
        return "\n".join(lines)

    def acquire_channel_process(self, channel_id: int, process_name: str) -> bool:
        current = self.channel_active_process.get(channel_id)
        if current and current != process_name:
            return False
        self.channel_active_process[channel_id] = process_name
        return True

    def release_channel_process(self, channel_id: int, process_name: str) -> None:
        if self.channel_active_process.get(channel_id) == process_name:
            self.channel_active_process.pop(channel_id, None)

    def _finalize_channel_task(
        self,
        task_map: dict[int, asyncio.Task[Any]],
        channel_id: int,
        process_name: str,
        task: asyncio.Task[Any],
    ) -> None:
        current = task_map.get(channel_id)
        if current is task:
            task_map.pop(channel_id, None)
        self.release_channel_process(channel_id, process_name)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            print(f"{process_name} stopped for channel {channel_id}: {exc}")

    def spawn_detached(self, coroutine: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        """A fire-and-forget task, held until it finishes."""
        task = asyncio.create_task(coroutine)
        self._detached_tasks.add(task)
        task.add_done_callback(self._detached_tasks.discard)
        return task

    def job_channel_ids(self) -> list[int]:
        return list(self.store.channel_job_settings)

    def create_channel_task(
        self,
        task_map: dict[int, asyncio.Task[Any]],
        channel_id: int,
        process_name: str,
        coroutine: Coroutine[Any, Any, Any],
    ) -> asyncio.Task[Any]:
        task = asyncio.create_task(coroutine)
        task_map[channel_id] = task
        task.add_done_callback(lambda completed: self._finalize_channel_task(task_map, channel_id, process_name, completed))
        return task

    def _on_job_posted(self, channel_id: int, item: dict[str, Any]) -> Callable[[discord.Message], None]:
        """What happens the moment a job lands in Discord: ✅/❌ and the
        feedback record, and the same posting into the watcher's apply queue
        when its endpoint is on."""
        feedback = self.feedback.on_sent(channel_id, item)

        def posted(message: discord.Message) -> None:
            feedback(message)
            apply_endpoint.endpoints().on_posted(channel_id, item, getattr(message, "jump_url", ""))

        return posted

    async def _archive_sent_jobs(self, channel_id: int, sent_items: list[dict[str, Any]]) -> None:
        try:
            from datetime import date as _date
            from services.jba.merge_data import log_jobs
            today = _date.today().isoformat()
            for item in sent_items:
                if not item.get("date_posted"):
                    item["date_posted"] = today
            await asyncio.to_thread(log_jobs, sent_items)
        except Exception as exc:
            # The jobs were posted; only the archive copy is lost.
            print(f"[watcher] archive log failed for channel {channel_id}: {exc}")

    def job_scrape_gap(self) -> float:
        """The current gap between job watcher scrape starts: sized from every
        enabled watcher's refresh interval and how long recent scrapes took."""
        refreshes = [
            float(self.store.get_job_settings(cid).get("refresh_seconds", 300))
            for cid, settings in self.store.channel_job_settings.items()
            if settings.get("enabled")
        ]
        durations = [
            event.duration_s
            for health in self.health.all_job_health().values()
            for event in health.recent_events
        ]
        return scrape_stagger.stagger_gap(refreshes, durations)

    async def _wait_job_scrape_turn(self, channel_id: int) -> None:
        """Hold this watcher's scrape until its turn: one gap after the last
        scrape any watcher started, in arrival order."""
        gap = self.job_scrape_gap()
        waited = await self.scrape_stagger.wait_turn(gap)
        if waited > 0:
            print(f"[watcher] channel {channel_id} scrape waited {waited:.0f}s for its turn (gap {gap:.0f}s)")

    async def _run_job_watcher(self, channel_id: int) -> None:
        while self.store.get_job_settings(channel_id)["enabled"]:
            if not await self._channel_exists(channel_id):
                print(f"Purging job watcher for deleted or inaccessible channel {channel_id}.")
                self._purge_deleted_job_channel(channel_id)
                return
            await self._wait_job_scrape_turn(channel_id)
            settings = self.store.get_job_settings(channel_id)
            allow_repeats = job_service.repeats_allowed(settings)
            _scrape_start = self.health.begin_scrape()
            try:
                items = await self._tracked_to_thread(
                    job_service.scrape_job_postings,
                    settings["sites"],
                    settings["keywords"],
                    settings["location"],
                    self.config.jobspy_python_exe,
                    int(settings.get("hours_old") or 72),
                    int(settings["results_wanted"]),
                    int(settings.get("radius_miles", 25)),
                    str(settings.get("country_indeed") or "AUTO"),
                    f"channel:{channel_id}",
                    allow_repeats=allow_repeats,
                    label=scheduler_labels.job_scrape_label(channel_id),
                )
                raw_count = len(items)
                items, _ = job_service.channel_prefilter(items, settings)

                # Already-sent links leave before the model sees them, not
                # after. A channel with a 24h window re-scrapes the same
                # postings every refresh until they age out, and every one of
                # them was re-embedded each time only to be dropped by the
                # link check below. The model now only ever sees what is new.
                seen = self.store.channel_job_seen.setdefault(channel_id, {})
                batch_seen_links = job_service.seen_link_keys(seen)

                def _unseen(item: dict[str, Any]) -> bool:
                    key = job_service.item_link_key(item)
                    return bool(key) and key not in batch_seen_links

                items = [item for item in items if _unseen(item)]

                # SentenceTransformer inference is CPU-bound and, on first call, loads
                # a model from disk -- run off the event loop so it can't freeze Discord
                # gateway/interaction handling (this previously ran inline in the
                # coroutine and stalled the whole bot for tens of seconds per scrape).
                # One model call for the whole batch; see semantic_filter_items.
                items = await self._tracked_to_thread(
                    _describe_then_judge, channel_id, items, settings,
                    label=scheduler_labels.semantic_filter_label(channel_id),
                )
                filtered_count = len(items)
                fresh: list[dict[str, Any]] = []
                for item in reversed(items):
                    canonical_link = job_service.item_link_key(item)
                    if not canonical_link or canonical_link in batch_seen_links:
                        continue
                    batch_seen_links.add(canonical_link)
                    item["link"] = canonical_link
                    fresh.append(item)

                sent_count = 0
                sent_items: list[dict[str, Any]] = []
                self._enter_send_cycle()
                try:
                    for item in fresh:
                        formatted_msg = self.format_job_watcher_message(item)
                        dedup_key, cross_key = self.job_dedup_keys(item, formatted_msg, allow_repeats=allow_repeats)
                        sent = await self.send_watcher_message(
                            channel_id,
                            formatted_msg,
                            check_duplicate=True,
                            dedup_key=dedup_key,
                            cross_platform_key=cross_key,
                            on_sent=self._on_job_posted(channel_id, item),
                        )
                        if sent:
                            sent_count += 1
                            seen[str(item.get("link") or "").strip()] = None
                            sent_items.append(item)
                    cap = job_service.DEDUP_SEEN_LINKS_CAP
                    if len(seen) > cap:
                        # Oldest first: the links least likely to come back.
                        for link in list(itertools.islice(seen, len(seen) - cap)):
                            del seen[link]
                finally:
                    # Once per cycle, not once per sent job: a save rewrites the
                    # whole state file (over 1 MB) on the event loop. A crash
                    # mid-cycle still has the channel history check that
                    # send_watcher_message runs before every post.
                    if sent_count:
                        self.store.save()
                    self._exit_send_cycle()

                for item in fresh:  # the gate's working state, never archived
                    item.pop(job_service.SEMANTIC_VECTOR_KEY, None)
                if sent_items:
                    await self._archive_sent_jobs(channel_id, sent_items)

                self.health.record_scrape_success(
                    channel_id, _scrape_start, raw_count, filtered_count, sent_count
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"Job watcher error for channel {channel_id}: {exc}")
                self.health.record_scrape_error(channel_id, _scrape_start, str(exc))

            await asyncio.sleep(max(60, int(settings.get("refresh_seconds", 300))))

    async def _run_reddit_watcher(self, channel_id: int) -> None:
        settings = self.store.get_reddit_settings(channel_id)
        subreddits = [str(s).strip() for s in settings.get("subreddits", ["wallpapers"]) if str(s).strip()]
        if not subreddits:
            subreddits = ["wallpapers"]
        flair_tags = [part.strip() for part in str(settings["flair_tags"]).split(",") if part.strip()]

        async def post_reddit_item(item: dict[str, Any]) -> bool:
            gallery_links = [
                str(url).strip()
                for url in item.get("gallery_links", [])
                if str(url).strip().startswith("http")
            ]
            print(f"[watcher][diag] post_reddit_item ch={channel_id} id={item.get('id')} link={str(item.get('link',''))[:80]} gallery={len(gallery_links)}")
            if len(gallery_links) > 1:
                return await self.send_reddit_gallery_message(channel_id, item)
            stable_key = f"{str(item.get('title') or '')}\n{str(item.get('permalink') or '')}".strip()
            return await self.send_watcher_message(
                channel_id,
                self.format_reddit_watcher_message(item),
                watcher_type="reddit",
                dedup_key=stable_key,
            )

        async def poll_one(subreddit: str) -> None:
            # Use the legacy single-subreddit filename when only one is configured
            # to preserve existing dedup state across upgrades.
            if len(subreddits) == 1:
                state_file = self.config.base_dir / f".reddit_seen_{channel_id}.json"
            else:
                state_file = self.config.base_dir / f".reddit_seen_{channel_id}_{subreddit}.json"
            await reddit_service.poll_subreddit_media(
                subreddit=subreddit,
                post_callback=post_reddit_item,
                sort=str(settings["sort"]),
                time_filter=str(settings["time_filter"]),
                flair_tags=flair_tags,
                include_nsfw=bool(settings["include_nsfw"]),
                include_spoiler=bool(settings["include_spoiler"]),
                media_mode=str(settings["media_mode"]),
                limit=int(settings["limit"]),
                interval_seconds=max(60, int(settings.get("refresh_seconds", 300))),
                state_file=state_file,
                scheduler=self.scheduler,
            )

        if len(subreddits) == 1:
            await poll_one(subreddits[0])
        else:
            await asyncio.gather(*[poll_one(sub) for sub in subreddits])

    def _priority_countries(self) -> list[str]:
        """The countries the enabled channels actually want, for scrape ordering.

        The ATS loop is process-wide and channel-agnostic, so there is no single
        channel to ask -- the union of what every enabled channel wants is the
        honest answer, and it keeps a second channel scoped elsewhere from being
        starved by the first.

        Derived from the settings that already exist rather than a new one:
        `location` names the target region directly.
        """
        from services.jba import geo_priority

        wanted: list[str] = []
        for settings in self.store.channel_job_settings.values():
            if not settings.get("enabled"):
                continue
            code = geo_priority.country_of(str(settings.get("location") or ""))
            if code and code not in wanted:
                wanted.append(code)
        return wanted

    def _ordered_slugs(self, platform: str) -> list[str] | None:
        """This platform's fleet, boards likely to yield a wanted country first.

        Ordering only: every slug in the fleet is returned, so the scrape submits
        exactly the work it would have anyway and makes no extra request. It
        matters when a cycle is cut off at the budget, because the tail is
        cancelled and file order decides who was in it. Measured across the
        fleet, CA-yielding boards inside the first 250 per platform go from 43
        to 1,031; for US, 400 to 1,843.

        Two orderings compose here. Boards known to post in a wanted country go
        to the front, and everything behind them is rotated to resume where the
        last cycle stopped, so the companies a cut-off cycle cancels are not the
        same ones every time. With no archive and no enabled channel the first
        does nothing and the second still applies -- a fleet nobody has an
        opinion about is exactly the case where always asking it in file order
        costs the most.

        None means "no opinion at all", and `scrape_ats_platform` then loads the
        fleet itself exactly as before. Only an empty fleet or a failure gets
        there.
        """
        try:
            from services import ats_service
            from services.jba import geo_priority

            fleet = list(ats_service.load_company_lists().get(platform) or [])
            if not fleet:
                return None
            preferred: set[str] = set()
            for country in self._priority_countries():
                preferred |= geo_priority.slugs_for(country)
            head, tail = geo_priority.partition(fleet, preferred)
            # Rotate the whole tail before slicing it: the rotation records
            # how far the last cycle got and resumes there, so the slice this
            # cycle asks is the one after the slice the last cycle finished.
            # The head rotates only when a cycle was cut off inside it.
            tail = self._rotate_tail(platform, tail, len(head))
            head = self._rotate_head(platform, head)
            fan = self._ats_last_fanout(platform)
            cap = self._fanout_cap(platform, len(fleet), len(head))
            ordered = head + tail[: max(0, cap - len(head))]
            print(
                f"[ats-scrape] {platform}: asking {len(ordered):,} of {len(fleet):,} boards "
                f"({len(head):,} preferred, {len(ordered) - len(head):,} on rotation; "
                f"last cycle reached {fan['completed']:,}/{fan['submitted']:,})"
            )
            return ordered
        except Exception as exc:
            # Ordering is an optimisation; losing it must not cost the scrape.
            print(f"[ats-scrape] {platform}: could not order the fleet ({exc})")
            return None

    def _ats_rotation_state_path(self) -> Path:
        base = getattr(getattr(self, "config", None), "base_dir", None)
        return Path(base or ".") / _ATS_ROTATION_STATE

    def _ats_runs_state_path(self) -> Path:
        base = getattr(getattr(self, "config", None), "base_dir", None)
        return Path(base or ".") / _ATS_RUNS_STATE

    def _fanout_cap(self, platform: str, fleet_size: int, head_size: int) -> int:
        """ats_fanout_cap for this platform, from what its last fan-out reached.

        The floor is what the pool this platform will actually run at can
        drain inside the fan-out budget with every fetch stalled -- asked of
        the scraper itself (fanout_workers) so the width assumed here is the
        width used there.
        """
        from services import ats_service

        workers = ats_service.fanout_workers(platform, fleet_size)
        budget = self._ats_fanout_budget_seconds()
        floor = ats_service.fanout_capacity(budget, workers)
        fan = self._ats_last_fanout(platform)
        return ats_fanout_cap(
            fleet_size, head_size, floor, fan["submitted"], fan["completed"],
            min_tail=workers,
        )

    def _rotate_head(self, platform: str, head: list[str]) -> list[str]:
        """`head`, resumed past the point a cut-off cycle reached inside it.

        The head is asked first because it yields, and while it fits the
        budget its order is immaterial and it is left alone. When it does not
        fit -- icims, whose boards cost a sitemap and a page per posting,
        completed 103 of a 150-board head -- the same 103 would be asked every
        cycle and the other 47 never, which is the failure _rotate_tail exists
        to prevent, one level up. So a cycle that stopped inside the head
        moves the head's own cursor by what it completed, using the same
        digest-order rotation, kept under its own key in the same state.
        """
        from services import ats_traversal

        if not head:
            return []
        fan = self._ats_last_fanout(platform)
        path = self._ats_rotation_state_path()
        with _ATS_ROTATION_LOCK:
            state = ats_traversal.load_state(path)
            entry = state.setdefault("platforms", {}).setdefault(platform, {})
            previous = ats_traversal.rotate(head, entry.get("head_digest"))
            if fan["submitted"] <= 0 or fan["completed"] >= len(head):
                # Nothing recorded, or the whole head was reached: stable.
                return previous
            if _fanout_applied(entry, "head_stamp", fan):
                return previous
            cursor = ats_traversal.cursor_after(previous, fan["completed"])
            if cursor is None:
                return previous
            if "stamp" in fan:
                entry["head_stamp"] = fan["stamp"]
            entry["head_digest"] = cursor
            entry["head_updated_at"] = datetime.now(timezone.utc).timestamp()
            ats_traversal.save_state(path, state)
            return ats_traversal.rotate(head, cursor)

    def _rotate_tail(self, platform: str, tail: list[str], head_size: int) -> list[str]:
        """`tail`, resumed from the point the previous cycle actually reached.

        The head is the geo-preferred group and does not move: it is at the
        front precisely because it should be asked first on every cycle. What
        follows it is what a cut-off cycle cancels, and in fleet-file order that
        is the same companies every cycle, indefinitely. Rotating the tail by
        how far the last cycle got means the cancelled remainder moves instead,
        so a platform that reaches 43% of its fleet each pass still offers the
        whole fleet a turn rather than asking the same 43% forever.

        Nothing is dropped -- the result is a permutation of `tail`, so the
        cycle submits exactly the work it would have submitted anyway.

        Two approximations, both deliberate. `completed` counts the whole
        fan-out, so the head size is subtracted to get how far into the tail the
        cycle reached; and workers finish roughly, not exactly, in submission
        order. Being a little off costs asking a handful of companies twice,
        which is what every cycle did before this.
        """
        from services import ats_traversal

        if not tail:
            return []
        path = self._ats_rotation_state_path()
        # Read before the lock: the fallback inside _ats_last_fanout reads the
        # same state file under the same (non-reentrant) lock.
        fan = self._ats_last_fanout(platform)
        with _ATS_ROTATION_LOCK:
            state = ats_traversal.load_state(path)
            entry = state.get("platforms", {}).get(platform) or {}
            # The rotation the previous cycle was handed, reconstructed so
            # "it reached N" can be turned back into "it stopped here".
            previous = ats_traversal.rotate(tail, entry.get("last_digest"))
            if _fanout_applied(entry, "tail_stamp", fan):
                # This record already moved the cursor; the cycle since then
                # ended without a new one. Moving again would skip companies.
                return previous
            reached = max(0, fan["completed"] - head_size)
            cursor = ats_traversal.cursor_after(previous, reached)
            if cursor is None:
                # No cycle has reported yet, or it reached nothing past the
                # head. Advancing on that would step over companies that were
                # never asked, which is the failure this exists to prevent.
                return previous
            progress = ats_traversal.record_progress(
                state, platform, cursor,
                wrapped=reached >= len(previous),
                now=datetime.now(timezone.utc).timestamp(),
            )
            if "stamp" in fan:
                progress["tail_stamp"] = fan["stamp"]
            ats_traversal.save_state(path, state)
            return ats_traversal.rotate(tail, cursor)

    @staticmethod
    def _ats_refusing() -> dict[str, int]:
        """Platforms whose refusal breaker opened, and the streak that did it.

        Read through a guarded lookup for the same reason `_ats_last_fanout`
        wraps `LAST_FANOUT`: the breaker is instrumentation that a given
        checkout of `ats_service` may not carry, and losing the report must
        never cost the scrape that produced it.

        Empty is the healthy answer and also the answer when the capability is
        absent -- indistinguishable here, and harmless, because both mean "no
        platform is being reported as refusing".
        """
        try:
            from services import ats_service

            # No getattr guard: the except below already covers a checkout
            # whose ats_service has no breaker, and a second guard for the
            # same case would be code no test could reach. Same shape as
            # `_ats_last_fanout`, which reads LAST_FANOUT the same way.
            return dict(ats_service.refusal_report())
        except Exception:
            return {}

    def _ats_last_fanout(self, platform: str) -> dict[str, int]:
        """Submitted/completed company counts from that platform's last fan-out.

        Zeroes when the scraper never got as far as fanning out (an unknown
        platform, or an empty company list). Zero submitted reads as "no cycle
        recorded" downstream rather than "reached nothing", which are different
        and were previously indistinguishable.

        This process's own record first; failing that, the one the previous
        process left in the rotation state. The counts size the next ask
        (ats_fanout_cap), and this bot is restarted daily by its supervisor
        and more often by hand -- a restart that forgot them re-asked icims
        the 600 boards the floor promised, after a cycle had just measured
        that 103 fit. The cursor already survived restarts for the same
        reason; the counts now travel with it.
        """
        try:
            from services import ats_service

            fan = ats_service.LAST_FANOUT.get(platform) or {}
            if int(fan.get("submitted", 0)) > 0:
                return _with_stamp(fan, {
                    "submitted": int(fan.get("submitted", 0)),
                    "completed": int(fan.get("completed", 0)),
                })
        except Exception:
            pass
        try:
            from services import ats_traversal

            with _ATS_ROTATION_LOCK:
                state = ats_traversal.load_state(self._ats_rotation_state_path())
            saved = (state.get("platforms", {}).get(platform) or {}).get("fanout") or {}
            return _with_stamp(saved, {
                "submitted": max(0, int(saved.get("submitted", 0))),
                "completed": max(0, int(saved.get("completed", 0))),
            })
        except Exception:
            return {"submitted": 0, "completed": 0}

    def _remember_fanout(self, platform: str, fan: dict[str, int]) -> None:
        """Write the fan-out's counts into the rotation state, for the next process.

        Only a fan-out that happened: zero submitted means the scrape never
        got that far, and recording it would overwrite a real measurement
        with "nothing known". Failures are swallowed for the same reason the
        rotation's are: remembering is an optimisation, and losing it costs
        one floor-sized cycle, not the scrape.
        """
        if int(fan.get("submitted", 0)) <= 0:
            return
        try:
            from services import ats_traversal

            path = self._ats_rotation_state_path()
            with _ATS_ROTATION_LOCK:
                state = ats_traversal.load_state(path)
                entry = state.setdefault("platforms", {}).setdefault(platform, {})
                entry["fanout"] = _with_stamp(fan, {
                    "submitted": int(fan["submitted"]),
                    "completed": int(fan.get("completed", 0)),
                    "at": datetime.now(timezone.utc).timestamp(),
                })
                ats_traversal.save_state(path, state)
        except Exception as exc:
            print(f"[ats-scrape] {platform}: could not record the fan-out ({exc})")

    @staticmethod
    def _is_new_utc_day(today: str, current_date: str | None) -> bool:
        """True when the UTC day rolled over on a loop that was already running.

        Split out of the loop so it can be tested at all: the branch it guards
        sits inside a `while True` that no test can drive, and asserting on the
        loop's source text cannot tell `if rolled_over` from `if False`.

        `current_date is None` is the loop's first pass, and `run.py` has just
        synced -- refreshing there would repeat that fetch seconds later for
        nothing.
        """
        return current_date is not None and today != current_date

    async def _refresh_company_lists(self) -> None:
        """Re-pull the published harvest and drop the cached fleet.

        Three things had to line up for a company discovered upstream to reach
        a scrape, and the last two were missing. The workflow republishes the
        harvest weekly; `run.py` runs the sync once, at boot; and
        `load_company_lists` caches for the life of the process. So a bot up
        for a fortnight scraped the fleet it started with and could not see a
        company found since, however many times the harvest was republished.
        `reload_company_lists` existed for this and nothing had ever called it.

        Daily rather than per-cycle: the harvest changes weekly at most, and a
        depth=1 fetch of an unchanged branch is nearly free, so this is cheap
        enough to be unconditional and rare enough not to matter if it is not.

        Failure is not an outage. The sync is additive over what is already on
        disk, so a refresh that cannot reach GitHub leaves the fleet exactly as
        it was -- which is the behaviour there was before this existed.
        """
        script = Path(self.config.base_dir) / "scripts" / "sync_ats_companies.py"
        if not script.exists():
            return
        try:
            def _sync() -> int:
                return subprocess.run(
                    [sys.executable, str(script)],
                    cwd=str(self.config.base_dir),
                    capture_output=True, text=True,
                    timeout=MAINTENANCE_CHILD_GRACE_S,
                    **platform_support.no_window_kwargs(),
                ).returncode

            rc = await self._tracked_to_thread(
                _sync, label=scheduler_labels.ATS_COMPANY_SYNC
            )
            if rc != 0:
                print(f"[ats-scrape] company list refresh exited {rc}; "
                      "keeping the lists already on disk")
            from services import ats_service
            before = sum(len(v) for v in ats_service.load_company_lists().values())
            ats_service.reload_company_lists()
            after = sum(len(v) for v in ats_service.load_company_lists().values())
            print(f"[ats-scrape] company lists refreshed: {before:,} -> {after:,} slugs")
        except Exception as exc:
            # An optimisation, like the ordering: losing it must not stop the
            # scrape that was about to run.
            print(f"[ats-scrape] could not refresh company lists ({exc})")

    async def _harvest_companies(self) -> None:
        """Sweep the archive index for company boards nobody has found yet.

        Discovery is the one stage of this pipeline that nothing ever started.
        The weekly cron in .github/workflows/ats-harvest.yml cannot fire:
        GitHub reads `schedule:` only from the default branch, and that
        workflow lives on a feature branch -- the same reason its own comment
        gives for why workflow_dispatch does not work there either. What has
        actually run a harvest is a push touching one of three paths, or a
        person. So the stage the fleet exists to feed ran by hand, which is
        the failure this repo keeps finding: a step that works perfectly and
        runs only when someone remembers it. data/ats_discovery_state.json is
        the fossil of the last one -- written once, referenced by nothing.

        Cheap on the days there is nothing to do, which is nearly all of them.
        --only-new-crawls compares the newest crawl id against what this
        directory has already been swept for and sweeps nothing when they
        match. Common Crawl publishes roughly monthly, so that is the answer
        on twenty-nine mornings out of thirty. Measured from this host: 24s to
        resolve the crawl and stop, against 139s to sweep all eighteen
        platforms -- and the 24s is almost entirely one doomed request to the
        query service, which this repo already records as unreachable from
        here, before the bulk host answers the same question in 1.6s.

        Bounded, and the bound is safe only because the harvester resumes: a
        run the budget cuts short records nothing as swept, so tomorrow starts
        the same crawl and reaches further into the fleet. Without that, a
        budget would quietly convert "slow" into "permanently unharvested".

        ccbulk only. Wayback is an order of magnitude slower, and the one
        platform that needs it -- Lever, which blocks CCBot -- is better
        served by a CI run with hours to spend than by a rollover with
        fifteen minutes.

        Ahead of validation, for the reason validation gives for sitting after
        the sync: a board discovered this morning should be probed before it
        costs a scrape cycle's worth of requests.
        """
        script = Path(self.config.base_dir) / "scripts" / "harvest_ats.py"
        if not script.exists():
            return
        try:
            def _harvest() -> tuple[int, str]:
                proc = subprocess.run(
                    [sys.executable, str(script),
                     "--crawls", "1",
                     "--index", "ccbulk",
                     "--only-new-crawls",
                     "--total-budget-seconds", str(ATS_HARVEST_BUDGET_S)],
                    cwd=str(self.config.base_dir),
                    **platform_support.no_window_kwargs(),
                    capture_output=True, text=True,
                    timeout=ATS_HARVEST_BUDGET_S + MAINTENANCE_CHILD_GRACE_S,
                )
                return proc.returncode, (proc.stdout or "").strip()

            rc, out = await self._tracked_to_thread(
                _harvest, label=scheduler_labels.ATS_COMPANY_HARVEST
            )
            tail = out.splitlines()[-1] if out else ""
            if rc == 0:
                print("[ats-scrape] company harvest ran"
                      + (f": {tail}" if tail else ""))
            else:
                # Includes the harvester's "every platform yielded nothing"
                # exit, which means the index or the queries broke rather than
                # that there are no companies. Either way the fleet still has
                # everything it had yesterday; a harvest is only ever additive.
                print(f"[ats-scrape] company harvest exited {rc}; keeping the "
                      "fleet as it is")
        except Exception as exc:
            # Discovery is what tomorrow's scrape is made of, not today's.
            # Losing it must not cost the scrape that is about to run.
            print(f"[ats-scrape] could not harvest companies ({exc})")

    async def _validate_company_slugs(self) -> None:
        """Ask the boards themselves which ones still exist.

        Harvesting is optimistic -- an archived URL proves a board existed when
        it was crawled -- so measured live rates for fresh slugs run from 87%
        down to 11%, and every miss costs a request per cycle forever until
        something marks it dead. `scripts/validate_ats_slugs.py` closes that
        loop, writing dead marks the scraper already reads and a confirmed-live
        store the monitor samples from.

        It had never been run by anything. Every file under `data/ats_checked`
        exists because someone typed the command, which is why the two platforms
        added most recently had no confirmed-live file at all and could not be
        monitored -- a store maintained by hand is a store that stops being
        maintained. Passing no `--platform` is deliberate for the same reason:
        the next platform added gets validated because it exists, not because
        someone remembered it.

        Bounded, not exhaustive. `--total-budget-seconds` shares the wall clock
        between the platforms still to go, and the validator's own TTL means a
        platform whose slugs were checked recently reports "nothing to probe"
        in milliseconds and leaves its share to one that needs it. So a daily
        run converges on the whole fleet instead of re-asking the same boards.

        Daily, after the company sync, so slugs discovered upstream this morning
        are probed before they cost a cycle's worth of requests. It delays the
        day's first scrape by at most the budget, which buys that scrape a fleet
        with this morning's dead boards already suppressed.
        """
        script = Path(self.config.base_dir) / "scripts" / "validate_ats_slugs.py"
        if not script.exists():
            return
        try:
            def _validate() -> tuple[int, str]:
                proc = subprocess.run(
                    [sys.executable, str(script),
                     "--total-budget-seconds", str(ATS_VALIDATION_BUDGET_S)],
                    cwd=str(self.config.base_dir),
                    capture_output=True, text=True,
                    timeout=ATS_VALIDATION_BUDGET_S + MAINTENANCE_CHILD_GRACE_S,
                    **platform_support.no_window_kwargs(),
                )
                return proc.returncode, (proc.stdout or "").strip()

            rc, out = await self._tracked_to_thread(
                _validate, label=scheduler_labels.ATS_SLUG_VALIDATION
            )
            tail = out.splitlines()[-1] if out else ""
            if rc == 0:
                print("[ats-scrape] slug validation ran"
                      + (f": {tail}" if tail else ""))
            else:
                print(f"[ats-scrape] slug validation exited {rc}; keeping the "
                      "dead and confirmed-live stores as they are")
        except Exception as exc:
            # Suppression is an optimisation over asking a dead board again;
            # losing it must not cost the scrape that was about to run.
            print(f"[ats-scrape] could not validate company slugs ({exc})")

    async def _check_platform_yield(self) -> None:
        """Ask whether every platform that has boards is producing any jobs.

        A scraper returning [] is indistinguishable from a platform whose
        companies happen to have nothing open, so this failure is silent by
        construction. It was found by reading the archive by source: bamboohr
        and paylocity contributed nothing across a full week against 13,755 and
        9,325 confirmed-live companies -- one switched off by a config flag,
        the other harvested and probed with no scraper behind it at all.

        scripts/check_platform_yield.py was written for exactly that and, like
        the validator before it, nothing ever ran it. The per-cycle silence in
        `.health` is not a substitute: that counter lives in the process and
        resets on every restart, while this reads a week of committed archive
        and so survives one.

        Reported rather than enforced. A platform going quiet is a fact about
        the fleet, not a reason to stop a scrape that is about to run, and the
        script's own exit code says the same thing to whoever runs it by hand.
        """
        script = Path(self.config.base_dir) / "scripts" / "check_platform_yield.py"
        if not script.exists():
            return
        try:
            def _check() -> tuple[int, str]:
                proc = subprocess.run(
                    [sys.executable, str(script), "--days", "7"],
                    cwd=str(self.config.base_dir),
                    capture_output=True, text=True,
                    timeout=MAINTENANCE_CHILD_GRACE_S,
                    **platform_support.no_window_kwargs(),
                )
                return proc.returncode, (proc.stdout or "").strip()

            rc, out = await self._tracked_to_thread(
                _check, label=scheduler_labels.ATS_YIELD_CHECK
            )
            # rc 1 means at least one platform is silent, which is the whole
            # point of running this -- print the verdict lines, not the table.
            verdicts = [line for line in out.splitlines()
                        if line.startswith(("Silent:", "Thin ", "Unvalidated:"))]
            if verdicts:
                for line in verdicts:
                    print(f"[ats-scrape] yield: {line}")
            elif rc == 0:
                print("[ats-scrape] yield: every platform with coverage "
                      "contributed jobs this week")
        except Exception as exc:
            print(f"[ats-scrape] could not check platform yield ({exc})")

    async def _refresh_geo_index(self) -> None:
        """Rebuild the country index that decides which boards go first.

        `_ordered_slugs` asks `geo_priority.slugs_for` which boards are known to
        post in a wanted country, and that reads a cache only
        `geo_priority.refresh` ever writes -- which nothing called. So the
        ordering ran against whatever snapshot happened to be on disk: on this
        machine one built by hand months after the archives it described, and
        on a fresh checkout none at all, where `slugs_for` returns an empty set
        and the prioritisation quietly does nothing while still looking wired.

        It has to recur rather than be built once, because the thing it indexes
        is the archive, and every scrape cycle adds to that. A one-time build is
        a cache that is already wrong tomorrow.

        Daily, next to the company-list refresh, and cheap when nothing changed:
        refresh compares each source's size and mtime first and returns the
        cached counts without reopening a single zip. On a thread because the
        rebuild that does happen reads all of them.
        """
        try:
            from services.jba import geo_priority

            counts = await self._tracked_to_thread(
                geo_priority.refresh, label=scheduler_labels.GEO_INDEX_REFRESH
            )
            top = ", ".join(
                f"{code} {n:,}"
                for code, n in sorted(counts.items(), key=lambda kv: -kv[1])[:4]
            )
            print(f"[ats-scrape] geo index refreshed: {len(counts)} countries"
                  + (f" ({top})" if top else ""))
        except Exception as exc:
            # Ordering is an optimisation; losing it must not cost the scrape.
            print(f"[ats-scrape] could not refresh the geo index ({exc})")

    async def _run_ats_scrape_loop(self) -> None:
        ATS_PLATFORMS, BAMBOOHR = _ATS_PLATFORMS, _BAMBOOHR
        from services.jba.db_release import publish_daily as publish_db_release_daily
        from services.jba.merge_data import commit_archives_daily

        ATS_SCRAPES_PER_DAY = ats_run_log.KEEP
        ATS_SCRAPE_INTERVAL = 86400 // ATS_SCRAPES_PER_DAY  # 6 hours
        # Read from disk, not started at zero: a restart used to forget the
        # day's cycles and run up to four more, the first one immediately.
        runs_path = self._ats_runs_state_path()
        runs = ats_run_log.load(runs_path)
        scrapes_today: int = 0
        current_date: str | None = None
        last_scrape_ts: float = runs[-1] if runs else 0.0
        self.health.set_ats_task_alive(True)

        while True:
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if today != current_date:
                rolled_over = self._is_new_utc_day(today, current_date)
                current_date = today
                scrapes_today = ats_run_log.count_on_day(runs, today)
                self.health.restore_ats_runs(scrapes_today, last_scrape_ts, ATS_SCRAPES_PER_DAY)
                if rolled_over:
                    await self._refresh_company_lists()
                    # Second, because the sync only collects what other people
                    # found. This is the only step that discovers a company
                    # nobody has seen, and until it ran here it ran nowhere.
                    await self._harvest_companies()
                    # After both, not before: a slug discovered upstream or
                    # harvested here today should be probed before it costs a
                    # cycle, and a company discovered today should be orderable
                    # today.
                    await self._validate_company_slugs()
                    await self._refresh_geo_index()
                    # Last: it reads what the three above just wrote, and it is
                    # the only one of the four that changes nothing.
                    await self._check_platform_yield()

            now_ts = datetime.now(timezone.utc).timestamp()
            wait = ATS_SCRAPE_INTERVAL - (now_ts - last_scrape_ts)
            if scrapes_today > 0 and wait > 0:
                await asyncio.sleep(min(wait, 3600.0))
                continue
            if scrapes_today >= ATS_SCRAPES_PER_DAY:
                await asyncio.sleep(3600)
                continue

            active_settings = [
                s for s in self.store.channel_job_settings.values()
                if s.get("enabled")
            ]
            if not active_settings:
                await asyncio.sleep(3600)
                continue

            platforms = tuple(
                p for p in ATS_PLATFORMS
                if p != BAMBOOHR or self.config.ats_bamboohr_enabled
            )

            health_tracker = self.health
            # Declare the full roster every cycle, so `.health` lists every
            # platform that exists rather than only those that have reported --
            # and names the ones switched off instead of omitting them.
            health_tracker.set_ats_roster(
                ATS_PLATFORMS,
                disabled=[p for p in ATS_PLATFORMS if p not in platforms],
            )

            def _scrape_one(platform: str) -> int:
                # The count, not the rows. _scrape_one_platform has already
                # written them to the archive, and the cycle only ever counted
                # them -- but returned, each platform's list stayed pinned by
                # its finished task until the slowest platform ended the
                # gather. Measured in the live bot: 347,855 rows carrying 1.6
                # billion characters of descriptions (workday alone 104k), the
                # bulk of its 7GB, held for no reader.
                return self._scrape_one_platform(platform)

            self._ats_cycle_platform_count = len(platforms)
            cycle_started_ts = datetime.now(timezone.utc).timestamp()
            try:
                async def _scrape_one_bounded(platform: str) -> int:
                    try:
                        # The same shrink the cycle bound is derived from. Taking
                        # the configured value here instead would let a platform
                        # hold a slot for longer than the cycle can afford, which
                        # is how the last waves got cancelled unnoticed.
                        timeout = ats_effective_platform_timeout(
                            len(platforms),
                            dynamic_ats_platform_slots(self.scheduler),
                            getattr(
                                self.config,
                                "ats_platform_timeout_seconds",
                                ATS_PLATFORM_TIMEOUT_S,
                            ),
                        )
                        drain_margin = min(
                            float(getattr(
                                self.config,
                                "ats_platform_drain_margin_seconds",
                                ATS_PLATFORM_DRAIN_MARGIN_S,
                            )),
                            float(timeout) * 0.25,
                        )
                        # Add drain margin headroom to the outer watchdog so that scheduler queue
                        # latency, worker thread shutdown, dedup against the archive index, and
                        # database logging (log_jobs) cannot falsely cause asyncio.wait_for to kill
                        # the platform and drop its scraped listings when the inner fanout respected its bound.
                        return await asyncio.wait_for(
                            self._tracked_to_thread(
                                _scrape_one, platform, label=scheduler_labels.ats_scrape_label(platform)
                            ),
                            timeout=timeout + drain_margin,
                        )
                    except Exception as exc:
                        fan = self._ats_last_fanout(platform)
                        print(
                            f"[ats-scrape] {platform} timed out or errored: "
                            f"{exception_text(exc)} ({fanout_reached(fan)})"
                        )
                        # If the platform already completed and recorded its results,
                        # do not falsely overwrite them with an error.
                        ph = health_tracker._ats.per_platform.get(platform)
                        if not (ph and ph.last_job_count > 0 and not ph.last_was_error):
                            health_tracker.record_ats_platform_result(
                                platform, 0, error=exception_text(exc),
                                submitted=fan["submitted"], completed=fan["completed"],
                            )
                        return 0

                # Each platform is its own scheduler submission (BACKGROUND tier,
                # labeled per-platform) rather than a nested ThreadPoolExecutor --
                # a nested pool's threads would do real concurrent CPU work fully
                # invisible to (and uncounted by) the scheduler's own worker
                # accounting, undermining the priority arbitration interactive
                # commands rely on during this up-to-30-minute cycle. This also
                # gives each platform its own measured cost instead of one
                # blended "ats_scrape" bucket.
                per_platform_counts = await self._gather_ats_platforms(
                    platforms, _scrape_one_bounded
                )
                # After the gather, not before: each platform resets its own
                # breaker as its fan-out starts, so only once every platform
                # has finished does this describe the cycle that just ran.
                health_tracker.set_ats_refusing(self._ats_refusing())
                scraped_total = sum(per_platform_counts)

                if scraped_total:
                    print(f"[ats-scrape] Logged {scraped_total} jobs across {len(platforms)} platforms")
                scrapes_today += 1
                last_scrape_ts = datetime.now(timezone.utc).timestamp()
                runs = ats_run_log.record(runs_path, last_scrape_ts)
                self.health.record_ats_scrape_complete(scraped_total, scrapes_today, ATS_SCRAPES_PER_DAY)
                print(f"[ats-scrape] Scrape {scrapes_today}/{ATS_SCRAPES_PER_DAY} complete for {today}")

                # Publish whatever archive zips have landed since yesterday.
                # Self-limiting to once a UTC day, and a no-op on the days when
                # no weekly rollover or monthly consolidation produced a zip.
                # Off unless JBA_ARCHIVE_GIT_COMMIT is set; push additionally
                # needs JBA_ARCHIVE_GIT_PUSH. git shells out and can block on a
                # network push, so it goes to a thread rather than the loop.
                await self._tracked_to_thread(
                    commit_archives_daily, label=scheduler_labels.ATS_SCRAPE
                )

                # And a dated GitHub release of jobs.db itself, which holds the
                # current archive week and is otherwise only on this host. Once
                # a UTC day; off unless JBA_DB_RELEASE is set.
                await self._tracked_to_thread(
                    publish_db_release_daily, label=scheduler_labels.ATS_SCRAPE
                )

                # Pick up republished GeoNames data. Checked every scrape
                # cycle rather than daily because the check itself is a few
                # hundred bytes of manifest -- the 12MB archive is only
                # fetched when a checksum actually moves, which the publishing
                # workflow does about weekly. Subprocess rather than an import
                # because the sync lives in scripts/, which is not on the
                # package path, and a geo.db rebuild in-process would hold the
                # GIL for several seconds.
                await self._tracked_to_thread(
                    _sync_geonames, label=scheduler_labels.GEONAMES_SYNC
                )
            except Exception as exc:
                # An errored cycle still ran: its platforms' threads are alive
                # and cannot be cancelled. Retrying at once, which is what
                # leaving the pacing state untouched did, re-queued every
                # platform behind the last cycle's survivors -- eighteen aged
                # tasks behind ten busy workers, and each one "timed out
                # (0/0 companies reached)" before it started. A cycle that
                # errored after it had already counted itself is not counted
                # twice.
                if last_scrape_ts < cycle_started_ts:
                    scrapes_today += 1
                    last_scrape_ts = datetime.now(timezone.utc).timestamp()
                    runs = ats_run_log.record(runs_path, last_scrape_ts)
                # Told to health as well, so `.health` shows a cycle that
                # errored instead of a day that quietly has fewer scrapes.
                self.health.record_ats_cycle_error(
                    exception_text(exc), scrapes_today, ATS_SCRAPES_PER_DAY
                )
                print(f"[ats-scrape] Scrape cycle error: {exception_text(exc)}")

    # Platform count for the cycle in progress; the fan-out and timeout
    # shrink are both derived from it. Zero means "assume the full roster".
    _ats_cycle_platform_count: int = 0

    def _ats_fanout_budget_seconds(self) -> int:
        """Fan-out budget matched to the turn a platform will actually get.

        Both callers used the configured budget directly, which is only right
        on a host wide enough to afford the configured per-platform timeout.
        Where the wave count forces that timeout down, a fan-out still sized
        to the configured value overshoots its own deadline every cycle.
        """
        count = self._ats_cycle_platform_count or len(_ATS_PLATFORMS)
        # Early startup and the fleet-ordering path can both reach here before
        # the scheduler is attached; fall back to the static split rather than
        # failing the scrape over a budget lookup.
        scheduler = getattr(self, "scheduler", None)
        slots = (
            dynamic_ats_platform_slots(scheduler)
            if scheduler is not None
            else ats_platform_slots(max(2, min(32, round(capacity.cpu_limit()))))
        )
        effective = ats_effective_platform_timeout(
            count,
            slots,
            getattr(self.config, "ats_platform_timeout_seconds", ATS_PLATFORM_TIMEOUT_S),
        )
        margin = getattr(
            self.config, "ats_platform_drain_margin_seconds", ATS_PLATFORM_DRAIN_MARGIN_S
        )
        return max(60, int(effective) - int(margin))

    def _scrape_one_platform(self, platform: str) -> int:
        """Scrape one platform, write its postings, and return how many it scraped.

        A method rather than a closure in the cycle loop so that the arguments
        it passes are reachable by a test. They were not, and a mutant that
        simply dropped max_seconds -- reverting the whole fan-out bound --
        survived the suite untouched.

        Postings are written in chunks as the fan-out produces them (on_rows)
        rather than all at the end: holding every company's rows until the
        last one answered kept 215k postings in memory across the platforms
        running at once.
        """
        from services.jba.merge_data import log_jobs

        written = {"scraped": 0, "new": 0, "failed": False}

        def _log(rows: list[dict[str, Any]]) -> None:
            written["scraped"] += len(rows)
            try:
                written["new"] += log_jobs(rows)
            except Exception as log_exc:
                print(f"[ats-scrape] {platform}: error logging jobs to DB ({log_exc})")
                # Later chunks are still written; only the validator commit
                # below is withheld. See the comment there.
                written["failed"] = True

        try:
            leftover = _scrape_ats_platform(
                platform=platform,
                keywords="",
                location="",
                results_wanted=0,
                # First caller of a parameter that has existed unused since it
                # was written. Passing the fleet in the order we want it asked
                # is the whole feature; the contents are identical to what the
                # default would have loaded.
                company_slugs=self._ordered_slugs(platform),
                # Partial coverage is the design, not a failure: _rotate_tail
                # resumes the next cycle where this one stopped, so a platform
                # that reaches 43% a pass still offers its whole fleet a turn.
                # That only works if the cycle actually stops when it should,
                # and without this it did not -- the fan-out's own budget ran
                # to hours while its caller allowed ten minutes.
                max_seconds=self._ats_fanout_budget_seconds(),
                on_rows=_log,
            )
            if leftover:
                # A scrape that returned its rows instead of streaming them.
                _log(leftover)
                del leftover
            from services import ats_etags

            scraped, new_count = written["scraped"], written["new"]
            if written["failed"]:
                # Some chunk's archive write failed, so part of what this
                # fan-out fetched is not stored. Simply not committing is the
                # discard: the buffer lives only in memory until
                # ats_etags.reset clears it at the start of the next fan-out,
                # which then asks for those boards in full -- the only way the
                # rows lost here come back.
                pass
            else:
                # AFTER the write, never before it. A cached validator makes the
                # next cycle skip that board outright, so caching one for a fetch
                # whose rows never reached the archive would lose those postings
                # until the board next changed -- months, on a slow board.
                # Whatever the fan-out buffered is discarded unless this line is
                # reached. See services.ats_etags for the full argument.
                ats_etags.commit(platform)
            unchanged = ats_etags.unchanged_count(platform)
            fan = self._ats_last_fanout(platform)
            self._remember_fanout(platform, fan)
            if scraped or unchanged:
                skipped = f", {unchanged:,} unchanged (304)" if unchanged else ""
                print(
                    f"[ats-scrape] {platform}: {scraped:,} scraped, "
                    f"{new_count:,} new to DB{skipped}, "
                    f"{fan['completed']:,}/{fan['submitted']:,} companies reached"
                )
            self.health.record_ats_platform_result(
                platform, scraped, new_count=new_count,
                submitted=fan["submitted"], completed=fan["completed"],
            )
            return scraped
        except Exception as exc:
            # Coverage is recorded on the error path too: a cycle that raised
            # after reaching 9,000 of 10,000 companies is a different failure
            # from one that reached 12.
            fan = self._ats_last_fanout(platform)
            self._remember_fanout(platform, fan)
            print(f"[ats-scrape] {platform} error: {exception_text(exc)}")
            # Chunks written before the error are in the archive; count them.
            self.health.record_ats_platform_result(
                platform, written["scraped"], new_count=written["new"],
                error=exception_text(exc),
                submitted=fan["submitted"], completed=fan["completed"],
            )
            return written["scraped"]

    async def _gather_ats_platforms(
        self,
        platforms: Sequence[str],
        scrape_one: Callable[[str], Awaitable[_T]],
    ) -> list[_T]:
        """Run every platform, with worker slots dynamically recalculated from scheduler demand.

        Bounded dynamically rather than one static split: when the bot has no other competing
        watchers or queued tasks, ATS expands to take advantage of available workers. When other
        tasks enter the scheduler, ATS throttles down to its floor to share the pool politely.
        """
        active_ats = 0
        cond = asyncio.Condition()

        async def _gated(platform: str) -> _T:
            nonlocal active_ats
            async with cond:
                while True:
                    allowed = dynamic_ats_platform_slots(self.scheduler)
                    if active_ats < allowed:
                        active_ats += 1
                        break
                    try:
                        await asyncio.wait_for(cond.wait(), timeout=10.0)
                    except asyncio.TimeoutError:
                        pass
            try:
                return await scrape_one(platform)
            finally:
                async with cond:
                    active_ats = max(0, active_ats - 1)
                    cond.notify_all()

        current_slots = dynamic_ats_platform_slots(self.scheduler)
        timeout_bound = getattr(
            self.config, "ats_platform_timeout_seconds", ATS_PLATFORM_TIMEOUT_S
        )
        return await asyncio.wait_for(
            asyncio.gather(*[_gated(p) for p in platforms]),
            timeout=ats_cycle_timeout(len(platforms), current_slots, timeout_bound),
        )

    def _ensure_ats_scrape_loop(self) -> None:
        if self._ats_scrape_task is not None and not self._ats_scrape_task.done():
            return
        self._ats_scrape_task = asyncio.create_task(self._run_ats_scrape_loop())
        print("[ats-scrape] Background ATS scrape loop started")

    async def _run_watchdog(self, interval_seconds: int = 30) -> None:
        """Periodically detect watchers/loops that are enabled in store but whose
        task died (e.g. an exception escaping a loop's own try/except, such as a
        corrupt settings read outside the guarded block) and restart them. Without
        this, a single unexpected failure would silently kill that watcher until
        the whole bot process restarts. It also appends a memory sample every
        few minutes, for the run-long trend in memory_soak."""
        last_memory_sample = 0.0
        while True:
            await asyncio.sleep(interval_seconds)
            try:
                # Settings changed outside the bot (the MCP server writes the
                # same state file) take effect here: a newly enabled watcher is
                # started below, a disabled one stops on its next iteration.
                if self.store.refresh_if_changed():
                    print("[watchdog] Picked up an outside edit to the runtime state.")
                for channel_id, settings in list(self.store.channel_job_settings.items()):
                    if not settings.get("enabled"):
                        continue
                    task = self.channel_job_tasks.get(channel_id)
                    if task is None or task.done():
                        print(f"[watchdog] Job watcher for channel {channel_id} is dead but enabled; restarting.")
                        self.health.record_watchdog_restart(f"job watcher (channel {channel_id})")
                        self.start_job_watcher(channel_id)

                for channel_id, settings in list(self.store.channel_reddit_settings.items()):
                    if not settings.get("enabled"):
                        continue
                    task = self.channel_reddit_tasks.get(channel_id)
                    if task is None or task.done():
                        print(f"[watchdog] Reddit watcher for channel {channel_id} is dead but enabled; restarting.")
                        self.health.record_watchdog_restart(f"reddit watcher (channel {channel_id})")
                        self.start_reddit_watcher(channel_id)

                any_job_enabled = any(
                    s.get("enabled") for s in self.store.channel_job_settings.values()
                )
                if any_job_enabled and (self._ats_scrape_task is None or self._ats_scrape_task.done()):
                    print("[watchdog] ATS scrape loop is dead but job watchers are enabled; restarting.")
                    self.health.record_watchdog_restart("ATS scrape loop")
                    self._ensure_ats_scrape_loop()

                stats = self.scheduler.stats()
                print(
                    "[watchdog] scheduler: "
                    f"workers={stats['workers']}(reserved={stats['reserved_interactive']}) "
                    f"active={stats['active']} "
                    f"queued={stats['queued']} (commands={stats['queued_interactive']}, "
                    f"aged={stats['queued_promoted']}, "
                    f"background={stats['queued_background']}) "
                    f"completed={stats['completed']} dropped={stats['dropped']} "
                    # Lifetime total, distinct from the `aged=` currently in
                    # the queue above -- one name for both read as a
                    # contradiction on the same line.
                    f"aged-up-total={stats['promoted']}"
                )
                # Naming the oldest runners is what turns "the pool is full"
                # into "the pool is full BECAUSE of these". A saturated pool
                # was previously indistinguishable from a busy one, and the
                # difference is the whole diagnosis.
                oldest = stats["in_flight"][:3]
                if oldest:
                    holding = ", ".join(
                        f"{entry['label'] or 'unlabelled'}={compact_age(entry['age_seconds'])}"
                        for entry in oldest
                    )
                    print(f"[watchdog] scheduler oldest in-flight: {holding}")
                if stats["label_costs"]:
                    label_summary = ", ".join(
                        f"{label}={info['median_seconds']}s(n={info['samples']})"
                        for label, info in sorted(stats["label_costs"].items())
                    )
                    print(f"[watchdog] scheduler learned costs: {label_summary}")
                now = time.monotonic()
                if now - last_memory_sample >= memory_soak.SAMPLE_EVERY_S:
                    last_memory_sample = now
                    memory_soak.record(memory_soak.sample())
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[watchdog] cycle error: {exc}")

    def ensure_watchdog(self) -> None:
        if self._watchdog_task is not None and not self._watchdog_task.done():
            return
        self._watchdog_task = asyncio.create_task(self._run_watchdog())
        print("[watchdog] Watcher supervisor started")
        # The supervisor above runs *on* the loop, so it cannot see the loop
        # stop. This one watches from a thread and prints the loop thread's
        # stack when it stops ticking -- the gateway's "Can't keep up" names
        # the effect and never the cause.
        try:
            from services import loop_watch

            loop_watch.start()
        except Exception as exc:
            print(f"[watchdog] loop watch unavailable ({exc})")
        # And this one watches the other half. The loop can be ticking, the
        # heartbeat can be going out on time, and the gateway can still report
        # itself seconds behind -- because the ack never arrived. Only the
        # receive side can say whether that is a socket with nothing on it or
        # a socket whose one missing frame happens to be the ack.
        try:
            from services import gateway_watch, perf_flags

            if perf_flags.enabled("HEARTBEAT_STAMP"):
                gateway_watch.stamp_heartbeat_sends()
            gateway_watch.start(self.client)
        except Exception as exc:
            print(f"[watchdog] gateway watch unavailable ({exc})")

    def start_job_watcher(self, channel_id: int) -> bool:
        existing = self.channel_job_tasks.get(channel_id)
        if existing and not existing.done():
            return True
        if not self.acquire_channel_process(channel_id, "job_watcher"):
            return False

        self.channel_listing_files[(channel_id, "job")] = self._dedup_listing_file(channel_id, "job")
        self._ensure_watcher_dedup_directory(channel_id, "job")
        self.store.update_job_setting(channel_id, "enabled", True)
        self.health.record_job_watcher_started(channel_id)
        self.create_channel_task(self.channel_job_tasks, channel_id, "job_watcher", self._run_job_watcher(channel_id))
        self._ensure_ats_scrape_loop()
        self._schedule_cheatsheet_check(channel_id, "job")
        return True

    def stop_job_watcher(self, channel_id: int) -> None:
        self.store.update_job_setting(channel_id, "enabled", False)
        task = self.channel_job_tasks.get(channel_id)
        if task and not task.done():
            task.cancel()
        else:
            self.release_channel_process(channel_id, "job_watcher")
        self.channel_listing_files.pop((channel_id, "job"), None)

    def start_reddit_watcher(self, channel_id: int) -> bool:
        existing = self.channel_reddit_tasks.get(channel_id)
        if existing and not existing.done():
            return True
        if not self.acquire_channel_process(channel_id, "reddit_watcher"):
            return False

        self.channel_listing_files[(channel_id, "reddit")] = self._dedup_listing_file(channel_id, "reddit")
        self._ensure_watcher_dedup_directory(channel_id, "reddit")
        self.store.update_reddit_setting(channel_id, "enabled", True)
        self.create_channel_task(self.channel_reddit_tasks, channel_id, "reddit_watcher", self._run_reddit_watcher(channel_id))
        self._schedule_cheatsheet_check(channel_id, "reddit")
        return True

    def stop_reddit_watcher(self, channel_id: int) -> None:
        self.store.update_reddit_setting(channel_id, "enabled", False)
        task = self.channel_reddit_tasks.get(channel_id)
        if task and not task.done():
            task.cancel()
        else:
            self.release_channel_process(channel_id, "reddit_watcher")
        self.channel_listing_files.pop((channel_id, "reddit"), None)

    async def restore_enabled_watchers(self) -> dict[str, int]:
        restored = {"job": 0, "reddit": 0}
        for channel_id, settings in list(self.store.channel_job_settings.items()):
            if settings.get("enabled"):
                if not await self._channel_exists(channel_id):
                    print(f"Purging job watcher for deleted or inaccessible channel {channel_id} during restore.")
                    self._purge_deleted_job_channel(channel_id)
                    continue
                if self.start_job_watcher(channel_id):
                    restored["job"] += 1
                else:
                    self.store.update_job_setting(channel_id, "enabled", False)
        for channel_id, settings in self.store.channel_reddit_settings.items():
            if settings.get("enabled"):
                if self.start_reddit_watcher(channel_id):
                    restored["reddit"] += 1
                else:
                    self.store.update_reddit_setting(channel_id, "enabled", False)
        return restored
