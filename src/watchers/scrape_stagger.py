"""Spacing between job watcher scrapes, sized to the load.

Each watcher sleeps its refresh interval after its scrape, so watchers that
start together (all of them, at a restart) scrape together round after round.
Every board then gets every channel's searches in one burst from one IP. On
2026-11-10 LinkedIn answered those bursts with 429s: 158 throttled searches
since a restart, 139 of them in runs of 2 to 11.

So scrapes take turns. Each starts at least one gap after the previous one,
in arrival order. A scrape is delayed, never skipped. The gap is not fixed:

* It is the typical scrape's length (the median of recent ones), so one
  scrape is mostly done before the next starts. Until any scrape has been
  timed, DEFAULT_SCRAPE_S stands in.
* It shrinks when watchers need more turns than that allows. Each watcher
  asks for one turn per refresh plus scrape, so a gap is sized to keep the
  turns' share of the clock at TARGET_LOAD at most. Past that the queue would
  grow without end: more channels or shorter refresh intervals would push
  every watcher later and later, instead of letting scrapes overlap.
* MIN_GAP_S and MAX_GAP_S bound the scrape-length part: a run of scrapes
  answered from cache in a second cannot collapse the spacing, and scrapes
  that hit their timeouts cannot stretch every turn to ten minutes. The load
  cap is applied after them and always wins, so no floor can bring back a
  queue that grows without end.

The floor sits at the spacing that worked, not near zero. A search a board
throttles ends early, so throttled scrapes are short, and a gap that follows
them shrinks, which brings more throttling. With a 10 s floor that loop ran
the gap down from about 90 s to 24 s by 2026-12-04, and LinkedIn refused
about 60% of searches (491 in 21.5 h), twice the 30% seen at 90 s.
"""
from __future__ import annotations

import asyncio
from collections.abc import Iterable
from statistics import median

DEFAULT_SCRAPE_S = 90.0     # 36-122 s measured 2026-11-10
MIN_GAP_S = 90.0            # throttled scrapes must not shorten the gap
MAX_GAP_S = 180.0
TARGET_LOAD = 0.6           # largest share of the clock the turns may book
REFRESH_FLOOR_S = 60.0      # a watcher never sleeps less than this


def stagger_gap(
    refresh_seconds: Iterable[float],
    scrape_seconds: Iterable[float],
    *,
    default_scrape_s: float = DEFAULT_SCRAPE_S,
    min_gap_s: float = MIN_GAP_S,
    max_gap_s: float = MAX_GAP_S,
    target_load: float = TARGET_LOAD,
) -> float:
    """The gap between scrape starts, for watchers that refresh every
    *refresh_seconds* and scrapes that recently took *scrape_seconds*."""
    timed = [s for s in scrape_seconds if s > 0]
    typical = median(timed) if timed else default_scrape_s
    turns_per_s = sum(1.0 / (max(REFRESH_FLOOR_S, r) + typical) for r in refresh_seconds)
    gap = min(max_gap_s, max(min_gap_s, typical))
    if turns_per_s > 0:
        gap = min(gap, target_load / turns_per_s)
    return gap


class ScrapeStagger:
    """Turns for scrapes that share one event loop.

    Booking happens on the loop's one thread before any await, so watchers
    arriving together line up a gap apart with no lock. A watcher whose
    turn is free starts at once, without yielding to the loop.
    """

    def __init__(self) -> None:
        self._next_at = float("-inf")
        self.last_gap_s = 0.0

    async def wait_turn(self, gap_s: float) -> float:
        """Book the next turn, *gap_s* after the one before, and sleep until
        it comes. Returns how long this caller waited."""
        now = asyncio.get_running_loop().time()
        delay = max(0.0, self._next_at - now)
        self._next_at = max(now, self._next_at) + gap_s
        self.last_gap_s = gap_s
        if delay > 0:
            await asyncio.sleep(delay)
        return delay
