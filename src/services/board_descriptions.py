"""Descriptions for the job-board postings a watcher is about to judge.

A LinkedIn or Glassdoor search card carries a title, a company and a place,
so without this the semantic gate judges those postings on their title alone
(Indeed's cards already carry the text; ATS rows mostly do). Asking JobSpy to
fetch every card's page would cost a request per card, before any filter, on
every refresh. This runs after the cheap filters and the sent-link check,
so it fetches only the few new postings the model is about to score, through
listing.scrape_job_posting_direct (the one-request API for that exact
posting), and keeps every answer in jba.description_cache, which the
archive matcher (job_match.enrich_descriptions) shares.

The gate judges the posting's duty and requirement pieces (the posting head
drops boilerplate and company intro), from the whole posting, uncut.

Best effort, bounded three ways: a cap on fetches per run, a wall-clock
budget, and a pause per board after it throttles us. Whatever is not fetched
is judged on its title, as before.
"""

from __future__ import annotations

import functools
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass, field
from typing import Any

from services import job_match, job_service
from services.jba import description_cache
from services.resumes import listing

#: Boards whose search results come without a description and that have a
#: one-request posting API in listing._DIRECT_API_SCRAPERS.
BOARD_SITES = frozenset({"linkedin", "glassdoor"})
#: New postings fetched per watcher run; the rest are judged on their title.
MAX_FETCHES = 10
#: Concurrent fetches: two keep a run short without bursting one board.
WORKERS = 2
#: Wall-clock budget for one run's fetches, seconds.
TIME_BUDGET_SECONDS = 15.0
#: Per-request timeout, seconds.
FETCH_TIMEOUT_SECONDS = 8
#: After a board throttles us, no watcher asks it again for this long.
RATE_LIMIT_PAUSE_SECONDS = 600.0
#: Postings whose content pieces are remembered: more than the distinct
#: postings every channel's gate judges in one round.
CONTENT_CACHE_SIZE = 4096

class BoardPauses:
    """Which boards throttled us recently, shared by every channel's watcher
    thread: one channel's 429 stops the others asking that board too."""

    def __init__(self, seconds: float = RATE_LIMIT_PAUSE_SECONDS) -> None:
        self.seconds = seconds
        self._lock = threading.Lock()
        self._until: dict[str, float] = {}  # board -> time.monotonic() deadline

    def paused(self, board: str) -> bool:
        with self._lock:
            until = self._until.get(board)
            if until is not None and until <= time.monotonic():
                del self._until[board]  # over: forgotten, so the map never outgrows the boards paused now
                until = None
            return until is not None

    def pause(self, board: str) -> None:
        with self._lock:
            self._until[board] = time.monotonic() + self.seconds


PAUSES = BoardPauses()


@dataclass
class FillReport:
    """What one run did; `wanted` is how many postings had no description."""
    wanted: int = 0
    cached: int = 0
    fetched: int = 0
    failed: int = 0
    known_failures: int = 0
    not_tried: int = 0
    rate_limited: set[str] = field(default_factory=set)

    def summary(self) -> str:
        parts = [f"{self.wanted} without a description", f"{self.cached} from cache",
                 f"{self.fetched} fetched", f"{self.failed} failed"]
        if self.known_failures:
            parts.append(f"{self.known_failures} known failures")
        if self.not_tried:
            parts.append(f"{self.not_tried} left on their title")
        if self.rate_limited:
            parts.append(f"rate-limited by {', '.join(sorted(self.rate_limited))}")
        return ", ".join(parts)


def board_of(item: dict[str, Any]) -> str | None:
    """The board this posting's link belongs to, when it is one we fill."""
    site = job_service.job_site_from_url(str(item.get("link") or ""))
    return site if site in BOARD_SITES else None


def needs_description(item: dict[str, Any]) -> bool:
    """A board posting the gate would judge on its title alone."""
    if job_service.SEMANTIC_MATCH_TARGET == "title" or board_of(item) is None:
        return False
    return len(job_service._semantic_candidate_texts(item) or []) < 2


def paused(board: str) -> bool:
    return PAUSES.paused(board)


def _content_of(body: str) -> str:
    """The posting's duty and requirement pieces: the posting head drops its
    boilerplate and company-intro pieces, as the resume bullet prompt does.
    The head fails open (keeps the whole text) when it cannot load."""
    return _content_cached(body)


@functools.lru_cache(maxsize=CONTENT_CACHE_SIZE)
def _content_cached(body: str) -> str:
    # Cached: a posting under the bar is scraped again every refresh, by every
    # channel whose pool holds it, and the head costs ~0.1 s a posting on the
    # bot's CPU.
    from services.resumes.posting_classifier import retain_resume_relevant_text

    return retain_resume_relevant_text(body, drop_company_context=True) or body


def attach_content(items: list[dict[str, Any]]) -> int:
    """Give every item that has a description its content pieces under
    job_service.SEMANTIC_CONTENT_KEY, which the gate judges in place of the
    whole posting. Every source: board, ATS, Indeed. Returns how many."""
    done = 0
    for item in items:
        body = str(item.get("description") or "")
        if body and not item.get(job_service.SEMANTIC_CONTENT_KEY):
            item[job_service.SEMANTIC_CONTENT_KEY] = _content_of(body)
            done += 1
    return done


def _set_description(item: dict[str, Any], body: str) -> None:
    """The whole posting, uncut. Cut at 2000 characters, a LinkedIn posting
    was mostly its company intro."""
    item["description"] = body


def _cut_short(entry: tuple[str, str]) -> bool:
    """A cached body exactly ENRICH_DESCRIPTION_CHARS long was cut there (the
    archive matcher stores it cut, and this module did until 2026-11-11):
    fetched again whole rather than judged on its opening."""
    return entry[0] == description_cache.STATUS_OK and len(entry[1]) == job_match.ENRICH_DESCRIPTION_CHARS


def _from_cache(pending: list[dict[str, Any]], report: FillReport) -> list[dict[str, Any]]:
    """Fill what the cache knows; return the postings it has never seen."""
    known = description_cache.lookup(str(item["link"]) for item in pending)
    unknown: list[dict[str, Any]] = []
    for item in pending:
        entry = known.get(description_cache.url_key(str(item["link"])))
        if entry is None or _cut_short(entry):
            unknown.append(item)
        elif entry[0] == description_cache.STATUS_OK and entry[1]:
            _set_description(item, entry[1])
            report.cached += 1
        else:
            # A remembered 404 or empty posting is not asked again until its
            # cache row expires (description_cache.FAILURE_TTL_DAYS).
            report.known_failures += 1
    return unknown


Fetcher = Callable[..., "listing.ScrapedJobPosting | None"]


def _default_fetcher() -> Fetcher:
    """The live fetcher; tests/conftest.py swaps this so no test reaches a board."""
    return listing.scrape_job_posting_direct


def _fetch_one(item: dict[str, Any], deadline: float, fetcher: Fetcher) -> tuple[str, str] | None:
    """(body, cache status) for one posting, or None when it was not asked:
    its board is paused, or the run's budget is spent."""
    board = board_of(item) or ""
    if paused(board) or time.monotonic() >= deadline:
        return None
    try:
        scraped = fetcher(str(item["link"]), timeout_seconds=FETCH_TIMEOUT_SECONDS)
    except listing.PostingRateLimitedError:
        PAUSES.pause(board)
        return "", "rate_limited"
    except Exception as exc:
        return "", job_match._failure_status(exc)
    body = job_match._posting_body(scraped.description) if scraped is not None else ""
    return body, description_cache.STATUS_OK if body else description_cache.STATUS_EMPTY


def _fetch(todo: list[dict[str, Any]], report: FillReport, budget: float, fetcher: Fetcher) -> None:
    deadline = time.monotonic() + budget
    outcomes: list[tuple[str, str, str]] = []
    pool = ThreadPoolExecutor(max_workers=max(1, min(WORKERS, len(todo))))
    try:
        futures = {pool.submit(_fetch_one, item, deadline, fetcher): item for item in todo}
        done, _ = wait_futures(futures, timeout=budget + 1.0)
        for future, item in futures.items():
            result = future.result() if future in done else None
            if result is None:
                report.not_tried += 1
                continue
            body, status = result
            if status == "rate_limited":
                # About the moment, not the posting: not cached, asked again
                # once the pause is over.
                report.rate_limited.add(board_of(item) or "")
                report.not_tried += 1
                continue
            outcomes.append((str(item["link"]), body, status))
            if body:
                _set_description(item, body)
                report.fetched += 1
            else:
                report.failed += 1
    finally:
        # Not a `with`: its exit waits for fetches still in flight, past the
        # budget. A late fetch's answer is dropped; it never touches an item.
        pool.shutdown(wait=False, cancel_futures=True)
    if outcomes:
        description_cache.store_many(outcomes)


def fill_board_descriptions(
    items: list[dict[str, Any]],
    *,
    max_fetches: int = MAX_FETCHES,
    time_budget: float = TIME_BUDGET_SECONDS,
    fetcher: Fetcher | None = None,
) -> FillReport:
    """Give each board posting in `items` that has no description the
    posting's own text, in place, from the cache or one direct-API request.

    `fetcher` is listing.scrape_job_posting_direct unless a test swaps it."""
    report = FillReport()
    pending = [item for item in items if needs_description(item)]
    report.wanted = len(pending)
    if not pending:
        return report
    unknown = _from_cache(pending, report)
    todo = [item for item in unknown if not paused(board_of(item) or "")]
    report.not_tried += len(unknown) - len(todo)
    report.not_tried += max(0, len(todo) - max_fetches)
    todo = todo[:max_fetches]
    if todo:
        _fetch(todo, report, time_budget, fetcher or _default_fetcher())
    return report
