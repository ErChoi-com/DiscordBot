"""A fan-out that hits its budget has to stop working, not just stop waiting.

_collect_results stops WAITING at the deadline and cancels what is still
queued, but Python cannot kill a thread that has already started. Every
scraper already running keeps paging, keeps fetching detail pages, and keeps
holding a connection -- past the deadline, into the next platform's slot,
producing rows this cycle has already decided to discard. The pool's own
shutdown then blocks on those threads, so the caller does not get its slot
back either.

So the deadline is published for the workers to read. These tests pin both
halves: the primitives report the right thing, and a fan-out whose workers
would otherwise run for half a minute comes back in about its budget.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services import ats_service  # noqa: E402

PLATFORM = "deadline-probe"


@pytest.fixture(autouse=True)
def _clear_deadline():
    """No test may leave a deadline set: every cooperative check in the module
    reads this dict, so a leaked entry would silently short-circuit whichever
    ATS test happened to run next."""
    yield
    ats_service.set_platform_deadline(PLATFORM, None)


# ── the primitives ──────────────────────────────────────────────────────────

def test_no_deadline_means_no_expiry():
    """Everything that runs outside a fan-out -- a single-slug probe, the
    validation harness, every other test file -- must be unaffected."""
    assert ats_service.platform_remaining_budget(PLATFORM) is None
    assert ats_service.platform_is_expired(PLATFORM) is False
    assert ats_service.platform_is_expired(PLATFORM, threshold=3600.0) is False


def test_a_live_deadline_reports_what_is_left():
    ats_service.set_platform_deadline(PLATFORM, time.monotonic() + 5.0)
    remaining = ats_service.platform_remaining_budget(PLATFORM)
    assert remaining is not None and 3.0 < remaining <= 5.0
    assert ats_service.platform_is_expired(PLATFORM) is False
    # The threshold is what _enrich_rows uses to decline to start a fan-out it
    # cannot finish, so it has to look forward, not only backward.
    assert ats_service.platform_is_expired(PLATFORM, threshold=10.0) is True


def test_a_passed_deadline_expires_and_clearing_it_un_expires():
    ats_service.set_platform_deadline(PLATFORM, time.monotonic() - 1.0)
    assert ats_service.platform_is_expired(PLATFORM) is True
    assert ats_service.platform_remaining_budget(PLATFORM) < 0
    ats_service.set_platform_deadline(PLATFORM, None)
    assert ats_service.platform_is_expired(PLATFORM) is False


# ── the checks on the request paths ─────────────────────────────────────────

def test_board_json_opens_no_socket_once_expired(monkeypatch):
    calls = []
    monkeypatch.setattr(ats_service, "_http_get", lambda *a, **k: calls.append(a) or None)
    ats_service.set_platform_deadline(PLATFORM, time.monotonic() - 1.0)
    assert ats_service._fetch_board_json(PLATFORM, "slug", "https://example.test/api") is None
    assert calls == []


def test_board_html_opens_no_socket_once_expired(monkeypatch):
    calls = []
    monkeypatch.setattr(ats_service, "_http_get", lambda *a, **k: calls.append(a) or None)
    ats_service.set_platform_deadline(PLATFORM, time.monotonic() - 1.0)
    assert ats_service._fetch_board_html(PLATFORM, "slug", "https://example.test/careers") == ""
    assert calls == []


def test_enrichment_does_not_start_a_fan_out_it_cannot_finish(monkeypatch):
    """One page per row is the most expensive and least load-bearing thing a
    scraper does; the rows are already complete enough to log without it."""
    fetched = []
    monkeypatch.setattr(ats_service, "_needs_enrichment", lambda rows: rows)
    rows = [{"job_url": f"https://example.test/job/{i}", "_source_site": PLATFORM,
             "date_posted": ""} for i in range(5)]
    ats_service.set_platform_deadline(PLATFORM, time.monotonic() + 1.0)
    ats_service._enrich_rows(rows, lambda url: fetched.append(url) or {})
    assert fetched == [], "a 2s threshold must decline a fan-out with 1s left"


def test_enrichment_still_runs_with_budget_to_spare(monkeypatch):
    """The guard must not be a blanket off switch -- with room, it enriches."""
    monkeypatch.setattr(ats_service, "_needs_enrichment", lambda rows: rows)
    rows = [{"job_url": f"https://example.test/job/{i}", "_source_site": PLATFORM,
             "date_posted": ""} for i in range(5)]
    ats_service.set_platform_deadline(PLATFORM, time.monotonic() + 60.0)
    ats_service._enrich_rows(rows, lambda url: {"date_posted": "2026-01-01"})
    assert [row["date_posted"] for row in rows] == ["2026-01-01"] * 5


# ── a real paging scraper, stopped mid-board ────────────────────────────────

def test_a_paging_board_stops_paging_when_the_budget_runs_out(monkeypatch):
    """_scrape_smartrecruiters will page 200 times against a board that keeps
    answering. Each page here costs 20ms, so the full crawl is 4 seconds; the
    deadline is 0.3s in."""
    pages = []

    def fake_json(platform, slug, url, **kw):
        pages.append(int(url.split("offset=")[1]))
        time.sleep(0.02)
        offset = pages[-1]
        return {"totalFound": 10 ** 9, "content": [
            {"id": str(offset + i), "name": f"Job {offset + i}",
             "location": {"city": "Toronto"}, "releasedDate": "2026-01-01"}
            for i in range(100)]}

    monkeypatch.setattr(ats_service, "_fetch_board_json", fake_json)
    monkeypatch.setattr(ats_service, "_enrich_rows", lambda rows, fetch: None)
    ats_service.set_platform_deadline(ats_service.SMARTRECRUITERS, time.monotonic() + 0.3)
    try:
        started = time.monotonic()
        rows = ats_service._scrape_smartrecruiters("endless", "", "", 10 ** 6)
        elapsed = time.monotonic() - started
    finally:
        ats_service.set_platform_deadline(ats_service.SMARTRECRUITERS, None)

    assert len(pages) < ats_service._SMARTRECRUITERS_MAX_PAGES, "it paged the whole board anyway"
    assert elapsed < 2.0, f"stopped {elapsed:.1f}s in, against a 0.3s deadline"
    # Stopping early is not the same as failing: the pages it did read are kept.
    assert rows, "the work already done must still be returned"


# ── the fan-out publishes and clears the deadline ───────────────────────────

def test_the_fan_out_stops_its_in_flight_workers_and_clears_the_deadline(monkeypatch):
    """The end-to-end claim. Each worker would run for 20 seconds; the budget
    is half a second. Without the cooperative check the ThreadPoolExecutor's
    own shutdown blocks on all of them and scrape_ats_platform takes 20s."""
    ran_to_completion = []
    started = threading.Event()

    def slow_scraper(slug, keywords, location, max_jobs):
        started.set()
        for _ in range(2_000):          # 20 seconds of 10ms units of work
            if ats_service.platform_is_expired(PLATFORM):
                return []
            time.sleep(0.01)
        ran_to_completion.append(slug)
        return []

    monkeypatch.setitem(ats_service._SCRAPERS, PLATFORM, slow_scraper)
    monkeypatch.setattr(ats_service, "fanout_workers", lambda platform, fleet: 4)
    monkeypatch.setattr(ats_service, "flush_dead_slugs", lambda: None)
    monkeypatch.setattr(ats_service, "_drop_already_archived", lambda platform, rows: rows)

    begin = time.monotonic()
    ats_service.scrape_ats_platform(
        PLATFORM, "", "", results_wanted=5,
        company_slugs=[f"co{i}" for i in range(4)], max_seconds=0.5)
    elapsed = time.monotonic() - begin

    assert started.is_set(), "the workers never started; the test proves nothing"
    assert ran_to_completion == [], "a worker ran past the deadline to the end"
    assert elapsed < 10.0, f"the fan-out took {elapsed:.1f}s against a 0.5s budget"
    # Cleared in a finally, so the next fan-out on this platform -- and every
    # unrelated caller -- starts with no deadline rather than an expired one.
    assert ats_service.platform_is_expired(PLATFORM) is False
    assert ats_service.platform_remaining_budget(PLATFORM) is None
