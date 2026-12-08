"""board_descriptions: the job watcher fetching a board posting's own text
before the semantic gate judges it.

The network is the only thing faked (requests.get, or a fetcher passed in);
the cache is the real description_cache on a tmp jobs.db (conftest), the
items are shaped by the real job_service.shape_job_item, and the gate test
runs the real nomic model.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
import requests

from services import board_descriptions, job_service
from services.jba import description_cache
from services.resumes import listing
from services.resumes import posting_scrape

LINKEDIN_URL = "https://www.linkedin.com/jobs/view/4489176529"
GLASSDOOR_URL = "https://www.glassdoor.ca/job-listing/j?jl=1010323054455"

FPGA_BODY = (
    "Altera is looking for an FPGA Design Verification Intern to join our programmable logic team. "
    "You will build SystemVerilog and UVM testbenches for FPGA IP, debug RTL, and automate regressions in Python. "
    "Requirements: currently pursuing a degree in Electrical Engineering or Computer Engineering; "
    "coursework in digital logic design, computer architecture and embedded systems."
)

GUEST_HTML = f"""
<html><body>
  <h2 class="top-card-layout__title">FPGA Design Verification Intern</h2>
  <a class="topcard__org-name-link">Altera</a>
  <span class="topcard__flavor--bullet">Toronto, Ontario, Canada</span>
  <div class="show-more-less-html__markup"><p>{FPGA_BODY}</p></div>
</body></html>
"""


class _Response:
    def __init__(self, status: int, text: str = "", url: str = "") -> None:
        self.status_code, self.text, self.url = status, text, url

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}", response=self)


def _board_item(url: str = LINKEDIN_URL, title: str = "FPGA Design Verification Intern", **extra: Any) -> dict[str, Any]:
    site = job_service.job_site_from_url(url) or "linkedin"
    row = {"site": site, "title": title, "company": "Altera", "location": "Toronto, ON, Canada", "job_url": url, **extra}
    return job_service.shape_job_item(row, "test")


@pytest.fixture(autouse=True)
def _no_pauses(monkeypatch):
    """A board paused by one test must not be paused for the next."""
    monkeypatch.setattr(board_descriptions, "PAUSES", board_descriptions.BoardPauses())


@pytest.fixture
def no_ladder(monkeypatch):
    """The later rungs of scrape_job_posting search boards; reaching one fails the test."""
    def refuse(*args, **kwargs):
        raise AssertionError("a direct-only fetch reached the scrape ladder's fallbacks")

    for name in ("_fallback_scrape_job_posting_with_job_service", "_fetch_page_impersonated",
                 "_scrape_job_posting_with_browser"):
        monkeypatch.setattr(posting_scrape, name, refuse)


def _counting(answers: dict[str, Any] | None = None, default: Any = None):
    """A fetcher that records each URL; an answer may be a body, a posting, or an exception."""
    calls: list[str] = []
    lock = threading.Lock()

    def fetch(url: str, timeout_seconds: int = 8) -> listing.ScrapedJobPosting | None:
        with lock:
            calls.append(url)
        answer = (answers or {}).get(url, default)
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, str):
            return listing.ScrapedJobPosting("t", None, None, answer, [], url)
        return answer

    return fetch, calls


# --------------------------------------------------------------------------
# the direct-only fetch (listing.scrape_job_posting_direct)
# --------------------------------------------------------------------------
def test_direct_fetch_reads_the_guest_api_in_one_request(monkeypatch, no_ladder):
    gets: list[str] = []
    monkeypatch.setattr(posting_scrape.requests, "get", lambda url, **kw: gets.append(url) or _Response(200, GUEST_HTML, url))

    posting = listing.scrape_job_posting_direct(LINKEDIN_URL)

    assert gets == ["https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/4489176529"]
    assert posting is not None and "SystemVerilog" in posting.description


@pytest.mark.parametrize("status", [429, 999])
def test_direct_fetch_raises_when_linkedin_throttles(monkeypatch, no_ladder, status):
    gets: list[str] = []
    monkeypatch.setattr(posting_scrape.requests, "get", lambda url, **kw: gets.append(url) or _Response(status, "", url))

    with pytest.raises(listing.PostingRateLimitedError) as caught:
        listing.scrape_job_posting_direct(LINKEDIN_URL)

    assert caught.value.status_code == status
    assert len(gets) == 1  # one request; a throttled posting is never retried or searched for


def test_direct_fetch_gives_none_on_other_errors_and_never_falls_back(monkeypatch, no_ladder):
    monkeypatch.setattr(posting_scrape.requests, "get", lambda url, **kw: _Response(500, "", url))
    assert listing.scrape_job_posting_direct(LINKEDIN_URL) is None
    # A site with no one-request API: nothing is asked at all.
    monkeypatch.setattr(posting_scrape.requests, "get", lambda *a, **k: pytest.fail("no request expected"))
    assert listing.scrape_job_posting_direct("https://www.ziprecruiter.com/c/x/Job/y/-in-Toronto,ON?jid=1") is None


def test_full_ladder_still_moves_past_a_throttled_direct_api(monkeypatch):
    """The resume commands' scrape_job_posting must treat the new error as a
    miss and carry on to the page rung, exactly as it treated None."""
    def throttled(url, timeout, ua):
        raise listing.PostingRateLimitedError(url, 429)

    monkeypatch.setitem(posting_scrape._DIRECT_API_SCRAPERS, "linkedin", throttled)
    page = "<html><head><title>FPGA Design Verification Intern</title></head><body><p>" + FPGA_BODY + "</p></body></html>"
    monkeypatch.setattr(posting_scrape, "_get_with_retry", lambda url, **kw: _Response(200, page, url))

    posting = listing.scrape_job_posting(LINKEDIN_URL, allow_browser=False)

    assert "SystemVerilog" in posting.description


def test_glassdoor_graph_raises_when_throttled(monkeypatch):
    import sys
    import types

    class _Session:
        def __init__(self, impersonate: str) -> None:
            pass

        def get(self, url, timeout):
            return _Response(200, "<html></html>", url)

        def post(self, url, json, headers, timeout):
            response = _Response(429, "", url)
            response.json = lambda: pytest.fail("a throttled answer must not be parsed")
            return response

    monkeypatch.setitem(sys.modules, "curl_cffi", types.SimpleNamespace(requests=types.SimpleNamespace(Session=_Session)))
    with pytest.raises(listing.PostingRateLimitedError):
        listing.scrape_job_posting_direct(GLASSDOOR_URL)


# --------------------------------------------------------------------------
# fill_board_descriptions
# --------------------------------------------------------------------------
def test_fills_a_linkedin_posting_through_the_real_fetcher_and_caches_it(monkeypatch, no_ladder):
    gets: list[str] = []
    monkeypatch.setattr(posting_scrape.requests, "get", lambda url, **kw: gets.append(url) or _Response(200, GUEST_HTML, url))
    item = _board_item()
    assert board_descriptions.needs_description(item)

    report = board_descriptions.fill_board_descriptions([item], fetcher=listing.scrape_job_posting_direct)

    assert (report.wanted, report.fetched, report.failed) == (1, 1, 0)
    assert "SystemVerilog" in item["description"]
    # The gate now has two texts to judge: the title and this body.
    assert len(job_service._semantic_candidate_texts(item) or []) == 2
    status, body = description_cache.lookup([LINKEDIN_URL])[description_cache.url_key(LINKEDIN_URL)]
    assert status == description_cache.STATUS_OK and "SystemVerilog" in body

    # The next refresh scrapes the same posting again: answered from the cache, no request.
    again = _board_item()
    report = board_descriptions.fill_board_descriptions([again], fetcher=listing.scrape_job_posting_direct)
    assert (report.cached, report.fetched, len(gets)) == (1, 0, 1)
    assert again["description"] == item["description"]


def test_ats_rows_indeed_rows_and_described_rows_are_never_fetched():
    fetch, calls = _counting(default=FPGA_BODY)
    ats = _board_item("https://altera.wd1.myworkdayjobs.com/en-US/altera/job/Toronto/FPGA-Intern_R1", site="workday")
    indeed = _board_item("https://ca.indeed.com/viewjob?jk=765ab0a619ced8b7")
    described = _board_item(description="Build SystemVerilog testbenches for FPGA IP in a verification team.")

    report = board_descriptions.fill_board_descriptions([ats, indeed, described], fetcher=fetch)

    assert calls == [] and report.wanted == 0


def test_a_throttle_stops_the_run_pauses_the_board_and_is_not_cached(monkeypatch):
    monkeypatch.setattr(board_descriptions, "WORKERS", 1)
    urls = [f"https://www.linkedin.com/jobs/view/44891765{n:02d}" for n in range(5)]
    fetch, calls = _counting({urls[0]: listing.PostingRateLimitedError(urls[0], 429)}, default=FPGA_BODY)
    items = [_board_item(url) for url in urls]

    report = board_descriptions.fill_board_descriptions(items, fetcher=fetch)

    assert calls == urls[:1]  # the first 429 ends the run's fetching
    assert report.rate_limited == {"linkedin"} and report.not_tried == 5 and report.fetched == 0
    assert description_cache.lookup(urls) == {}  # about the moment, not the posting
    assert board_descriptions.paused("linkedin") and not board_descriptions.paused("glassdoor")

    # Another channel's run during the pause asks LinkedIn nothing, but Glassdoor still.
    glassdoor = _board_item(GLASSDOOR_URL)
    report = board_descriptions.fill_board_descriptions([_board_item(urls[1]), glassdoor], fetcher=fetch)
    assert calls == [urls[0], GLASSDOOR_URL] and report.fetched == 1


def test_a_pause_ends_and_is_forgotten():
    pauses = board_descriptions.BoardPauses(seconds=0.05)
    pauses.pause("linkedin")
    assert pauses.paused("linkedin")
    time.sleep(0.08)
    assert not pauses.paused("linkedin")
    assert pauses._until == {}


def test_known_failures_are_remembered_and_not_asked_again():
    dead = requests.HTTPError("404", response=_Response(404))
    fetch, calls = _counting({LINKEDIN_URL: dead})

    first = board_descriptions.fill_board_descriptions([_board_item()], fetcher=fetch)
    second = board_descriptions.fill_board_descriptions([_board_item()], fetcher=fetch)

    assert first.failed == 1 and second.known_failures == 1
    assert calls == [LINKEDIN_URL]
    status, _ = description_cache.lookup([LINKEDIN_URL])[description_cache.url_key(LINKEDIN_URL)]
    assert status == description_cache.STATUS_DEAD


def test_the_cap_leaves_the_rest_on_their_titles():
    urls = [f"https://www.linkedin.com/jobs/view/45000000{n:02d}" for n in range(15)]
    fetch, calls = _counting(default=FPGA_BODY)

    report = board_descriptions.fill_board_descriptions([_board_item(u) for u in urls], fetcher=fetch, max_fetches=10)

    assert len(calls) == 10 and report.fetched == 10 and report.not_tried == 5


def test_the_budget_holds_and_a_late_answer_never_touches_an_item(monkeypatch):
    monkeypatch.setattr(board_descriptions, "WORKERS", 1)
    release = threading.Event()

    def slow(url: str, timeout_seconds: int = 8):
        release.wait(5)
        return listing.ScrapedJobPosting("t", None, None, FPGA_BODY, [], url)

    items = [_board_item(f"https://www.linkedin.com/jobs/view/46000000{n:02d}") for n in range(3)]
    started = time.monotonic()
    report = board_descriptions.fill_board_descriptions(items, fetcher=slow, time_budget=0.3)
    elapsed = time.monotonic() - started

    assert elapsed < 2.0
    assert report.fetched == 0 and report.not_tried == 3
    release.set()
    time.sleep(0.3)  # the stuck fetch finishes now; its answer has nowhere to go
    assert all(not item.get("description") for item in items)


def test_the_watcher_default_fetcher_is_inert_under_tests():
    """conftest swaps the live fetcher, so watcher tests never reach a board."""
    report = board_descriptions.fill_board_descriptions([_board_item()])
    assert report.wanted == 1 and report.fetched == 0


# --------------------------------------------------------------------------
# the watcher's gate, with the real model
# --------------------------------------------------------------------------
def test_the_description_lifts_a_hardware_posting_over_the_gate(monkeypatch):
    """The posting that went missing from ece-job-goon: judged on its title it
    scores ~0.595; with its own text the gate keeps it at a 0.62 bar."""
    from watchers.manager import _describe_then_judge

    if job_service.load_semantic_plugin_model() is None:
        pytest.skip("semantic model unavailable")
    monkeypatch.setattr(board_descriptions, "_content_of", board_descriptions._content_cached)
    settings = {"keywords": '"computer engineering" software "electrical engineering" intern',
                "semantic_threshold": 0.62, "ats_semantic_threshold": 0.62}

    title_only = _describe_then_judge(1, [_board_item()], settings)
    assert title_only == []

    # Another copy of the posting: the pass above recorded "no description"
    # for its link (the inert test fetcher), which a later run would honour.
    fetch, _ = _counting(default=FPGA_BODY)
    item = _board_item("https://www.linkedin.com/jobs/view/4489176530")
    board_descriptions.fill_board_descriptions([item], fetcher=fetch)
    kept = job_service.channel_semantic_filter([item], settings)
    assert kept and kept[0]["semantic_score"] >= 0.62


# --------------------------------------------------------------------------
# whole postings, judged on their content pieces
# --------------------------------------------------------------------------
LONG_BODY = ("We are a global leader in connectivity. " * 60) + FPGA_BODY


def test_a_long_posting_is_kept_and_judged_whole(monkeypatch):
    """No 2000-character cut: the description and the cache hold the whole
    posting, and the gate reads the content pieces past the old cut uncapped."""
    monkeypatch.setattr(board_descriptions, "_content_of", lambda body: body.replace("We are a global leader in connectivity. ", ""))
    fetch, _ = _counting(default=LONG_BODY)
    item = _board_item()
    board_descriptions.fill_board_descriptions([item], fetcher=fetch)
    assert board_descriptions.attach_content([item]) == 1

    assert len(LONG_BODY) > 2200
    assert item["description"] == board_descriptions.job_match._posting_body(LONG_BODY)
    assert item[job_service.SEMANTIC_CONTENT_KEY].startswith(FPGA_BODY[:40])
    texts = job_service._semantic_candidate_texts(item) or []
    assert len(texts) == 2 and "connectivity" not in texts[1] and not texts[1].endswith("...")
    status, body = description_cache.lookup([LINKEDIN_URL])[description_cache.url_key(LINKEDIN_URL)]
    assert status == description_cache.STATUS_OK and body == item["description"]


def test_a_body_cached_cut_at_2000_is_fetched_again_whole():
    cut = ("x" * 1990) + FPGA_BODY[:10]
    assert len(cut) == board_descriptions.job_match.ENRICH_DESCRIPTION_CHARS
    description_cache.store_many([(LINKEDIN_URL, cut, description_cache.STATUS_OK)])
    fetch, calls = _counting(default=LONG_BODY)
    item = _board_item()

    report = board_descriptions.fill_board_descriptions([item], fetcher=fetch)

    assert calls == [LINKEDIN_URL] and report.fetched == 1 and report.cached == 0
    assert len(item["description"]) > 2000


def test_every_source_is_judged_on_its_content_and_the_key_never_leaves_the_gate(monkeypatch):
    """ATS and Indeed postings arrive with their text; they go through the
    piece filter too, whole, and the reduced text is the gate's alone."""
    from watchers.manager import _describe_then_judge

    monkeypatch.setattr(board_descriptions, "_content_of", lambda body: body.replace("We are a global leader in connectivity. ", ""))
    ats = {"title": "FPGA Intern", "link": "https://boards.greenhouse.io/acme/jobs/1", "description": LONG_BODY}
    seen: list[list[str]] = []
    monkeypatch.setattr(job_service, "channel_semantic_filter",
                        lambda items, settings: seen.extend(job_service._semantic_candidate_texts(i) or [] for i in items) or items)

    kept = _describe_then_judge(1, [ats], {"keywords": "fpga"})

    assert kept == [ats] and seen[0][1].startswith(FPGA_BODY[:40])  # the gate saw the content pieces
    assert job_service.SEMANTIC_CONTENT_KEY not in ats and ats["description"] == LONG_BODY


def test_shape_job_item_keeps_the_whole_description():
    item = job_service.shape_job_item({"title": "FPGA Intern", "job_url": "https://x.test/1", "description": LONG_BODY}, "test")
    assert item["description"] == LONG_BODY.strip()
