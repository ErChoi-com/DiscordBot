"""iCIMS locations come from the board's search listing, not a page per posting.

The sitemap names every posting but not where it is, so _scrape_icims fetched
each posting's own page for its location: one request per job. A live cycle
left 11,093 of 18,393 of those unfinished at its deadline and never reached
3,674 of the 4,582 boards it asked. The search listing carries the location
for 20 to 50 postings a request. These tests pin the location rewrite to the
form the posting page's JSON-LD gives, the pager's stopping rules, and that a
posting the listing cannot place still gets its page fetched.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services import ats_service as a  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(a._dead_book, "folder", tmp_path / "dead")
    a.clear_dead_slugs()
    monkeypatch.setattr(a, "_ENRICH_GATES", {})
    monkeypatch.setattr(a, "_ENRICH_GATES_LOCK", threading.Lock())
    monkeypatch.setattr(a, "_needs_enrichment", lambda rows: rows)
    monkeypatch.setattr(a.time, "sleep", lambda *_: None)
    monkeypatch.delenv("BOT_PERF_ICIMS_LISTING", raising=False)
    yield
    a.clear_dead_slugs()


class _Resp:
    def __init__(self, status=200, body=""):
        self.status_code = status
        self.text = body
        self.content = body.encode("utf-8")


HOST = "careers-acme"


def _job_url(i: int) -> str:
    return f"https://{HOST}.icims.com/jobs/{i}/engineer-{i}/job"


def _sitemap(ids) -> str:
    entries = "".join(f"<url><loc>{_job_url(i)}</loc><lastmod>2026-08-01</lastmod></url>" for i in ids)
    return ('<?xml version="1.0" encoding="UTF-8"?>'
            f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{entries}</urlset>')


def _card(i: int, loc: str | None, label: str = "Job Locations") -> str:
    """The markup a live board serves, trimmed to the parts the parser reads."""
    loc_html = (f'<div class="col-xs-6 header left"> <span class="sr-only field-label">{label}</span>'
                f' <span > {loc}</span> </div>') if loc is not None else ""
    return ('<li class="iCIMS_JobCardItem"> <div class="row"> ' + loc_html +
            f'<div class="col-xs-12 title"> <a href="{_job_url(i)}?in_iframe=1" class="iCIMS_Anchor"'
            f' title="{i} - Engineer"> <span class="sr-only field-label">Title</span>'
            f' <h3 > Senior Engineer &amp; Lead {i}</h3> </a> </div> </div> </li>')


def _listing(cards: list[str], has_next: bool) -> str:
    nxt = f'<link rel="next" href="https://{HOST}.icims.com/jobs/search?pr=1&amp;in_iframe=1" />' if has_next else ""
    return f'<html><head>{nxt}</head><body><ul class="container-fluid iCIMS_JobsTable">{"".join(cards)}</ul></body></html>'


@pytest.mark.parametrize("card, expected", [
    ("US-NC-Greensboro", "Greensboro, NC, US"),
    ("CA-QC-MONTREAL", "MONTREAL, QC, CA"),
    ("US-NV-N. Las Vegas", "N. Las Vegas, NV, US"),
    ("US-PA-Wilkes-Barre", "Wilkes-Barre, PA, US"),
    ("UK-Portsmouth", "Portsmouth, UK"),
    ("UK-Stoke-on-Trent", "Stoke-on-Trent, UK"),
    ("US", "US"),
    ("US-TX-Dallas | US-TX-Austin", "Dallas, TX, US"),
    ("Remote", ""),
    ("", ""),
])
def test_a_card_location_reads_as_the_posting_pages_json_ld_does(card, expected):
    # Each left-hand value and its JSON-LD twin were observed on live boards.
    assert a._icims_card_location(card) == expected


def test_both_card_labels_parse_and_an_unknown_label_parses_to_nothing():
    body = _listing([_card(1, "US-WA-Tacoma"), _card(2, "CA-ON-Toronto", label="Location"),
                     _card(3, "Downtown Campus", label="Location : Name"), _card(4, None)], False)
    cards = a._parse_icims_listing(body)
    assert cards["1"] == {"title": "Senior Engineer & Lead 1", "location": "Tacoma, WA, US"}
    assert cards["2"]["location"] == "Toronto, ON, CA"
    assert cards["3"]["location"] == "" and cards["4"]["location"] == ""


def _serve(monkeypatch, pages: dict[int, str], sitemap_ids, page_status: int = 200):
    """Fake iCIMS: sitemap, listing pages by pr=, and a per-posting page fetch log."""
    asked_pages: list[int] = []
    fetched: list[str] = []

    def fake_get(url, headers=None, timeout=None, **kw):
        if url.endswith("/sitemap.xml"):
            return _Resp(200, _sitemap(sitemap_ids)) if f"//{HOST}." in url else _Resp(404)
        if "/jobs/search" in url:
            page = int(url.split("pr=")[1].split("&")[0])
            asked_pages.append(page)
            return _Resp(page_status, pages.get(page, _listing([], False)))
        raise AssertionError(f"unexpected GET {url}")

    def fake_meta(url):
        fetched.append(url)
        return {"title": "From Page", "location": "Paris, FR", "resolved": "1"}

    monkeypatch.setattr(a, "_http_get", fake_get)
    monkeypatch.setattr(a, "_fetch_icims_metadata", fake_meta)
    return asked_pages, fetched


def test_listed_postings_skip_their_page_and_unlisted_ones_still_get_it(monkeypatch):
    pages = {0: _listing([_card(1, "US-NC-Greensboro"), _card(2, "CA-ON-Toronto")], True),
             1: _listing([_card(3, None), _card(4, "UK-London")], False)}
    asked, fetched = _serve(monkeypatch, pages, [1, 2, 3, 4, 5])

    rows = {r["job_url"]: r for r in a._scrape_icims("acme", "", "", 50)}

    assert asked == [0, 1]
    # 3 had no readable location and 5 was not listed at all: both fall back.
    assert sorted(fetched) == sorted([_job_url(3), _job_url(5)])
    assert rows[_job_url(1)]["location"] == "Greensboro, NC, US"
    assert rows[_job_url(1)]["title"] == "Senior Engineer & Lead 1"
    assert rows[_job_url(4)]["location"] == "London, UK"
    assert rows[_job_url(5)]["location"] == "Paris, FR"
    assert len(rows) == 5


def test_the_location_filter_applies_to_listed_postings(monkeypatch):
    pages = {0: _listing([_card(1, "US-NC-Greensboro"), _card(2, "CA-ON-Toronto")], False)}
    _serve(monkeypatch, pages, [1, 2])

    rows = a._scrape_icims("acme", "", "Toronto, ON", 50)

    assert [r["job_url"] for r in rows] == [_job_url(2)]


def test_paging_stops_once_every_wanted_posting_is_seen(monkeypatch):
    pages = {p: _listing([_card(10 * p + 1, "US-NY-Albany")], True) for p in range(5)}
    asked, fetched = _serve(monkeypatch, pages, [1, 11])

    a._scrape_icims("acme", "", "", 50)

    assert asked == [0, 1] and fetched == []


def test_a_repeated_page_ends_the_read_instead_of_looping(monkeypatch):
    # A tenant that ignores pr= serves page 0 forever.
    same = _listing([_card(1, "US-NY-Albany")], True)
    asked, fetched = _serve(monkeypatch, {p: same for p in range(300)}, [1, 2])

    a._scrape_icims("acme", "", "", 50)

    assert asked == [0, 1]
    assert fetched == [_job_url(2)]


def test_a_refused_listing_falls_back_to_every_page(monkeypatch):
    asked, fetched = _serve(monkeypatch, {}, [1, 2], page_status=429)

    rows = a._scrape_icims("acme", "", "", 50)

    assert asked == [0]
    assert sorted(fetched) == [_job_url(1), _job_url(2)]
    assert len(rows) == 2


def test_the_flag_off_restores_a_page_per_posting(monkeypatch):
    monkeypatch.setenv("BOT_PERF_ICIMS_LISTING", "0")
    pages = {0: _listing([_card(1, "US-NC-Greensboro")], False)}
    asked, fetched = _serve(monkeypatch, pages, [1, 2])

    a._scrape_icims("acme", "", "", 50)

    assert asked == []
    assert sorted(fetched) == [_job_url(1), _job_url(2)]


def test_an_expired_platform_reads_no_listing(monkeypatch):
    monkeypatch.setattr(a, "platform_is_expired", lambda *_a, **_k: True)
    asked, _fetched = _serve(monkeypatch, {0: _listing([_card(1, "US-NY-Albany")], False)}, [1])

    a._scrape_icims("acme", "", "", 50)

    assert asked == []
