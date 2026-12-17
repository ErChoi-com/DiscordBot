"""UKG, ADP, Eightfold, Amazon, Gem, Manatal, Pinpoint, Taleo and Avature: the third ATS wave (2026-10-19).

Every response shape below was read from the live API before the scraper was
written; none of these tests touches the network. HTTP goes through
ats_service._http_get/_http_post, which the vendor module calls through the
module, so stubbing them here stubs the scrapers.

What is pinned is what would fail quietly: a paged board that pages forever
(or not at all), a later page that dead-marks a board the first page proved,
a state code read as a country, a per-posting detail fetch paid for postings
the archive already holds, and a throttled tenant lookup remembered as "no
board".
"""
from __future__ import annotations

import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from services import ats_service as A  # noqa: E402
from services import ats_vendors as V  # noqa: E402

UKG_SLUG = "recruiting2/abc1000abcd/3547e0e8-d71c-428b-82bc-92095b904467"
ADP_CID = "000c0490-cc55-4888-9ce3-84bc24843c60"
NEW = ("ukg", "adp", "eightfold", "amazon", "gem", "manatal", "pinpoint", "taleo", "avature")


def _day(offset: int = 0) -> str:
    return (date.today() - timedelta(days=offset)).isoformat()


def _epoch_ms(offset: int = 0) -> int:
    when = datetime.now(timezone.utc) - timedelta(days=offset)
    return int(when.timestamp() * 1000)


class _Resp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text
        self.headers = {}

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class _Server:
    """Answers by URL substring, first match wins, and records every call."""

    def __init__(self, routes):
        self.routes = list(routes)
        self.calls: list[tuple[str, dict | None]] = []
        self.headers: list[dict] = []

    def __call__(self, url, json=None, **kw):
        self.calls.append((url, json))
        self.headers.append(kw.get("headers") or {})
        for needle, answer in self.routes:
            if needle in url:
                return answer(url, json) if callable(answer) else answer
        return _Resp(404)

    def urls(self, needle: str = "") -> list[str]:
        return [u for u, _ in self.calls if needle in u]


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    marks: list[tuple[str, str]] = []
    monkeypatch.setattr(A, "_mark_dead", lambda p, s: marks.append((p, s)))
    monkeypatch.setattr(A, "_mark_alive", lambda *a, **k: None)
    monkeypatch.setattr(A, "_is_dead", lambda *a, **k: False)
    monkeypatch.setattr(A.time, "sleep", lambda s: None)
    monkeypatch.setattr(A, "ATS_ARCHIVE_DEDUP_ENABLED", False)
    V.EIGHTFOLD_TENANTS.clear()
    V.TALEO_PORTALS.clear()
    V.AVATURE_BOARDS.clear()
    for p in NEW:
        A.reset_refusal_breaker(p)
    yield marks
    V.EIGHTFOLD_TENANTS.clear()
    V.TALEO_PORTALS.clear()
    V.AVATURE_BOARDS.clear()
    for p in NEW:
        A.reset_refusal_breaker(p)


def _serve(monkeypatch, routes) -> _Server:
    server = _Server(routes)
    monkeypatch.setattr(A, "_http_get", server)
    monkeypatch.setattr(A, "_http_post", server)
    return server


# ── registration ─────────────────────────────────────────────────────────────


def test_every_new_platform_is_a_registered_scraper():
    for platform in NEW:
        assert platform in A.ATS_PLATFORMS
        assert A._SCRAPERS[platform] is V.SCRAPERS[platform]


def test_amazon_country_slugs_are_loaded_without_a_harvest_file(monkeypatch, tmp_path):
    monkeypatch.setattr(A, "_JBA_DIR", tmp_path)
    monkeypatch.setattr(A, "_harvest_sources", lambda: [])
    loaded = A._load_company_lists_uncached()
    assert loaded["amazon"] == list(A.AMAZON_COUNTRIES)


# ── epoch dates ──────────────────────────────────────────────────────────────


def test_epoch_seconds_and_milliseconds_read_as_the_same_instant():
    assert V.epoch_iso(1_760_000_000) == V.epoch_iso(1_760_000_000_000)
    assert V.epoch_iso(1_760_000_000).startswith("2025-10-09T08:53:20")


@pytest.mark.parametrize("bad", [None, "", "soon", 0, -5])
def test_an_unreadable_epoch_is_blank_not_1970(bad):
    assert V.epoch_iso(bad) == ""


# ── UKG ──────────────────────────────────────────────────────────────────────


def _ukg_job(i, posted, city="San Jose", state="CA", country="USA"):
    return {"Id": f"id-{i}", "Title": f"Engineer {i}", "PostedDate": posted,
            "FullTime": i % 2 == 0, "BriefDescription": "<p>Build things</p>",
            "Locations": [{"Address": {"City": city, "State": {"Code": state},
                                       "Country": {"Code": country}}}]}


def _ukg_pages(total, dates):
    def answer(_url, body):
        skip = body["opportunitySearch"]["Skip"]
        top = body["opportunitySearch"]["Top"]
        page = [_ukg_job(skip + k, dates(skip + k)) for k in range(top) if skip + k < total]
        return _Resp(200, {"opportunities": page, "totalCount": total})
    return answer


def test_ukg_posts_to_the_tenant_board_and_shapes_rows(monkeypatch):
    server = _serve(monkeypatch, [("LoadSearchResults", _ukg_pages(3, lambda i: _day(1)))])
    rows = V.scrape_ukg(UKG_SLUG, "", "", 50)

    assert len(server.calls) == 1, "a board smaller than a page is one request"
    url, body = server.calls[0]
    assert url == ("https://recruiting2.ultipro.com/ABC1000ABCD/JobBoard/"
                   "3547e0e8-d71c-428b-82bc-92095b904467/JobBoardView/LoadSearchResults")
    assert body["opportunitySearch"]["OrderBy"][0]["Value"] == "postedDateDesc"
    first = rows[0]
    assert first["job_url"].endswith("/OpportunityDetail?opportunityId=id-0")
    # The country is what stops geo reading the "CA" state code as Canada.
    assert first["location"] == "San Jose, CA, USA"
    assert first["employment_type"] == "Full-time"
    assert rows[1]["employment_type"] == "Part-time"
    assert first["description"] == "Build things"
    assert first["company"] == "ABC1000ABCD"


def test_ukg_pages_by_skip_until_the_total(monkeypatch):
    server = _serve(monkeypatch, [("LoadSearchResults", _ukg_pages(120, lambda i: _day(0)))])
    rows = V.scrape_ukg(UKG_SLUG, "", "", 0)

    skips = [body["opportunitySearch"]["Skip"] for _, body in server.calls]
    assert skips == [0, 50, 100]
    assert len(rows) == 120


def test_ukg_stops_once_a_page_ends_outside_the_write_window(monkeypatch):
    server = _serve(monkeypatch, [("LoadSearchResults",
                                   _ukg_pages(5000, lambda i: _day(0 if i < 40 else 30)))])
    rows = V.scrape_ukg(UKG_SLUG, "", "", 0)

    assert len(server.calls) == 1
    assert len(rows) == 40, "the crossing page's old rows are dropped before shaping"


def test_ukg_paging_is_capped_even_if_dates_never_go_stale(monkeypatch):
    server = _serve(monkeypatch, [("LoadSearchResults", _ukg_pages(10**6, lambda i: _day(0)))])
    V.scrape_ukg(UKG_SLUG, "", "", 0)
    assert len(server.calls) == V.UKG_MAX_PAGES


def test_ukg_404_dead_marks_only_from_the_first_page(monkeypatch, _offline):
    _serve(monkeypatch, [("LoadSearchResults", _Resp(404))])
    V.scrape_ukg(UKG_SLUG, "", "", 0)
    assert _offline == [("ukg", UKG_SLUG)]

    _offline.clear()
    first = _ukg_pages(500, lambda i: _day(0))
    _serve(monkeypatch, [("LoadSearchResults",
                          lambda u, b: first(u, b) if b["opportunitySearch"]["Skip"] == 0
                          else _Resp(404))])
    rows = V.scrape_ukg(UKG_SLUG, "", "", 0)
    assert len(rows) == 50
    assert _offline == [], "a later page's 404 is not evidence about the board"


@pytest.mark.parametrize("slug", ["recruiting2/abc/3547e0e8-d71c-428b-82bc-92095b904467",
                                  "abc1000abcd/3547e0e8-d71c-428b-82bc-92095b904467",
                                  "recruiting2|abc1000abcd|3547e0e8-d71c-428b-82bc-92095b904467"])
def test_ukg_rejects_a_malformed_slug_without_a_request(monkeypatch, slug):
    server = _serve(monkeypatch, [])
    assert V.scrape_ukg(slug, "", "", 0) == []
    assert server.calls == []


# ── ADP ──────────────────────────────────────────────────────────────────────


def _adp_job(i, posted, external=True):
    fields = [{"nameCode": {"codeValue": "ExternalJobID"}, "stringValue": f"ext-{i}"}] if external else []
    return {"itemID": f"item-{i}", "requisitionTitle": f"Nurse {i}", "postDate": posted,
            "workLevelCode": {"shortName": "Part Time"},
            "customFieldGroup": {"stringFields": fields},
            "requisitionLocations": [{"nameCode": {"shortName": "California, Santa Ana, CA, US"},
                                      "address": {"cityName": "Santa Ana",
                                                  "countrySubdivisionLevel1": {"codeValue": "CA"}}}]}


def _adp_routes(total, dates, detail=None):
    def listing(url, _body):
        skip = int(url.split("$skip=")[1])
        page = [_adp_job(skip + k, dates(skip + k)) for k in range(V.ADP_PAGE_SIZE)
                if skip + k < total]
        return _Resp(200, {"jobRequisitions": page, "meta": {"totalNumber": total}})
    return [("job-requisitions/item-", detail or _Resp(200, {"requisitionDescription": "<b>Care</b>"})),
            ("job-requisitions?", listing)]


def test_adp_rows_link_the_external_job_id_and_carry_the_country(monkeypatch):
    _serve(monkeypatch, _adp_routes(2, lambda i: _day(1) + "T10:00:00.000-04:00"))
    rows = V.scrape_adp(ADP_CID.upper(), "", "", 0)

    assert [r["job_url"] for r in rows] == [
        "https://workforcenow.adp.com/mascsr/default/mdf/recruitment/recruitment.html"
        f"?cid={ADP_CID}&jobId=ext-{i}&lang=en_US" for i in (0, 1)]
    assert rows[0]["location"] == "Santa Ana, CA, US"
    assert rows[0]["employment_type"] == "Part Time"
    assert rows[0]["description"] == "Care"
    assert rows[0]["date_posted"].startswith(_day(1))


def test_adp_falls_back_to_the_item_id_for_the_link():
    assert V._adp_url(ADP_CID, _adp_job(7, _day(0), external=False)).endswith("jobId=item-7&lang=en_US")


def test_adp_pages_until_the_total_and_stops_on_stale(monkeypatch):
    server = _serve(monkeypatch, _adp_routes(45, lambda i: _day(0)))
    V.scrape_adp(ADP_CID, "", "", 0)
    assert len(server.urls("job-requisitions?")) == 3

    server = _serve(monkeypatch, _adp_routes(10_000, lambda i: _day(0 if i < 5 else 40)))
    V.scrape_adp(ADP_CID, "", "", 0)
    assert len(server.urls("job-requisitions?")) == 1


def test_adp_reads_descriptions_only_for_postings_the_archive_lacks(monkeypatch):
    server = _serve(monkeypatch, _adp_routes(4, lambda i: _day(0)))
    monkeypatch.setattr(A, "_fresh_only",
                        lambda platform, slug, items, url_of, posted_of=None: items[:1])
    rows = V.scrape_adp(ADP_CID, "", "", 0)

    assert len(rows) == 1
    assert server.urls("job-requisitions/item-") == [
        "https://workforcenow.adp.com/mascsr/default/careercenter/public/events/staffing/"
        f"v1/job-requisitions/item-0?cid={ADP_CID}&lang=en_US&locale=en_US"]


def test_a_missing_adp_posting_detail_neither_drops_the_row_nor_kills_the_board(monkeypatch, _offline):
    _serve(monkeypatch, _adp_routes(1, lambda i: _day(0), detail=_Resp(404)))
    rows = V.scrape_adp(ADP_CID, "", "", 0)
    assert len(rows) == 1 and rows[0]["description"] == ""
    assert _offline == []


def test_adp_404_dead_marks_only_from_the_first_page(monkeypatch, _offline):
    _serve(monkeypatch, [("job-requisitions?", _Resp(404))])
    V.scrape_adp(ADP_CID, "", "", 0)
    assert _offline == [("adp", ADP_CID)]

    _offline.clear()
    routes = _adp_routes(500, lambda i: _day(0))
    listing = routes[1][1]
    _serve(monkeypatch, [routes[0], ("job-requisitions?", lambda u, b: listing(u, b)
                                     if "$skip=0" in u else _Resp(404))])
    assert len(V.scrape_adp(ADP_CID, "", "", 0)) == V.ADP_PAGE_SIZE
    assert _offline == [], "a later page's 404 is not evidence about the board"


def test_adp_rejects_a_slug_that_is_not_a_client_guid(monkeypatch):
    server = _serve(monkeypatch, [])
    assert V.scrape_adp("acme", "", "", 0) == []
    assert server.calls == []


# ── Eightfold ────────────────────────────────────────────────────────────────


def _careers_page(domain="bayer.com", brand="Bayer"):
    blob = f'{{"domain": "{domain}", "brandName": "{brand}"}}'
    return ("<html><head><title>Careers at Bayer</title></head><body>"
            f"<script>window.cfg = {blob.replace(chr(34), '&quot;')}</script></body></html>")


def _v2_page(start, count, created):
    return {"count": count, "positions": [
        {"id": 100 + start + k, "name": f"Chemist {start + k}",
         "locations": ["Saskatoon,Saskatchewan,Canada"], "t_create": created(start + k) // 1000,
         "canonicalPositionUrl": f"https://talent.bayer.com/careers/job/{100 + start + k}"}
        for k in range(V.EIGHTFOLD_PAGE_SIZE) if start + k < count]}


def _eightfold_v2(count, created, page_status=200):
    def listing(url, _body):
        start = int(url.split("start=")[1].split("&")[0])
        return _Resp(200, _v2_page(start, count, created))
    return [("/careers", _Resp(page_status, text=_careers_page())),
            ("/api/pcsx/search", _Resp(403, text='{"message": "PCSX is not enabled for this user."}')),
            ("/api/apply/v2/jobs/", _Resp(200, {"job_description": "<p>Analyse</p>"})),
            ("/api/apply/v2/jobs?", listing)]


def test_eightfold_reads_domain_brand_and_variant_from_the_careers_page(monkeypatch):
    server = _serve(monkeypatch, _eightfold_v2(3, _epoch_ms))
    rows = V.scrape_eightfold("bayer", "", "", 0)

    assert len(rows) == 3
    assert server.urls("/api/apply/v2/jobs?")[0] == (
        "https://bayer.eightfold.ai/api/apply/v2/jobs?domain=bayer.com&start=0&num=10&sort_by=timestamp")
    first = rows[0]
    assert first["company_name"] == "Bayer"
    assert first["location"] == "Saskatoon, Saskatchewan, Canada"
    # The stamp is UTC; _day() is the local date, a day behind every evening west of Greenwich.
    assert first["date_posted"].startswith(datetime.now(timezone.utc).date().isoformat())
    assert first["job_url"] == "https://talent.bayer.com/careers/job/100"
    assert first["description"] == "Analyse"


def test_eightfold_pcsx_tenants_use_the_pcsx_search_and_details(monkeypatch):
    listing = {"data": {"count": 1, "positions": [
        {"id": 7, "name": "Analyst", "locations": ["Washington,DC,USA"],
         "postedTs": _epoch_ms(0) // 1000, "positionUrl": "/careers/job/7"}]}}
    server = _serve(monkeypatch, [
        ("/careers", _Resp(200, text=_careers_page("aarp.org", "AARP"))),
        ("/api/pcsx/position_details", _Resp(200, {"data": {"jobDescription": "<p>Advocate</p>"}})),
        ("/api/pcsx/search", _Resp(200, listing))])
    rows = V.scrape_eightfold("aarp", "", "", 0)

    assert [r["job_url"] for r in rows] == ["https://aarp.eightfold.ai/careers/job/7"]
    assert rows[0]["description"] == "Advocate"
    assert server.urls("position_details")[0].endswith("position_id=7&domain=aarp.org&hl=en")


def test_eightfold_tenant_lookup_is_read_once_per_process(monkeypatch):
    server = _serve(monkeypatch, _eightfold_v2(1, _epoch_ms))
    V.scrape_eightfold("bayer", "", "", 0)
    V.scrape_eightfold("bayer", "", "", 0)
    assert len(server.urls("eightfold.ai/careers")) == 1


def test_a_throttled_tenant_lookup_is_asked_again_not_remembered(monkeypatch):
    server = _serve(monkeypatch, _eightfold_v2(1, _epoch_ms, page_status=429))
    assert V.scrape_eightfold("bayer", "", "", 0) == []
    _serve(monkeypatch, _eightfold_v2(1, _epoch_ms))
    assert len(V.scrape_eightfold("bayer", "", "", 0)) == 1
    assert len(server.urls("eightfold.ai/careers")) == 1


def test_a_tenant_page_without_a_domain_is_remembered_as_no_board(monkeypatch):
    server = _serve(monkeypatch, [("/careers", _Resp(200, text="<html>shell</html>"))])
    assert V.scrape_eightfold("retired", "", "", 0) == []
    assert V.scrape_eightfold("retired", "", "", 0) == []
    assert len(server.calls) == 1


def test_eightfold_stops_after_consecutive_stale_pages(monkeypatch):
    server = _serve(monkeypatch, _eightfold_v2(1000, lambda i: _epoch_ms(0 if i < 10 else 60)))
    V.scrape_eightfold("bayer", "", "", 0)
    assert len(server.urls("/api/apply/v2/jobs?")) == 1 + V.EIGHTFOLD_STALE_PAGES


def test_eightfold_dead_marks_from_the_careers_page_never_the_api(monkeypatch, _offline):
    _serve(monkeypatch, [("/careers", _Resp(404))])
    assert V.scrape_eightfold("gone", "", "", 0) == []
    assert _offline == [("eightfold", "gone")]

    _offline.clear()
    routes = _eightfold_v2(1, _epoch_ms)
    _serve(monkeypatch, routes[:2] + [("/api/apply/v2/jobs?", _Resp(404))])
    assert V.scrape_eightfold("bayer", "", "", 0) == []
    assert _offline == [], "the API 404s a wrong domain parameter too"


def test_a_throttled_careers_page_does_not_dead_mark(monkeypatch, _offline):
    _serve(monkeypatch, _eightfold_v2(1, _epoch_ms, page_status=429))
    V.scrape_eightfold("bayer", "", "", 0)
    assert _offline == []


# ── the write window ─────────────────────────────────────────────────────────
# _fresh_only drops what the archive holds, and the archive never holds a
# posting older than its window: without the pre-filter every such posting is
# a detail request on every cycle.


def test_adp_requests_no_detail_for_a_posting_outside_the_window(monkeypatch):
    server = _serve(monkeypatch, _adp_routes(3, lambda i: _day(0 if i == 0 else 30)))
    rows = V.scrape_adp(ADP_CID, "", "", 0)
    assert [r["title"] for r in rows] == ["Nurse 0"]
    assert server.urls("job-requisitions/item-") == [
        "https://workforcenow.adp.com/mascsr/default/careercenter/public/events/staffing/"
        f"v1/job-requisitions/item-0?cid={ADP_CID}&lang=en_US&locale=en_US"]


def test_adp_requests_no_detail_for_an_undated_posting(monkeypatch):
    server = _serve(monkeypatch, _adp_routes(1, lambda i: ""))
    V.scrape_adp(ADP_CID, "", "", 0)
    assert server.urls("job-requisitions/item-") == []


def test_eightfold_requests_no_detail_for_old_or_undated_positions(monkeypatch):
    server = _serve(monkeypatch, _eightfold_v2(
        3, lambda i: [_epoch_ms(0), _epoch_ms(30), 0][i % 3]))
    rows = V.scrape_eightfold("bayer", "", "", 0)
    assert len(rows) == 2, "the old position is dropped; the undated one is left to merge"
    assert server.urls("/api/apply/v2/jobs/") == [
        "https://bayer.eightfold.ai/api/apply/v2/jobs/100?domain=bayer.com"]


def test_adp_keeps_paging_past_a_stale_row_on_a_page_that_is_not_newest_first(monkeypatch):
    # Old rows mixed into the first page: the last one being old says nothing
    # about the next page unless the page is in date order.
    server = _serve(monkeypatch, _adp_routes(
        45, lambda i: _day(30 if i % 2 else 0) if i < 20 else _day(0)))
    rows = V.scrape_adp(ADP_CID, "", "", 0)
    assert len(server.urls("job-requisitions?")) == 3
    assert len(rows) == 10 + 25


def test_newest_first_ignores_undated_rows():
    rows = [{"d": _day(0)}, {"d": ""}, {"d": _day(3)}, {"d": "soon"}, {"d": _day(9)}]
    assert V._newest_first(rows, lambda j: j["d"])
    assert not V._newest_first(rows[::-1], lambda j: j["d"])


def test_amazon_and_gem_drop_rows_outside_the_window(monkeypatch):
    old = (date.today() - timedelta(days=30)).strftime("%B %d, %Y")
    new = date.today().strftime("%B %d, %Y")
    _serve(monkeypatch, _amazon_routes(4, lambda i: new if i < 3 else old))
    assert len(V.scrape_amazon("CAN", "", "", 0)) == 3

    posts = [{"title": f"Dev {i}", "absolute_url": f"https://jobs.gem.com/acme/{i}",
              "first_published_at": _day(30 if i else 0) + "T00:00:00Z"} for i in range(3)]
    _serve(monkeypatch, [("api.gem.com", _Resp(200, posts))])
    assert [r["title"] for r in V.scrape_gem("acme", "", "", 0)] == ["Dev 0"]


# ── Amazon ───────────────────────────────────────────────────────────────────


def _amazon_page(offset, hits, posted):
    return {"hits": hits, "jobs": [
        {"title": f"SDE {offset + k}", "normalized_location": "Toronto, Ontario, CAN",
         "job_path": f"/en/jobs/{offset + k}/sde", "posted_date": posted(offset + k),
         "description": "Build", "basic_qualifications": "Code", "preferred_qualifications": "",
         "job_schedule_type": "full-time", "is_intern": offset + k == 0}
        for k in range(V.AMAZON_PAGE_SIZE) if offset + k < hits]}


def _amazon_routes(hits, posted):
    def answer(url, _body):
        return _Resp(200, _amazon_page(int(url.split("offset=")[1].split("&")[0]), hits, posted))
    return [("amazon.jobs/en/search.json", answer)]


def test_amazon_filters_by_country_and_shapes_rows(monkeypatch):
    stamp = (date.today()).strftime("%B %d, %Y")
    server = _serve(monkeypatch, _amazon_routes(2, lambda i: stamp))
    rows = V.scrape_amazon("can", "", "", 0)

    assert "normalized_country_code%5B%5D=CAN" in server.calls[0][0]
    assert "sort=recent" in server.calls[0][0]
    assert rows[0]["job_url"] == "https://www.amazon.jobs/en/jobs/0/sde"
    assert rows[0]["employment_type"] == "Internship"
    assert rows[1]["employment_type"] == "Full Time"
    assert rows[0]["date_posted"] == _day(0)
    assert rows[0]["company_name"] == "Amazon"
    assert "Code" in rows[0]["description"]


def test_amazon_stops_after_consecutive_stale_pages(monkeypatch):
    old = (date.today() - timedelta(days=30)).strftime("%B %d, %Y")
    new = date.today().strftime("%B %d, %Y")
    server = _serve(monkeypatch, _amazon_routes(9000, lambda i: new if i < 100 else old))
    V.scrape_amazon("USA", "", "", 0)
    assert len(server.calls) == 1 + V.AMAZON_STALE_PAGES


def test_a_country_code_is_never_dead_marked(monkeypatch, _offline):
    _serve(monkeypatch, [("amazon.jobs", _Resp(404))])
    assert V.scrape_amazon("USA", "", "", 0) == []
    assert _offline == []


# ── Gem and Manatal ──────────────────────────────────────────────────────────


def test_gem_shapes_the_whole_board(monkeypatch):
    _serve(monkeypatch, [("api.gem.com/job_board/v0/11x-ai/job_posts/", _Resp(200, [
        {"title": "AE", "absolute_url": "https://jobs.gem.com/11x-ai/x", "first_published_at": _day(2),
         "location": {"name": "London, United Kingdom"}, "content_plain": "Sell",
         "employment_type": "full_time"}]))])
    rows = V.scrape_gem("11x-ai", "", "", 0)
    assert rows[0]["location"] == "London, United Kingdom"
    assert rows[0]["employment_type"] == "Full Time"
    assert rows[0]["description"] == "Sell"


def _manatal_page(n, next_url):
    return _Resp(200, {"count": 99, "next": next_url, "results": [
        {"position_name": f"Analyst {n}", "hash": f"H{n}", "description": "<p>x</p>",
         "city": "Edmonton", "state": "AB", "country": "Canada", "contract_details": "full_time"}]})


def test_manatal_follows_next_onto_the_core_api_host(monkeypatch):
    server = _serve(monkeypatch, [
        ("page=2", _manatal_page(2, None)),
        ("career-page/acme/jobs/", _manatal_page(1, "https://core.api.manatal.com/open/v3/career-page/acme/jobs/?page=2"))])
    rows = V.scrape_manatal("acme", "", "", 0)
    assert [r["job_url"] for r in rows] == ["https://www.careers-page.com/acme/job/H1",
                                            "https://www.careers-page.com/acme/job/H2"]
    assert rows[0]["location"] == "Edmonton, AB, Canada"
    assert rows[0]["date_posted"] == ""
    assert len(server.calls) == 2


@pytest.mark.parametrize("next_url", [
    "https://evil.example/open/v3/career-page/acme/jobs/?page=2",
    "https://api.manatal.com.evil.example/open/v3/career-page/acme/jobs/?page=2",
    "https://core.api.manatal.com/open/v3/career-page/other-board/jobs/?page=2",
    "http://core.api.manatal.com/open/v3/career-page/acme/jobs/?page=2",
])
def test_manatal_does_not_follow_a_next_link_off_this_board(monkeypatch, next_url):
    server = _serve(monkeypatch, [("career-page/acme/jobs/", _manatal_page(1, next_url))])
    V.scrape_manatal("acme", "", "", 0)
    assert len(server.calls) == 1


def test_undated_manatal_postings_survive_the_archive_write_window():
    from services.jba import merge_data as M
    now = datetime.now(timezone.utc).isoformat()
    assert M._is_fresh_enough({"_source_site": "manatal", "date_posted": ""}, now)
    assert not M._is_fresh_enough({"_source_site": "gem", "date_posted": ""}, now)


# ── Pinpoint ─────────────────────────────────────────────────────────────────


PINPOINT_FEED = "https://actica.pinpointhq.com/postings.json"


def _pinpoint_job(i=1, **over):
    # Keys and values as postings.json served them on 2026-10-19.
    job = {"id": str(i), "title": f"Consultant {i}",
           "url": f"https://actica.pinpointhq.com/en/postings/{i}",
           "description": "<p>Join us</p>",
           "key_responsibilities": "<ul><li>Advise</li></ul>",
           "key_responsibilities_header": "What you'll do",
           "skills_knowledge_expertise": "<p>Python</p>",
           "skills_knowledge_expertise_header": "Skills & experience",
           "benefits": "<p>Pension</p>", "benefits_header": "Benefits",
           "employment_type": "permanent_full_time",
           "employment_type_text": "Permanent - Full Time",
           "workplace_type": "hybrid",
           "location": {"city": "Guildford", "province": "Surrey", "name": "Head Office"}}
    job.update(over)
    return job


def test_pinpoint_shapes_the_whole_board(monkeypatch):
    server = _serve(monkeypatch, [(PINPOINT_FEED, _Resp(200, {"data": [_pinpoint_job()]}))])
    rows = V.scrape_pinpoint("Actica", "", "", 0)
    assert server.urls() == [PINPOINT_FEED]
    row = rows[0]
    assert row["title"] == "Consultant 1"
    assert row["job_url"] == "https://actica.pinpointhq.com/en/postings/1"
    assert row["location"] == "Guildford, Surrey"
    assert row["employment_type"] == "Permanent - Full Time"
    assert row["date_posted"] == ""
    # Every section, in the board's order, each under the tenant's heading.
    body = row["description"]
    marks = ["Join us", "What you'll do", "Advise", "Skills & experience", "Python",
             "Benefits", "Pension"]
    assert all(m in body for m in marks), body
    assert [body.index(m) for m in marks] == sorted(body.index(m) for m in marks)


def test_pinpoint_headers_are_escaped_and_empty_sections_skipped():
    body = V._pinpoint_body(_pinpoint_job(
        key_responsibilities_header="<script>x</script>", benefits="",
        skills_knowledge_expertise_header=""))
    assert "<script>" not in body and "&lt;script&gt;" in body
    assert "<h3>Benefits</h3>" not in body
    assert body.count("<h3>") == 1


def test_pinpoint_employment_type_falls_back_to_the_code(monkeypatch):
    _serve(monkeypatch, [(PINPOINT_FEED, _Resp(200, {"data": [
        _pinpoint_job(employment_type_text=None)]}))])
    assert V.scrape_pinpoint("actica", "", "", 0)[0]["employment_type"] == "Permanent Full Time"


@pytest.mark.parametrize(("location", "workplace", "expected"), [
    ({"city": "Guildford", "province": "Surrey", "name": "Head Office"}, "onsite", "Guildford, Surrey"),
    # Tenants fill both fields with one place.
    ({"city": "Portugal", "province": "portugal", "name": "Lisbon office"}, "onsite", "Portugal"),
    ({"city": "", "province": "", "name": "Tremont Library"}, "onsite", "Tremont Library"),
    ({"city": "London", "province": "", "name": "HQ"}, "remote", "London, Remote"),
    ({"city": "", "province": "", "name": "Remote - UK"}, "remote", "Remote - UK"),
    (None, "remote", "Remote"),
    (None, "hybrid", ""),
])
def test_pinpoint_location(location, workplace, expected):
    assert V._pinpoint_location({"location": location, "workplace_type": workplace}) == expected


def test_a_pinpoint_feed_of_the_wrong_shape_yields_nothing(monkeypatch):
    _serve(monkeypatch, [(PINPOINT_FEED, _Resp(200, [_pinpoint_job()]))])
    assert V.scrape_pinpoint("actica", "", "", 0) == []


def test_a_missing_pinpoint_tenant_is_dead_marked(monkeypatch, _offline):
    _serve(monkeypatch, [(PINPOINT_FEED, _Resp(404))])
    assert V.scrape_pinpoint("actica", "", "", 0) == []
    assert _offline == [("pinpoint", "actica")]


@pytest.mark.parametrize("slug", ["", "-actica", "actica.evil.example", "a/b", "acme corp"])
def test_a_slug_that_is_not_a_hostname_label_is_never_requested(monkeypatch, slug):
    server = _serve(monkeypatch, [])
    assert V.scrape_pinpoint(slug, "", "", 0) == []
    assert server.calls == []


def test_undated_pinpoint_postings_survive_the_archive_write_window():
    from services.jba import merge_data as M
    now = datetime.now(timezone.utc).isoformat()
    assert M._is_fresh_enough({"_source_site": "pinpoint", "date_posted": ""}, now)


# ── Taleo ────────────────────────────────────────────────────────────────────

# Shapes from hdr/ex and hyatt/10880 as served 2026-10-19: the section page
# names the portal in a script, and the search answers rows of unlabelled
# columns the tenant chose.
TALEO_PAGE = "https://hdr.taleo.net/careersection/ex/jobsearch.ftl?lang=en"
TALEO_SEARCH = "careersection/rest/jobboard/searchjobs"
TALEO_SECTION_HTML = '<html><script>var u="/careersection/ex/x.ftl?portal=101430233&lang=en";</script>'
TALEO_UNAVAILABLE = ('<title>Career Section Unavailable</title>'
                     '<span id="maintenanceTitle">Career Section Unavailable</span>')


def _taleo_day(offset: int = 0) -> str:
    return (date.today() - timedelta(days=offset)).strftime("%b %d, %Y")


def _taleo_row(i=1, posted=None, places=('United States-Nevada-Las Vegas',)):
    import json
    return {"jobId": str(1000 + i), "contestNo": f"R{i}", "linkedColumn": 0, "locationsColumns": [1],
            "column": [f"Engineer {i}", json.dumps(list(places)), posted or _taleo_day()]}


def _taleo_search(rows, total=None):
    return _Resp(200, {"requisitionList": rows, "pagingData": {"totalCount": len(rows) if total is None else total}})


def _html(status=200, text="", url=None):
    resp = _Resp(status, text=text)
    resp.url = url
    return resp


def _paged(pages, total):
    """Search answers page N (1-based) from *pages*."""
    def answer(_url, body):
        return _taleo_search(pages[body["pageNo"] - 1], total)
    return answer


def test_taleo_reads_the_portal_then_searches_newest_first_with_a_time_zone(monkeypatch, _offline):
    server = _serve(monkeypatch, [("jobsearch.ftl", _html(text=TALEO_SECTION_HTML)),
                                  (TALEO_SEARCH, _taleo_search([_taleo_row()]))])
    rows = V.scrape_taleo("hdr/ex", "", "", 0)
    assert server.urls()[:2] == [TALEO_PAGE, "https://hdr.taleo.net/careersection/rest/jobboard/"
                                             "searchjobs?lang=en&portal=101430233"]
    _, body = server.calls[1]
    assert body["pageNo"] == 1
    assert body["sortingSelection"] == {"sortBySelectionParam": "1", "ascendingSortingOrder": "false"}
    # Without it the search answers 200 with an error page, not JSON.
    assert server.headers[1]["tz"] == "GMT+00:00"
    row, = rows
    assert row["title"] == "Engineer 1"
    assert row["company"] == "hdr"
    assert row["location"] == "Las Vegas, Nevada, United States"
    assert row["date_posted"].startswith(date.today().isoformat())
    assert row["job_url"] == "https://hdr.taleo.net/careersection/ex/jobdetail.ftl?lang=en&job=1001"
    assert _offline == []


def test_taleo_reads_a_sections_portal_once_per_process(monkeypatch):
    server = _serve(monkeypatch, [("jobsearch.ftl", _html(text=TALEO_SECTION_HTML)),
                                  (TALEO_SEARCH, _taleo_search([_taleo_row()]))])
    V.scrape_taleo("hdr/ex", "", "", 0)
    V.scrape_taleo("hdr/ex", "", "", 0)
    assert len(server.urls("jobsearch.ftl")) == 1
    assert len(server.urls(TALEO_SEARCH)) == 2


def test_the_time_zone_header_survives_a_retry(monkeypatch):
    answers = iter([_Resp(503), _taleo_search([_taleo_row()])])
    server = _serve(monkeypatch, [("jobsearch.ftl", _html(text=TALEO_SECTION_HTML)),
                                  (TALEO_SEARCH, lambda _u, _b: next(answers))])
    assert len(V.scrape_taleo("hdr/ex", "", "", 0)) == 1
    searched = [h for (url, _), h in zip(server.calls, server.headers) if TALEO_SEARCH in url]
    assert [h.get("tz") for h in searched] == ["GMT+00:00", "GMT+00:00"]


@pytest.mark.parametrize(("answer", "why"), [
    (_html(404), "404"),
    # Even a page that carries a portal: the search would go to the wrong host.
    (_html(text=TALEO_SECTION_HTML, url="https://careers.example.com/jobs"), "redirected off taleo.net"),
    (_html(text="<html>legacy section, no REST search</html>"), "no portal"),
    # Byte-identical for a section that never existed (hdr/nosuchsection).
    (_html(text=TALEO_UNAVAILABLE), "Career Section Unavailable"),
])
def test_a_section_with_no_portal_is_dead_marked_without_a_search(monkeypatch, _offline, answer, why):
    server = _serve(monkeypatch, [("jobsearch.ftl", answer)])
    assert V.scrape_taleo("hdr/ex", "", "", 0) == [], why
    assert _offline == [("taleo", "hdr/ex")], why
    assert server.urls(TALEO_SEARCH) == [], why


@pytest.mark.parametrize("answer", [_html(503), _html(403), ConnectionError("reset")])
def test_a_section_page_that_did_not_answer_is_asked_again_and_never_marked(monkeypatch, _offline, answer):
    def page(_url, _body):
        if isinstance(answer, Exception):
            raise answer
        return answer
    server = _serve(monkeypatch, [("jobsearch.ftl", page)])
    assert V.scrape_taleo("hdr/ex", "", "", 0) == []
    assert V.scrape_taleo("hdr/ex", "", "", 0) == []
    assert len(server.urls("jobsearch.ftl")) == 2
    assert _offline == []


def test_a_fleet_of_portal_less_sections_stops_dead_marking_past_the_floor(monkeypatch, _offline):
    # A maintenance window serves every section the page a missing one gets.
    _serve(monkeypatch, [("jobsearch.ftl", _html(text=TALEO_UNAVAILABLE))])
    for i in range(V.TALEO_ABSENT_FLOOR + 3):
        V.scrape_taleo(f"tenant{i}/ex", "", "", 0)
    assert len(_offline) == V.TALEO_ABSENT_FLOOR


def test_portal_less_sections_are_marked_while_answering_sections_outnumber_them(monkeypatch, _offline):
    def page(url, _body):
        return _html(text=TALEO_SECTION_HTML if "/careersection/ex/" in url else "<html></html>")
    _serve(monkeypatch, [("jobsearch.ftl", page), (TALEO_SEARCH, _taleo_search([]))])
    for i in range(V.TALEO_ABSENT_FLOOR + 5):
        V.scrape_taleo(f"live{i}/ex", "", "", 0)
    for i in range(V.TALEO_ABSENT_FLOOR + 3):
        V.scrape_taleo(f"gone{i}/old", "", "", 0)
    assert len(_offline) == V.TALEO_ABSENT_FLOOR + 3


def test_a_search_that_failed_on_page_one_rereads_the_portal_next_time(monkeypatch, _offline):
    searches = iter([_Resp(500), _taleo_search([_taleo_row()])])
    server = _serve(monkeypatch, [("jobsearch.ftl", _html(text=TALEO_SECTION_HTML)),
                                  (TALEO_SEARCH, lambda _u, _b: next(searches))])
    assert V.scrape_taleo("hdr/ex", "", "", 0) == []
    assert len(V.scrape_taleo("hdr/ex", "", "", 0)) == 1
    assert len(server.urls("jobsearch.ftl")) == 2
    assert _offline == []


@pytest.mark.parametrize(("sizes", "total", "max_jobs", "searched", "kept"), [
    ((25, 25, 10), 60, 0, [1, 2, 3], 60),
    # The total reached on a full page: the next page would be empty.
    ((25, 25, 25), 50, 0, [1, 2], 50),
    # A short page is the last, whatever the total claims.
    ((25, 10, 25), 10_000, 0, [1, 2], 35),
    ((25, 25, 25), 10_000, 5, [1], 5),
])
def test_a_dated_board_pages_until_its_end(monkeypatch, sizes, total, max_jobs, searched, kept):
    size = V.TALEO_PAGE_SIZE
    pages = [[_taleo_row(p * size + i) for i in range(n)] for p, n in enumerate(sizes)]
    server = _serve(monkeypatch, [("jobsearch.ftl", _html(text=TALEO_SECTION_HTML)),
                                  (TALEO_SEARCH, _paged(pages, total))])
    assert len(V.scrape_taleo("hdr/ex", "", "", max_jobs)) == kept
    assert [body["pageNo"] for url, body in server.calls if TALEO_SEARCH in url] == searched


def test_a_later_page_that_404s_keeps_the_rows_and_marks_nothing(monkeypatch, _offline):
    size = V.TALEO_PAGE_SIZE
    first = [_taleo_row(i) for i in range(size)]
    _serve(monkeypatch, [("jobsearch.ftl", _html(text=TALEO_SECTION_HTML)),
                         (TALEO_SEARCH, lambda _u, body: _taleo_search(first, 500) if body["pageNo"] == 1
                          else _Resp(404))])
    assert len(V.scrape_taleo("hdr/ex", "", "", 0)) == size
    assert _offline == []


def test_a_dated_board_pages_no_deeper_than_the_cap(monkeypatch):
    size = V.TALEO_PAGE_SIZE
    pages = [[_taleo_row(p * size + i) for i in range(size)] for p in range(V.TALEO_MAX_PAGES + 2)]
    server = _serve(monkeypatch, [("jobsearch.ftl", _html(text=TALEO_SECTION_HTML)),
                                  (TALEO_SEARCH, _paged(pages, 10_000))])
    V.scrape_taleo("hdr/ex", "", "", 0)
    assert len(server.urls(TALEO_SEARCH)) == V.TALEO_MAX_PAGES


def test_a_dated_board_stops_at_the_first_page_that_ends_stale(monkeypatch):
    size = V.TALEO_PAGE_SIZE
    first = [_taleo_row(i, _taleo_day(i)) for i in range(size)]  # today back to 24 days ago
    pages = [first, [_taleo_row(size + i, _taleo_day(30)) for i in range(size)]]
    server = _serve(monkeypatch, [("jobsearch.ftl", _html(text=TALEO_SECTION_HTML)),
                                  (TALEO_SEARCH, _paged(pages, 500))])
    rows = V.scrape_taleo("hdr/ex", "", "", 0)
    assert len(server.urls(TALEO_SEARCH)) == 1
    # Only what the archive's write window could still take.
    assert len(rows) == V.FRESH_DAYS + 1


def test_a_stale_last_row_ends_paging_only_on_a_newest_first_page(monkeypatch):
    size = V.TALEO_PAGE_SIZE
    second = [_taleo_row(size + i, _taleo_day(30 if i in (0, size - 1) else 0)) for i in range(size)]
    pages = [[_taleo_row(i) for i in range(size)], second, [_taleo_row(2 * size)]]
    server = _serve(monkeypatch, [("jobsearch.ftl", _html(text=TALEO_SECTION_HTML)),
                                  (TALEO_SEARCH, _paged(pages, 500))])
    V.scrape_taleo("hdr/ex", "", "", 0)
    assert len(server.urls(TALEO_SEARCH)) == 3

def test_an_undated_board_is_read_only_a_couple_of_pages_deep(monkeypatch):
    size = V.TALEO_PAGE_SIZE
    pages = [[{**_taleo_row(p * size + i), "column": [f"Job {p * size + i}", "[]", "R-1"]}
              for i in range(size)] for p in range(V.TALEO_MAX_PAGES)]
    server = _serve(monkeypatch, [("jobsearch.ftl", _html(text=TALEO_SECTION_HTML)),
                                  (TALEO_SEARCH, _paged(pages, 10_000))])
    rows = V.scrape_taleo("hdr/ex", "", "", 0)
    assert len(server.urls(TALEO_SEARCH)) == V.TALEO_UNDATED_PAGES
    assert {r["date_posted"] for r in rows} == {""}


def test_a_tenant_section_listing_another_sections_postings_is_skipped(monkeypatch):
    def page(url, _body):
        return _html(text=TALEO_SECTION_HTML.replace("101430233", "7" if "/goazc/" in url else "8"))
    server = _serve(monkeypatch, [("jobsearch.ftl", page), (TALEO_SEARCH, _taleo_search([_taleo_row()]))])
    assert len(V.scrape_taleo("hyatt/10880", "", "", 0)) == 1
    assert V.scrape_taleo("hyatt/goazc", "", "", 0) == []
    # The first section keeps its board, cycle after cycle, and another
    # tenant's identical page is its own board.
    assert len(V.scrape_taleo("hyatt/10880", "", "", 0)) == 1
    assert len(V.scrape_taleo("hdr/ex", "", "", 0)) == 1
    assert len(server.urls(TALEO_SEARCH)) == 4


def test_sections_of_one_size_with_other_postings_are_each_read(monkeypatch):
    def search(url, _body):
        offset = 50 if "portal=7" in url else 0
        return _taleo_search([_taleo_row(offset + i) for i in range(3)], 3)

    def page(url, _body):
        return _html(text=TALEO_SECTION_HTML.replace("101430233", "7" if "/goazc/" in url else "8"))
    _serve(monkeypatch, [("jobsearch.ftl", page), (TALEO_SEARCH, search)])
    assert len(V.scrape_taleo("hyatt/10880", "", "", 0)) == 3
    assert len(V.scrape_taleo("hyatt/goazc", "", "", 0)) == 3

@pytest.mark.parametrize("slug", ["", "hdr", "HDR/ex", "hdr/ex/2", "hdr/.x", "hdr/a b",
                                  "hdr.evil.example/ex", "-hdr/ex"])
def test_a_slug_that_is_not_tenant_and_section_is_never_requested(monkeypatch, slug):
    server = _serve(monkeypatch, [])
    assert V.scrape_taleo(slug, "", "", 0) == []
    assert server.calls == []


def _dating_page(*columns):
    """Rows whose columns are the given value lists, title first."""
    return [{"linkedColumn": 0, "locationsColumns": [], "column": [f"Job {i}", *values]}
            for i, values in enumerate(zip(*columns))]


@pytest.mark.parametrize(("columns", "expected"), [
    ((["Oct 18, 2025", "Oct 18, 2025", "Sep 30, 2025"],), (1, "%b %d, %Y")),
    ((["11/Nov/2025", "02/Oct/2025"],), (1, "%d/%b/%Y")),
    # Day-first is the only reading of 25/09: the column says so itself.
    ((["25/09/2025", "24/09/2025"],), (1, "%d/%m/%Y")),
    # Both readings parse and both descend, to different days: no answer.
    ((["11/12/2025", "10/12/2025"],), None),
    # A closing date is in the future; the posting date is the next column.
    ((["Dec 31, 2099", "Dec 30, 2099"], ["Oct 02, 2025", "Oct 01, 2025"]), (2, "%b %d, %Y")),
    # A rising column is not newest-first, so not the sort key.
    ((["Oct 01, 2025", "Oct 02, 2025"],), None),
    # Every value must read, not most of them.
    ((["Oct 02, 2025", "ASAP"],), None),
    ((["R-1001", "R-1000"],), None),
])
def test_the_date_column_is_the_one_only_a_posting_date_could_be(columns, expected):
    assert V._taleo_dating(_dating_page(*columns)) == expected


def test_the_title_and_location_columns_are_never_read_as_dates():
    page = [{"linkedColumn": 0, "locationsColumns": [1], "column": ["Oct 02, 2025", "Oct 01, 2025"]},
            {"linkedColumn": 0, "locationsColumns": [1], "column": ["Oct 01, 2025", "Sep 30, 2025"]}]
    assert V._taleo_dating(page) is None
    assert V._taleo_dating([]) is None


@pytest.mark.parametrize(("raw", "expected"), [
    ("US-TX-San Antonio", "San Antonio, TX, US"),
    ("United States-Nevada-Las Vegas", "Las Vegas, Nevada, United States"),
    ("United Kingdom-Scotland-Glasgow", "Glasgow, Scotland, United Kingdom"),
    ("Canada-Ontario-Toronto", "Toronto, Ontario, Canada"),
    ("Canada-Toronto", "Toronto, Canada"),
    ("US-NC-Winston-Salem", "Winston-Salem, NC, US"),
    ("NL-NH-Amsterdam", "Amsterdam, NH, NL"),
    ("Massachusetts-Quincy", "Quincy, Massachusetts"),
    ("ON-Toronto", "Toronto, ON"),
    # The separator inside a city name stays where it was.
    ("North Carolina-Winston-Salem", "Winston-Salem, North Carolina"),
    # Free text opening on neither a country nor a region is left alone.
    ("LAS VEGAS-HRU HUMAN RESOURCES UNIT", "LAS VEGAS-HRU HUMAN RESOURCES UNIT"),
    ("Germany-", "Germany-"),
    ("Remote", "Remote"),
])
def test_a_taleo_location_hierarchy_reads_narrowest_first(raw, expected):
    assert V._taleo_place(raw) == expected


def test_a_row_lists_at_most_three_distinct_places():
    import json
    row = {"locationsColumns": [1, 2], "column": [
        "Job", json.dumps(["US-TX-Austin", "US-TX-Austin", "US-CA-San Jose"]),
        json.dumps(["US-NY-New York", "US-WA-Seattle"])]}
    assert V._taleo_location(row) == "Austin, TX, US; San Jose, CA, US; New York, NY, US"
    assert V._taleo_location({"locationsColumns": [1], "column": ["Job", "Toronto"]}) == "Toronto"
    assert V._taleo_location({"column": ["Job"]}) == ""


TALEO_DETAIL = ('<input type="hidden" id="initialHistory" name="initialHistory" value="'
                '1001!|!!*!%3Cp%3EBuild things%3C%2Fp%3E!|!!*!%3Cp%3EBuild things%3C%2Fp%3E!|!'
                'R-1001!|!!*!%3Cul%3E%3Cli%3EHours\\: 9 to 5%3C%2Fli%3E%3C%2Ful%3E!|!" />')


def test_the_posting_body_is_the_rich_text_parts_of_the_detail_history():
    text = V._taleo_detail_text(TALEO_DETAIL)
    # The plain parts (the job number, the requisition id) are not body text.
    assert text == V.A._html_to_text("<p>Build things</p>\n<ul><li>Hours: 9 to 5</li></ul>")
    assert text.count("Build things") == 1
    assert "Hours: 9 to 5" in text
    assert V._taleo_detail_text("<html>no history</html>") == ""


def test_a_taleo_description_is_its_detail_page_and_a_missing_one_never_marks(monkeypatch, _offline):
    server = _serve(monkeypatch, [("jobsearch.ftl", _html(text=TALEO_SECTION_HTML)),
                                  (TALEO_SEARCH, _taleo_search([_taleo_row(1), _taleo_row(2)])),
                                  ("job=1001", _html(text=TALEO_DETAIL))])
    rows = V.scrape_taleo("hdr/ex", "", "", 0)
    describe = rows[0]["description"]
    assert "Build things" in (describe() if callable(describe) else describe)
    describe = rows[1]["description"]
    assert (describe() if callable(describe) else describe) == ""  # its detail page 404s
    assert server.urls("jobdetail.ftl") == [rows[0]["job_url"], rows[1]["job_url"]]
    assert _offline == []


def test_taleo_ids_key_a_posting_across_a_tenants_sections():
    from services.jba import merge_data as M
    url = "https://hyatt.taleo.net/careersection/{}/jobdetail.ftl?lang=en&job={}"
    assert M._ats_job_id({"job_url": url.format("10880", "123")}) == "taleo:hyatt.taleo.net:123"
    assert M._dedup_key({"job_url": url.format("goazc", "123")}) == "ats:taleo:hyatt.taleo.net:123"
    assert M._ats_job_id({"job_url": url.format("10880", "abc")}) is None
    assert M._ats_job_id({"job_url": "https://hyatt.taleo.net/careersection/10880/jobsearch.ftl?job=1"}) is None
    assert M._ats_job_id({"job_url": "https://evil.example/careersection/x/jobdetail.ftl?job=1"}) is None


def test_undated_taleo_postings_survive_the_archive_write_window():
    from services.jba import merge_data as M
    now = datetime.now(timezone.utc).isoformat()
    assert M._is_fresh_enough({"_source_site": "taleo", "date_posted": ""}, now)


# ── Avature ──────────────────────────────────────────────────────────────────

# Shapes from bloomberg/careers, xerox/careers, nva/jobs, baufest/jobs and
# transcom/careers as served 2026-10-19: HTML only, one article per posting,
# linked to /JobDetail/<title slug>/<id> by its title and again by "Apply".
AVATURE_HOME = "https://bloomberg.avature.net/careers/SearchJobs/"
AVATURE_DETAIL = ('<html><body><header><nav>Home Jobs</nav></header><div>Similar jobs</div><main><h1>Analyst</h1>'
                  '<script>var x = 1;</script><div class="article__content">Build models.</div>'
                  '<form><button>Apply now</button></form></main><footer>Privacy</footer></body></html>')


def _avature_row(i):
    url = f"https://bloomberg.avature.net/careers/JobDetail/Role-{i}/{i}"
    return (f'<article><h3><a class="link" href="{url}"> Role {i} </a></h3>'
            f'<div><span class="list-item-location">City {i}, United Kingdom</span></div>'
            f'<div><a class="button" href="{url}"> Apply </a>'
            f'<a href="https://bloomberg.avature.net/careers/SaveJob?jobId={i}"> Save </a></div></article>')


def _avature_board(pages, final=None, row=_avature_row):
    """Answers page N of *pages* by jobOffset; past the end, a page of no rows,
    as Avature does. The first request lands on *final* when given."""
    size = len(pages[0])

    def answer(url, _body):
        offset = int(url.split("jobOffset=")[1]) if "jobOffset=" in url else 0
        ids = pages[offset // size] if offset // size < len(pages) else []
        page = ('<html><head><meta property="og:site_name" content="Bloomberg" /></head><body>'
                + "".join(row(i) for i in ids) + "</body></html>")
        return _html(text=page, url=final if final and "jobOffset=" not in url else url)
    return answer


def _offsets(server):
    return [int(u.split("jobOffset=")[1]) if "jobOffset=" in u else 0 for u in server.urls("SearchJobs")]


def _pairs(count, first=1):
    return [[first + 2 * k, first + 2 * k + 1] for k in range(count)]


def test_avature_reads_the_board_until_a_short_page_and_shapes_rows(monkeypatch, _offline):
    server = _serve(monkeypatch, [("SearchJobs", _avature_board([[1, 2, 3], [4, 5, 6], [7]]))])
    rows = V.scrape_avature("bloomberg/careers", "", "", 0)
    # Page one's length is the page size the tenant fixed.
    assert server.urls("SearchJobs") == [AVATURE_HOME, AVATURE_HOME + "?jobOffset=3",
                                         AVATURE_HOME + "?jobOffset=6"]
    assert server.headers[0]["Accept"] == "text/html"
    # The "Apply" link to the same posting is not a second row.
    assert [r["title"] for r in rows] == [f"Role {i}" for i in range(1, 8)]
    row = rows[0]
    assert row["company"] == "bloomberg"
    assert row["company_name"] == "Bloomberg"
    # Each row's place is its own, read from its title link on, not its Apply link.
    assert [r["location"] for r in rows] == [f"City {i}, United Kingdom" for i in range(1, 8)]
    assert row["job_url"] == "https://bloomberg.avature.net/careers/JobDetail/Role-1/1"
    assert row["date_posted"] == ""
    assert _offline == []


def test_avature_reads_the_top_then_a_window_that_walks_the_board_and_wraps(monkeypatch):
    server = _serve(monkeypatch, [("SearchJobs", _avature_board(_pairs(10)))])
    cycles, reached = [], set()
    for _ in range(5):
        server.calls.clear()
        rows = V.scrape_avature("bloomberg/careers", "", "", 0)
        cycles.append(_offsets(server))
        reached |= {r["title"] for r in rows}
    # The top while it is new (four pages), then two from the cursor; once page
    # one holds nothing new, only the window moves, and past the end it wraps.
    assert cycles == [[0, 2, 4, 6, 8, 10], [0, 12, 14], [0, 16, 18], [0, 20], [0, 2, 4]]
    assert reached == {f"Role {i}" for i in range(1, 21)}


def test_avature_top_walk_stops_at_the_first_page_with_nothing_new(monkeypatch):
    board = {"pages": _pairs(8)}
    server = _serve(monkeypatch, [("SearchJobs", lambda url, body: _avature_board(board["pages"])(url, body))])
    V.scrape_avature("bloomberg/careers", "", "", 0)
    assert _offsets(server) == [0, 2, 4, 6, 8, 10]
    board["pages"] = _pairs(8, first=0)  # one new posting on top of a newest-first board
    server.calls.clear()
    rows = V.scrape_avature("bloomberg/careers", "", "", 0)
    assert _offsets(server) == [0, 2, 12, 14]
    assert "Role 0" in [r["title"] for r in rows]


@pytest.mark.parametrize(("failed", "next_window"), [
    (_html(500), [12, 14]),
    # A session that lands a later page on sign-in failed; it is no verdict on the board.
    (_html(200, "", "https://bloomberg.avature.net/careers/Login"), [12, 14]),
    (_html(404), [2, 4]),
])
def test_a_window_page_that_failed_is_asked_again_and_one_that_404s_wraps(monkeypatch, _offline, failed, next_window):
    board, broken = _avature_board(_pairs(10)), {"on": False}

    def answer(url, body):
        return failed if broken["on"] and url.endswith("jobOffset=12") else board(url, body)
    server = _serve(monkeypatch, [("SearchJobs", answer)])
    V.scrape_avature("bloomberg/careers", "", "", 0)
    broken["on"] = True
    server.calls.clear()
    V.scrape_avature("bloomberg/careers", "", "", 0)
    assert _offsets(server) == [0, 12]
    broken["on"] = False
    server.calls.clear()
    V.scrape_avature("bloomberg/careers", "", "", 0)
    assert _offsets(server) == [0, *next_window]
    assert _offline == [], "a later page is no evidence about the board"


def test_a_board_that_serves_page_one_past_its_end_is_read_once(monkeypatch):
    pages = _pairs(3)

    def wrapping(url, body):
        offset = int(url.split("jobOffset=")[1]) if "jobOffset=" in url else 0
        return _avature_board([pages[(offset // 2) % 3]])(AVATURE_HOME, body)
    server = _serve(monkeypatch, [("SearchJobs", wrapping)])
    cycles = []
    for _ in range(4):
        server.calls.clear()
        rows = V.scrape_avature("bloomberg/careers", "", "", 0)
        cycles.append((_offsets(server), len(rows)))
    assert cycles == [([0, 2, 4, 6], 6), ([0, 2, 4], 6), ([0, 6], 2), ([0, 2, 4], 6)]


@pytest.mark.parametrize(("answer", "dead"), [
    # Internal and referral portals sign in, on the tenant or at an idp.
    (_html(200, "<html>sign in</html>", "https://bloomberg.avature.net/careers/Login?redirect=1"), True),
    (_html(200, "", "https://bsso.blpprofessional.com/idp/x7Rb/SSO.ping"), True),
    (_html(200, "", "https://login.example.com/sso/saml2"), True),
    (_html(404), True),
    (_html(410), True),
    (_html(200, "<html>home</html>", "https://bloomberg.avature.net/careers/Home"), False),
    (_html(202), False),
    (_html(500), False),
])
def test_avature_dead_marks_only_a_sign_in_page_or_a_404(monkeypatch, _offline, answer, dead):
    server = _serve(monkeypatch, [("SearchJobs", answer)])
    assert V.scrape_avature("bloomberg/careers", "", "", 0) == []
    assert _offline == ([("avature", "bloomberg/careers")] if dead else [])
    assert len(server.calls) == 1


def test_a_202_bot_wall_counts_toward_the_refusal_breaker(monkeypatch, _offline):
    server = _serve(monkeypatch, [("SearchJobs", _html(202))])
    for i in range(A._REFUSAL_TRIP):
        V.scrape_avature(f"tenant{i}/careers", "", "", 0)
    assert A.platform_is_refusing("avature")
    server.calls.clear()
    assert V.scrape_avature("bloomberg/careers", "", "", 0) == []
    assert server.calls == []
    assert _offline == []


def test_a_board_on_the_tenants_own_domain_is_read_there(monkeypatch, _offline):
    final = "https://apply.careers.transcom.com/en_US/careers/SearchJobs/?src=portal#top"

    def relative(i):
        return f'<article><h3><a href="/en_US/careers/JobDetail/Role-{i}/{i}">Role {i}</a></h3></article>'
    server = _serve(monkeypatch, [("SearchJobs", _avature_board([[1, 2], [3]], final, relative))])
    rows = V.scrape_avature("transcom/careers", "", "", 0)
    assert server.urls("SearchJobs") == [
        "https://transcom.avature.net/careers/SearchJobs/",
        "https://apply.careers.transcom.com/en_US/careers/SearchJobs/?jobOffset=2"]
    assert [r["job_url"] for r in rows] == [
        f"https://apply.careers.transcom.com/en_US/careers/JobDetail/Role-{i}/{i}" for i in (1, 2, 3)]
    assert rows[0]["company"] == "transcom"
    assert _offline == []


@pytest.mark.parametrize("slug", [
    "sandboxbnc/careers", "uatashfieldhealthcare/careers",  # staging copies
    "bloomberg", "bloomberg/careers/extra", "Bloomberg/careers", "bloomberg/en careers", "-x/careers"])
def test_avature_never_requests_a_staging_or_malformed_slug(monkeypatch, slug):
    server = _serve(monkeypatch, [])
    assert V.scrape_avature(slug, "", "", 0) == []
    assert server.calls == []


def test_avature_never_requests_a_dead_board(monkeypatch):
    server = _serve(monkeypatch, [])
    monkeypatch.setattr(A, "_is_dead", lambda p, s: (p, s) == ("avature", "bloomberg/careers"))
    assert V.scrape_avature("bloomberg/careers", "", "", 0) == []
    assert server.calls == []


def test_an_avature_search_page_marks_its_board_alive(monkeypatch):
    alive = []
    monkeypatch.setattr(A, "_mark_alive", lambda p, s: alive.append((p, s)))
    _serve(monkeypatch, [("SearchJobs", _avature_board([[1, 2], [3]]))])
    V.scrape_avature("bloomberg/careers", "", "", 0)
    assert alive and set(alive) == {("avature", "bloomberg/careers")}


def test_a_throttled_avature_page_is_retried(monkeypatch, _offline):
    board, answers = _avature_board([[1, 2], [3]]), [_html(503), _html(429)]
    server = _serve(monkeypatch, [("SearchJobs", lambda url, body: answers.pop(0) if answers else board(url, body))])
    rows = V.scrape_avature("bloomberg/careers", "", "", 0)
    assert [r["title"] for r in rows] == ["Role 1", "Role 2", "Role 3"]
    assert _offsets(server) == [0, 0, 0, 2]
    assert _offline == []


def test_avature_reads_no_page_past_the_fan_out_deadline(monkeypatch):
    server = _serve(monkeypatch, [("SearchJobs", _avature_board(_pairs(10)))])
    # The deadline falls once page one is read: its rows still count.
    monkeypatch.setattr(V, "_out_of_time", lambda platform: bool(server.calls))
    rows = V.scrape_avature("bloomberg/careers", "", "", 0)
    assert _offsets(server) == [0]
    assert [r["title"] for r in rows] == ["Role 1", "Role 2"]


def test_avature_drops_readably_stale_rows_and_keeps_the_cap(monkeypatch):
    def dated(i):
        old = (date.today() - timedelta(days=400)).strftime("%d-%b-%Y")
        return _avature_row(i).replace("</article>", f"<p>{old}</p></article>" if i == 2 else "</article>")
    _serve(monkeypatch, [("SearchJobs", _avature_board([[1, 2, 3], [4]], row=dated))])
    assert [r["title"] for r in V.scrape_avature("bloomberg/careers", "", "", 0)] == ["Role 1", "Role 3", "Role 4"]
    V.AVATURE_BOARDS.clear()
    assert len(V.scrape_avature("bloomberg/careers", "", "", 2)) == 2


def _one_row(markup):
    page = f'<article><a href="https://t.avature.net/c/JobDetail/R/1">R</a>{markup}</article>'
    row, = V._avature_listings(page, "https://t.avature.net/c/SearchJobs/")
    return row


@pytest.mark.parametrize(("markup", "location"), [
    ('<span class="list-item-location">Sao Paulo, São Paulo, Brazil</span>', "Sao Paulo, São Paulo, Brazil"),
    # An icon element before the text is not the text.
    ('<span class="list-item-location"><i class="icon"></i>Toronto</span>'
     '<span class="list-item-country">Canada</span>', "Toronto, Canada"),
    ('<span class="list-item-location">London, United Kingdom</span>'
     '<span class="list-item-country">United Kingdom</span>', "London, United Kingdom"),
    ('<p class="jobDates locationText"> Híbirdo, Mexico </p>', "Híbirdo, Mexico"),
    # xerox: a labelled address, the part repeated as the state given once.
    ('<span> Ref #20041199 </span><p><span class="text--bold">City:</span> Bristol</p>'
     '<p><span class="text--bold">State/Province:</span> Bristol</p>'
     '<p><span class="text--bold">Country:</span> United Kingdom</p>', "Bristol, United Kingdom"),
    ('<p><b>City:</b> Leeds</p><p><b>State/Province:</b> West Yorkshire</p>'
     '<p><b>Country:</b> United Kingdom</p>', "Leeds, West Yorkshire, United Kingdom"),
    ('<p><b>City:</b> Nuneaton</p><p><b>State:</b> Warwickshire</p>', "Nuneaton, Warwickshire"),
    # nva: label and value in one element, its sentence stop dropped.
    ('<span class="listSingleColumnItemMiscDataItem">City: Remote - USA. </span>'
     '<span class="listSingleColumnItemMiscDataItem">Full time</span>', "Remote - USA"),
    ('<p><b>Work Location:</b> Austin, TX</p>', "Austin, TX"),
    # A field's first value is the row's; a repeat is a later part of the page.
    ('<p><b>Location:</b> Austin, TX</p><p><b>Location:</b> See posting</p>', "Austin, TX"),
    # An address beats a whole-place field; a label that is no place is no place.
    ('<p><b>Location(s):</b> Several</p><p><b>Country:</b> Spain</p>', "Spain"),
    ('<p><b>Job ID:</b> 3869</p>', ""),
    # A classed place beats any labelled one.
    ('<span class="list-item-location">Toronto, Ontario</span><p><b>Location(s):</b> Several</p>',
     "Toronto, Ontario"),
])
def test_avature_row_locations_across_templates(markup, location):
    assert _one_row(markup)["location"] == location


def test_avature_rows_take_the_first_titled_link_and_a_day_month_year_date():
    def day(offset):
        return (date.today() + timedelta(days=offset)).strftime("%d-%b-%Y")
    page = ('<a href="https://baufest.avature.net/jobs/JobDetail/Dev/5930"><img src="x.png"></a>'
            '<a href="https://baufest.avature.net/jobs/JobDetail/Dev/5930"><strong> Salesforce &amp; Dev </strong></a>'
            f'<p class="daysAgo"> {day(-5)} </p>'
            '<a href="https://baufest.avature.net/jobs/JobDetail/Ops/5931?src=list">Ops</a>'
            f'<span>Closes {day(3)}. Posted 10/19/2026</span>'
            '<a href="/jobs/JobDetail/R&amp;D-Lead/5932">Lead</a>'
            f'<span>Veröffentlicht {day(1)}.</span>')
    first, second, third = V._avature_listings(page, "https://baufest.avature.net/jobs/SearchJobs/")
    assert first["title"] == "Salesforce & Dev"
    assert first["posted"] == (date.today() - timedelta(days=5)).isoformat()
    assert second["id"] == "5931"
    assert second["url"] == "https://baufest.avature.net/jobs/JobDetail/Ops/5931"
    # A day ahead is a closing date, not a posting date; a slash date is
    # ambiguous; tomorrow is a time zone ahead, and kept.
    assert second["posted"] == ""
    assert third["url"] == "https://baufest.avature.net/jobs/JobDetail/R&D-Lead/5932"
    assert third["posted"] == (date.today() + timedelta(days=1)).isoformat()


def test_the_last_avature_row_ends_before_the_page_footer():
    row = '<a href="https://nva.avature.net/jobs/JobDetail/A/{0}">Role {0}</a><p>{1}</p>'
    page = (row.format(1, "City: Austin.") + row.format(2, "Ref 2") + "<div>" + "x" * 60 + "</div>"
            "<footer><p>Location: Head Office</p></footer>")
    first, last = V._avature_listings(page, "https://nva.avature.net/jobs/SearchJobs/")
    assert first["location"] == "Austin"
    assert last["location"] == ""


def test_avature_board_name_is_its_site_name_else_its_title():
    assert V._avature_name('<meta property="og:site_name" content="Koch &amp; Co" />') == "Koch & Co"
    assert V._avature_name("<head><title>Job Search | Xerox</title></head>") == "Job Search | Xerox"


def test_an_avature_posting_body_is_its_main_less_page_chrome():
    text = V._avature_detail_text(AVATURE_DETAIL)
    assert "Analyst" in text and "Build models." in text
    for chrome in ("Home Jobs", "Similar jobs", "var x", "Apply now", "Privacy"):
        assert chrome not in text
    # baufest's template has no <main>; its body is the posting.
    text = V._avature_detail_text("<html><body><nav>Menu</nav><p>Build models.</p></body></html>")
    assert "Build models." in text and "Menu" not in text
    assert V._avature_detail_text("no markup") == ""


def test_an_avature_description_is_its_posting_page_and_a_missing_one_never_marks(monkeypatch, _offline):
    server = _serve(monkeypatch, [("SearchJobs", _avature_board([[1, 2]])),
                                  ("JobDetail/Role-1/1", _html(text=AVATURE_DETAIL)),
                                  ("JobDetail/Role-2/2", _html(404, "<main>Page not found</main>"))])
    rows = V.scrape_avature("bloomberg/careers", "", "", 0)
    assert "Build models." in rows[0]["description"]
    assert rows[1]["description"] == ""  # its posting page 404s
    assert server.urls("JobDetail") == [rows[0]["job_url"], rows[1]["job_url"]]
    assert _offline == []


def test_avature_ids_key_a_posting_across_portals_locales_and_title_slugs():
    from services.jba import merge_data as M
    key = "avature:xerox.avature.net:52313"
    assert M._ats_job_id({"job_url": "https://xerox.avature.net/en_US/careers/JobDetail/Bristol-Analyst/52313"}) == key
    assert M._ats_job_id({"job_url": "https://xerox.avature.net/internal/JobDetail/Renamed/52313/"}) == key
    assert M._dedup_key({"job_url": "https://xerox.avature.net/careers/JobDetail/x/52313"}) == "ats:" + key
    assert M._ats_job_id({"job_url": "https://xerox.avature.net/careers/JobDetail/Bristol/abc"}) is None
    assert M._ats_job_id({"job_url": "https://xerox.avature.net/careers/SearchJobs/"}) is None
    # A tenant on its own domain is not known to be Avature by its host.
    assert M._ats_job_id({"job_url": "https://apply.careers.transcom.com/en_US/careers/JobDetail/X/13339"}) is None


def test_undated_avature_postings_survive_the_archive_write_window():
    from services.jba import merge_data as M
    now = datetime.now(timezone.utc).isoformat()
    assert M._is_fresh_enough({"_source_site": "avature", "date_posted": ""}, now)


# ── naming ───────────────────────────────────────────────────────────────────


def test_adp_client_name_is_read_from_the_client_features_document():
    from services.company_names.resolvers import DEFAULT_RESOLVERS
    resolver = DEFAULT_RESOLVERS["adp"]
    body = ('{"features":[{"stringValue":"Augustana University","nameCode":'
            '{"codeValue":"ClientName","shortName":"Client Name"}}]}')
    assert resolver.extract(body) == "Augustana University"
    assert f"cid={ADP_CID}" in resolver.url_for(ADP_CID, "")


def test_vendor_hosts_are_not_mistaken_for_the_employer_site():
    from services.company_names.resolvers import same_board
    assert not same_board("https://www.careers-page.com/acme", "https://www.manatal.com/")
    assert not same_board("https://jobs.gem.com/acme", "https://www.gem.com/")
    assert same_board("https://jobs.gem.com/acme", "https://careers.acme.io/")
    assert not same_board("https://hdr.taleo.net/careersection/ex/jobsearch.ftl", "https://www.taleo.net/")
    assert not same_board("https://xerox.avature.net/careers/SearchJobs", "https://www.avature.net/")


# ── harvest and validation ───────────────────────────────────────────────────


@pytest.mark.parametrize(("platform", "url", "slug"), [
    ("ukg", "https://recruiting2.ultipro.com/ABC1000ABCD/JobBoard/3547E0E8-D71C-428B-82BC-92095B904467/"
            "OpportunityDetail?opportunityId=1", UKG_SLUG),
    ("adp", "https://workforcenow.adp.com/mascsr/default/mdf/recruitment/recruitment.html"
            f"?lang=en_US&cid={ADP_CID.upper()}&jobId=5", ADP_CID),
    ("eightfold", "https://bayer.eightfold.ai/careers/job/1", "bayer"),
    ("eightfold", "https://aarp-sandbox.eightfold.ai/careers", None),
    ("eightfold", "https://app-eu.eightfold.ai/login", None),
    ("eightfold", "https://app.eightfold.ai/login", None),
    ("gem", "https://jobs.gem.com/11x-ai/am9icG9zdDq8", "11x-ai"),
    ("manatal", "https://www.careers-page.com/10-percent-recruiting/job/8X564W33",
     "10-percent-recruiting"),
    # The subdomain form is 272 of the 273 boards one crawl names; read as a
    # path it would yield "jobs" for all of them.
    ("manatal", "https://languagebear.careers-page.com/jobs/0bf481b1-933d-4e5b-8ac9-6f8c9d044908/apply",
     "languagebear"),
    ("manatal", "https://24-mag.careers-page.com/?page=8", "24-mag"),
    ("manatal", "https://www.careers-page.com/", None),
    ("pinpoint", "https://actica.pinpointhq.com/en/postings/0e5b5c4f-1c4b", "actica"),
    ("pinpoint", "https://asc-es-reliable.pinpointhq.com/", "asc-es-reliable"),
    # Pinpoint's API docs and recruiter app, not tenants.
    ("pinpoint", "https://developers.pinpointhq.com/docs", None),
    ("pinpoint", "https://app.pinpointhq.com/users/sign_in", None),
    ("pinpoint", "https://www.pinpointhq.com/pricing", None),
    ("pinpoint", "https://pinpointhq.com/", None),
    ("taleo", "https://hdr.taleo.net/careersection/ex/jobdetail.ftl?job=1001&lang=en", "hdr/ex"),
    ("taleo", "https://HYATT.taleo.net/careersection/10880/jobsearch.ftl", "hyatt/10880"),
    # The section keeps its case: the server routes on it as written.
    ("taleo", "https://ttec.taleo.net/careersection/Lateral/moresearch.ftl?lang=en", "ttec/Lateral"),
    ("taleo", "https://cuhk.taleo.net:443/careersection/cu_career_teach/joblist.ftl", "cuhk/cu_career_teach"),
    # Any page of a section names it; these alone named 60 pairs on CC-MAIN-2026-39.
    ("taleo", "https://unifirst.taleo.net/careersection/unf_external_simp/jobapply.ftl?job=1", "unifirst/unf_external_simp"),
    ("taleo", "https://hyatt.taleo.net/careersection/phxaz/mysearches.ftl", "hyatt/phxaz"),
    ("taleo", "https://hdr.taleo.net/careersection/ex/jobdetail.ftl;jsessionid=AB!-1?job=1", "hdr/ex"),
    # The search API, sign-in, the vendor site and Taleo Business Edition.
    ("taleo", "https://hdr.taleo.net/careersection/rest/jobboard/searchjobs?portal=1", None),
    ("taleo", "https://hdr.taleo.net/careersection/iam/accessmanagement/login.jsf", None),
    ("taleo", "https://www.taleo.net/", None),
    ("taleo", "https://chp.tbe.taleo.net/chp04/ats/careers/requisition.jsp?org=CHP", None),
    # The locale is dropped (the bare portal redirects to the default one);
    # the portal keeps its case.
    ("avature", "https://xerox.avature.net/en_US/careers/JobDetail/Bristol-Analyst/52313", "xerox/careers"),
    ("avature", "https://Bloomberg.avature.net/careers/SearchJobs/?jobOffset=12", "bloomberg/careers"),
    ("avature", "https://platinion.avature.net/CareersDe/JobDetail/AI-Architect/828", "platinion/CareersDe"),
    ("avature", "https://bloomberg.avature.net:443/careers/SaveJob?jobId=45729", "bloomberg/careers"),
    ("avature", "https://mercadona.avature.net/es_ES/Careers/ApplicationMethods?jobId=1", "mercadona/Careers"),
    # Staging copies, sign-in, a portal's other pages, the vendor's own site.
    ("avature", "https://sandboxbnc.avature.net/careers/SearchJobs", None),
    ("avature", "https://uatashfieldhealthcare.avature.net/careers/JobDetail/x/1", None),
    ("avature", "https://bloomberg.avature.net/careers/Login", None),
    ("avature", "https://bloomberg.avature.net/careers/SearchJobsFoo", None),
    ("avature", "https://www.avature.net/customers/", None),
])
def test_harvest_extracts_the_scrapers_slug_shape(platform, url, slug):
    import harvest_ats as H
    assert H.PLATFORM_BY_NAME[platform].extract(url) == slug


@pytest.mark.parametrize(("platform", "slug"), [
    ("ukg", UKG_SLUG), ("adp", ADP_CID), ("eightfold", "bayer"),
    ("gem", "11x-ai"), ("manatal", "10-percent-recruiting"), ("pinpoint", "actica"),
    ("taleo", "hdr/ex"), ("taleo", "cuhk/cu_career_teach"),
    ("avature", "xerox/careers"), ("avature", "platinion/CareersDe")])
def test_a_stored_slug_round_trips_through_its_identifier_probe(platform, slug):
    import harvest_ats as H
    assert H._current_identifier(H.PLATFORM_BY_NAME[platform], slug) == slug


def test_validator_ukg_probe_posts_the_scrapers_url(monkeypatch):
    import validate_ats_slugs as VA
    seen = []
    monkeypatch.setattr(VA, "_request", lambda url, **kw: seen.append((url, kw)) or (404, b"", url))
    assert VA.live_ukg(UKG_SLUG) is False
    url, kw = seen[0]
    assert url.startswith("https://recruiting2.ultipro.com/ABC1000ABCD/JobBoard/3547e0e8")
    assert kw["method"] == "POST"


def test_validator_adp_needs_a_job_list_not_just_a_200(monkeypatch):
    import validate_ats_slugs as VA
    monkeypatch.setattr(VA, "_request", lambda url, **kw: (200, b'{"meta":{}}', url))
    assert VA.live_adp(ADP_CID) is False
    monkeypatch.setattr(VA, "_request", lambda url, **kw: (200, b'{"jobRequisitions":[]}', url))
    assert VA.live_adp(ADP_CID) is True


def test_validator_eightfold_reads_missing_dns_as_absent_only_when_dns_works(monkeypatch):
    import socket
    import validate_ats_slugs as VA

    def resolve(working):
        def getaddrinfo(host, port):
            if host == "app.eightfold.ai" and working:
                return [()]
            raise socket.gaierror("nope")
        return getaddrinfo

    monkeypatch.setattr(VA.socket, "getaddrinfo", resolve(True))
    assert VA.live_eightfold("ghost") is False
    monkeypatch.setattr(VA.socket, "getaddrinfo", resolve(False))
    with pytest.raises(VA.Unreachable):
        VA.live_eightfold("ghost")


def test_mcp_board_url_rebuilds_a_ukg_board():
    import mcp_server
    assert mcp_server._ats_board_url("ukg", UKG_SLUG) == (
        "https://recruiting2.ultipro.com/ABC1000ABCD/JobBoard/3547e0e8-d71c-428b-82bc-92095b904467")
    assert mcp_server._ats_board_url("gem", "11x-ai") == "https://jobs.gem.com/11x-ai"
    assert mcp_server._ats_board_url("pinpoint", "actica") == "https://actica.pinpointhq.com"
    assert mcp_server._ats_board_url("taleo", "hdr/ex") == (
        "https://hdr.taleo.net/careersection/ex/jobsearch.ftl")
    assert mcp_server._ats_board_url("avature", "platinion/CareersDe") == (
        "https://platinion.avature.net/CareersDe/SearchJobs")


def test_validator_pinpoint_probes_the_scrapers_feed(monkeypatch):
    import validate_ats_slugs as VA
    seen = []
    monkeypatch.setattr(VA, "_request", lambda url, **kw: seen.append(url) or (404, b"", url))
    assert VA.live_pinpoint("actica") is False
    assert seen == [PINPOINT_FEED]
    monkeypatch.setattr(VA, "_request", lambda url, **kw: (200, b'{"data":[]}', url))
    assert VA.live_pinpoint("actica") is True


def _resolving(tenant_exists: bool, dns_works: bool = True, vendor: str = "taleo.net"):
    import socket

    def getaddrinfo(host, port):
        if dns_works and (host == vendor or tenant_exists):
            return [()]
        raise socket.gaierror("nope")
    return getaddrinfo


def test_validator_taleo_reads_the_page_the_scraper_reads(monkeypatch):
    import validate_ats_slugs as VA
    monkeypatch.setattr(VA.socket, "getaddrinfo", _resolving(True))
    seen = []
    monkeypatch.setattr(VA, "_request", lambda url, **kw: seen.append(url) or (200, TALEO_SECTION_HTML.encode(), url))
    assert VA.live_taleo("hdr/ex") is True
    assert seen == [TALEO_PAGE]


@pytest.mark.parametrize(("answer", "expected"), [
    ((200, TALEO_UNAVAILABLE.encode(), TALEO_PAGE), False),
    ((200, b"<html>legacy</html>", TALEO_PAGE), False),
    ((200, TALEO_SECTION_HTML.encode(), "https://www.oracle.com/careers/"), False),
    ((404, b"", TALEO_PAGE), False),
])
def test_validator_taleo_needs_a_portal_on_taleo(monkeypatch, answer, expected):
    import validate_ats_slugs as VA
    monkeypatch.setattr(VA.socket, "getaddrinfo", _resolving(True))
    monkeypatch.setattr(VA, "_request", lambda url, **kw: answer)
    assert VA.live_taleo("hdr/ex") is expected


def test_validator_taleo_reads_a_missing_tenant_as_absent_only_when_dns_works(monkeypatch):
    import validate_ats_slugs as VA
    monkeypatch.setattr(VA, "_request", lambda url, **kw: pytest.fail("no tenant to ask"))
    monkeypatch.setattr(VA.socket, "getaddrinfo", _resolving(False))
    assert VA.live_taleo("ghost/ex") is False
    monkeypatch.setattr(VA.socket, "getaddrinfo", _resolving(False, dns_works=False))
    with pytest.raises(VA.Unreachable):
        VA.live_taleo("ghost/ex")
    assert VA.live_taleo("not-a-pair") is False
    monkeypatch.setattr(VA.socket, "getaddrinfo", _resolving(True))
    monkeypatch.setattr(VA, "_request", lambda url, **kw: (503, b"", url))
    with pytest.raises(VA.Unreachable):
        VA.live_taleo("hdr/ex")


AVATURE_PROBE = "https://bloomberg.avature.net/careers/SearchJobs/"


@pytest.mark.parametrize(("answer", "expected"), [
    ((200, b"", "https://bloomberg.avature.net/en_US/careers/SearchJobs/"), True),
    # A board on the tenant's own domain is still a board.
    ((200, b"", "https://apply.careers.transcom.com/en_US/careers/SearchJobs/"), True),
    ((200, b"", "https://bloomberg.avature.net/careers/Login?redirect=1"), False),
    ((200, b"", "https://bsso.blpprofessional.com/idp/x7Rb/SSO.ping"), False),
    ((404, b"", AVATURE_PROBE), False),
])
def test_validator_avature_needs_the_scrapers_read_to_land_on_a_search(monkeypatch, answer, expected):
    import validate_ats_slugs as VA
    seen = []
    monkeypatch.setattr(VA.socket, "getaddrinfo", _resolving(True, vendor="avature.net"))
    monkeypatch.setattr(VA, "_request", lambda url, **kw: seen.append(url) or answer)
    assert VA.live_avature("bloomberg/careers") is expected
    assert seen == [AVATURE_PROBE]


def test_validator_avature_reads_a_missing_tenant_as_absent_only_when_dns_works(monkeypatch):
    import validate_ats_slugs as VA
    monkeypatch.setattr(VA, "_request", lambda url, **kw: pytest.fail("no tenant to ask"))
    monkeypatch.setattr(VA.socket, "getaddrinfo", _resolving(False, vendor="avature.net"))
    assert VA.live_avature("ghost/careers") is False
    monkeypatch.setattr(VA.socket, "getaddrinfo", _resolving(False, dns_works=False, vendor="avature.net"))
    with pytest.raises(VA.Unreachable):
        VA.live_avature("ghost/careers")
    assert VA.live_avature("not-a-pair") is False
    # The bot wall and a server error say nothing about the board.
    monkeypatch.setattr(VA.socket, "getaddrinfo", _resolving(True, vendor="avature.net"))
    for status in (202, 503):
        monkeypatch.setattr(VA, "_request", lambda url, status=status, **kw: (status, b"", url))
        with pytest.raises(VA.Unreachable):
            VA.live_avature("bloomberg/careers")


def test_validator_registers_avature_below_the_scrapers_concurrency():
    import validate_ats_slugs as VA
    assert "avature" in VA.PLATFORMS
    assert VA.PROBES["avature"] is VA.live_avature
    assert VA.WORKERS["avature"] < A.PLATFORM_WORKERS["avature"]
