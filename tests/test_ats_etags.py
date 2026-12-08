"""Conditional board fetches: the validator store and the scrapers that use it.

These drive the real scrapers through a fake HTTP layer that behaves like an
origin server: it records the request headers it was given, and answers 304
with an empty body when the If-None-Match it receives matches the ETag it last
handed out. So a test that claims "the second cycle skipped the board" fails if
the header is never sent, if it is sent with the wrong value, if the 304 is
mishandled, or if the scraper goes on to parse an empty body -- rather than
passing because a mock was asserted against itself.

The two properties worth the most here are the ones a naive implementation gets
wrong: that a validator is NOT stored until the rows are committed, and that a
paged fetcher never sends one at all.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import properties as P  # noqa: E402

from services import ats_etags  # noqa: E402
from services import ats_service as a  # noqa: E402


class FakeResponse:
    def __init__(self, status_code: int, body: str = "", headers: dict | None = None,
                 url: str = ""):
        self.status_code = status_code
        self.text = body
        self.content = body.encode()
        self.headers = headers or {}
        self.url = url

    def json(self):
        import json

        return json.loads(self.text)


class FakeOrigin:
    """An origin that implements ETag revalidation the way a real one does.

    Keyed by URL, so a scraper that revalidates the wrong URL gets a 200 and
    the test that expected a skip fails.
    """

    def __init__(self, bodies: dict[str, str], etag: str = 'W/"v1"',
                 send_etag: bool = True):
        self.bodies = bodies
        self.etag = etag
        self.send_etag = send_etag
        self.requests: list[tuple[str, dict]] = []
        self.full_bodies_served = 0
        self.lock = threading.Lock()

    def get(self, url, headers=None, timeout=None, **kw):
        headers = dict(headers or {})
        with self.lock:
            self.requests.append((url, headers))
        if url not in self.bodies:
            return FakeResponse(404, url=url)
        if self.send_etag and headers.get("If-None-Match") == self.etag:
            return FakeResponse(304, "", {"ETag": self.etag}, url=url)
        with self.lock:
            self.full_bodies_served += 1
        out = {"ETag": self.etag} if self.send_etag else {}
        return FakeResponse(200, self.bodies[url], out, url=url)

    def headers_for(self, url: str) -> list[dict]:
        return [h for u, h in self.requests if u == url]


GREENHOUSE_BODY = """{"jobs": [
  {"id": 1, "title": "Backend Engineer", "absolute_url": "https://boards.greenhouse.io/acme/jobs/1",
   "content": "Build things", "first_published": "2026-09-10T00:00:00Z",
   "location": {"name": "Toronto, ON"}}
]}"""

GREENHOUSE_URL = "https://boards-api.greenhouse.io/v1/boards/acme/jobs?content=true"


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    """A per-test store, and no cross-test memory."""
    monkeypatch.setattr(ats_etags, "_DB_PATH", tmp_path / "etags.db")
    monkeypatch.setattr(ats_etags, "ENABLED", True)
    ats_etags.clear_all()
    # The archive dedup would otherwise decide these fixtures are already known
    # and drop them before the point under test.
    monkeypatch.setattr(a, "ATS_ARCHIVE_DEDUP_ENABLED", False)
    # Enrichment opens its own pool and fetches detail pages; not under test.
    monkeypatch.setattr(a, "_enrich_rows", lambda rows, fetch: None)
    monkeypatch.setattr(a, "_is_dead", lambda platform, slug: False)
    monkeypatch.setattr(a, "_mark_dead", lambda platform, slug: None)
    monkeypatch.setattr(a, "_mark_alive", lambda platform, slug: None)
    yield
    ats_etags.clear_all()


def _cycle(origin, platform="greenhouse", slugs=("acme",), commit=True):
    """One full fan-out, with the commit the manager would do after logging."""
    rows = a.scrape_ats_platform(platform, "", "", 0, company_slugs=list(slugs),
                                 max_seconds=30)
    if commit:
        ats_etags.commit(platform)
    return rows


# ── the store itself ────────────────────────────────────────────────────────

class _TwoPhaseModel:
    """The store's promise in plain dicts: a validator is recorded (staged),
    kept only if its board's rows were collected (promoted), written only on
    commit, and read only by the next fan-out (reset). forget drops it from
    everywhere but the disk."""

    def __init__(self) -> None:
        self.disk: dict[str, tuple[str, str]] = {}
        self.snapshot: dict[str, tuple[str, str]] = {}
        self.staged: dict[str, tuple[str, str, str]] = {}
        self.pending: dict[str, tuple[str, str]] = {}

    def record(self, slug, etag, last_mod):
        self.staged[_board_url(slug)] = (slug, etag, last_mod)

    def promote(self, reached):
        moved = {url: (e, m) for url, (s, e, m) in self.staged.items() if s in reached}
        self.pending.update(moved)
        self.staged = {}
        return len(moved)

    def headers(self, slug):
        etag, last_mod = self.snapshot.get(_board_url(slug), ("", ""))
        return {k: v for k, v in (("If-None-Match", etag), ("If-Modified-Since", last_mod)) if v}


def _board_url(slug: str) -> str:
    return f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs"


_ETAG_SLUGS = ["acme", "globex", "initech", "hooli"]


def test_the_validator_store_keeps_the_two_phase_rule(tmp_path, monkeypatch):
    """Random fan-outs against the model: whatever the order of records,
    promotions, commits, resets and forgets, the store sends exactly the
    validators the model says a committed, re-read board has."""
    paths = iter(range(10**6))

    def make_real():
        monkeypatch.setattr(ats_etags, "_DB_PATH", tmp_path / f"etags{next(paths)}.db")
        ats_etags.clear_all()
        ats_etags.reset("greenhouse")
        return ats_etags

    def model_commit(m):
        written = len(m.pending)
        m.disk.update(m.pending)
        m.pending = {}
        return written

    def model_reset(m):
        m.staged, m.pending, m.snapshot = {}, {}, dict(m.disk)

    def model_forget(m, slug):
        for held in (m.snapshot, m.staged, m.pending):
            held.pop(_board_url(slug), None)

    validator = lambda rng: rng.choice(["", 'W/"v1"', 'W/"v2"', '"abc"'])  # noqa: E731
    steps = [
        P.Step("record", lambda rng: (rng.choice(_ETAG_SLUGS), validator(rng), rng.choice(["", "Tue, 01 Dec 2026"])),
               lambda s, slug, e, m: s.record("greenhouse", slug, _board_url(slug), {"ETag": e, "Last-Modified": m}),
               lambda m, slug, e, lm: m.record(slug, e, lm), compare=False),
        P.Step("promote", lambda rng: (set(rng.sample(_ETAG_SLUGS, rng.randint(0, 4))),),
               lambda s, reached: s.promote("greenhouse", reached), lambda m, reached: m.promote(reached)),
        P.Step("commit", lambda rng: (), lambda s: s.commit("greenhouse"), model_commit),
        P.Step("reset", lambda rng: (), lambda s: s.reset("greenhouse"), model_reset, compare=False),
        P.Step("forget", lambda rng: (rng.choice(_ETAG_SLUGS),),
               lambda s, slug: s.forget("greenhouse", _board_url(slug)), model_forget, compare=False),
        P.Step("headers", lambda rng: (rng.choice(_ETAG_SLUGS),),
               lambda s, slug: s.conditional_headers("greenhouse", _board_url(slug)), lambda m, slug: m.headers(slug)),
    ]
    P.stateful(make_real, _TwoPhaseModel, steps, seeds=range(120), length=(1, 40))



def test_validators_are_not_readable_until_committed(monkeypatch):
    """The two-phase rule: a fetch alone must cache nothing.

    This is the property that stops a cycle whose rows were lost from
    suppressing the board that produced them.
    """
    origin = FakeOrigin({GREENHOUSE_URL: GREENHOUSE_BODY})
    monkeypatch.setattr(a, "_http_get", origin.get)

    rows = _cycle(origin, commit=False)
    assert rows, "fixture should yield a row on the first pass"

    # A new fan-out reloads from disk. Nothing was committed, so nothing is there.
    ats_etags.reset("greenhouse")
    assert ats_etags.conditional_headers("greenhouse", GREENHOUSE_URL) == {}

    rows2 = _cycle(origin, commit=False)
    assert rows2, "an uncommitted first pass must not suppress the second"
    assert origin.full_bodies_served == 2


def test_commit_persists_across_a_fresh_process(monkeypatch):
    origin = FakeOrigin({GREENHOUSE_URL: GREENHOUSE_BODY})
    monkeypatch.setattr(a, "_http_get", origin.get)
    _cycle(origin)

    # Wipe every in-memory buffer, as a restart would.
    ats_etags.clear_all()
    ats_etags.reset("greenhouse")
    assert ats_etags.conditional_headers("greenhouse", GREENHOUSE_URL) == {
        "If-None-Match": 'W/"v1"'
    }


def test_expired_validator_is_not_sent(monkeypatch):
    origin = FakeOrigin({GREENHOUSE_URL: GREENHOUSE_BODY})
    monkeypatch.setattr(a, "_http_get", origin.get)
    _cycle(origin)
    ats_etags.reset("greenhouse")

    import time

    fresh = ats_etags.conditional_headers("greenhouse", GREENHOUSE_URL)
    stale = ats_etags.conditional_headers(
        "greenhouse", GREENHOUSE_URL, now=time.time() + ats_etags.TTL_S + 1
    )
    assert fresh == {"If-None-Match": 'W/"v1"'}
    assert stale == {}, "past the TTL the board must be read in full again"


def test_disabled_cache_sends_nothing_and_stores_nothing(monkeypatch):
    origin = FakeOrigin({GREENHOUSE_URL: GREENHOUSE_BODY})
    monkeypatch.setattr(a, "_http_get", origin.get)
    monkeypatch.setattr(ats_etags, "ENABLED", False)

    _cycle(origin)
    _cycle(origin)

    assert origin.full_bodies_served == 2
    for headers in origin.headers_for(GREENHOUSE_URL):
        assert "If-None-Match" not in headers


def test_record_is_threadsafe(monkeypatch):
    """Fifty fetch threads is the real fan-out width for workday.

    Also pins the staging step: recording alone commits nothing, and only the
    slugs named by promote() survive.
    """
    ats_etags.reset("greenhouse")
    slugs = [f"co{i}" for i in range(400)]

    def worker(slug):
        ats_etags.record("greenhouse", slug, f"https://example.test/{slug}",
                         {"ETag": f'W/"{slug}"'})

    threads = [threading.Thread(target=worker, args=(s,)) for s in slugs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert ats_etags.commit("greenhouse") == 0, "staged records must not commit"

    reached = slugs[:250]
    assert ats_etags.promote("greenhouse", reached) == len(reached)
    assert ats_etags.commit("greenhouse") == len(reached)

    ats_etags.reset("greenhouse")
    assert ats_etags.conditional_headers(
        "greenhouse", "https://example.test/co0") == {"If-None-Match": 'W/"co0"'}
    assert ats_etags.conditional_headers(
        "greenhouse", "https://example.test/co399") == {}, (
        "a slug left out of promote() must not have been cached"
    )


# ── the scrapers ────────────────────────────────────────────────────────────

def test_unchanged_greenhouse_board_is_skipped_without_downloading_it(monkeypatch):
    origin = FakeOrigin({GREENHOUSE_URL: GREENHOUSE_BODY})
    monkeypatch.setattr(a, "_http_get", origin.get)

    first = _cycle(origin)
    assert len(first) == 1

    second = _cycle(origin)
    assert second == [], "a 304 means the postings are the ones already logged"
    assert origin.full_bodies_served == 1, "the body must be served exactly once"
    assert origin.headers_for(GREENHOUSE_URL)[1]["If-None-Match"] == 'W/"v1"'
    assert ats_etags.unchanged_count("greenhouse") == 1


def test_changed_board_is_served_again(monkeypatch):
    origin = FakeOrigin({GREENHOUSE_URL: GREENHOUSE_BODY})
    monkeypatch.setattr(a, "_http_get", origin.get)
    _cycle(origin)

    origin.etag = 'W/"v2"'          # the board changed
    rows = _cycle(origin)
    assert len(rows) == 1, "a new ETag must produce the full body and its rows"
    assert origin.full_bodies_served == 2


def test_server_without_validators_is_fetched_every_time(monkeypatch):
    origin = FakeOrigin({GREENHOUSE_URL: GREENHOUSE_BODY}, send_etag=False)
    monkeypatch.setattr(a, "_http_get", origin.get)

    assert len(_cycle(origin)) == 1
    assert len(_cycle(origin)) == 1
    assert origin.full_bodies_served == 2


def test_unparseable_body_does_not_leave_a_validator(monkeypatch):
    """A 200 whose body this process could not read must not suppress the board."""
    origin = FakeOrigin({GREENHOUSE_URL: "<html>not json</html>"})
    monkeypatch.setattr(a, "_http_get", origin.get)

    assert _cycle(origin) == []
    ats_etags.reset("greenhouse")
    assert ats_etags.conditional_headers("greenhouse", GREENHOUSE_URL) == {}


def test_a_304_to_an_unconditional_request_is_not_read_as_unchanged(monkeypatch):
    """Only a 304 we asked for means anything.

    Without this guard a misbehaving origin could empty a board by answering
    304 to a request that carried no validator.
    """
    calls = {"n": 0}

    def always_304(url, headers=None, timeout=None, **kw):
        calls["n"] += 1
        assert "If-None-Match" not in (headers or {})
        return FakeResponse(304, "", {}, url=url)

    monkeypatch.setattr(a, "_http_get", always_304)
    assert _cycle(FakeOrigin({})) == []
    assert ats_etags.unchanged_count("greenhouse") == 0
    assert calls["n"] >= 1


# ── scope: which requests may revalidate ────────────────────────────────────

def test_paged_platforms_never_send_a_validator(monkeypatch):
    """smartrecruiters pages, so page one cannot speak for the board.

    Asserted against the real fetcher rather than the roster, because the
    roster is not what decides it: the call site is.
    """
    seen: list[dict] = []

    def capture(url, headers=None, timeout=None, **kw):
        seen.append(dict(headers or {}))
        return FakeResponse(200, '{"content": [], "totalFound": 0}', {"ETag": 'W/"v1"'},
                            url=url)

    monkeypatch.setattr(a, "_http_get", capture)
    a.scrape_ats_platform("smartrecruiters", "", "", 0, company_slugs=["acme"],
                          max_seconds=30)
    ats_etags.commit("smartrecruiters")
    a.scrape_ats_platform("smartrecruiters", "", "", 0, company_slugs=["acme"],
                          max_seconds=30)

    assert seen, "the fetcher should have been called"
    assert not any("If-None-Match" in h for h in seen)


def test_applicantpro_shell_page_is_not_revalidated(monkeypatch):
    """Its HTML carries a board id and no postings.

    Revalidating it would 304 for as long as the shell was static while the
    jobs behind it changed -- the one variant of this optimisation that loses
    postings silently. The JSON endpoint holding the postings is the one that
    may revalidate.
    """
    shell = "https://acme.applicantpro.com/jobs/"
    seen: list[tuple[str, dict]] = []

    def capture(url, headers=None, timeout=None, **kw):
        seen.append((url, dict(headers or {})))
        if url == shell:
            return FakeResponse(
                200, 'var domain = "acme.applicantpro.com"; portal_id = 12345;',
                {"ETag": 'W/"shell"'}, url=url)
        return FakeResponse(200, '{"data": {"jobs": []}}', {"ETag": 'W/"jobs"'}, url=url)

    monkeypatch.setattr(a, "_http_get", capture)
    a.scrape_ats_platform("applicantpro", "", "", 0, company_slugs=["acme"], max_seconds=30)
    ats_etags.commit("applicantpro")
    seen.clear()
    a.scrape_ats_platform("applicantpro", "", "", 0, company_slugs=["acme"], max_seconds=30)

    shell_requests = [h for u, h in seen if u == shell]
    assert shell_requests, "the shell page must still be fetched every cycle"
    assert not any("If-None-Match" in h for h in shell_requests)


def test_roster_excludes_the_multi_request_platforms():
    """A platform whose board takes more than one request must not be rostered."""
    for platform in ("workday", "icims", "bamboohr", "smartrecruiters", "oracle"):
        assert platform not in a.ATS_REVALIDATED_PLATFORMS


def test_lever_regions_do_not_share_a_validator(monkeypatch):
    """A company lives in one Lever region; the other 404s.

    The US host is tried first, so a validator leaking across hosts would ask
    the EU host about a body it never sent.
    """
    eu_url = "https://api.eu.lever.co/v0/postings/acme"
    body = """[{"text": "Engineer", "hostedUrl": "https://jobs.lever.co/acme/1",
                "categories": {"location": "Toronto"}, "createdAt": 1757462400000,
                "descriptionPlain": "work"}]"""
    seen: list[tuple[str, dict]] = []

    def capture(url, headers=None, timeout=None, **kw):
        seen.append((url, dict(headers or {})))
        if url != eu_url:
            return FakeResponse(404, url=url)
        if headers.get("If-None-Match") == 'W/"eu"':
            return FakeResponse(304, "", {"ETag": 'W/"eu"'}, url=url)
        return FakeResponse(200, body, {"ETag": 'W/"eu"'}, url=url)

    monkeypatch.setattr(a, "_http_get", capture)
    assert len(a.scrape_ats_platform("lever", "", "", 0, company_slugs=["acme"],
                                     max_seconds=30)) == 1
    ats_etags.commit("lever")
    seen.clear()
    assert a.scrape_ats_platform("lever", "", "", 0, company_slugs=["acme"],
                                 max_seconds=30) == []

    us_requests = [h for u, h in seen if u != eu_url]
    assert us_requests, "the US host is still tried first"
    assert not any("If-None-Match" in h for h in us_requests), (
        "the EU validator must not be replayed against the US host"
    )


def test_wrong_shaped_body_does_not_leave_a_validator(monkeypatch):
    """Valid JSON of the wrong shape is unreadable too.

    Recruitee's board is a dict; a 200 returning a list is a board this process
    cannot read, and caching it would skip the board on every later cycle.
    """
    url = "https://acme.recruitee.com/api/offers/"
    origin = FakeOrigin({url: "[]"})       # a list where the scraper needs a dict
    monkeypatch.setattr(a, "_http_get", origin.get)

    assert a.scrape_ats_platform("recruitee", "", "", 0, company_slugs=["acme"],
                                 max_seconds=30) == []
    ats_etags.commit("recruitee")
    ats_etags.reset("recruitee")
    assert ats_etags.conditional_headers("recruitee", url) == {}


def test_paylocity_page_without_its_data_blob_is_not_cached(monkeypatch):
    """A board that rendered without window.pageData is unreadable, not empty."""
    url = "https://recruiting.paylocity.com/recruiting/jobs/All/acme"
    origin = FakeOrigin({url: "<html><body>no page data here</body></html>"})
    monkeypatch.setattr(a, "_http_get", origin.get)

    assert a.scrape_ats_platform("paylocity", "", "", 0, company_slugs=["acme"],
                                 max_seconds=30) == []
    ats_etags.commit("paylocity")
    ats_etags.reset("paylocity")
    assert ats_etags.conditional_headers("paylocity", url) == {}


def test_a_readable_but_empty_board_is_still_cached(monkeypatch):
    """Zero open roles is a real answer, unlike a body that could not be read.

    The distinction matters: an empty board that 304s next cycle is still
    empty, so caching it is correct and is where much of the saving lives.
    """
    url = "https://acme.recruitee.com/api/offers/"
    origin = FakeOrigin({url: '{"offers": []}'})
    monkeypatch.setattr(a, "_http_get", origin.get)

    assert a.scrape_ats_platform("recruitee", "", "", 0, company_slugs=["acme"],
                                 max_seconds=30) == []
    ats_etags.commit("recruitee")
    ats_etags.reset("recruitee")
    assert ats_etags.conditional_headers("recruitee", url) == {"If-None-Match": 'W/"v1"'}


def test_a_fetch_abandoned_at_the_deadline_does_not_cache(monkeypatch):
    """The row-losing case the two-phase commit exists to prevent.

    _collect_results keeps whatever finished inside the fan-out budget and
    abandons the rest -- measured on the live bot as 1,671 of 8,323 boards on
    bamboohr in one cycle. A board whose fetch returns AFTER that deadline has
    already run through the 200 branch, so it has offered up a validator, but
    its rows are not in the collected set and never reach the archive.

    Caching that validator makes the next cycle answer 304 and skip the board,
    so those postings are unreachable until the board next changes. On a board
    that holds listings open for months, that is months.
    """
    slow_url = "https://boards-api.greenhouse.io/v1/boards/slow/jobs?content=true"
    fast_url = "https://boards-api.greenhouse.io/v1/boards/fast/jobs?content=true"
    bodies = {fast_url: GREENHOUSE_BODY, slow_url: GREENHOUSE_BODY}

    def get(url, headers=None, timeout=None, **kw):
        if url == slow_url:
            import time as _t

            _t.sleep(2.0)          # past the fan-out budget below
        if (headers or {}).get("If-None-Match") == 'W/"v1"':
            return FakeResponse(304, "", {"ETag": 'W/"v1"'}, url=url)
        return FakeResponse(200, bodies[url], {"ETag": 'W/"v1"'}, url=url)

    monkeypatch.setattr(a, "_http_get", get)

    rows = a.scrape_ats_platform("greenhouse", "", "", 0,
                                 company_slugs=["fast", "slow"], max_seconds=1)
    ats_etags.commit("greenhouse")

    reached = {r["company"] for r in rows}
    assert "slow" not in reached, "fixture must actually abandon the slow board"

    ats_etags.reset("greenhouse")
    assert ats_etags.conditional_headers("greenhouse", slow_url) == {}, (
        "a board whose rows were abandoned must be read in full next cycle"
    )
    assert ats_etags.conditional_headers("greenhouse", fast_url) == {
        "If-None-Match": 'W/"v1"'
    }, "the board that did finish should still be cached"


def test_a_straggler_from_an_earlier_fanout_is_not_promoted(monkeypatch):
    """Cycle N's threads outlive cycle N's await.

    asyncio.wait_for cancels the await and not the thread, so a platform cut
    off at its bound can still have fetch threads alive when the next cycle
    resets that platform. Those late records land in the new cycle's staging.
    Only the slugs the NEW fan-out actually collected may be promoted.
    """
    ats_etags.reset("greenhouse")
    ats_etags.record("greenhouse", "straggler",
                     "https://example.test/straggler", {"ETag": 'W/"old"'})
    ats_etags.record("greenhouse", "current",
                     "https://example.test/current", {"ETag": 'W/"new"'})

    ats_etags.promote("greenhouse", ["current"])
    ats_etags.commit("greenhouse")
    ats_etags.reset("greenhouse")

    assert ats_etags.conditional_headers(
        "greenhouse", "https://example.test/current") == {"If-None-Match": 'W/"new"'}
    assert ats_etags.conditional_headers(
        "greenhouse", "https://example.test/straggler") == {}


def test_reset_discards_anything_left_in_staging(monkeypatch):
    ats_etags.reset("greenhouse")
    ats_etags.record("greenhouse", "acme", "https://example.test/a", {"ETag": 'W/"x"'})
    ats_etags.reset("greenhouse")
    assert ats_etags.promote("greenhouse", ["acme"]) == 0
    assert ats_etags.commit("greenhouse") == 0


def test_an_unopenable_store_degrades_to_full_fetches(monkeypatch, tmp_path):
    """A cache that cannot be read must never be why a scrape stops."""
    monkeypatch.setattr(ats_etags, "_DB_PATH", tmp_path / "nodir" / "x" / "etags.db")

    def explode(*args, **kw):
        raise OSError("read-only filesystem")

    monkeypatch.setattr(ats_etags.Path, "mkdir", explode)

    origin = FakeOrigin({GREENHOUSE_URL: GREENHOUSE_BODY})
    monkeypatch.setattr(a, "_http_get", origin.get)

    assert len(_cycle(origin)) == 1
    assert len(_cycle(origin)) == 1, "the scrape must keep working with no store"
    assert origin.full_bodies_served == 2


def test_concurrent_platform_commits_all_land(monkeypatch):
    """Five platforms commit at once; the scheduler runs that many fan-outs."""
    platforms = ["greenhouse", "ashby", "lever", "teamtailor", "breezy"]
    for p in platforms:
        ats_etags.reset(p)
        for i in range(50):
            ats_etags.record(p, f"co{i}", f"https://{p}.test/{i}", {"ETag": f'W/"{p}{i}"'})
        ats_etags.promote(p, [f"co{i}" for i in range(50)])

    results: dict[str, int] = {}
    threads = [
        threading.Thread(target=lambda p=p: results.__setitem__(p, ats_etags.commit(p)))
        for p in platforms
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results == {p: 50 for p in platforms}
    for p in platforms:
        ats_etags.reset(p)
        assert ats_etags.conditional_headers(p, f"https://{p}.test/7") == {
            "If-None-Match": f'W/"{p}7"'
        }


def test_a_refusing_platform_caches_nothing(monkeypatch):
    """The breaker returns before a socket is opened, so there is nothing to cache."""
    url = "https://acme.recruitee.com/api/offers/"
    monkeypatch.setattr(a, "platform_is_refusing", lambda platform: True)

    def never_called(*args, **kw):
        raise AssertionError("no request should be made while refusing")

    monkeypatch.setattr(a, "_http_get", never_called)
    assert a.scrape_ats_platform("recruitee", "", "", 0, company_slugs=["acme"],
                                 max_seconds=30) == []
    ats_etags.commit("recruitee")
    ats_etags.reset("recruitee")
    assert ats_etags.conditional_headers("recruitee", url) == {}


def test_an_empty_fleet_is_not_an_error(monkeypatch):
    assert a.scrape_ats_platform("greenhouse", "", "", 0, company_slugs=[],
                                 max_seconds=30) == []
    assert ats_etags.commit("greenhouse") == 0


# Board fixtures per platform, shaped enough for the scraper to reach its fetch
# and parse the result. Keyed by the URL each scraper builds for slug "acme".
_BOARDS = {
    "greenhouse": (GREENHOUSE_URL, GREENHOUSE_BODY),
    "ashby": ("https://api.ashbyhq.com/posting-api/job-board/acme?includeCompensation=true",
              '{"jobs": []}'),
    "workable": ("https://apply.workable.com/api/v1/widget/accounts/acme?details=true",
                 '{"jobs": []}'),
    "breezy": ("https://acme.breezy.hr/json", "[]"),
    "recruitee": ("https://acme.recruitee.com/api/offers/", '{"offers": []}'),
    "teamtailor": ("https://acme.teamtailor.com/jobs.json", '{"items": []}'),
    "rippling": ("https://api.rippling.com/platform/api/ats/v1/board/acme/jobs", "[]"),
    "jazzhr": ("https://acme.applytojob.com/apply", "<html></html>"),
    "jobvite": ("https://jobs.jobvite.com/acme", "<html></html>"),
    "paylocity": ("https://recruiting.paylocity.com/recruiting/jobs/All/acme",
                  '<script>window.pageData = {"Jobs": []};</script>'),
    "personio": ("https://acme.jobs.personio.de/xml?language=en",
                 "<workzag-jobs></workzag-jobs>"),
    "pinpoint": ("https://acme.pinpointhq.com/postings.json", '{"data": []}'),
}


@pytest.mark.parametrize("platform", sorted(_BOARDS))
def test_every_rostered_platform_actually_revalidates(platform, monkeypatch):
    """The roster must not name a platform whose call sites never opt in.

    A stale roster entry reads as coverage that does not exist: the platform
    looks enabled, nothing revalidates, and the saving silently is not there.
    This drives the real scraper and asserts the header reached the wire.
    """
    url, body = _BOARDS[platform]
    origin = FakeOrigin({url: body})
    monkeypatch.setattr(a, "_http_get", origin.get)

    a.scrape_ats_platform(platform, "", "", 0, company_slugs=["acme"], max_seconds=30)
    ats_etags.commit(platform)
    a.scrape_ats_platform(platform, "", "", 0, company_slugs=["acme"], max_seconds=30)

    sent = [h.get("If-None-Match") for h in origin.headers_for(url)]
    assert sent[-1] == 'W/"v1"', (
        f"{platform} is rostered but its board request carried no validator; "
        f"headers seen: {sent}"
    )
    assert ats_etags.unchanged_count(platform) == 1


def test_applicantpro_is_rostered_for_its_json_endpoint(monkeypatch):
    """Covered separately because its board takes two requests, not one."""
    shell = "https://acme.applicantpro.com/jobs/"
    jobs_prefix = "https://acme.applicantpro.com/core/jobs/12345"
    seen: list[tuple[str, dict]] = []

    def get(url, headers=None, timeout=None, **kw):
        seen.append((url, dict(headers or {})))
        if url == shell:
            return FakeResponse(200, 'domain = "acme.applicantpro.com"; 12345',
                                {"ETag": 'W/"shell"'}, url=url)
        if (headers or {}).get("If-None-Match") == 'W/"jobs"':
            return FakeResponse(304, "", {"ETag": 'W/"jobs"'}, url=url)
        return FakeResponse(200, '{"data": {"jobs": []}}', {"ETag": 'W/"jobs"'}, url=url)

    monkeypatch.setattr(a, "_http_get", get)
    monkeypatch.setattr(a, "_APPLICANTPRO_DOMAIN",
                        __import__("re").compile(r"domain = \"[^\"]+\"; (\d+)"))

    a.scrape_ats_platform("applicantpro", "", "", 0, company_slugs=["acme"], max_seconds=30)
    ats_etags.commit("applicantpro")
    seen.clear()
    a.scrape_ats_platform("applicantpro", "", "", 0, company_slugs=["acme"], max_seconds=30)

    jobs_requests = [h for u, h in seen if u.startswith(jobs_prefix)]
    assert jobs_requests, "the JSON endpoint should still be reached"
    assert jobs_requests[-1].get("If-None-Match") == 'W/"jobs"'


# ── the manager's ordering guarantee ────────────────────────────────────────

def _manager(tmp_path):
    from types import SimpleNamespace

    from watchers.manager import WatcherManager

    mgr = WatcherManager.__new__(WatcherManager)
    mgr.store = SimpleNamespace(channel_job_settings={})
    mgr.config = SimpleNamespace(base_dir=tmp_path)
    mgr.health = SimpleNamespace(record_ats_platform_result=lambda *a, **k: None)
    return mgr


def test_the_manager_commits_only_after_the_rows_are_logged(tmp_path, monkeypatch):
    """The ordering the whole two-phase design rests on.

    Asserted on the real call order rather than by reading the source, because
    an edit that moved the commit one line up would be invisible otherwise and
    would reintroduce exactly the loss this guards against.
    """
    order: list[str] = []
    mgr = _manager(tmp_path)
    monkeypatch.setattr(mgr, "_ordered_slugs", lambda platform: ["acme"])
    monkeypatch.setattr(mgr, "_remember_fanout", lambda *a, **k: None)
    monkeypatch.setattr(mgr, "_ats_last_fanout",
                        lambda p: {"submitted": 1, "completed": 1})
    monkeypatch.setattr("watchers.manager._scrape_ats_platform",
                        lambda **kw: [{"title": "x"}])
    monkeypatch.setattr("services.jba.merge_data.log_jobs",
                        lambda rows: order.append("log") or 1)
    monkeypatch.setattr(ats_etags, "commit", lambda p: order.append("commit") or 0)

    mgr._scrape_one_platform("greenhouse")
    assert order == ["log", "commit"]


def test_a_failed_write_caches_nothing(tmp_path, monkeypatch):
    """log_jobs raising must leave the fan-out's validators unwritten.

    Otherwise the next cycle answers 304 for boards whose postings never
    reached the archive, and they are gone until the board changes.
    """
    mgr = _manager(tmp_path)
    monkeypatch.setattr(mgr, "_ordered_slugs", lambda platform: ["acme"])
    monkeypatch.setattr(mgr, "_remember_fanout", lambda *a, **k: None)
    monkeypatch.setattr(mgr, "_ats_last_fanout",
                        lambda p: {"submitted": 1, "completed": 1})

    origin = FakeOrigin({GREENHOUSE_URL: GREENHOUSE_BODY})
    monkeypatch.setattr(a, "_http_get", origin.get)

    def boom(rows):
        raise RuntimeError("archive write failed")

    monkeypatch.setattr("services.jba.merge_data.log_jobs", boom)
    mgr._scrape_one_platform("greenhouse")      # swallowed by its own except

    ats_etags.reset("greenhouse")
    assert ats_etags.conditional_headers("greenhouse", GREENHOUSE_URL) == {}, (
        "a cycle whose write failed must not suppress its boards next cycle"
    )
