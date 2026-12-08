"""Every ATS scraper survives whatever a board sends back.

Each "survives a malformed X" test in this repo was written after X crashed a
scrape. This states the rule once for all of them: for every platform in the
scraper registry, any response -- JSON of the wrong shape, nulls where strings
were, HTML where JSON was, truncated bodies, error statuses -- yields a list of
rows, each with a title and a link, and never an exception.

The network is the one thing replaced: `_http_get` and `_http_post`, the seams
every scraper fetches through, answer with generated bodies.
"""
from __future__ import annotations

import json
import random
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import properties as P  # noqa: E402
from services import ats_etags  # noqa: E402
from services import ats_service as A  # noqa: E402

_SRC = Path(__file__).resolve().parents[1] / "src" / "services"


def _looked_up_keys() -> list[str]:
    """Every field name a scraper reads with .get("...") or ["..."], so a
    generated body speaks each vendor's vocabulary."""
    text = "".join((_SRC / name).read_text(encoding="utf-8") for name in ("ats_service.py", "ats_vendors.py"))
    found = re.findall(r'\.get\("([A-Za-z_@][\w@]*)"', text) + re.findall(r'\["([A-Za-z_@][\w@]*)"\]', text)
    return sorted(set(found))


_KEYS = _looked_up_keys()
_TODAY = datetime.now(timezone.utc)
_HOSTILE = ["", " ", "null", "None", "0", "-1", "not a date", "x" * 300, "é🙂", "&amp;&lt;", "javascript:void(0)",
            None, True, False, 0, -1, 3.5, 10**15, [], {}, [None], {"": None}]


def _plausible(rng: random.Random, key: str) -> Any:
    """A value of the kind a field with this name holds."""
    k = key.lower()
    n = rng.randint(0, 9)
    if "title" in k or k in ("text", "name", "jobtitle", "position"):
        return rng.choice(["Software Engineer Intern", "Data Analyst (Co-op)", "Firmware Developer, Winter 2027"])
    if any(s in k for s in ("url", "link", "href", "path", "slug")):
        return rng.choice([f"https://jobs.example.com/{n}", f"/job/{n}", f"job-{n}"])
    if any(s in k for s in ("date", "_at", "posted", "published", "updated", "created", "time")) or k.endswith("at"):
        when = _TODAY - timedelta(hours=rng.randint(0, 72))
        return rng.choice([when.isoformat(), when.strftime("%Y-%m-%d"), int(when.timestamp() * 1000),
                           when.strftime("%m/%d/%Y")])
    if any(s in k for s in ("location", "city", "country", "state", "region", "address", "place")):
        return rng.choice(["Toronto, ON", "Remote", "Toronto, Ontario, Canada",
                           {"name": "Toronto", "city": "Toronto", "country": "CA", "region": "ON"},
                           [{"name": "Toronto, ON", "city": "Toronto"}]])
    if k in ("id", "jobid", "itemid", "requisitionid") or k.endswith("id"):
        return rng.choice([n, str(n), f"R{n:05d}"])
    if any(s in k for s in ("total", "count", "offset", "limit", "page", "size", "skip")):
        return rng.randint(0, 40)
    if k.startswith(("has", "is")) or "remote" in k:
        return rng.random() < 0.5
    if any(s in k for s in ("description", "content", "body", "html", "summary")):
        return rng.choice(["<p>Build <b>things</b> in Python.</p>", "Plain text body.", ""])
    return rng.choice(["Engineering", "Full-time", "Internship", "en", n])


def _maybe_hostile(rng: random.Random, key: str) -> Any:
    roll = rng.random()
    return rng.choice(_HOSTILE) if roll < 0.12 else _plausible(rng, key)


def _job(rng: random.Random) -> dict[str, Any]:
    return {k: _maybe_hostile(rng, k) for k in _KEYS if rng.random() > 0.05}


def _value(rng: random.Random, depth: int = 0) -> Any:
    """Any JSON at all, for the share of bodies that are simply wrong."""
    roll = rng.random()
    if depth >= 4 or roll < 0.35:
        return rng.choice(_HOSTILE + ["Software Engineer Intern", "https://jobs.example.com/1"])
    if roll < 0.6:
        return [_value(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    return {rng.choice(_KEYS): _value(rng, depth + 1) for _ in range(rng.randint(0, 6))}


def _body(rng: random.Random) -> str:
    jobs = [_job(rng) for _ in range(rng.randint(0, 4))]
    kind = rng.random()
    if kind < 0.45:                     # a listing: every field, the lists full of jobs
        page = {k: (jobs if rng.random() < 0.5 else _maybe_hostile(rng, k)) for k in _KEYS}
        return json.dumps(rng.choice([page, {"data": page}, {"result": page}]), default=str)
    if kind < 0.55:
        return json.dumps(jobs, default=str)
    if kind < 0.65:
        return json.dumps(_value(rng), default=str)
    if kind < 0.72:
        text = json.dumps({k: jobs for k in _KEYS}, default=str)
        return text[: rng.randint(0, len(text))]
    if kind < 0.8:                      # a page carrying its jobs in a script
        data = json.dumps({"Jobs": jobs, "jobs": jobs}, default=str)
        return rng.choice([f"<script>window.pageData = {data};</script>",
                           f'<script type="application/ld+json">{json.dumps({"@type": "JobPosting", **(jobs or [{}])[0]}, default=str)}</script>'])
    if kind < 0.87:                     # a sitemap or an XML feed
        urls = "".join(f"<url><loc>https://jobs.example.com/{i}</loc><lastmod>{_TODAY:%Y-%m-%d}</lastmod></url>"
                       for i in range(len(jobs)))
        positions = "".join(f"<position><id>{i}</id><name>Software Engineer Intern</name><office>Toronto</office>"
                            f"<createdAt>{_TODAY.isoformat()}</createdAt></position>" for i in range(len(jobs)))
        return rng.choice([f'<?xml version="1.0"?><urlset>{urls}</urlset>',
                           f"<workzag-jobs>{positions}</workzag-jobs>"])
    return rng.choice(["", "<html></html>", "<html><body>Careers</body></html>", "\x00\xff", "{", "[",
                       '<script>window.pageData = {"Jobs": '])


class _Resp:
    def __init__(self, status: int, text: str, url: str):
        self.status_code, self.text, self.url = status, text, url
        self.content = text.encode("utf-8", "replace")
        self.headers: dict[str, str] = {}
        self.ok = 200 <= status < 300
        self.encoding = "utf-8"

    def json(self) -> Any:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if not self.ok:
            raise A.requests.HTTPError(str(self.status_code))


class _Board:
    """A server that answers each request with the next generated body, and
    stops after a few dozen so a board that pages forever still ends."""

    def __init__(self, rng: random.Random):
        self.rng, self.calls = rng, 0

    def answer(self, url: str, **_: Any) -> _Resp:
        self.calls += 1
        if self.calls > 25:
            return _Resp(404, "", url)
        status = self.rng.choice([200] * 8 + [404, 500, 429, 304, 403])
        return _Resp(status, _body(self.rng), url)


_GUID = "1b4e28ba-2fa1-11d2-883f-0016d3cca427"
# A well-formed slug for each platform's pattern, and some that are not.
_SLUGS = ["acme", "acme-co", "acme|wd5|External", "acme/careers", f"recruiting2/acmeco1/{_GUID}", _GUID, "CAN",
          "", "a" * 80, "é", "acme.wd5|Careers"]


@pytest.fixture(autouse=True)
def _offline(tmp_path, monkeypatch):
    monkeypatch.setattr(ats_etags, "_DB_PATH", tmp_path / "etags.db")
    monkeypatch.setattr(ats_etags, "ENABLED", False)
    monkeypatch.setattr(A, "ATS_ARCHIVE_DEDUP_ENABLED", False)
    monkeypatch.setattr(A._dead_book, "folder", tmp_path / "dead")
    monkeypatch.setattr(A, "_is_dead", lambda platform, slug: False)
    monkeypatch.setattr(A, "_mark_dead", lambda platform, slug: None)
    monkeypatch.setattr(A, "_mark_alive", lambda platform, slug: None)
    monkeypatch.setattr(A.time, "sleep", lambda s: None)
    yield
    A.clear_dead_slugs()


def _rows_are_rows(case: Any, rows: Any) -> None:
    assert isinstance(rows, list), f"returned a {type(rows).__name__}"
    for row in rows:
        assert isinstance(row, dict), f"a row is a {type(row).__name__}"
        for field in ("title", "job_url"):
            assert isinstance(row.get(field), str) and row[field].strip(), f"a row has no {field}: {row}"


def test_the_shared_row_shaper_takes_a_job_list_of_any_shape():
    for jobs in (None, [], 7, "x", {"title": "Intern"}, [None, 3, "x"]):
        assert A._board_rows("greenhouse", "acme", jobs, "", "", 20, lambda job: None) == []


def test_an_ashby_board_whose_jobs_is_a_number_reads_as_empty(monkeypatch):
    answer = lambda url, **_: _Resp(200, json.dumps({"jobs": 7}), url)  # noqa: E731
    monkeypatch.setattr(A, "_http_get", answer)
    monkeypatch.setattr(A, "_http_post", answer)
    assert A._SCRAPERS["ashby"]("acme", "", "", 20) == []


@pytest.mark.parametrize("platform", sorted(A._SCRAPERS))
def test_no_board_response_crashes_a_scraper(platform, monkeypatch):
    scraper = A._SCRAPERS[platform]
    if getattr(A, f"_{platform}_tenants", None) is not None:
        getattr(A, f"_{platform}_tenants").clear()

    def scrape(case: tuple[int, str]) -> Any:
        seed, slug = case
        board = _Board(random.Random(seed))
        monkeypatch.setattr(A, "_http_get", board.answer)
        monkeypatch.setattr(A, "_http_post", board.answer)
        A.reset_refusal_breaker(platform)
        return scraper(slug, "", "", 20)

    P.postcondition(scrape, lambda rng: (rng.randrange(10**9), rng.choice(_SLUGS)), _rows_are_rows, seeds=range(200))
