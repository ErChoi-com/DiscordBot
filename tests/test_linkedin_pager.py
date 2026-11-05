"""python-jobspy 1.1.82's LinkedIn pager advanced `start` by the running total
of postings, so a search read results 0-19, 30-39, 60-69, ... and never 20-29
or 40-59. A new posting in a skipped band was not sent until a repost moved it,
which is the "it only ever posts reposts" complaint. The bot's fork fixed that
in its own source (retired/aggregator/FORK.md); upstream main pages by
`jobs_per_page`, and on 2026-10-18 a live side-by-side of the two returned the
same postings. The bot now runs that upstream clone, vendor/JobSpy, so these
tests hold it to what the fork guaranteed.

These run the real generated program in the real JobSpy interpreter, through
the real run_site_scrape_subprocess. Only LinkedIn itself is replaced: a
requests adapter mounted on the scraper's own session serves one
relevance-ordered day of search pages the way the guest API does (10 cards a
page, LinkedIn's empty page past the end), and every other outbound connection
is refused.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import services.job_service as job_service
import services.jobspy_vendor as jobspy_vendor

# The measured case from 2026-10-18: 41 postings in a 24h window, the newest
# genuinely new one at position 27.
WINDOW = 41
NEWEST_POSITION = 27


def _job_id(position: int) -> int:
    return 4480000000 + position


def _url(position: int) -> str:
    return f"https://www.linkedin.com/jobs/view/{_job_id(position)}"


_FAKE_LINKEDIN = r'''
import json as _json
import requests as _requests
import urllib3.util.connection as _u3conn
from urllib.parse import parse_qs as _parse_qs, urlparse as _urlparse
import jobspy.linkedin as _li
from jobspy.linkedin.constant import empty_page as _empty_page

_POSTINGS = __POSTINGS__
_RECORD = __RECORD__
_THROTTLE_AT = __THROTTLE_AT__


def _refuse(*args, **kwargs):
    raise OSError("network disabled in test")


_u3conn.create_connection = _refuse
_li.time.sleep = lambda *_: None


def _card(position, job_id):
    return (
        f'<div class="base-search-card" data-entity-urn="urn:li:jobPosting:{job_id}">'
        f'<a class="base-card__full-link" href="https://ca.linkedin.com/jobs/view/'
        f'mechanical-engineering-intern-at-company-{position}-{job_id}?position=1"></a>'
        f'<h3 class="base-search-card__title"><span class="sr-only">Mechanical Engineering Intern {position}</span></h3>'
        f'<h4 class="base-search-card__subtitle"><a href="https://ca.linkedin.com/company/c{position}?trk=x">Company {position}</a></h4>'
        '<div class="base-search-card__metadata">'
        '<span class="job-search-card__location">Toronto, Ontario, Canada</span>'
        '<time class="job-search-card__listdate" datetime="2026-10-18">1 hour ago</time>'
        '</div></div>'
    )


class _FakeLinkedIn(_requests.adapters.BaseAdapter):
    def send(self, request, **kwargs):
        query = _parse_qs(_urlparse(request.url).query)
        start = int(query.get("start", ["0"])[0])
        with open(_RECORD, "a", encoding="utf-8") as fh:
            fh.write(_json.dumps({"path": _urlparse(request.url).path, "start": start}) + "\n")
        page = _POSTINGS[start:start + 10]
        response = _requests.Response()
        response.status_code = 429 if _THROTTLE_AT is not None and start >= _THROTTLE_AT else 200
        response.url = request.url
        response.request = request
        response.encoding = "utf-8"
        if response.status_code == 429:
            body = ""
        elif page:
            body = "".join(_card(start + i, job_id) for i, job_id in enumerate(page))
        else:
            body = _empty_page
        response._content = body.encode()
        return response

    def close(self):
        pass


_real_create_session = _li.create_session


def _create_session(*args, **kwargs):
    session = _real_create_session(*args, **kwargs)
    session.mount("https://www.linkedin.com", _FakeLinkedIn())
    return session


_li.create_session = _create_session
'''


def _fake(record: Path, window: int, throttle_at: int | None = None) -> str:
    # The fake patches jobspy.linkedin, so vendor/JobSpy has to be importable
    # first; the generated program repeats the prelude, which is harmless.
    return jobspy_vendor.import_prelude() + (
        _FAKE_LINKEDIN.replace("__POSTINGS__", json.dumps([_job_id(p) for p in range(window)]))
        .replace("__RECORD__", repr(str(record)))
        .replace("__THROTTLE_AT__", repr(throttle_at))
    )


def _generated(results_wanted: int) -> str:
    return job_service.build_site_scrape_code(
        site="linkedin", keywords="mechanical engineering intern", location="Canada",
        results_wanted=results_wanted, hours_old=24, radius_miles=25,
        resolved_country_indeed="canada", google_search_term="", selected_proxy=None,
    )


def _run(exe: Path, code: str, record: Path) -> tuple[list[int], list[dict]]:
    rows = job_service.run_site_scrape_subprocess(exe, "linkedin", code)
    positions = sorted(int(r["job_url"].rsplit("/", 1)[-1]) - _job_id(0) for r in rows)
    requests = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()]
    return positions, requests


@pytest.fixture
def jobspy_python() -> Path:
    exe = job_service.jobspy_python_executable()
    if exe is None:
        pytest.skip("no interpreter can import vendor/JobSpy (requirements-jobspy.txt)")
    return exe


@pytest.fixture
def linkedin(tmp_path, jobspy_python):
    """Run one LinkedIn search through vendor/JobSpy against a fake day of
    `window` postings. Returns (positions returned, requests LinkedIn received)."""
    record = tmp_path / "requests.jsonl"

    def _search(window: int, results_wanted: int, *, throttle_at: int | None = None):
        record.unlink(missing_ok=True)
        code = _fake(record, window, throttle_at) + _generated(results_wanted)
        return _run(jobspy_python, code, record)

    return _search


def test_the_generated_program_imports_vendor_jobspy():
    body = _generated(100)

    assert body.startswith(jobspy_vendor.import_prelude())
    assert "from jobspy import scrape_jobs" in body
    assert "aggregator" not in body


def test_every_posting_in_the_window_is_read(linkedin):
    positions, requests = linkedin(WINDOW, results_wanted=100)

    assert positions == list(range(WINDOW))
    assert NEWEST_POSITION in positions
    # The page at 40 held one card, fewer than a full page, so the search ends
    # there without asking for the empty one.
    assert [r["start"] for r in requests] == [0, 10, 20, 30, 40]


def test_a_window_of_whole_pages_stops_at_the_empty_page(linkedin):
    positions, requests = linkedin(30, results_wanted=100)

    assert positions == list(range(30))
    assert [r["start"] for r in requests] == [0, 10, 20, 30]


def test_a_deep_window_is_read_back_to_back_up_to_the_depth(linkedin):
    positions, requests = linkedin(250, results_wanted=100)

    assert positions == list(range(100))
    assert [r["start"] for r in requests] == list(range(0, 100, 10))


def test_a_very_deep_search_is_not_capped_at_14_pages(linkedin):
    # 1.1.82's triangular offsets passed `start < 1000` on the 15th page, so no
    # search ever read more than 140 results however deep it was asked to go.
    positions, requests = linkedin(400, results_wanted=300)

    assert positions == list(range(300))
    assert [r["start"] for r in requests] == list(range(0, 300, 10))


def test_only_the_guest_search_api_is_called(linkedin):
    # fetch_description is off, so no posting page is ever opened.
    _, requests = linkedin(15, results_wanted=100)

    assert {r["path"] for r in requests} == {"/jobs-guest/jobs/api/seeMoreJobPostings/search"}


def test_a_search_linkedin_throttles_part_way_says_so(linkedin, capsys):
    # JobSpy returns the pages it had and the program exits 0; the error is only
    # in the result's attrs. Without the log line a throttled search looks
    # exactly like a short window.
    positions, requests = linkedin(WINDOW, results_wanted=100, throttle_at=20)
    out = capsys.readouterr().out

    assert positions == list(range(20))
    assert [r["start"] for r in requests] == [0, 10, 20]
    assert (
        f"Job site 'linkedin' cut short: {job_service.SCRAPE_ERROR_MARKER}linkedin: "
        "response status code 429"
    ) in out


def test_a_clean_search_logs_nothing(linkedin, capsys):
    linkedin(WINDOW, results_wanted=100)

    assert "cut short" not in capsys.readouterr().out


def test_a_channel_scrape_sends_the_posting_jobspy_used_to_skip(jobspy_python, monkeypatch, tmp_path):
    """End to end through the channel scrape: the posting at position 27 comes
    out of _scrape_filtered_rows_uncached on its first search."""
    prelude = _fake(tmp_path / "requests.jsonl", WINDOW)
    real_build = job_service.build_site_scrape_code
    monkeypatch.setattr(job_service, "build_site_scrape_code", lambda **kw: prelude + real_build(**kw))
    monkeypatch.setattr(job_service, "jobspy_python_executable", lambda exe=None: jobspy_python)

    rows = job_service._scrape_filtered_rows_uncached(
        ["linkedin"], "mechanical engineering intern", "Canada", None,
        hours_old=24, results_wanted=10, radius_miles=25, country_indeed="AUTO",
    )

    urls = {r["job_url"] for r in rows}
    assert _url(NEWEST_POSITION) in urls
    assert urls == {_url(p) for p in range(WINDOW)}


def _impostor(tmp_path: Path) -> Path:
    """A directory holding some other package named `jobspy`, the way pip's
    python-jobspy sits in the global 3.11's site-packages."""
    root = tmp_path / "elsewhere"
    (root / "jobspy").mkdir(parents=True)
    (root / "jobspy" / "__init__.py").write_text("IMPOSTOR = True\n", encoding="utf-8")
    return root


def test_vendor_jobspy_wins_over_another_jobspy_on_the_path(tmp_path, jobspy_python):
    code = jobspy_vendor.import_prelude() + "print(_jobspy.__file__)\n"

    proc = subprocess.run(
        [str(jobspy_python), "-c", code], capture_output=True, text=True, check=False,
        env={**os.environ, "PYTHONPATH": str(_impostor(tmp_path))},
    )

    assert proc.returncode == 0, proc.stderr
    assert Path(proc.stdout.strip()) == jobspy_vendor.REPO_DIR / "jobspy" / "__init__.py"


def test_a_program_refuses_to_run_without_vendor_jobspy(tmp_path, jobspy_python, monkeypatch):
    # With vendor/JobSpy missing (the sync never cloned it), the import falls
    # through to whatever else is called jobspy. The prelude must stop there
    # rather than scrape with it, and say why.
    monkeypatch.setattr(jobspy_vendor, "REPO_DIR", tmp_path / "no-vendor")
    code = jobspy_vendor.import_prelude() + "print('scraped')\n"

    proc = subprocess.run(
        [str(jobspy_python), "-c", code], capture_output=True, text=True, check=False,
        env={**os.environ, "PYTHONPATH": str(_impostor(tmp_path))},
    )

    assert proc.returncode == 1
    assert "scraped" not in proc.stdout
    assert jobspy_vendor.MISSING in proc.stderr
