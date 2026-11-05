"""LinkedIn and Indeed return a search in relevance order, so a channel's
results_wanted used to cut a day's postings off at the N most relevant. A new
posting below the cut never reached the channel until older ones aged out of
the hours_old window or a repost pushed it up -- "jobs only get posted when
they're reposted". These tests run the real generated JobSpy program against
a stand-in jobspy that truncates a relevance-ordered day the way JobSpy does.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import services.job_service as job_service

# One day's search results, most relevant first. The newest posting is near
# the bottom, which is where LinkedIn put a two-minute-old posting on
# 2026-10-13 (position 46 of 50).
DAY_OF_POSTINGS = [
    {
        "title": f"Engineering Intern {i}",
        "company": f"Company {i}",
        "job_url": f"https://www.linkedin.com/jobs/view/{4000000000 + i}",
        "location": "Toronto, ON, Canada",
        "date_posted": "2026-10-13",
    }
    for i in range(50)
]
NEWEST = DAY_OF_POSTINGS[46]["job_url"]


class _Frame:
    def __init__(self, rows):
        self._rows = rows

    def __len__(self):
        return len(self._rows)

    def to_dict(self, orient):
        assert orient == "records"
        return list(self._rows)


@pytest.fixture
def scrape(monkeypatch):
    """Run _scrape_filtered_rows_uncached with each site's generated program
    executed against the stand-in jobspy. Returns (rows, depth asked per site)."""
    asked: dict[str, int] = {}

    def scrape_jobs(site_name, search_term, location, results_wanted, **_):
        asked[site_name[0]] = results_wanted
        return _Frame(DAY_OF_POSTINGS[:results_wanted])

    # Stands in for vendor/JobSpy, so it claims the clone's path: the generated
    # program's prelude refuses any other `jobspy`. The prelude also inserts
    # vendor/JobSpy into sys.path, so this process's path is restored.
    fake = types.ModuleType("jobspy")
    fake.__file__ = str(job_service.JOBSPY_REPO_DIR / "jobspy" / "__init__.py")
    fake.scrape_jobs = scrape_jobs
    monkeypatch.setitem(sys.modules, "jobspy", fake)
    monkeypatch.setattr(sys, "path", list(sys.path))

    def run_generated_program(python_executable, site, code):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.suppress(SystemExit):
            exec(compile(code, f"<{site} scrape>", "exec"), {})
        return json.loads(out.getvalue().strip().splitlines()[-1])

    monkeypatch.setattr(job_service, "jobspy_python_executable", lambda exe=None: Path(sys.executable))
    monkeypatch.setattr(job_service, "run_site_scrape_subprocess", run_generated_program)

    def _run(sites, results_wanted):
        rows = job_service._scrape_filtered_rows_uncached(
            sites, "mechanical engineering intern", "Canada", None,
            hours_old=24, results_wanted=results_wanted, radius_miles=25, country_indeed="AUTO",
        )
        return rows, asked

    return _run


def _urls(rows, site):
    return {r["job_url"] for r in rows if r.get("_source_site") == site}


@pytest.mark.parametrize("site", ["linkedin", "indeed"])
def test_a_low_results_wanted_still_reads_the_whole_day(scrape, site):
    rows, asked = scrape([site], results_wanted=10)

    assert asked[site] == job_service.RELEVANCE_ORDERED_MIN_DEPTH
    assert NEWEST in _urls(rows, site)
    assert len(_urls(rows, site)) == len(DAY_OF_POSTINGS)


def test_other_sites_keep_the_channels_depth(scrape):
    rows, asked = scrape(["google"], results_wanted=10)

    assert asked["google"] == 10
    assert len(_urls(rows, "google")) == 10


def test_a_channel_asking_for_more_than_the_floor_gets_what_it_asked(scrape):
    _, asked = scrape(["linkedin"], results_wanted=150)

    assert asked["linkedin"] == 150
