"""The country each JobSpy board is asked for. Seek skips any country it does not
serve and JobSpy's default is "usa", so a board left without country_indeed
returned nothing on every run. The scrape program the bot generates is run for
real here, in a subprocess, against a stand-in jobspy that echoes what it got."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from services import job_service, jobspy_vendor

FAKE_JOBSPY = '''
class Site:
    __members__ = {"seek": 1, "indeed": 1, "glassdoor": 1, "linkedin": 1}


class _Frame:
    def __init__(self, rows):
        self.rows, self.attrs = rows, {}

    def to_dict(self, _orient):
        return self.rows


def scrape_jobs(site_name=None, search_term=None, location=None, results_wanted=None, hours_old=None,
                distance=None, country_indeed="usa", google_search_term=None, proxies=None):
    return _Frame([{"title": "t", "job_url": "https://x.test/1", "asked_country": country_indeed}])
'''


@pytest.fixture
def fake_jobspy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "jobspy").mkdir()
    (tmp_path / "jobspy" / "__init__.py").write_text(FAKE_JOBSPY, encoding="utf-8")
    monkeypatch.setattr(jobspy_vendor, "REPO_DIR", tmp_path)
    return tmp_path


def _asked_country(site: str, location: str) -> str:
    country = job_service.normalize_indeed_country("auto", location)
    code = job_service.build_site_scrape_code(site, "engineer", location, 5, 168, 25, country, "", None)
    rows = job_service.run_site_scrape_subprocess(Path(sys.executable), site, code)
    assert rows, "the generated program printed no rows"
    return str(rows[0]["asked_country"])


@pytest.mark.parametrize(("site", "location", "country"), [
    ("seek", "Auckland", "NEW ZEALAND"),
    ("seek", "Singapore", "SINGAPORE"),
    ("indeed", "Toronto, ON", "CANADA"),
    ("glassdoor", "Toronto, ON", "CANADA"),
    ("indeed", "New York, NY", "USA"),
])
def test_country_bound_boards_are_asked_for_the_channels_country(
        fake_jobspy: Path, site: str, location: str, country: str) -> None:
    assert _asked_country(site, location) == country


def test_a_board_that_takes_no_country_is_not_sent_one(fake_jobspy: Path) -> None:
    assert _asked_country("linkedin", "Auckland") == "usa"  # jobspy's own default: nothing was passed


def test_an_explicit_country_wins_over_the_location() -> None:
    assert job_service.normalize_indeed_country("australia", "Toronto, ON") == "AUSTRALIA"
