"""A channel searching a city also takes postings within its radius.

The radius used to reach only the job boards' search: the bot's own location
filter then dropped every neighbouring town, so a "Toronto" channel with a
50 mile radius never posted a Mississauga job. geo.db here is built by the real
builder from real coordinates.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from services import ats_service, job_match, job_service, places

REPO_ROOT = Path(__file__).resolve().parents[1]

# geonameid, name, country, admin1, population, lat, lng
_CITIES = [
    (1, "Toronto", "CA", "08", 2794356, 43.70011, -79.4163),
    (2, "Mississauga", "CA", "08", 668549, 43.5789, -79.6583),
    (3, "Hamilton", "CA", "08", 519949, 43.25011, -79.84963),
    (4, "Waterloo", "CA", "08", 104986, 43.4668, -80.51639),
    (5, "Ottawa", "CA", "08", 812129, 45.41117, -75.69812),
    (6, "Niagara Falls", "US", "NY", 48632, 43.0945, -79.05671),
    (7, "Quebec", "CA", "10", 528595, 46.81228, -71.21454),
    (8, "Levis", "CA", "10", 130000, 46.80326, -71.17793),
    (9, "New York", "US", "NY", 8804190, 40.71427, -74.00597),
    (10, "Jersey City", "US", "NJ", 262075, 40.72816, -74.07764),
]
_ADMIN1 = [
    "CA.08\tOntario\tOntario\t6093943",
    "CA.10\tQuebec\tQuebec\t6115047",
    "US.NY\tNew York\tNew York\t5128638",
    "US.NJ\tNew Jersey\tNew Jersey\t5101760",
]


def _city_row(geonameid, name, country, admin1, population, lat, lng):
    cols = [""] * 19
    cols[0], cols[1], cols[2] = str(geonameid), name, name
    cols[4], cols[5], cols[7] = str(lat), str(lng), "PPL"
    cols[8], cols[10], cols[14] = country, admin1, str(population)
    return "\t".join(cols)


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("build_geo_db", REPO_ROOT / "scripts" / "build_geo_db.py")
    builder = importlib.util.module_from_spec(spec)
    sys.modules["build_geo_db"] = builder
    spec.loader.exec_module(builder)
    folder = tmp_path_factory.mktemp("radius_geo")
    cities, admin1, out = folder / "cities500.txt", folder / "admin1CodesASCII.txt", folder / "geo.db"
    cities.write_text("\n".join(_city_row(*row) for row in _CITIES) + "\n", encoding="utf-8")
    admin1.write_text("\n".join(_ADMIN1) + "\n", encoding="utf-8")
    builder.build(cities, admin1, out)
    return places.load_index(out)


@pytest.fixture
def geo(index, monkeypatch):
    """The bot's location filter, reading this geo.db."""
    monkeypatch.setattr(ats_service, "_place_index", lambda: index)
    return index


def _matches(posting: str, setting: str, radius: int) -> bool:
    return job_service.matches_channel_location(posting, setting, radius_miles=radius)


@pytest.mark.parametrize("posting", [
    "Mississauga, Ontario, Canada",  # 15 mi
    "Hamilton, Ontario, Canada",     # 36 mi
])
def test_a_town_inside_the_radius_matches(geo, posting):
    assert _matches(posting, "Toronto", 50)


def test_a_town_outside_the_radius_does_not(geo):
    assert not _matches("Waterloo, Ontario, Canada", "Toronto", 50)  # 58 mi
    assert not _matches("Mississauga, Ontario, Canada", "Toronto", 10)


def test_no_radius_means_the_city_alone(geo):
    assert not _matches("Mississauga, Ontario, Canada", "Toronto", 0)
    assert _matches("Toronto, Ontario, Canada", "Toronto", 0)


def test_the_radius_stays_inside_the_country(geo):
    assert not _matches("Niagara Falls, NY", "Toronto", 50)  # 42 mi, across the border


def test_a_province_posting_is_still_not_a_city_match(geo):
    assert not _matches("Ontario, Canada", "Toronto", 50)


def test_the_radius_works_from_either_end_and_for_a_qualified_setting(geo):
    assert _matches("Toronto, ON", "mississauga", 20)
    assert _matches("Mississauga, ON", "Toronto, ON", 25)


def test_each_city_of_an_or_setting_has_the_radius(geo):
    assert _matches("Mississauga, ON", "Ottawa or Toronto", 25)


@pytest.mark.parametrize(("posting", "setting"), [
    # "Quebec" reads as the province and the city in it: it is a province
    # search, which 500 miles must not stretch into Ontario.
    ("Ottawa, Ontario, Canada", "Quebec"),
    # Likewise "New York": 5 miles from the city, but in another state.
    ("Jersey City, NJ", "New York"),
])
def test_a_region_search_is_not_widened_by_the_radius(geo, posting, setting):
    assert not _matches(posting, setting, 500)


# -- every place the bot filters by location passes the radius on --------------

_NEARBY = "Mississauga, Ontario, Canada"


def _channel(radius):
    return {"keywords": "", "location": "Toronto", "radius_miles": radius}


@pytest.mark.parametrize(("radius", "expected"), [(50, 1), (0, 0)])
def test_the_watcher_prefilter_uses_the_channel_radius(geo, radius, expected):
    kept, dropped = job_service.channel_prefilter(
        [{"title": "Intern", "location": _NEARBY}], _channel(radius))
    assert len(kept) == expected
    assert dropped["location"] == 1 - expected


def test_a_scrape_keeps_a_nearby_archived_ats_posting(geo, monkeypatch):
    """The two filters a scrape runs before the watcher sees a row: the
    archived ATS rows, then filter_rows_by_region over everything."""
    from services.jba import day_index, merge_data

    row = {"title": "Intern", "company": "Acme", "location": _NEARBY,
           "_source_site": "greenhouse", "job_url": "https://example.test/jobs/1"}
    monkeypatch.setattr(day_index, "day_entries", lambda day, today: [(1, 1, "greenhouse", _NEARBY, "")])
    monkeypatch.setattr(merge_data, "load_rows_by_id", lambda ids: [dict(row)] if ids else [])

    def scrape(radius):
        return job_service._scrape_filtered_rows_uncached(
            ["greenhouse"], "intern", "Toronto", None, None, 10, radius, "AUTO")

    assert [r["location"] for r in scrape(50)] == [_NEARBY]
    assert scrape(0) == []


def test_best_jobs_scope_uses_the_channel_radius(geo):
    job = job_match.ArchivedJob(
        title="Intern", company="Acme", location=_NEARBY, link="https://example.test/jobs/1",
        site_label="greenhouse", date_posted="")
    assert job_match._matches_channel_scope(job, [], [], location="Toronto", radius_miles=50)
    assert not job_match._matches_channel_scope(job, [], [], location="Toronto")


# ── templates ────────────────────────────────────────────────────────────────

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from quality import properties as P  # noqa: E402

_REGIONS = {"08": "Ontario, Canada", "10": "Quebec, Canada", "NY": "New York, USA", "NJ": "New Jersey, USA"}
# Quebec and New York name a province or state as well as a city: a region
# search is not widened by the radius, so they are left out of the symmetric rule.
_PLAIN_CITIES = [row for row in _CITIES if row[1] not in ("Quebec", "New York")]


def _place(rng, rows=_CITIES):
    _, name, _, admin1, *_ = rng.choice(rows)
    return rng.choice([name, name.lower(), f"{name}, {_REGIONS[admin1]}"])


def _settings(rng):
    return " or ".join(_place(rng) for _ in range(rng.randint(1, 2)))


def test_a_wider_radius_never_loses_a_posting(geo):
    def pairs(rng):
        posting, setting = _place(rng), _settings(rng)
        near, far = sorted(rng.choice([0, 5, 10, 20, 25, 40, 50, 75, 100, 250, 600]) for _ in range(2))
        return (posting, setting, near), (posting, setting, far)

    P.monotonic(lambda case: _matches(*case), pairs, seeds=range(400))


def test_the_radius_is_the_same_from_either_end(geo):
    """Distance does not care which city is the channel's: a Toronto channel
    takes Mississauga within 20 miles exactly when a Mississauga one takes Toronto."""
    def cases(rng):
        return _place(rng, _PLAIN_CITIES), _place(rng, _PLAIN_CITIES), rng.choice([0, 10, 20, 40, 60, 120, 400])

    P.metamorphic(lambda case: _matches(*case), cases, change=lambda c: (c[1], c[0], c[2]),
                  expect=lambda before, after: before == after, seeds=range(400))
