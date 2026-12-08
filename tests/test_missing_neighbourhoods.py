"""Toronto neighbourhoods geo.db has no entry for still pass a city search.

"North York, Ontario" and "Scarborough, ON" used to read as the whole
province, which no city search keeps. geo.db here is built by the real
builder and, like the live one, has none of them -- only their namesakes
abroad.
"""
from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest

from services import ats_service, job_service, places

REPO_ROOT = Path(__file__).resolve().parents[1]

# geonameid, name, country, admin1, population, lat, lng
_CITIES = [
    (1, "Toronto", "CA", "08", 2794356, 43.70011, -79.4163),
    (2, "Vaughan", "CA", "08", 323103, 43.8361, -79.49827),
    (3, "Mississauga", "CA", "08", 668549, 43.5789, -79.6583),
    (4, "Ottawa", "CA", "08", 812129, 45.41117, -75.69812),
    (5, "Scarborough", "GB", "ENG", 108793, 54.27966, -0.40443),
    (6, "York", "GB", "ENG", 144202, 53.95763, -1.08271),
    (7, "North York", "US", "PA", 1914, 39.97565, -76.73219),
    (8, "Woodbridge", "US", "CA", 4000, 38.1546, -121.2547),
    (9, "Ontario", "US", "CA", 175265, 34.06334, -117.65089),
]
_ADMIN1 = [
    "CA.08\tOntario\tOntario\t6093943",
    "GB.ENG\tEngland\tEngland\t6269131",
    "US.PA\tPennsylvania\tPennsylvania\t6254927",
    "US.CA\tCalifornia\tCalifornia\t5332921",
]

_IN_TORONTO = ("North York", "Scarborough", "East York", "Downsview", "Don Mills", "Rexdale")
_IN_VAUGHAN = ("Woodbridge", "Maple")


def _city_row(geonameid, name, country, admin1, population, lat, lng):
    cols = [""] * 19
    cols[0], cols[1], cols[2] = str(geonameid), name, name
    cols[4], cols[5], cols[7] = str(lat), str(lng), "PPL"
    cols[8], cols[10], cols[14] = country, admin1, str(population)
    return "\t".join(cols)


def _build(folder: Path, rows) -> places.PlaceIndex:
    spec = importlib.util.spec_from_file_location("build_geo_db", REPO_ROOT / "scripts" / "build_geo_db.py")
    builder = importlib.util.module_from_spec(spec)
    sys.modules["build_geo_db"] = builder
    spec.loader.exec_module(builder)
    cities, admin1, out = folder / "cities500.txt", folder / "admin1CodesASCII.txt", folder / "geo.db"
    cities.write_text("\n".join(_city_row(*row) for row in rows) + "\n", encoding="utf-8")
    admin1.write_text("\n".join(_ADMIN1) + "\n", encoding="utf-8")
    builder.build(cities, admin1, out)
    return places.load_index(out)


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("hood_geo"), _CITIES)


@pytest.fixture
def geo(index, monkeypatch):
    """The bot's location filter, reading this geo.db."""
    monkeypatch.setattr(ats_service, "_place_index", lambda: index)
    return index


def _matches(posting: str, setting: str, radius: int = 0) -> bool:
    return job_service.matches_channel_location(posting, setting, radius_miles=radius)


@pytest.mark.parametrize("spelling", ["{}, ON", "{}, Ontario", "{}, Ontario, Canada", "{}, ON, CA", "{}, ON, CAN"])
@pytest.mark.parametrize("town", _IN_TORONTO)
def test_a_toronto_neighbourhood_is_in_toronto(geo, town, spelling):
    posting = spelling.format(town)
    assert _matches(posting, "Toronto")
    assert _matches(posting, "Ontario")
    assert _matches(posting, "Canada")
    assert not _matches(posting, "Ottawa", 50)


@pytest.mark.parametrize("spelling", ["{}, ON", "{}, Ontario, Canada", "{}, ON, CA"])
@pytest.mark.parametrize("town", _IN_VAUGHAN)
def test_a_vaughan_community_is_in_vaughan_and_near_toronto(geo, town, spelling):
    posting = spelling.format(town)
    assert _matches(posting, "Vaughan")
    assert _matches(posting, "Toronto", 50)
    assert not _matches(posting, "Toronto")
    assert not _matches(posting, "Ottawa", 50)


@pytest.mark.parametrize(("posting", "radius"), [
    # As the archive writes them.
    ("700 Lawrence Ave W, North York, ON", 0),
    ("Lithia Canada Leasing, Woodbridge, ON L4K 8R1", 50),
    ("Woodbridge, Ontario, CA", 50),  # read as Ontario, California before
    ("woodbridge, Ontario, ca", 50),
    ("East York, ON, Canada, CA", 0),
])
def test_archived_spellings_pass(geo, posting, radius):
    assert _matches(posting, "Toronto", radius)


@pytest.mark.parametrize("posting", [
    "Scarborough", "York", "North York",  # unqualified: the largest bearer, abroad
    "Scarborough, England", "Scarborough, England, United Kingdom", "York, UK",
    "North York, PA", "Woodbridge, CA", "Woodbridge, CA, US",
])
def test_namesakes_elsewhere_stay_out_of_toronto(geo, posting):
    assert not _matches(posting, "Toronto", 50)


@pytest.mark.parametrize("setting", ["Scarborough", "York, UK", "North York"])
def test_a_search_for_the_namesake_does_not_take_toronto(geo, setting):
    assert not _matches("Scarborough, ON", setting, 50)
    assert not _matches("North York, ON", setting, 50)


@pytest.mark.parametrize("posting", ["Newmarket, York, ON", "Newmarket, York, Ontario, Canada"])
def test_york_as_a_region_does_not_move_a_posting_to_toronto(tmp_path, posting):
    newmarket = (21, "Newmarket", "CA", "08", 87942, 44.05011, -79.46631)
    index = _build(tmp_path, [*_CITIES, newmarket])
    assert [p.name for p in places.read_posting(index, posting)] == ["Newmarket"]


@pytest.mark.parametrize("written", ["Scarborough, Ontario", "North York, ON", "Woodbridge, ON"])
def test_a_listing_still_names_the_neighbourhood(index, written):
    [(place, kept)] = places.name_posting(index, written)
    town = written.split(",")[0]
    assert places.place_label(index, place, kept) == f"{town}, Ontario, Canada"


def test_adding_them_replaces_nothing_geo_db_holds(tmp_path):
    """geo.db numbers some places below zero: an entry added under a taken id
    turned countries into neighbourhoods, and "United Arab Emirates" passed
    an Ontario search."""
    index = _build(tmp_path, _CITIES)
    conn = sqlite3.connect(f"file:{tmp_path / 'geo.db'}?mode=ro", uri=True)
    try:
        stored = conn.execute("SELECT id, kind, name FROM places").fetchall()
    finally:
        conn.close()
    assert min(pid for pid, _, _ in stored) < 0, "the case this guards against"
    assert [(pid, index.places[pid].kind, index.places[pid].name) for pid, _, _ in stored] == stored
    assert len(index.places) == len(stored) + len(_IN_TORONTO) + len(_IN_VAUGHAN)


def test_geo_dbs_own_entry_wins(tmp_path):
    own = (20, "Scarborough", "CA", "08", 600000, 43.77223, -79.25666)
    index = _build(tmp_path, [*_CITIES, own])
    bearers = [p for p in index.named("Scarborough") if p.country == "CA"]
    assert [(p.id, p.lat) for p in bearers] == [(20, 43.77223)]


def test_nothing_is_added_without_the_city_around_it(tmp_path):
    index = _build(tmp_path, [row for row in _CITIES if row[1] not in ("Toronto", "Vaughan")])
    assert not [p for town in (*_IN_TORONTO, *_IN_VAUGHAN) for p in index.named(town) if p.country == "CA"]
