"""Ambiguous city names must resolve to the well-known city, not an arbitrary one.

The old one-row-per-spelling table held no population and sat in GeoNames id
order, so `_lookup_city` returning entries[0] resolved "Toronto" to AU -- a
5,670-person town in New South Wales -- ahead of Toronto, Ontario.
_infer_country then reported AU for the search and CA for the job, and
_matches_location rejected every Toronto posting for a search that said
"Toronto". Silent, and in the direction of showing nothing.

These build geo.db with the real builder, in the id order GeoNames uses, and
read it through geo_db's own loader.
"""
import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest

from services import places
from services.jba.geo_db import load_geo_lookup_from_db

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_builder():
    spec = importlib.util.spec_from_file_location(
        "build_geo_db", REPO_ROOT / "scripts" / "build_geo_db.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_geo_db"] = module
    spec.loader.exec_module(module)
    return module


builder = _load_builder()


def _city_row(geonameid, name, country, admin1, population):
    cols = [""] * 19
    cols[0], cols[1], cols[2] = str(geonameid), name, name
    cols[4], cols[5], cols[7] = "0", "0", "PPL"
    cols[8], cols[10], cols[14] = country, admin1, str(population)
    return "\t".join(cols)


@pytest.fixture
def build(tmp_path):
    def _build(city_rows):
        cities = tmp_path / "cities500.txt"
        cities.write_text("\n".join(_city_row(*row) for row in city_rows) + "\n", encoding="utf-8")
        admin1 = tmp_path / "admin1CodesASCII.txt"
        admin1.write_text("\n".join([
            "AU.02\tNew South Wales\tNew South Wales\t2155400",
            "CA.08\tOntario\tOntario\t6093943",
            "US.OH\tOhio\tOhio\t5165418",
            "US.IL\tIllinois\tIllinois\t4896861",
        ]) + "\n", encoding="utf-8")
        out = tmp_path / "geo.db"
        builder.build(cities, admin1, out)
        places._shared.pop(out.resolve(), None)
        return out
    yield _build
    places._shared.pop((tmp_path / "geo.db").resolve(), None)


# Id order puts the small AU town first, which is what the real data does.
_TORONTOS = [
    (2146268, "Toronto", "AU", "02", 5670),
    (6167865, "Toronto", "CA", "08", 2794356),
    (5174095, "Toronto", "US", "OH", 4882),
]


def test_ambiguous_city_resolves_to_the_most_populous_country(build):
    cities, _, _ = load_geo_lookup_from_db(build(_TORONTOS))
    assert [cc for cc, _a1 in cities["toronto"]] == ["CA", "AU", "US"]


def test_unambiguous_city_is_untouched(build):
    cities, _, _ = load_geo_lookup_from_db(build([(5962442, "Guelph", "CA", "08", 121688)]))
    assert cities["guelph"] == [("CA", "08")]


def test_lookup_is_case_and_accent_blind(build):
    """The spelling is the fold's business, not a row per spelling."""
    cities, _, _ = load_geo_lookup_from_db(build(_TORONTOS + [(6077243, "Montréal", "CA", "08", 1762949)]))
    assert cities["TORONTO"] == cities["Toronto"] == cities["toronto"]
    assert cities["montreal"] == cities["MONTRÉAL"] == cities["Montréal"] == [("CA", "08")]


def test_a_city_with_no_population_sorts_last_but_is_kept(build):
    """A town GeoNames gives no population must not be dropped, only ranked
    below the ones it does."""
    cities, _, _ = load_geo_lookup_from_db(build([
        (1, "Springfield", "US", "OH", 0),
        (2, "Springfield", "US", "IL", 116565),
    ]))
    assert cities["springfield"] == [("US", "IL"), ("US", "OH")]


def test_a_geo_db_built_before_places_raises_for_the_caller_to_degrade(tmp_path):
    """ats_service catches this and falls back to text matching until
    sync_geonames rebuilds; an empty lookup would instead match nothing."""
    old = tmp_path / "geo.db"
    conn = sqlite3.connect(old)
    conn.execute("CREATE TABLE geo_cities (city_lower TEXT, country_code TEXT, admin1_code TEXT)")
    conn.execute("INSERT INTO geo_cities VALUES ('toronto', 'CA', '08')")
    conn.commit()
    conn.close()

    with pytest.raises(sqlite3.OperationalError):
        load_geo_lookup_from_db(old)
    assert old.resolve() not in places._shared, "a failed load must not be cached"
