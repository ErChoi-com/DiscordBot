"""Building data/geo.db from the tracked GeoNames sources.

data/geo.db is ~50 MB and gitignored, so a fresh clone has none. sqlite3.connect
CREATES an empty file rather than failing, so the absence surfaces as
"no such table: places" on the first ATS location lookup.

One row per place: its other names ("Munich", "Muenchen") share one
`alt_names` box, folded the way services.places.fold folds a lookup.

These build a real database from real GeoNames-format fixtures and query it the
way the app does, rather than asserting on row counts alone.
"""
from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest

from services import ats_service

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_builder():
    path = REPO_ROOT / "scripts" / "build_geo_db.py"
    spec = importlib.util.spec_from_file_location("build_geo_db", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_geo_db"] = module
    spec.loader.exec_module(module)
    return module


builder = _load_builder()


# GeoNames cities500 rows: 19 tab-separated columns.
def _city_row(geonameid, name, ascii_name, alternates, lat, lng, country, admin1, population,
              feature="PPL"):
    cols = [""] * 19
    cols[0], cols[1], cols[2], cols[3] = str(geonameid), name, ascii_name, alternates
    cols[4], cols[5], cols[7] = str(lat), str(lng), feature
    cols[8], cols[10], cols[14] = country, admin1, str(population)
    return "\t".join(cols)


def _place(out, name_norm, kind="city"):
    conn = sqlite3.connect(out)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT * FROM places WHERE name_norm = ? AND kind = ? ORDER BY population DESC",
        (name_norm, kind),
    ).fetchone()
    conn.close()
    return row


@pytest.fixture
def sources(tmp_path):
    cities = tmp_path / "cities500.txt"
    cities.write_text("\n".join([
        _city_row(1, "Toronto", "Toronto", "Toronto,TOR", 43.7, -79.4, "CA", "08", 2731571),
        _city_row(2, "München", "Muenchen", "Munich,Muenchen,MUC", 48.1, 11.5, "DE", "02", 1260391),
        # Same city name in a different country: population decides the winner.
        _city_row(3, "London", "London", "London", 51.5, -0.12, "GB", "ENG", 8961989),
        _city_row(4, "London", "London", "London", 42.98, -81.24, "CA", "08", 383822),
    ]) + "\n", encoding="utf-8")

    admin1 = tmp_path / "admin1CodesASCII.txt"
    admin1.write_text("\n".join([
        "CA.08\tOntario\tOntario\t6093943",
        "DE.02\tBavaria\tBavaria\t2951839",
        "GB.ENG\tEngland\tEngland\t6269131",
        # Accented name: the shipped DB stores this class of row mojibake'd.
        "AD.06\tSant Julià de Loria\tSant Julia de Loria\t3039162",
    ]) + "\n", encoding="utf-8")
    return cities, admin1


def test_build_produces_every_table_the_lookups_need(sources, tmp_path):
    cities, admin1 = sources
    out = tmp_path / "geo.db"
    builder.build(cities, admin1, out)

    conn = sqlite3.connect(out)
    # The old table names live on as views over `places`.
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
    conn.close()

    assert set(builder.REQUIRED_TABLES) <= tables
    # The (now unused) Glassdoor location cache table is still part of the schema.
    assert "glassdoor_location_cache" in tables


def test_locations_carry_normalized_keys_matching_geolocation(sources, tmp_path):
    """locations.city_norm is compared against geolocation.normalize() output at
    query time; any divergence silently stops every city from matching."""
    from services.jba.geolocation import normalize as app_normalize

    cities, admin1 = sources
    out = tmp_path / "geo.db"
    builder.build(cities, admin1, out)

    conn = sqlite3.connect(out)
    row = conn.execute(
        "SELECT city, city_norm, admin, admin_norm, country FROM locations WHERE city = 'München'"
    ).fetchone()
    conn.close()

    assert row is not None, "accented city name was not stored"
    city, city_norm, admin, admin_norm, country = row
    assert city_norm == app_normalize(city) == "munchen"
    assert admin == "Bavaria" and admin_norm == app_normalize("Bavaria")
    assert country == "DE"


def test_accented_admin1_survives_as_utf8(sources, tmp_path):
    """The name is kept as written; the lookup key is its fold, the one
    services.places computes from whatever a posting spells."""
    from services.places import fold

    cities, admin1 = sources
    out = tmp_path / "geo.db"
    builder.build(cities, admin1, out)

    region = _place(out, fold("Sant Julià de Loria"), kind="region")
    assert region is not None
    assert region["name"] == "Sant Julià de Loria", "accented admin1 was mangled"
    conn = sqlite3.connect(out)
    names = {r[0] for r in conn.execute("SELECT name_lower FROM geo_admin1_by_name")}
    conn.close()
    assert "sant julia de loria" in names


def test_alternate_names_share_one_box_on_the_city_row(sources, tmp_path):
    """Alternates are why 'Muenchen' and 'MUC' find Munich -- as names of the
    one München row, not rows of their own."""
    cities, admin1 = sources
    out = tmp_path / "geo.db"
    builder.build(cities, admin1, out)

    conn = sqlite3.connect(out)
    rows = conn.execute("SELECT name, name_norm, alt_names FROM places "
                        "WHERE country = 'DE' AND kind = 'city'").fetchall()
    conn.close()

    assert len(rows) == 1, "one place, one row"
    name, name_norm, alt_names = rows[0]
    assert name == "München" and name_norm == "munchen"
    # The ASCII spelling folds to a different key, so it is kept; the primary
    # name is never repeated in the box.
    assert set(alt_names.split("|")) == {"muenchen", "munich", "muc"}


def test_short_alternates_are_dropped_but_short_primaries_kept(tmp_path):
    """Two-letter alternates ('al', 'do') are stray tokens -- admitting them
    misreads ordinary words as cities. A genuinely short PRIMARY name must
    still be indexed."""
    cities = tmp_path / "cities500.txt"
    cities.write_text(
        _city_row(1, "Ai", "Ai", "al,do,Aitown", 35.0, 139.0, "JP", "01", 5000) + "\n",
        encoding="utf-8",
    )
    admin1 = tmp_path / "admin1CodesASCII.txt"
    admin1.write_text("JP.01\tHokkaido\tHokkaido\t2130037\n", encoding="utf-8")
    out = tmp_path / "geo.db"
    builder.build(cities, admin1, out)

    row = _place(out, "ai")
    assert row is not None, "a short PRIMARY name must still be indexed"
    assert row["alt_names"].split("|") == ["aitown"]


def test_build_is_idempotent_and_replaces_an_existing_db(sources, tmp_path):
    cities, admin1 = sources
    out = tmp_path / "geo.db"
    first = builder.build(cities, admin1, out)
    second = builder.build(cities, admin1, out)

    assert first == second
    conn = sqlite3.connect(out)
    count = conn.execute("SELECT COUNT(*) FROM locations").fetchone()[0]
    conn.close()
    assert count == first["city"] == 4, "rebuild appended instead of replacing"
    assert builder.schema_version(out) == builder.SCHEMA_VERSION


def test_schema_version_is_none_for_a_db_from_before_places(tmp_path):
    """sync_geonames rebuilds when this is not SCHEMA_VERSION: a geo.db built
    before `places` has no _meta, and must read as outdated, not crash."""
    old = tmp_path / "old.db"
    conn = sqlite3.connect(old)
    conn.execute("CREATE TABLE geo_cities (city_lower TEXT)")
    conn.commit()
    conn.close()

    assert builder.schema_version(old) is None
    assert builder.schema_version(tmp_path / "absent.db") is None


# ---------------------------------------------------------------------------
# Tagged alternate names (alternateNamesV2, trimmed) and city sections
# ---------------------------------------------------------------------------

def _country_row(iso, iso3, name, population, languages, geonameid):
    cols = [""] * 19
    cols[0], cols[1], cols[4], cols[7] = iso, iso3, name, str(population)
    cols[15], cols[16] = languages, str(geonameid)
    return "\t".join(cols)


def _alternate_row(row_id, geonameid, language, name, historic=""):
    # alternateNameId, geonameid, isolanguage, name, isPreferred, isShort,
    # isColloquial, isHistoric, from, to
    return "\t".join([str(row_id), str(geonameid), language, name, "", "", "", historic, "", ""])


@pytest.fixture
def tagged_sources(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "cities500.txt").write_text("\n".join([
        _city_row(6167865, "Toronto", "Toronto", "", 43.7, -79.4, "CA", "08", 2794356),
        _city_row(6077243, "Montréal", "Montreal", "", 45.5, -73.6, "CA", "10", 1762949),
        _city_row(6078112, "Mississauga", "Mississauga", "", 43.58, -79.66, "CA", "08", 717961),
        # Sections of Toronto and of Montreal: cities500's PPLX.
        _city_row(9001, "The Annex", "The Annex", "", 43.67, -79.40, "CA", "08", 15000, "PPLX"),
        _city_row(9002, "Verdun", "Verdun", "", 45.46, -73.57, "CA", "10", 69229, "PPLX"),
        # A section far from any larger place of its region stays unlinked.
        _city_row(9003, "Lone Section", "Lone Section", "", 56.0, -90.0, "CA", "08", 800, "PPLX"),
        _city_row(5128581, "New York City", "New York City", "", 40.71, -74.0, "US", "NY", 8804190),
    ]) + "\n", encoding="utf-8")
    (raw / "admin1CodesASCII.txt").write_text("\n".join([
        "CA.08\tOntario\tOntario\t6093943",
        "CA.10\tQuebec\tQuebec\t6115047",
        "US.NY\tNew York\tNew York\t5128638",
    ]) + "\n", encoding="utf-8")
    (raw / "countryInfo.txt").write_text("\n".join([
        "#ISO\tISO3\t...",
        _country_row("CA", "CAN", "Canada", 37058856, "en-CA,fr-CA,iu", 6251999),
        _country_row("US", "USA", "United States", 327167434, "en-US,es-US,haw,fr", 6252001),
    ]) + "\n", encoding="utf-8")
    full = tmp_path / "alternateNamesV2.txt"
    full.write_text("\n".join([
        _alternate_row(1, 5128581, "en", "NYC"),
        _alternate_row(2, 5128581, "abbr", "NYC"),
        _alternate_row(3, 5128581, "en", "Big Apple"),
        _alternate_row(4, 5128581, "nl", "Nieuw-Amsterdam", historic="1"),
        _alternate_row(5, 5128581, "ru", "Нью-Йорк"),           # not a language the US writes
        _alternate_row(6, 5128581, "link", "https://en.wikipedia.org/wiki/New_York_City"),
        _alternate_row(7, 6077243, "fr", "Montréal"),
        _alternate_row(8, 6077243, "en", "Montreal"),             # folds to the name itself
        _alternate_row(9, 6167865, "iu", "ᑐᕌᓐᑐ"),                 # an official language of CA
        _alternate_row(10, 6093943, "abbr", "ON"),
        _alternate_row(11, 6251999, "en", "Canada"),
        _alternate_row(12, 42, "en", "Somewhere not in cities500"),
        _alternate_row(13, 5128581, "es", "Nueva York"),
        _alternate_row(14, 5128581, "post", "10001"),
    ]) + "\n", encoding="utf-8")
    return raw, full


def _trim(raw, full, out):
    countries = builder.load_countries(raw / "countryInfo.txt")
    owner = builder.place_countries(raw / "cities500.txt", raw / "admin1CodesASCII.txt",
                                    raw / "countryInfo.txt")
    return builder.trim_alternate_names(
        full, out, owner, {code: info["languages"] for code, info in countries.items()})


def test_trim_keeps_only_places_held_in_languages_their_country_writes(tagged_sources):
    raw, full = tagged_sources
    out = raw / "alternateNames500.txt"
    kept = _trim(raw, full, out)

    rows = [line.split("\t")[:3] for line in out.read_text(encoding="utf-8").splitlines()]
    assert kept == len(rows)
    names = {name for _gid, _lang, name in rows}
    assert {"NYC", "Big Apple", "Nueva York", "ᑐᕌᓐᑐ", "ON", "Canada"} <= names
    assert "Nieuw-Amsterdam" not in names, "a historic name reads as the city of today"
    assert "Нью-Йорк" not in names
    assert not any(name.startswith("https:") or name == "10001" for name in names)
    assert "Somewhere not in cities500" not in names


def test_trim_to_zip_is_byte_identical_for_the_same_names(tagged_sources, tmp_path):
    """The workflow republishes only when a checksum moves; a zip stamped with
    the time of the run would move every week."""
    import zipfile

    raw, full = tagged_sources
    first, second = tmp_path / "a" / "alt.zip", tmp_path / "b" / "alt.zip"
    first.parent.mkdir()
    second.parent.mkdir()
    _trim(raw, full, first)
    _trim(raw, full, second)

    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as bundle:
        assert bundle.namelist() == [builder.ALTERNATES_FILE.name]
    assert not list(first.parent.glob("*.part")), "temporary files left behind"


def test_build_with_tagged_names_fills_names_and_codes(tagged_sources, tmp_path):
    raw, full = tagged_sources
    _trim(raw, full, raw / "alternateNames500.txt")
    out = tmp_path / "geo.db"
    builder.build(raw / "cities500.txt", raw / "admin1CodesASCII.txt", out,
                  raw / "countryInfo.txt", raw / "alternateNames500.txt")

    nyc = _place(out, "new york city")
    assert {"nyc", "big apple", "nueva york"} <= set(nyc["alt_names"].split("|"))
    assert "NYC" in nyc["codes"].split("|"), "an abbreviation is a code too"
    assert "nieuw" not in nyc["alt_names"]

    montreal = _place(out, "montreal")
    assert montreal["name"] == "Montréal"
    assert montreal["alt_names"] == "", "a spelling that folds to the name is not another name"

    assert "ON" in _place(out, "ontario", kind="region")["codes"].split("|")
    assert {"CA", "CAN"} <= set(_place(out, "canada", kind="country")["codes"].split("|"))


def test_sections_link_to_the_city_they_are_part_of(tagged_sources, tmp_path):
    """GeoNames marks a section of a city (PPLX) but not which city; the build
    links it, so a Toronto search takes an Annex posting. Mississauga is a PPL
    beside Toronto and must stay a city of its own."""
    raw, _full = tagged_sources
    out = tmp_path / "geo.db"
    builder.build(raw / "cities500.txt", raw / "admin1CodesASCII.txt", out, raw / "countryInfo.txt")

    assert _place(out, "the annex")["parent"] == 6167865
    assert _place(out, "verdun")["parent"] == 6077243
    assert _place(out, "lone section")["parent"] == 0
    assert _place(out, "mississauga")["parent"] == 0
    assert _place(out, "toronto")["parent"] == 0


def test_built_db_answers_the_real_lookup_query(sources, tmp_path):
    """Exercise geo_db's own loader against the built file, not a hand-written
    query -- that is what the app actually calls."""
    from services.jba import geo_db

    cities, admin1 = sources
    out = tmp_path / "geo.db"
    builder.build(cities, admin1, out)

    maps = geo_db.build_lookup_from_db(out)
    assert maps["city"]["toronto"] == pytest.approx([43.7, -79.4])
    # Two Londons: the more populous one wins the bare-city key.
    assert maps["city"]["london"] == pytest.approx([51.5, -0.12])
    # Disambiguated keys keep both.
    assert maps["city_country"]["london|CA"] == pytest.approx([42.98, -81.24])


def test_check_rejects_a_missing_or_empty_database(tmp_path, capsys):
    assert builder.check(tmp_path / "absent.db") is False
    assert "does not exist" in capsys.readouterr().out

    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()          # what connect() silently creates
    assert builder.check(empty) is False
    assert "missing tables" in capsys.readouterr().out


def test_check_rejects_a_database_whose_tables_exist_but_are_empty(tmp_path, capsys):
    """Distinct from the no-tables case above, which short-circuits earlier. A
    build interrupted after schema creation leaves exactly this state, and it
    would answer every lookup with 'no such city' rather than an error."""
    partial = tmp_path / "partial.db"
    conn = sqlite3.connect(partial)
    conn.executescript(builder._SCHEMA)
    conn.commit()
    conn.close()

    assert builder.check(partial) is False
    assert "is empty" in capsys.readouterr().out


def test_check_accepts_a_freshly_built_database(sources, tmp_path, capsys):
    cities, admin1 = sources
    out = tmp_path / "geo.db"
    builder.build(cities, admin1, out)

    assert builder.check(out) is True


# ---------------------------------------------------------------------------
# Degradation when the database is absent
# ---------------------------------------------------------------------------

def test_missing_geo_db_degrades_instead_of_raising(monkeypatch, capsys):
    """A fresh host has no geo.db. That must not take the ATS scrape down."""
    def _boom():
        raise sqlite3.OperationalError("no such table: geo_cities")

    monkeypatch.setattr(ats_service, "_load_geo_lookup", _boom)
    monkeypatch.setattr(ats_service, "_geo_loaded", False)
    # The warning is printed on the first failure only; an earlier test may
    # already have counted one.
    monkeypatch.setattr(ats_service, "_geo_failures", 0)
    monkeypatch.setattr(ats_service, "_geo_cities", {})
    monkeypatch.setattr(ats_service, "_geo_admin1_name", {})

    ats_service._ensure_geo_loaded()          # must not raise

    out = capsys.readouterr().out
    assert "geo.db unavailable" in out and "build_geo_db.py" in out
    # Country matching still works -- it comes from pycountry, not geo.db.
    assert ats_service._iso_country_codes, "country codes should still load"
