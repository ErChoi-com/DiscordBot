"""services.places: reading a location string as places, against a real geo.db.

The database is built by scripts/build_geo_db.py from GeoNames-format rows, so
these run everywhere -- the archive-driven cases in test_new_ats_scrapers need
the full 50MB geo.db and skip without it. Every string here is one a job board
or a channel setting actually produced; scripts/location_sweep.py found them.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from services import places

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quality import properties as P  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_builder():
    spec = importlib.util.spec_from_file_location(
        "build_geo_db", REPO_ROOT / "scripts" / "build_geo_db.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_geo_db"] = module
    spec.loader.exec_module(module)
    return module


builder = _load_builder()

# id, name, lat, lng, country, admin1, population, feature
_CITIES = [
    (6167865, "Toronto", 43.70, -79.42, "CA", "08", 2794356, "PPL"),
    (6078112, "Mississauga", 43.58, -79.66, "CA", "08", 717961, "PPL"),
    (6066513, "Markham", 43.87, -79.26, "CA", "08", 328966, "PPL"),
    (5969782, "Hamilton", 43.23, -79.85, "CA", "08", 569353, "PPL"),
    (5911592, "Burlington", 43.39, -79.84, "CA", "08", 186948, "PPL"),
    (6058560, "London", 42.98, -81.23, "CA", "08", 383822, "PPL"),
    (6176823, "Waterloo", 43.47, -80.52, "CA", "08", 104986, "PPL"),
    (4880889, "Waterloo", 42.49, -92.34, "US", "IA", 68460, "PPL"),
    (6077243, "Montréal", 45.51, -73.59, "CA", "10", 1762949, "PPL"),
    (6173331, "Verdun", 45.46, -73.57, "CA", "10", 69229, "PPLX"),
    (6173017, "Vancouver", 49.25, -123.12, "CA", "02", 662248, "PPL"),
    (5379439, "Ontario", 34.06, -117.65, "US", "CA", 175265, "PPL"),
    (5367929, "Long Beach", 33.77, -118.19, "US", "CA", 466742, "PPL"),
    (5125123, "Long Beach", 40.59, -73.66, "US", "NY", 33275, "PPL"),
    (5368361, "Los Angeles", 34.05, -118.24, "US", "CA", 3820914, "PPL"),
    (5357527, "Hollywood", 34.10, -118.33, "US", "CA", 167664, "PPLX"),
    (5128581, "New York City", 40.71, -74.01, "US", "NY", 8804190, "PPL"),
    (4140963, "Washington", 38.90, -77.04, "US", "DC", 689545, "PPLC"),
    (5809844, "Seattle", 47.61, -122.33, "US", "WA", 737015, "PPLA2"),
    (4699066, "Houston", 29.76, -95.36, "US", "TX", 2304580, "PPLA2"),
    (4671240, "Burlington", 30.97, -97.61, "US", "TX", 0, "PPL"),   # no population: GeoNames has many
    (2643743, "London", 51.51, -0.13, "GB", "ENG", 8961989, "PPLC"),
    (2650225, "Edinburgh", 55.95, -3.20, "GB", "SCT", 464990, "PPLA"),
    (3573197, "Hamilton", 32.29, -64.78, "BM", "03", 1010, "PPLC"),
]

_ADMIN1 = [
    ("CA.08", "Ontario", 6093943), ("CA.10", "Quebec", 6115047),
    ("CA.02", "British Columbia", 5909050), ("US.CA", "California", 5332921),
    ("US.NY", "New York", 5128638), ("US.DC", "District of Columbia", 4138106),
    ("US.WA", "Washington", 5815135), ("US.TX", "Texas", 4736286),
    ("US.FL", "Florida", 4155751), ("US.IA", "Iowa", 4862182), ("GB.ENG", "England", 6269131),
    ("GB.SCT", "Scotland", 2638360), ("BM.03", "Hamilton", 3573195),
    ("MX.02", "Baja California", 4017700),
]

# iso, iso3, name, population, languages, geonameid
_COUNTRIES = [
    ("CA", "CAN", "Canada", 37058856, "en-CA,fr-CA", 6251999),
    ("US", "USA", "United States", 327167434, "en-US,es-US", 6252001),
    ("GB", "GBR", "United Kingdom", 66488991, "en-GB", 2635167),
    ("BM", "BMU", "Bermuda", 63968, "en-BM", 3573345),
    ("MX", "MEX", "Mexico", 126190788, "es-MX", 3996063),
]

# Trimmed alternateNames rows: geonameid, language, name.
_ALTERNATES = [
    (5128581, "en", "NYC"), (5128581, "abbr", "NYC"), (5128581, "en", "New York"),
    (4017700, "abbr", "BC"),        # Baja California: "BC" is two provinces' code
    (2635167, "en", "UK"), (2635167, "abbr", "UK"),
]


def _city_line(gid, name, lat, lng, country, admin1, population, feature):
    cols = [""] * 19
    cols[0], cols[1], cols[2] = str(gid), name, name
    cols[4], cols[5], cols[7] = str(lat), str(lng), feature
    cols[8], cols[10], cols[14] = country, admin1, str(population)
    return "\t".join(cols)


def _country_line(iso, iso3, name, population, languages, gid):
    cols = [""] * 19
    cols[0], cols[1], cols[4], cols[7], cols[15], cols[16] = (
        iso, iso3, name, str(population), languages, str(gid))
    return "\t".join(cols)


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    raw = tmp_path_factory.mktemp("geonames")
    (raw / "cities500.txt").write_text(
        "\n".join(_city_line(*row) for row in _CITIES) + "\n", encoding="utf-8")
    (raw / "admin1CodesASCII.txt").write_text(
        "\n".join(f"{code}\t{name}\t{name}\t{gid}" for code, name, gid in _ADMIN1) + "\n",
        encoding="utf-8")
    (raw / "countryInfo.txt").write_text(
        "#ISO\n" + "\n".join(_country_line(*row) for row in _COUNTRIES) + "\n", encoding="utf-8")
    (raw / "alternateNames500.txt").write_text(
        "\n".join(f"{gid}\t{lang}\t{name}\t\t\t" for gid, lang, name in _ALTERNATES) + "\n",
        encoding="utf-8")
    out = raw / "geo.db"
    builder.build(raw / "cities500.txt", raw / "admin1CodesASCII.txt", out,
                  raw / "countryInfo.txt", raw / "alternateNames500.txt")
    return places.load_index(out)


def _posting(index, text):
    return [(p.name, p.kind, p.country, p.admin1) for p in places.read_posting(index, text) or ()]


def _setting(index, text):
    return [(p.name, p.kind, p.country, p.admin1) for p in places.read_setting(index, text)]


def _matches(index, posting, setting):
    wanted = places.read_setting(index, setting)
    posted = places.read_posting(index, posting)
    assert wanted and posted, f"{setting!r} or {posting!r} read as nothing"
    return places.covers(wanted, posted, remote="remote" in posting.lower())


# ── Settings: one location, each later part higher in the hierarchy ─────────

def test_ontario_canada_is_the_province(index):
    assert _setting(index, "Ontario, Canada") == [("Ontario", "region", "CA", "08")]
    assert _setting(index, "ON, Canada") == [("Ontario", "region", "CA", "08")]


def test_a_region_qualifier_picks_the_smaller_same_named_city(index):
    assert _setting(index, "Long Beach, New York") == [("Long Beach", "city", "US", "NY")]
    assert _setting(index, "Long Beach") == [("Long Beach", "city", "US", "CA")]
    assert _setting(index, "London, Canada") == [("London", "city", "CA", "08")]


def test_a_level_may_be_left_out(index):
    assert _setting(index, "Markham, Canada") == [("Markham", "city", "CA", "08")]
    assert _setting(index, "Toronto, ON, Canada") == _setting(index, "Toronto, Canada")


def test_a_setting_is_typed_by_a_person_so_codes_may_be_lowercase(index):
    assert _setting(index, "toronto, on") == [("Toronto", "city", "CA", "08")]
    assert _setting(index, "Toronto OR Vancouver") == [
        ("Toronto", "city", "CA", "08"), ("Vancouver", "city", "CA", "02")]


def test_commas_are_never_a_second_location(index):
    """Every part is a parameter of the first. A region or country that does
    not fit it is higher up, so wins; a city outside its province is not a
    parameter of it at all."""
    assert _setting(index, "Toronto, Vancouver") == [("Toronto", "city", "CA", "08")]
    assert _setting(index, "ON, BC") == [("British Columbia", "region", "CA", "02")]
    assert _setting(index, "Toronto, Ontario, Houston") == [("Toronto", "city", "CA", "08")]


def test_a_neighbourhood_geonames_does_not_link_is_in_the_city_after_it(index):
    """GeoNames does not put Mississauga inside Toronto; the setting does."""
    assert _setting(index, "Mississauga, Toronto") == [("Toronto", "city", "CA", "08")]
    assert _matches(index, "Mississauga, Toronto, ON", "Toronto, ON")


def test_a_higher_part_reads_the_earlier_parts_again_inside_it(index):
    """"Mississauga, Toronto, BC" has no place in BC but Vancouver would; the
    earliest part that has one there is the place."""
    assert _setting(index, "Toronto, Mississauga, Vancouver, BC") == [("Vancouver", "city", "CA", "02")]
    assert _setting(index, "Toronto, Ontario, Washington") == [("Washington", "region", "US", "WA")]


# ── Postings ────────────────────────────────────────────────────────────────

def test_ontario_ca_on_a_job_board_is_the_californian_city(index):
    assert _posting(index, "Ontario, CA") == [("Ontario", "city", "US", "CA")]
    assert _posting(index, "Toronto, ON, CA") == [("Toronto", "city", "CA", "08")]


def test_a_posting_code_must_be_uppercase(index):
    """In a posting "in" and "or" are words, not Indiana and Oregon."""
    assert _posting(index, "Toronto, on") == _posting(index, "Toronto")
    assert places._Reader(index, loose_codes=False).is_code("on") is False


def test_a_code_the_next_part_contradicts_is_dropped(index):
    """"ON, US" is not Ontario plus somewhere in the United States."""
    assert _posting(index, "ON, US") == [("United States", "country", "US", "")]


def test_an_ambiguous_code_is_first_a_state_or_province(index):
    """Boards write "City, ST" for American and Canadian places: CA alone is
    California, not the larger Canada, and BC British Columbia, not Baja
    California. A later part still picks another bearer."""
    assert _posting(index, "BC") == [("British Columbia", "region", "CA", "02")]
    assert _posting(index, "CA") == [("California", "region", "US", "CA")]
    assert _posting(index, "Orange County, CA") == [("California", "region", "US", "CA")]
    assert _posting(index, "Toronto, CA") == [("Toronto", "city", "CA", "08")]


def test_an_unknown_town_before_a_region_that_lacks_it_reads_as_the_region(index):
    """Burlington, TX is not the Ontario city -- the Texas one has no population
    and must still not lose to it."""
    assert _posting(index, "Burlington, TX") == [("Burlington", "city", "US", "TX")]
    assert _posting(index, "Hamilton, TX") == [("Texas", "region", "US", "TX")]


def test_a_trailing_country_qualifies_the_place_before_it(index):
    assert _posting(index, "Edinburgh, Scotland, United Kingdom, GB") == [
        ("Edinburgh", "city", "GB", "SCT")]
    assert not _matches(index, "Edinburgh, Scotland, United Kingdom, GB", "London, UK")


def test_the_widest_part_wins_a_contradiction(index):
    """The last part is the top of the hierarchy; what it does not hold is dropped."""
    assert _posting(index, "Toronto (ON), Quebec") == [("Quebec", "region", "CA", "10")]


def test_dotted_codes_are_codes(index):
    assert _posting(index, "Washington, D.C.") == [("Washington", "city", "US", "DC")]
    assert _posting(index, "Remote, U.S.") == [("United States", "country", "US", "")]
    assert not _matches(index, "Seattle, Washington", "Washington, DC")


def test_or_is_the_only_separator_and_capital_or_in_a_posting_is_oregon(index):
    assert _posting(index, "Toronto or Vancouver") == [
        ("Toronto", "city", "CA", "08"), ("Vancouver", "city", "CA", "02")]
    assert _posting(index, "Toronto, ON; Vancouver, BC") == [("Vancouver", "city", "CA", "02")]
    assert _posting(index, "Montréal ou Toronto") == []
    assert _posting(index, "Toronto OR Vancouver") == []


def test_a_floor_number_is_not_florida(index):
    assert _posting(index, "New York City, One Penn Plaza, 35th FL") == [
        ("New York City", "city", "US", "NY")]


def test_the_same_name_twice_is_one_place(index):
    assert _posting(index, "Hamilton - 90 Chedmac Drive, Hamilton, Ontario") == [
        ("Hamilton", "city", "CA", "08")]
    assert _posting(index, "Hamilton, Hamilton") == [("Hamilton", "city", "CA", "08")]
    assert _posting(index, "New York, NY") == [("New York City", "city", "US", "NY")]
    assert _posting(index, "UK, United Kingdom") == [("United Kingdom", "country", "GB", "")]


def test_codes_run_into_a_name_read_largest_last(index):
    assert _posting(index, "US-CA-Los Angeles") == [("Los Angeles", "city", "US", "CA")]
    assert _posting(index, "CA-ON-Toronto") == [("Toronto", "city", "CA", "08")]


def test_an_unqualified_name_is_its_largest_bearer(index):
    """However close the call: Waterloo, Ontario is only 1.5x Waterloo, Iowa.
    A posting that means the smaller one says so."""
    assert _posting(index, "London") == [("London", "city", "GB", "ENG")]
    assert _posting(index, "Waterloo") == [("Waterloo", "city", "CA", "08")]
    assert _posting(index, "Waterloo, Iowa") == [("Waterloo", "city", "US", "IA")]
    assert _matches(index, "Waterloo", "Ontario, Canada")
    assert not _matches(index, "Waterloo, IA", "Ontario, Canada")


def test_a_same_named_place_inside_the_winner_is_not_a_rival(index):
    """"New York" is the state and the city in it, so a New York City search
    still finds it -- and a search elsewhere in the state does not."""
    assert _posting(index, "New York") == [
        ("New York", "region", "US", "NY"), ("New York City", "city", "US", "NY")]
    assert _matches(index, "New York", "New York City")
    assert not _matches(index, "New York", "Long Beach, New York")


def test_sections_are_inside_their_city_but_neighbours_are_not(index):
    assert _matches(index, "Verdun, QC", "Montreal, Quebec")
    assert _matches(index, "Hollywood, CA", "Los Angeles")
    assert not _matches(index, "Mississauga, ON", "Toronto, ON")
    assert _matches(index, "Mississauga, ON", "Ontario, Canada")


def test_the_ontario_channel_takes_ontario_and_nothing_else(index):
    """The complaint this module was written for: American postings in an
    Ontario channel."""
    setting = "Ontario, Canada"
    assert _matches(index, "Toronto, ON", setting)
    assert _matches(index, "Burlington, ON, CA", setting)
    assert _matches(index, "Remote - Canada", setting)
    assert not _matches(index, "Ontario, CA", setting)
    assert not _matches(index, "Ontario, CA, US", setting)
    assert not _matches(index, "Burlington, TX", setting)
    assert not _matches(index, "Long Beach, CA", setting)
    assert not _matches(index, "Montréal, QC", setting)


# ── templates ────────────────────────────────────────────────────────────────

_PIECES = ["Montréal", "MÜNCHEN", "Saint", "Sainte", "St.", "Ft", "Mt", "Fort", "Kraków", "São", "Øresund",
           "John's", "ʻEwa", "Ærø", "Łódź", "Þórshöfn", "Đà Nẵng", "İzmir", "Москва", "Αθήνα", "বেঙ্গালুরু",
           "東京", "Winston-Salem", "N.Y.", "ﬁnd", "Ｔｏｋｙｏ", "Œuvre", "a’b", "x`y", "1st"]
_JUNK = " \t-–—,;:/()&'’.·\u00a0\u200b\u0301"


def _place_names(rng):
    """Real-looking names from many scripts, joined and broken up with the
    punctuation, spaces and stray combining marks place data comes with."""
    out = []
    for _ in range(rng.randint(0, 5)):
        out.append(rng.choice(_PIECES) if rng.random() < 0.8 else chr(rng.randint(0x20, 0x2FFF)))
        out.append("".join(rng.choice(_JUNK) for _ in range(rng.randint(0, 3))))
    return "".join(out)


def test_fold_is_the_builders_fold():
    """The index is keyed by the builder's fold and looked up by this one; a
    divergence silently stops every accented name from matching."""
    P.matches_reference(places.fold, builder.fold, _place_names, seeds=range(400))


def test_folding_a_folded_name_changes_nothing():
    """A name read back out of geo.db and looked up again must find itself."""
    P.idempotent(places.fold, _place_names, seeds=range(400))
