"""Build data/geo.db from the GeoNames source files.

data/geo.db is gitignored, so a fresh clone does not have it. Without it every
ATS location lookup fails -- sqlite3.connect() happily creates an empty
database, so there is no missing-file error to catch.

Inputs (in data/geonames_raw/, pulled by scripts/sync_geonames.py -- gitignored,
because they are republished weekly):
    cities500.txt          every populated place of 500+ people, 19 columns
    admin1CodesASCII.txt   provinces/states: "CC.A1 <tab> name <tab> asciiname <tab> geonameid"
    countryInfo.txt        countries: ISO codes, name, population, languages
    alternateNames500.txt  GeoNames' language-tagged alternate names, trimmed
                           to the places above by trim_alternate_names()

One table, one row per place
----------------------------
`places` holds every country, province/state and city once, with what it is
(`kind`), where it sits (`country`, `admin1`), its size, and every other name
it goes by folded into one `alt_names` column. The hierarchy is in the row:
Toronto carries country CA and admin1 08, and Ontario is the region row with
country CA and admin1 08, so "is Toronto in Ontario" is a comparison, not a
join.

This replaced a `locations` table beside a 1.2M-row `geo_cities` table that
held one row per *spelling* -- "toronto", "toronto on", "торонто" each a row
of their own, with no population and no way back to the place. Spellings
that differ only by case, accents or punctuation are now the folding's job
(fold() below), so what `alt_names` keeps is the genuinely different names:
NYC and "New York" for New York City, Bangalore, Milano, Den Haag, Munich.

Which alternate names are kept
------------------------------
English, French, abbreviations, and the languages of the place's own country
(countryInfo), because those are the languages postings about it are written
in; historic names are dropped. Anything that is some other country's name
("Ireland" as an alternate of a village) or a generic word ("Headquarters",
"Main") is dropped too: each one made an ordinary word read as a place.

`locations`, `geo_admin1_by_name` and `geo_admin1_by_code` are views over
`places`, so older queries keep working unchanged.

Usage:
    python scripts/build_geo_db.py                 # writes data/geo.db
    python scripts/build_geo_db.py --check         # verify an existing db only
    python scripts/build_geo_db.py --trim-alternates alternateNamesV2.zip
                                                   # write alternateNames500.txt
"""
from __future__ import annotations

import argparse
import io
import math
import re
import sqlite3
import sys
import unicodedata
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "geonames_raw"
CITIES_FILE = RAW_DIR / "cities500.txt"
ADMIN1_FILE = RAW_DIR / "admin1CodesASCII.txt"
COUNTRY_FILE = RAW_DIR / "countryInfo.txt"
ALTERNATES_FILE = RAW_DIR / "alternateNames500.txt"
GEO_DB_PATH = DATA_DIR / "geo.db"

SCHEMA_VERSION = "2"

# Folded alternate names shorter than this are stray tokens, not places.
# Short codes ("ON", "NYC") are kept separately, in `codes`, and are matched
# as codes rather than as names.
_MIN_ALTERNATE_LEN = 3

# cities500.txt column indices (0-based) from the GeoNames export format.
_C_ID, _C_NAME, _C_ASCII, _C_ALT = 0, 1, 2, 3
_C_LAT, _C_LNG, _C_FCODE = 4, 5, 7
_C_COUNTRY, _C_ADMIN1, _C_POP = 8, 10, 14

# countryInfo.txt columns.
_K_ISO, _K_ISO3, _K_NAME, _K_POP, _K_LANGS, _K_ID = 0, 1, 4, 7, 15, 16

# alternateNamesV2.txt columns.
_A_ID, _A_LANG, _A_NAME, _A_PREFERRED, _A_SHORT, _A_COLLOQUIAL, _A_HISTORIC = 1, 2, 3, 4, 5, 6, 7

#: isolanguage values that are not a language: links, postcodes, airport codes,
#: Wikidata ids. None of them is a name anyone writes a location as.
_NOT_A_LANGUAGE = frozenset({
    "link", "post", "iata", "icao", "faac", "wkdt", "unlc", "tcid", "phon", "piny", "fr_1793",
})

#: Languages kept for every place, on top of its own country's. Names with no
#: language tag are not among them: that is where GeoNames keeps former and
#: informal names with no historic flag, "Waterloo" for Austin, "New Orange"
#: for New York, and each one made a posting about somewhere else read as a
#: city of millions.
_ALWAYS_KEPT_LANGUAGES = frozenset({"en", "fr", "abbr"})

#: A section of a city (Brooklyn, Scarborough). Counted as a place of its own,
#: but not added again into its region's population: the city already is.
_CITY_SECTION = "PPLX"

#: Words that GeoNames lists as an alternate name of some place but that, in a
#: posting's location field, are never that place.
_GENERIC_WORDS = frozenset({
    "all", "any", "anywhere", "area", "campus", "capital", "center", "centre",
    "central", "city", "corporate", "country", "county", "district", "downtown",
    "east", "field", "global", "headquarters", "home", "hq", "hybrid",
    "international", "main", "metro", "metropolitan", "multiple", "national",
    "none", "north", "office", "online", "onsite", "other", "plant", "province",
    "region", "remote", "site", "south", "state", "town", "travel", "unknown",
    "various", "village", "virtual", "warehouse", "west", "worldwide",
})

#: Canada's provinces are numbered in GeoNames (Ontario is CA.08), but every
#: posting writes the postal abbreviation.
_CA_POSTAL = {
    "01": "AB", "02": "BC", "03": "MB", "04": "NB", "05": "NL", "07": "NS",
    "08": "ON", "09": "PE", "10": "QC", "11": "SK", "12": "YT", "13": "NT", "14": "NU",
}

#: Country names as postings write them that GeoNames does not list.
_COUNTRY_ALIASES = {
    "US": ("usa", "us", "united states", "united states of america", "america"),
    "GB": ("uk", "united kingdom", "great britain", "britain"),
    "AE": ("uae",),
    "KR": ("south korea", "korea"),
    "CZ": ("czechia", "czech republic"),
    "NL": ("holland", "the netherlands"),
}

#: A region's name with the generic word dropped: "Waikato Region" is written
#: "Waikato", "State of Mexico" "Mexico".
_REGION_AFFIX = re.compile(
    r"^(?:the )?(?:province|state|region|prefecture|county|department|governorate|territory)"
    r" of |"
    r" (?:region|province|state|prefecture|county|oblast|voivodeship|governorate"
    r"|department|district|municipality|territory|kraj|krai|autonomous community)$"
)

_FOLD_LETTERS = str.maketrans({
    "ø": "o", "ł": "l", "đ": "d", "ð": "d", "þ": "th", "æ": "ae", "œ": "oe", "ı": "i",
})
_FOLD_JOIN = frozenset("'’‘ʼ`´.")
_FOLD_TOKENS = {"saint": "st", "sainte": "ste", "ft": "fort", "mt": "mount"}
# Accents are stripped from Latin, Greek and Cyrillic letters only. In Indic
# and other scripts the combining marks are the vowels, and dropping them
# turned "বেঙ্গালুরু" into four unrelated letters.
_ACCENTED_SCRIPTS_END = 0x0530


def fold(value: str | None) -> str:
    """A place name reduced to what distinguishes it from other places.

    Case, accents, apostrophes and periods go ("St. John's" and "st johns"
    are one name), other punctuation separates words ("Winston-Salem" is
    "winston salem"), and Saint/Fort/Mount are spelled one way. Letters of
    other scripts are kept: "Москва" is a different name, not a misspelling.

    Kept identical to services.places.fold(): the build stores this form and
    the runtime looks it up, so any difference silently stops names matching
    (tests/test_places.py holds them together). A copy, not an import: the
    publishing workflow checks out this file alone, and importing services
    would pull in the whole job service.
    """
    if not value:
        return ""
    out: list[str] = []
    base = 0
    for ch in unicodedata.normalize("NFKD", str(value).casefold()):
        category = unicodedata.category(ch)
        if category[0] == "M":
            if base >= _ACCENTED_SCRIPTS_END:
                out.append(ch)
            continue
        # A mark belongs to the letter before it; after punctuation it has no
        # letter, and the punctuation becomes a space below, so it goes too.
        base = ord(ch) if category[0] in "LN" else 0
        if ch in _FOLD_JOIN:
            continue
        out.append(ch if category[0] in "LN" else " ")
    text = unicodedata.normalize("NFC", "".join(out)).translate(_FOLD_LETTERS)
    return " ".join(_FOLD_TOKENS.get(token, token) for token in text.split())


# ── Sources ──────────────────────────────────────────────────────────────────

def load_admin1(path: Path) -> dict[str, tuple[str, str, str, int]]:
    """'CC.A1' -> (name, country_code, admin1_code, geonameid)."""
    table: dict[str, tuple[str, str, str, int]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 or "." not in parts[0]:
                continue
            country, _, admin1 = parts[0].partition(".")
            try:
                geonameid = int(parts[3]) if len(parts) > 3 else 0
            except ValueError:
                geonameid = 0
            table[parts[0]] = (parts[1], country, admin1, geonameid)
    return table


def load_countries(path: Path | None) -> dict[str, dict]:
    """ISO code -> {name, iso3, population, languages, id}.

    countryInfo.txt when there is one, else pycountry: a build without it must
    still know what the countries are called, or "Canada" reads as nothing.
    """
    countries: dict[str, dict] = {}
    if path and path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("#"):
                    continue
                cols = line.rstrip("\n").split("\t")
                if len(cols) <= _K_ID or len(cols[_K_ISO]) != 2:
                    continue
                try:
                    geonameid = int(cols[_K_ID])
                except ValueError:
                    continue
                languages = {
                    tag.split("-")[0].lower() for tag in cols[_K_LANGS].split(",") if tag
                }
                countries[cols[_K_ISO]] = {
                    "name": cols[_K_NAME], "iso3": cols[_K_ISO3], "id": geonameid,
                    "population": int(cols[_K_POP] or 0), "languages": languages,
                }
        return countries
    try:
        import pycountry
    except ImportError:
        return countries
    for number, country in enumerate(pycountry.countries):
        countries[country.alpha_2] = {
            # Negative ids cannot collide with a GeoNames id.
            "name": country.name, "iso3": country.alpha_3, "id": -(number + 1),
            "population": 0, "languages": set(),
        }
    return countries


def _open_alternates(source: Path):
    """The alternate-names text, whether given the .zip GeoNames serves or a .txt."""
    if source.suffix == ".zip":
        bundle = zipfile.ZipFile(source)
        member = next(n for n in bundle.namelist() if n.startswith("alternateNames"))
        return io.TextIOWrapper(bundle.open(member), encoding="utf-8")
    return source.open(encoding="utf-8")


def place_countries(cities: Path, admin1: Path, countries: Path | None) -> dict[int, str]:
    """geonameid -> country code, for every place a build of these sources holds."""
    owner = {entry[3]: entry[1] for entry in load_admin1(admin1).values() if entry[3]}
    owner.update({
        entry["id"]: code for code, entry in load_countries(countries).items() if entry["id"] > 0
    })
    with cities.open(encoding="utf-8") as handle:
        for line in handle:
            cols = line.split("\t", _C_COUNTRY + 1)
            if len(cols) > _C_COUNTRY and cols[_C_ID].isdigit():
                owner[int(cols[_C_ID])] = cols[_C_COUNTRY]
    return owner


def trim_alternate_names(source: Path, out: Path, owner: dict[int, str],
                         languages: dict[str, set[str]]) -> int:
    """Write the alternate names build() would keep, from GeoNames' full file, to *out*.

    alternateNamesV2.zip is 200MB for every feature on earth -- mountains,
    rivers, hotels -- in every language. Only the places geo.db holds matter
    (*owner*: geonameid -> country), and of their names only the ones build()
    keeps: English, French, abbreviations and the country's own languages,
    no links, postcodes or airport codes, nothing historic. What is left is
    small enough to publish weekly and to pull on every host.
    Output columns: geonameid, language, name, isPreferred, isShort, isColloquial.
    An *out* ending in .zip is written as a zip holding ALTERNATES_FILE's name,
    byte-identical for identical names so a republish only happens on a change.
    """
    kept = 0
    temporary = out.with_name(ALTERNATES_FILE.name + ".part")
    with _open_alternates(source) as handle, temporary.open("w", encoding="utf-8", newline="\n") as sink:
        for line in handle:
            cols = line.rstrip("\n").split("\t")
            if len(cols) <= _A_HISTORIC or not cols[_A_ID].isdigit():
                continue
            country = owner.get(int(cols[_A_ID]))
            if country is None or cols[_A_HISTORIC] == "1":
                continue
            if not _language_kept(cols[_A_LANG], languages.get(country, set())):
                continue
            name = cols[_A_NAME].strip()
            if not name:
                continue
            sink.write("\t".join((
                cols[_A_ID], cols[_A_LANG], name,
                cols[_A_PREFERRED], cols[_A_SHORT], cols[_A_COLLOQUIAL],
            )) + "\n")
            kept += 1
    if out.suffix == ".zip":
        # A fixed timestamp: zipfile stamps the current time otherwise, and
        # the publishing workflow decides "changed" by checksum.
        member = zipfile.ZipInfo(ALTERNATES_FILE.name, date_time=(1980, 1, 1, 0, 0, 0))
        member.compress_type = zipfile.ZIP_DEFLATED
        packed = out.with_suffix(".zip.part")
        with zipfile.ZipFile(packed, "w") as bundle:
            bundle.writestr(member, temporary.read_bytes())
        temporary.unlink()
        packed.replace(out)
    else:
        temporary.replace(out)
    return kept


def _language_kept(language: str, country_languages: set[str]) -> bool:
    if language in _NOT_A_LANGUAGE:
        return False
    return language in _ALWAYS_KEPT_LANGUAGES or language.split("-")[0] in country_languages


def load_alternates(path: Path | None) -> dict[int, list[tuple[str, str]]] | None:
    """geonameid -> [(language, name)], or None when there is no trimmed file."""
    if not path or not path.exists():
        return None
    table: dict[int, list[tuple[str, str]]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 3 or not cols[0].isdigit():
                continue
            table.setdefault(int(cols[0]), []).append((cols[1], cols[2]))
    return table


# ── Names ────────────────────────────────────────────────────────────────────

def _is_code(name: str) -> bool:
    return 2 <= len(name) <= 4 and name.isascii() and name.isalpha() and name.isupper()


class _Names:
    """Collects one place's alternate names and codes, applying the filters."""

    def __init__(self, primary: str, blocked: frozenset[str]):
        self.primary = fold(primary)
        self.blocked = blocked
        self.alts: dict[str, None] = {}
        self.codes: dict[str, None] = {}

    def add(self, name: str, *, as_code: bool = False) -> None:
        name = (name or "").strip()
        if not name:
            return
        if as_code and len(name) == 2 and name.isascii() and name.isalpha():
            name = name.upper()
        if as_code and _is_code(name):
            self.codes[name] = None
            return
        key = fold(name)
        if len(key) < _MIN_ALTERNATE_LEN or key == self.primary:
            return
        if key in self.blocked or key in _GENERIC_WORDS:
            return
        self.alts[key] = None

    def box(self) -> str:
        return "|".join(self.alts)

    def code_box(self) -> str:
        return "|".join(self.codes)


def _region_short_names(name: str) -> list[str]:
    """"Waikato Region" -> ["waikato"]: the name without its generic word."""
    key = fold(name)
    stripped = _REGION_AFFIX.sub("", key).strip()
    return [stripped] if stripped and stripped != key else []


def _tagged_names(alternates, geonameid: int, languages: set[str]):
    for language, name in alternates.get(geonameid, ()):
        if _language_kept(language, languages):
            yield language, name


# ── Build ────────────────────────────────────────────────────────────────────

_SCHEMA = """
CREATE TABLE _meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE places (
    id          INTEGER PRIMARY KEY,   -- GeoNames geonameid
    kind        TEXT    NOT NULL,      -- 'country' | 'region' | 'city'
    name        TEXT    NOT NULL,
    name_norm   TEXT    NOT NULL,      -- fold(name)
    alt_names   TEXT    NOT NULL DEFAULT '',  -- other folded names, '|'-separated
    codes       TEXT    NOT NULL DEFAULT '',  -- case-sensitive short codes, '|'-separated
    country     TEXT    NOT NULL,      -- ISO 3166 alpha-2
    admin1      TEXT    NOT NULL DEFAULT '',  -- GeoNames admin1 code; '' for a country
    admin_name  TEXT    NOT NULL DEFAULT '',
    admin_norm  TEXT    NOT NULL DEFAULT '',
    feature     TEXT    NOT NULL DEFAULT '',  -- GeoNames feature code (PPL, PPLC, PPLX, ...)
    lat         REAL,
    lng         REAL,
    population  INTEGER NOT NULL DEFAULT 0,
    parent      INTEGER NOT NULL DEFAULT 0   -- the city a section (PPLX) is part of; 0 if none
);
CREATE VIEW locations AS
    SELECT id, name AS city, name_norm AS city_norm, admin_name AS admin, admin_norm,
           country, lat, lng, population
    FROM places WHERE kind = 'city';
CREATE VIEW geo_admin1_by_name AS
    SELECT name_norm AS name_lower, country AS country_code, admin1 AS admin1_code
    FROM places WHERE kind = 'region';
CREATE VIEW geo_admin1_by_code AS
    SELECT country || '.' || admin1 AS code, country AS country_code, admin1 AS admin1_code
    FROM places WHERE kind = 'region';
-- The old one-row-per-spelling table, as its primary names only. Code from
-- before `places` reconnects to a geo.db rebuilt under it (sync_geonames runs
-- beside a bot that is not restarted), and "no such table" there fails a
-- location lookup outright where a missing alternate only misses it.
CREATE VIEW geo_cities AS
    SELECT name_norm AS city_lower, country AS country_code, admin1 AS admin1_code
    FROM places WHERE kind = 'city';
-- Runtime cache of the retired first-party Glassdoor scraper's location
-- lookups; nothing writes it since Glassdoor moved to JobSpy.
CREATE TABLE glassdoor_location_cache (
    location_key TEXT PRIMARY KEY,
    loc_id       TEXT NOT NULL,
    loc_type     TEXT NOT NULL,
    resolved_at  INTEGER NOT NULL
);
"""

_INDEXES = """
CREATE INDEX idx_places_name   ON places(name_norm, population DESC);
CREATE INDEX idx_places_cc     ON places(name_norm, country);
CREATE INDEX idx_places_admin  ON places(name_norm, admin_norm, country);
"""

REQUIRED_TABLES = ("places", "locations", "geo_admin1_by_name", "geo_admin1_by_code")


def build(cities: Path, admin1: Path, out: Path,
          countries: Path | None = None, alternates: Path | None = None) -> dict[str, int]:
    """Write geo.db to *out*. Returns row counts by kind.

    Without *alternates* the untagged alternate-name column of cities500.txt is
    used instead: every language, no way to tell a name from a transliteration,
    but a database that still resolves "Munich" beats one that does not.
    """
    admin = load_admin1(admin1)
    country_info = load_countries(countries)
    tagged = load_alternates(alternates)

    # A name that is some country's is never another place's alternate.
    country_names: set[str] = set()
    for code, info in country_info.items():
        country_names.add(fold(info["name"]))
        country_names.update(_COUNTRY_ALIASES.get(code, ()))
        if tagged is not None:
            country_names.update(
                fold(name) for language, name in tagged.get(info["id"], ())
                if language in ("en", "fr")
            )
    country_names.discard("")
    blocked_for_cities = frozenset(country_names | {fold(entry[0]) for entry in admin.values()})

    if out.exists():
        out.unlink()
    out.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(out))
    try:
        conn.executescript(_SCHEMA)

        rows: list[tuple] = []
        region_population: dict[tuple[str, str], int] = {}
        region_weight: dict[tuple[str, str], list[float]] = {}

        with cities.open(encoding="utf-8") as handle:
            for line in handle:
                cols = line.rstrip("\n").split("\t")
                if len(cols) <= _C_POP or not cols[_C_ID].strip().isdigit():
                    continue
                name = cols[_C_NAME].strip()
                country = cols[_C_COUNTRY].strip()
                if not name or not country:
                    continue
                try:
                    lat, lng = float(cols[_C_LAT]), float(cols[_C_LNG])
                except ValueError:
                    continue
                try:
                    population = int(cols[_C_POP] or 0)
                except ValueError:
                    population = 0
                geonameid = int(cols[_C_ID])
                admin1_code = cols[_C_ADMIN1].strip()
                feature = cols[_C_FCODE].strip()
                admin_name = admin.get(f"{country}.{admin1_code}", ("",))[0]
                languages = country_info.get(country, {}).get("languages", set())

                # Its own region's name stays: "New York" is New York City.
                names = _Names(name, blocked_for_cities - {fold(admin_name)})
                names.add(cols[_C_ASCII])
                # "Washington, D.C." is written "Washington" as often as not.
                if "," in name:
                    names.add(name.split(",", 1)[0])
                if tagged is None:
                    for alternate in cols[_C_ALT].split(",") if cols[_C_ALT] else ():
                        names.add(alternate)
                else:
                    for language, alternate in _tagged_names(tagged, geonameid, languages):
                        names.add(alternate, as_code=language == "abbr")

                rows.append((
                    geonameid, "city", name, names.primary, names.box(), names.code_box(),
                    country, admin1_code, admin_name, fold(admin_name), feature,
                    lat, lng, population,
                ))
                if feature != _CITY_SECTION:
                    key = (country, admin1_code)
                    region_population[key] = region_population.get(key, 0) + population
                    weight = region_weight.setdefault(key, [0.0, 0.0, 0.0])
                    weight[0] += lat * (population + 1)
                    weight[1] += lng * (population + 1)
                    weight[2] += population + 1

        for (name, country, admin1_code, geonameid) in admin.values():
            key = (country, admin1_code)
            languages = country_info.get(country, {}).get("languages", set())
            names = _Names(name, frozenset(country_names))
            # Only the official name loses its generic word: stripped from a
            # nickname, "Bay State" became "Bay", and "Bay Area" Massachusetts.
            for short in _region_short_names(name):
                names.add(short)
            if country == "US" and _is_code(admin1_code):
                names.add(admin1_code, as_code=True)
            if country == "CA" and admin1_code in _CA_POSTAL:
                names.add(_CA_POSTAL[admin1_code], as_code=True)
            if tagged is not None:
                for language, alternate in _tagged_names(tagged, geonameid, languages):
                    names.add(alternate, as_code=language == "abbr")
            weight = region_weight.get(key)
            lat, lng = (weight[0] / weight[2], weight[1] / weight[2]) if weight else (None, None)
            rows.append((
                # A region GeoNames gives no id is still a region; negative
                # ids cannot collide with a real one.
                geonameid or -(1_000_000 + len(rows)),
                "region", name, names.primary, names.box(), names.code_box(),
                country, admin1_code, name, names.primary, "ADM1",
                lat, lng, region_population.get(key, 0),
            ))

        parents = link_sections(rows)

        for code, info in country_info.items():
            names = _Names(info["name"], frozenset())
            names.add(code, as_code=True)
            if info["iso3"]:
                names.add(info["iso3"], as_code=True)
            for alias in _COUNTRY_ALIASES.get(code, ()):
                names.add(alias, as_code=len(alias) == 2)
            if tagged is not None:
                for language, alternate in _tagged_names(tagged, info["id"], info["languages"]):
                    names.add(alternate, as_code=language == "abbr")
            population = info["population"] or sum(
                pop for (cc, _a1), pop in region_population.items() if cc == code
            )
            rows.append((
                info["id"], "country", info["name"], names.primary, names.box(), names.code_box(),
                code, "", "", "", "PCLI", None, None, population,
            ))

        conn.executemany(
            "INSERT OR IGNORE INTO places (id, kind, name, name_norm, alt_names, codes, country, "
            "admin1, admin_name, admin_norm, feature, lat, lng, population, parent) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [row + (parents.get(row[0], 0),) for row in rows],
        )
        conn.executescript(_INDEXES)
        conn.execute("INSERT INTO _meta (key, value) VALUES ('schema_version', ?)",
                     (SCHEMA_VERSION,))
        conn.commit()

        counts = dict(conn.execute("SELECT kind, COUNT(*) FROM places GROUP BY kind").fetchall())
        counts["alternate names"] = sum(
            len(box.split("|")) for (box,) in conn.execute(
                "SELECT alt_names FROM places WHERE alt_names != ''")
        )
        return counts
    finally:
        conn.close()


#: How far a section of a city may lie from the city it is part of. Brooklyn's
#: sections are within 15km of Manhattan; 25km covers the far ends of Montreal
#: and Los Angeles without reaching the next city of any size.
_SECTION_REACH_KM = 25.0


def link_sections(rows: list[tuple]) -> dict[int, int]:
    """geonameid of each city section (PPLX) -> the city it is part of.

    GeoNames says a place is a section of a city -- Verdun of Montreal,
    Hollywood of Los Angeles -- but not which one. The one is the city that
    pulls hardest on it: population over squared distance, among the larger
    non-section places of its region within reach. Hollywood lies nearer small
    West Hollywood than downtown Los Angeles, and is still Los Angeles.

    Only sections are linked. Etobicoke, Kanata and Brooklyn are former towns
    GeoNames lists as places of their own, exactly as it lists Mississauga
    beside Toronto, and nothing in the data tells the two apart.
    """
    cell = 0.25  # degrees; a 3x3 block of cells covers _SECTION_REACH_KM anywhere populated
    grid: dict[tuple, list[tuple]] = {}
    for row in rows:
        if row[1] == "city" and row[10] != _CITY_SECTION:
            key = (row[6], row[7], int(row[11] // cell), int(row[12] // cell))
            grid.setdefault(key, []).append(row)

    parents: dict[int, int] = {}
    for row in rows:
        if row[1] != "city" or row[10] != _CITY_SECTION:
            continue
        country, admin1_code, lat, lng, population = row[6], row[7], row[11], row[12], row[13]
        y, x = int(lat // cell), int(lng // cell)
        best, pull = 0, 0.0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for city in grid.get((country, admin1_code, y + dy, x + dx), ()):
                    if city[13] <= population:
                        continue
                    km = _distance_km(lat, lng, city[11], city[12])
                    if km > _SECTION_REACH_KM:
                        continue
                    strength = city[13] / (km + 1.0) ** 2
                    if strength > pull:
                        best, pull = city[0], strength
        if best:
            parents[row[0]] = best
    return parents


def _distance_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Equirectangular distance: exact enough at the tens of kilometres this compares."""
    x = math.radians(lng2 - lng1) * math.cos(math.radians((lat1 + lat2) / 2))
    y = math.radians(lat2 - lat1)
    return 6371.0 * math.hypot(x, y)


def schema_version(path: Path) -> str | None:
    """The schema a built geo.db declares, or None when it is missing or unreadable."""
    if not path.exists():
        return None
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT value FROM _meta WHERE key = 'schema_version'").fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    return row[0] if row else None


def check(path: Path) -> bool:
    """Verify a database has the tables the lookups need, and is non-empty."""
    if not path.exists():
        print(f"[geo-db] {path} does not exist. Run: python scripts/sync_geonames.py")
        return False
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        present = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
        missing = [t for t in REQUIRED_TABLES if t not in present]
        if missing:
            print(f"[geo-db] {path} is missing tables: {', '.join(missing)}")
            return False
        for table in REQUIRED_TABLES:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            if count == 0:
                print(f"[geo-db] {path}: table {table} is empty")
                return False
            print(f"[geo-db]   {table}: {count:,} rows")
        return True
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Build data/geo.db from GeoNames sources.")
    parser.add_argument("--check", action="store_true",
                        help="verify the existing database instead of rebuilding")
    parser.add_argument("--out", type=Path, default=GEO_DB_PATH)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR,
                        help="where the GeoNames source files are")
    parser.add_argument("--trim-alternates", type=Path, metavar="ALTERNATE_NAMES_V2",
                        help="trim GeoNames' alternateNamesV2 .zip/.txt to these places "
                             "and write it to --alternates-out instead of building")
    parser.add_argument("--alternates-out", type=Path)
    args = parser.parse_args()

    if args.check:
        return 0 if check(args.out) else 1

    cities, admin1 = args.raw_dir / CITIES_FILE.name, args.raw_dir / ADMIN1_FILE.name
    countries, alternates = args.raw_dir / COUNTRY_FILE.name, args.raw_dir / ALTERNATES_FILE.name
    for path in (cities, admin1):
        if not path.exists():
            # data/geonames_raw is gitignored, so a fresh clone has no sources
            # to build from. Name the command that fetches them and rebuilds:
            # pointing only at the missing file sends people looking for a
            # tracked copy that no longer exists.
            print(f"[geo-db] Missing source file: {path}", file=sys.stderr)
            print("[geo-db] Fetch the sources and rebuild with: python scripts/sync_geonames.py",
                  file=sys.stderr)
            return 1

    if args.trim_alternates:
        out = args.alternates_out or alternates
        info = load_countries(countries)
        kept = trim_alternate_names(
            args.trim_alternates, out, place_countries(cities, admin1, countries),
            {code: entry["languages"] for code, entry in info.items()},
        )
        print(f"[geo-db] Kept {kept:,} alternate names in {out}")
        return 0

    print(f"[geo-db] Building {args.out} from {args.raw_dir}...")
    counts = build(cities, admin1, args.out, countries, alternates)
    for kind, count in counts.items():
        print(f"[geo-db]   {kind}: {count:,}")
    size_mb = args.out.stat().st_size / 1024 ** 2
    print(f"[geo-db] Done: {args.out} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
