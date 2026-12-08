"""Reading a location string as a place, and asking whether one place is in another.

A location string is one location. Its parts, split on commas, are not
places of their own but parameters of that one, running from smallest to
largest: "Long Beach, New York" is the Long Beach inside New York, "Ontario,
Canada" the Ontario inside Canada, "Markham, Canada" the Markham inside Canada
with the province left out. Each part is looked up in geo.db's `places`
table -- by name, by any of the place's alternate names (NYC, Bangalore,
Milano), or by code (ON, NY, US) -- and each later part narrows the first to
its places inside it. Where parts disagree the higher one wins: "Burlington,
TX" with no Burlington in Texas is Texas, never the Ontario city.

The one way to name several locations is "or": "Toronto or Vancouver".

An unqualified name means its largest bearer, in a setting and a posting
alike: "London" is the one in England. Anyone who means the smaller one
qualifies it -- "London, Ontario".
"""
from __future__ import annotations

import math
import re
import sqlite3
import threading
import unicodedata
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

# ── Folding (a copy of scripts/build_geo_db.fold; its docstring says why) ────

_FOLD_LETTERS = str.maketrans({
    "ø": "o", "ł": "l", "đ": "d", "ð": "d", "þ": "th", "æ": "ae", "œ": "oe", "ı": "i",
})
_FOLD_JOIN = frozenset("'’‘ʼ`´.")
_FOLD_TOKENS = {"saint": "st", "sainte": "ste", "ft": "fort", "mt": "mount"}
_ACCENTED_SCRIPTS_END = 0x0530


def fold(value: str | None) -> str:
    """A place name reduced to what distinguishes it from other places.

    Case, accents, apostrophes and periods go, other punctuation separates
    words, and Saint/Fort/Mount are spelled one way. geo.db stores names in
    this form, so this must match scripts/build_geo_db.fold() exactly.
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


# ── Places ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class Place:
    id: int
    kind: str          # "country" | "region" | "city"
    name: str
    country: str
    admin1: str
    population: int
    #: The city a section of a city (Verdun, Hollywood) is part of; 0 if none.
    parent: int = 0
    #: Degrees; None for a place geo.db has no point for (countries, regions).
    lat: float | None = None
    lng: float | None = None
    #: One of _MISSING_SECTIONS, not a place geo.db holds.
    added: bool = False

    def within(self, other: Place) -> bool:
        """Whether this place is *other* or lies inside it."""
        if self.id == other.id or (self.parent and self.parent == other.id):
            return True
        if other.kind == "country":
            return self.country == other.country
        if other.kind == "region":
            return self.kind == "city" and (self.country, self.admin1) == (other.country, other.admin1)
        return False

    def inside(self, other: Place) -> bool:
        """Whether this place lies inside *other* and is not *other* itself."""
        return self.id != other.id and self.within(other)

    def __str__(self) -> str:
        where = f"{self.country}.{self.admin1}" if self.admin1 else self.country
        return f"{self.name} ({self.kind}, {where})"


class PlaceIndex:
    """Every place in geo.db, findable by folded name and by code."""

    def __init__(self, places: dict[int, Place], by_name: dict[str, tuple[int, ...]],
                 by_code: dict[str, tuple[int, ...]], primary: dict[int, str]):
        self.places = places
        self.by_name = by_name
        self.by_code = by_code
        self._primary = primary
        self._above: tuple[dict, dict] | None = None
        self.cities = KindNames(self, "city")
        self.regions = KindNames(self, "region", primary_only=True)

    def above(self, place: Place) -> tuple[Place | None, Place | None]:
        """The region and the country *place* lies in, or None where it has none."""
        if self._above is None:
            regions: dict[tuple[str, str], Place] = {}
            countries: dict[str, Place] = {}
            for p in self.places.values():
                if p.kind == "region":
                    key = (p.country, p.admin1)
                    if key not in regions or _by_size(p) < _by_size(regions[key]):
                        regions[key] = p
                elif p.kind == "country":
                    if p.country not in countries or _by_size(p) < _by_size(countries[p.country]):
                        countries[p.country] = p
            self._above = (regions, countries)
        regions, countries = self._above
        region = regions.get((place.country, place.admin1)) if place.kind == "city" and place.admin1 else None
        return region, (countries.get(place.country) if place.kind != "country" else None)

    def named(self, text: str) -> list[Place]:
        """Places called *text*, by name or alternate name, most populous first."""
        k = fold(text)
        ids = self.by_name.get(k, ())
        return sorted((self.places[i] for i in ids), key=lambda p: (not self.is_primary(p, k), _by_size(p)))

    def coded(self, token: str) -> list[Place]:
        """Places whose code is *token* ("ON", "NY", "USA")."""
        ids = self.by_code.get(token.strip().upper(), ())
        return sorted((self.places[i] for i in ids), key=_by_size)

    def is_primary(self, place: Place, key: str) -> bool:
        return self._primary.get(place.id) == key


def _by_size(place: Place) -> tuple[int, int]:
    return (-place.population, place.id)


class KindNames(Mapping):
    """name -> [(country, admin1), ...] for one kind of place, most populous first.

    The shape ats_service's _geo_cities and _geo_admin1_name have always had,
    served from the index instead of a second copy of every name. Keys are
    folded on the way in, so "Montréal", "montreal" and "MONTREAL" are one key.
    """

    def __init__(self, index: PlaceIndex, kind: str, *, primary_only: bool = False):
        self.index = index
        self.kind = kind
        self.primary_only = primary_only
        self._size: int | None = None

    def _entries(self, key: str) -> list[tuple[str, str]]:
        key = fold(key)
        return [
            (p.country, p.admin1) for p in self.index.named(key)
            if p.kind == self.kind and (not self.primary_only or self.index.is_primary(p, key))
        ]

    def __getitem__(self, key: str) -> list[tuple[str, str]]:
        entries = self._entries(key) if isinstance(key, str) else []
        if not entries:
            raise KeyError(key)
        return entries

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and bool(self._entries(key))

    def __iter__(self) -> Iterator[str]:
        for key in self.index.by_name:
            if self._entries(key):
                yield key

    def __len__(self) -> int:
        if self._size is None:
            self._size = sum(1 for _ in self)
        return self._size


#: Neighbourhoods postings name that geo.db may have no entry for, by the city
#: they are part of: (country, admin1, city, names). Without one, "North York,
#: ON" reads as the whole province and no city search keeps it. The former city
#: of York is left out: in "Newmarket, York, ON" that word is York Region, and
#: an entry for it would move the posting to Toronto.
_MISSING_SECTIONS = (
    ("CA", "08", "Toronto",
     ("North York", "Scarborough", "East York", "Downsview", "Don Mills", "Rexdale")),
    ("CA", "08", "Vaughan", ("Woodbridge", "Maple")),
)


def _add_missing_sections(places: dict[int, Place], primary: dict[int, str],
                          names: dict[str, list[int]]) -> None:
    """Add each of _MISSING_SECTIONS that geo.db lacks, as a section of its city.

    It gets the city's point, so a radius around or from it is measured from
    the city's centre, and no population, so the bare name stays with a larger
    namesake abroad ("Scarborough" is the one in England). Its id is below every
    id geo.db uses: the countries already count down from -1.
    """
    next_id = min(0, min(places))
    for country, admin1, city_name, sections in _MISSING_SECTIONS:
        def here(key: str, country: str = country, admin1: str = admin1) -> list[Place]:
            return [p for p in (places[i] for i in names.get(key, ()))
                    if (p.kind, p.country, p.admin1) == ("city", country, admin1)]

        cities = here(fold(city_name))
        if not cities:
            continue
        city = min(cities, key=_by_size)
        for name in sections:
            key = fold(name)
            if here(key):
                continue
            next_id -= 1
            places[next_id] = Place(
                next_id, "city", name, country, admin1, 0, city.id, city.lat, city.lng, added=True)
            primary[next_id] = key
            names.setdefault(key, []).append(next_id)


def load_index(db_path: Path) -> PlaceIndex:
    """Read geo.db's `places` table into memory. Raises if it is missing or empty."""
    conn = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True, check_same_thread=False)
    try:
        rows = conn.execute(
            "SELECT id, kind, name, name_norm, alt_names, codes, country, admin1, population, parent, "
            "lat, lng FROM places"
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        raise sqlite3.OperationalError("geo.db has an empty places table")

    places: dict[int, Place] = {}
    primary: dict[int, str] = {}
    names: dict[str, list[int]] = {}
    codes: dict[str, list[int]] = {}
    for pid, kind, name, name_norm, alt_names, code_box, country, admin1, population, parent, lat, lng in rows:
        places[pid] = Place(pid, kind, name, country, admin1 or "", int(population or 0), parent or 0, lat, lng)
        primary[pid] = name_norm
        names.setdefault(name_norm, []).append(pid)
        for alt in alt_names.split("|") if alt_names else ():
            names.setdefault(alt, []).append(pid)
        for code in code_box.split("|") if code_box else ():
            codes.setdefault(code, []).append(pid)
    _add_missing_sections(places, primary, names)
    return PlaceIndex(
        places,
        {k: tuple(dict.fromkeys(v)) for k, v in names.items()},
        {k: tuple(dict.fromkeys(v)) for k, v in codes.items()},
        primary,
    )


_shared: dict[Path, PlaceIndex] = {}  # quality: allow QD004 (bounded: one per geo.db path)
_shared_lock = threading.Lock()


def shared_index(db_path: Path) -> PlaceIndex:
    """One index per database per process: it is the largest thing loaded from geo.db.

    A failed load is not remembered, so a caller retrying after a transient
    lock gets a fresh attempt.
    """
    key = Path(db_path).resolve()
    with _shared_lock:
        index = _shared.get(key)
        if index is None:
            index = load_index(key)
            _shared[key] = index
        return index


# ── Reading a location string ────────────────────────────────────────────────

#: Words a location field carries that are not a place. Removed before lookup
#: so "Toronto, ON (Hybrid)" and "Remote - Canada" read as their places.
_NOISE = re.compile(
    r"\b(?:"
    r"(?:and\s+)?\+?\d+\s+(?:more|others?)(?:\s+locations?)?"
    r"|(?:fully\s+|100%\s+)?remote(?:\s+(?:first|only|friendly|eligible|option))?"
    r"|hybrid|on[\s-]?site|in[\s-]?office|in[\s-]?person|work\s+from\s+home|wfh|telecommute"
    r"|(?:multiple|various|several|all|other)\s+locations?|locations?"
    r"|headquarters|hq|offices?|flexible"
    r"|\d+(?:st|nd|rd|th)?\s+(?:fl|flr|floor)"   # "35th FL" is a floor, not Florida
    r"|metropolitan\s+area|metro\s+area|greater|metro|area|downtown"
    r")\b",
    re.IGNORECASE,
)
#: Words that are the whole name of some small place but, split off the front
#: of a longer phrase, are a direction or a description.
_NOT_A_PLACE = frozenset({
    "north", "south", "east", "west", "central", "northern", "southern", "eastern",
    "western", "upper", "lower", "new", "old", "greater", "mid", "midwest",
})
#: Postal codes, street numbers, building numbers: any token with a digit.
_DIGIT_TOKEN = re.compile(r"\b[\w-]*\d[\w-]*\b")
_LEADING_PREPOSITION = re.compile(r"^(?:based\s+in|in|at|near|within)\s+", re.IGNORECASE)

#: The one separator between locations. In a posting only in lowercase: a
#: board's "Salem OR" is Oregon. A setting is typed by a person, who may write
#: "Toronto OR Vancouver" -- "Portland OR", with nothing after it, stays Oregon.
_OR_POSTING = re.compile(r"\s+or\s+")
_OR_SETTING = re.compile(r"\s+or\s+", re.IGNORECASE)
#: Separators between the parameters of one location.
_LEVELS = re.compile(r"\s*(?:,|;|\||\n|/|•|\(|\)|\[|\]|:|\s[-–—]\s)\s*")
#: "US-CA-San Francisco", "CA-ON-Toronto": codes run into the name by hyphens,
#: largest first, so they are read in reverse: "San Francisco, CA, US".
_CODE_PREFIX = re.compile(r"^((?:[A-Z]{2,3}-)+)(.+)$")
#: "D.C.", "U.S.", "U.K.": a code written with periods. The last one may be
#: gone already -- _clean strips it as punctuation.
_DOTTED_CODE = re.compile(r"^(?:[A-Za-z]\.){1,2}[A-Za-z]\.?$")


#: Regions postings name that are not a place GeoNames has. The Bay Area and
#: its kin read as nothing -- matching them to one city would drop the rest of
#: the region -- and fall back to the caller's text match; the GTA is Toronto
#: the way postings use it.
_METRO_NAMES = {
    "gta": "Toronto", "greater toronto area": "Toronto", "toronto area": "Toronto",
    "bay area": "", "sf bay area": "", "san francisco bay area": "", "silicon valley": "",
    "tri state area": "", "dmv": "", "twin cities": "", "research triangle": "",
}


def _clean(part: str) -> str:
    folded = fold(part)
    if folded in _METRO_NAMES:
        return _METRO_NAMES[folded]
    part = _NOISE.sub(" ", part)
    part = _DIGIT_TOKEN.sub(" ", part)
    part = _LEADING_PREPOSITION.sub("", " ".join(part.split()))
    return part.strip(" -–—.&+")


def _levels(segment: str) -> list[str]:
    parts: list[str] = []
    for raw in _LEVELS.split(segment):
        raw = raw.strip()
        prefixed = _CODE_PREFIX.match(raw)
        codes: list[str] = []
        if prefixed:
            codes = [code for code in reversed(prefixed.group(1).split("-")) if code]
            raw = prefixed.group(2)
        cleaned = _clean(raw)
        if cleaned:
            parts.append(cleaned)
        parts.extend(codes)
    return parts


class _Reader:
    """Candidates for the parts of one location string, against one index."""

    def __init__(self, index: PlaceIndex, *, loose_codes: bool):
        self.index = index
        # A setting is typed by a person, who may write "toronto, on". A
        # posting is typed by a board, which writes codes in capitals -- and in
        # a posting's running text a lowercase "in" or "or" is a word, not
        # Indiana or Oregon. A part that is two letters and nothing else is
        # not running text, whatever its case: SmartRecruiters writes every
        # country that way ("Pune, MH, in", "Berlin, BE, de").
        self.loose_codes = loose_codes

    @staticmethod
    def _token(part: str) -> str:
        token = part.strip()
        return token.replace(".", "") if _DOTTED_CODE.match(token) else token

    def is_code(self, part: str, *, whole: bool = False) -> bool:
        token = self._token(part)
        return 2 <= len(token) <= 4 and token.isalpha() and (
            self.loose_codes or token.isupper() or (whole and len(token) == 2)
        )

    def candidates(self, part: str, *, whole: bool = False) -> list[Place]:
        """Places *part* may be, likeliest first: largest first, except that a
        code is first a US state or Canadian province. "City, ST" is how
        boards write those two countries' places, so a lone "PA" is
        Pennsylvania, not Pará, and "Orange County, CA" California, not
        Canada. A later part still picks any other bearer: "Berlin, DE"."""
        found = self.index.named(part)
        token = self._token(part)
        if self.is_code(token, whole=whole):
            seen = {p.id for p in found}
            found = sorted(found + [p for p in self.index.coded(token) if p.id not in seen],
                           key=lambda p: (not _postal_code(p), _by_size(p)))
        return found

    def split(self, part: str, *, whole: bool = True) -> list[tuple[str, list[Place]]]:
        """*part* with its candidates, or split where commas were left out:
        "San Francisco CA" and "Toronto Ontario Canada" are three levels.

        Only a region or country is split off, and never from a word that is
        just a direction: "North America" is not the town of North inside the
        United States.
        """
        found = self.candidates(part, whole=whole)
        if found:
            return [(part, found)]
        words = part.split()
        for take in (1, 2):
            if len(words) <= take:
                break
            tail = " ".join(words[-take:])
            tail_found = [p for p in self.candidates(tail) if p.kind != "city"]
            if not tail_found:
                continue
            rest = " ".join(words[:-take])
            if fold(rest) in _NOT_A_PLACE:
                continue
            head = self.split(rest, whole=False)
            if head:
                return head + [(tail, tail_found)]
        return []


def _postal_code(place: Place) -> bool:
    return place.kind == "region" and place.country in ("US", "CA")


def _location(reader: _Reader, text: str) -> list[Place]:
    """The candidates for the one location *text* names, likeliest first.

    The first part is the place; each later part is a parameter of it. A part
    that holds some of the candidates narrows them to those, by its own
    likeliest reading that holds any: "Ontario, Canada" is the province,
    "Markham, Canada" the city, and "Ontario, CA" the Californian city,
    because CA is first California. One that lies inside them narrows them to
    itself, for boards that write it the other way round ("Canada -
    Toronto"). A part that does neither outranks what came before it, being
    higher in the hierarchy: the place is read again inside it ("Guildford,
    Surrey, United Kingdom" is not the Guildford in Surrey, BC), and when no
    earlier part has a place there it is one GeoNames lacks or does not link,
    so the location is that part itself: "Hamilton, TX" is Texas, "Clapham,
    London" London. A city counts only in the place's own state or province,
    where it can be the city a neighbourhood belongs to; anywhere else it is
    a stray word or a second city and is ignored -- "Los Angeles, CA, us" is
    not the French village of Us, "Truro, Cornwall" not the Ontario city of
    Cornwall. A name repeated is ignored too: "Hamilton - 90 Chedmac Drive,
    Hamilton" is Hamilton, not the Bermuda town in the Bermuda parish.
    """
    parts = [found for part in _levels(text) for found in reader.split(part)]
    if not parts:
        return []
    head_label, location = parts[0]
    for at, (label, found) in enumerate(parts[1:], 1):
        if fold(label) == fold(head_label):
            continue
        above = next((a for a in ([p for p in location if p.inside(f)] for f in found) if a), [])
        if above:
            location = above
            continue
        below = [f for f in found if any(f.inside(p) for p in location)]
        same = [p for p in location if p in found]
        if below or same:
            location = below or same
            continue
        if found[0].kind == "city":
            # A place already linked to its city is not waiting for one:
            # "Bayside, Queens" is in New York City, not in the borough.
            regions = {(p.country, p.admin1) for p in location if not p.parent}
            found = [f for f in found if (f.country, f.admin1) in regions]
            if not found:
                continue
        # Read again inside it, from the earliest part it has: "Scarborough,
        # Toronto, ON" is Toronto when GeoNames has no Scarborough there.
        earlier = ([p for p in before if any(p.inside(f) for f in found)] for _, before in parts[:at])
        location = next((e for e in earlier if e), found)
    return location


def _read(reader: _Reader, text: str, separator: re.Pattern) -> tuple[Place, ...]:
    """Each location's likeliest reading -- the largest, so "London" is the
    one in England and "Waterloo" the one in Ontario. Whoever means the
    smaller one says so: "London, Ontario", "Waterloo, Iowa".

    A place of the same name inside the winner is the same location at
    another level, not a rival, and stays: "New York" is the state and the
    city in it, so a New York City search still finds it.
    """
    found: list[Place] = []
    for alternative in separator.split(text):
        location = _location(reader, alternative)
        if location:
            found.extend(p for p in location if p.within(location[0]))
    return tuple(dict.fromkeys(found))


def read_setting(index: PlaceIndex, text: str) -> tuple[Place, ...]:
    """The places a channel's location setting names; () when it names none."""
    return _read(_Reader(index, loose_codes=True), text, _OR_SETTING)


def read_posting(index: PlaceIndex, text: str) -> tuple[Place, ...] | None:
    """The places a posting's location field names, or None when it names none
    ("Remote", "Bay Area") and the caller falls back to comparing text."""
    return _read(_Reader(index, loose_codes=False), text, _OR_POSTING) or None


def name_posting(index: PlaceIndex, text: str) -> list[tuple[Place, str]]:
    """The one place each location in a posting's field is, in the order given,
    with the posting's own name for a place below it that geo.db lacks.

    Exactly the place read_posting reads first -- the location gate's winner
    -- or, for a section of a city, the city it is part of, since a listing
    names cities ("Mile End, Montreal" is Montréal). Nothing is guessed past
    the reader: a posting that only says "Ontario" is named as the reader
    reads it, and naming that place again reads back as the same place.

    When that place is above a city and the field's first part is no place
    geo.db has there -- a town under its population floor, "Gogama,
    Ontario", or one that shares only a foreign town's name, "Scarborough,
    Ontario" -- the part is returned as written, rather than the listing
    dropping the town the posting named. A part that names a region or a
    country is not a town, and is not kept. Empty when the field names no
    place.
    """
    reader = _Reader(index, loose_codes=False)
    named: list[tuple[Place, str]] = []
    for alternative in _OR_POSTING.split(text):
        location = _location(reader, alternative)
        if not location:
            continue
        place = location[0]
        # One geo.db lacks keeps its own name in a listing.
        if not place.added and place.parent in index.places:
            place = index.places[place.parent]
        written = ""
        if place.kind != "city":
            first = next(iter(_levels(alternative)), "")
            found = [p for _, part in reader.split(first) for p in part]
            if first and not any(p.kind != "city" or p.within(place) or place.within(p) for p in found):
                written = first
        if (place, written) not in named:
            named.append((place, written))
    return named


def place_label(index: PlaceIndex, place: Place, written: str = "") -> str:
    """*place* the way geo.db names it, with what it lies in: "Montréal,
    Quebec, Canada", "Ontario, Canada", "Germany" -- after *written*, the
    posting's name for a place in it that geo.db lacks.

    A level named the same as the one before it is said once, the way the
    larger place spells it: the reader skips a repeated name and takes the
    largest bearer, so "Québec, Quebec, Canada" reads back as the province
    and is named as one.
    """
    region, country = index.above(place)
    parts: list[str] = []
    for name in (written, place.name, region and region.name, country and country.name):
        if name and parts and fold(name) == fold(parts[-1]):
            parts[-1] = name
        elif name:
            parts.append(name)
    return ", ".join(parts)


_EARTH_RADIUS_MILES = 3958.8


def _miles_between(a: Place, b: Place) -> float | None:
    """Great-circle distance, or None when either place has no point."""
    if a.lat is None or a.lng is None or b.lat is None or b.lng is None:
        return None
    lat_a, lat_b = math.radians(a.lat), math.radians(b.lat)
    half = (math.sin((lat_b - lat_a) / 2) ** 2
            + math.cos(lat_a) * math.cos(lat_b) * math.sin(math.radians(b.lng - a.lng) / 2) ** 2)
    return 2 * _EARTH_RADIUS_MILES * math.asin(math.sqrt(half))


def near(wanted: tuple[Place, ...], posted: tuple[Place, ...], radius_miles: float) -> bool:
    """Whether a posted city is within *radius_miles* of a searched city, in
    the same country, measured centre to centre.

    Only a search for a city has a radius around it. A city that comes with a
    wider place of its name ("Quebec", "New York") is part of a province or
    state search, which a radius must not stretch past its border.
    """
    anchors = [
        city for city in wanted
        if city.kind == "city" and not any(o.kind != "city" and city.inside(o) for o in wanted)
    ]
    for city in anchors:
        for place in posted:
            if place.kind != "city" or place.country != city.country:
                continue
            miles = _miles_between(city, place)
            if miles is not None and miles <= radius_miles:
                return True
    return False


def covers(wanted: tuple[Place, ...], posted: tuple[Place, ...], *, remote: bool = False,
           radius_miles: float = 0) -> bool:
    """Whether a posting at *posted* belongs to a search for *wanted*.

    Inside the searched place is a match. So is a posting for a whole country
    the search lies in -- "Canada" for a Toronto search has no locality to
    contradict it -- and a remote posting open across a region the search lies
    in. A posting for a province is not a match for a city in it: it does not
    say the job is there. With a radius, a city near a searched city is a
    match too (near).
    """
    for place in posted:
        for target in wanted:
            if place.within(target):
                return True
            if place.kind == "country" and target.country == place.country:
                return True
            if remote and target.within(place):
                return True
    return radius_miles > 0 and near(wanted, posted, radius_miles)
