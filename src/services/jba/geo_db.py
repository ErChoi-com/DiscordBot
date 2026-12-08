"""
Central SQLite-backed geo database (geo.db in data/).

Provides read-only access to the pre-built geo tables and caches Glassdoor
location ID lookups so the autocomplete endpoint is only hit once per city.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from collections.abc import Mapping

_THIS_DIR = Path(__file__).resolve().parent
_DATA_DIR = _THIS_DIR.parent.parent.parent / "data"

GEO_DB_PATH = _DATA_DIR / "geo.db"


# Journal mode is a property of the FILE, not of a connection, so it survives
# every close and only ever needs setting once. Re-asserting it on each open
# was not free: switching journal mode rewrites the database header and so
# needs an exclusive lock, which a single other open connection is enough to
# deny. Reads share the file happily; this one pragma did not, and it was the
# only reason a read path could fail at all.
_WAL_SETUP_TIMEOUT_S = 2.0


def _open(db_path: Path = GEO_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        # Best effort. If another connection holds the file, keep whatever mode
        # it already has -- delete-mode reads and writes are both correct, just
        # less concurrent, which is strictly better than failing to open.
        conn.execute(f"PRAGMA busy_timeout={int(_WAL_SETUP_TIMEOUT_S * 1000)}")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    except sqlite3.Error:
        pass
    return conn


# ── Build lookup dicts (same interface as geolocation.build_lookup) ──────────

def build_lookup_from_db(db_path: Path = GEO_DB_PATH) -> dict[str, dict]:
    """Return the four-dict structure expected by geolocation.lookup_location()."""
    maps: dict[str, dict] = {
        "city_admin_country": {},
        "city_country": {},
        "city_admin": {},
        "city": {},
    }
    _pop: dict[str, dict] = {"city_country": {}, "city_admin": {}, "city": {}}

    conn = _open(db_path)
    try:
        for city_norm, admin_norm, country, lat, lng, pop in conn.execute(
            "SELECT city_norm, admin_norm, country, lat, lng, population FROM locations"
        ):
            coords = [lat, lng]
            pop = int(pop or 0)

            if admin_norm and country:
                key = f"{city_norm}|{admin_norm}|{country}"
                maps["city_admin_country"].setdefault(key, coords)

            if country:
                key = f"{city_norm}|{country}"
                if pop > _pop["city_country"].get(key, -1):
                    maps["city_country"][key] = coords
                    _pop["city_country"][key] = pop

            if admin_norm:
                key = f"{city_norm}|{admin_norm}"
                if pop > _pop["city_admin"].get(key, -1):
                    maps["city_admin"][key] = coords
                    _pop["city_admin"][key] = pop

            if pop > _pop["city"].get(city_norm, -1):
                maps["city"][city_norm] = coords
                _pop["city"][city_norm] = pop
    finally:
        conn.close()

    return maps


# ── Load geo lookup dicts (same interface as ats_service._load_geo_lookup) ───

def load_geo_lookup_from_db(db_path: Path = GEO_DB_PATH) -> tuple[Mapping, dict, Mapping]:
    """Return (cities, admin1_by_code, admin1_by_name) for ats_service.

    Both mappings read name -> [(country, admin1), ...], most populous first
    -- an unqualified "Toronto" means the one in Ontario, not the 5,670-person
    town in New South Wales that GeoNames lists first. They are views over the
    shared place index (services.places), not copies of it: `cities.index` is
    the index itself, for callers that read locations hierarchically.

    admin1_by_code is returned as an empty dict -- ats_service loads it but
    never queries _geo_admin1_code; all subdivision lookups go through
    pycountry (_ca_us_subdiv_codes) or _geo_admin1_name instead.

    Raises when geo.db has no `places` table -- missing, or built before the
    table existed -- so the caller degrades and retries rather than matching
    against nothing. scripts/sync_geonames.py rebuilds an outdated geo.db.
    """
    from services.places import shared_index

    index = shared_index(db_path)
    return index.cities, {}, index.regions


def country_for_city(city: str, db_path: Path = GEO_DB_PATH) -> str | None:
    """ISO country code for a bare city name, or None when it is not decisive.

    For locations that name only a city -- "Basingstoke", "Dublin", "New York"
    -- which the string parser cannot place because they carry no country or
    admin token. Read the way a posting is (services.places.read_posting): the
    largest place of that name, so "London" resolves to GB.
    """
    from services.places import read_posting, shared_index

    if not (city or "").strip():
        return None
    try:
        found = read_posting(shared_index(db_path), city)
    except Exception:  # a geo-db problem must not take a caller down
        return None
    countries = {place.country for place in found or ()}
    return countries.pop() if len(countries) == 1 else None
