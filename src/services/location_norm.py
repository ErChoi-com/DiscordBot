"""Canonical location normalization service.

Standardizes location strings across the bot to the canonical format:
    City, State/Province, Country
    e.g. "Toronto, Ontario, Canada", "Austin, Texas, United States"

Also handles:
    - Remote/Hybrid variants: "Toronto, Ontario, Canada (Remote)", "Remote, Canada"
    - Province + Country: "Ontario, Canada"
    - Country only: "Canada", "United States"
    - Workday formatting: "CA - ON - Toronto" -> "Toronto, Ontario, Canada"
    - Noise/Street addresses: "3401 Dufferin St., Toronto, ON" -> "Toronto, Ontario, Canada"
    - Multi-location: "Boston, MA; Toronto, ON" -> "Boston, Massachusetts, United States; Toronto, Ontario, Canada"
"""
from __future__ import annotations

import re
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any

_SERVICES_DIR = Path(__file__).resolve().parent
_DATA_DIR = _SERVICES_DIR.parent.parent / "data"
GEO_DB_PATH = _DATA_DIR / "geo.db"

# ── Province & State Dictionaries ────────────────────────────────────────────

CA_PROVINCES = {
    "AB": "Alberta",
    "BC": "British Columbia",
    "MB": "Manitoba",
    "NB": "New Brunswick",
    "NL": "Newfoundland and Labrador",
    "NS": "Nova Scotia",
    "NT": "Northwest Territories",
    "NU": "Nunavut",
    "ON": "Ontario",
    "PE": "Prince Edward Island",
    "QC": "Quebec",
    "SK": "Saskatchewan",
    "YT": "Yukon",
}
CA_PROVINCES_LOWER = {k.lower(): v for k, v in CA_PROVINCES.items()}
CA_PROVINCES_LOWER.update({v.lower(): v for v in CA_PROVINCES.values()})

US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa",
    "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri",
    "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey",
    "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio",
    "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina",
    "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
    "DC": "District of Columbia", "PR": "Puerto Rico",
}
US_STATES_LOWER = {k.lower(): v for k, v in US_STATES.items()}
US_STATES_LOWER.update({v.lower(): v for v in US_STATES.values()})

COUNTRY_MAP = {
    "ca": "Canada", "can": "Canada", "canada": "Canada",
    "us": "United States", "usa": "United States", "united states": "United States",
    "united states of america": "United States",
    "uk": "United Kingdom", "gb": "United Kingdom", "united kingdom": "United Kingdom",
    "great britain": "United Kingdom", "england": "United Kingdom", "scotland": "United Kingdom",
    "wales": "United Kingdom", "northern ireland": "United Kingdom",
    "de": "Germany", "germany": "Germany", "deutschland": "Germany",
    "fr": "France", "france": "France",
    "au": "Australia", "australia": "Australia",
    "nz": "New Zealand", "new zealand": "New Zealand",
    "in": "India", "india": "India",
    "br": "Brazil", "brazil": "Brazil",
    "mx": "Mexico", "mexico": "Mexico",
    "ie": "Ireland", "ireland": "Ireland",
    "nl": "Netherlands", "netherlands": "Netherlands",
    "es": "Spain", "spain": "Spain",
    "it": "Italy", "italy": "Italy",
    "pl": "Poland", "poland": "Poland",
    "se": "Sweden", "sweden": "Sweden",
    "no": "Norway", "norway": "Norway",
    "dk": "Denmark", "denmark": "Denmark",
    "fi": "Finland", "finland": "Finland",
    "ch": "Switzerland", "switzerland": "Switzerland",
    "jp": "Japan", "japan": "Japan",
    "sg": "Singapore", "singapore": "Singapore",
}

# ── City & Metro Aliases ──────────────────────────────────────────────────────

METRO_ALIASES = {
    # Canada
    "gta": "toronto",
    "greater toronto": "toronto",
    "greater toronto area": "toronto",
    "greater vancouver": "vancouver",
    "greater vancouver area": "vancouver",
    "metro vancouver": "vancouver",
    "greater montreal": "montreal",
    "greater montreal area": "montreal",
    "kitchener waterloo": "waterloo",
    "kitchener-waterloo": "waterloo",
    # US & Tech Hubs
    "sf": "san francisco",
    "sf bay area": "san francisco",
    "bay area": "san francisco",
    "san francisco bay area": "san francisco",
    "silicon valley": "san jose",
    "nyc": "new york city",
    "new york": "new york city",
    "ny city": "new york city",
    "ny metro": "new york city",
    "nyc metro": "new york city",
    "la": "los angeles",
    "greater los angeles": "los angeles",
    "la metro": "los angeles",
    "greater seattle": "seattle",
    "seattle metro": "seattle",
    "greater boston": "boston",
    "boston metro": "boston",
    "greater chicago": "chicago",
    "chicago metro": "chicago",
    "dc metro": "washington",
    "washington dc": "washington",
}

# ── Geo Database Connection ──────────────────────────────────────────────────

_db_conn: sqlite3.Connection | None = None
_admin_code_map: dict[tuple[str, str], str] | None = None


def _get_geo_db() -> sqlite3.Connection | None:
    global _db_conn, _admin_code_map
    if _db_conn is None and GEO_DB_PATH.exists():
        try:
            _db_conn = sqlite3.connect(f"file:{GEO_DB_PATH.resolve()}?mode=ro", uri=True, check_same_thread=False)
            # Lazily build code map from geo_admin1_by_name for instant geo_cities resolution
            cur = _db_conn.cursor()
            _admin_code_map = {
                (cc, a1): name.title()
                for name, cc, a1 in cur.execute("SELECT name_lower, country_code, admin1_code FROM geo_admin1_by_name")
            }
        except Exception:
            _db_conn = None
    return _db_conn


@lru_cache(maxsize=20000)
def query_geo(city_norm: str, country_hint: str | None = None, admin_hint: str | None = None) -> tuple[str, str, str] | None:
    """Query geo.db for (city, admin, country) with multi-table fallback and caching."""
    if not city_norm:
        return None
    city_norm = city_norm.strip().lower()
    city_norm = METRO_ALIASES.get(city_norm, city_norm)

    db = _get_geo_db()
    if not db:
        return None
    cur = db.cursor()

    # 1. Primary lookup: 'locations' table (235,844 major cities with population ranking)
    if country_hint and admin_hint:
        rows = cur.execute(
            "SELECT city, admin, country FROM locations WHERE city_norm=? AND country=? AND (admin_norm=? OR admin_norm LIKE ?) ORDER BY population DESC LIMIT 1",
            (city_norm, country_hint, admin_hint, f"{admin_hint}%")
        ).fetchall()
        if rows:
            return rows[0]

    if country_hint:
        rows = cur.execute(
            "SELECT city, admin, country FROM locations WHERE city_norm=? AND country=? ORDER BY population DESC LIMIT 1",
            (city_norm, country_hint)
        ).fetchall()
        if rows:
            return rows[0]

    if admin_hint:
        rows = cur.execute(
            "SELECT city, admin, country FROM locations WHERE city_norm=? AND (admin_norm=? OR admin_norm LIKE ?) ORDER BY population DESC LIMIT 1",
            (city_norm, admin_hint, f"{admin_hint}%")
        ).fetchall()
        if rows:
            return rows[0]

    # Canadian priority in locations
    rows = cur.execute(
        "SELECT city, admin, country FROM locations WHERE city_norm=? AND country='CA' ORDER BY population DESC LIMIT 1",
        (city_norm,)
    ).fetchall()
    if rows:
        return rows[0]

    # Largest population globally in locations
    rows = cur.execute(
        "SELECT city, admin, country FROM locations WHERE city_norm=? ORDER BY population DESC LIMIT 1",
        (city_norm,)
    ).fetchall()
    if rows:
        return rows[0]

    # 2. Secondary fallback: 'geo_cities' table (1,200,941 cities/towns worldwide)
    admin_map = _admin_code_map or {}
    if country_hint:
        row = cur.execute(
            "SELECT city_lower, country_code, admin1_code FROM geo_cities WHERE city_lower=? AND country_code=? LIMIT 1",
            (city_norm, country_hint)
        ).fetchone()
        if row:
            adm = admin_map.get((row[1], row[2]), "")
            return (row[0].title(), adm, row[1])

    # Canadian priority in geo_cities
    row = cur.execute(
        "SELECT city_lower, country_code, admin1_code FROM geo_cities WHERE city_lower=? AND country_code='CA' LIMIT 1",
        (city_norm,)
    ).fetchone()
    if row:
        adm = admin_map.get((row[1], row[2]), "")
        return (row[0].title(), adm, row[1])

    # Global in geo_cities
    row = cur.execute(
        "SELECT city_lower, country_code, admin1_code FROM geo_cities WHERE city_lower=? LIMIT 1",
        (city_norm,)
    ).fetchone()
    if row:
        adm = admin_map.get((row[1], row[2]), "")
        return (row[0].title(), adm, row[1])

    return None


def clean_mojibake(s: str) -> str:
    """Clean corrupt UTF-8 replacement characters and common accented city names."""
    if not s:
        return ""
    s = s.replace("\ufffd", "e")
    s = s.replace("Montral", "Montreal").replace("Montréal", "Montreal")
    s = s.replace("Qubec", "Quebec").replace("Québec", "Quebec")
    return s.strip()


def normalize_single_location(raw: str) -> str:
    """Standardize a single location string into 'City, State/Province, Country'."""
    raw = clean_mojibake(raw)
    if not raw:
        return ""

    lower_raw = raw.lower().strip()
    if lower_raw in ("n/a", "none", "unspecified", "tbd", "unknown", "various", "not specified"):
        return ""
    if re.match(r"^\d+\s+locations?$", raw, re.IGNORECASE) or lower_raw == "multiple locations":
        return "Multiple Locations"

    # 1. Workday 3-part format: CA - ON - Toronto or US - CA - San Francisco
    m_workday = re.match(r"^([A-Za-z]{2})\s*[-–—]\s*([A-Za-z]{2})\s*[-–—]\s*(.+)$", raw)
    if m_workday:
        c_code, p_code, city_part = m_workday.group(1).upper(), m_workday.group(2).upper(), m_workday.group(3).strip()
        c_name = COUNTRY_MAP.get(c_code.lower(), c_code)
        p_name = CA_PROVINCES.get(p_code) or US_STATES.get(p_code) or p_code
        geo = query_geo(city_part.lower(), country_hint=c_code, admin_hint=p_name.lower())
        c_disp = clean_mojibake(geo[0]) if geo else city_part.title()
        return f"{c_disp}, {p_name}, {c_name}"

    # 2. Workday 2-part format: CA - Toronto or US - Austin
    m_wd2 = re.match(r"^([A-Za-z]{2})\s*[-–—]\s*(.+)$", raw)
    if m_wd2 and m_wd2.group(1).lower() in COUNTRY_MAP:
        c_code, city_part = m_wd2.group(1).upper(), m_wd2.group(2).strip()
        if city_part.lower() in ("remote", "wfh", "telecommute"):
            return f"Remote, {COUNTRY_MAP[c_code.lower()]}"
        geo = query_geo(city_part.lower(), country_hint=c_code)
        if geo:
            c_name = COUNTRY_MAP.get(geo[2].lower(), geo[2])
            p_name = CA_PROVINCES.get(geo[1].upper()) or US_STATES.get(geo[1].upper()) or geo[1]
            return f"{clean_mojibake(geo[0])}, {p_name}, {c_name}"

    # 3. Detect Remote and Hybrid intent
    is_remote = bool(re.search(r"\b(?:remote|work from home|wfh|telecommute)\b", raw, re.IGNORECASE))
    is_hybrid = bool(re.search(r"\bhybrid\b", raw, re.IGNORECASE))

    # Strip remote / hybrid annotations for locality parsing
    text = re.sub(r"\s*\((?:remote|hybrid|wfh|telecommute)[^)]*\)", "", raw, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:remote|work from home|wfh|telecommute|hybrid)\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[-–—:,/]\s*$", "", text).strip()
    text = re.sub(r"^\s*[-–—:,/]", "", text).strip()

    # Check for pure Remote + Country e.g. "Remote - Canada" or "Canada Remote"
    clean_rem_text = re.sub(r"[^a-zA-Z\s]", "", text).strip().lower()
    if clean_rem_text in COUNTRY_MAP:
        country_name = COUNTRY_MAP[clean_rem_text]
        return f"Remote, {country_name}" if is_remote else country_name

    # Check if remaining text is empty and original was remote
    if not text.strip() and is_remote:
        return "Remote"

    # Strip store numbers / prefixes e.g. "00007 - Diamonds Direct...", "0046-Chicago", "AAH - San Diego"
    text = re.sub(r"^\s*(?:\d{2,6}\s*[-–—]\s*|[A-Za-z]{2,5}\s*[-–—]\s*)", "", text)
    # Strip office/data center/plant/facility suffixes
    text = re.sub(r"\s*[-–—]\s*(?:data center|office|hq|corporate|plant|facility).*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:office|hq)\b", "", text, flags=re.IGNORECASE).strip()

    # Clean zip codes and postal codes
    text = re.sub(r"\b[A-Za-z]\d[A-Za-z]\s*\d[A-Za-z]\d\b", "", text)  # Canadian postal code (e.g. M5H 0A4)
    text = re.sub(r"\b\d{5}(?:-\d{4})?\b", "", text)  # US zip code

    # Normalize missing spaces after commas (e.g. 'Atlanta,Georgia')
    text = re.sub(r",([^\s])", r", \1", text)

    # Split by comma
    parts = [clean_mojibake(p.strip().strip("-–—")) for p in text.split(",") if p.strip()]

    # If first part looks like a street address, drop it
    if len(parts) > 1 and re.match(r"^\d+[\w\s.-]+(?:st|street|ave|avenue|blvd|boulevard|rd|road|dr|drive|way|pl|place|square|pkwy|hwy)\b", parts[0], re.IGNORECASE):
        parts = parts[1:]
    elif len(parts) > 1 and re.match(r"^\d+\s+[A-Za-z]", parts[0]):
        parts = parts[1:]

    city_cand: str | None = None
    admin_cand: str | None = None
    country_cand: str | None = None

    if len(parts) >= 3:
        city_cand = parts[0]
        admin_cand = parts[1]
        country_cand = parts[2]
    elif len(parts) == 2:
        city_cand = parts[0]
        second = parts[1].strip()
        second_low = second.lower()
        if second_low in CA_PROVINCES_LOWER:
            admin_cand = CA_PROVINCES_LOWER[second_low]
            country_cand = "Canada"
        elif second_low in US_STATES_LOWER:
            # Ambiguity check for "CA": could be California or Canada
            if second_low == "ca":
                # Check if city is in Canada vs California
                r_ca = query_geo(city_cand.lower(), country_hint="CA")
                if r_ca and r_ca[2] == "CA":
                    admin_cand = CA_PROVINCES.get(r_ca[1].upper()) or r_ca[1]
                    country_cand = "Canada"
                else:
                    admin_cand = "California"
                    country_cand = "United States"
            else:
                admin_cand = US_STATES_LOWER[second_low]
                country_cand = "United States"
        elif second_low in COUNTRY_MAP:
            country_cand = COUNTRY_MAP[second_low]
            # Check if city_cand is actually a province in that country (e.g. "Ontario, Canada")
            if country_cand == "Canada" and city_cand.lower() in CA_PROVINCES_LOWER:
                admin_cand = CA_PROVINCES_LOWER[city_cand.lower()]
                city_cand = None
        else:
            admin_cand = second
    elif len(parts) == 1 and parts[0]:
        single = parts[0].strip()
        single_low = single.lower()
        if single_low in COUNTRY_MAP:
            country_cand = COUNTRY_MAP[single_low]
        elif single_low in CA_PROVINCES_LOWER:
            admin_cand = CA_PROVINCES_LOWER[single_low]
            country_cand = "Canada"
        elif single_low in US_STATES_LOWER:
            admin_cand = US_STATES_LOWER[single_low]
            country_cand = "United States"
        else:
            city_cand = single

    # Normalize admin if present
    if admin_cand:
        a_low = admin_cand.lower()
        if a_low in CA_PROVINCES_LOWER:
            admin_cand = CA_PROVINCES_LOWER[a_low]
            if not country_cand:
                country_cand = "Canada"
        elif a_low in US_STATES_LOWER:
            admin_cand = US_STATES_LOWER[a_low]
            if not country_cand:
                country_cand = "United States"

    # Normalize country if present
    if country_cand:
        c_low = country_cand.lower()
        if c_low in COUNTRY_MAP:
            country_cand = COUNTRY_MAP[c_low]

    # Dissect city candidate via geo.db
    if city_cand:
        c_hint = "CA" if country_cand == "Canada" else ("US" if country_cand == "United States" else None)
        a_hint = admin_cand.lower() if admin_cand else None
        geo = query_geo(city_cand.lower(), country_hint=c_hint, admin_hint=a_hint)
        if not geo:
            # If city_cand contains noise at the beginning, try words from the right
            words = [w for w in re.split(r"[\s.-]+", city_cand) if w]
            for n in range(min(4, len(words)), 0, -1):
                cand = " ".join(words[-n:]).lower()
                geo = query_geo(cand, country_hint=c_hint, admin_hint=a_hint)
                if geo:
                    break
        if geo:
            city_cand = clean_mojibake(geo[0])
            if not admin_cand and geo[1]:
                admin_cand = CA_PROVINCES.get(geo[1].upper()) or US_STATES.get(geo[1].upper()) or geo[1]
            if not country_cand and geo[2]:
                country_cand = COUNTRY_MAP.get(geo[2].lower(), geo[2])

    res_parts = [p for p in [city_cand, admin_cand, country_cand] if p]
    if res_parts:
        final_str = ", ".join(res_parts)
        if is_remote:
            final_str += " (Remote)"
        elif is_hybrid:
            final_str += " (Hybrid)"
        return final_str

    if is_remote:
        return "Remote"
    return raw


def normalize_location(raw_location: Any) -> str:
    """Standardize any location string into canonical format.
    
    Handles multi-location lists separated by semicolons or slashes.
    """
    if not raw_location or not str(raw_location).strip():
        return ""
    raw_str = str(raw_location).strip()

    # Multi-location separated by semicolon
    if ";" in raw_str:
        sub_locs = [p.strip() for p in raw_str.split(";") if p.strip()]
        normed = [normalize_single_location(p) for p in sub_locs]
        deduped = list(dict.fromkeys(normed))
        return "; ".join(deduped)

    return normalize_single_location(raw_str)


def is_likely_location(text: str) -> bool:
    """Check whether a parenthetical string looks like a location."""
    if not text:
        return False
    lower = text.lower().strip()
    if any(k in lower for k in ("remote", "hybrid", "wfh", "canada", "united states", "usa", "toronto", "ontario")):
        return True
    if lower in CA_PROVINCES_LOWER or lower in US_STATES_LOWER or lower in COUNTRY_MAP:
        return True
    # "City, Prov" format
    if "," in text:
        return True
    return False


def standardize_title_location(title: str, location: str | None = None) -> str:
    """Ensure that any trailing location tag in a job title is canonical.
    
    If title ends with '(something)', and that something is a location,
    normalizes it to the standard format.
    """
    if not title:
        return ""
    title = title.strip()
    m = re.search(r"\s*\(([^)]+)\)\s*$", title)
    if not m:
        if location:
            norm_loc = normalize_location(location)
            if norm_loc:
                return f"{title} ({norm_loc})"
        return title

    inside = m.group(1).strip()
    prefix = title[:m.start()].strip()

    # If inside is a location, normalize it
    if is_likely_location(inside):
        norm_loc = normalize_location(inside)
        return f"{prefix} ({norm_loc})" if norm_loc else prefix

    # If an explicit location was provided and inside is not a location
    if location:
        norm_loc = normalize_location(location)
        if norm_loc:
            return f"{prefix} ({inside}) ({norm_loc})"

    return title
