"""Turn a careers-page title into the employer it names.

Every source of a name -- a board's API field, an og:site_name, a <title> --
hands back what the tenant typed into its careers-site settings, and tenants
dress the name up: "Sage Ventures LLC - Career Page", "Job Listings - Gathr
Outdoors Jobs", "Working at CommonSpirit Health", "Jobs bei Pegador®". One
cleaner serves all of them, so a vocabulary fix lands on every platform.

The rule throughout is to cut only what is careers vocabulary. A separator
splits a name only when one side of it is that vocabulary, which is what
keeps "CaptiveAire - Region 114 Western PA" whole.

Two more cuts sit on top of that vocabulary. A platform's own template, learned
from its tenants' names (affixes.py), is handed in per call. And legal forms
(Inc, LLC, GmbH & Co. KG) come off the end, so the same employer reads the
same whichever board it posts on.
"""
from __future__ import annotations

import html
import re
from collections.abc import Callable, Iterable

from .affixes import NO_AFFIXES, Affixes

# Words that mark a phrase as being about the careers site rather than the
# employer. Seeing one is what lets a side of a separator be dropped.
_CAREERS_WORD = re.compile(
    r"\b(?:careers?|jobs?|join|opportunit(?:y|ies)|hiring|openings?|vacanc(?:y|ies)"
    r"|listings?|emplois?|d'emploi|offres|karriere|stellenangebote|stellen)\b",
    re.IGNORECASE)

# Trailing words that may be peeled off a name, but only as a run that holds
# at least one _CAREERS_WORD: "Front Page" keeps its "Page", "Carelink Career
# Page" does not.
_SUFFIX_WORDS = frozenset({
    "career", "careers", "job", "jobs", "opportunity", "opportunities",
    "opening", "openings", "listing", "listings", "vacancies", "page", "portal",
    "site", "sites", "external", "internal", "board", "all", "set", "home",
    "us", "join", "current", "open", "positions", "available", "search",
})

# "Working at X", "Jobs bei X", "Careers at X". The connector is required:
# without it "Career Education Corp" would lose its first word.
_PREFIX = re.compile(
    r"^(?:working|work|jobs?|careers?|join(?:\s+us)?|opportunities|karriere|"
    r"offres\s+d'emploi|emplois?)\s+(?:at|bei|chez|with|for|à)(?:\s+|$)",
    re.IGNORECASE)

# A separator is a dash, bar or colon with space around it, so "Coca-Cola"
# and "Rolls-Royce" are never split.
_SEPARATOR = re.compile(r"\s+[-–—|]\s+|\s*\|\s*|:\s+")

_MARKS = re.compile(r"[®™©]")

# A payroll legal-entity code in front of the name: Workday's
# hiringOrganization ("CO39 St. Lukes Hospital", "01 VITALANT") and Paylocity
# ("CS153030 - River Bend Golf & Country Club"). Only shapes no brand takes:
# two+ capitals then two+ digits, or a zero-padded number -- so "84 Lumber",
# "3M" and "A1 Garage Doors" keep their first word.
_ENTITY_CODE = re.compile(r"^(?:[A-Z]{2,4}_?\d{2,8}|0\d{1,3})(?:\s+[-–—|:]\s+|\s+)(?=\w)")

# Whole parts that are page furniture, never a name: iCIMS titles its intro
# page "NaphCare | Careers Center | Welcome".
_FILLER_PARTS = frozenset({"welcome", "home", "homepage", "home page"})

# What a tenant that never named its site shows instead of a name, alone
# ("Candidate Experience site") or after it ("Pearson Candidate Experience Site").
_PLACEHOLDERS = ("candidate experience",)
_PLACEHOLDER_TAIL = re.compile(r"\s*\bcandidate\s+experience(?:\s+sites?)?$", re.IGNORECASE)

# Legal forms cut off the end. Only a run holding one of the core words goes:
# "Smith & Co" keeps its "& Co", "Pegador GmbH & Co. KG" loses all four.
_LEGAL_CORE = frozenset({
    "inc", "llc", "ltd", "limited", "corp", "corporation", "incorporated", "gmbh",
    "plc", "ulc", "llp", "pllc", "lp", "ag", "kg", "kgaa", "pty", "bv", "nv",
})
_LEGAL_WORDS = _LEGAL_CORE | {"co", "&", "and", "sa", "se", "mbh"}

# Words that name nobody on their own: what is left of "Jobs bei" with no name
# after it, or of "The Limited" were its form cut.
_CONNECTORS = frozenset({
    "a", "an", "and", "&", "at", "bei", "chez", "de", "der", "die", "das", "du",
    "for", "für", "la", "le", "of", "the", "und", "with", "à",
})

# The ATS vendors themselves. A board that ships its vendor's default title
# names the software, not the employer. Oracle is deliberately absent: one
# Oracle host (eeho) is Oracle's own hiring, and Gem and Amazon for the same
# reason: both hire through their own boards.
DEFAULT_VENDOR_NAMES = frozenset({
    "adp", "applicantpro", "ashby", "avature", "bamboohr", "breezy", "breezy hr", "eightfold",
    "greenhouse", "icims", "jazzhr", "jobvite", "lever", "manatal", "paylocity",
    "personio", "pinpoint", "recruitee", "rippling", "smartrecruiters", "taleo",
    "teamtailor", "ukg", "ultipro", "workable", "workday",
})


class CompanyNameCleaner:
    """Reduces a raw careers-site name to the employer, or "" when it names none."""

    # Bumped whenever a rule here changes what a name cleans to, so a store
    # holding raw names knows to clean them again.
    RULES_VERSION = 2

    def __init__(self, max_length: int = 80,
                 vendor_names: Iterable[str] = DEFAULT_VENDOR_NAMES) -> None:
        self._max_length = max_length
        self._vendor_names = frozenset(v.lower() for v in vendor_names)

    @property
    def fixed_words(self) -> frozenset[str]:
        """Words a fixed rule here already cuts or rejects -- not worth learning."""
        return _LEGAL_WORDS | _CONNECTORS

    def clean(self, raw: object, affixes: Affixes = NO_AFFIXES) -> str:
        """*affixes* is the platform's learned template, cut before any rule."""
        if not isinstance(raw, str):
            return ""
        text = " ".join(_MARKS.sub("", html.unescape(raw)).split())
        text = _ENTITY_CODE.sub("", text)
        # Before the split: in "Jobs bei GESIS - Leibniz-Institut" the lead-in
        # would otherwise make the side holding the name the careers side.
        text = _PREFIX.sub("", text)
        text = _PLACEHOLDER_TAIL.sub("", affixes.strip(text) if affixes else text)
        if not text:
            return ""
        parts = _SEPARATOR.split(text)
        if len(parts) > 1:
            # "Acme Careers | Jobvite": the vendor's own name goes first, so
            # that what is left is judged among the employer's parts only.
            # Furniture too ("B&Q Careers: Home", "... Careers Site - 2022"),
            # or the careers side would be judged against it and lose.
            named = [p for p in parts if not self._is_furniture(p)]
            kept = named if len(named) < 2 else [
                p for p in named if not self._is_careers_side(p, named)]
            # "WinCo Foods - WinCo Foods", "Mythics - Mythics LLC - Careers".
            kept = _distinct(kept, lambda p: _legal(self._trim(p)).lower())
            # Nothing was dropped: the separator is part of the name.
            text = text if len(kept) == len(parts) else " - ".join(
                _legal(self._trim(p)) for p in kept)
        text = _legal(self._trim(text))
        return text if self._acceptable(text, affixes) else ""

    def _is_furniture(self, part: str) -> bool:
        lowered = part.strip().lower()
        return (lowered in self._vendor_names or lowered in _FILLER_PARTS
                or not any(ch.isalpha() for ch in lowered))

    def _is_careers_side(self, part: str, parts: list[str]) -> bool:
        if not self._trim(part):
            return True
        # "Join the squad! | Muchacho": careers talk on one side only.
        others = [p for p in parts if p is not part]
        return bool(_CAREERS_WORD.search(part)) and not any(
            _CAREERS_WORD.search(p) for p in others)

    @staticmethod
    def _trim(text: str) -> str:
        text = _PREFIX.sub("", text.strip()).strip(" -–—|:,")
        words = text.split()
        cut = len(words)
        while cut and re.sub(r"[^\w']", "", words[cut - 1].lower()) in _SUFFIX_WORDS:
            cut -= 1
        if cut < len(words) and _CAREERS_WORD.search(" ".join(words[cut:])):
            words = words[:cut]
        return " ".join(words).strip(" -–—|:,")

    def _acceptable(self, name: str, affixes: Affixes = NO_AFFIXES) -> bool:
        lowered = name.lower()
        if not name or len(name) > self._max_length:
            return False
        if not any(ch.isalpha() for ch in name):
            return False
        if lowered in self._vendor_names:
            return False
        if all(w in _CONNECTORS for w in _words(lowered)):
            return False
        # Nothing but the platform's own template is left ("Jobs bei").
        if affixes and affixes.covers(name):
            return False
        # A tenant that typed its website into the name field
        # ("Jobs bei https://bethanien-karriere.de/").
        if "://" in lowered or lowered.startswith("www."):
            return False
        return not any(p in lowered for p in _PLACEHOLDERS)


def _bare(word: str) -> str:
    return re.sub(r"[^\w&]", "", word.lower())


def _words(text: str) -> list[str]:
    return [w for w in (_bare(w) for w in text.split()) if w]


def _legal(text: str) -> str:
    words = text.split()
    cut = len(words)
    while cut > 1 and _bare(words[cut - 1]) in _LEGAL_WORDS:
        cut -= 1
    tail = {_bare(w) for w in words[cut:]}
    # "The Limited" is a name, not a form: keep the form when only connectors
    # would be left in front of it.
    if tail & _LEGAL_CORE and not all(w in _CONNECTORS for w in _words(" ".join(words[:cut]))):
        words = words[:cut]
    return " ".join(words).rstrip(" ,&-–—")


def _distinct(parts: list[str], key: Callable[[str], str]) -> list[str]:
    seen: set[str] = set()
    kept = []
    for part in parts:
        k = key(part)
        if k not in seen:
            seen.add(k)
            kept.append(part)
    return kept
