"""Location text for listings: the place geo.db reads a posting's location as.

Every board's location reaches a channel in one shape, the one LinkedIn uses
-- "Montréal, Quebec, Canada" -- built from geo.db's own names for the place
services.places reads out of the field. That reader is the location gate's,
so a listing says exactly what the gate understood, and reading the listing
again finds the same place. Nothing is decided here that the reader does not
decide: a bare "Ontario" is whatever the reader takes an unqualified name to
be, and a field that names no place ("Bay Area", "N/A") is shown as the
posting wrote it.
"""
from __future__ import annotations

import functools
import re
from typing import Any

from services import places

_REMOTE = re.compile(r"\b(?:remote|work\s+from\s+home|wfh|telecommute)\b", re.IGNORECASE)
_HYBRID = re.compile(r"\bhybrid\b", re.IGNORECASE)
#: A listing puts the location in parentheses, so brackets and pipes in a
#: field that names no place become the commas they separate parameters as.
_BRACKETS = re.compile(r"\s*[()\[\]|]+\s*")
_COMMAS = re.compile(r"\s*,(?:\s*,)*\s*")


def _place_index():
    # The gate's index: one load, one retry policy while geo.db is locked.
    from services.ats_service import _place_index as gate_index
    return gate_index()


def _mode(text: str) -> str:
    """"Remote", "Hybrid" or both, in the order the field says them."""
    said = sorted((m.start(), word) for pattern, word in ((_REMOTE, "Remote"), (_HYBRID, "Hybrid"))
                  for m in [pattern.search(text)] if m)
    return ", ".join(word for _, word in said)


def _as_written(text: str) -> str:
    return _COMMAS.sub(", ", " ".join(_BRACKETS.sub(", ", text).split())).strip(" ,")


def _named(index, text: str) -> list[tuple[places.Place, str]]:
    return places.name_posting(index, text) if index is not None else []


# Keyed by index as well as text: an answer given while geo.db was unavailable
# (index None) must not outlive its recovery.
@functools.lru_cache(maxsize=50_000)
def _render(index, text: str) -> str:
    rendered: list[str] = []
    for alternative in places._OR_POSTING.split(text):
        named = _named(index, alternative)
        if named:
            place, written = named[0]
            label = places.place_label(index, place, written)
            # The posting's own name for a town is kept only where it reads
            # back as that town: "Store - Ellicott City" is two levels.
            if written and _named(index, label)[:1] != [(place, written)]:
                label = places.place_label(index, place)
            mode = _mode(alternative)
            # A listing already puts the location in parentheses, so the
            # mode follows a dash -- a level separator, read back as such.
            label = f"{label} - {mode}" if mode else label
        else:
            label = _as_written(alternative)
        if label and label not in rendered:
            rendered.append(label)
    return " or ".join(rendered)


def normalize_location(raw_location: Any) -> str:
    """*raw_location* as "City, Region, Country" in geo.db's names.

    One location per lowercase " or " in the field, each named at the most
    specific level the reader found -- "Region, Country" or "Country" when
    that is all it says -- with " - Remote" or " - Hybrid" when the field
    says so. A location that names no place is kept as written.
    """
    text = " ".join(str(raw_location or "").split())
    if not text:
        return ""
    return _render(_place_index(), text)


def repeats_location(text: str, location: Any) -> bool:
    """Whether *text* -- a title's trailing parenthetical -- says nothing the
    posting's location does not: the same places, or only the remote/hybrid
    word the location says too. A listing ends with its location, so such a
    parenthetical is the location twice; anything else ("Mobile", "Python",
    "12 Months") is part of the title.
    """
    text, location = " ".join(text.split()), " ".join(str(location or "").split())
    if not text or not location:
        return False
    if places.fold(text) == places.fold(location):
        return True
    said = {word for word in _mode(text).split(", ") if word}
    if not said <= {word for word in _mode(location).split(", ") if word}:
        return False
    index = _place_index()
    named = _named(index, text)
    if named:
        return [p for p, _ in named] == [p for p, _ in _named(index, location)]
    return bool(said) and not _as_written(_HYBRID.sub(" ", _REMOTE.sub(" ", text))).strip(" -–—/,")
