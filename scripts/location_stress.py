"""Stress the channel location gate (`ats_service._matches_location`).

location_sweep.py compares two versions of the gate with each other. This asks
whether one version is right, without a second version to compare against:

    hierarchy   what a city search keeps, its province and country keep too
    radius      a wider radius never drops a posting; a country search ignores it
    stated      a posting that spells out its province or country lands there
    lists       a posting naming several places with ; | / & or "and"
    towns       towns inside and outside 50 miles of Toronto, in five spellings
    namesakes   Toronto, Ohio and Vancouver, Washington stay out; odd spellings get in
    settings    ways of typing one channel location keep the same postings
    decoration  "(Hybrid)", stray commas and postal codes change no decision
    hostile     huge and malformed strings neither raise nor stall
    threads     cold caches under 32 threads give the single-thread answers

The first five run over every distinct location in the job archive, which is
opened read-only. A finding is something to look at, not proof of a bug.

Usage:
    python scripts/location_stress.py [--only towns,hostile] [--show 8]
"""
from __future__ import annotations

import argparse
import collections
import io
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from location_sweep import JOBS_DB, distinct_locations  # noqa: E402  (also puts src on sys.path)

from services import ats_service, places  # noqa: E402

match = ats_service._matches_location

#: narrow, wider, widest: whatever one keeps, those after it must keep.
CHAINS = (
    ("Toronto", "Ontario", "Canada"),
    ("mississauga", "Ontario", "Canada"),
    ("Hamilton, ON", "Ontario", "Canada"),
    ("London, Ontario", "Ontario", "Canada"),
    ("Vancouver", "British Columbia", "Canada"),
    ("Montreal", "Quebec, Canada", "Canada"),
    ("New York, NY", "New York", "United States"),
    ("Austin, TX", "Texas", "United States"),
    ("San Francisco", "California", "United States"),
    ("London, UK", "England", "United Kingdom"),
)

#: The settings the live channels use (city searches carry their radius).
CHANNEL_SETTINGS = (("Toronto", 50), ("mississauga", 10), ("Ontario", 25), ("Canada", 25))

#: (ending the posting spells out, settings it must pass, settings it must fail)
STATED = (
    (r", (?:Ontario|ON), (?:Canada|CA)$", ("Ontario", "Canada"), ("United States", "British Columbia")),
    (r", (?:British Columbia|BC), (?:Canada|CA)$", ("British Columbia", "Canada"), ("United States", "Ontario")),
    (r", (?:Quebec|Québec|QC), (?:Canada|CA)$", ("Quebec, Canada", "Canada"), ("United States", "Ontario")),
    (r", Canada$", ("Canada",), ("United States",)),
    (r", (?:United States(?: of America)?|USA|US)$", ("United States",), ("Canada", "Ontario", "Toronto")),
    (r", (?:United Kingdom|UK|GB)$", ("United Kingdom",), ("Canada", "United States")),
    (r", (?:India|IN, IN)$", ("India",), ("Canada", "United States")),
)

# Not "and": it sits inside names ("Newfoundland and Labrador").
LIST_SEPARATORS = re.compile(r"\s*(?:;|\||\n|\s/\s|\s&\s)\s*")

#: (posting, channel location, should it pass), every city search with 50 miles.
NAMESAKES = (
    *((posting, "Toronto", False) for posting in (
        "Toronto, OH", "Markham, IL", "Oakville, CT", "Burlington, VT", "Richmond, BC",
        "Richmond Hill, GA", "Vaughan, MS", "Milton, FL", "Brampton, England, United Kingdom",
        "Whitby, England, United Kingdom", "London, Ontario", "New York, NY", "Remote - US",
        "Ontario, Canada", "US")),
    *((posting, "Toronto", True) for posting in (
        "TORONTO, ON, CA", "toronto, ontario", "Toronto, ON M5V 2T6", "100 King St W, Toronto, ON",
        "Greater Toronto Area", "Greater Toronto Area, Canada", "CA-ON-Toronto", "Canada",
        "Remote - Canada", "Toronto, ON or New York, NY", "Mississauga, ON, CA")),
    ("Vancouver, WA", "Vancouver", False), ("Vancouver, WA", "Canada", False),
    ("Ontario, CA", "Ontario", False), ("Ontario, CA", "California", True),
    ("Ontario, California, United States", "Canada", False), ("London, ON", "London, UK", False),
    ("London", "Ontario", False), ("Cambridge, MA", "Ontario", False), ("Cambridge, ON", "Ontario", True),
    ("Waterloo, IA", "Ontario", False), ("Hamilton, OH", "Hamilton, ON", False),
    ("Kingston, Jamaica", "Ontario", False), ("Windsor, England", "Ontario", False),
    ("Burlington, MA, US", "Canada", False), ("Remote - United States", "Canada", False),
    ("San Francisco, CA", "Canada", False), ("Calgary, AB, CA", "Canada", True),
    ("GTA", "Ontario", True), ("Gatineau, QC", "Ontario", False),
    ("Ottawa, ON / Gatineau, QC", "Ontario", True), ("Hull, South Yorkshire", "Canada", False),
    ("Woodbridge, Ontario, CA", "Ontario", True), ("Woodbridge, Ontario, CA", "United States", False),
)

TOWNS_INSIDE = (
    "Toronto", "Mississauga", "Brampton", "Markham", "Vaughan", "Richmond Hill", "Oakville",
    "Burlington", "Milton", "Pickering", "Ajax", "Whitby", "Oshawa", "Aurora", "Newmarket",
    "Etobicoke", "North York", "Scarborough", "East York", "York", "Concord", "Woodbridge",
    "Thornhill", "Maple", "Bolton", "Caledon", "Halton Hills", "Georgetown", "Stouffville",
    "King City", "Downsview", "Don Mills", "Willowdale", "Rexdale", "Hamilton", "Guelph",
)
TOWNS_OUTSIDE = (
    "Ottawa", "London", "Kingston", "Waterloo", "Kitchener", "Windsor", "Peterborough",
    "Barrie", "Orillia", "Sudbury", "Thunder Bay",
)
ACROSS_THE_BORDER = ("Niagara Falls, NY", "Buffalo, NY", "Lewiston, NY, US", "Rochester, NY")
SPELLINGS = ("{}, ON", "{}, Ontario, Canada", "{}, ON, CA", "{}, ON, Canada", "{}")


def top(rows, counts, show):
    for loc in sorted(rows, key=lambda loc: -counts[loc])[:show]:
        print(f"      {counts[loc]:5}  {loc[:130]!r}")


def weight(rows, counts):
    return f"{len(rows):,} locations / {sum(counts[x] for x in rows):,} postings"


def check_hierarchy(counts, show):
    kept: dict[str, set[str]] = {}
    for chain in CHAINS:
        for setting in chain:
            if setting not in kept:
                kept[setting] = {loc for loc in counts if match(loc, setting)}
        for i, narrow in enumerate(chain):
            for broad in chain[i + 1:]:
                lost = kept[narrow] - kept[broad]
                if lost:
                    print(f"  {narrow!r} keeps but {broad!r} drops: {weight(lost, counts)}")
                    top(lost, counts, show)


def check_radius(counts, show):
    for setting in ("Toronto", "mississauga", "Vancouver", "New York, NY", "London, UK"):
        previous: set[str] = set()
        sizes = []
        for radius in (0, 1, 10, 50, 200, 12_500):
            now = {loc for loc in counts if match(loc, setting, radius)}
            if previous - now:
                print(f"  VIOLATION {setting!r} r={radius} drops {weight(previous - now, counts)}")
                top(previous - now, counts, show)
            sizes.append(f"r={radius}:{sum(counts[x] for x in now):,}")
            previous = now
        print(f"  {setting!r:16} postings kept  {'  '.join(sizes)}")
    for setting in ("Canada", "Ontario", "United States"):
        moved = [loc for loc in counts if match(loc, setting) != match(loc, setting, 500)]
        print(f"  {setting!r:16} changed by a 500 mi radius: {weight(moved, counts)}")
        top(moved, counts, show)


def check_stated(counts, show):
    for pattern, must_pass, must_fail in STATED:
        ending = re.compile(pattern)
        group = [loc for loc in counts if ending.search(loc) and not LIST_SEPARATORS.search(loc)
                 and " or " not in loc]
        print(f"  ending {pattern}: {weight(group, counts)}")
        for setting, wanted in [(s, True) for s in must_pass] + [(s, False) for s in must_fail]:
            wrong = [loc for loc in group if match(loc, setting) is not wanted]
            if wrong:
                print(f"    {setting!r} wrongly {'drops' if wanted else 'keeps'} {weight(wrong, counts)}")
                top(wrong, counts, show)


def _names_a_city(text):
    found = places.read_posting(ats_service._place_index(), text)
    return bool(found) and found[0].kind == "city"


def check_namesakes(counts, show):
    wrong = [(posting, setting, expected) for posting, setting, expected in NAMESAKES
             if match(posting, setting, 50) is not expected]
    print(f"  {len(NAMESAKES) - len(wrong)}/{len(NAMESAKES)} right")
    for posting, setting, expected in wrong:
        found = places.read_posting(ats_service._place_index(), posting)
        reading = ", ".join(map(str, found or ())) or "no place (text fallback)"
        print(f"      {setting!r} {'drops' if expected else 'keeps'} {posting!r}: reads as {reading}")


def check_lists(counts, show):
    listed = [loc for loc in counts if LIST_SEPARATORS.search(loc)]
    print(f"  postings naming several places: {weight(listed, counts)}")
    for setting, radius in CHANNEL_SETTINGS:
        missed = [
            loc for loc in listed
            if not match(loc, setting, radius)
            # A part counts only if it reads as a city by itself, so a stray
            # "CA" or "Remote" half does not.
            and any(_names_a_city(part) and match(part, setting, radius) for part in LIST_SEPARATORS.split(loc))
        ]
        print(f"  {setting!r} r={radius}: whole string dropped though one part passes: {weight(missed, counts)}")
        top(missed, counts, show)


def check_towns(counts, show):
    index = ats_service._place_index()
    centre = places.read_setting(index, "Toronto")[0]

    def reading(text):
        found = places.read_posting(index, text)
        if not found:
            return "no place (text fallback)"
        miles = places._miles_between(centre, found[0])
        return f"{found[0]}" + ("" if miles is None else f", {miles:.0f} mi from Toronto")

    for label, towns, expected in (("inside", TOWNS_INSIDE, True), ("outside", TOWNS_OUTSIDE, False)):
        wrong: dict[str, list[str]] = collections.defaultdict(list)
        for town in towns:
            for spelling in SPELLINGS:
                if match(spelling.format(town), "Toronto", 50) is not expected:
                    wrong[town].append(spelling)
        print(f"  expected {label} 50 mi: {len(towns) - len(wrong)}/{len(towns)} towns right in all spellings")
        for town, spellings in wrong.items():
            shown = ", ".join(repr(s.format(town)) for s in spellings)
            print(f"      WRONG {town}: {shown}\n            '{town}, ON' reads as {reading(town + ', ON')}")
    leaked = [town for town in ACROSS_THE_BORDER if match(town, "Toronto", 500)]
    print(f"  across the border kept even at 500 mi: {leaked or 'none'}")

    # Archived Ontario postings naming a town the reader gives up on: it reads
    # them as the whole province, so no city search can keep them.
    unread: collections.Counter = collections.Counter()
    for loc, n in counts.items():
        for place, written in places.name_posting(index, loc):
            if written and (place.kind, place.country, place.admin1) == ("region", "CA", "08"):
                unread[written.title()] += n
    print(f"  archived postings read as just 'Ontario' despite naming a town: {sum(unread.values()):,}")
    print(f"      most common: {dict(unread.most_common(25))}")

    # What the wrong towns above cost: archived postings that start with one,
    # say Ontario, and are dropped by the Toronto search.
    dropped: collections.Counter = collections.Counter()
    for town in TOWNS_INSIDE:
        in_ontario = re.compile(rf"^{re.escape(town)}\s*,\s*(?:ON|Ontario)\b", re.IGNORECASE)
        for loc, n in counts.items():
            if in_ontario.search(loc) and not match(loc, "Toronto", 50):
                dropped[town] += n
    print(f"  archived inside-50-mi postings a Toronto search drops: {sum(dropped.values()):,} {dict(dropped)}")


#: Ways of typing one channel location. Each group should keep the same postings.
SAME_SETTING = (
    ("Toronto", "toronto", "TORONTO", " Toronto ", "Toronto, ON", "toronto, on", "Toronto, Ontario",
     "Toronto, ON, Canada", "Toronto, Ontario, Canada", "GTA", "Greater Toronto Area"),
    ("Montreal", "Montréal", "montreal, qc"),
    ("St. John's, NL", "St Johns, NL", "Saint John's, Newfoundland and Labrador"),
    ("Ontario", "ontario", "Ontario, Canada", "ON, Canada"),
    ("mississauga", "Mississauga, ON", "Mississauga, Ontario, Canada"),
    ("Toronto or Mississauga", "Toronto OR Mississauga", "Mississauga or Toronto"),
)


def check_settings(counts, show):
    for first, *others in SAME_SETTING:
        base = {loc for loc in counts if match(loc, first, 50)}
        differing = 0
        for other in others:
            now = {loc for loc in counts if match(loc, other, 50)}
            if now != base:
                differing += 1
                print(f"  {other!r} vs {first!r}: loses {weight(base - now, counts)}; adds {weight(now - base, counts)}")
                top(base ^ now, counts, min(show, 3))
        print(f"  {first!r}: {len(others) - differing}/{len(others)} other spellings decide identically")


def check_decoration(counts, show):
    variants = {
        "(Hybrid)": lambda s: f"{s} (Hybrid)",
        "(On-site)": lambda s: f"{s} (On-site)",
        "Hybrid - prefix": lambda s: f"Hybrid - {s}",
        "trailing comma": lambda s: f"{s},",
        "doubled spaces": lambda s: "  " + s.replace(" ", "  ") + "  ",
        "postal code": lambda s: f"{s} M5V 2T6",
    }
    settings = (("Toronto", 50), ("Ontario", 0), ("Canada", 0), ("United States", 0))
    base = {(loc, s): match(loc, s, r) for loc in counts for s, r in settings}
    for name, change in variants.items():
        gained, lost = set(), set()
        for loc in counts:
            for s, r in settings:
                if match(change(loc), s, r) != base[loc, s]:
                    (lost if base[loc, s] else gained).add(loc)
        print(f"  {name:16} newly drops {weight(lost, counts)}; newly keeps {weight(gained, counts)}")
        top(lost | gained, counts, show)
    lost = {loc for loc in counts for s, r in settings
            if base[loc, s] and not match(f"{loc} (Remote)", s, r)}
    print(f"  '(Remote)' removes a match (it should only add) for {weight(lost, counts)}")
    top(lost, counts, show)


def hostile_cases(n):
    return {
        "many words that are regions": "Ontario " * n,
        "many comma levels": "Toronto, " * n,
        "many 'or' alternatives": " or ".join(["Toronto"] * n),
        "hyphen chain, no digit": "a-" * n,
        "run of spaces": "Toronto" + " " * n + "x",
        "code prefix chain": "AB-" * n + "x",
        "one long token": "x" * n,
        "open brackets": "(" * n,
        "dotted letters": "a." * n,
    }


def check_hostile(counts, show):
    fixed = ("", " ", ",", ";;;", "or", " or ", "Toronto or", "or Toronto", "()", "-", "--", ".", "123",
             "M5V 2T6", "🚀🚀", "\x00", "\ud800", "\u202eToronto", "TORONTO, ON, CA", "ToRoNtO",
             "Torontо, ON", "Montréal, QC", "'; DROP TABLE places;--", "nan", "None", "[object Object]")
    bad = []
    for text in fixed:
        for job, setting in ((text, "Toronto"), ("Toronto, ON", text)):
            try:
                match(job, setting, 50)
            except Exception as exc:  # the point is to find whatever it raises
                bad.append((job, setting, type(exc).__name__))
    print(f"  {len(fixed)} odd strings on both sides: {bad or 'no exceptions'}")
    print(f"  'Toronto, ON' against settings '', 'or', '123': "
          f"{[match('Toronto, ON', s) for s in ('', 'or', '123')]}")
    longest = max(counts, key=len)
    print(f"  longest archived location: {len(longest):,} chars")
    for name in hostile_cases(1):
        report = []
        # Stops at the first slow or failing size: some grow faster than
        # quadratically, and the next size up would run for minutes.
        for n in (100, 400, 1_000, 5_000, 20_000):
            text = hostile_cases(n)[name]
            started = time.perf_counter()
            try:
                match(text, "Toronto", 50)
                outcome = ""
            except Exception as exc:  # RecursionError is one of the answers sought
                outcome = " " + type(exc).__name__
            took = time.perf_counter() - started
            report.append(f"n={n}:{took:.3f}s{outcome}")
            if took > 1 or outcome:
                break
        print(f"  {name:28} {'  '.join(report)}")


def check_threads(counts, show):
    sample = random.Random(7).sample(sorted(counts), min(4_000, len(counts)))
    settings = (("Toronto", 50), ("Ontario", 25), ("Canada", 25))

    def clear():
        ats_service._read_posting.cache_clear()
        ats_service._read_setting.cache_clear()
        index = ats_service._place_index()
        index._above = None

    def decide(order_seed):
        rows = list(sample)
        random.Random(order_seed).shuffle(rows)
        return {(loc, s): match(loc, s, r) for loc in rows for s, r in settings}

    clear()
    started = time.perf_counter()
    alone = decide(0)
    cold = time.perf_counter() - started
    started = time.perf_counter()
    decide(0)
    warm = time.perf_counter() - started
    clear()
    with ThreadPoolExecutor(32) as pool:
        results = list(pool.map(decide, range(32)))
    differing = sum(1 for result in results if result != alone)
    print(f"  {len(sample):,} locations x {len(settings)} settings: cold {cold:.2f}s, warm {warm:.2f}s "
          f"({1e6 * cold / len(alone):.0f} us per cold decision)")
    print(f"  32 threads from cold caches: {differing} of {len(results)} disagree with one thread")


CHECKS = {
    "hierarchy": check_hierarchy, "radius": check_radius, "stated": check_stated,
    "lists": check_lists, "towns": check_towns, "namesakes": check_namesakes, "settings": check_settings,
    "decoration": check_decoration, "hostile": check_hostile, "threads": check_threads,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help=f"comma-separated: {','.join(CHECKS)}")
    parser.add_argument("--jobs-db", type=Path, default=JOBS_DB)
    parser.add_argument("--show", type=int, default=6, help="examples per finding")
    args = parser.parse_args()
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    counts = distinct_locations(args.jobs_db)
    print(f"{len(counts):,} distinct locations across {sum(counts.values()):,} postings")
    if ats_service._place_index() is None:
        print("geo.db did not load; every decision would come from the text fallback")
        return 1
    for name in args.only.split(",") if args.only else CHECKS:
        started = time.perf_counter()
        print(f"\n== {name}", flush=True)
        CHECKS[name](counts, args.show)
        print(f"  ({time.perf_counter() - started:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
