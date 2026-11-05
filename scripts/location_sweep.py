"""Replay every archived job location through the channel location gate.

The gate (`ats_service._matches_location`) decides which postings a channel
with a location setting sees. A change to it, or to geo.db, is only visible in
aggregate: one rule that reads "Ontario, CA" right can read "ON, BC" wrong. This
runs the gate over every distinct location in the job archive for a set of
realistic settings and records each decision, so two runs -- old code on the
old geo.db, new code on the new one -- can be compared row by row.

Usage:
    python scripts/location_sweep.py --out new.json [--geo-db staging.db]
    LOCATION_SWEEP_SRC=/old/checkout/src python scripts/location_sweep.py --out old.json
    python scripts/location_sweep.py --diff old.json new.json

--geo-db serves that database's place index in place of data/geo.db's, for a
geo.db that is built but not yet swapped in. LOCATION_SWEEP_SRC points at
another checkout's src, the way RESUME_TRIALS_SRC does for resume_trials.py.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("LOCATION_SWEEP_SRC") or str(ROOT / "src"))

JOBS_DB = ROOT / "data" / "jba" / "jobs" / "jobs.db"

#: Settings channels actually use or would, including the ones this gate was
#: rewritten for: a province with and without its country, a city qualified
#: by a region, and names that several places share.
SETTINGS = (
    "Ontario, Canada", "ON, Canada", "Ontario", "Canada",
    "Toronto, ON", "mississauga", "Hamilton, ON", "Waterloo, Ontario",
    "London, Canada", "Montreal, Quebec", "Quebec, Canada", "Vancouver, BC",
    "St. John's, NL", "Long Beach, New York", "New York, NY", "New York",
    "Washington, DC", "Portland, Maine", "California", "London, UK",
)


def distinct_locations(db: Path) -> collections.Counter:
    """Location string -> number of archived postings carrying it."""
    counts: collections.Counter = collections.Counter()
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        for (data,) in conn.execute("SELECT data FROM jobs"):
            try:
                location = (json.loads(data).get("location") or "").strip()
            except (ValueError, AttributeError):
                continue
            if location:
                counts[location] += 1
    finally:
        conn.close()
    return counts


def _serve_index(geo_db_path: Path) -> None:
    from services import places
    from services.jba import geo_db

    places._shared[geo_db.GEO_DB_PATH.resolve()] = places.load_index(geo_db_path)


def sweep(counts: collections.Counter, settings=SETTINGS) -> dict:
    from services import ats_service

    ats_service._ensure_geo_loaded()
    decisions = {}
    for setting in settings:
        started = time.perf_counter()
        decisions[setting] = [loc for loc in counts if ats_service._matches_location(loc, setting)]
        elapsed = time.perf_counter() - started
        kept = sum(counts[loc] for loc in decisions[setting])
        print(f"  {setting!r:26} keeps {len(decisions[setting]):6,} locations "
              f"({kept:7,} postings)  {elapsed:5.1f}s")
    return decisions


def diff(old_path: Path, new_path: Path, counts: collections.Counter, show: int) -> None:
    old = json.loads(old_path.read_text(encoding="utf-8"))
    new = json.loads(new_path.read_text(encoding="utf-8"))
    for setting in new:
        before, after = set(old.get(setting, ())), set(new[setting])
        gained = sorted(after - before, key=lambda loc: -counts[loc])
        lost = sorted(before - after, key=lambda loc: -counts[loc])
        print(f"\n== {setting}: {len(before):,} -> {len(after):,} locations "
              f"(+{len(gained):,} / -{len(lost):,}; postings "
              f"+{sum(counts[x] for x in gained):,} / -{sum(counts[x] for x in lost):,})")
        for label, rows in (("now kept", gained), ("now dropped", lost)):
            for loc in rows[:show]:
                print(f"   {label:11} {counts[loc]:5}  {loc}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="write the decisions here")
    parser.add_argument("--geo-db", type=Path, help="serve this geo.db's place index")
    parser.add_argument("--jobs-db", type=Path, default=JOBS_DB)
    parser.add_argument("--diff", nargs=2, type=Path, metavar=("OLD", "NEW"))
    parser.add_argument("--show", type=int, default=25, help="rows per list in --diff")
    args = parser.parse_args()

    counts = distinct_locations(args.jobs_db)
    print(f"{len(counts):,} distinct locations across {sum(counts.values()):,} postings")
    if args.diff:
        diff(*args.diff, counts, args.show)
        return 0
    if args.geo_db:
        _serve_index(args.geo_db)
    decisions = sweep(counts)
    if args.out:
        args.out.write_text(json.dumps(decisions, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
