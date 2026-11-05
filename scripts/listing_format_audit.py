"""Replay archived postings through the Discord listing formatter, per platform.

Every source -- LinkedIn, Indeed and the other JobSpy boards as much as the 18
ATS scrapers -- reaches a channel as one line:

    [Board/Company] Title (City, Province/State, Country)

LinkedIn and Indeed are the reference: their company is a real name and their
location is always the full three-part form. ATS boards hand over a slug for
the company and whatever free text the employer typed for the location, so a
formatter change that reads right on LinkedIn can still print
"[Workday/Generalmotors] ... (Çan, Ontario, Mississauga)". This runs the real
shaping (`job_service.shape_job_item`) and formatting
(`WatcherManager.format_job_watcher_message`) over the newest archived rows of
every platform and reports each header that is not in the reference shape.

Usage:
    python scripts/listing_format_audit.py [--per-platform 400] [--examples 6]
    python scripts/listing_format_audit.py --platform workday --examples 40
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("LISTING_AUDIT_SRC") or str(ROOT / "src"))

JOBS_DB = ROOT / "data" / "jba" / "jobs" / "jobs.db"

HEADER = re.compile(r"^\[(?P<board>[^/\]]+)(?:/(?P<company>[^\]]+))?\] (?P<title>.+)$")


def _location_problem(location: str) -> str | None:
    """Off the reference when the location is not geo.db's naming of a place:
    it names none (shown as the posting wrote it), or reading it again does
    not give back the same text."""
    from services import places
    from services.ats_service import _place_index
    from services.location_norm import normalize_location

    if normalize_location(location) != location:
        return "not geo.db's naming"
    index = _place_index()
    if index is None:
        return "geo.db unavailable"
    if not places.name_posting(index, location):
        return "names no place"
    return None


def _company_problem(company: str, raw_company: str) -> str | None:
    if "." in company and " " not in company:
        return "host name"
    if company.replace(" ", "").isdigit():
        return "number"
    if re.search(r"[0-9a-f]{16,}", company):
        return "hex id"
    raw = raw_company.strip()
    # Only flag slugs that run words together ("generalmotors"). A one-word
    # slug ("hitachi") titlecases to the right name.
    if raw and raw == raw.lower() and " " not in company and len(raw) >= 8 and raw.isalpha():
        return "run-together slug"
    return None


def header_problems(line: str, item: dict, raw_company: str = "") -> list[str]:
    """Everything about one formatted header that is off the reference shape."""
    match = HEADER.match(line)
    location = str(item.get("location") or "")
    if not match:
        return ["not [Board/Company] Title (Location)"]
    problems: list[str] = []
    title = match["title"]
    if location:
        if not title.endswith(f" ({location})"):
            return ["title does not end with its location"]
        title = title[: -len(location) - 3]
    else:
        problems.append("no location")
    if re.search(r"\s[,;:]|\s{2,}|^[-–—,]|[-–—,:;]$", title):
        problems.append("title spacing")
    if location and title.endswith(")") and title[title.rfind("(") + 1:-1].strip() and location.startswith(title[title.rfind("(") + 1:-1].strip()):
        problems.append("location twice")
    loc = _location_problem(location) if location else None
    if loc:
        problems.append(f"location: {loc}")
    company = _company_problem(match["company"], raw_company) if match["company"] else "none"
    if company:
        problems.append(f"company: {company}")
    return problems


def newest_rows(db: Path, per_platform: int, only: str | None) -> dict[str, list[dict]]:
    from services.ats_service import ATS_PLATFORMS

    rows: dict[str, list[dict]] = collections.defaultdict(list)
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        for (data,) in conn.execute("SELECT data FROM jobs ORDER BY scraped_at DESC"):
            try:
                row = json.loads(data)
            except ValueError:
                continue
            platform = row.get("_source_site")
            if platform not in ATS_PLATFORMS or (only and platform != only):
                continue
            if len(rows[platform]) < per_platform:
                rows[platform].append(row)
    finally:
        conn.close()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-platform", type=int, default=400)
    parser.add_argument("--examples", type=int, default=6)
    parser.add_argument("--platform")
    args = parser.parse_args()

    from services import job_service
    from watchers.manager import WatcherManager

    total = bad_total = 0
    for platform, rows in sorted(newest_rows(JOBS_DB, args.per_platform, args.platform).items()):
        reasons: collections.Counter = collections.Counter()
        examples: list[str] = []
        bad = 0
        for row in rows:
            item = job_service.shape_job_item(dict(row), "audit")
            line = WatcherManager.format_job_watcher_message(item).splitlines()[0]
            problems = header_problems(line, item, str(row.get("company") or ""))
            if problems:
                bad += 1
                reasons.update(problems)
                if len(examples) < args.examples:
                    examples.append(f"    {line}\n      <- company={row.get('company')!r} location={row.get('location')!r} :: {'; '.join(problems)}")
        total += len(rows)
        bad_total += bad
        print(f"{platform:16} {len(rows) - bad:4}/{len(rows):<4} clean  " + ", ".join(f"{k} x{v}" for k, v in reasons.most_common(4)))
        for example in examples:
            print(example)
    print(f"\nALL              {total - bad_total}/{total} clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
