"""Does every scraper still return jobs? One check per platform, through the
bot's own scraping code, against boards known to have openings.

    python scripts/platform_canary.py                   # every ATS platform and job board
    python scripts/platform_canary.py --platform lever  # one (repeatable)
    python scripts/platform_canary.py --only ats        # or --only boards
    python scripts/platform_canary.py --list            # the names, as JSON (CI's matrix)
    python scripts/platform_canary.py --refresh         # re-pick the ATS boards (bot host only)

A scraper that returns [] looks exactly like a board with no openings, so each
ATS platform is asked about a few canary boards (data/platform_canaries.json)
that had openings when they were picked. The platform passes when any one of
them returns a posting with a title and a link: one company emptying its board
is not the platform breaking. When most canaries come back empty the run says
so, and --refresh picks new ones from the bot's confirmed-live boards
(data/ats_checked, data/ats_companies; both gitignored, so only on the host).

Job boards are searched through the same code the watcher runs: JobSpy in its
own interpreter (scripts/sync_jobspy.py sets it up), ZipRecruiter through the
bot's own page scraper. Each board is asked in a country it serves.

It writes no bot state: dead-slug marks, alive marks, their flush and the
ETag validators are all replaced with no-ops before the first request, and it
refuses to run if one cannot be. Exit 1 when any platform fails.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

CANARIES = REPO_ROOT / "data" / "platform_canaries.json"
LINK_KEYS = ("job_url", "url", "link", "apply_url", "absolute_url", "job_url_direct")
#: Canary boards kept per ATS platform, and how many candidates --refresh may try for them.
KEEP, TRIES = 4, 30
#: Rows asked of each canary; a pass needs one.
ROWS = 5

#: (search, location, country for Indeed/Glassdoor) each board is asked: somewhere it lists.
BOARD_SEARCHES: dict[str, tuple[str, str, str]] = {
    "linkedin": ("software engineer", "New York, NY", "USA"),
    "indeed": ("software engineer", "New York, NY", "USA"),
    "glassdoor": ("software engineer", "New York, NY", "USA"),
    "google": ("software engineer", "New York, NY", "USA"),
    "zip_recruiter": ("software engineer", "New York, NY", "USA"),
    "seek": ("software engineer", "Sydney NSW", "Australia"),
    "hellowork": ("developpeur", "Paris", "France"),
    "naukri": ("software engineer", "Bangalore", "India"),
    "bdjobs": ("software", "Dhaka", "Bangladesh"),
    "bayt": ("software engineer", "Dubai", "UAE"),
}


@dataclass
class Outcome:
    platform: str
    ok: bool
    detail: str
    answered: int = 0
    asked: int = 0


def _usable(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows a channel could post: a title and a link."""
    return [r for r in rows if str(r.get("title") or "").strip()
            and any(str(r.get(k) or "").startswith("http") for k in LINK_KEYS)]


# -- ATS platforms -----------------------------------------------------------

def neutralise(ats_service: Any) -> None:
    """Make the scrape path write nothing: no dead or alive marks, no ETags.
    Without the ETag patch a stored validator turns a canary into a 304 and an
    empty answer; without the mark patches a bad run would condemn boards."""
    from monitor_ats_scrapability import neutralise_state_writes
    from services import ats_etags

    missing = {"_mark_dead", "_mark_alive", "flush_dead_slugs"} - set(neutralise_state_writes(ats_service))
    if missing:
        raise SystemExit(f"refusing to run: could not neutralise {sorted(missing)}")
    ats_etags.conditional_headers = lambda *_a, **_k: {}
    ats_etags.record = lambda *_a, **_k: None
    ats_etags.forget = lambda *_a, **_k: None
    # The scrapers drop postings the archive already holds. On the bot host that
    # is nearly every posting on a board (UKG answered 49 fresh postings and
    # kept 0), and on a runner there is no archive: the question here is whether
    # the scraper reads the board, so it sees every posting either way.
    if not hasattr(ats_service, "_fresh_only"):
        raise SystemExit("refusing to run: ats_service._fresh_only is gone; update neutralise()")
    ats_service._fresh_only = lambda _platform, _slug, items, *_a, **_k: list(items)


def _ats():  # type: ignore[no-untyped-def]
    from services import ats_service
    neutralise(ats_service)
    return ats_service


def scrape_board(ats_service: Any, platform: str, slug: str) -> tuple[list[dict[str, Any]], str]:
    """One board through the platform's own scraper, as the fan-out calls it."""
    try:
        return _usable(ats_service._SCRAPERS[platform](slug, "", "", ROWS)), ""
    except Exception as exc:  # noqa: BLE001 -- a raising scraper is a result
        return [], f"{type(exc).__name__}: {exc}"[:120]


def check_ats(ats_service: Any, platform: str, slugs: list[str]) -> Outcome:
    if platform not in ats_service._SCRAPERS:
        return Outcome(platform, False, "the bot has no scraper registered for it")
    if not slugs:
        return Outcome(platform, False, f"no canary boards in {CANARIES.name}; run --refresh on the bot host")
    ats_service.reset_refusal_breaker(platform)
    answered, errors, rows_seen = 0, [], 0
    for slug in slugs:
        rows, err = scrape_board(ats_service, platform, slug)
        if rows:
            answered += 1
            rows_seen += len(rows)
        elif err:
            errors.append(err)
    if not answered:
        why = errors[0] if errors else "every canary returned nothing"
        return Outcome(platform, False, why, 0, len(slugs))
    detail = f"{rows_seen} postings from {answered}/{len(slugs)} boards"
    if answered * 2 < len(slugs):
        detail += "; most canaries are empty, run --refresh"
    return Outcome(platform, True, detail, answered, len(slugs))


def _candidates(ats_service: Any, platform: str) -> list[str]:
    """Boards worth trying: confirmed live minus dead-marked, else the whole list minus dead."""
    from monitor_ats_scrapability import CHECKED_DIR, DEAD_DIR, _slugs_in

    dead = _slugs_in(DEAD_DIR / f"{platform}.json")
    live = sorted(_slugs_in(CHECKED_DIR / f"{platform}.json") - dead)
    if not live:
        live = sorted(set(ats_service.load_company_lists().get(platform, [])) - dead)
    random.Random(platform).shuffle(live)
    return live


def refresh_platform(ats_service: Any, platform: str) -> list[str]:
    ats_service.reset_refusal_breaker(platform)
    kept: list[str] = []
    for slug in _candidates(ats_service, platform)[:TRIES]:
        rows, _ = scrape_board(ats_service, platform, slug)
        if len(rows) >= 2:
            kept.append(slug)
        if len(kept) == KEEP:
            break
    return kept


# -- job boards --------------------------------------------------------------

def check_board(site: str) -> Outcome:
    from services import job_service

    search, location, country = BOARD_SEARCHES[site]
    if site == "zip_recruiter":
        rows = _usable(job_service.scrape_ziprecruiter_postings(search, location, ROWS, 168, 25))
    else:
        python = job_service.jobspy_python_executable()
        if python is None:
            return Outcome(site, False, "no JobSpy interpreter; run scripts/sync_jobspy.py")
        code = job_service.build_site_scrape_code(site, search, location, ROWS, 168, 25, country,
                                                  f"{search} jobs near {location}", None)
        rows = _usable(job_service.run_site_scrape_subprocess(python, site, code))
    if not rows:
        return Outcome(site, False, f"no postings for {search!r} in {location}")
    return Outcome(site, True, f"{len(rows)} postings for {search!r} in {location}", 1, 1)


# -- running -----------------------------------------------------------------

def load_canaries(path: Path = CANARIES) -> dict[str, list[str]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): [str(s) for s in v] for k, v in (data.get("ats") or {}).items()}


def names(only: str = "") -> dict[str, list[str]]:
    from services.ats_service import ATS_PLATFORMS
    return {"ats": list(ATS_PLATFORMS) if only != "boards" else [],
            "boards": list(BOARD_SEARCHES) if only != "ats" else []}


def run(platforms: list[str], canaries: dict[str, list[str]],
        board: Callable[[str], Outcome] = check_board) -> list[Outcome]:
    ats_names = [p for p in platforms if p not in BOARD_SEARCHES]
    ats_service = _ats() if ats_names else None
    jobs: list[Callable[[], Outcome]] = [
        (lambda p=p: check_ats(ats_service, p, canaries.get(p, []))) for p in ats_names
    ] + [(lambda p=p: board(p)) for p in platforms if p in BOARD_SEARCHES]
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(lambda job: job(), jobs))


def write_summary(outcomes: list[Outcome], path: str) -> None:
    lines = ["## Scrapers", "", "| platform | result | detail |", "|---|---|---|"]
    lines += [f"| {o.platform} | {'pass' if o.ok else '**FAIL**'} | {o.detail} |" for o in outcomes]
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--platform", action="append", default=None, help="one platform or board (repeatable)")
    ap.add_argument("--only", choices=("ats", "boards"), default="")
    ap.add_argument("--list", action="store_true", help="print the platform names as JSON and exit")
    ap.add_argument("--refresh", action="store_true", help="re-pick the ATS canary boards (needs the bot's data)")
    args = ap.parse_args(argv)

    if args.list:
        print(json.dumps(names(args.only)))
        return 0
    if args.refresh:
        ats_service = _ats()
        wanted = args.platform or names("ats")["ats"]
        canaries = load_canaries()
        with ThreadPoolExecutor(max_workers=8) as pool:
            picked = dict(zip(wanted, pool.map(lambda p: refresh_platform(ats_service, p), wanted)))
        for platform, slugs in picked.items():
            print(f"{platform:<16} {len(slugs)} canaries")
            if slugs:
                canaries[platform] = slugs
        CANARIES.write_text(json.dumps({"picked": time.strftime("%Y-%m-%d"), "ats": dict(sorted(canaries.items()))},
                                       indent=2) + "\n", encoding="utf-8")
        return 0 if all(picked.values()) else 1

    every = names(args.only)
    platforms = args.platform or every["ats"] + every["boards"]
    outcomes = run(platforms, load_canaries())
    for o in outcomes:
        print(f"{'ok  ' if o.ok else 'FAIL'}  {o.platform:<16} {o.detail}")
    failed = [o.platform for o in outcomes if not o.ok]
    print(f"{len(outcomes) - len(failed)}/{len(outcomes)} platforms returned postings"
          + (f"; failed: {', '.join(failed)}" if failed else ""))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        write_summary(outcomes, os.environ["GITHUB_STEP_SUMMARY"])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
