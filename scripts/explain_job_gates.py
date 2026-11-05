"""Explain why a channel did or did not get an archived posting.

Nothing logs which gate dropped a posting or what it scored, so "why didn't
channel X get job Y" had to be worked out by hand. This runs archived rows
through a channel's gates in the order the live watcher applies them, with
the same functions, and prints each verdict:

  scrape stage (job_service._scrape_filtered_rows_uncached, ATS rows only)
    platform requested, archive day window, title keywords, location,
    posting age, region
  watcher stage (watchers.manager._run_job_watcher)
    role filter, exclusion terms, already-sent link, semantic threshold,
    title already sent (the send-time FIFO dedup)

The semantic verdict is what THIS interpreter's model says. The live bot
skips the gate entirely when its own interpreter cannot load the model
(semantic_plugin_available), so check that before trusting a FAIL there.

Rows from job boards (LinkedIn, Indeed, ...) never pass the scrape-stage
gates: the board's own search decides what comes back, so only the watcher
stage is checked for them.

    .venv/Scripts/python.exe scripts/explain_job_gates.py birdseye --channel 1482891850439458857
    py -3 scripts/explain_job_gates.py "hardware (pcba)" --enabled --days 3

Read-only: the state file and the archive are only read. The age gate runs
against the current time, as the watcher's does, so a row that passed when
it was new can fail it now; the posting date is printed alongside.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from services import ats_service, job_service  # noqa: E402
from services.jba.merge_data import load_daily_log  # noqa: E402
from services.semantic.thresholds import DEFAULT_SEMANTIC_THRESHOLD  # noqa: E402
from state.store import RuntimeStore  # noqa: E402

STATE = ROOT / ".bot_state.json"


def _float_or(value: Any, fallback: float) -> float:
    # Mirrors watchers.manager._safe_float without importing discord.
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _requested_ats(settings: dict[str, Any]) -> set[str]:
    """The ATS platforms the channel's scrape reads, as scrape_job_postings resolves them."""
    site_names = settings["sites"]
    if site_names:
        sites = job_service.normalize_requested_sites(site_names, None)
    else:
        sites = job_service.all_supported_job_sites(None)
    if not site_names or any(str(s).strip().lower() == "all" for s in site_names):
        from services.jba import geo_priority

        sites = job_service.sites_serving(sites, geo_priority.country_of(settings["location"]))
    return {s for s in sites if s in ats_service.ATS_PLATFORMS}


def find_rows(needle: str, days: int) -> list[tuple[str, dict[str, Any]]]:
    needle = needle.lower()
    found: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    today = date.today()
    for delta in range(days):
        day = (today - timedelta(days=delta)).isoformat()
        for row in load_daily_log(day):
            # The archive holds two row shapes: raw scrape rows (job_url,
            # _source_site) and the watcher's sent items (link, sites).
            if not row.get("job_url") and row.get("link"):
                row = {**row, "job_url": row["link"]}
            if not row.get("_source_site") and row.get("sites"):
                row = {**row, "_source_site": str(row["sites"][0])}
            hay = " ".join(str(row.get(k) or "") for k in ("title", "company", "job_url", "location")).lower()
            key = str(row.get("job_url") or row.get("_dedup_key") or "")
            if needle in hay and key not in seen:
                seen.add(key)
                found.append((day, row))
    return found


def explain(channel_id: int, settings: dict[str, Any], seen_links: set[str], day: str, row: dict[str, Any]) -> list[tuple[str, bool, str]]:
    steps: list[tuple[str, bool, str]] = []
    title = str(row.get("title") or "")
    source = str(row.get("_source_site") or "")
    is_ats = source in ats_service.ATS_PLATFORMS
    hours_old = int(settings.get("hours_old") or 72)

    if is_ats:
        requested = _requested_ats(settings)
        steps.append(("platform requested", source in requested, f"{source} of {len(requested)} ATS platforms"))
        span = max(2, -(-hours_old // 24) + 1)
        age_days = (date.today() - date.fromisoformat(day)).days
        steps.append(("archive day window", age_days < span, f"logged {day}, channel reads {span} days"))
        steps.append(("title keywords", ats_service._matches_keywords(title, settings["keywords"]), repr(settings["keywords"])))
        steps.append(("location", ats_service._matches_location(str(row.get("location") or ""), settings["location"]),
                      f"{row.get('location')!r} vs {settings['location']!r}"))
        steps.append(("posting age (now)", job_service._posting_age_ok(row, hours_old),
                      f"date_posted={row.get('date_posted')!r}, hours_old={hours_old}"))
        region_ok = bool(job_service.filter_rows_by_region([dict(row)], location=str(settings.get("location") or "")))
        steps.append(("region", region_ok, f"location={settings.get('location')!r}"))
    else:
        steps.append(("board search", True, f"{source or 'unknown'}: the board's search decides; scrape gates not modelled"))

    item = job_service.shape_job_item(row, f"channel:{channel_id}")
    role_filters = list(settings.get("role_filters", []))
    steps.append(("role filter", job_service.matches_role_filters(str(item.get("title", "")), role_filters), repr(role_filters)))
    terms = list(settings.get("exclusion_terms", []))
    steps.append(("exclusion terms", not job_service.matches_exclusion_terms(item, terms), repr(terms)))
    link = job_service.canonicalize_job_link(str(item.get("link") or "")) or str(item.get("link") or "")
    steps.append(("not already sent", link not in seen_links, link))

    sem_th = _float_or(settings.get("semantic_threshold"), DEFAULT_SEMANTIC_THRESHOLD)
    ats_th = _float_or(settings.get("ats_semantic_threshold"), sem_th)
    bar = ats_th if set(ats_service.ATS_PLATFORMS).intersection(item.get("sites") or []) else sem_th
    # The same test _semantic_candidate_texts makes: a description wins outright.
    description = job_service.normalize_description_text(
        item.get("description") or item.get("snippet") or item.get("summary") or item.get("job_description")
    )
    judged_on = f"description, {len(description)} chars" if description else "title chunks, no description"
    job_service.semantic_filter_items([item], str(settings.get("keywords") or ""), str(settings.get("location") or ""),
                                      role_filters, threshold=0.0)
    score = item.get("semantic_score")
    if score is None:
        steps.append(("semantic threshold", True, "model unavailable or nothing to judge: the watcher lets it through"))
    else:
        steps.append(("semantic threshold", score >= bar, f"score {score:.4f} vs bar {bar:.3f} (judged on {judged_on})"))

    # send_watcher_message's FIFO check: the "[Platform/Company] Title
    # (Location)" line within the job window, plus -- Repeats: Blocked only --
    # the "[Company] Title (Location)" line within the cross-platform window.
    from watchers.manager import WatcherManager

    message = WatcherManager.format_job_watcher_message(item)
    dedup_key, cross_key = WatcherManager.job_dedup_keys(
        item, message, allow_repeats=job_service.repeats_allowed(settings)
    )
    listing_file = ROOT / f".message_listing_{channel_id}_job.json"
    duplicate = job_service.is_job_message_duplicate(dedup_key, cross_key, listing_file)
    detail = repr(job_service.dedup_line_from_message(dedup_key))
    if cross_key:
        detail += f" / cross-platform {job_service.dedup_line_from_message(cross_key)!r}"
    steps.append(("line not sent before", not duplicate, detail))
    return steps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("match", help="case-insensitive substring of title, company, location or URL")
    parser.add_argument("--channel", type=int, action="append", default=[], help="channel id (repeatable)")
    parser.add_argument("--enabled", action="store_true", help="every enabled job channel")
    parser.add_argument("--days", type=int, default=3, help="archive days to search (default 3)")
    args = parser.parse_args()

    # As app.py does at startup: settings.toml moves semantic knobs such as
    # the match target and the description cap.
    from config import load_config

    job_service.configure_job_service(load_config())
    store = RuntimeStore(STATE)
    store.load()
    channels = list(args.channel)
    if args.enabled:
        channels += [cid for cid in store.channel_job_settings if store.get_job_settings(cid)["enabled"] and cid not in channels]
    if not channels:
        parser.error("name a --channel or pass --enabled")

    rows = find_rows(args.match, args.days)
    if not rows:
        print(f"No archived row matches {args.match!r} in the last {args.days} days.")
        return 1

    for day, row in rows:
        print(f"\n=== [{row.get('_source_site')}] {row.get('company')} | {row.get('title')} | {row.get('location')}")
        print(f"    {row.get('job_url')}  (logged {day}, posted {row.get('date_posted')!r})")
        for cid in channels:
            settings = store.get_job_settings(cid)
            steps = explain(cid, settings, store.channel_job_seen.get(cid, set()), day, row)
            first_fail = next((name for name, ok, _ in steps if not ok), None)
            print(f"  -- channel {cid}: {'DROPPED at ' + first_fail if first_fail else 'passes every gate'}")
            for name, ok, detail in steps:
                print(f"     {'ok  ' if ok else 'FAIL'} {name:<20} {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
