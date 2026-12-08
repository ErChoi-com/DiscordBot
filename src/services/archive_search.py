"""The job watcher's filter chain, run over archived rows instead of a fresh scrape.

Nothing here judges a posting itself: every verdict is a job_service or
ats_service call the bot already makes, in the watcher's order, so a search
of the archive and what a channel would post cannot drift apart. The one
addition is the word match in front, the per-platform scrapers' own
(ats_service._matches_keywords), and only for a query someone typed -- the
watcher judges a channel's field by the model alone, but a week holds 127k
rows and the model can score a few hundred in a call.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qsl, urlparse

from services import job_service
from services.ats_service import _matches_keywords
from services.jba import merge_data

#: Rows past the cheap filters held at once; the newest win. Each one carries
#: its description, and a bare "engineer" passes most of a week.
HIT_CAP = 5000
#: Rows the semantic model scores in one search.
SCORED_CAP = 300
_SHAPE_CHUNK = 250


@dataclass
class ArchiveSearch:
    scanned: int = 0
    hits: int = 0
    #: Rows each stage removed, in the order the stages first removed one.
    dropped: Counter[str] = field(default_factory=Counter)
    #: Survivors past SCORED_CAP, never shown to the model.
    unscored: int = 0
    #: Shaped as the watcher shapes them, "id" set, best semantic score first.
    jobs: list[dict[str, Any]] = field(default_factory=list)


def search_rows(
    rows: Iterable[tuple[int, str]],
    settings: dict[str, Any],
    *,
    word_query: str = "",
    company: str = "",
    semantic: bool = True,
) -> ArchiveSearch:
    """`rows` are (id, archived JSON), newest first; `settings` a channel's job
    settings, or just {"keywords", "location"}. `word_query` is the typed
    query the scrapers' word match narrows by ("" skips it)."""
    result = ArchiveSearch()
    hits = _scan(rows, settings, word_query, company, result)
    result.hits = len(hits)
    unique = job_service.dedupe_job_rows(hits)
    result.dropped["duplicate"] += len(hits) - len(unique)
    kept = _shape(unique, settings, result.dropped)
    result.unscored = max(0, len(kept) - SCORED_CAP)
    kept = kept[:SCORED_CAP]
    if semantic:
        before = len(kept)
        kept = job_service.channel_semantic_filter(kept, settings)
        result.dropped["semantic"] += before - len(kept)
        kept.sort(key=lambda item: -float(item.get("semantic_score") or 0.0))
    result.jobs = kept
    return result


def _scan(
    rows: Iterable[tuple[int, str]], settings: dict[str, Any], word_query: str, company: str,
    result: ArchiveSearch,
) -> list[dict[str, Any]]:
    """The raw rows past the word match, the company and channel_prefilter.

    A raw row carries every field the prefilter reads, so it narrows here
    and HIT_CAP counts only rows the search could take."""
    hits: list[dict[str, Any]] = []
    for row_id, data in rows:
        result.scanned += 1
        try:
            record = json.loads(data)
        except (TypeError, ValueError):
            continue
        if not isinstance(record, dict):
            continue
        if not _matches_keywords(str(record.get("title") or ""), word_query, str(record.get("description") or "")):
            result.dropped["words"] += 1
            continue
        if company and not job_service.company_matches(str(record.get("company") or ""), company):
            result.dropped["company"] += 1
            continue
        survivors, stage = job_service.channel_prefilter([record], settings)
        if not survivors:
            result.dropped.update({name: n for name, n in stage.items() if n})
            continue
        record["_db_id"] = row_id
        hits.append(record)
        if len(hits) >= HIT_CAP:
            break
    return hits


@dataclass
class Found:
    """One archived posting a lookup matched."""
    row_id: int | None  # its jobs.db id; None for a day read from a zip
    day: str
    record: dict[str, Any]  # as archived
    shaped: dict[str, Any]  # as job_service.shape_job_item shows it


def archive_dates(conn: sqlite3.Connection, prefix: str = "", week: str = "", zipped: bool = True) -> list[str]:
    """Days the archive holds, newest first (merge_data.list_log_dates): those
    starting with `prefix` ("2026-11", "2026-11-03"), in merge_data's week
    label `week` ("2026-11-w1"), and only the DB's own days unless `zipped`."""
    days = merge_data.list_log_dates(conn) if zipped else [
        str(row[0]) for row in conn.execute("SELECT DISTINCT date_key FROM jobs ORDER BY date_key DESC")]
    week = week.removesuffix(".zip")
    return [d for d in days if d.startswith(prefix) and (not week or merge_data._week_label(d) == week)]


def find_postings(
    conn: sqlite3.Connection, days: Iterable[str], *, query: str = "", company: str = "",
    location: str = "", url: str = "", limit: int = 3,
) -> list[Found]:
    """The first `limit` distinct postings, newest day first, that the bot's
    own tests accept: the scrapers' word match for `query`
    (ats_service._matches_keywords), company_matches, channel_prefilter for the
    level words in `query` ("intern" -> internships) and `location`, and
    canonicalize_job_link equality for `url`. Duplicates are dropped as
    dedupe_job_rows drops them. Days come from merge_data.iter_day_rows."""
    settings = {"keywords": query, "location": location}
    want_link = job_service.canonicalize_job_link(url) if url else ""
    found: list[Found] = []
    unique: list[dict[str, Any]] = []
    for day in days:
        for row_id, record in merge_data.iter_day_rows(day, conn):
            if want_link and job_service.canonicalize_job_link(_raw_link(record)) != want_link:
                continue
            if not _matches_keywords(str(record.get("title") or ""), query, str(record.get("description") or "")):
                continue
            if company and not job_service.company_matches(str(record.get("company") or ""), company):
                continue
            if not job_service.channel_prefilter([record], settings)[0]:
                continue
            record["_found"] = len(found)
            found.append(Found(row_id, day, record, shape_row(record)))
            unique = job_service.dedupe_job_rows([f.record for f in found])
            if len(unique) >= limit:
                return [found[int(row["_found"])] for row in unique[:limit]]
    return [found[int(row["_found"])] for row in unique]


def find_by_link(conn: sqlite3.Connection, url: str) -> Found | None:
    """The newest jobs.db row whose link canonicalize_job_link makes the same
    as `url`'s. SQL only narrows (the link's longest path segment or query
    value must appear in the row); the equality decides."""
    want = job_service.canonicalize_job_link(url)
    if not want:
        return None
    parsed = urlparse(want)
    pieces = [*parsed.path.split("/"), *(v for _, v in parse_qsl(parsed.query)), parsed.netloc]
    needle = max(pieces, key=len)
    cursor = conn.execute(
        "SELECT id, date_key, data FROM jobs WHERE data LIKE ? ORDER BY id DESC", (f"%{needle}%",))
    try:
        for row_id, day, blob in cursor:
            try:
                record = json.loads(blob)
            except (TypeError, ValueError):
                continue
            if isinstance(record, dict) and job_service.canonicalize_job_link(_raw_link(record)) == want:
                return Found(row_id, str(day), record, shape_row(record))
    finally:
        cursor.close()
    return None


def _raw_link(record: dict[str, Any]) -> str:
    """The posting URL in either archived row shape: shaped items carry
    "link", raw scraper rows the fields shape_job_item reads it from."""
    return str(record.get("link") or record.get("job_url") or record.get("url") or record.get("job_url_direct") or "")


def shape_row(record: dict[str, Any]) -> dict[str, Any]:
    # A few archive rows are items the watcher already shaped and sent.
    if record.get("type") == "job" and record.get("link"):
        return dict(record)
    return job_service.shape_job_item(record, "archive_search")


def _shape(rows: list[dict[str, Any]], settings: dict[str, Any], dropped: Counter[str]) -> list[dict[str, Any]]:
    """Rows shaped as the scraper shapes them and put through channel_prefilter
    again (the watcher's exact input), in chunks until SCORED_CAP survive:
    shaping 5000 rows is seconds spent on rows the model never sees."""
    kept: list[dict[str, Any]] = []
    for start in range(0, len(rows), _SHAPE_CHUNK):
        chunk = []
        for record in rows[start:start + _SHAPE_CHUNK]:
            shaped = shape_row(record)
            shaped["id"], shaped["company"] = record["_db_id"], str(record.get("company") or "")
            shaped.pop("semantic_score", None)  # a sent row's old score is not this search's
            chunk.append(shaped)
        survivors, stage = job_service.channel_prefilter(chunk, settings)
        dropped.update({name: n for name, n in stage.items() if n})
        kept.extend(survivors)
        if len(kept) > SCORED_CAP:
            break
    return kept
