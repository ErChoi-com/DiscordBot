"""HTTP cache validators for ATS board fetches, so an unchanged board costs
nothing to re-read.

The scrape loop runs four times a day and refetches every board it asks in
full. Nothing in the request said "I already have this": no If-None-Match, no
If-Modified-Since, and the shared requests.Session carries no cache adapter.
Measured against the live endpoint, one Greenhouse board answers a conditional
request with an empty body:

    GET /v1/boards/stripe/jobs?content=true              200  4,849,637 bytes
    GET same, with If-None-Match: W/"e4ce9930..."        304          0 bytes

Sampling 40 random slugs from the live Greenhouse fleet, 21 answered, with a
median board of 115 KB and a mean of 887 KB (one outlier at 9.2 MB). Across the
2,695 boards that platform was asked in the cycle of 2026-09-11 that is ~2.3 GB
downloaded per cycle, ~9 GB a day, from Greenhouse alone -- and most of those
boards had not changed since the pass six hours earlier.

Four of the six major JSON boards answer conditional requests. Measured the
same day, each returning 304 with a zero-length body on revalidation:

    greenhouse  ETag                    lever       ETag
    ashby       ETag                    teamtailor  ETag + Last-Modified
    recruitee   no validators           workable    no validators

A platform that sends no validator simply never gets a conditional header, and
costs one dictionary lookup to discover that.

Why not a server-side delta instead: Greenhouse accepts an `updated_after`
query parameter and ignores it. Measured with and without it on the same board,
the response was byte-identical -- 626 jobs, 4,849,637 bytes both times. So
revalidation is the only saving actually on offer.

WHAT A 304 IS TAKEN TO MEAN
---------------------------
That the board's body is byte-identical to the one this process last parsed.
The postings are therefore the same ones already handed to merge_data.log_jobs,
which either wrote them or rejected them (as stale, undated, or already
archived). Re-fetching them would produce no new rows, so the scrape skips the
board and returns no rows for it.

That reasoning holds only if the previous fetch's rows actually reached the
archive. If a validator were stored for a fetch whose rows were then lost --
log_jobs raising, the cycle being cancelled mid-flight -- the next cycle would
skip the board and those postings would be unreachable until the board next
changed, which on a slow board is months. So storing is two-phase:

    reset(platform)      at the start of the fan-out
    record(...)          per 200, into memory only
    commit(platform)     by the caller, AFTER the rows are safely logged

A caller that never commits caches nothing, which is the desired behaviour for
the ad-hoc and validation paths: they scrape without logging, so their fetches
must not suppress a later scrape that would have logged.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "ats_etags.db"

# Module-level rather than an env var, matching ATS_ARCHIVE_DEDUP_ENABLED next
# door: the tests that need the cache out of the way set it directly, and there
# is one spelling of "off" rather than two.
ENABLED: bool = True

# How long a stored validator may be used before the board is read in full
# again regardless of what the server would say.
#
# Not a correctness requirement -- a 304 means the body is identical, so a full
# re-read discovers nothing the cache did not already have. It is a bound on
# the blast radius of being WRONG: a bug here, or a write that was lost in a
# way the two-phase commit did not catch, would otherwise hide a board for as
# long as it sat unchanged. Three days is twelve cycles of skipping followed by
# one full read, which costs ~8% of the saving and guarantees no board goes
# unread for longer than that.
TTL_S: float = 3 * 86_400.0

# Validators for boards nobody has asked about in this long are deleted on the
# next commit. The fleet is ~135k slugs and rotation means a given board may go
# a week between asks, so this is deliberately far longer than TTL_S: it exists
# to stop the table growing without bound as harvested slugs die, not to expire
# anything still in use.
PRUNE_AGE_S: float = 30 * 86_400.0

_SCHEMA_VERSION = 1

_lock = threading.Lock()
# platform -> {url: (etag, last_modified, stored_at)}. Read by every fetch
# thread in a fan-out and written only by reset(), which runs before the pool
# starts, so reads need no lock.
_snapshot: dict[str, dict[str, tuple[str, str, float]]] = {}
# platform -> {url: (slug, etag, last_modified)} offered by a 200, but not yet
# known to belong to a board whose rows survived the fan-out. Written from every
# fetch thread, so this one needs the lock.
_staged: dict[str, dict[str, tuple[str, str, str]]] = {}
# platform -> the subset of _staged whose rows WERE collected, awaiting commit.
_pending: dict[str, dict[str, tuple[str, str, str]]] = {}
# platform -> boards this fan-out skipped because the server said 304.
_unchanged: dict[str, int] = {}


class _ExternalRuns:
    """Commits for fan-outs run outside this process (the Go fleet, which
    keeps its own validator store). Same two-phase rule as the buffers above:
    commit() calls one only after the rows are logged, and reset() drops it
    uncalled. Callers hold _lock."""

    def __init__(self) -> None:
        self._by_platform: dict[str, Callable[[], int]] = {}

    def adopt(self, platform: str, committer: Callable[[], int]) -> None:
        self._by_platform[platform] = committer

    def take(self, platform: str) -> Callable[[], int] | None:
        return self._by_platform.pop(platform, None)

    def clear(self) -> None:
        self._by_platform.clear()


_external = _ExternalRuns()


def adopt_external(platform: str, unchanged: int, committer: Callable[[], int]) -> None:
    """Record a fan-out whose validators live elsewhere, for commit() to finish."""
    with _lock:
        _unchanged[platform] = int(unchanged)
        _external.adopt(platform, committer)


def _connect() -> sqlite3.Connection | None:
    """Open the store, creating it if needed. None when it cannot be opened.

    Failing soft is deliberate and is the whole safety posture of this module:
    with no store every board is fetched in full, which is exactly what the
    scrape did before this existed. A cache that cannot be read must never be
    the reason a scrape stops.

    OSError as well as sqlite3.Error, because the first thing this does is
    create a directory: a read-only or missing parent raises OSError long
    before SQLite is involved, and catching only the database's own errors
    left the "must never stop a scrape" promise unkept for the most likely
    way the store becomes unavailable.
    """
    try:
        _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(_DB_PATH), timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS board_etags (
                platform  TEXT NOT NULL,
                slug      TEXT NOT NULL,
                url       TEXT NOT NULL,
                etag      TEXT NOT NULL DEFAULT '',
                last_mod  TEXT NOT NULL DEFAULT '',
                stored_at REAL NOT NULL,
                PRIMARY KEY (platform, url)
            );
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """
        )
        row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(_SCHEMA_VERSION),),
            )
            conn.commit()
        elif row[0] != str(_SCHEMA_VERSION):
            # A validator stored under a different layout cannot be trusted to
            # mean what this version thinks it means, and the cost of being
            # wrong is a silently skipped board. Dropping is cheap: one full
            # cycle repopulates it.
            conn.execute("DELETE FROM board_etags")
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(_SCHEMA_VERSION),),
            )
            conn.commit()
        return conn
    except (sqlite3.Error, OSError):
        return None


def reset(platform: str) -> None:
    """Begin a fan-out: load this platform's validators and clear its buffers.

    Loading the whole platform once, rather than querying per board, is the
    same reasoning as the nested-pool note in ats_service: a fan-out opens up
    to fifty threads against one platform and five platforms run at once, so a
    per-fetch SQLite read would put a lock in front of every board fetch. The
    largest fleet asked in a cycle is a few thousand rows, which is under a
    megabyte resident and is dropped again by the next reset.
    """
    with _lock:
        _staged.pop(platform, None)
        _pending.pop(platform, None)
        _unchanged.pop(platform, None)
        _snapshot.pop(platform, None)
        _external.take(platform)
    if not ENABLED:
        return
    conn = _connect()
    if conn is None:
        return
    loaded: dict[str, tuple[str, str, float]] = {}
    try:
        for url, etag, last_mod, stored_at in conn.execute(
            "SELECT url, etag, last_mod, stored_at FROM board_etags WHERE platform = ?",
            (platform,),
        ):
            loaded[str(url)] = (str(etag or ""), str(last_mod or ""), float(stored_at or 0.0))
    except (sqlite3.Error, OSError):
        loaded = {}
    finally:
        conn.close()
    with _lock:
        _snapshot[platform] = loaded


def conditional_headers(platform: str, url: str, now: float | None = None) -> dict[str, str]:
    """The If-None-Match / If-Modified-Since headers for *url*, if any.

    Empty when the cache is off, when the board has never been read, when the
    server sent no validator last time, or when the stored one is past TTL_S.
    """
    if not ENABLED:
        return {}
    entry = _snapshot.get(platform, {}).get(url)
    if entry is None:
        return {}
    etag, last_mod, stored_at = entry
    if (now if now is not None else time.time()) - stored_at > TTL_S:
        return {}
    headers: dict[str, str] = {}
    if etag:
        headers["If-None-Match"] = etag
    if last_mod:
        headers["If-Modified-Since"] = last_mod
    return headers


def record(platform: str, slug: str, url: str, headers: Any) -> None:
    """Buffer the validators from a 200 response. Written only by commit().

    A response carrying neither validator is recorded as an empty pair, which
    overwrites any previous one: a server that has stopped sending an ETag must
    not leave the old one behind to be replayed against a body it no longer
    describes.

    *headers* is whatever the HTTP seam produced, not necessarily a mapping:
    ats_service._http_get is the one seam the scraper tests stub, and their
    stand-in responses are minimal by design. Anything without a usable .get is
    read as "no validators offered" rather than allowed to fail a scrape.
    """
    if not ENABLED:
        return
    try:
        etag = str(headers.get("ETag") or "").strip()
        last_mod = str(headers.get("Last-Modified") or "").strip()
    except Exception:
        return
    with _lock:
        _staged.setdefault(platform, {})[url] = (slug, etag, last_mod)


def promote(platform: str, reached: Any) -> int:
    """Move the validators for *reached* boards from staging to pending.

    The second half of the two-phase rule, and the one a first cut gets wrong.
    A 200 is not proof that the board's rows will be used: the fan-out keeps
    whatever finished inside its budget and abandons the rest, which on the
    live bot was 1,671 of 8,323 boards on bamboohr in a single cycle. A fetch
    that returns just after that deadline has already offered its validator,
    while its rows are dropped and never reach the archive.

    Caching that validator would make the next cycle answer 304 and skip the
    board -- postings unreachable until the board next changed, which on a
    board that holds listings open for months is months. So only the slugs
    whose results were actually collected are promoted, and whatever is left in
    staging is discarded by the next reset.

    *reached* is any iterable of slugs, typically the keys of the collected
    {slug: rows} map.
    """
    if not ENABLED:
        return 0
    try:
        keep = {str(slug) for slug in reached}
    except TypeError:
        return 0
    with _lock:
        staged = _staged.pop(platform, None) or {}
        promoted = {
            url: entry for url, entry in staged.items() if entry[0] in keep
        }
        if promoted:
            _pending.setdefault(platform, {}).update(promoted)
    return len(promoted)


def note_unchanged(platform: str) -> None:
    """Count a board this fan-out skipped on a 304."""
    with _lock:
        _unchanged[platform] = _unchanged.get(platform, 0) + 1


def unchanged_count(platform: str) -> int:
    return _unchanged.get(platform, 0)


def commit(platform: str) -> int:
    """Persist this platform's buffered validators. Returns rows written.

    Called only once the scrape's rows are safely in the archive -- see the
    module docstring for why a fetch must not cache ahead of its own write.
    """
    with _lock:
        pending = _pending.pop(platform, None) or {}
        external = _external.take(platform)
    if external is not None:
        return external() if ENABLED else 0
    if not ENABLED or not pending:
        return 0
    conn = _connect()
    if conn is None:
        return 0
    now = time.time()
    try:
        conn.executemany(
            "INSERT INTO board_etags (platform, slug, url, etag, last_mod, stored_at) "
            "VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(platform, url) DO UPDATE SET "
            "slug=excluded.slug, etag=excluded.etag, "
            "last_mod=excluded.last_mod, stored_at=excluded.stored_at",
            [
                (platform, slug, url, etag, last_mod, now)
                for url, (slug, etag, last_mod) in pending.items()
            ],
        )
        conn.execute(
            "DELETE FROM board_etags WHERE platform = ? AND stored_at < ?",
            (platform, now - PRUNE_AGE_S),
        )
        conn.commit()
        return len(pending)
    except (sqlite3.Error, OSError):
        return 0
    finally:
        conn.close()


def forget(platform: str, url: str) -> None:
    """Drop a validator from the live snapshot and the pending buffer.

    For the caller that discovers a cached board is unusable after all -- a
    parse that fails on the body a 200 returned, say. The next fetch then asks
    unconditionally rather than replaying a validator for a body this process
    could not read.
    """
    with _lock:
        _snapshot.get(platform, {}).pop(url, None)
        _staged.get(platform, {}).pop(url, None)
        _pending.get(platform, {}).pop(url, None)


def clear_all() -> None:
    """Drop every in-memory buffer. For tests and for a clean process start."""
    with _lock:
        _snapshot.clear()
        _staged.clear()
        _pending.clear()
        _unchanged.clear()
        _external.clear()
