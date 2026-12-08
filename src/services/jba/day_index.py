"""A slim, shared index of the jobs.db days the job watchers read.

Every job watcher that asks for ATS sites reads the same archive days
(job_service.archived_ats_rows): about 120k postings for a 24h window,
json-parsed one by one, just to keep the ~1-2k that fit its location. Seven
channels did that separately, each a pure-Python scan of ~7s alone. They hold
the GIL the whole time, so with the ATS fleet busy they competed with each
other and with it; after the 2026-11-12 restart all seven sat 27 minutes on
it.

This keeps, per day, only what those filters look at: (id, key hash, site,
location, date_posted), in insert order. It is built once and then extended
with the rows logged since (ids only grow; rows are never updated). Each
channel filters the index and loads just its own rows by id, so a whole day
is parsed once per process, not once per channel per cycle.

Size: tuples of interned strings, ~120k entries for two days, a few tens of
MB. A full parsed day is ~800MB, which is why rows themselves are not kept.
"""
from __future__ import annotations

import json
import sys
import threading
from datetime import date, timedelta

from services.jba import merge_data

#: (row id, hash of the row's dedup key or None, _source_site, location, date_posted)
Entry = tuple[int, int | None, str, str, str]

#: Days older than this are dropped from memory; jobs.db only holds a week.
KEEP_DAYS = 8


def row_key(row: dict) -> int | None:
    """The identity archived_ats_rows dedupes on, hashed to save memory."""
    key = row.get("job_url") or row.get("_dedup_key") or ""
    return hash(key) if key else None


def _entry(row_id: int, blob: str) -> Entry | None:
    try:
        row = json.loads(blob)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(row, dict):
        return None
    return (
        row_id,
        row_key(row),
        sys.intern(str(row.get("_source_site") or "")),
        sys.intern(str(row.get("location") or "")),
        sys.intern(str(row.get("date_posted") or "").strip()),
    )


class DayIndex:
    """The indexed days, owned behind one lock.

    Keyed by (jobs.db path, day) -> (highest id indexed, entries in id order).
    The path is part of the key because ids are only monotonic within one
    file: a different jobs.db (a test's, a restored copy) restarts them at 1.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._days: dict[tuple[str, str], tuple[int, list[Entry]]] = {}

    def entries(self, day: str, today: date | None = None) -> list[Entry] | None:
        """Index entries for one day, brought up to date first.

        None when jobs.db holds nothing for the day (a zipped or empty day);
        the caller reads that day the old way. The lock is held through the
        refresh on purpose: a second caller waits for the first scan and then
        reuses it, rather than running the same scan beside it.
        """
        slot = (str(merge_data._DB_PATH), day)
        with self._lock:
            last_id, entries = self._days.get(slot, (0, []))
            added: list[Entry] = []
            for row_id, blob in merge_data.iter_db_day_rows_after(day, last_id):
                entry = _entry(row_id, blob)
                last_id = max(last_id, row_id)
                if entry is not None:
                    added.append(entry)
            if added:
                entries = entries + added  # a new list: callers may be iterating the old one
            elif entries and not merge_data.day_in_db(day):
                entries = []  # archived to a zip since it was indexed: the ids are gone
            if not entries:
                self._days.pop(slot, None)
                return None
            self._days[slot] = (last_id, entries)
            self._forget_old_days(slot[0], today)
            return entries

    def _forget_old_days(self, current_path: str, today: date | None) -> None:
        """Drop days past KEEP_DAYS, and every day of any other jobs.db."""
        oldest = ((today or date.today()) - timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
        for slot in [s for s in self._days if s[0] != current_path or s[1] < oldest]:
            del self._days[slot]


_INDEX = DayIndex()


def day_entries(day: str, today: date | None = None) -> list[Entry] | None:
    """The process-wide index's entries for one day; see DayIndex.entries."""
    return _INDEX.entries(day, today)
