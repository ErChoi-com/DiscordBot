"""Which ATS boards answer 404, so the scrape stops asking them.

A slug is marked dead by a 404/410 and cleared by a 200. The marks live in
data/dead_slugs/<platform>.json, one file per platform, and that file has two
writers: this process and the Go fleet (ats_fleet/). So this process never
saves its whole view: it keeps its own changes since the last save
(DeadSlugDeltas) and lays them over the file as it is at save time.

Split out of ats_service, which imports these functions under their old
private names (_is_dead, _mark_dead, ...) for the scrapers.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from datetime import date, timedelta
from pathlib import Path

DEAD_SLUG_TTL_DAYS: int = 90

# How long a dead mark suppresses a slug before it is probed once more. Without
# this, is_dead short-circuits every scrape before any request is made, so a
# board that 404d during a one-hour outage could not prove it was back until the
# 90-day TTL evicted it. A failed re-probe re-dates the mark, so a permanently
# dead board costs one request per company per this many days.
DEAD_SLUG_RECHECK_DAYS: int = 7

# Re-probes are spread over this many extra days by a per-slug offset. Without
# it every slug marked before the window expires on the same day: the ~19,800
# currently-dead companies would all be re-probed in a single cycle, and having
# re-dated together they would re-synchronise and do it again every
# DEAD_SLUG_RECHECK_DAYS forever. The offset is derived from the slug, so it is
# stable across restarts and needs nothing stored.
DEAD_SLUG_RECHECK_SPREAD_DAYS: int = 7

Signature = tuple[int, int, int]


def recheck_days_for(slug: str) -> int:
    """Per-slug re-probe age, spread across the recheck window. See the
    DEAD_SLUG_RECHECK_SPREAD_DAYS comment for why this is not a constant."""
    if DEAD_SLUG_RECHECK_SPREAD_DAYS <= 0:
        return DEAD_SLUG_RECHECK_DAYS
    digest = hashlib.blake2b(slug.encode("utf-8", "replace"), digest_size=4).digest()
    offset = int.from_bytes(digest, "big") % DEAD_SLUG_RECHECK_SPREAD_DAYS
    return DEAD_SLUG_RECHECK_DAYS + offset


def read_dead_file(path: Path) -> dict[str, str] | None:
    """The dead-slug file as {slug: date}; {} when absent, None when unreadable.

    None matters: a file that exists but cannot be read right now (a writer's
    replace in progress, a scanner holding it) must not be saved over as if it
    were empty, which would resurrect every dead slug on the platform.
    """
    today = time.strftime("%Y-%m-%d")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        return None
    if isinstance(data, list):
        return {str(slug): today for slug in data}
    if isinstance(data, dict):
        return {slug: str(val.get("date", today) if isinstance(val, dict) else (val or today))
                for slug, val in data.items()}
    return None


class DeadSlugDeltas:
    """This process's own dead-slug changes since its last save, per platform.

    Saving the whole in-memory map would put back every slug Go cleared since
    this process loaded the file -- a live board skipped for another week or
    two -- so a save re-reads the file and applies only these. Callers hold the
    book's lock.
    """

    def __init__(self) -> None:
        self._marked: dict[str, dict[str, str]] = {}
        self._cleared: dict[str, set[str]] = {}

    def mark(self, platform: str, slug: str, day: str) -> None:
        self._marked.setdefault(platform, {})[slug] = day
        self._cleared.get(platform, set()).discard(slug)

    def clear(self, platform: str, slug: str) -> None:
        self._cleared.setdefault(platform, set()).add(slug)
        self._marked.get(platform, {}).pop(slug, None)

    def take(self, platform: str) -> tuple[dict[str, str], set[str]]:
        return self._marked.pop(platform, {}), self._cleared.pop(platform, set())

    def pending(self, platform: str) -> tuple[dict[str, str], set[str]]:
        """What take() would return, without taking it."""
        return dict(self._marked.get(platform, {})), set(self._cleared.get(platform, set()))

    def reset(self) -> None:
        self._marked.clear()
        self._cleared.clear()


class DeadSlugBook:
    """Every platform's dead marks as this process knows them, and its unsaved changes.

    Each map is read and changed from inside the per-slug thread pools (30-50
    workers per platform), and watchers/manager.py fans all ~6 platforms out
    concurrently, so flush can run while another platform is still marking.
    Without the lock two threads that both cold-load the same platform each
    parse the file and the second assignment discards the first one's marks,
    and the dirty-set clear at the end of a flush can drop a platform marked
    while the save loop was running. Reentrant because mark_dead/mark_alive
    load, and flush saves.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.slugs: dict[str, set[str]] = {}          # platform -> dead slugs (fast lookup)
        self.dates: dict[str, dict[str, str]] = {}    # platform -> {slug: iso date marked}
        self.sigs: dict[str, Signature | None] = {}   # platform -> the file as last read or written
        self.dirty: set[str] = set()
        self.deltas = DeadSlugDeltas()
        self.lock = threading.RLock()

    def _path(self, platform: str) -> Path:
        return self.folder / f"{platform}.json"

    def _sig(self, platform: str) -> Signature | None:
        """The platform's file as (mtime, size, file id); None when absent.
        Both writers replace the file through a rename, so the id changes with
        every save."""
        try:
            st = self._path(platform).stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size, st.st_ino)

    def load(self, platform: str) -> set[str]:
        with self.lock:
            return self._load_locked(platform)

    def _load_locked(self, platform: str) -> set[str]:
        if platform in self.slugs:
            return self.slugs[platform]
        # Stamped before the read, so a write that lands during it shows as a
        # change next time rather than being taken as already seen.
        self.sigs[platform] = self._sig(platform)
        # Unreadable reads as empty here, which only costs probes; the save
        # re-reads the file itself, so it cannot write that empty view back.
        dates = read_dead_file(self._path(platform)) or {}
        self.dates[platform] = dates
        self.slugs[platform] = set(dates)
        return self.slugs[platform]

    def _refresh_locked(self, platform: str) -> bool:
        """Re-read a loaded platform's file if another writer changed it.

        The file as it is now, with this process's unsaved changes laid over it.
        Updated in place: callers hold the set. True when it re-read.
        """
        if platform not in self.slugs:
            return False
        sig = self._sig(platform)
        if sig == self.sigs.get(platform):
            return False
        current = read_dead_file(self._path(platform))
        if current is None:
            return False  # mid-replace or held open: try again on the next success
        self.sigs[platform] = sig
        marked, cleared = self.deltas.pending(platform)
        for slug in cleared:
            current.pop(slug, None)
        current.update(marked)
        dates = self.dates.setdefault(platform, {})
        dates.clear()
        dates.update(current)
        lookup = self.slugs[platform]
        lookup.clear()
        lookup.update(current)
        return True

    def _save(self, platform: str) -> None:
        """Merge this process's changes into the platform's file, atomically.

        Read-merge-write (see DeadSlugDeltas): the file as it is now, minus the
        slugs cleared here, plus the slugs marked here, minus marks past the
        TTL. An unreadable file is left alone and the changes wait for the
        next save.

        write_text truncates in place, so an interrupted or overlapping write
        left a half-written file that the next load would discard wholesale --
        silently resurrecting every dead slug on that platform. tmp +
        os.replace makes a reader see either the old file or the new one.
        """
        target = self._path(platform)
        current = read_dead_file(target)
        if current is None:
            print(f"[ats] {platform}: dead slugs not saved, file unreadable; kept for the next flush")
            self.dirty.add(platform)
            return
        marked, cleared = self.deltas.take(platform)
        for slug in cleared:
            current.pop(slug, None)
        current.update(marked)
        cutoff = (date.today() - timedelta(days=DEAD_SLUG_TTL_DAYS)).isoformat()
        dates = {slug: day for slug, day in current.items() if day >= cutoff}
        self.dates[platform] = dates
        self.slugs[platform] = set(dates)
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(f".json.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(dates, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, target)
            self.sigs[platform] = self._sig(platform)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def _purge_expired(self, platform: str) -> int:
        """Remove marks older than DEAD_SLUG_TTL_DAYS. Returns how many."""
        cutoff = (date.today() - timedelta(days=DEAD_SLUG_TTL_DAYS)).isoformat()
        dates = self.dates.get(platform)
        if not dates:
            return 0
        expired = [slug for slug, marked in dates.items() if marked < cutoff]
        # flush drives this from the date map, which can name a platform whose
        # fast-lookup set was never populated. Indexing it directly would raise
        # there and abort the whole flush, losing the saves queued behind it.
        lookup = self.slugs.setdefault(platform, set())
        for slug in expired:
            del dates[slug]
            lookup.discard(slug)
        if expired:
            self.dirty.add(platform)
        return len(expired)

    def flush(self) -> None:
        # Purge every loaded platform, not just the dirty ones. Purging only
        # dirty platforms meant the TTL never fired for a platform that
        # recorded no *new* deaths this run, so its expired slugs were skipped
        # forever. A purge marks its platform dirty, so the save loop below
        # still picks it up.
        with self.lock:
            for platform in list(self.dates):
                self._purge_expired(platform)
            # Take the dirty set and clear it in the same critical section.
            # Saving first and clearing afterwards let a mark recorded
            # mid-flush be wiped without ever being written.
            pending = sorted(self.dirty)
            self.dirty.clear()
            for platform in pending:
                self._save(platform)

    def is_dead(self, platform: str, slug: str) -> bool:
        """True when *slug* should be skipped without a request.

        A mark older than this slug's recheck age reports False so it gets one
        probe: either it 200s and mark_alive clears it, or it 404s again and
        mark_dead re-dates the mark for another window.
        """
        with self.lock:
            if slug not in self._load_locked(platform):
                return False
            marked = self.dates.get(platform, {}).get(slug)
            if not marked:
                return True
            cutoff = (date.today() - timedelta(days=recheck_days_for(slug))).isoformat()
            return marked > cutoff

    def mark_dead(self, platform: str, slug: str) -> None:
        with self.lock:
            today = time.strftime("%Y-%m-%d")
            self._load_locked(platform).add(slug)
            self.dates.setdefault(platform, {})[slug] = today
            self.deltas.mark(platform, slug, today)
            self.dirty.add(platform)

    def mark_alive(self, platform: str, slug: str) -> None:
        """Clear a dead mark after a successful fetch.

        Without this, recovery depends entirely on DEAD_SLUG_TTL_DAYS: a
        company whose board 404s during a one-hour outage stays skipped for
        three months. A slug can only be marked dead by a 404/410, so a 200 is
        direct evidence the mark is stale.
        """
        with self.lock:
            lookup = self.slugs.get(platform) or set()
            dates = self.dates.get(platform) or {}
            if slug not in lookup and slug not in dates:
                # The Go fleet writes the same file; a mark it made since this
                # process read it is one this 200 answers too. A stat per
                # success, and a read only when the file changed.
                if not self._refresh_locked(platform):
                    return
                lookup = self.slugs.get(platform) or set()
                dates = self.dates.get(platform) or {}
                if slug not in lookup and slug not in dates:
                    return
            lookup.discard(slug)
            dates.pop(slug, None)
            self.deltas.clear(platform, slug)
            self.dirty.add(platform)

    def hand_to_file(self, platform: str) -> None:
        """Save this process's unsaved marks for *platform*, then forget its view.

        Around a Go fan-out, which keeps the same file. Once the view is
        forgotten, the next is_dead reloads the file as Go left it.
        """
        with self.lock:
            if platform in self.dirty:
                self.dirty.discard(platform)
                self._save(platform)
            self.slugs.pop(platform, None)
            self.dates.pop(platform, None)

    def clear(self) -> None:
        """Forget everything; for tests. Production never wants it, because
        forgetting which slugs are dead is the whole cost this exists to avoid."""
        with self.lock:
            self.slugs.clear()
            self.dates.clear()
            self.sigs.clear()
            self.dirty.clear()
            self.deltas.reset()


book = DeadSlugBook(Path(__file__).resolve().parents[2] / "data" / "dead_slugs")
