"""The employer behind each ATS tenant, kept across restarts.

Keyed "platform:company", where company is the row's own `company` field --
the slug for most boards, the Fusion host for Oracle, the company part of a
Workday "company|wdN|site" slug -- so the display can look a row up by what
the row already carries.

Three ways in. A board whose feed names the employer has it recorded as its
rows pass through (record). The harvest workflow reads every harvested
company's name each week and publishes the raws (_names_<platform>.json, which
scripts/sync_ats_companies.py copies into the published directory); flush takes in
whatever changed there, a published raw replacing the stored one. And a tenant
neither covers is read once after its fan-out (resolve_pending), through a
resolver for that platform; an empty answer is kept and asked again after
recheck_days, a failed read is not kept and waits retry_seconds in memory. The
bot writes the file; another process (the MCP server) reads it and picks up
the bot's writes by mtime.

Each entry keeps the raw name it was cleaned from, and a platform's raw names
teach it that platform's template (PlatformAffixes). Learning, and cleaning
again, happen at flush in the writer, never per row: when a platform's
affixes or the cleaner's rules change, its stored names are cleaned again
from their raws, so a better rule reaches names already on disk. The "_meta"
record says which affixes and rules the stored names were cleaned with.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeout
from datetime import date, timedelta
from pathlib import Path

from .affixes import AffixLearner, PlatformAffixes
from .cleaner import CompanyNameCleaner
from .resolvers import DEFAULT_RESOLVERS, NameResolver

_META = "_meta"   # no ":" in it, so never a platform:company key
_PUBLISHED_PREFIX = "_names_"   # the workflow's _names_<platform>.json

# Fetches a page body, or None when the read failed (not 200, refused, timed
# out). The caller owns the HTTP; the store only decides what to ask for.
FetchText = Callable[[str], "str | None"]


class CompanyNames:
    def __init__(self, path: Path, cleaner: CompanyNameCleaner | None = None,
                 resolvers: Mapping[str, NameResolver] | None = None, *,
                 affixes: PlatformAffixes | None = None,
                 published: Path | None = None,
                 recheck_days: int = 30, retry_seconds: float = 86_400,
                 reload_seconds: float = 30.0,
                 clock: Callable[[], float] = time.monotonic,
                 today: Callable[[], date] = date.today) -> None:
        self._path = Path(path)
        self._cleaner = cleaner or CompanyNameCleaner()
        self._resolvers = dict(DEFAULT_RESOLVERS if resolvers is None else resolvers)
        self._affixes = affixes or PlatformAffixes(AffixLearner(ignore=self._cleaner.fixed_words))
        self._published = Path(published) if published is not None else None
        self._absorbed: dict[Path, float] = {}  # quality: allow QD004 (bounded: one per published names file)
        self._recheck_days = recheck_days
        self._retry_seconds = retry_seconds
        self._reload_seconds = reload_seconds
        self._clock = clock
        self._today = today
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, str]] = {}
        self._meta: dict[str, object] = {}
        self._loaded = False
        self._dirty = False
        self._mtime: float | None = None
        self._next_stat = 0.0
        self._attempted: dict[str, float] = {}

    @property
    def cleaner(self) -> CompanyNameCleaner:
        return self._cleaner

    # ── reads ───────────────────────────────────────────────────────────────

    def lookup(self, platform: str, company: str) -> str:
        key = _key(platform, company)
        if not key:
            return ""
        with self._lock:
            self._refresh()
            return self._entries.get(key, {}).get("name", "")

    def can_resolve(self, platform: str) -> bool:
        return platform in self._resolvers

    def needs_fetch(self, platform: str, company: str) -> bool:
        key = _key(platform, company)
        if not key or platform not in self._resolvers:
            return False
        with self._lock:
            self._refresh()
            return self._due(key)

    # ── writes ──────────────────────────────────────────────────────────────

    def record(self, platform: str, company: str, raw: object) -> str:
        """Clean *raw* and keep it for this tenant. Returns the cleaned name."""
        key = _key(platform, company)
        if not key or not isinstance(raw, str):
            return self._cleaner.clean(raw)
        with self._lock:
            self._refresh()
            affixes = self._affixes.affixes(_platform(key))
        name = self._cleaner.clean(raw, affixes)
        if name:
            with self._lock:
                self._store(key, name, raw)
        return name

    def resolve(self, platform: str, company: str, sample_url: str,
                fetch_text: FetchText) -> str:
        """Read one tenant's name through its platform's resolver."""
        key = _key(platform, company)
        resolver = self._resolvers.get(platform)
        if not key or resolver is None:
            return ""
        with self._lock:
            # Loaded before anything is written, or a later load would drop it.
            self._refresh()
            self._attempted[key] = self._clock()
        url = resolver.url_for(company, sample_url)
        body = fetch_text(url) if url else None
        if body is None:
            return ""
        raw = resolver.extract(body)
        with self._lock:
            affixes = self._affixes.affixes(_platform(key))
        name = self._cleaner.clean(raw, affixes)
        with self._lock:
            self._attempted.pop(key, None)
            self._store(key, name, raw if isinstance(raw, str) else "")
        return name

    def resolve_pending(self, platform: str, pending: Mapping[str, str],
                        fetch_text: FetchText, *, max_tenants: int = 100,
                        max_seconds: float = 20.0, workers: int = 8) -> int:
        """Resolve the due tenants of *pending* ({company: sample_url}).

        Bounded both ways, because it runs inside a fan-out's scheduler slot:
        at most max_tenants reads, and whatever has not answered by
        max_seconds is abandoned for a later cycle. Returns how many names
        were found.
        """
        due = [(c, u) for c, u in pending.items() if self.needs_fetch(platform, c)]
        due = due[:max(0, max_tenants)]
        if not due:
            return 0
        found = 0
        pool = ThreadPoolExecutor(max_workers=max(1, min(workers, len(due))),
                                  thread_name_prefix=f"names-{platform}")
        futures = [pool.submit(self.resolve, platform, c, u, fetch_text) for c, u in due]
        try:
            for future in as_completed(futures, timeout=max_seconds):
                try:
                    found += bool(future.result())
                except Exception:
                    continue
        except FuturesTimeout:
            pass
        finally:
            # Queued reads are dropped; one already in flight finishes on its
            # own thread and stores its answer, it just is not waited for.
            pool.shutdown(wait=False, cancel_futures=True)
        return found

    def flush(self) -> None:
        """Relearn, clean again what that changed, and write the file if
        anything did. Atomic: tmp + os.replace."""
        with self._lock:
            self._refresh()
            if not self._loaded:  # there, but unreadable: writing now would drop every name in it
                raise OSError(f"{self._path.name} cannot be read, so the names stay unsaved for now")
            self._absorb_published()
            self._reclean()
            if not self._dirty:
                return
            payload = json.dumps({_META: self._meta, **self._entries},
                                 indent=1, sort_keys=True, ensure_ascii=False)
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(f"{self._path.suffix}.{os.getpid()}.tmp")
            try:
                tmp.write_text(payload, encoding="utf-8")
                os.replace(tmp, self._path)
            finally:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
            self._dirty = False
            self._mtime = _mtime(self._path)

    # ── internals (caller holds self._lock) ─────────────────────────────────

    def _store(self, key: str, name: str, raw: str) -> None:
        raw = " ".join(raw.split())
        if raw:
            self._affixes.add(_platform(key), raw)
        current = self._entries.get(key)
        if name:
            if current and current.get("name") == name and current.get("raw", "") == raw:
                return
        elif current and current.get("name"):
            # A page that now names nobody does not erase a name already known.
            return
        entry = {"name": name, "checked": self._today().isoformat()}
        if raw:
            entry["raw"] = raw
        self._entries[key] = entry
        self._dirty = True

    def _absorb_published(self) -> None:
        """Take in the names the harvest workflow read, from the files that changed.

        The workflow reads every company every run, so a published raw is the
        newest there is and replaces the stored one. Only at flush, in the
        writer: a reader that took these in would hold changes it never
        writes, and stop seeing the bot's.
        """
        if self._published is None:
            return
        fresh: list[tuple[str, str]] = []
        for path in sorted(self._published.glob(f"{_PUBLISHED_PREFIX}*.json")):
            mtime = _mtime(path)
            if mtime is None or self._absorbed.get(path) == mtime:
                continue
            self._absorbed[path] = mtime
            platform = path.stem[len(_PUBLISHED_PREFIX):]
            fresh += [(_key(platform, slug), raw) for slug, raw in _read_published(path)]
        fresh = [(key, raw) for key, raw in fresh if key]
        if not fresh:
            return
        # Learned from first, so the names are cleaned with what they teach.
        for key, raw in fresh:
            self._affixes.add(_platform(key), raw)
        self._affixes.relearn()
        for key, raw in fresh:
            self._store(key, self._cleaner.clean(raw, self._affixes.affixes(_platform(key))), raw)

    def _reclean(self) -> None:
        """Clean a platform's names again when what they were cleaned with changed."""
        self._affixes.relearn()
        rules = self._cleaner.RULES_VERSION
        stamps = self._meta.get("affixes")
        stamps = dict(stamps) if isinstance(stamps, dict) else {}
        same_rules = self._meta.get("rules") == rules
        stale = {p for p in self._affixes.platforms()
                 if not same_rules or stamps.get(p) != self._affixes.affixes(p).fingerprint}
        if not stale:
            return
        for key, entry in self._entries.items():
            platform, raw = _platform(key), entry.get("raw", "")
            if platform in stale and raw:
                # The same raw, read by a better rule: this may empty a name
                # ("Jobs bei"), which _store's never-erase rule does not see.
                name = self._cleaner.clean(raw, self._affixes.affixes(platform))
                if name != entry.get("name"):
                    entry["name"] = name
        for platform in stale:
            stamps[platform] = self._affixes.affixes(platform).fingerprint
        self._meta = {"rules": rules, "affixes": stamps}
        self._dirty = True

    def _due(self, key: str) -> bool:
        tried = self._attempted.get(key)
        if tried is not None and self._clock() - tried < self._retry_seconds:
            return False
        entry = self._entries.get(key)
        if entry is None:
            return True
        if entry.get("name"):
            return False
        cutoff = (self._today() - timedelta(days=self._recheck_days)).isoformat()
        return str(entry.get("checked") or "") < cutoff

    def _refresh(self) -> None:
        """Load on first use; reload when another process rewrote the file.

        Unflushed changes of this process's own are never thrown away for a
        reload -- the bot is the file's only writer, so a dirty store is
        already ahead of what is on disk.
        """
        now = self._clock()
        if self._loaded and (self._dirty or now < self._next_stat):
            return
        self._next_stat = now + self._reload_seconds
        mtime = _mtime(self._path)
        if self._loaded and mtime == self._mtime:
            return
        try:
            entries, self._meta = _read(self._path)
        except OSError:
            return  # what is known stays; the next use tries again
        waiting = self._entries if self._dirty else {}  # recorded while the file could not be read
        self._entries = entries
        for key, entry in self._entries.items():
            if entry.get("raw"):
                self._affixes.add(_platform(key), entry["raw"])
        # So the first rows after a restart are cleaned with what was learned.
        self._affixes.relearn()
        for key, entry in waiting.items():
            raw = entry.get("raw", "")
            name = self._cleaner.clean(raw, self._affixes.affixes(_platform(key))) if raw else entry["name"]
            self._store(key, name, raw)
        self._mtime = mtime
        self._loaded = True


def _platform(key: str) -> str:
    return key.split(":", 1)[0]


def _key(platform: str, company: str) -> str:
    platform = str(platform or "").strip().lower()
    company = str(company or "").strip()
    return f"{platform}:{company}" if platform and company else ""


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _read_published(path: Path) -> list[tuple[str, str]]:
    """(slug, raw) pairs from one published names file; [] when unreadable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    return [(str(slug), v["raw"]) for slug, v in data.items()
            if isinstance(v, dict) and isinstance(v.get("raw"), str) and v["raw"].strip()]


def _read(path: Path) -> tuple[dict[str, dict[str, str]], dict[str, object]]:
    """What the file holds: nothing when it is missing or damaged. Raises OSError when it cannot be read."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}, {}
    if not isinstance(data, dict):
        return {}, {}
    entries = {}
    for k, v in data.items():
        if ":" not in str(k) or not isinstance(v, dict):
            continue
        entry = {"name": str(v.get("name") or ""), "checked": str(v.get("checked") or "")}
        if isinstance(v.get("raw"), str) and v["raw"]:
            entry["raw"] = v["raw"]
        entries[str(k)] = entry
    meta = data.get(_META)
    return entries, (meta if isinstance(meta, dict) else {})
