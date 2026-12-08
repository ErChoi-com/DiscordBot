"""The bot's own data structures, each held to the textbook type it is.

Grouped by template (scripts/quality/structures.py), not by module: every
test here is one sentence -- "X is a set", "Y is a map" -- and the template
supplies the rules and the random histories. Each structure stores itself in
a file, so each also gets `reopen`: at random points the structure is saved
and read back by a fresh instance, which must hold what the old one did.
"""
from __future__ import annotations

import queue
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import structures as S  # noqa: E402
from services.apply_queue import QueueStore  # noqa: E402
from services.ats_dead_slugs import DeadSlugBook  # noqa: E402
from services.company_names.store import CompanyNames  # noqa: E402
from services.health import WatcherHealthTracker  # noqa: E402
from services.priority_scheduler import BACKGROUND, INTERACTIVE, PROMOTED, PriorityWorkScheduler  # noqa: E402
from state.store import RuntimeStore  # noqa: E402

_SLUGS = ["acme", "globex", "initech", "umbrella", "hooli", "Ünïcode-co", "x" * 60]


def _folders(tmp_path: Path):
    n = iter(range(10**6))

    def fresh() -> Path:
        folder = tmp_path / f"d{next(n)}"
        folder.mkdir()
        return folder
    return fresh


# ------------------------------------------------------------------ sets

def test_dead_slugs_are_a_set_per_platform_that_survives_a_flush(tmp_path):
    """A 404 marks a slug, a 200 clears it, and is_dead answers -- across
    flushes and restarts. Two platforms share the book, so one platform's
    marks must never show up on the other."""
    folder = _folders(tmp_path)

    def reopen(book: DeadSlugBook) -> DeadSlugBook:
        book.flush()
        return DeadSlugBook(book.folder)

    for platform, other in (("lever", "greenhouse"), ("greenhouse", "lever")):
        def make(platform=platform, other=other) -> DeadSlugBook:
            book = DeadSlugBook(folder())
            book.mark_dead(other, "acme")       # noise on the other platform
            book.mark_alive(other, "globex")
            return book

        S.behaves_like_set(make, lambda rng: rng.choice(_SLUGS),
                           add=lambda b, s, p=platform: b.mark_dead(p, s),
                           remove=lambda b, s, p=platform: b.mark_alive(p, s),
                           contains=lambda b, s, p=platform: b.is_dead(p, s),
                           members=lambda b, p=platform: b.load(p),
                           reopen=reopen, seeds=range(80))


def test_the_apply_queue_is_a_set_of_posting_urls(tmp_path):
    """add_posting refuses a link already queued, so the queue holds each
    posting once however often the watcher sees it; remove takes it out."""
    folder = _folders(tmp_path)
    urls = [f"https://jobs.example.com/{s}" for s in _SLUGS]

    def remove(q: QueueStore, url: str) -> None:
        item = q.find_url(url)
        if item:
            q.remove(item["id"])

    S.behaves_like_set(lambda: QueueStore(folder()), lambda rng: rng.choice(urls),
                       add=lambda q, url: q.add_posting({"link": url, "title": "Intern"}),
                       remove=remove,
                       contains=lambda q, url: q.find_url(url) is not None,
                       members=lambda q: [i["posting_url"] for i in q.load()],
                       reopen=lambda q: QueueStore(q.root), seeds=range(60))


# ------------------------------------------------------------------ maps

def test_channel_modes_are_a_map_that_survives_a_save(tmp_path):
    folder = _folders(tmp_path)

    def make() -> RuntimeStore:
        return RuntimeStore(folder() / "state.json")

    def reopen(store: RuntimeStore) -> RuntimeStore:
        store.save()
        again = RuntimeStore(store.state_path)
        again.load(persist_migration=False)
        return again

    S.behaves_like_map(make, lambda rng: rng.randint(1, 6), lambda rng: rng.choice(["jobs", "reddit", "off"]),
                       put=lambda s, k, v: s.channel_modes.__setitem__(k, v),
                       get=lambda s, k: s.channel_modes.get(k),
                       delete=lambda s, k: s.channel_modes.pop(k, None),
                       items=lambda s: s.channel_modes.items(),
                       reopen=reopen, seeds=range(80))


# Names the cleaner keeps as they are, so the map's values are what was put.
_CLEAN_NAMES = ["Acme", "Globex", "Initech", "Umbrella", "Hooli", "Wayne Enterprises"]


@pytest.fixture
def clean_names():
    cleaner = CompanyNames(Path("unused.json")).cleaner
    names = [n for n in _CLEAN_NAMES if cleaner.clean(n) == n]
    assert len(names) >= 4, "the cleaner now rewrites the sample names; pick others"
    return names


def test_company_names_are_a_map_from_tenant_to_name(tmp_path, clean_names):
    """record keeps a tenant's name and lookup gives it back, the last record
    winning, and a flush writes what a restart reads."""
    folder = _folders(tmp_path)

    def make() -> CompanyNames:
        return CompanyNames(folder() / "company_names.json", resolvers={})

    def reopen(names: CompanyNames) -> CompanyNames:
        names.flush()
        return CompanyNames(names._path, resolvers={})

    S.behaves_like_map(make, lambda rng: rng.choice(_SLUGS[:5]), lambda rng: rng.choice(clean_names),
                       put=lambda n, slug, name: n.record("lever", slug, name),
                       get=lambda n, slug: n.lookup("lever", slug) or None,
                       reopen=reopen, seeds=range(60))


# ------------------------------------------------------------------ queues

class _HeldPool:
    """A one-worker scheduler whose worker is always busy, so submitted work
    queues up and each pop lets exactly one task start: the task that starts
    is the one the scheduler chose to dispatch next."""

    def __init__(self) -> None:
        self.scheduler = PriorityWorkScheduler(max_workers=1, reserved_interactive=0)
        self.started: queue.Queue = queue.Queue()
        self.gate = threading.Semaphore(0)
        self.push((INTERACTIVE, 0, "holder"))
        assert self.started.get(timeout=5) == (INTERACTIVE, 0, "holder")

    def _run(self, item) -> None:
        self.started.put(item)
        self.gate.acquire(timeout=30)

    def push(self, item) -> None:
        tier, cost, _ = item
        self.scheduler.submit(self._run, item, tier=tier, cost=cost)

    def size(self) -> int:
        return self.scheduler.stats()["queued"]

    def pop(self):
        if not self.size():
            raise IndexError("nothing queued")
        self.gate.release()                       # the running task finishes ...
        return self.started.get(timeout=5)        # ... and the worker starts the next

    def close(self) -> None:
        self.scheduler.shutdown(wait=False)
        for _ in range(64):
            self.gate.release()


@pytest.fixture
def held_pools():
    pools: list[_HeldPool] = []

    def make() -> _HeldPool:
        pools.append(_HeldPool())
        return pools[-1]
    yield make
    for pool in pools:
        pool.close()


def test_the_scheduler_is_a_priority_queue_by_tier_then_cost(held_pools):
    """Interactive before promoted before background; cheaper first within a
    tier; equal (tier, cost) in submission order -- the order the class
    docstring promises, observed by which task a free worker actually starts."""
    def item(rng):
        return (rng.choice([INTERACTIVE, PROMOTED, BACKGROUND]), rng.choice([0.5, 1.0, 3.0]), rng.randint(0, 999))

    S.behaves_like_queue(held_pools, item, push=_HeldPool.push, pop=_HeldPool.pop, size=_HeldPool.size,
                         order="priority", key=lambda it: (it[0], it[1]), seeds=range(40))


# ------------------------------------------------------------------ counters

# Each browser event and the one count it moves; the probe and resync events
# carry a value that decides which count, so the key names the value too.
_BROWSER_EVENTS = {
    "dispatch_saturated": (("dispatch_saturated", None), "dispatch_saturated_count"),
    "dispatch_timeout": (("dispatch_timeout", None), "dispatch_timeout_count"),
    "dispatch_yield": (("dispatch_yield", None), "dispatch_yield_count"),
    "probe_ok": (("session_probe", True), "session_probe_success_count"),
    "probe_failed": (("session_probe", False), "session_probe_failure_count"),
    "resync_failed": (("resync_attempt", False), "resync_attempt_count"),
}


def test_browser_telemetry_counts_each_event_on_its_own_counter():
    """record_browser_event is a counter per event: n events add n to that
    event's count and leave every other count where it was."""
    def add(tracker: WatcherHealthTracker, key: str, n: int) -> None:
        (event, value), _ = _BROWSER_EVENTS[key]
        for _ in range(n):
            tracker.record_browser_event(event, value)

    def get(tracker: WatcherHealthTracker, key: str) -> int:
        return getattr(tracker.get_browser_health(), _BROWSER_EVENTS[key][1])

    S.behaves_like_counter(WatcherHealthTracker, lambda rng: rng.choice(sorted(_BROWSER_EVENTS)),
                           add=add, get=get, seeds=range(60))
