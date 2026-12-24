"""The bot's own code when something goes wrong or many threads meet.

Grouped by template (scripts/quality/failures.py and threads.py), not by
module, like test_data_structures.py: the template supplies the rule and the
cases, a test names the code that must keep it.
"""
from __future__ import annotations

import asyncio
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import failures as F  # noqa: E402
from quality import properties as P  # noqa: E402
from quality import threads as T  # noqa: E402
from services import ats_run_log, ats_service, ats_traversal, job_match, job_service  # noqa: E402
from services import priority_scheduler as scheduling  # noqa: E402
from services.apply_queue import QueueStore  # noqa: E402
from services.gateway_resolver import CachingResolver  # noqa: E402
from state.store import write_text_atomic  # noqa: E402

# ------------------------------------------------------------- crash_safe


def two_texts(rng):
    return tuple(f"{word} {'x' * rng.randint(0, 50)}" for word in ("old", "new"))


def test_an_atomic_write_is_crash_safe():
    F.crash_safe(lambda d, text: write_text_atomic(d / "f", text),
                 lambda d: (d / "f").read_text(encoding="utf-8"), two_texts)


def test_the_walk_cursor_survives_a_crash():
    F.crash_safe(lambda d, state: ats_traversal.save_state(d / "s.json", state),
                 lambda d: ats_traversal.load_state(d / "s.json"),
                 lambda rng: tuple({"platforms": {"lever": {"cursor": n}}} for n in rng.sample(range(99), 2)))


def test_the_run_log_survives_a_crash():
    now = time.time()
    F.crash_safe(lambda d, ts: ats_run_log.record(d / "runs.json", ts), lambda d: ats_run_log.load(d / "runs.json"),
                 lambda rng: (now - rng.randint(60, 600), now))


def test_apply_queue_settings_survive_a_crash():
    """The bot dying mid-save used to leave half a file, which reads as switched off with no profile."""
    def load(folder):
        store = QueueStore(folder)
        return store.enabled(), store.profile()
    F.crash_safe(lambda d, settings: QueueStore(d).set_enabled(*settings), load,
                 lambda rng: ((True, "one"), (rng.random() < 0.5, "two")))


def test_apply_queue_postings_survive_a_crash():
    F.crash_safe(lambda d, title: QueueStore(d).add({"title": title}),
                 lambda d: [item["title"] for item in QueueStore(d).load()], two_texts)


# ---------------------------------------- one bad item, slots and repeats

def fetch_keys(rng):
    return rng.sample(range(100), rng.randint(1, 12))


def test_one_failed_fetch_does_not_lose_the_others():
    F.spares_the_rest(lambda work, keys: ats_service._enrich_map(work, keys, 4, 10), fetch_keys, seeds=range(50))


@pytest.mark.parametrize("fails", [False, True])
def test_a_vendor_gate_gets_every_slot_back(fails):
    gate = threading.Semaphore(3)

    def fetch(key):
        time.sleep(0.002)
        if fails and key % 2:
            raise ValueError(key)

    # The time limit cuts some runs off with fetches still going; those give their slot back when they end.
    F.resources_returned(lambda case: ats_service._enrich_map(fetch, case[0], 4, case[1], gate=gate),
                         lambda: gate._value, lambda rng: (fetch_keys(rng), rng.choice([0.001, 0.005, 10])),
                         settle=5, seeds=range(50))


def test_a_site_slot_comes_back_however_the_scrape_ends(monkeypatch):
    monkeypatch.setattr(job_service, "_site_semaphores", {})

    def scrape(error):
        with job_service._site_scrape_slot("indeed", timeout=1):
            if error is not None:
                raise error
    F.resources_returned(scrape, lambda: job_service._get_site_semaphore("indeed")._value,
                         lambda rng: rng.choice([None, ValueError(), TimeoutError()]))


def test_connections_that_start_together_share_one_dns_lookup(monkeypatch):
    def lookups(hosts, counted):
        def answer(host, port, **kwargs):
            time.sleep(0.002)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", port))]

        async def connect_twice():
            resolver = CachingResolver()
            for _ in range(2):
                await asyncio.gather(*(resolver.resolve(host, 443) for host in hosts))

        with monkeypatch.context() as patch:
            patch.setattr(socket, "getaddrinfo", counted(answer))
            asyncio.run(connect_twice())
    F.calls_at_most(lookups, lambda rng: [rng.choice(["a.test", "b.test", "c.test"]) for _ in range(10)],
                    seeds=range(10))


# ------------------------------------------------------- threads and time

def test_fetches_stop_waiting_at_their_time_limit():
    T.finishes_within(lambda keys: ats_service._enrich_map(lambda key: time.sleep(1), keys, 4, 0.05),
                      fetch_keys, seconds=0.8, seeds=range(5))


def test_a_vendor_gate_is_never_overfilled_when_boards_share_it():
    def make():
        return threading.Semaphore(2)

    def one_board(gate, keys, inside):
        def fetch(key):
            with inside:
                return key
        return ats_service._enrich_map(fetch, keys, 4, 10, gate=gate)

    T.safe_under_threads(make, one_board, lambda rng: [fetch_keys(rng) for _ in range(6)],
                         holds=lambda gate, boards, found: found == [{k: k for k in keys} for keys in boards],
                         at_most=2, seeds=range(20))


def test_the_scheduler_runs_every_job_once():
    def make():
        return scheduling.PriorityWorkScheduler(max_workers=4), []

    def submit(system, job, inside):
        scheduler, ran = system
        return scheduler.submit(ran.append, job, tier=job % 3)

    def each_once(system, jobs, futures):
        scheduler, ran = system
        for future in futures:
            future.result(timeout=10)
        scheduler.shutdown(wait=True)
        P.check_nothing_lost(ran, jobs)

    T.safe_under_threads(make, submit, lambda rng: list(range(40)), holds=each_once, seeds=range(10))


def test_the_apply_queue_answers_threads_as_one_queue(tmp_path):
    folders = iter(range(10_000))
    titles = [f"job {n}" for n in range(3)]

    steps = [
        P.Step("set_status", lambda rng: (rng.choice(titles), rng.choice(["applied", "skipped"])),
               lambda s, t, status: s.set_status(t, status) is not None,
               lambda m, t, status: t in m and (m.update({t: status}) or True)),
        P.Step("remove", lambda rng: (rng.choice(titles),), lambda s, t: s.remove(t),
               lambda m, t: m.pop(t, None) is not None),
    ]

    def make():
        store = QueueStore(tmp_path / str(next(folders)))
        for title in titles:
            store.add({"id": title, "title": title})
        return store

    T.linearizable(make, lambda: dict.fromkeys(titles, "pending"), steps,
                   agree=lambda store, model: {i["id"]: i["status"] for i in store.load()} == model, seeds=range(30))


def _one_worker(monkeypatch, promote_after, backlog):
    monkeypatch.setattr(scheduling, "_AGING_THRESHOLD_SECONDS", promote_after)
    monkeypatch.setattr(scheduling, "_AGING_SWEEP_INTERVAL_SECONDS", 0.005)
    return {
        "make": lambda: scheduling.PriorityWorkScheduler(max_workers=1, reserved_interactive=0),
        "wait": lambda s, task, rng: s.submit(task, cost=50.0),
        "rival": lambda s, task, rng: s.submit(lambda: (time.sleep(0.001), task()), cost=1.0),
        "patience": 400, "backlog": backlog, "close": lambda s: s.shutdown(wait=True), "seeds": range(3),
    }


def test_a_long_job_runs_while_short_ones_keep_coming(monkeypatch):
    T.no_starvation(**_one_worker(monkeypatch, promote_after=0.1, backlog=5))


@pytest.mark.xfail(strict=True, raises=P.PropertyFailure,
                   reason="promotion keeps the cost order, so when short jobs also wait long enough to be "
                          "promoted, a long one never gets its turn")
def test_a_long_job_runs_even_when_the_short_ones_wait_long_too(monkeypatch):
    T.no_starvation(**_one_worker(monkeypatch, promote_after=0.0, backlog=50))


# --------------------------------------------------- equivalence_relation

_NAMES = ["BMO", "BMO Financial", "BMO Capital Markets", "Hitachi", "Hitachi Energy", "Hitachi Rail", "Square",
          "Square Enix", "Ford", "Oxford", "Stripe", "Stripes", "Stride"]


@pytest.mark.parametrize("same", [
    job_service.company_matches,
    lambda a, b: job_match._company_matches(a.lower(), b.lower()),
])
def test_two_spellings_of_a_company_match_both_ways(same):
    """Not transitive on purpose: BMO matches both BMO Financial and BMO Capital Markets, which differ.
    So these may confirm a pair, not build groups by chaining pairs."""
    P.equivalence_relation(same, lambda rng: tuple(rng.choices(_NAMES, k=3)), transitive=False)
