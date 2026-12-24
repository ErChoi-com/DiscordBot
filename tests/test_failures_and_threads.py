"""The bot's own code when something goes wrong or many threads meet.

Grouped by template (scripts/quality/failures.py and threads.py), not by
module, like test_data_structures.py: the template supplies the rule and the
cases, a test names the code that must keep it.
"""
from __future__ import annotations

import asyncio
import json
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
from services.apply_endpoint import ApplyEndpoints  # noqa: E402
from services.apply_queue import QueueStore, Registry  # noqa: E402
from services.company_names import CompanyNames  # noqa: E402
from services.gateway_resolver import CachingResolver  # noqa: E402
from state.store import RuntimeStore, write_text_atomic  # noqa: E402

# -------------------------------------------------------- survives_faults

def held_open(*args, **kwargs):
    raise PermissionError("planted: the file is in use")


def two_texts(rng):
    return tuple(f"{word} {'x' * rng.randint(0, 50)}" for word in ("old", "new"))


def test_an_atomic_write_survives_every_fault():
    F.survives_faults(lambda d, text: write_text_atomic(d / "f", text),
                      lambda d: (d / "f").read_text(encoding="utf-8"), two_texts)


def test_the_walk_cursor_survives_every_fault():
    F.survives_faults(lambda d, state: ats_traversal.save_state(d / "s.json", state),
                      lambda d: ats_traversal.load_state(d / "s.json"),
                      lambda rng: tuple({"platforms": {"lever": {"cursor": n}}} for n in rng.sample(range(99), 2)))


def test_the_run_log_survives_every_fault():
    """Silent on purpose: a run time that was not recorded is logged and costs one early scrape."""
    now = time.time()
    F.survives_faults(lambda d, ts: ats_run_log.record(d / "runs.json", ts),
                      lambda d: ats_run_log.load(d / "runs.json"),
                      lambda rng: (now - rng.randint(60, 600), now), reports=False)


def test_apply_queue_settings_survive_every_fault():
    """A crash mid-save used to leave half a file, which reads as switched off with no profile."""
    def load(folder):
        store = QueueStore(folder)
        return store.enabled(), store.profile()
    F.survives_faults(lambda d, settings: QueueStore(d).set_enabled(*settings), load,
                      lambda rng: ((True, "one"), rng.choice([(True, "two"), (False, "two"), (False, "")])))


def test_apply_queue_postings_survive_every_fault():
    """A queue that could not be read used to count as empty, and the next posting replaced it."""
    F.survives_faults(lambda d, title: QueueStore(d).add({"title": title}),
                      lambda d: [item["title"] for item in QueueStore(d).load()], two_texts)


def test_company_names_survive_every_fault():
    """A names file that could not be read used to count as empty, and the next save dropped every name."""
    def names(folder):
        return CompanyNames(folder / "names.json", resolvers={})

    def save(folder, company):
        store = names(folder)
        store.record("lever", company, company.title())
        store.flush()

    F.survives_faults(save, lambda d: [names(d).lookup("lever", c) for c in ("acme", "globex", "initech")],
                      lambda rng: tuple(rng.sample(["acme", "globex", "initech"], 2)))


def test_a_page_that_names_nobody_erases_no_name_even_while_the_file_is_locked(tmp_path, monkeypatch):
    path = tmp_path / "names.json"
    known = CompanyNames(path, resolvers={})
    known.record("lever", "acme", "Acme")
    known.flush()
    second = CompanyNames(path, resolvers={"lever": lambda *a, **k: ""})
    with monkeypatch.context() as locked:
        locked.setattr(Path, "read_text", held_open)
        with second._lock:
            second._store("lever:acme", "", "")
        assert second.lookup("lever", "acme") == ""
    second.flush()
    assert CompanyNames(path, resolvers={}).lookup("lever", "acme") == "Acme"


def test_a_name_recorded_while_the_file_is_locked_is_cleaned_like_any_other(tmp_path, monkeypatch):
    raw = "Acme GmbH & Co. KG | Careers"
    for locked, path in ((False, tmp_path / "a.json"), (True, tmp_path / "b.json")):
        known = CompanyNames(path, resolvers={})
        known.record("lever", "globex", "Globex")
        known.flush()
        store = CompanyNames(path, resolvers={})
        with monkeypatch.context() as patch:
            if locked:
                patch.setattr(Path, "read_text", held_open)
            store.record("lever", "acme", raw)
        store.flush()
    names = [CompanyNames(tmp_path / f, resolvers={}).lookup("lever", "acme") for f in ("a.json", "b.json")]
    assert names[0] == names[1] != ""


def test_postings_that_arrive_together_are_all_queued(tmp_path):
    """Each used to get a lock of its own, so they overwrote each other: of ten, two were left."""
    ends = ApplyEndpoints(tmp_path)
    ends.registry.store(1).set_enabled(True, "p")
    links = [f"http://{n}" for n in range(10)]

    async def post_all():
        return await asyncio.gather(*(ends.queue_posting(1, {"link": link, "title": "t"}) for link in links * 2))
    assert sum(asyncio.run(post_all())) == len(links)
    P.check_nothing_lost([item["posting_url"] for item in ends.registry.store(1).load()], links)


def test_names_recorded_while_the_file_is_locked_are_saved_later(tmp_path, monkeypatch):
    path = tmp_path / "names.json"
    first = CompanyNames(path, resolvers={})
    first.record("lever", "acme", "Acme")
    first.flush()
    second = CompanyNames(path, resolvers={})
    with monkeypatch.context() as locked:
        locked.setattr(Path, "read_text", held_open)
        second.record("lever", "globex", "Globex")
        with pytest.raises(OSError, match="cannot be read"):
            second.flush()
    second.flush()
    after = CompanyNames(path, resolvers={})
    assert [after.lookup("lever", c) for c in ("acme", "globex")] == ["Acme", "Globex"]


def test_a_posting_is_not_queued_twice_when_the_first_read_fails(tmp_path, monkeypatch):
    store = QueueStore(tmp_path)
    store.add_posting({"link": "http://a", "title": "t"})
    real, reads = Path.read_text, iter([held_open])
    with monkeypatch.context() as locked:
        locked.setattr(Path, "read_text", lambda *a, **k: next(reads, real)(*a, **k))
        with pytest.raises(PermissionError):
            store.add_posting({"link": "http://a", "title": "t"})
    assert len(store.load()) == 1


@pytest.mark.parametrize("contents", [b"", b"{half", b"\xff\xfe\x00", b"null"])
def test_a_damaged_file_still_reads_as_empty_and_can_be_replaced(tmp_path, contents):
    store = QueueStore(tmp_path)
    for name in ("queue.json", "endpoint.json", "runs.json"):
        (tmp_path / name).write_bytes(contents)
    assert (store.load(), store.enabled(), ats_run_log.load(tmp_path / "runs.json")) == ([], False, [])
    store.add({"title": "t"})
    store.set_enabled(True, "p")
    ats_run_log.record(tmp_path / "runs.json", 1000.0)
    assert ([i["title"] for i in store.load()], store.profile()) == (["t"], "p")
    assert ats_run_log.load(tmp_path / "runs.json") == [1000.0]


def test_an_unreadable_key_is_not_replaced(tmp_path):
    """A new key stops every address made with the old one."""
    key = QueueStore(tmp_path).key()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "read_text", held_open)
        with pytest.raises(PermissionError):
            QueueStore(tmp_path).key()
    assert QueueStore(tmp_path).key() == key


def test_the_state_file_survives_every_fault():
    """Silent on purpose: the bot carries on with the setting in memory and logs the failure."""
    def save(folder, mode):
        store = RuntimeStore(folder / "s.json")
        store.load()
        store.set_mode(1, mode)

    F.survives_faults(save,
                      lambda d: json.loads((d / "s.json").read_text(encoding="utf-8"))["channel_modes"],
                      lambda rng: tuple(rng.sample(["build", "analyze", "export"], 2)), reports=False)


# ---------------------------------------------------------------- no_leak

def test_code_that_runs_all_day_does_not_keep_memory(tmp_path):
    F.no_leak(lambda keys: ats_service._enrich_map(lambda key: key, keys, 4, 10), fetch_keys,
              uses=50, warm_up=50, allow=64)
    store = QueueStore(tmp_path)
    store.add({"id": "a", "title": "t"})
    F.no_leak(lambda n: store.set_status("a", "applied", str(n)), lambda rng: rng.randint(0, 999),
              uses=50, warm_up=50, allow=64)


def test_the_scheduler_lets_go_of_old_run_times():
    history = scheduling._DurationHistory(window_seconds=0)
    F.no_leak(history.record, lambda rng: rng.random())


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

    def scrape(case):
        error, others = case
        site = job_service._get_site_semaphore("indeed")
        taken = [site.acquire(blocking=False) for _ in range(others)]
        try:
            with job_service._site_scrape_slot("indeed", timeout=0.001):
                if error is not None:
                    raise error
        finally:
            for _ in filter(None, taken):
                site.release()
    F.resources_returned(scrape, lambda: job_service._get_site_semaphore("indeed")._value,
                         lambda rng: (rng.choice([None, ValueError(), TimeoutError()]), rng.choice([0, 100])))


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
               lambda r, t, status: r.store(1).set_status(t, status) is not None,
               lambda m, t, status: t in m and (m.update({t: status}) or True)),
        P.Step("remove", lambda rng: (rng.choice(titles),), lambda r, t: r.store(1).remove(t),
               lambda m, t: m.pop(t, None) is not None),
    ]

    def make():
        registry = Registry(tmp_path / str(next(folders)), tmp_path / "about.md")  # as the bot reaches a queue
        for title in titles:
            registry.store(1).add({"id": title, "title": title})
        return registry

    T.linearizable(make, lambda: dict.fromkeys(titles, "pending"), steps,
                   agree=lambda r, model: {i["id"]: i["status"] for i in r.store(1).load()} == model, seeds=range(30))


@pytest.mark.xfail(strict=True, raises=P.PropertyFailure,
                   reason="the lock covers one process: an edit saved between another program's read and its "
                          "write is lost, without an error")
def test_multiple_access_to_the_state_file_loses_no_edit(tmp_path):
    """The bot and the MCP server both save it. Each thread here opens its own store, as a program would."""
    files = iter(range(10_000))

    def make():
        path = tmp_path / f"{next(files)}.json"
        RuntimeStore(path).set_mode(1, "build")
        return path

    def edit(path, channel, inside):
        store = RuntimeStore(path)
        store.load()
        store.set_mode(channel, "analyze")

    def saved(path, channels, _):
        modes = json.loads(path.read_text(encoding="utf-8"))["channel_modes"]
        return set(modes) == {"1", *map(str, channels)}

    T.safe_under_threads(make, edit, lambda rng: [2, 3], holds=saved, threads=2)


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


# --------------------------------------------------------- shared memory

@pytest.mark.parametrize("getter", ["get_scrape_settings", "get_job_settings", "get_reddit_settings"])
def test_changing_settings_you_were_given_changes_nobody_elses(tmp_path, getter):
    def vandalise(store, channel):
        settings = getattr(store, getter)(channel)
        for value in settings.values():
            if isinstance(value, list):
                value.append("planted")
        settings["planted"] = True

    def look(store, channel):
        return getattr(store, getter)(channel)

    channel = lambda rng: (rng.randint(1, 3),)  # noqa: E731

    def make():  # channel 1 has settings of its own, the others only the defaults
        store = RuntimeStore(tmp_path / "s.json")
        store.channel_job_settings[1] = {"sites": ["indeed"], "role_filters": ["ml"], "exclusion_terms": ["senior"]}
        store.channel_reddit_settings[1] = {"subreddits": ["pics"]}
        store.channel_scrape_settings[1] = {"max_pages": 2}
        return store

    before = {n: json.loads(json.dumps(look(make(), n))) for n in (1, 2, 3)}
    P.stateful(make, lambda: before, [
        P.Step("look", channel, look, lambda seen, n: seen[n]),
        P.Step("change what it returned", channel, vandalise, lambda seen, n: None)], seeds=range(20))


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
