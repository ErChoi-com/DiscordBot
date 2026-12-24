"""The apply queues and their endpoints, driven over real HTTP."""
from __future__ import annotations

import asyncio
import json
import random
import re
import socket
import sys
import subprocess
from itertools import count
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp.test_utils import TestClient, TestServer

from services import apply_endpoint, apply_kit, apply_queue, quick_tunnel
from services.apply_queue import Registry, _Lockout, build_app

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quality import properties as P  # noqa: E402

ABOUT = "# About\n\n```json autofill\n{\"secret_block\": true}\n```\n\n## Contact\n- Name: Test Person\n- Phone: SECRET-MARKER-9137\n"
WATCHER_A, WATCHER_B = 1111, 2222


def _registry(tmp_path: Path) -> Registry:
    about = tmp_path / "about_me.md"
    about.write_text(ABOUT, encoding="utf-8")
    registry = Registry(tmp_path / "queue", about)
    for channel in (WATCHER_A, WATCHER_B):
        registry.store(channel).set_enabled(True)
    return registry


def _run(tmp_path: Path, body) -> None:  # type: ignore[no-untyped-def]
    registry = _registry(tmp_path)

    async def main() -> None:
        async with TestClient(TestServer(build_app(registry))) as client:
            await body(client, registry)

    asyncio.run(main())


def test_each_watcher_key_opens_only_its_own_queue(tmp_path: Path) -> None:
    async def body(client: TestClient, registry: Registry) -> None:
        a, b = registry.store(WATCHER_A), registry.store(WATCHER_B)
        a.add({"posting_url": "https://x.test/a", "apply_url": "https://x.test/a", "title": "Job For A"})
        b.add({"posting_url": "https://x.test/b", "apply_url": "https://x.test/b", "title": "Job For B"})
        assert a.key() != b.key()
        page_a = await (await client.get(f"/q/{a.key()}/jobs.json")).text()
        page_b = await (await client.get(f"/q/{b.key()}/jobs.json")).text()
        assert "Job For A" in page_a and "Job For B" not in page_a
        assert "Job For B" in page_b and "Job For A" not in page_b
        job_b = b.load()[0]["id"]
        assert (await client.get(f"/q/{a.key()}/job/{job_b}.json")).status == 404  # A's key can't reach B's jobs
        assert f"{job_b}.json" not in await (await client.get(f"/q/{a.key()}/job/")).text()
    _run(tmp_path, body)


def test_a_watcher_turned_off_stops_answering_while_others_keep_going(tmp_path: Path) -> None:
    async def body(client: TestClient, registry: Registry) -> None:
        a, b = registry.store(WATCHER_A), registry.store(WATCHER_B)
        a.set_enabled(False)
        assert (await client.get(f"/q/{a.key()}/")).status == 404
        assert (await client.get(f"/q/{b.key()}/")).status == 200
    _run(tmp_path, body)


def test_regenerating_one_watchers_key_leaves_the_others(tmp_path: Path) -> None:
    async def body(client: TestClient, registry: Registry) -> None:
        a, b = registry.store(WATCHER_A), registry.store(WATCHER_B)
        old_a, key_b = a.key(), b.key()
        new_a = a.regenerate_key()
        assert new_a != old_a and len(new_a) >= 40
        assert (await client.get(f"/q/{old_a}/")).status == 404
        assert (await client.get(f"/q/{new_a}/")).status == 200
        assert (await client.get(f"/q/{key_b}/")).status == 200
    _run(tmp_path, body)


def test_wrong_keys_lock_the_visitor_out(tmp_path: Path) -> None:
    async def body(client: TestClient, registry: Registry) -> None:
        key = registry.store(WATCHER_A).key()
        for _ in range(_Lockout.MAX_MISSES - 1):
            assert (await client.get("/q/not-the-key/", headers={"CF-Connecting-IP": "203.0.113.9"})).status == 404
        assert (await client.get(f"/q/{key}/", headers={"CF-Connecting-IP": "203.0.113.9"})).status == 200
        await client.get("/anything", headers={"CF-Connecting-IP": "203.0.113.9"})  # the 8th miss
        assert (await client.get(f"/q/{key}/", headers={"CF-Connecting-IP": "203.0.113.9"})).status == 429
        assert (await client.get(f"/q/{key}/", headers={"CF-Connecting-IP": "198.51.100.4"})).status == 200
    _run(tmp_path, body)


def test_folders_are_plain_listings_and_status_writes_back(tmp_path: Path) -> None:
    async def body(client: TestClient, registry: Registry) -> None:
        store = registry.store(WATCHER_A)
        job = store.add({"posting_url": "https://x.test/p/1", "apply_url": "https://x.test/apply/1",
                         "title": "Firmware Intern", "company": "Acme", "description": "Write C at https://x.test/doc",
                         "resume_name": "Test_Resume.pdf"})
        store.resume_path(job["id"]).parent.mkdir(parents=True)
        store.resume_path(job["id"]).write_bytes(b"%PDF-1.7 test")
        base = f"/q/{store.key()}"

        for root in (base, f"{base}/"):
            index = await client.get(root)
            assert index.content_type == "text/plain" and index.headers["X-Robots-Tag"].startswith("noindex")
            assert "default-src 'none'" in index.headers["Content-Security-Policy"]
            # The whole tree, like a file browser's, names only (no .muse folder in this test).
            assert await index.text() == f"jobs.json\njob/\n  {job['id']}.json\nmuse/\nkit\n"
        for folder in (f"{base}/job", f"{base}/job/"):
            assert await (await client.get(folder)).text() == f"{job['id']}.json\n"

        # A browser asks for HTML and gets the same tree as bare links to click through.
        browser = {"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}
        tree = await (await client.get(f"{base}/", headers=browser)).text()
        assert f"<a href='{base}/job/'>job/</a>" in tree and f"  <a href='{base}/job/{job['id']}.json'>" in tree
        assert "<style" not in tree and "<script" not in tree and "../" not in tree  # the root has no parent
        folder = await (await client.get(f"{base}/job/", headers=browser)).text()
        assert f"<a href='{base}/'>../</a>" in folder and f"<a href='{base}/job/{job['id']}.json'>" in folder

        pdf = await client.get(f"{base}/resume/{job['id']}.pdf")
        assert pdf.status == 200 and await pdf.read() == b"%PDF-1.7 test"

    _run(tmp_path, body)


def test_the_queue_takes_no_status_and_shows_none(tmp_path: Path) -> None:
    """The agent keeps its own statuses: the endpoint never writes one and
    never shows the bot's own."""
    async def body(client: TestClient, registry: Registry) -> None:
        store = registry.store(WATCHER_A)
        job = store.add({"posting_url": "https://x.test/p/2", "apply_url": "https://x.test/apply/2", "title": "Intern"})
        store.set_status(job["id"], "skipped", "by hand")  # the bot's own bookkeeping
        base = f"/q/{store.key()}"
        for sent in (dict(json={"status": "applied"}), dict(data={"status": "applied"})):
            assert (await client.post(f"{base}/status/{job['id']}", **sent)).status in (404, 405)
        assert store.get(job["id"])["status"] == "skipped"  # untouched
        for url in (f"{base}/jobs.json", f"{base}/job/{job['id']}.json"):
            text = await (await client.get(url)).text()
            assert "status" not in text and "skipped" not in text and "by hand" not in text
    _run(tmp_path, body)


def test_jobs_json_is_a_small_index_and_each_posting_opens_in_full(tmp_path: Path) -> None:
    async def body(client: TestClient, registry: Registry) -> None:
        store = registry.store(WATCHER_A)
        text = "Long posting text. " * 500
        done = store.add({"posting_url": "https://x.test/p/1", "apply_url": "https://x.test/a/1", "title": "Old",
                          "company": "Acme", "location": "Toronto", "description": text})
        store.set_status(done["id"], "applied")
        new = store.add({"posting_url": "https://x.test/p/2", "apply_url": "https://x.test/a/2", "title": "New",
                         "company": "Beta", "location": "Markham", "description": text, "discord_url": "https://d.test"})
        base = f"/q/{store.key()}"

        sent = await client.get(f"{base}/jobs.json")
        index = await sent.json()
        assert [i["title"] for i in index] == ["Old", "New"]  # queue order: status sorts nothing
        assert set(index[0]) == {"id", "title", "company", "location", "updated", "page"}
        assert len(await sent.read()) < 1000 and "Long posting text" not in await sent.text()
        # The same answer every time: no filter, and a stale ?status= is ignored, not an error.
        assert await (await client.get(f"{base}/jobs.json?status=pending")).json() == index

        full = await (await client.get(index[1]["page"])).json()
        assert full["description"] == text and full["apply_url"] == "https://x.test/a/2"
        assert full["resume_built"] is False and full["resume"] is None and "discord_url" not in full
        assert full["lint"] == f"{base}/lint/{new['id']}" and "status_url" not in full
        store.resume_path(new["id"]).parent.mkdir(parents=True)
        store.resume_path(new["id"]).write_bytes(b"%PDF-1.7")
        built = await (await client.get(f"{base}/job/{new['id']}.json")).json()
        assert built["resume_built"] is True and built["resume"] == f"{base}/resume/{new['id']}.pdf"
        assert (await client.get(f"{base}/job/nope.json")).status == 404
    _run(tmp_path, body)


def test_muse_serves_the_live_briefs_and_nothing_else_in_the_folder(tmp_path: Path) -> None:
    docs = tmp_path / ".muse"
    docs.mkdir()
    (docs / "rules.md").write_text("# Rules v1\n", encoding="utf-8")
    (docs / "queue-url.txt").write_text("the key", encoding="utf-8")  # not a brief
    (tmp_path / "secret.md").write_text("outside", encoding="utf-8")
    registry = Registry(tmp_path / ".netautomate" / "queue", tmp_path / "about_me.md")
    assert registry.docs == docs  # beside .netautomate by default
    registry.store(WATCHER_A).set_enabled(True)
    base = f"/q/{registry.store(WATCHER_A).key()}"

    async def main() -> None:
        async with TestClient(TestServer(build_app(registry))) as client:
            for folder in (f"{base}/muse", f"{base}/muse/"):
                listed = await client.get(folder)
                assert listed.content_type == "text/plain"
                assert await listed.text() == "rules.md\n"  # queue-url.txt is not a brief
            assert "muse/\n  rules.md\nkit\n" in await (await client.get(f"{base}/")).text()
            served = await client.get(f"{base}/muse/rules.md")
            assert served.content_type == "text/markdown" and await served.text() == "# Rules v1\n"
            (docs / "rules.md").write_text("# Rules v2\n", encoding="utf-8")  # an edit shows on the next read
            assert await (await client.get(f"{base}/muse/rules.md")).text() == "# Rules v2\n"
            for name in ("queue-url.txt", "..%2Fsecret.md", "nope.md"):
                assert (await client.get(f"{base}/muse/{name}")).status == 404
            assert (await client.get("/q/wrong-key/muse/rules.md")).status == 404

    asyncio.run(main())


def test_nothing_is_html_and_nothing_serves_the_applicants_facts(tmp_path: Path) -> None:
    async def body(client: TestClient, registry: Registry) -> None:
        store = registry.store(WATCHER_A)
        base = f"/q/{store.key()}"
        job = store.add({"posting_url": "https://x.test/p/9", "apply_url": "https://x.test/apply/9",
                         "title": "Firmware Intern", "company": "Acme", "description": "Build firmware."})
        # The old HTML pages are gone, not redirected.
        for gone in ("all", f"job/{job['id']}", "about", "about_me.md"):
            assert (await client.get(f"{base}/{gone}")).status == 404
        for url in (f"{base}/", f"{base}/job/", f"{base}/jobs.json", f"{base}/job/{job['id']}.json"):
            answer = await client.get(url)
            text = await answer.text()
            assert answer.status == 200 and answer.content_type != "text/html" and "<" not in text
            for personal in ("Test Person", "secret_block", "SECRET-MARKER-9137"):
                assert personal not in text
    _run(tmp_path, body)

# ── templates: the lockout ───────────────────────────────────────────────────

class _Clocked:
    """The guard's view of a lockout: one clock, and each request either a
    wrong address (a miss) or a right one."""

    def __init__(self) -> None:
        self.lock, self.t = _Lockout(), 0.0

    def request(self, ip: str, wrong: bool) -> int:
        if self.lock.blocked(ip, self.t):
            return 429
        if wrong:
            self.lock.miss(ip, self.t)
            return 404
        return 200

    def wait(self, seconds: float) -> None:
        self.t += seconds


class _LockoutModel:
    """The rule as the docstring states it: MAX_MISSES wrong addresses within
    WINDOW seconds earn BLOCK seconds of 429; a block counts from the miss
    that earned it and ends exactly BLOCK later. Few addresses, so the
    table-size limit never applies here."""

    def __init__(self) -> None:
        self.t = 0.0
        self.misses: dict[str, list[float]] = {}
        self.until: dict[str, float] = {}

    def request(self, ip: str, wrong: bool) -> int:
        if self.t < self.until.get(ip, float("-inf")):
            return 429
        if not wrong:
            return 200
        window = [m for m in self.misses.get(ip, []) if self.t - m < _Lockout.WINDOW] + [self.t]
        if len(window) >= _Lockout.MAX_MISSES:
            self.until[ip], self.misses[ip] = self.t + _Lockout.BLOCK, []
        else:
            self.misses[ip] = window
        return 404

    def wait(self, seconds: float) -> None:
        self.t += seconds


def test_any_mix_of_requests_and_waits_is_locked_out_as_the_rule_says() -> None:
    # Waits land exactly on the window and block edges as well as either side of them.
    edges = [0.0, 0.5, _Lockout.WINDOW - 0.5, _Lockout.WINDOW, _Lockout.BLOCK - 0.5, _Lockout.BLOCK]
    request = P.Step("request", lambda rng: (rng.choice(["a", "b"]), rng.random() < 0.85),
                     _Clocked.request, _LockoutModel.request)
    steps = [request, request, request, request,
             P.Step("wait", lambda rng: (rng.choice(edges),), _Clocked.wait, _LockoutModel.wait)]
    P.stateful(_Clocked, _LockoutModel, steps, length=(5, 60))


def test_the_lockout_tracks_every_address_up_to_its_limit_and_no_more() -> None:
    def tracked(n: int) -> int:
        lock = _Lockout()
        for i in range(n):
            lock.miss(f"10.{i // 65536}.{i // 256 % 256}.{i % 256}", 0.0)
        return len(lock._misses)

    limit = _Lockout.MAX_TRACKED
    P.bounded(tracked, lambda rng: rng.choice([rng.randint(0, 50), limit + rng.randint(-2, 2), limit + 500]),
              lo=lambda n: min(n, limit), hi=lambda n: limit, seeds=range(40))


# ── templates: the server ────────────────────────────────────────────────────

class _Server:
    """The real app behind a real test server, driven from plain functions so
    a template can call it: one event loop for all of a template's cases."""

    def __init__(self, app: Any) -> None:
        self.loop = asyncio.new_event_loop()

        async def start() -> TestClient:
            client = TestClient(TestServer(app))
            await client.start_server()
            return client
        self.client = self.loop.run_until_complete(start())
        self.ips = count()

    def request(self, method: str, path: str, **kwargs: Any) -> tuple[int, str]:
        """(status, body); every request from its own address, so the lockout stays out of the way."""
        n = next(self.ips)
        headers = {"CF-Connecting-IP": f"198.18.{n // 256 % 256}.{n % 256}",
                   **kwargs.pop("headers", {})}

        async def go() -> tuple[int, str]:
            async with self.client.request(method, path, headers=headers, **kwargs) as resp:
                return resp.status, await resp.text()
        return self.loop.run_until_complete(go())

    def close(self) -> None:
        self.loop.run_until_complete(self.client.close())
        self.loop.close()


@pytest.fixture
def server(tmp_path: Path):  # type: ignore[no-untyped-def]
    from aiohttp import web

    async def echo(request: web.Request) -> web.Response:
        return web.Response(text=str(len(await request.read())))

    registry = _registry(tmp_path)
    running = _Server(build_app(registry, extra_routes=[web.post("/q/{token}/echo", echo)]))
    running.registry = registry  # type: ignore[attr-defined]
    yield running
    running.close()


def test_no_path_crashes_the_server(server) -> None:  # type: ignore[no-untyped-def]
    store = server.registry.store(WATCHER_A)
    job = store.add({"posting_url": "https://x.test/p", "title": "P"})
    parts = ["q", store.key(), "", "job", f"{job['id']}.json", "resume", f"{job['id']}.pdf", "muse", "rules.md",
             "jobs.json", "..", "%2e%2e", "x", "q"]

    def get(path: str) -> None:
        status, body = server.request("GET", path)
        if status >= 500:
            raise RuntimeError(f"{path} -> {status} {body[:200]}")

    # A leading "//" is an absolute URL to the test client, which cannot send it as a path.
    P.never_crashes(get, lambda rng: "/" + "/".join(rng.choice(parts) for _ in range(rng.randint(0, 4))).lstrip("/"))


def test_a_body_is_refused_from_64_kib_up(server) -> None:  # type: ignore[no-untyped-def]
    key = server.registry.store(WATCHER_A).key()
    limit = 64 * 1024        # the documented cap; aiohttp refuses a body that reaches it

    def status(size: int) -> int:
        return server.request("POST", f"/q/{key}/echo", data=b"x" * size)[0]

    P.matches_reference(status, lambda size: 413 if size >= limit else 200,
                        lambda rng: rng.choice([rng.randint(0, 2000), limit + rng.randint(-3, 3),
                                                limit + rng.randint(4, 2000)]), seeds=range(40))


def test_with_no_builder_a_resume_is_served_only_once_it_exists(server) -> None:  # type: ignore[no-untyped-def]
    store = server.registry.store(WATCHER_A)

    def status(built: bool) -> int:
        job = store.add({"posting_url": "https://x.test/r", "title": "R"})
        if built:
            store.resume_path(job["id"]).parent.mkdir(parents=True, exist_ok=True)
            store.resume_path(job["id"]).write_bytes(b"%PDF-1.4")
        return server.request("GET", f"/q/{store.key()}/resume/{job['id']}.pdf")[0]

    P.matches_reference(status, lambda built: 200 if built else 404, lambda rng: rng.random() < 0.5, seeds=range(20))


def test_a_browser_listing_shows_every_posting_once_per_line(server) -> None:  # type: ignore[no-untyped-def]
    store = server.registry.store(WATCHER_A)

    def listed(n: int) -> list[str]:
        for item in store.load():
            store.remove(item["id"])
        for i in range(n):
            store.add({"posting_url": f"https://x.test/{i}", "title": f"T{i}"})
        _, body = server.request("GET", f"/q/{store.key()}/job/", headers={"Accept": "text/html"})
        lines = body.split("<pre>", 1)[1].split("</pre>", 1)[0].split("\n")
        return [re.sub(r"<[^>]+>", "", line).strip() for line in lines if line]

    P.nothing_lost(listed, lambda rng: rng.randint(0, 6), seeds=range(15),
                   expected=lambda n: ["../"] + [f"{i['id']}.json" for i in store.load()])


# ── templates: the store ─────────────────────────────────────────────────────

def test_the_watchers_company_and_place_come_off_the_title_when_either_is_known(tmp_path: Path) -> None:
    store = _registry(tmp_path).store(WATCHER_A)
    links = count()

    def case(rng: random.Random) -> dict[str, str]:
        base = rng.choice(["", "Dev", "Firmware Intern", "C++ (Embedded) Dev"])
        suffix = rng.choice(["", " (Acme)", " (Acme, Toronto)", "(Toronto)"])
        return {"base": base, "title": base + suffix, "suffix": suffix,
                "company": rng.choice(["", "Acme"]), "location": rng.choice(["", "Toronto"])}

    def stored(c: dict[str, str]) -> str:
        job = {"link": f"https://x.test/{next(links)}", "title": c["title"],
               "company": c["company"], "location": c["location"]}
        return str(store.add_posting(job)["title"])  # type: ignore[index]

    def rule(c: dict[str, str]) -> str:
        # The watcher folds "(Company, Location)" into the title; a known company
        # or place means the fold is there to undo, unless it is all there is.
        folded = bool(c["company"] or c["location"]) and bool(c["suffix"]) and bool(c["base"])
        return c["base"] if folded else c["title"]

    P.matches_reference(stored, rule, case)


def test_only_numbered_folders_count_as_watchers(tmp_path: Path) -> None:
    roots = count()

    def case(rng: random.Random) -> list[tuple[str, bool]]:
        names = rng.sample(["11", "22", "333", "notes", "4a", "0", "9999", "x1"], rng.randint(0, 8))
        return [(name, rng.random() < 0.7) for name in names]        # (name, is a folder)

    def channels(entries: list[tuple[str, bool]]) -> list[int]:
        root = tmp_path / f"r{next(roots)}"
        root.mkdir()
        for name, folder in entries:
            (root / name).mkdir() if folder else (root / name).write_text("x", encoding="utf-8")
        return Registry(root, tmp_path / "about_me.md").channels()

    P.matches_reference(channels, lambda entries: sorted(int(n) for n, folder in entries if folder and n.isdigit()),
                        case)


def test_adding_a_posting_and_removing_it_leaves_the_queue_as_it_was(tmp_path: Path) -> None:
    roots = count()

    def queues(rng: random.Random) -> tuple[apply_queue.QueueStore, int]:
        store = apply_queue.QueueStore(tmp_path / f"q{next(roots)}")
        for i in range(rng.randint(0, 5)):
            job = store.add({"posting_url": f"https://x.test/{i}", "title": f"T{i}"})
            if rng.random() < 0.5:
                store.set_status(job["id"], rng.choice(apply_queue.STATUSES), note="n")
            if rng.random() < 0.5:
                store.resume_path(job["id"]).parent.mkdir(parents=True, exist_ok=True)
                store.resume_path(job["id"]).write_bytes(b"%PDF")
        store._save(store.load())                  # an empty queue is still a file
        return store, rng.randint(100, 999)

    def add(store: apply_queue.QueueStore, n: int) -> str:
        job = store.add({"posting_url": f"https://x.test/new/{n}", "title": "New"})
        store.resume_path(job["id"]).parent.mkdir(parents=True, exist_ok=True)
        store.resume_path(job["id"]).write_bytes(b"%PDF")
        return str(job["id"])

    def on_disk(store: apply_queue.QueueStore) -> dict[str, bytes]:
        return {p.relative_to(store.root).as_posix(): p.read_bytes() for p in store.root.rglob("*") if p.is_file()}

    P.undoes(add, apply_queue.QueueStore.remove, queues, snapshot=on_disk, seeds=range(60))


class _StoreModel:
    """What a queue promises, kept the plain way: postings in add order with
    their status, note and whether a resume file exists, and whether a key was made."""

    NOTE_CAP = 2000

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.keyed = False

    def add(self, n: int) -> None:
        self.items.append({"title": f"T{n}", "status": "pending", "note": "", "resume": False})

    def remove(self, k: int) -> bool:
        if not self.items:
            return False
        del self.items[k % len(self.items)]
        return True

    def remove_unknown(self) -> bool:
        return False

    def set_status(self, k: int, status: str, note: str) -> str | None:
        if status not in apply_queue.STATUSES:
            raise ValueError(status)
        if not self.items:
            return None
        self.items[k % len(self.items)].update(status=status, note=note.strip()[: self.NOTE_CAP])
        return status

    def build(self, k: int) -> None:
        if self.items:
            self.items[k % len(self.items)]["resume"] = True

    def key(self) -> None:
        self.keyed = True


class _RealStore:
    """The same steps on a real QueueStore, which names postings by random id:
    position k in add order is resolved to the id here."""

    def __init__(self, root: Path) -> None:
        self.store = apply_queue.QueueStore(root)

    def _id(self, k: int) -> str | None:
        items = self.store.load()
        return str(items[k % len(items)]["id"]) if items else None

    def add(self, n: int) -> None:
        self.store.add({"posting_url": f"https://x.test/{n}", "title": f"T{n}"})

    def remove(self, k: int) -> bool:
        job_id = self._id(k)
        return self.store.remove(job_id) if job_id else False

    def remove_unknown(self) -> bool:
        return self.store.remove("no-such-id")

    def set_status(self, k: int, status: str, note: str) -> str | None:
        done = self.store.set_status(self._id(k) or "no-such-id", status, note=note)
        return done["status"] if done else None

    def build(self, k: int) -> None:
        if (job_id := self._id(k)) is not None:
            self.store.resume_path(job_id).parent.mkdir(parents=True, exist_ok=True)
            self.store.resume_path(job_id).write_bytes(b"%PDF")

    def key(self) -> None:
        self.store.key()


def _agree(real: _RealStore, model: _StoreModel) -> None:
    items = real.store.load()
    got = [{"title": i["title"], "status": i["status"], "note": i["note"],
            "resume": real.store.resume_path(i["id"]).exists()} for i in items]
    assert got == model.items
    assert all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", i["updated"]) for i in items), "updated is not a time"
    assert (real.store.current_key() != "") == model.keyed, "a key reported before one was made, or lost"


def test_the_queue_agrees_with_a_plain_list_through_any_sequence_of_writes(tmp_path: Path) -> None:
    """add, remove, set_status (invalid ones too), resume builds and the key, in any
    order, starting from a folder whose parents do not exist yet."""
    roots = count()
    statuses = [*apply_queue.STATUSES, "hired", "", "Applied"]
    notes = ["", "  sent  ", "x" * 1999, " " + "y" * 2100]
    steps = [
        P.Step("add", lambda rng: (rng.randint(0, 99),), _RealStore.add, _StoreModel.add),
        P.Step("remove", lambda rng: (rng.randint(0, 9),), _RealStore.remove, _StoreModel.remove),
        P.Step("remove_unknown", lambda rng: (), _RealStore.remove_unknown, _StoreModel.remove_unknown),
        P.Step("set_status", lambda rng: (rng.randint(0, 9), rng.choice(statuses), rng.choice(notes)),
               _RealStore.set_status, _StoreModel.set_status),
        P.Step("build", lambda rng: (rng.randint(0, 9),), _RealStore.build, _StoreModel.build),
        P.Step("key", lambda rng: (), _RealStore.key, _StoreModel.key),
    ]
    P.stateful(lambda: _RealStore(tmp_path / f"s{next(roots)}" / "not" / "made"), _StoreModel, steps,
               length=(1, 15), seeds=range(60), agree=_agree)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_endpoints_serve_while_any_watcher_is_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The controller with cloudflared absent: a real local server that comes
    up with the first watcher turned on and goes with the last turned off."""
    async def no_tunnel(*_args: object, **_kw: object) -> None:
        return None
    monkeypatch.setattr(quick_tunnel, "open_tunnel", no_tunnel)
    monkeypatch.setenv("APPLY_QUEUE_PORT", str(_free_port()))

    async def main() -> None:
        eps = apply_endpoint.ApplyEndpoints(tmp_path)
        a = await eps.turn_on(WATCHER_A)
        b = await eps.turn_on(WATCHER_B)
        assert a.enabled and not a.tunnel_up and a.address.startswith("http://127.0.0.1:")
        assert a.address != b.address
        assert (tmp_path / ".netautomate" / "queue" / str(WATCHER_A) / "url.txt").read_text().strip() == a.address
        async with aiohttp.ClientSession() as http:
            assert (await http.get(a.address)).status == 200
            await eps.turn_off(WATCHER_A)
            assert (await http.get(a.address)).status == 404
            assert (await http.get(b.address)).status == 200
            await eps.turn_off(WATCHER_B)
            with pytest.raises(aiohttp.ClientConnectionError):
                await http.get(b.address)
        assert apply_endpoint.ApplyEndpoints(tmp_path).registry.enabled_channels() == []

    asyncio.run(main())


def _lock_file(monkeypatch: pytest.MonkeyPatch, locked: Path) -> None:
    """Reading `locked` fails, as while another program holds it open."""
    real = Path.read_text

    def read_text(path: Path, *args: object, **kwargs: object) -> str:
        if path == locked:
            raise PermissionError(13, "planted: in use", str(path))
        return real(path, *args, **kwargs)  # type: ignore[arg-type]
    monkeypatch.setattr(Path, "read_text", read_text)


def test_one_watchers_locked_key_does_not_stop_the_others(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_tunnel(*_args: object, **_kw: object) -> None:
        return None
    monkeypatch.setattr(quick_tunnel, "open_tunnel", no_tunnel)
    monkeypatch.setenv("APPLY_QUEUE_PORT", str(_free_port()))

    async def main() -> None:
        eps = apply_endpoint.ApplyEndpoints(tmp_path)
        await eps.turn_on(WATCHER_A)
        with monkeypatch.context() as patch:
            _lock_file(patch, eps.registry.store(WATCHER_A).root / "key")
            assert (await eps.turn_on(WATCHER_B)).address
            assert (eps.registry.store(WATCHER_B).root / "url.txt").exists()
            status = eps.status(WATCHER_A)
            assert status.enabled and "could not be read" in status.note
        assert eps.status(WATCHER_A).address
        await eps.turn_off(WATCHER_A)
        await eps.turn_off(WATCHER_B)

    asyncio.run(main())


def test_a_build_that_could_not_be_noted_is_done_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from services.resumes import standalone_build

    pdf = tmp_path / "built.pdf"
    pdf.write_bytes(b"%PDF")
    monkeypatch.setattr(standalone_build, "build", lambda *_args: {"status": "ok", "pdf": str(pdf)})
    monkeypatch.setattr(standalone_build, "resume_file_name", lambda _profile: "Name.pdf")
    eps = apply_endpoint.ApplyEndpoints(tmp_path)
    store = eps.registry.store(WATCHER_A)
    store.set_enabled(True, "p")
    item = store.add({"posting_url": "http://a"})
    with monkeypatch.context() as patch:
        _lock_file(patch, store.path)
        with pytest.raises(PermissionError):
            asyncio.run(eps.build_resume(store, item))
    assert asyncio.run(eps.build_resume(store, item)) == ""
    assert store.resume_path(item["id"]).exists() and store.load()[0]["resume_name"] == "Name.pdf"


def test_the_agents_own_resume_is_not_overwritten_while_a_build_is_noted(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from services.resumes import standalone_build

    pdf = tmp_path / "built.pdf"
    pdf.write_bytes(b"the bot's")
    monkeypatch.setattr(standalone_build, "build", lambda *_args: {"status": "ok", "pdf": str(pdf)})
    monkeypatch.setattr(standalone_build, "resume_file_name", lambda _profile: "Name.pdf")
    eps = apply_endpoint.ApplyEndpoints(tmp_path)
    store = eps.registry.store(WATCHER_A)
    store.set_enabled(True, "p")
    item = store.add({"posting_url": "http://a"})
    note = store.update

    def update(job_id: str, **fields: object) -> object:
        store.resume_path(job_id).write_bytes(b"the agent's")
        return note(job_id, **fields)
    monkeypatch.setattr(store, "update", update)
    assert asyncio.run(eps.build_resume(store, item)) == ""
    assert store.resume_path(item["id"]).read_bytes() == b"the agent's"


@pytest.mark.parametrize("command", [["status", "x", "pending"], ["remove", "x"], ["add", "http://a", "--no-resume"]])
def test_the_command_answers_in_json_when_the_queue_is_locked(
        command: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import apply_queue as script

    registry = Registry(tmp_path, tmp_path / "about.md")
    registry.store(WATCHER_A).add({"title": "t"})
    monkeypatch.setattr(script, "REGISTRY", registry)
    monkeypatch.setattr(sys, "argv", ["apply_queue.py", *command, "--channel", str(WATCHER_A)])
    with monkeypatch.context() as patch:
        _lock_file(patch, registry.store(WATCHER_A).path)
        assert script.main() == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"


SHAPED = {  # a job as the watcher shapes and posts it (job_service.shape_job_item)
    "title": "Firmware Intern (Blackline Safety, Kitchener, ON)", "link": "https://ca.indeed.com/viewjob?jk=abc",
    "company": "Blackline Safety", "location": "Kitchener, ON", "date_posted": "2026-11-30",
    "description": "Write embedded C.", "type": "job",
}


def _post(eps: apply_endpoint.ApplyEndpoints, channel: int, job: dict[str, object],
          jump_url: str = "https://discord.com/channels/1/2/3") -> None:
    """What the watcher's send does the moment Discord accepts a post: call
    on_posted from the loop, then go on to change the item (it drops the
    vector), while the queueing finishes in its own task."""
    async def main() -> None:
        eps.on_posted(channel, job, jump_url)
        job.clear()
        await asyncio.gather(*eps._tasks)
    asyncio.run(main())


def test_watcher_posts_are_queued_as_they_go_out_only_while_the_endpoint_is_on(tmp_path: Path) -> None:
    eps = apply_endpoint.ApplyEndpoints(tmp_path)
    store = eps.registry.store(WATCHER_A)
    _post(eps, WATCHER_A, dict(SHAPED))
    assert store.load() == []
    store.set_enabled(True, "someone")
    _post(eps, WATCHER_A, dict(SHAPED))
    _post(eps, WATCHER_A, {"title": "no link"})
    _post(eps, WATCHER_A, dict(SHAPED))  # the same link again
    (entry,) = store.load()
    assert entry["discord_url"] == "https://discord.com/channels/1/2/3"
    assert entry["title"] == "Firmware Intern"  # the Discord suffix is gone
    assert (entry["company"], entry["location"], entry["posted"]) == ("Blackline Safety", "Kitchener, ON", "2026-11-30")
    assert entry["apply_url"] == entry["posting_url"] == SHAPED["link"]
    assert eps.registry.store(WATCHER_B).load() == []  # other watchers' queues are untouched


def test_postings_leave_the_queue_once_the_watcher_would_not_post_them(tmp_path: Path) -> None:
    """The watcher's own criteria (job_service.channel_misfit): a posting
    past its age window, or caught by a setting changed since, leaves with its
    resume, whatever its status (jobs.json lists every posting, so one kept
    for its status would never leave)."""
    from datetime import UTC, datetime

    from watchers.queue_criteria import would_post_again

    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    settings: dict[str, object] = {"hours_old": 24, "keywords": "", "role_filters": [], "exclusion_terms": [],
                                   "location": ""}
    eps = apply_endpoint.ApplyEndpoints(tmp_path)
    store = eps.registry.store(WATCHER_A)
    store.set_enabled(True, "someone")
    eps.use_criteria(lambda channel, jobs: would_post_again(jobs, settings, semantic=False, now=now))
    links = {name: f"https://example.com/{name}" for name in ("fresh", "stale", "acted")}
    _post(eps, WATCHER_A, {**SHAPED, "link": links["fresh"], "date_posted": "2026-12-03T09:00:00Z"})
    _post(eps, WATCHER_A, {**SHAPED, "link": links["stale"], "date_posted": "2026-12-01T09:00:00Z"})
    _post(eps, WATCHER_A, {**SHAPED, "link": links["acted"], "date_posted": "2026-12-01T09:00:00Z"})
    ids = {i["posting_url"]: i["id"] for i in store.load()}
    store.set_status(ids[links["acted"]], "needs_me", "needs a GPA")
    stale_pdf = store.resume_path(ids[links["stale"]])
    stale_pdf.parent.mkdir(parents=True)
    stale_pdf.write_bytes(b"%PDF")

    assert eps.prune(WATCHER_A) == 2  # the stale one and the acted-on one, both past the window
    assert [i["posting_url"] for i in store.load()] == [links["fresh"]]
    assert not stale_pdf.exists()
    assert eps.prune(WATCHER_A) == 0  # nothing else is out of the window

    settings["exclusion_terms"] = ["blackline"]  # the watcher's settings change
    assert eps.prune(WATCHER_A) == 1
    assert store.load() == []


def test_the_semantic_gate_is_asked_again_only_when_the_watchers_settings_change(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A changed field (keywords, threshold) can turn a queued posting away;
    the gate is the watcher's own, holding each source to its threshold, and
    it runs once per settings change, not once a pass."""
    from services import job_service
    from watchers.queue_criteria import QueueCriteria

    calls: list[tuple[list[str], str]] = []

    def gate(items: list[dict[str, object]], settings: dict[str, object]) -> list[dict[str, object]]:
        # What the watcher's gate is handed: the posting's content pieces.
        assert all(item.get(job_service.SEMANTIC_CONTENT_KEY) for item in items)
        calls.append(([str(i["title"]) for i in items], str(settings["keywords"])))
        return [i for i in items if settings["keywords"] == "embedded" and "firmware" in str(i["title"]).lower()]

    monkeypatch.setattr(job_service, "channel_semantic_filter", gate)
    settings: dict[str, object] = {"hours_old": 0, "keywords": "embedded", "role_filters": [],
                                   "exclusion_terms": [], "location": ""}
    eps = apply_endpoint.ApplyEndpoints(tmp_path)
    store = eps.registry.store(WATCHER_A)
    store.set_enabled(True, "someone")
    criteria = QueueCriteria(lambda channel: settings)
    eps.use_criteria(criteria)
    for title, link in (("Firmware Intern", "a"), ("Marketing Intern", "b")):
        _post(eps, WATCHER_A, {**SHAPED, "title": title, "link": f"https://example.com/{link}", "date_posted": "",
                               "sites": ["linkedin"]})
    legacy = store.add({"posting_url": "https://example.com/old", "title": "Sales Intern", "posted": ""})

    assert eps.prune(WATCHER_A) == 1  # first pass after start asks the gate
    assert calls == [(["Firmware Intern", "Marketing Intern"], "embedded")]  # not the one queued without sites
    assert sorted(i["title"] for i in store.load()) == ["Firmware Intern", "Sales Intern"]
    assert "semantic_content" not in json.dumps(store.load())  # the gate's input is never saved

    assert eps.prune(WATCHER_A) == 0
    assert len(calls) == 1  # same settings: the gate is not asked again
    settings["keywords"] = "analog"  # the watcher's field changes
    assert eps.prune(WATCHER_A) == 1
    assert [i["id"] for i in store.load()] == [legacy["id"]]
    assert calls[-1] == (["Firmware Intern"], "analog")


def test_the_prune_loop_runs_on_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(apply_endpoint, "PRUNE_SECONDS", 0.05)
    eps = apply_endpoint.ApplyEndpoints(tmp_path)
    store = eps.registry.store(WATCHER_A)
    store.set_enabled(True, "someone")
    _post(eps, WATCHER_A, dict(SHAPED))
    fits = {"now": True}
    eps.use_criteria(lambda channel, jobs: ["" if fits["now"] else "gone" for _ in jobs])

    async def main() -> None:
        loop = asyncio.create_task(eps._prune_loop())
        await asyncio.sleep(0.15)
        assert len(store.load()) == 1
        fits["now"] = False
        for _ in range(40):
            if not store.load():
                break
            await asyncio.sleep(0.05)
        loop.cancel()

    asyncio.run(main())
    assert store.load() == []


def test_resume_is_built_when_first_opened_and_served_after(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from services.resumes import standalone_build

    calls: list[tuple[str, str, str]] = []

    def fake_build(url: str, profile: str, mode: str, out_dir: Path, name: str, title: str) -> dict[str, object]:
        calls.append((url, profile, name))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / name).write_bytes(b"%PDF-1.7 built")
        return {"status": "ok", "pdf": str(out_dir / name)}

    monkeypatch.setattr(standalone_build, "build", fake_build)
    monkeypatch.setattr(standalone_build, "resume_file_name", lambda profile: "Test_Person_Resume.pdf")
    eps = apply_endpoint.ApplyEndpoints(tmp_path)
    ran_on: list[str] = []

    async def scheduler_run(fn, *args):  # type: ignore[no-untyped-def]
        ran_on.append(fn.__name__)
        return await asyncio.to_thread(fn, *args)

    eps.use_runner(scheduler_run)
    store = eps.registry.store(WATCHER_A)
    store.set_enabled(True, "someone")
    _post(eps, WATCHER_A, dict(SHAPED))
    job = store.load()[0]

    async def main() -> None:
        async with TestClient(TestServer(apply_queue_app(eps))) as client:
            base = f"/q/{store.key()}"
            page = await (await client.get(f"{base}/job/{job['id']}.json")).json()
            assert page["lint"] == f"{base}/lint/{job['id']}"  # the posting points the agent at tailoring its own
            assert not list((store.root / "resumes").glob("*.pdf"))  # and reading it starts no build
            first, second = await asyncio.gather(client.get(f"{base}/resume/{job['id']}.pdf"),
                                                 client.get(f"{base}/resume/{job['id']}.pdf"))
            assert first.status == second.status == 200
            assert await first.read() == b"%PDF-1.7 built"
            assert "Test_Person_Resume.pdf" in first.headers["Content-Disposition"]

    asyncio.run(main())
    assert calls == [(SHAPED["link"], "someone", "Test_Person_Resume.pdf")]  # built once, for both requests
    assert ran_on == ["fake_build"]  # through the scheduler hook


def test_a_failed_build_says_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from services.resumes import standalone_build

    monkeypatch.setattr(standalone_build, "build", lambda *a: {"status": "error", "message": "rewrite: quota"})
    eps = apply_endpoint.ApplyEndpoints(tmp_path)
    store = eps.registry.store(WATCHER_A)
    store.set_enabled(True, "someone")
    _post(eps, WATCHER_A, dict(SHAPED))
    job = store.load()[0]

    async def main() -> None:
        async with TestClient(TestServer(apply_queue_app(eps))) as client:
            failed = await client.get(f"/q/{store.key()}/resume/{job['id']}.pdf")
            assert failed.status == 503 and "rewrite: quota" in await failed.text()

    asyncio.run(main())


def test_a_slow_build_answers_still_building_and_keeps_going(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cloudflare drops responses that take over 100 s, so a long build must
    not hold the request: it answers 202 and finishes in the background."""
    import threading

    from services.resumes import standalone_build

    release = threading.Event()

    def slow_build(url: str, profile: str, mode: str, out_dir: Path, name: str, title: str) -> dict[str, object]:
        release.wait(10)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / name).write_bytes(b"%PDF-1.7 slow")
        return {"status": "ok", "pdf": str(out_dir / name)}

    monkeypatch.setattr(standalone_build, "build", slow_build)
    monkeypatch.setattr(apply_queue, "RESUME_WAIT", 0.2)
    eps = apply_endpoint.ApplyEndpoints(tmp_path)
    store = eps.registry.store(WATCHER_A)
    store.set_enabled(True, "someone")
    _post(eps, WATCHER_A, dict(SHAPED))
    job = store.load()[0]

    async def main() -> None:
        async with TestClient(TestServer(apply_queue_app(eps))) as client:
            url = f"/q/{store.key()}/resume/{job['id']}.pdf"
            waiting = await client.get(url)
            assert waiting.status == 202 and waiting.headers["Retry-After"] == "30"
            assert "still building" in (await waiting.text()).lower()
            release.set()
            for _ in range(50):
                done = await client.get(url)
                if done.status == 200:
                    break
                await asyncio.sleep(0.1)
            assert done.status == 200 and await done.read() == b"%PDF-1.7 slow"

    asyncio.run(main())


def apply_queue_app(eps: apply_endpoint.ApplyEndpoints):  # type: ignore[no-untyped-def]
    return build_app(eps.registry, eps.build_resume, apply_kit.routes(apply_kit.ApplyKit(eps._run_lint)))


def test_an_agents_own_tailored_resume_is_linted_and_becomes_the_resume(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The kit hands out the profile's files; a POSTed .tex is compiled and
    checked, a failing one leaves the posting's resume alone, a clean one
    becomes it, and the bot then never builds one for that posting."""
    from services.resumes import standalone_build, tex_lint

    profiles = tmp_path / "profiles"
    (profiles / "someone").mkdir(parents=True)
    for name, text in (("template.tex", "TEMPLATE"), ("baseinfo.txt", "- Name: Test Person\n- Phone: SECRET-MARKER-9137\n"),
                       ("instructions.txt", "RULES")):
        (profiles / "someone" / name).write_text(text, encoding="utf-8")
    monkeypatch.setattr(standalone_build, "PROFILES", profiles)

    def fake_lint(profile: str, latex: str, title: str) -> tex_lint.LintReport:
        clean = "GOOD" in latex
        return tex_lint.LintReport(ok=clean, problems=[] if clean else ["page underfilled"], pages=1,
                                   pdf=b"%PDF-1.7 " + latex[-4:].encode())

    monkeypatch.setattr(standalone_build, "lint", fake_lint)
    builds: list[str] = []

    def never_build(*args: object) -> dict[str, object]:
        builds.append("built")
        return {"status": "error", "message": "should not build"}

    monkeypatch.setattr(standalone_build, "build", never_build)
    eps = apply_endpoint.ApplyEndpoints(tmp_path)
    store = eps.registry.store(WATCHER_A)
    store.set_enabled(True, "someone")
    _post(eps, WATCHER_A, dict(SHAPED))
    job = store.load()[0]

    async def main() -> None:
        async with TestClient(TestServer(apply_queue_app(eps))) as client:
            base = f"/q/{store.key()}"
            kit = await (await client.get(f"{base}/kit")).json()
            assert (kit["template_tex"], kit["rules"]) == ("TEMPLATE", "RULES")
            assert "facts" not in kit and "SECRET-MARKER-9137" not in json.dumps(kit)  # baseinfo.txt stays private
            assert "do not add experience" in kit["how"]
            assert f"{base}/lint/" in kit["how"]
            assert (await client.post(f"{base}/lint/{job['id']}", data="no document")).status == 400
            doc = "\\begin{document} x \\end{document}"
            bad = await (await client.post(f"{base}/lint/{job['id']}", data=doc + " BAD")).json()
            assert bad["ok"] is False and bad["problems"] == ["page underfilled"] and bad["resume"] is None
            assert not store.resume_path(job["id"]).exists()  # a failing draft is not the resume
            assert await (await client.get(bad["pdf"])).read() == b"%PDF-1.7  BAD"  # but can be looked at
            good = await (await client.post(f"{base}/lint/{job['id']}", data=doc + " GOOD")).json()
            assert good["ok"] is True and good["resume"] == f"{base}/resume/{job['id']}.pdf"
            served = await client.get(good["resume"])
            assert served.status == 200 and await served.read() == b"%PDF-1.7 GOOD"
            assert "Test_Person_Resume.pdf" in served.headers["Content-Disposition"]
            assert (await client.get(f"{base}/lint/../key.pdf")).status == 404

            # No HTML form: GET on the lint address is not a page.
            assert (await client.get(f"{base}/lint/{job['id']}")).status == 405
            assert (await client.get(f"{base}/lint/{job['id']}.pdf")).headers["Content-Type"] == "application/pdf"
            # The .tex in form field "tex" (curl --data-urlencode tex@file) is the same check, answered in JSON.
            sent = await client.post(f"{base}/lint/{job['id']}", data={"tex": doc + " <BAD>"})
            assert sent.content_type == "application/json" and (await sent.json())["ok"] is False
            assert (await client.post(f"{base}/lint/{job['id']}", data={"tex": "no document"})).status == 400
            fixed = await (await client.post(f"{base}/lint/{job['id']}", data={"tex": doc + " GOOD"})).json()
            assert fixed["ok"] is True and fixed["resume"] == f"{base}/resume/{job['id']}.pdf"
            assert (await client.post(f"{base}/lint/not-queued", data=doc)).status == 404

    asyncio.run(main())
    assert builds == []  # the bot built nothing for a posting the agent tailored
    assert store.get(job["id"])["tailored_by"] == "agent"


def test_lint_holds_a_real_compile_to_one_full_page() -> None:
    """The real compile of the real template: the full canonical resume runs
    to two pages, and a bullet said twice is caught before it compiles."""
    from services.resumes import standalone_build, tex_lint

    profile = "xboxsignout._"
    template = standalone_build.resume_kit(profile)["template_tex"]
    if not template:
        pytest.skip("the owner's profile is not on this machine")
    first = tex_lint.bullets(template)[0]
    doubled = template.replace(f"\\item {first}", f"\\item {first}\n\\item {first}", 1)
    report = standalone_build.lint(profile, doubled, "lint test")
    assert report.pdf and report.pdf.startswith(b"%PDF")
    assert report.pages == 2 and any("runs to 2 pages" in p for p in report.problems)
    assert any("two bullets say the same thing" in p for p in report.problems)
    assert report.ok is False


def test_every_new_tunnel_is_published_to_the_permanent_address(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from services import redirect_publish

    published: list[str | None] = []
    monkeypatch.setattr(redirect_publish, "publish", lambda config, host: published.append(host) or "")
    hosts = iter(["https://one-two.trycloudflare.com", "https://three-four.trycloudflare.com"])

    class _Alive:
        def __init__(self, address: str) -> None:
            self.address = address
        def alive(self) -> bool:
            return True
        def stop(self) -> None:
            pass

    async def fake_tunnel(*_a: object, **_k: object) -> _Alive:
        return _Alive(next(hosts))
    monkeypatch.setattr(quick_tunnel, "open_tunnel", fake_tunnel)
    monkeypatch.setenv("APPLY_QUEUE_PORT", str(_free_port()))
    queue = tmp_path / ".netautomate" / "queue"
    queue.mkdir(parents=True)
    (queue / "redirect.json").write_text('{"gist": "abc", "page": "https://site.test/apply/"}', encoding="utf-8")

    async def main() -> None:
        eps = apply_endpoint.ApplyEndpoints(tmp_path)
        first = await eps.turn_on(WATCHER_A, profile="someone")
        key = eps.registry.store(WATCHER_A).key()
        assert first.permanent == f"https://site.test/apply/#{key}"
        assert first.address == f"https://one-two.trycloudflare.com/q/{key}/"
        again = await eps.turn_on(WATCHER_A, fresh_tunnel=True)
        assert again.permanent == first.permanent  # the address handed out never changes
        assert again.address.startswith("https://three-four.trycloudflare.com/")
        await eps.turn_off(WATCHER_A)

    asyncio.run(main())
    assert published == ["https://one-two.trycloudflare.com", "https://three-four.trycloudflare.com", None]


def test_no_redirect_config_means_no_permanent_address(tmp_path: Path) -> None:
    from services import redirect_publish

    assert redirect_publish.load_config(tmp_path) is None
    (tmp_path / "redirect.json").write_text('{"gist": ""}', encoding="utf-8")
    assert redirect_publish.load_config(tmp_path) is None


# -- named tunnel: a fixed host run by the cloudflared service -----------------
def _named_file(base: Path, body: str) -> None:
    queue = base / ".netautomate" / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    (queue / "named_tunnel.json").write_text(body, encoding="utf-8")


def test_named_host_from_env_and_file_is_normalised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APPLY_PUBLIC_URL", raising=False)
    assert quick_tunnel.named_host(tmp_path) == ""  # nothing configured
    _named_file(tmp_path, '{"host": "https://bot.ernestchoi.com/"}')
    assert quick_tunnel.named_host(tmp_path) == "https://bot.ernestchoi.com"
    _named_file(tmp_path, '{"host": "bot.ernestchoi.com"}')
    assert quick_tunnel.named_host(tmp_path) == "https://bot.ernestchoi.com"  # scheme added
    monkeypatch.setenv("APPLY_PUBLIC_URL", " https://env.example.com// ")
    assert quick_tunnel.named_host(tmp_path) == "https://env.example.com"  # env wins over the file
    monkeypatch.delenv("APPLY_PUBLIC_URL")
    _named_file(tmp_path, "not json")
    assert quick_tunnel.named_host(tmp_path) == ""
    _named_file(tmp_path, '["bot.ernestchoi.com"]')
    assert quick_tunnel.named_host(tmp_path) == ""


def _no_process_may_start(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise AssertionError("named mode must not start a process")
    monkeypatch.setattr(quick_tunnel.subprocess, "Popen", refuse)


def test_named_open_tunnel_returns_the_fixed_host_and_starts_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APPLY_PUBLIC_URL", raising=False)
    _named_file(tmp_path, '{"host": "https://bot.ernestchoi.com"}')
    _no_process_may_start(monkeypatch)
    killed: list[int] = []
    monkeypatch.setattr(quick_tunnel, "_kill", killed.append)

    tunnel = asyncio.run(quick_tunnel.open_tunnel(tmp_path, 8765))
    assert tunnel is not None
    assert tunnel.address == "https://bot.ernestchoi.com"
    assert tunnel.process is None and tunnel.alive()
    assert killed == []  # no leftover pid file, nothing to kill


def test_named_open_tunnel_kills_the_leftover_quick_tunnel_and_forgets_its_pid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APPLY_PUBLIC_URL", raising=False)
    _named_file(tmp_path, '{"host": "https://bot.ernestchoi.com"}')
    _no_process_may_start(monkeypatch)
    pid_file = tmp_path / ".netautomate" / "queue" / "tunnel.pid"
    pid_file.write_text("4242", encoding="utf-8")
    killed: list[int] = []
    monkeypatch.setattr(quick_tunnel, "_kill", killed.append)

    tunnel = asyncio.run(quick_tunnel.open_tunnel(tmp_path, 8765))
    assert killed == [4242]
    assert not pid_file.exists()
    assert tunnel is not None and tunnel.address == "https://bot.ernestchoi.com"


def test_kill_spares_the_cloudflared_service_and_non_cloudflared_pids(monkeypatch: pytest.MonkeyPatch) -> None:
    """_kill with the real decision logic and only the OS calls faked: the
    service's own pid is never taskkilled, a stray pid is only killed when
    tasklist says it is a cloudflared."""
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_k: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[0] == "sc":
            return subprocess.CompletedProcess(cmd, 0, "SERVICE_NAME: cloudflared\n        PID                : 24852\n", "")
        if cmd[0] == "tasklist":
            pid = cmd[2].split()[-1]
            return subprocess.CompletedProcess(cmd, 0, f'"cloudflared.exe","{pid}","Services"\n' if pid != "777" else '"notepad.exe","777"\n', "")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(quick_tunnel.subprocess, "run", fake_run)

    quick_tunnel._kill(24852)  # the service
    assert not any(c[0] in ("tasklist", "taskkill") for c in calls)
    quick_tunnel._kill(777)  # a reused pid
    assert not any(c[0] == "taskkill" for c in calls)
    quick_tunnel._kill(31337)  # a leftover quick tunnel
    assert ["taskkill", "/PID", "31337", "/F"] in calls


def test_stopping_a_named_tunnel_changes_nothing(tmp_path: Path) -> None:
    pid_file = tmp_path / "tunnel.pid"
    pid_file.write_text("1234", encoding="utf-8")
    tunnel = quick_tunnel.Tunnel(None, "https://bot.ernestchoi.com", pid_file)
    tunnel.stop()
    assert tunnel.alive()
    assert pid_file.read_text(encoding="utf-8") == "1234"  # not unlinked


def test_without_named_config_open_tunnel_still_uses_a_quick_tunnel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APPLY_PUBLIC_URL", raising=False)
    monkeypatch.setattr(quick_tunnel, "find_cloudflared", lambda _base: "cloudflared-fake.exe")
    monkeypatch.setattr(quick_tunnel, "_kill", lambda _pid: None)
    spawned: list[list[str]] = []

    class _Proc:
        pid = 555
        def poll(self) -> None:
            return None

    def fake_popen(cmd: list[str], stdout: object, **_k: object) -> _Proc:
        spawned.append(cmd)
        stdout.write(b"https://one-two-three.trycloudflare.com\nRegistered tunnel connection\n")  # type: ignore[attr-defined]
        return _Proc()
    monkeypatch.setattr(quick_tunnel.subprocess, "Popen", fake_popen)

    tunnel = asyncio.run(quick_tunnel.open_tunnel(tmp_path, 8765, timeout=5))
    assert tunnel is not None and tunnel.address == "https://one-two-three.trycloudflare.com"
    assert spawned and spawned[0][-2:] == ["--url", "http://127.0.0.1:8765"]
    assert (tmp_path / ".netautomate" / "queue" / "tunnel.pid").read_text(encoding="utf-8") == "555"


def test_the_endpoint_serves_the_fixed_host_and_a_new_tunnel_keeps_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ApplyEndpoints end to end with the real open_tunnel in named mode: the
    address is the fixed host, 'New tunnel' gives the same one, turning off
    leaves nothing to stop."""
    from services import redirect_publish

    monkeypatch.delenv("APPLY_PUBLIC_URL", raising=False)
    _named_file(tmp_path, '{"host": "https://bot.ernestchoi.com"}')
    _no_process_may_start(monkeypatch)
    monkeypatch.setattr(quick_tunnel, "_kill", lambda _pid: None)
    published: list[str | None] = []
    monkeypatch.setattr(redirect_publish, "publish", lambda config, host: published.append(host) or "")
    (tmp_path / ".netautomate" / "queue" / "redirect.json").write_text(
        '{"gist": "abc", "page": "https://site.test/apply/"}', encoding="utf-8")
    monkeypatch.setenv("APPLY_QUEUE_PORT", str(_free_port()))

    async def main() -> None:
        eps = apply_endpoint.ApplyEndpoints(tmp_path)
        first = await eps.turn_on(WATCHER_A, profile="someone")
        key = eps.registry.store(WATCHER_A).key()
        assert first.tunnel_up and first.address == f"https://bot.ernestchoi.com/q/{key}/"
        again = await eps.turn_on(WATCHER_A, fresh_tunnel=True)
        assert again.address == first.address and again.tunnel_up
        off = await eps.turn_off(WATCHER_A)
        assert not off.enabled

    asyncio.run(main())
    assert published == ["https://bot.ernestchoi.com", "https://bot.ernestchoi.com", None]
