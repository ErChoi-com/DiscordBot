"""The apply queue: postings waiting for an outside agent (the Muse app) to apply to.

One queue per job watcher: .netautomate/queue/<channel id>/, each with its own
key, so every watcher has its own address that can be turned on, re-keyed or
turned off alone. While a watcher's endpoint is on, every job it posts to
Discord is queued too, as the same event as the post (add_posting), and the
posting's resume is built the first time the agent opens its PDF.
scripts/apply_queue.py adds postings by hand.
services.apply_endpoint runs the one server for all of them, on 127.0.0.1
only, behind one Cloudflare quick tunnel.

Every path sits under /q/<key>/ and the key picks the watcher's queue
(Registry.by_key); anything else is a 404, so the address is the lock. A key is
32 random bytes, and regenerate_key() replaces it, which kills every address
given out before. Only an enabled queue answers. An address that keeps
guessing wrong keys is locked out (_Lockout). Nothing is HTML: the agent
reads with curl, so a folder is a plain-text listing, one entry per line (a
browser gets the same lines as bare links), and every file is JSON, Markdown
or PDF. The workflow itself is in the briefs (/muse), not in these pages. The
agent keeps its own record of what it did with each posting: the queue only
serves postings, and the one thing it takes from the agent is a .tex to lint
(apply_kit).

    GET  /q/<k>/                 the whole tree, names only: jobs.json, job/<id>.json, muse/<name>.md, kit
    GET  /q/<k>/jobs.json        the index (IndexEntry per posting), in queue order
    GET  /q/<k>/job/             one <id>.json per line
    GET  /q/<k>/job/<id>.json    one posting in full, with its resume state
    GET  /q/<k>/resume/<id>.pdf  that posting's resume
    GET  /q/<k>/muse/            the agent's briefs (Registry.docs, .muse/*.md), one name per line
    GET  /q/<k>/muse/<name>.md   one brief, read live, so this folder is the only copy
"""
from __future__ import annotations

import asyncio
import hmac
import html
import json
import os
import re
import secrets
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from collections.abc import Callable, Coroutine, Sequence
from typing import Any, Literal, TypedDict, TypeGuard, get_args

from aiohttp import web

from state.store import write_text_atomic

#: A posting's status on the bot's side: set only by hand (scripts/apply_queue.py), and
#: drop_misfits keeps anything not pending. The endpoint neither shows nor takes it: the
#: applying agent keeps its own statuses. A Literal, so a status nobody defined ("blocked")
#: is a type error where it is written, not a ValueError when it is first used.
Status = Literal["pending", "applied", "needs_me", "skipped", "failed"]
STATUSES: tuple[Status, ...] = get_args(Status)


def is_status(value: str) -> TypeGuard[Status]:
    return value in STATUSES


class IndexEntry(TypedDict):
    """One posting in jobs.json. The applying agent's poller reads id, title, company and
    location; everything else (the description above all) is in job/<id>.json. Adding a
    field here is the only way to add one to the index, and mypy holds as_json to it."""

    id: str
    title: str
    company: str
    location: str
    updated: str
    page: str
#: Fields job/<id>.json leaves out: the bot's own bookkeeping, not the posting.
_PRIVATE_FIELDS = ("sites", "discord_url", "status", "note")
#: A brief /muse serves: a plain Markdown file name, so no path and nothing else in the folder.
_DOC_NAME = re.compile(r"[\w-]+\.md")
_HEADERS = {"X-Robots-Tag": "noindex, nofollow", "Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_text(path: Path) -> str:
    """The file's text, "" when there is none. A file that is there but cannot be read raises:
    taken for an empty one, the next save would replace it."""
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


class QueueStore:
    """queue.json under `root` (.netautomate/queue/<channel id>), with each
    posting's resume at resumes/<id>.pdf. Writes replace the whole file atomically; the lock
    covers this process (the bot's own writes), and scripts/apply_queue.py
    only appends while the bot reads."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / "queue.json"
        self._lock = threading.RLock()  # add_posting holds it around add

    def key(self) -> str:
        """This queue's key, made on first use."""
        return _read_text(self.root / "key").strip() or self.regenerate_key()

    def current_key(self) -> str:
        """The key, or "" when none has been made (never creates one)."""
        try:
            return (self.root / "key").read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def _settings_to_change(self) -> dict[str, Any]:
        try:
            settings = json.loads(_read_text(self.root / "endpoint.json"))
        except ValueError:
            return {}
        return settings if isinstance(settings, dict) else {}

    def _settings(self) -> dict[str, Any]:
        try:
            return self._settings_to_change()
        except OSError:
            return {}

    def enabled(self) -> bool:
        return bool(self._settings().get("enabled"))

    def profile(self) -> str:
        """The resume profile (resumes_cache folder) this queue's resumes are built from."""
        return str(self._settings().get("profile") or "")

    def set_enabled(self, enabled: bool, profile: str = "") -> None:
        settings = {**self._settings_to_change(), "enabled": enabled}
        if profile:
            settings["profile"] = profile
        self.root.mkdir(parents=True, exist_ok=True)
        write_text_atomic(self.root / "endpoint.json", json.dumps(settings))

    def regenerate_key(self) -> str:
        """A new key; every address made with the old one stops working at once."""
        self.root.mkdir(parents=True, exist_ok=True)
        key = secrets.token_urlsafe(32)
        tmp = self.root / "key.tmp"
        tmp.write_text(key, encoding="utf-8")
        os.replace(tmp, self.root / "key")
        return key

    def resume_path(self, job_id: str) -> Path:
        return self.root / "resumes" / f"{job_id}.pdf"

    def load(self) -> list[dict[str, Any]]:
        try:
            return self._load_to_change()
        except OSError:
            return []

    def _load_to_change(self) -> list[dict[str, Any]]:
        try:
            items = json.loads(_read_text(self.path))
        except ValueError:
            return []
        return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []

    def _save(self, items: list[dict[str, Any]]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def get(self, job_id: str) -> dict[str, Any] | None:
        return next((i for i in self.load() if i.get("id") == job_id), None)

    def find_url(self, url: str) -> dict[str, Any] | None:
        """The posting queued under `url`. Raises when the queue cannot be read: "not queued" would be a guess."""
        return next((i for i in self._load_to_change() if url in (i.get("posting_url"), i.get("apply_url"))), None)

    def add(self, item: dict[str, Any]) -> dict[str, Any]:
        """Append `item` as a new pending posting and return it with its id."""
        with self._lock:
            items = self._load_to_change()
            entry = {"id": secrets.token_hex(4), "status": "pending", "note": "", "added": now(), **item}
            entry["updated"] = entry["added"]
            items.append(entry)
            self._save(items)
            return entry

    def add_posting(self, job: dict[str, Any], discord_url: str = "") -> dict[str, Any] | None:
        """Queue a job as the watcher shaped it (job_service.shape_job_item),
        with the Discord post it went out as; None when its link is already
        queued or it has none."""
        url = str(job.get("link") or "").strip()
        if not url:
            return None
        company = str(job.get("company_name") or job.get("company") or "")
        location = str(job.get("location") or "")
        title = str(job.get("title") or "")
        # The watcher folds "(Company, Location)" into the title for Discord.
        if company or location:
            title = re.sub(r"\s*\([^)]*\)\s*$", "", title) or title
        entry = {
            "posting_url": url, "apply_url": str(job.get("apply_link") or url), "title": title,
            "company": company, "location": location, "posted": str(job.get("date_posted") or ""),
            "description": str(job.get("description") or ""), "notes": "", "discord_url": discord_url,
            # Which threshold the semantic gate holds it to when it is re-judged.
            "sites": [str(s) for s in job.get("sites") or []],
        }
        with self._lock:  # posts go out together, and the same link must not get in twice
            return None if self.find_url(url) else self.add(entry)

    def drop_misfits(self, misfits: Callable[[list[dict[str, Any]]], list[str]]) -> list[dict[str, Any]]:
        """Remove the postings `misfits` gives a reason for (one reason per
        posting, "" to keep it), with their resumes, and return them. Whatever
        their status: jobs.json lists every posting and the agent keeps its own
        record of what it did, so one kept for its status never left.

        `misfits` may take seconds (a model call), so it runs outside the lock;
        a posting updated meanwhile is kept until the next pass."""
        judged = self.load()
        reasons = misfits(judged) if judged else []
        gone = {(i.get("id"), i.get("updated")) for i, why in zip(judged, reasons, strict=True) if why}
        if not gone:
            return []
        with self._lock:
            items = self._load_to_change()
            dropped = [i for i in items if (i.get("id"), i.get("updated")) in gone]
            if not dropped:
                return []
            self._save([i for i in items if i not in dropped])
        for item in dropped:
            self.resume_path(str(item.get("id"))).unlink(missing_ok=True)
        return dropped

    def remove(self, job_id: str) -> bool:
        with self._lock:
            items = self._load_to_change()
            kept = [i for i in items if i.get("id") != job_id]
            if len(kept) == len(items):
                return False
            self._save(kept)
            self.resume_path(job_id).unlink(missing_ok=True)
            return True

    def set_status(self, job_id: str, status: str, note: str = "") -> dict[str, Any] | None:
        if not is_status(status):
            raise ValueError(f"status must be one of {', '.join(STATUSES)}")
        return self.update(job_id, status=status, note=note.strip()[:2000])

    def update(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        with self._lock:
            items = self._load_to_change()
            for item in items:
                if item.get("id") == job_id:
                    item.update(fields, updated=now())
                    self._save(items)
                    return item
        return None


class Registry:
    """Every watcher's queue under `root` (.netautomate/queue)."""

    def __init__(self, root: Path, default_about: Path, docs: Path | None = None) -> None:
        self.root = root
        self.default_about = default_about
        #: The applying agent's briefs (.muse/*.md beside .netautomate), served at /muse: the one
        #: copy both sides read, so they hold no personal data and no key.
        self.docs = docs if docs is not None else root.parent.parent / ".muse"
        self._lock = threading.Lock()
        self._stores: dict[int, QueueStore] = {}  # quality: allow QD004 (bounded: one per watcher)

    def store(self, channel_id: int | str) -> QueueStore:
        # One handle per watcher: its lock is what keeps writes from the bot's
        # threads apart, and it guards nothing when each caller has its own.
        channel = int(channel_id)
        with self._lock:
            if channel not in self._stores:
                self._stores[channel] = QueueStore(self.root / str(channel))
            return self._stores[channel]

    def channels(self) -> list[int]:
        if not self.root.is_dir():
            return []
        return sorted(int(p.name) for p in self.root.iterdir() if p.is_dir() and p.name.isdigit())

    def enabled_channels(self) -> list[int]:
        return [c for c in self.channels() if self.store(c).enabled()]

    def by_key(self, key: str) -> QueueStore | None:
        """The enabled queue whose key is `key`. Every key is compared, each in
        constant time, so the time taken doesn't say which one matched."""
        found = None
        for channel in self.channels():
            store = self.store(channel)
            current = store.current_key()
            if current and hmac.compare_digest(key.encode(), current.encode()) and store.enabled():
                found = store
        return found


# -- listings ----------------------------------------------------------------

def _listing(request: web.Request, folder: str, paths: Sequence[str]) -> web.Response:
    """A folder, the way a plain file server shows one. *paths* are relative
    to *folder* ("" for the root, else "job/" or "muse/"); a path inside a
    subfolder is indented under it by its name alone. A script gets plain
    text, one name per line; a browser (it asks for text/html) gets the same
    lines as bare links to click through, with ../ to go back up."""
    def name(path: str) -> str:
        return path.rstrip("/").rsplit("/", 1)[-1] + ("/" if path.endswith("/") else "")

    def indent(path: str) -> str:
        return "  " * path.rstrip("/").count("/")

    if "text/html" not in request.headers.get("Accept", ""):
        return web.Response(text="".join(f"{indent(p)}{name(p)}\n" for p in paths), content_type="text/plain",
                            charset="utf-8", headers=_HEADERS)
    here = f"/q/{request.match_info.get('token', '')}/{folder}"
    links = ([f"<a href='{html.escape(here.rsplit('/', 2)[0])}/'>../</a>"] if folder else []) + [
        f"{indent(p)}<a href='{html.escape(here + p)}'>{html.escape(name(p))}</a>" for p in paths]
    body = f"<!doctype html><meta charset='utf-8'><title>/{folder}</title><pre>{chr(10).join(links)}</pre>"
    return web.Response(text=body, content_type="text/html", charset="utf-8", headers=_HEADERS)


class _Lockout:
    """Addresses that asked for MAX_MISSES wrong paths within WINDOW seconds
    get 429 for BLOCK seconds. Everything is pruned as it ages out, and past
    MAX_TRACKED addresses the oldest record goes, so a flood of addresses
    can't grow it without bound."""

    MAX_MISSES, WINDOW, BLOCK, MAX_TRACKED = 8, 600.0, 1800.0, 4096

    def __init__(self) -> None:
        self._misses: dict[str, list[float]] = {}
        self._blocked: dict[str, float] = {}

    def blocked(self, ip: str, at: float) -> bool:
        until = self._blocked.get(ip)
        if until is not None and until <= at:
            del self._blocked[ip]
            return False
        return until is not None

    def miss(self, ip: str, at: float) -> None:
        recent = [t for t in self._misses.pop(ip, []) if at - t < self.WINDOW] + [at]
        if len(recent) >= self.MAX_MISSES:
            self._blocked[ip] = at + self.BLOCK
        else:
            self._misses[ip] = recent
        for table in (self._misses, self._blocked):
            while len(table) > self.MAX_TRACKED:
                del table[next(iter(table))]


def _client_ip(request: web.Request) -> str:
    # The server listens on 127.0.0.1 only, so outside traffic arrives through
    # cloudflared, which sets CF-Connecting-IP to the real visitor.
    return request.headers.get("CF-Connecting-IP") or request.remote or "?"


_SECURITY = {
    **_HEADERS, "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; "
                               "frame-ancestors 'none'; base-uri 'none'",
}


def _guard(registry: Registry, lockout: _Lockout) -> Any:
    @web.middleware
    async def guard(request: web.Request, handler: Any) -> web.StreamResponse:
        ip, at = _client_ip(request), time.monotonic()
        if lockout.blocked(ip, at):
            return web.Response(status=429, text="Too many wrong addresses. Try later.", headers=_SECURITY)
        parts = request.path.split("/")
        store = registry.by_key(parts[2]) if len(parts) > 2 and parts[1] == "q" else None
        if store is None or request.method not in ("GET", "HEAD", "POST"):
            lockout.miss(ip, at)
            return web.Response(status=404, text="Not found", headers=_SECURITY)
        request["store"] = store
        try:
            response = await handler(request)
        except web.HTTPException as exc:
            exc.headers.update(_SECURITY)
            raise
        response.headers.update(_SECURITY)
        return response
    return guard


def request_store(request: web.Request) -> QueueStore:
    """The queue the request's key opened (set by the guard middleware)."""
    store: QueueStore = request["store"]
    return store


_store = request_store
#: Headers on every answer (no indexing, no caching, no referrer).
HEADERS = _HEADERS


#: How long a resume request waits on a build before answering "still
#: building". Cloudflare drops a response the origin takes over 100 s on, and a
#: build takes one to three minutes, so the request never waits for all of it; and
#: agents' fetch tools give up sooner than that (and some will not retry).
RESUME_WAIT = 8.0
#: The retry hint on a "still building" answer.
RESUME_RETRY = 30


class _Handlers:
    def __init__(self, registry: Registry, build_resume: ResumeBuilder | None) -> None:
        self.registry = registry
        self.build_resume = build_resume
        # Builds in progress, by resume path. A build outlives the request that
        # started it, so an agent can come back for the PDF.
        self._building: dict[Path, asyncio.Task[str]] = {}

    def _start_build(self, store: QueueStore, item: dict[str, Any]) -> asyncio.Task[str] | None:
        """The build of this posting's resume, started if none is running;
        None when it is built already or there is no builder."""
        path = store.resume_path(item["id"])
        if self.build_resume is None or path.exists():
            return None
        task = self._building.get(path)
        if task is None:
            task = asyncio.create_task(self.build_resume(store, item))
            self._building[path] = task
            # A finished build leaves the map: success leaves the file, and a
            # failure is reported once, to the request that waits on it, and
            # retried on the next one.
            task.add_done_callback(lambda _done: self._building.pop(path, None))
        return task

    @staticmethod
    def _check(request: web.Request) -> str:
        """The base path for links (the guard middleware has checked the key)."""
        return f"/q/{request.match_info.get('token', '')}"

    @staticmethod
    def _item(request: web.Request) -> dict[str, Any]:
        item = _store(request).get(request.match_info.get("job_id", ""))
        if item is None:
            raise web.HTTPNotFound()
        return item

    def _job_files(self, request: web.Request) -> list[str]:
        return [f"{i['id']}.json" for i in _store(request).load()]

    async def index(self, request: web.Request) -> web.Response:
        """The whole tree, names only, a folder's files indented under it.
        How to work it is in the briefs (muse/)."""
        self._check(request)
        return _listing(request, "", ["jobs.json", "job/", *(f"job/{f}" for f in self._job_files(request)),
                                      "muse/", *(f"muse/{f}" for f in self._docs()), "kit"])

    async def job_folder(self, request: web.Request) -> web.Response:
        """Every posting's file, in queue order: what is in each is in jobs.json."""
        self._check(request)
        return _listing(request, "job/", self._job_files(request))

    async def resume(self, request: web.Request) -> web.StreamResponse:
        self._check(request)
        item = self._item(request)
        path = _store(request).resume_path(item["id"])
        task = self._start_build(_store(request), item)
        if task is not None:
            try:
                problem = await asyncio.wait_for(asyncio.shield(task), RESUME_WAIT)
            except TimeoutError:
                return _building_page(request.path)
            if problem:
                raise web.HTTPServiceUnavailable(text=f"The resume could not be built: {problem}")
            item = self._item(request)  # the build recorded the file's name
        if not path.exists():
            raise web.HTTPNotFound()
        name = re.sub(r"[^\w.-]", "_", str(item.get("resume_name") or "resume.pdf"))
        return web.FileResponse(path, headers={**_HEADERS, "Content-Type": "application/pdf",
                                               "Content-Disposition": f"inline; filename={name}"})

    async def as_json(self, request: web.Request) -> web.Response:
        """The index: a few small fields per posting, in queue order, the same
        answer every time (no filters). The full posting, description
        included, is one request away at job/<id>.json, so a poller pays for
        the list and an agent opens only what it works."""
        base = self._check(request)
        return web.json_response([_index_entry(i, base) for i in _store(request).load()], headers=_HEADERS)

    async def job_json(self, request: web.Request) -> web.Response:
        """One posting in full, with where its resume stands."""
        base = self._check(request)
        item = self._item(request)
        built = _store(request).resume_path(item["id"]).exists()
        fields = {k: v for k, v in item.items() if k not in _PRIVATE_FIELDS}
        return web.json_response({
            **fields, "resume_built": built, "tailored": bool(item.get("tailored_by")),
            "resume": f"{base}/resume/{item['id']}.pdf" if built else None, "lint": f"{base}/lint/{item['id']}",
        }, headers=_HEADERS)

    def _docs(self) -> dict[str, Path]:
        folder = self.registry.docs
        if not folder.is_dir():
            return {}
        return {p.name: p for p in sorted(folder.iterdir()) if p.is_file() and _DOC_NAME.fullmatch(p.name)}

    async def muse_index(self, request: web.Request) -> web.Response:
        """The briefs' folder, read live: one name per line."""
        self._check(request)
        return _listing(request, "muse/", list(self._docs()))

    async def muse_doc(self, request: web.Request) -> web.Response:
        self._check(request)
        path = self._docs().get(request.match_info.get("name", ""))
        if path is None:
            raise web.HTTPNotFound()
        return web.Response(text=path.read_text(encoding="utf-8"), content_type="text/markdown",
                            charset="utf-8", headers=_HEADERS)


def _index_entry(item: dict[str, Any], base: str) -> IndexEntry:
    return IndexEntry(
        id=str(item.get("id", "")), title=str(item.get("title", "")), company=str(item.get("company", "")),
        location=str(item.get("location", "")), updated=str(item.get("updated", "")),
        page=f"{base}/job/{item['id']}.json",
    )


def _building_page(path: str) -> web.Response:
    """202 for a resume still being built: come back after Retry-After."""
    body = (f"Resume still building. GET {path} again in {RESUME_RETRY} seconds; it is a PDF once ready "
            "(usually one to three minutes after it started).\n")
    return web.Response(status=202, text=body, content_type="text/plain", charset="utf-8",
                        headers={**_HEADERS, "Retry-After": str(RESUME_RETRY)})


#: Builds a queued posting's resume into QueueStore.resume_path; returns "" on
#: success, else what went wrong.
ResumeBuilder = Callable[[QueueStore, dict[str, Any]], Coroutine[Any, Any, str]]


def build_app(registry: Registry, build_resume: ResumeBuilder | None = None,
              extra_routes: Sequence[web.RouteDef] = ()) -> web.Application:
    h = _Handlers(registry, build_resume)
    app = web.Application(client_max_size=64 * 1024, middlewares=[_guard(registry, _Lockout())])
    app.add_routes([
        web.get("/q/{token}", h.index), web.get("/q/{token}/", h.index), web.get("/q/{token}/jobs.json", h.as_json),
        web.get("/q/{token}/job", h.job_folder), web.get("/q/{token}/job/", h.job_folder),
        web.get("/q/{token}/job/{job_id}.json", h.job_json), web.get("/q/{token}/resume/{job_id}.pdf", h.resume),
        web.get("/q/{token}/muse", h.muse_index), web.get("/q/{token}/muse/", h.muse_index),
        web.get("/q/{token}/muse/{name}", h.muse_doc), *extra_routes,
    ])
    return app


async def start_server(registry: Registry, port: int, build_resume: ResumeBuilder | None = None,
                       extra_routes: Sequence[web.RouteDef] = ()) -> web.AppRunner:
    """Serve every watcher's queue on 127.0.0.1:`port`."""
    runner = web.AppRunner(build_app(registry, build_resume, extra_routes), access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    return runner
