"""The apply queues' public endpoints: one address per job watcher.

Each watcher's queue (services.apply_queue, .netautomate/queue/<channel id>/)
has its own key, so its address is its own: turned on, re-keyed and turned off
from that watcher's panel (job panel > Advanced > Apply endpoint) without
touching any other. Behind them all is one local server and one Cloudflare
quick tunnel, up while any watcher's endpoint is on; a tunnel per watcher would
be one cloudflared each, and Cloudflare throttles creating them. Whatever is on
comes back when the bot starts (resume_enabled). Each watcher's full address
is also kept in its queue folder as url.txt, for scripts/apply_queue.py.

The watcher queues every job as it posts it while its endpoint is on (on_posted),
and a posting's resume is built the first time the agent opens its PDF
(build_resume), on the bot's scheduler when the bot has handed it one
(use_scheduler), one build at a time.

The hostname changing on every tunnel is what services.redirect_publish
hides: once configured, each watcher also has a permanent address (a redirect
page on the owner's site, plus the key), and every new tunnel is published to
it.

Named mode: when quick_tunnel.named_host is set ($APPLY_PUBLIC_URL or
.netautomate/queue/named_tunnel.json), the address is that fixed host, routed
to the local port by a Cloudflare named tunnel that the `cloudflared` Windows
service runs. The bot starts and stops no cloudflared then (its Tunnel has no
process, so "New tunnel" re-reads the same host rather than minting a random
one), and the host never changes, so the redirect page is optional.

What a quick tunnel gives and doesn't (the fallback without a named host):
traffic reaches this PC only through Cloudflare's edge (HTTPS, their DDoS
absorption, the PC's IP hidden, no open port), but the hostname is random and
changes whenever cloudflared restarts, and there is no Cloudflare-side rule set
(WAF, rate limits, Access) without an account and a domain on Cloudflare. The
keys and the lockout in services.apply_queue are the gate.
"""
from __future__ import annotations

import asyncio
import functools
import os
import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aiohttp import web

from services import quick_tunnel, redirect_publish, scheduler_labels
from services.apply_kit import ApplyKit, routes
from services.apply_queue import QueueStore, Registry, start_server
from services.priority_scheduler import INTERACTIVE, PriorityWorkScheduler

DEFAULT_PORT = 8765
#: What the queue keeps of a posted job (QueueStore.add_posting reads these).
_POSTING_FIELDS = ("link", "apply_link", "title", "company", "company_name", "location", "date_posted", "description",
                   "sites")
#: How often each queue is held to its watcher's current criteria (use_criteria).
PRUNE_SECONDS = 60.0
#: Why each posted job would not be posted again, dedup aside ("" for one that
#: would): (channel id, jobs as the watcher shapes them) -> one reason per job.
Misfits = Callable[[int, list[dict[str, Any]]], list[str]]


@dataclass
class EndpointStatus:
    enabled: bool
    tunnel_up: bool
    address: str  # the watcher's full address with its key, "" when off
    note: str = ""
    permanent: str = ""  # the redirect page's address for this watcher, when one is configured


class ApplyEndpoints:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.registry = Registry(base_dir / ".netautomate" / "queue", base_dir / ".netautomate" / "about_me.md")
        self.port = int(os.getenv("APPLY_QUEUE_PORT", str(DEFAULT_PORT)))
        self._runner: web.AppRunner | None = None
        self._tunnel: quick_tunnel.Tunnel | None = None
        self._tunnel_note = ""
        self._publish_note = ""
        self._lock = asyncio.Lock()
        self._build_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[bool]] = set()  # queueing in flight; each drops itself when done
        self._run_blocking: Callable[..., Awaitable[Any]] = asyncio.to_thread
        self._scheduler: PriorityWorkScheduler | None = None
        self._misfits: Misfits | None = None
        self._pruner: asyncio.Task[None] | None = None

    def use_criteria(self, misfits: Misfits) -> None:
        """Hold each queue to its watcher's criteria: a pending posting leaves
        as soon as `misfits` gives it a reason (checked every PRUNE_SECONDS),
        so the queue only holds what the watcher would post again."""
        self._misfits = misfits

    def prune(self, channel_id: int) -> int:
        """Drop this watcher's pending postings that no longer fit it; how many.
        Blocking (the criteria may call the model): run it off the loop."""
        misfits = self._misfits
        if misfits is None:
            return 0

        def reasons(items: list[dict[str, Any]]) -> list[str]:
            # Back to the watcher's shape: the queue keeps date_posted as "posted".
            # "sites" only where the queue kept it: its absence tells the
            # criteria the posting was queued before that (queue_criteria).
            jobs = [{**{k: item[k] for k in ("title", "company", "location", "description", "sites") if k in item},
                     "date_posted": item.get("posted")} for item in items]
            return misfits(channel_id, jobs)

        dropped = self.registry.store(channel_id).drop_misfits(reasons)
        if dropped:
            print(f"[apply-endpoint] channel {channel_id}: {len(dropped)} posting(s) left the queue, "
                  f"no longer fitting the watcher")
        return len(dropped)

    async def _prune_loop(self) -> None:
        while True:
            for channel in self.registry.enabled_channels():
                try:
                    await asyncio.to_thread(self.prune, channel)
                except Exception as exc:  # one bad pass must not end the loop
                    print(f"[apply-endpoint] pruning channel {channel} failed: {exc}")
            await asyncio.sleep(PRUNE_SECONDS)

    def use_scheduler(self, scheduler: PriorityWorkScheduler) -> None:
        """Run resume builds on the bot's scheduler instead of a bare thread:
        interactive tier, since an agent is waiting on the PDF."""
        def run(fn: Callable[..., Any], *args: Any) -> Awaitable[Any]:
            return scheduler.run(fn, *args, tier=INTERACTIVE, label=scheduler_labels.APPLY_QUEUE_RESUME_BUILD)
        self._run_blocking = run
        self._scheduler = scheduler

    def _run_lint(self, fn: Callable[..., Any], *args: Any) -> Awaitable[Any]:
        """An agent's tailored resume, compiled and checked (apply_kit): seconds,
        and an agent is waiting, so interactive too, under its own label."""
        if self._scheduler is not None:
            return self._scheduler.run(fn, *args, tier=INTERACTIVE, label=scheduler_labels.APPLY_QUEUE_LINT)
        return self._run_blocking(fn, *args)

    def use_runner(self, run: Callable[..., Awaitable[Any]]) -> None:
        """Run resume builds through `run(fn, *args)` (tests)."""
        self._run_blocking = run

    def on_posted(self, channel_id: int, job: dict[str, Any], discord_url: str = "") -> None:
        """A watcher just posted `job` to Discord: queue it too, if this
        watcher's endpoint is on. Called from the send itself (on the loop), so
        the file work goes to a task of its own; a copy of the fields is taken
        now, before the watcher moves on and changes the item."""
        job = {k: job.get(k) for k in _POSTING_FIELDS}
        task = asyncio.get_running_loop().create_task(self.queue_posting(channel_id, job, discord_url))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def queue_posting(self, channel_id: int, job: dict[str, Any], discord_url: str = "") -> bool:
        """Queue one posted job if the watcher's endpoint is on; whether it was
        new. Never raises: the Discord post already went out."""
        store = self.registry.store(channel_id)
        try:
            if not store.enabled():
                return False
            return await asyncio.to_thread(store.add_posting, job, discord_url) is not None
        except Exception as exc:  # the post is out; only the queue copy is lost
            print(f"[apply-endpoint] queueing for channel {channel_id} failed: {exc}")
            return False

    async def build_resume(self, store: QueueStore, item: dict[str, Any]) -> str:
        """Build `item`'s resume into the queue; "" on success, else the problem.
        One build at a time: a second request for the same posting waits, then
        finds the file."""
        from services.resumes.standalone_build import build, resume_file_name

        async with self._build_lock:
            target = store.resume_path(item["id"])
            if target.exists():
                return ""
            profile = store.profile()
            if not profile:
                return "this watcher's endpoint has no resume profile; turn it on again from its panel"
            name = resume_file_name(profile)
            out = store.root / "builds" / item["id"]
            result = await self._run_blocking(build, item.get("posting_url") or item.get("apply_url"), profile,
                                              "normal", out, name, item.get("title") or "")
            if result.get("status") != "ok":
                return str(result.get("message") or "unknown error")[:300]
            if target.exists():  # the agent tailored and passed its own meanwhile (apply_kit): keep it
                return ""
            target.parent.mkdir(parents=True, exist_ok=True)
            # The entry first: once the file is there, a retry no longer gets this far.
            await asyncio.to_thread(store.update, item["id"], resume_name=name)
            if not target.exists():  # the agent's own may have come during that wait
                shutil.copyfile(result["pdf"], target)
            return ""

    def _host(self) -> str:
        if self._tunnel is not None and self._tunnel.alive():
            return self._tunnel.address
        return f"http://127.0.0.1:{self.port}"

    def status(self, channel_id: int) -> EndpointStatus:
        store = self.registry.store(channel_id)
        if not store.enabled():
            return EndpointStatus(False, False, "", "")
        if self._runner is None:
            return EndpointStatus(True, False, "", "on, but the server isn't running: press Turn on")
        up = self._tunnel is not None and self._tunnel.alive()
        note = "" if up else (self._tunnel_note or "tunnel down: local only (press New tunnel)")
        if self._publish_note:
            note = f"{note} The permanent address could not be updated: {self._publish_note}".strip()
        try:
            key = store.key()
        except OSError as exc:
            return EndpointStatus(True, up, "", f"{note} The key could not be read: {exc}".strip())
        redirect = redirect_publish.load_config(self.registry.root)
        permanent = f"{redirect.page}#{key}" if redirect else ""
        return EndpointStatus(True, up, f"{self._host()}/q/{key}/", note, permanent)

    async def _publish(self, host: str | None) -> None:
        """Point the permanent addresses at `host` (None: offline)."""
        redirect = redirect_publish.load_config(self.registry.root)
        if redirect is None:
            self._publish_note = ""
            return
        self._publish_note = await asyncio.to_thread(redirect_publish.publish, redirect, host)
        if self._publish_note:
            print(f"[apply-endpoint] permanent address not updated: {self._publish_note}")

    def _save_addresses(self) -> None:
        for channel in self.registry.channels():
            store = self.registry.store(channel)
            url = store.root / "url.txt"
            try:
                if store.enabled() and self._runner is not None:
                    url.write_text(f"{self._host()}/q/{store.key()}/\n", encoding="utf-8")
                else:
                    url.unlink(missing_ok=True)
            except OSError as exc:  # one watcher's locked file must not stop the others
                print(f"[apply-endpoint] address of {channel} not saved: {exc}")

    async def _new_tunnel(self) -> None:
        if self._tunnel is not None:
            await asyncio.to_thread(self._tunnel.stop)
        self._tunnel = await quick_tunnel.open_tunnel(self.base_dir, self.port)
        self._tunnel_note = "" if self._tunnel else "cloudflared gave no address: " + (
            quick_tunnel.last_error(self.base_dir) or "see .netautomate/queue/tunnel.out")
        await self._publish(self._tunnel.address if self._tunnel else None)

    async def _bring_up(self, fresh_tunnel: bool) -> None:
        if self._runner is None:
            kit = ApplyKit(self._run_lint)
            self._runner = await start_server(self.registry, self.port, self.build_resume, routes(kit))
        if fresh_tunnel or self._tunnel is None or not self._tunnel.alive():
            await self._new_tunnel()
        self._save_addresses()
        if self._misfits is not None and (self._pruner is None or self._pruner.done()):
            self._pruner = asyncio.create_task(self._prune_loop())

    # -- per-watcher actions ---------------------------------------------------
    async def turn_on(self, channel_id: int, fresh_tunnel: bool = False, profile: str = "") -> EndpointStatus:
        """Turn this watcher's endpoint on, opening the tunnel if it isn't up.
        `profile` is the resume profile its postings' resumes are built from
        (kept from last time when ""). `fresh_tunnel` replaces a running
        tunnel, which gives every watcher's address a new hostname (keys stay)."""
        async with self._lock:
            store = self.registry.store(channel_id)
            store.key()
            store.set_enabled(True, profile)
            await self._bring_up(fresh_tunnel)
            return self.status(channel_id)

    async def regenerate_key(self, channel_id: int) -> EndpointStatus:
        """A new key for this watcher: its older addresses die, the others don't."""
        async with self._lock:
            self.registry.store(channel_id).regenerate_key()
            self._save_addresses()
            return self.status(channel_id)

    async def turn_off(self, channel_id: int) -> EndpointStatus:
        """Turn this watcher's endpoint off; the server and tunnel go when none is on."""
        async with self._lock:
            self.registry.store(channel_id).set_enabled(False)
            if not self.registry.enabled_channels():
                if self._tunnel is not None:
                    await asyncio.to_thread(self._tunnel.stop)
                    self._tunnel = None
                if self._runner is not None:
                    await self._runner.cleanup()
                    self._runner = None
                if self._pruner is not None:
                    self._pruner.cancel()
                    self._pruner = None
                await self._publish(None)
            self._save_addresses()
            return self.status(channel_id)

    async def resume_enabled(self) -> None:
        """The bot's startup hook: bring back the endpoints that were on."""
        channels = self.registry.enabled_channels()
        if not channels:
            return
        try:
            async with self._lock:
                await self._bring_up(fresh_tunnel=True)
        except OSError as exc:
            print(f"[apply-endpoint] not serving: port {self.port}: {exc}")
            return
        print(f"[apply-endpoint] {len(channels)} watcher endpoint(s), {'tunnel up' if self._tunnel else self._tunnel_note}")


@functools.lru_cache(maxsize=1)
def endpoints() -> ApplyEndpoints:
    """The bot's endpoints, for rebuilt_app/."""
    return ApplyEndpoints(Path(__file__).resolve().parents[2])
