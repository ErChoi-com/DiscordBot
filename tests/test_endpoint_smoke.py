"""scripts/endpoint_smoke.py against real servers on real sockets: the bot's own
endpoint stack (ApplyEndpoints with the kit routes, no tunnel) must pass every
check, and a server that answers like a generic web host must fail them."""
from __future__ import annotations

import asyncio
import socket
import sys
from pathlib import Path

import pytest
from aiohttp import web

from services import apply_endpoint, quick_tunnel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import endpoint_smoke  # noqa: E402

WATCHER = 3333


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def no_tunnel(monkeypatch: pytest.MonkeyPatch) -> None:
    async def none(*_args: object, **_kw: object) -> None:
        return None
    monkeypatch.setattr(quick_tunnel, "open_tunnel", none)
    monkeypatch.setenv("APPLY_QUEUE_PORT", str(_free_port()))


def _briefs(base: Path) -> None:
    docs = base / ".muse"
    docs.mkdir()
    for name in endpoint_smoke.REQUIRED_DOCS:
        (docs / name).write_text(f"# {name}\n\nRead Q/jobs.json.\n", encoding="utf-8")
    (docs / "notes.txt").write_text("not a brief", encoding="utf-8")


def _results_for_bot(tmp_path: Path, postings: int) -> list[endpoint_smoke.Result]:
    _briefs(tmp_path)

    async def main() -> list[endpoint_smoke.Result]:
        eps = apply_endpoint.ApplyEndpoints(tmp_path)
        status = await eps.turn_on(WATCHER)
        store = eps.registry.store(WATCHER)
        for n in range(postings):
            store.add({"posting_url": f"https://x.test/{n}", "apply_url": f"https://x.test/{n}",
                       "title": f"Firmware Intern {n}", "company": "Acme", "location": "Waterloo, ON",
                       "sites": ["linkedin"], "discord_url": "https://discord.com/channels/1/2/3"})
        try:
            return await asyncio.to_thread(endpoint_smoke.check, status.address)
        finally:
            await eps.turn_off(WATCHER)

    return asyncio.run(main())


@pytest.mark.parametrize("postings", [0, 2])
def test_the_bots_own_endpoint_passes_every_check(tmp_path: Path, no_tunnel: None, postings: int) -> None:
    results = _results_for_bot(tmp_path, postings)
    assert [(r.name, r.detail) for r in results if not r.ok] == []
    names = {r.name for r in results}
    assert ("lint refuses a fragment" in names) == bool(postings)  # the POST checks need a posting to aim at
    assert {"wrong key is refused", "jobs.json", "brief README.md", "kit"} <= names


def test_a_generic_web_host_fails_the_checks(tmp_path: Path) -> None:
    """Something else answering on the address (a parked domain, a default
    page, a misrouted tunnel) must not pass for the queue."""
    async def anything(_request: web.Request) -> web.Response:
        return web.Response(text="<html>It works!</html>", content_type="text/html")

    async def main() -> list[endpoint_smoke.Result]:
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", anything)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        port = _free_port()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        try:
            return await asyncio.to_thread(endpoint_smoke.check, f"http://127.0.0.1:{port}/q/somekey")
        finally:
            await runner.cleanup()

    failed = {r.name for r in asyncio.run(main()) if not r.ok}
    assert {"wrong key is refused", "queue folder", "jobs.json", "briefs folder", "kit"} <= failed


def test_a_brief_that_holds_the_key_fails(tmp_path: Path, no_tunnel: None) -> None:
    _briefs(tmp_path)

    async def main() -> list[endpoint_smoke.Result]:
        eps = apply_endpoint.ApplyEndpoints(tmp_path)
        status = await eps.turn_on(WATCHER)
        key = status.address.rstrip("/").rsplit("/", 1)[1]
        (tmp_path / ".muse" / "rules.md").write_text(f"Your queue: /q/{key}\n", encoding="utf-8")
        try:
            return await asyncio.to_thread(endpoint_smoke.check, status.address)
        finally:
            await eps.turn_off(WATCHER)

    failed = {r.name: r.detail for r in asyncio.run(main()) if not r.ok}
    assert failed == {"brief rules.md": "the brief contains this queue's key"}


def test_a_malformed_queue_url_is_refused_before_any_request() -> None:
    with pytest.raises(ValueError):
        endpoint_smoke.check("https://example.test/jobs.json")
