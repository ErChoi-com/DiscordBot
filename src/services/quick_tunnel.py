"""A public https address for a local port: a fixed named tunnel, else a quick one.

Named mode (preferred): a Cloudflare *named* tunnel already routes a fixed host
(https://bot.ernestchoi.com) to the local port and is run by the `cloudflared`
Windows service, not by the bot. The host comes from $APPLY_PUBLIC_URL or
.netautomate/queue/named_tunnel.json, {"host": "https://bot.ernestchoi.com"}
(named_host). open_tunnel then starts nothing: it kills any quick tunnel left
in tunnel.pid by an earlier run and returns a Tunnel with no process of its
own, which the bot never stops (the service owns it).

Quick mode (no named host configured): `cloudflared tunnel --url
http://127.0.0.1:<port>` needs no account and prints a random
https://<words>.trycloudflare.com address, new on every start.
services.apply_endpoint runs one for the apply queue. The pid of the last one
started is saved, and the next start kills it first (if that pid is still a
cloudflared), so a bot that died without stopping it doesn't leave tunnels
piling up. cloudflared is found through $CLOUDFLARED, PATH, winget's install
folder, or .netautomate/bin/cloudflared.exe.

_kill only ever kills a quick tunnel: a pid that isn't a cloudflared is left
alone (pids get reused), and so is the pid of the `cloudflared` service.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from services import platform_support

_ADDRESS = re.compile(rb"https://[a-z0-9-]+\.trycloudflare\.com")
# cloudflared prints the address before the edge can route to it; this line
# means a connection is registered and requests will reach the port.
_REGISTERED = re.compile(rb"Registered tunnel connection")
_ERROR = re.compile(rb"[^\n]*(?:ERR|error|failed)[^\n]*")
# Cloudflare rate-limits quick tunnel creation ("provisioning failed with status 429").
_THROTTLED = re.compile(rb"status 429")
RETRY_WAITS = (20.0, 60.0)
_INSTALLED = (r"C:\Program Files (x86)\cloudflared\cloudflared.exe", r"C:\Program Files\cloudflared\cloudflared.exe")


def find_cloudflared(base_dir: Path) -> str | None:
    candidates = [os.getenv("CLOUDFLARED") or "", shutil.which("cloudflared") or "", *_INSTALLED,
                  str(base_dir / ".netautomate" / "bin" / "cloudflared.exe")]
    return next((c for c in candidates if c and Path(c).exists()), None)


def _state(base_dir: Path) -> Path:
    path = base_dir / ".netautomate" / "queue"
    path.mkdir(parents=True, exist_ok=True)
    return path


def last_error(base_dir: Path) -> str:
    """The last error line cloudflared printed, for a status message."""
    try:
        with (_state(base_dir) / "tunnel.out").open("rb") as f:
            found = _ERROR.findall(f.read(65536))
    except OSError:
        return ""
    return found[-1].decode(errors="replace")[:300] if found else ""


_SERVICE_PID = re.compile(r"PID\s*:\s*(\d+)")


def named_host(base_dir: Path) -> str:
    """The fixed public host of the named tunnel ("" when none is configured):
    $APPLY_PUBLIC_URL, else "host" in .netautomate/queue/named_tunnel.json.
    No trailing slash, https:// added when the scheme is missing."""
    host = (os.getenv("APPLY_PUBLIC_URL") or "").strip()
    if not host:
        try:
            raw = json.loads((base_dir / ".netautomate" / "queue" / "named_tunnel.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ""
        host = str(raw.get("host") or "").strip() if isinstance(raw, dict) else ""
    host = host.rstrip("/")
    if host and "://" not in host:
        host = "https://" + host
    return host


def _service_pid() -> int | None:
    """The pid of the `cloudflared` Windows service's process, None when it is
    not installed or not running."""
    try:
        out = subprocess.run(["sc", "queryex", "cloudflared"], capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=10, **platform_support.no_window_kwargs()).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    found = _SERVICE_PID.search(out)
    return int(found.group(1)) if found and int(found.group(1)) else None


def _kill(pid: int) -> None:
    """Kill `pid` if it is still a cloudflared (pids get reused) and not the
    `cloudflared` service's own process."""
    if pid == _service_pid():
        return
    try:
        listing = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True,
                                 text=True, encoding="utf-8", errors="replace", timeout=10, **platform_support.no_window_kwargs()).stdout
        if "cloudflared" in listing.lower():
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, timeout=10,
                           **platform_support.no_window_kwargs())
    except (OSError, subprocess.SubprocessError):
        pass


@dataclass
class Tunnel:
    """`process` is None for the named tunnel: the `cloudflared` service runs
    it, so it is always up as far as the bot can tell and stop() leaves it be."""
    process: subprocess.Popen[bytes] | None
    address: str
    pid_path: Path

    def alive(self) -> bool:
        return self.process is None or self.process.poll() is None

    def stop(self) -> None:
        if self.process is None:
            return
        if self.alive():
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.pid_path.unlink(missing_ok=True)


async def open_tunnel(base_dir: Path, port: int, timeout: float = 45.0) -> Tunnel | None:
    """The tunnel for `port`. With a named host (named_host) that is the fixed
    address, no process started; a quick tunnel left by an earlier run is
    killed and forgotten. Otherwise start cloudflared: the tunnel once it
    prints its address and registers a connection, or None when cloudflared is
    missing, exits, or gets neither within `timeout` seconds. Retried after
    RETRY_WAITS when Cloudflare throttles tunnel creation."""
    host = named_host(base_dir)
    if host:
        pid_path = _state(base_dir) / "tunnel.pid"
        try:
            await asyncio.to_thread(_kill, int(pid_path.read_text(encoding="utf-8").strip()))
        except (OSError, ValueError):
            pass
        pid_path.unlink(missing_ok=True)
        return Tunnel(None, host, pid_path)
    exe = find_cloudflared(base_dir)
    if not exe:
        return None
    for wait in (*RETRY_WAITS, None):
        tunnel = await _start_once(exe, base_dir, port, timeout)
        if tunnel is not None or wait is None:
            return tunnel
        with (_state(base_dir) / "tunnel.out").open("rb") as f:
            if not _THROTTLED.search(f.read(262144)):
                return None
        await asyncio.sleep(wait)
    return None


async def _start_once(exe: str, base_dir: Path, port: int, timeout: float) -> Tunnel | None:
    state = _state(base_dir)
    pid_path, out_path = state / "tunnel.pid", state / "tunnel.out"
    try:
        await asyncio.to_thread(_kill, int(pid_path.read_text(encoding="utf-8").strip()))
    except (OSError, ValueError):
        pass
    with out_path.open("wb") as out:
        proc = subprocess.Popen(
            [exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
            stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **platform_support.no_window_kwargs())
    pid_path.write_text(str(proc.pid), encoding="utf-8")
    for _ in range(int(timeout * 2)):
        await asyncio.sleep(0.5)
        with out_path.open("rb") as f:
            head = f.read(262144)
        found = _ADDRESS.search(head)
        if found and _REGISTERED.search(head):
            return Tunnel(proc, found.group().decode(), pid_path)
        if proc.poll() is not None:
            break
    Tunnel(proc, "", pid_path).stop()
    return None
