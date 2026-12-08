"""Client for the Go ATS fleet in ats_fleet/: one subprocess per platform fan-out.

The boundary is deliberately narrow. Python sends one request (the platform,
its company slugs, the budget and the capacity numbers this host allows) and
gets back postings plus a summary. Go owns its own state: dead slugs (the same
data/dead_slugs files), the refusal breaker for the run, and HTTP validators in
data/ats_fleet/etags.db. Everything after the rows arrive stays in Python:
naming tenants, the authoritative archive dedup, level stamps, log_jobs and
the scheduler. See ats_fleet/README.md for the wire protocol.

A platform goes to Go only when it is listed in ATS_FLEET_GO (comma-separated,
e.g. "greenhouse,lever,ashby") and the binary has a scraper for it. Every other
platform, and any binary failure before a row arrives, takes the Python path.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from services import platform_support

ENV_PLATFORMS = "ATS_FLEET_GO"
ENV_BINARY = "ATS_FLEET_BIN"
PROTOCOL_VERSION = 1

_REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = _REPO_ROOT / "data"
_EXE = "atsfleet.exe" if sys.platform == "win32" else "atsfleet"
_DEFAULT_BINARY = _REPO_ROOT / "ats_fleet" / "bin" / _EXE

# After the budget, Go stops feeding slugs and returns what it has. The grace is
# for its last chunk and the dead-slug save; past it the child is killed.
KILL_GRACE_S = 60.0
COMMIT_TIMEOUT_S = 60.0

Rows = list[dict[str, Any]]


def enabled_platforms() -> frozenset[str]:
    raw = os.environ.get(ENV_PLATFORMS, "")
    return frozenset(p.strip().lower() for p in raw.split(",") if p.strip())


def binary() -> Path | None:
    configured = os.environ.get(ENV_BINARY, "").strip()
    path = Path(configured) if configured else _DEFAULT_BINARY
    return path if path.is_file() else None


def binary_label() -> str:
    """The binary's path and build time, for the log: a stale build shows."""
    exe = binary()
    if exe is None:
        return "no binary"
    try:
        built = time.strftime("%Y-%m-%d %H:%M", time.localtime(exe.stat().st_mtime))
    except OSError:
        built = "?"
    return f"{exe.name} built {built}"


def should_route(platform: str, keywords: str, location: str) -> bool:
    """True when this fan-out goes to Go.

    Only the unfiltered fleet scrape is ported. A keyword or location search is
    filtered inside each Python scraper, and the ad-hoc paths that pass one are
    not worth a second implementation of those gates.
    """
    if str(keywords or "").strip() or str(location or "").strip():
        return False
    return platform in enabled_platforms() and binary() is not None


def new_run_id(platform: str) -> str:
    return f"{platform}-{uuid.uuid4().hex[:12]}"


def _drain_stderr(stream: Any) -> None:
    for raw in iter(stream.readline, b""):
        print(raw.decode("utf-8", "replace").rstrip())


def run_scrape(request: dict[str, Any], on_chunk: Callable[[Rows], None]) -> dict[str, Any]:
    """Run one fan-out; hand each chunk of rows to *on_chunk*; return the summary.

    The returned summary always has "rows_received". If the child died, it
    also has "error" and no "submitted".
    """
    exe = binary()
    if exe is None:
        return {"error": "atsfleet binary not found", "rows_received": 0}
    budget = float(request.get("budget_s") or 0) or 3600.0
    # Below normal priority: the bot's event loop shares this machine's cores.
    cmd, popen_kwargs = platform_support.low_priority_popen_args([str(exe), "scrape"])
    summary: dict[str, Any] = {}
    received = 0
    # The with-block closes all three pipes and reaps the child on every exit.
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, **popen_kwargs) as proc:  # type: ignore[call-overload]
        assert proc.stdin and proc.stdout and proc.stderr  # all three were PIPE
        stderr_thread = threading.Thread(target=_drain_stderr, args=(proc.stderr,),
                                         name="atsfleet-stderr", daemon=True)
        stderr_thread.start()
        killer = threading.Timer(budget + KILL_GRACE_S, proc.kill)
        killer.daemon = True
        killer.start()
        try:
            proc.stdin.write(json.dumps(request).encode("utf-8"))
            proc.stdin.close()
            for line in proc.stdout:
                msg = json.loads(line)
                if msg.get("type") == "rows":
                    rows = msg.get("rows") or []
                    received += len(rows)
                    on_chunk(rows)
                elif msg.get("type") == "summary":
                    summary = msg
            proc.wait()
        except (OSError, ValueError) as exc:
            proc.kill()
            summary.setdefault("error", f"protocol failure: {exc!r}")
        except BaseException:
            # on_chunk raised (a failed archive write, a cancel): the child must
            # not outlive the caller that would have read it.
            proc.kill()
            raise
        finally:
            killer.cancel()
            proc.wait()
            stderr_thread.join(timeout=5)
    if not summary:
        summary = {"error": f"atsfleet exited {proc.returncode} without a summary"}
    summary["rows_received"] = received
    return summary


def commit(platform: str, run_id: str, data_dir: Path | None = None) -> int:
    """Persist a run's validators, once its rows are in the archive."""
    exe = binary()
    if exe is None:
        return 0
    data_dir = DATA_DIR if data_dir is None else data_dir
    try:
        done = subprocess.run(
            [str(exe), "commit", "-data-dir", str(data_dir), "-platform", platform, "-run-id", run_id],
            capture_output=True, timeout=COMMIT_TIMEOUT_S, check=False,
            **platform_support.no_window_kwargs())
        return int(json.loads(done.stdout or b"{}").get("committed", 0))
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"[ats] {platform}: Go validator commit failed: {exc!r}")
        return 0
