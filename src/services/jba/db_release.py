"""Publish a daily snapshot of jobs.db as a GitHub release.

jobs.db holds the current archive week (days 1-7, 8-14, 15-21, 22-end of the
month) and is gitignored; its rows only reach the remote when the week rolls
into a zip that commit_archives_daily pushes. Until then the only copy is on
this host. A dated release per day closes that gap, and gives workflows on
GitHub-hosted runners -- which never have the file -- something to download.

    jobs-db-2026-09-22   jobs-2026-09-22.db.zst

Off unless JBA_DB_RELEASE is set. Uses the `gh` CLI with whatever auth it
already has, against the repo behind the archive push remote (JBA_GIT_REMOTE,
else the only remote). Keeps the newest KEEP releases: the longest archive
week is 10 days, so 11 always spans one full week plus the day it rolled.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from services import platform_support
from services.jba import merge_data

TAG_PREFIX = "jobs-db-"
KEEP = 11
_TAG_RE = re.compile(rf"^{re.escape(TAG_PREFIX)}\d{{4}}-\d{{2}}-\d{{2}}$")
_UPLOAD_TIMEOUT_S = 1800
_GH_TIMEOUT_S = 60
_TRUTHY = {"1", "true", "yes"}

_last_release_day: str | None = None


def release_enabled() -> bool:
    return (os.getenv("JBA_DB_RELEASE") or "").strip().lower() in _TRUTHY


def _gh_argv() -> list[str]:
    return [os.getenv("JBA_GH_BIN") or "gh"]


def _run_gh(args: list[str], *, timeout: int = _GH_TIMEOUT_S) -> tuple[int, str]:
    """Run gh. Returns (returncode, stdout); failures are printed."""
    try:
        result = subprocess.run(
            [*_gh_argv(), *args], capture_output=True, text=True, timeout=timeout,
            **platform_support.no_window_kwargs(),
        )
    except Exception as exc:
        print(f"[db-release] gh {args[0]} {args[1]} failed: {exc}")
        return 1, ""
    if result.returncode != 0:
        print(f"[db-release] gh {args[0]} {args[1]} failed "
              f"(rc={result.returncode}): {(result.stderr or result.stdout).strip()}")
    return result.returncode, result.stdout


def github_repo() -> str | None:
    """owner/name of the archive push remote, or None if it is not on GitHub."""
    remote = merge_data._resolve_remote()
    if not remote:
        return None
    rc, url = merge_data._run_git(["remote", "get-url", remote], context="release repo")
    if rc != 0:
        return None
    match = re.search(r"github\.com[:/]([^/\s]+)/([^/\s]+?)(?:\.git)?/?$", url.strip())
    return f"{match.group(1)}/{match.group(2)}" if match else None


def snapshot(db_path: Path, dest: Path) -> dict:
    """Consistent copy of a live database, without its free pages.

    VACUUM INTO reads inside one transaction, so the copy is a single point in
    time even while the bot keeps writing -- which copying the file (and its
    WAL) is not. It also leaves out the freelist, so the copy is the size of
    the rows rather than of the file.
    """
    src = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        src.execute("VACUUM INTO ?", (str(dest),))
    finally:
        src.close()
    conn = sqlite3.connect(str(dest))
    try:
        days = dict(conn.execute(
            "SELECT date_key, count(*) FROM jobs GROUP BY date_key ORDER BY date_key"
        ).fetchall())
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        descriptions = (
            conn.execute("SELECT count(*) FROM job_descriptions").fetchone()[0]
            if "job_descriptions" in tables else 0
        )
    finally:
        conn.close()
    return {"days": days, "jobs": sum(days.values()), "descriptions": descriptions,
            "bytes": dest.stat().st_size}


def compress(src: Path, dest_stem: Path) -> Path:
    """zstd where the interpreter has it (3.14's stdlib), gzip otherwise."""
    opener: Callable[[], io.BufferedIOBase]
    try:
        from compression import zstd
    except ImportError:
        dest = dest_stem.with_name(dest_stem.name + ".gz")
        opener = lambda: gzip.open(dest, "wb", compresslevel=6)  # noqa: E731, SIM115 -- opened by the with below
    else:
        dest = dest_stem.with_name(dest_stem.name + ".zst")
        opener = lambda: zstd.open(dest, "wb", level=10)  # noqa: E731
    with open(src, "rb") as fin, opener() as fout:
        shutil.copyfileobj(fin, fout, 1 << 20)
    if dest.suffix == ".zst" and dest.stat().st_size == 0:
        # Streaming zstd writes no frame at all for empty input, and no decoder
        # accepts a zero-byte file; the one-shot form writes an empty frame.
        from compression import zstd
        dest.write_bytes(zstd.compress(b""))
    return dest


def release_notes(day: str, stats: dict, asset: Path) -> str:
    lines = [
        f"Snapshot of `jobs.db` taken {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC.",
        "",
        f"**{stats['jobs']:,} jobs** over {len(stats['days'])} day(s) of the current "
        f"archive week, {stats['descriptions']:,} fetched descriptions. "
        f"{stats['bytes'] / 1e6:,.0f} MB uncompressed, {asset.stat().st_size / 1e6:,.1f} MB as `{asset.name}`.",
        "",
        "| Day | Jobs |",
        "|---|---|",
        *(f"| {d} | {n:,} |" for d, n in stats["days"].items()),
        "",
        "Earlier weeks are in the committed zips under `data/jba/jobs/`. "
        f"Only the newest {KEEP} of these releases are kept.",
    ]
    if asset.suffix == ".zst":
        lines += ["", f"Decompress with `zstd -d {asset.name}`."]
    return "\n".join(lines) + "\n"


def existing_tags(repo: str) -> list[str] | None:
    rc, out = _run_gh(["release", "list", "--repo", repo, "--limit", "200",
                       "--json", "tagName"])
    if rc != 0:
        return None
    try:
        return [r["tagName"] for r in json.loads(out or "[]") if _TAG_RE.match(r.get("tagName", ""))]
    except (json.JSONDecodeError, TypeError, AttributeError):
        return None


def prune(repo: str, tags: list[str]) -> list[str]:
    """Delete all but the newest KEEP snapshot releases, and their tags."""
    doomed = sorted(tags, reverse=True)[KEEP:]
    for tag in doomed:
        _run_gh(["release", "delete", tag, "--repo", repo, "--yes", "--cleanup-tag"])
    return doomed


def publish(day: str, *, db_path: Path | None = None, repo: str | None = None) -> bool:
    """Create the release for *day* unless it exists. True once it exists."""
    db_path = db_path or merge_data._DB_PATH
    if not db_path.exists():
        print(f"[db-release] {db_path} does not exist; nothing to publish")
        return False
    repo = repo or github_repo()
    if not repo:
        print("[db-release] archive remote is not a GitHub repo; not publishing")
        return False

    tags = existing_tags(repo)
    if tags is None:
        return False
    tag = TAG_PREFIX + day
    if tag not in tags:
        with tempfile.TemporaryDirectory(prefix="jobs-db-release-", ignore_cleanup_errors=True) as tmp:
            work = Path(tmp)
            raw = work / f"jobs-{day}.db"
            stats = snapshot(db_path, raw)
            asset = compress(raw, raw)
            raw.unlink()
            notes = work / "notes.md"
            notes.write_text(release_notes(day, stats, asset), encoding="utf-8")
            rc, _ = _run_gh(
                ["release", "create", tag, str(asset), "--repo", repo,
                 "--title", f"jobs.db {day}", "--notes-file", str(notes)],
                timeout=_UPLOAD_TIMEOUT_S,
            )
            if rc != 0:
                return False
            print(f"[db-release] published {tag}: {stats['jobs']:,} jobs, "
                  f"{asset.stat().st_size / 1e6:,.1f} MB")
        tags.append(tag)
    pruned = prune(repo, tags)
    if pruned:
        print(f"[db-release] pruned {len(pruned)} old release(s): {', '.join(pruned)}")
    return True


def publish_daily() -> bool:
    """Once per UTC day, from the scrape loop. Never raises."""
    global _last_release_day
    if not release_enabled():
        return False
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if _last_release_day == today:
        return False
    _last_release_day = today
    try:
        ok = publish(today)
    except Exception as exc:
        print(f"[db-release] failed: {exc}")
        ok = False
    if not ok:
        # Try again on the next scrape cycle rather than tomorrow.
        _last_release_day = None
    return ok
