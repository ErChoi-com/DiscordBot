"""A fast, token-efficient MCP server for this bot's archive, ATS, runtime, and Discord portal.

Exists so an MCP client (Claude Code, Claude Desktop, Cursor, Codex, Antigravity, etc.) can inspect:
1. Archived job postings, stats, and individual posting details.
2. ATS company coverage, platform refusal status, and company directory lookups.
3. Bot runtime health, process status, and channel search configurations.
4. User resume profiles and deterministic local job-to-profile skill matching.
5. Discord portal: channel discovery, live message retrieval, and pinned cheatsheets.

Argument Flexibility & Permissiveness:
-------------------------------------
All tools accept flexible argument types:
- Integer / ID parameters (`days`, `limit`, `job_id`, `channel_id`, `max_chars`) accept ints or strings.
- `channel_id` accepts raw numeric IDs, channel mentions (`<#1482891850439458857>`), or channel names (`#ece-job-goon`, `general`).
- `format` accepts `"compact"`, `"text"`, `"summary"`, `"lines"`, `"short"` or `"json"`, `"raw"`, `"full"`, `"dict"`.
- `query`, `company`, `location` accept strings or lists of terms.
- Extra unexpected keyword arguments (`**kwargs`) are safely tolerated without crashing.

Token Cost & Performance Optimizations:
---------------------------------------
1. Two-Stage Retrieval: `search_jobs` returns compact metadata and unique IDs; full job
   descriptions are fetched on-demand via `get_job_details(job_id)` only for selected jobs.
2. Compact Output Modes: `format="compact"` emits high-density, single-line representations,
   reducing token usage by >80% compared to nested JSON.
3. Direct SQLite Indexing: Recent window queries leverage SQLite indexes (`idx_jobs_date_key`),
   dropping execution latency from 40s to ~2ms without loading hundreds of MBs into RAM.
4. Local Deterministic Matching: `match_jobs_for_profile` executes the bot's lexical and skill-overlap
   scoring directly in Python, delivering ranked recommendations with 0 external LLM API cost.
5. Discord Message Pruning: Live channel messages are compacted into clean author/content/embed
   one-liners, omitting multi-KB Discord user/component JSON blobs.

Read-only apart from six tools that change bot state (update_job_setting,
update_reddit_setting, clear_seen_jobs, clear_seen_reddit, ingest_head_data,
train_semantic_head). No scraping, no browser automation, no external quota consumption.

Run directly or wire into a client over stdio:
    python scripts/mcp_server.py            # stdio transport
    python scripts/mcp_server.py --selftest # exercise all tools and print compact results
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import contextlib
import functools
import inspect
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import zipfile
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402

# Hardware guardrails: prioritize CUDA and clamp CPU thread usage so host performance is protected
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
_hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
if (_hf_cache / "models--nomic-ai--nomic-embed-text-v1.5").is_dir():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

try:
    import torch
    torch.set_num_threads(min(2, os.cpu_count() or 2))
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
except Exception:
    pass

#: The annotation for every tool that only reads.
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)

MAX_WINDOW_DAYS = 90
MAX_RESULTS = 100
JBA_DIR = ROOT / "data" / "jba"
JOBS_DB_PATH = JBA_DIR / "jobs" / "jobs.db"
BOT_STATE_PATH = ROOT / ".bot_state.json"
# Where run.bat sends the bot's stdout/stderr (rotated to .1 at 5 MB).
BOT_CONSOLE_LOG = ROOT / "logs" / "bot_console.log"
INTERACTION_ERRORS_LOG = ROOT / ".interaction_errors.log"
# Where the Reddit watchers keep their .reddit_seen_<channel>*.json files.
RUNTIME_DIR = ROOT
RESUMES_CACHE_PATH = ROOT / "src" / "services" / "resumes" / "resumes_cache"

mcp = MCPServer(
    name="jobbot",
    version="0.2.1",
    instructions=(
        "Fast, token-efficient, read-only access to the Discord job bot: search postings, "
        "inspect job details, analyze archive stats, query ATS company directory, monitor bot "
        "health and channel configs, query Discord channels and live messages, and run deterministic "
        "resume-to-job skill matching. Read-only except update_job_setting, update_reddit_setting, "
        "clear_seen_jobs, clear_seen_reddit, train_semantic_head and ingest_head_data, which change "
        "bot state. No scraping, no external API quota spent."
    ),
)


# ---------------------------------------------------------------------------
# Argument Coercion & Normalization Helpers
# ---------------------------------------------------------------------------

def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _coerce_int(value: Any, default: int, low: int, high: int) -> int:
    """Coerce int, str, float, or None into a clamped integer."""
    if value is None:
        return default
    try:
        if isinstance(value, str):
            digits = re.sub(r"[^\d-]", "", value.strip())
            val = int(digits) if digits else default
        else:
            val = int(value)
    except (ValueError, TypeError):
        val = default
    return max(low, min(high, val))


def _coerce_float(value: Any, default: float, low: float, high: float) -> float:
    """Coerce float, int, str, or None into a clamped float."""
    if value is None:
        return default
    try:
        val = float(value)
    except (ValueError, TypeError):
        val = default
    return max(low, min(high, val))


def _coerce_matryoshka_dim(value: Any, default: int = 384) -> int:
    """Clamp or snap integer/string value to nearest supported Matryoshka dimension."""
    valid_dims = (768, 512, 384, 256, 128, 64)
    if value is None:
        return default
    val = _coerce_int(value, default, 64, 768)
    if val in valid_dims:
        return val
    return min(valid_dims, key=lambda d: abs(d - val))


def _coerce_format(value: Any, default: str = "compact") -> str:
    """Normalize format strings into 'compact' or 'json'."""
    if not value or not isinstance(value, str):
        return default
    v = value.strip().lower()
    if v in ("compact", "text", "md", "markdown", "lines", "summary", "short", "brief"):
        return "compact"
    if v in ("json", "raw", "full", "dict", "object", "structured"):
        return "json"
    return default


# Discord snowflakes run past 2**53, where a JavaScript MCP client rounds them
# (1482891850439458857 arrives as 1482891850439458800), so they leave as text.
_JS_SAFE_INT = 2**53 - 1


def _json_safe(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and abs(value) > _JS_SAFE_INT:
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, (str, list, tuple, dict)) and not value)


def _is_scalar(value: Any) -> bool:
    return not isinstance(value, (dict, list, tuple))


def _scalar_text(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    return " ".join(str(value).split())


def _inline_text(value: Any, nested: bool = False) -> str:
    if isinstance(value, dict):
        body = ", ".join(f"{k}={_inline_text(v, True)}" for k, v in value.items() if not _is_blank(v))
        return f"{{{body}}}" if nested else body
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_inline_text(v, True) for v in value) + "]"
    return _scalar_text(value)


def _compact_lines(data: Any, indent: str = "") -> list[str]:
    """A dict as terse lines: its scalars on one line, then one line per nested item."""
    if not isinstance(data, dict):
        return [indent + _inline_text(data)]
    lines: list[str] = []
    scalars = [f"{k}: {_scalar_text(v)}" for k, v in data.items() if _is_scalar(v) and not _is_blank(v)]
    if scalars:
        lines.append(indent + " | ".join(scalars))
    for key, value in data.items():
        if _is_scalar(value) or _is_blank(value):
            continue
        if isinstance(value, dict):
            if all(_is_scalar(v) for v in value.values()):
                lines.append(f"{indent}{key}: {_inline_text(value)}")
            else:
                lines.append(f"{indent}{key}:")
                lines.extend(_compact_lines(value, indent + "  "))
        elif all(_is_scalar(v) for v in value):
            lines.append(f"{indent}{key} ({len(value)}): " + ", ".join(_scalar_text(v) for v in value))
        else:
            lines.append(f"{indent}{key} ({len(value)}):")
            lines.extend(f"{indent}  - {_inline_text(v)}" for v in value)
    return lines


def _emit(result: Any, fmt: str) -> Any:
    """Render a tool's result: terse text for 'compact', ID-safe JSON for 'json'."""
    if fmt == "json" or isinstance(result, str):
        return _json_safe(result)
    return "\n".join(_compact_lines(result))


def _compact_by_default(fn):
    """Give a dict-building tool the compact/json switch.

    The tool declares ``format`` itself, because MCP builds the schema from its
    signature, and leaves it to this wrapper.
    """
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(*args, **kwargs)
        fmt = _coerce_format(bound.arguments.get("format"), "compact")
        return _emit(fn(*args, **kwargs), fmt)

    return wrapper


def _coerce_query_str(value: Any) -> str:
    """Accept str, list of terms, or None into a clean query string."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return " ".join(str(item).strip() for item in value if item)
    return str(value).strip()


def _coerce_job_id(value: Any) -> int | None:
    """Extract integer job ID from int, string ('1408793', 'id:1408793', '#1408793')."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    raw = str(value).strip()
    digits = re.sub(r"[^\d]", "", raw)
    return int(digits) if digits else None


def _clean_profile_key(value: Any) -> str:
    """Normalize profile key string, removing Discord mention syntax (<@12345>)."""
    if value is None:
        return ""
    raw = str(value).strip()
    raw = re.sub(r"^<@!?(\d+)>$", r"\1", raw)
    return raw.strip().lower()


_CHANNEL_NAME_CACHE: dict[str, str] = {}


def _resolve_channel_id(channel_input: Any) -> str:
    """Resolve channel ID from int, string ID, Discord mention (<#123>), or channel name (#general)."""
    if channel_input is None:
        return ""
    raw = str(channel_input).strip()
    if not raw:
        return ""

    # Check for Discord channel mention <#1482891850439458857> or pure digits
    match = re.search(r"\d{15,22}", raw)
    if match and (raw.startswith("<#") or raw.isdigit()):
        return match.group(0)

    # Clean name (remove leading # and whitespace)
    name_clean = raw.lstrip("#").strip().lower()
    if name_clean in _CHANNEL_NAME_CACHE:
        return _CHANNEL_NAME_CACHE[name_clean]

    # Try resolving via list_discord_channels()
    try:
        ch_data = list_discord_channels(format="json")
        if isinstance(ch_data, dict) and "channels" in ch_data:
            for ch in ch_data["channels"]:
                _CHANNEL_NAME_CACHE[str(ch.get("name", "")).lower()] = str(ch.get("id"))
            if name_clean in _CHANNEL_NAME_CACHE:
                return _CHANNEL_NAME_CACHE[name_clean]
    except Exception:
        pass

    return raw


def _tail_lines(file_path: Path, max_bytes: int = 65536) -> list[str]:
    """Read the tail of a file without loading multi-megabyte log files into memory."""
    if not file_path.exists():
        return []
    try:
        with open(file_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            seek_pos = max(0, size - max_bytes)
            f.seek(seek_pos, os.SEEK_SET)
            chunk = f.read()
            return chunk.decode("utf-8", errors="replace").splitlines()
    except Exception:
        return []


def _console_tail(max_bytes: int = 65536) -> list[str]:
    """Tail of the live bot console log, reaching into the rotated copy when
    the current file was just truncated and holds too little to answer from."""
    lines = _tail_lines(BOT_CONSOLE_LOG, max_bytes=max_bytes)
    if len(lines) < 200:
        rotated = BOT_CONSOLE_LOG.with_name(BOT_CONSOLE_LOG.name + ".1")
        lines = _tail_lines(rotated, max_bytes=max_bytes) + lines
    return lines


def _interaction_error_headers(max_bytes: int = 32768) -> list[str]:
    """The headline of each .interaction_errors.log entry, oldest first.

    Entries are "[context] Type: message", a traceback, then a dashed
    separator; reporting the file's last line returned that separator.
    """
    lines = _tail_lines(INTERACTION_ERRORS_LOG, max_bytes=max_bytes)
    return [line.strip()[:200] for line in lines if line.startswith("[") and "] " in line]


def _age_text(path: Path) -> str | None:
    try:
        seconds = max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        return None
    if seconds < 3600:
        return f"{int(seconds // 60)}m ago"
    if seconds < 86400:
        return f"{seconds / 3600:.1f}h ago"
    return f"{seconds / 86400:.1f}d ago"


def _company_lists() -> dict[str, list[str]]:
    # A cold load prints "[ats] <platform>: +N companies from ..." progress.
    # On the stdio transport stdout IS the JSON-RPC stream, so keep it off.
    from services import ats_service
    with contextlib.redirect_stdout(sys.stderr):
        return ats_service.load_company_lists()


def _connect_jobs_db() -> sqlite3.Connection | None:
    if not JOBS_DB_PATH.exists():
        return None
    try:
        conn = sqlite3.connect(f"file:{JOBS_DB_PATH}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn
    except Exception:
        return None


def _archive_readonly() -> None:
    """Make the bot's own archive reader (merge_data) connect read-only.

    Its connection opens jobs.db for writing and runs CREATE TABLE/INDEX and a
    journal_mode pragma, which must not happen next to the live bot. Tools call
    the bot's archive functions rather than re-implementing them, so the
    connection they share is swapped here, once, before any of them runs.
    """
    from services.jba import merge_data
    global _ARCHIVE_WRITABLE_GET_CONN
    swapped = getattr(merge_data._get_conn, "_mcp_writable", None)
    if swapped is not None:  # already done, by another import of this file
        _ARCHIVE_WRITABLE_GET_CONN = swapped
        return
    # Kept for the test suite, whose tmp archives must be writable; see
    # tests/conftest.py _isolate_archive_index.
    _ARCHIVE_WRITABLE_GET_CONN = original = merge_data._get_conn

    def _get_conn() -> sqlite3.Connection:
        path = str(merge_data._DB_PATH)
        conn = getattr(merge_data._local, "conn", None)
        if conn is None or getattr(merge_data._local, "ro_path", None) != path:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
            merge_data._local.conn, merge_data._local.ro_path = conn, path
        return conn

    _get_conn._mcp_writable = original  # type: ignore[attr-defined]
    merge_data._get_conn = _get_conn


_ARCHIVE_WRITABLE_GET_CONN = None
_archive_readonly()


# ---------------------------------------------------------------------------
# Priority 1: Job Discovery & Details (Two-Stage & Token-Optimized)
# ---------------------------------------------------------------------------

@mcp.tool(
    description=(
        "Search archived job postings from the last `days` days. Supports keyword matching on title, "
        "company, location, and description. In 'compact' format (default), returns high-density text lines "
        "with job IDs to save tokens. Use `get_job_details(job_id)` to inspect descriptions."
    ),
    annotations=READ_ONLY,
)
def search_jobs(
    query: Any = "",
    days: Any = 3,
    company: Any = "",
    location: Any = "",
    limit: Any = 15,
    format: Any = "compact",
) -> dict[str, Any] | str:
    query_str = _coerce_query_str(query)
    company_str = _coerce_query_str(company)
    loc_str = _coerce_query_str(location)
    days_val = _coerce_int(days, 3, 1, MAX_WINDOW_DAYS)
    limit_val = _coerce_int(limit, 15, 1, MAX_RESULTS)
    format_val = _coerce_format(format, "compact")

    start_date = (date.today() - timedelta(days=days_val - 1)).strftime("%Y-%m-%d")
    conn = _connect_jobs_db()

    matches: list[dict[str, Any]] = []
    total_scanned = 0

    if conn is not None:
        try:
            sql = "SELECT id, date_key, data FROM jobs WHERE date_key >= ?"
            params: list[Any] = [start_date]

            query_tokens = [tok for tok in query_str.lower().split() if tok]
            for tok in query_tokens:
                sql += " AND data LIKE ?"
                params.append(f"%{tok}%")

            if company_str:
                sql += " AND data LIKE ?"
                params.append(f"%{company_str.lower()}%")

            sql += " ORDER BY id DESC"
            cursor = conn.execute(sql, params)

            from services.job_service import matches_channel_location

            seen_identities: set[tuple[str, str]] = set()
            for row in cursor:
                total_scanned += 1
                try:
                    data = json.loads(row["data"])
                except Exception:
                    continue

                title = str(data.get("title") or "").strip()
                comp = str(data.get("company") or "").strip()
                loc = str(data.get("location") or "").strip()
                url = str(data.get("job_url") or data.get("link") or "").strip()
                site = str(data.get("_source_site") or data.get("site") or "").strip()
                date_posted = str(data.get("date_posted") or row["date_key"] or "").strip()

                # Location first: deduping first would let an out-of-area copy
                # of a posting claim its identity and hide the in-area one.
                if loc_str and not matches_channel_location(loc, loc_str):
                    continue

                identity = (title.lower(), comp.lower())
                if identity in seen_identities:
                    continue
                seen_identities.add(identity)

                matches.append({
                    "id": int(row["id"]),
                    "title": title,
                    "company": comp,
                    "location": loc,
                    "source": site or "unknown",
                    "date_posted": date_posted,
                    "url": url,
                })
                if len(matches) >= limit_val:
                    break
        finally:
            conn.close()
    else:
        from services.job_match import load_window_jobs
        from services.job_service import matches_channel_location

        jobs, _ = load_window_jobs(days_val)
        needle = query_str.lower()
        for idx, job in enumerate(jobs):
            if needle and needle not in job.match_text():
                continue
            if company_str and company_str.lower() not in (job.company or "").lower():
                continue
            if loc_str and not matches_channel_location(job.location or "", loc_str):
                continue
            matches.append({
                "id": idx + 1,
                "title": job.title,
                "company": job.company,
                "location": job.location,
                "source": job.site_label or "unknown",
                "date_posted": job.date_posted,
                "url": job.link,
            })
            if len(matches) >= limit_val:
                break

    if format_val == "compact":
        lines = [
            f"Found {len(matches)} jobs (window: {days_val}d, start: {start_date}):",
            "-" * 60,
        ]
        for m in matches:
            loc = f" | Loc: {m['location']}" if m["location"] else ""
            lines.append(
                f"[id:{m['id']}] {m['title']} @ {m['company']}{loc} [{m['date_posted']}] ({m['source']})"
            )
            if m["url"]:
                lines.append(f"  URL: {m['url']}")
        lines.append("-" * 60)
        lines.append("Tip: Call get_job_details(job_id=...) to inspect description.")
        return "\n".join(lines)

    return {
        "query": query_str,
        "days": days_val,
        "start_date": start_date,
        "total_matches": len(matches),
        "jobs": matches,
    }


@mcp.tool(
    description=(
        "Fetch full posting details and cleaned description for a specific job by integer `job_id` or URL. "
        "Descriptions are compacted (boilerplate/EEO removed) and capped at `max_chars` to preserve tokens."
    ),
    annotations=READ_ONLY,
)
@_compact_by_default
def get_job_details(
    job_id: Any = None,
    url: Any = "",
    max_chars: Any = 2500,
    format: Any = "compact",
) -> dict[str, Any] | str:
    resolved_id = _coerce_job_id(job_id)
    url_str = str(url).strip() if url is not None else ""
    max_c = _coerce_int(max_chars, 2500, 200, 15000)

    if resolved_id is None and not url_str:
        return {"error": "Must specify either `job_id` or `url`"}

    conn = _connect_jobs_db()
    if conn is None:
        return {"error": "jobs.db not accessible"}

    job_data: dict[str, Any] | None = None
    try:
        if resolved_id is not None:
            row = conn.execute("SELECT id, data FROM jobs WHERE id = ?", (resolved_id,)).fetchone()
            if row:
                job_data = json.loads(row["data"])
        elif url_str:
            row = conn.execute(
                "SELECT id, data FROM jobs WHERE data LIKE ? LIMIT 1",
                (f"%{url_str}%",),
            ).fetchone()
            if row:
                resolved_id = int(row["id"])
                job_data = json.loads(row["data"])

        if job_data is None:
            return {"error": f"Job not found (id={job_id}, url={url_str})"}

        description = str(job_data.get("description") or "").strip()
        job_url = str(job_data.get("job_url") or job_data.get("link") or url_str).strip()

        if not description and job_url:
            desc_row = conn.execute(
                "SELECT body, status FROM job_descriptions WHERE url_key = ? LIMIT 1",
                (job_url,),
            ).fetchone()
            if desc_row and desc_row["status"] == "ok":
                description = str(desc_row["body"] or "")

        from services.job_service import compact_job_description

        cleaned_description = compact_job_description(
            description,
            title=str(job_data.get("title") or ""),
            max_chars=max_c,
        )

        return {
            "id": resolved_id,
            "title": job_data.get("title"),
            "company": job_data.get("company"),
            "location": job_data.get("location"),
            "url": job_url,
            "date_posted": job_data.get("date_posted"),
            "employment_type": job_data.get("employment_type"),
            "level": job_data.get("level"),
            "source": job_data.get("_source_site") or job_data.get("site"),
            "description": cleaned_description or "[No description available in archive]",
        }
    finally:
        conn.close()


@mcp.tool(
    name="find_specific_job",
    description=(
        "Search and retrieve a specific job posting across the active SQLite jobs.db and historical JSON archives. "
        "Locates jobs by query keyword, company, job_id, or URL, and returns matched records with full details."
    ),
    annotations=READ_ONLY,
)
def find_specific_job(
    query: str = "",
    company: Any = "",
    location: Any = "",
    job_id: Any = None,
    url: Any = "",
    date_or_month: Any = "",
    search_archives: Any = True,
    limit: Any = 3,
    format: str = "compact",
) -> Any:
    resolved_id = _coerce_job_id(job_id)
    clean_q = _coerce_query_str(query).lower()
    clean_comp = str(company or "").strip().lower()
    clean_loc = _coerce_query_str(location)
    clean_url = str(url or "").strip()
    target_dt = str(date_or_month or "").strip()
    do_archives = str(search_archives).lower() in ("true", "1", "yes") if isinstance(search_archives, (str, int)) else bool(search_archives)
    lim = _coerce_int(limit, default=3, low=1, high=20)
    fmt = _coerce_format(format, default="compact")

    if not clean_q and not clean_comp and resolved_id is None and not clean_url:
        return {"error": "Must specify at least one search criterion: query, company, job_id, or url."}

    matched_jobs: list[dict[str, Any]] = []

    # 1. Search in active SQLite jobs.db
    conn = _connect_jobs_db()
    if conn:
        try:
            if resolved_id is not None:
                row = conn.execute("SELECT id, date_key, data FROM jobs WHERE id = ?", (resolved_id,)).fetchone()
                if row:
                    try:
                        d = json.loads(row[2])
                        matched_jobs.append({
                            "id": row[0],
                            "title": d.get("title", ""),
                            "company": d.get("company", ""),
                            "location": d.get("location", "Unknown"),
                            "date_posted": d.get("date_posted") or row[1],
                            "url": d.get("url") or d.get("link", ""),
                            "source": d.get("source") or d.get("site", "jobs.db"),
                            "level": d.get("level", ""),
                            "description": d.get("description", ""),
                            "found_in": f"jobs.db (id:{row[0]})",
                        })
                    except Exception:
                        pass
            elif clean_url:
                rows = conn.execute("SELECT id, date_key, data FROM jobs WHERE data LIKE ? LIMIT ?", (f"%{clean_url}%", lim)).fetchall()
                for r in rows:
                    try:
                        d = json.loads(r[2])
                        matched_jobs.append({
                            "id": r[0],
                            "title": d.get("title", ""),
                            "company": d.get("company", ""),
                            "location": d.get("location", "Unknown"),
                            "date_posted": d.get("date_posted") or r[1],
                            "url": d.get("url") or d.get("link", ""),
                            "source": d.get("source") or d.get("site", "jobs.db"),
                            "level": d.get("level", ""),
                            "description": d.get("description", ""),
                            "found_in": f"jobs.db (id:{r[0]})",
                        })
                    except Exception:
                        pass
            else:
                where_clauses = []
                params = []
                if target_dt:
                    where_clauses.append("date_key LIKE ?")
                    params.append(f"{target_dt}%")
                if clean_q:
                    words = [w.strip() for w in clean_q.split() if len(w.strip()) > 1]
                    if len(words) > 1:
                        token_clauses = []
                        for w in words:
                            token_clauses.append("(LOWER(json_extract(data, '$.title')) LIKE ? OR LOWER(json_extract(data, '$.description')) LIKE ?)")
                            params.extend([f"%{w}%", f"%{w}%"])
                        where_clauses.append(f"({' AND '.join(token_clauses)})")
                    else:
                        where_clauses.append("(LOWER(json_extract(data, '$.title')) LIKE ? OR LOWER(json_extract(data, '$.description')) LIKE ?)")
                        params.extend([f"%{clean_q}%", f"%{clean_q}%"])
                if clean_comp:
                    where_clauses.append("LOWER(json_extract(data, '$.company')) LIKE ?")
                    params.append(f"%{clean_comp}%")

                where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
                db_limit = max(lim * 50, 500) if clean_loc else lim
                sql = f"SELECT id, date_key, data FROM jobs {where_sql} ORDER BY id DESC LIMIT ?"
                params.append(db_limit)
                for r in conn.execute(sql, params):
                    try:
                        d = json.loads(r[2])
                        if clean_loc:
                            from services.job_service import matches_channel_location
                            if not matches_channel_location(d.get("location") or "", clean_loc):
                                continue
                        matched_jobs.append({
                            "id": r[0],
                            "title": d.get("title", ""),
                            "company": d.get("company", ""),
                            "location": d.get("location", "Unknown"),
                            "date_posted": d.get("date_posted") or r[1],
                            "url": d.get("url") or d.get("link", ""),
                            "source": d.get("source") or d.get("site", "jobs.db"),
                            "level": d.get("level", ""),
                            "description": d.get("description", ""),
                            "found_in": f"jobs.db (id:{r[0]})",
                        })
                        if len(matched_jobs) >= lim:
                            break
                    except Exception:
                        pass
        finally:
            conn.close()

    # 2. Search in historical weekly JSON zips if needed
    if do_archives and len(matched_jobs) < lim:
        archives_dir = JBA_DIR / "jobs"
        if archives_dir.is_dir():
            month_dirs = sorted([d for d in archives_dir.iterdir() if d.is_dir() and re.match(r"^\d{4}-\d{2}$", d.name)], reverse=True)
            for mdir in month_dirs:
                if target_dt and not mdir.name.startswith(target_dt[:7]):
                    continue
                zip_files = sorted(mdir.glob("*.zip"), reverse=True)
                for zf_path in zip_files:
                    try:
                        with zipfile.ZipFile(zf_path, "r") as zf:
                            for name in zf.namelist():
                                if not name.endswith(".json") or not re.match(r"^\d{4}-\d{2}-\d{2}\.json$", name):
                                    continue
                                if target_dt and len(target_dt) == 10 and not name.startswith(target_dt):
                                    continue
                                try:
                                    raw = json.loads(zf.read(name).decode("utf-8"))
                                    items = raw if isinstance(raw, list) else raw.get("jobs", [])
                                    for it in items:
                                        t = str(it.get("title") or "")
                                        c = str(it.get("company") or "")
                                        u = str(it.get("url") or it.get("job_url") or it.get("link") or "")
                                        jid = it.get("id")
                                        if resolved_id is not None and str(jid or "") != str(resolved_id):
                                            continue
                                        if clean_url and clean_url not in u:
                                            continue
                                        if clean_q:
                                            words = [w.strip() for w in clean_q.split() if len(w.strip()) > 1]
                                            t_low = t.lower()
                                            d_low = str(it.get("description") or "").lower()
                                            if words:
                                                if not all(w in t_low or w in d_low for w in words):
                                                    continue
                                            elif clean_q not in t_low and clean_q not in d_low:
                                                continue
                                        if clean_comp and clean_comp not in c.lower():
                                            continue
                                        if clean_loc:
                                            from services.job_service import matches_channel_location
                                            if not matches_channel_location(it.get("location") or "", clean_loc):
                                                continue
                                        matched_jobs.append({
                                            "id": it.get("id"),
                                            "title": t,
                                            "company": c,
                                            "location": it.get("location") or "Unknown",
                                            "date_posted": it.get("date_posted") or it.get("date") or name.replace(".json", ""),
                                            "url": u,
                                            "source": it.get("source") or it.get("site") or "archive",
                                            "level": it.get("level", ""),
                                            "description": it.get("description", ""),
                                            "found_in": f"{zf_path.name}/{name}",
                                        })
                                        if len(matched_jobs) >= lim:
                                            break
                                except Exception:
                                    continue
                                if len(matched_jobs) >= lim:
                                    break
                    except Exception:
                        continue
                    if len(matched_jobs) >= lim:
                        break
                if len(matched_jobs) >= lim:
                    break

    if fmt == "json":
        return {
            "query": clean_q,
            "company": clean_comp,
            "job_id": resolved_id,
            "url": clean_url,
            "matched_count": len(matched_jobs),
            "jobs": matched_jobs,
        }

    if not matched_jobs:
        return f"No matching job found for query='{clean_q}', company='{clean_comp}', id='{resolved_id}', url='{clean_url}'."

    lines = [f"Found {len(matched_jobs)} matching job record(s):", "=" * 70]
    for j in matched_jobs:
        id_str = f"[id:{j['id']}] " if j.get('id') is not None else ""
        lines.append(f"{id_str}{j.get('title')} @ {j.get('company')} ({j.get('location')})")
        lines.append(f"  Found in: {j.get('found_in')} | Posted: {j.get('date_posted')} | Source: {j.get('source')}")
        if j.get("url"):
            lines.append(f"  URL: {j.get('url')}")
        desc = j.get("description", "")
        if desc:
            snippet = desc[:200].replace("\n", " ").strip()
            lines.append(f"  Description snippet: {snippet}...")
        lines.append("-" * 70)
    return "\n".join(lines)


_ATS_BOARD_URLS = {
    "greenhouse": "https://boards.greenhouse.io/{slug}", "lever": "https://jobs.lever.co/{slug}",
    "ashby": "https://jobs.ashbyhq.com/{slug}", "bamboohr": "https://{slug}.bamboohr.com/careers",
    "workable": "https://apply.workable.com/{slug}",
    "smartrecruiters": "https://careers.smartrecruiters.com/{slug}",
    "breezy": "https://{slug}.breezy.hr", "recruitee": "https://{slug}.recruitee.com",
    "teamtailor": "https://{slug}.teamtailor.com", "rippling": "https://{slug}.rippling-ats.com",
    "jobvite": "https://jobs.jobvite.com/{slug}", "jazzhr": "https://{slug}.applytojob.com",
    "personio": "https://{slug}.jobs.personio.de", "gem": "https://jobs.gem.com/{slug}",
    "adp": "https://workforcenow.adp.com/mascsr/default/mdf/recruitment/recruitment.html?cid={slug}",
    "eightfold": "https://{slug}.eightfold.ai/careers", "manatal": "https://www.careers-page.com/{slug}",
    "pinpoint": "https://{slug}.pinpointhq.com",
    "amazon": "https://www.amazon.jobs/en/search?normalized_country_code[]={slug}",
}


def _ats_board_url(platform: str, slug: str) -> str:
    p = platform.lower()
    if p == "ukg" and slug.count("/") == 2:  # host/tenant/board-guid
        host, tenant, board = slug.split("/")
        return f"https://{host}.ultipro.com/{tenant.upper()}/JobBoard/{board}"
    if p == "taleo" and slug.count("/") == 1:  # host/careersection
        host, section = slug.split("/")
        return f"https://{host}.taleo.net/careersection/{section}/jobsearch.ftl"
    if p == "avature" and slug.count("/") == 1:  # host/portal
        host, portal = slug.split("/")
        return f"https://{host}.avature.net/{portal}/SearchJobs"
    return _ATS_BOARD_URLS.get(p, "https://{p}/{slug}").format(p=p, slug=slug)


@mcp.tool(
    description=(
        "Summarise the job archive over the last `days` days: total count, posting breakdown by source board, "
        "and top hiring companies. Top companies list is clamped to avoid token bloat."
    ),
    annotations=READ_ONLY,
)
@_compact_by_default
def archive_stats(days: Any = 7, top: Any = 10, format: Any = "compact") -> dict[str, Any] | str:
    from services.job_match import window_dates

    days_val = _coerce_int(days, 7, 1, MAX_WINDOW_DAYS)
    top_val = _coerce_int(top, 10, 1, 50)
    dates = window_dates(days_val)

    conn = _connect_jobs_db()
    if conn is not None:
        try:
            start_date = (date.today() - timedelta(days=days_val - 1)).strftime("%Y-%m-%d")
            total_jobs = conn.execute("SELECT count(*) FROM jobs WHERE date_key >= ?", (start_date,)).fetchone()[0]
            cursor = conn.execute(
                "SELECT data FROM jobs WHERE date_key >= ? ORDER BY id DESC LIMIT 2500",
                (start_date,),
            )
            by_source = Counter()
            by_company = Counter()
            with_desc = 0
            for row in cursor:
                try:
                    d = json.loads(row["data"])
                    by_source[d.get("_source_site") or d.get("site") or "unknown"] += 1
                    if d.get("company"):
                        by_company[d.get("company")] += 1
                    if d.get("description"):
                        with_desc += 1
                except Exception:
                    continue

            return {
                "days": days_val,
                "dates_scanned": dates,
                "total_jobs": total_jobs,
                "sampled_for_breakdown": min(total_jobs, 2500),
                "by_source": dict(by_source.most_common(20)),
                "top_companies": dict(by_company.most_common(top_val)),
            }
        finally:
            conn.close()

    from services.job_match import load_window_jobs

    jobs, dates = load_window_jobs(days_val)
    by_source = Counter(job.site_label or "unknown" for job in jobs)
    by_company = Counter(job.company for job in jobs if job.company)

    return {
        "days": days_val,
        "dates_scanned": dates,
        "total_jobs": len(jobs),
        "with_description": sum(1 for job in jobs if job.description),
        "by_source": dict(by_source.most_common(20)),
        "top_companies": dict(by_company.most_common(top_val)),
    }


@mcp.tool(
    description=(
        "List all archive dates holding data, newest first, with daily posting counts for recent dates. "
        "Useful for determining available data windows."
    ),
    annotations=READ_ONLY,
)
@_compact_by_default
def archive_days(count_recent: Any = 7, format: Any = "compact") -> dict[str, Any] | str:
    count_val = _coerce_int(count_recent, 7, 0, 60)
    conn = _connect_jobs_db()
    if conn is not None:
        try:
            rows = conn.execute("SELECT DISTINCT date_key FROM jobs ORDER BY date_key DESC").fetchall()
            dates = [str(r["date_key"]) for r in rows]
            recent = dates[:count_val]
            counts: dict[str, int] = {}
            for d in recent:
                cnt_row = conn.execute("SELECT count(*) FROM jobs WHERE date_key = ?", (d,)).fetchone()
                counts[d] = int(cnt_row[0]) if cnt_row else 0
            return {
                "total_days": len(dates),
                "newest": dates[0] if dates else None,
                "oldest": dates[-1] if dates else None,
                "dates": recent,
                "recent_counts": counts,
            }
        finally:
            conn.close()

    from services.jba.merge_data import daily_log_count, list_log_dates

    dates = list_log_dates()
    return {
        "total_days": len(dates),
        "newest": dates[0] if dates else None,
        "oldest": dates[-1] if dates else None,
        "dates": dates[:count_val],
        "recent_counts": {d: daily_log_count(d) for d in dates[:count_val]},
    }


# ---------------------------------------------------------------------------
# Priority 2: Bot Runtime Health & Configuration (Zero Quota, Tiny Footprint)
# ---------------------------------------------------------------------------

@mcp.tool(
    description=(
        "Check bot runtime state: process liveness, PID, uptime, active job/reddit channels count, "
        "and recent error summary. Low token footprint (<100 tokens)."
    ),
    annotations=READ_ONLY,
)
@_compact_by_default
def get_bot_status(format: Any = "compact") -> dict[str, Any] | str:
    from services import platform_support

    pid: int | None = None
    for pid_file in (ROOT / ".bot.pid", ROOT / ".bot.lock"):
        if pid_file.exists():
            try:
                raw = pid_file.read_text(encoding="utf-8").strip()
                if raw.startswith("{"):
                    pid = int(json.loads(raw)["pid"])
                else:
                    pid = int(raw)
                break
            except Exception:
                pass

    is_running = False
    if pid is not None and pid > 0:
        is_running = platform_support.is_process_alive(pid)

    started_at_str = None
    uptime_str = "not running"
    last_start_file = ROOT / ".last_start.txt"
    if last_start_file.exists():
        try:
            started_at_str = last_start_file.read_text(encoding="utf-8").strip()
            if is_running and started_at_str:
                dt = datetime.fromisoformat(started_at_str)
                delta = datetime.now(timezone.utc) - dt.astimezone(timezone.utc)
                hours = int(delta.total_seconds() // 3600)
                minutes = int((delta.total_seconds() % 3600) // 60)
                uptime_str = f"{hours}h {minutes}m"
        except Exception:
            pass

    job_channels_count = 0
    reddit_channels_count = 0
    if BOT_STATE_PATH.exists():
        try:
            state = json.loads(BOT_STATE_PATH.read_text(encoding="utf-8"))
            job_channels_count = sum(
                1 for _, cfg in (state.get("channel_job_settings") or {}).items()
                if cfg.get("enabled", False)
            )
            reddit_channels_count = sum(
                1 for _, cfg in (state.get("channel_reddit_settings") or {}).items()
                if cfg.get("enabled", False)
            )
        except Exception:
            pass

    headers = _interaction_error_headers(max_bytes=16384)
    recent_error_line = headers[-1] if headers else None

    return {
        "status": "running" if is_running else "stopped",
        "pid": pid if is_running else None,
        "uptime": uptime_str,
        "started_at": started_at_str,
        "active_job_channels": job_channels_count,
        "active_reddit_channels": reddit_channels_count,
        "last_interaction_error": recent_error_line,
        "last_interaction_error_logged": _age_text(INTERACTION_ERRORS_LOG) if recent_error_line else None,
    }


@mcp.tool(
    description=(
        "Inspect configured Discord channel search profiles and watcher settings. "
        "`channel_id` accepts raw IDs ('1482891850439458857'), mentions ('<#1482891850439458857>'), "
        "or channel names ('ece-job-goon', '#general'). Omit to list all channels."
    ),
    annotations=READ_ONLY,
)
@_compact_by_default
def get_channel_config(
    channel_id: Any = None,
    kind: Any = "all",
    format: Any = "compact",
) -> dict[str, Any] | str:
    from services import job_service
    from state.store import RuntimeStore

    def _repeats(cfg: dict[str, Any]) -> dict[str, Any]:
        # What send_watcher_message enforces for this channel's Repeats toggle.
        allowed = job_service.repeats_allowed(cfg)
        return {
            "repeats": "allowed" if allowed else "blocked",
            "dedup_window_days": job_service.DEDUP_JOB_WINDOW_DAYS,
            "cross_platform_window_days": None if allowed else job_service.DEDUP_CROSS_PLATFORM_WINDOW_DAYS,
        }

    store = RuntimeStore(BOT_STATE_PATH)
    store.load()

    kind_str = str(kind).strip().lower() if kind else "all"
    include_jobs = kind_str in ("all", "jobs", "job", "both")
    include_reddit = kind_str in ("all", "reddit", "both")

    resolved_cid = _resolve_channel_id(channel_id) if channel_id is not None else ""
    if resolved_cid and not resolved_cid.isdigit():
        # An unmatched name must not answer with every channel's config.
        return {"error": f"No channel named '{resolved_cid}'; pass its id or an exact name"}

    if resolved_cid:
        cid_int = int(resolved_cid) if resolved_cid.isdigit() else None
        if cid_int is not None:
            result: dict[str, Any] = {"channel_id": cid_int}
            if include_jobs:
                job_cfg = store.get_job_settings(cid_int)
                seen_count = len(store.channel_job_seen.get(cid_int, {}))
                result["job_settings"] = {
                    "enabled": job_cfg.get("enabled", False),
                    "keywords": job_cfg.get("keywords"),
                    "location": job_cfg.get("location"),
                    "radius_miles": job_cfg.get("radius_miles"),
                    "role_filters": job_cfg.get("role_filters"),
                    "exclusion_terms": job_cfg.get("exclusion_terms"),
                    "hours_old": job_cfg.get("hours_old"),
                    "refresh_seconds": job_cfg.get("refresh_seconds"),
                    "sites": job_cfg.get("sites"),
                    "seen_postings_count": seen_count,
                    **_repeats(job_cfg),
                }
            if include_reddit:
                reddit_cfg = store.get_reddit_settings(cid_int)
                result["reddit_settings"] = {
                    "enabled": reddit_cfg.get("enabled", False),
                    "subreddits": reddit_cfg.get("subreddits"),
                    "sort": reddit_cfg.get("sort"),
                    "time_filter": reddit_cfg.get("time_filter"),
                    "refresh_seconds": reddit_cfg.get("refresh_seconds"),
                }
            return result

    # Summary of all channels
    channels: list[dict[str, Any]] = []
    all_channel_ids = set()
    if include_jobs:
        all_channel_ids.update(store.channel_job_settings.keys())
    if include_reddit:
        all_channel_ids.update(store.channel_reddit_settings.keys())

    for cid in sorted(all_channel_ids):
        summary: dict[str, Any] = {"channel_id": cid}
        if include_jobs and cid in store.channel_job_settings:
            j = store.channel_job_settings[cid]
            summary["job"] = {
                "enabled": j.get("enabled", False),
                "keywords": j.get("keywords", ""),
                "location": j.get("location", ""),
                "seen_count": len(store.channel_job_seen.get(cid, {})),
                "repeats": _repeats(j)["repeats"],
            }
        if include_reddit and cid in store.channel_reddit_settings:
            r = store.channel_reddit_settings[cid]
            summary["reddit"] = {
                "enabled": r.get("enabled", False),
                "subreddits": r.get("subreddits", []),
            }
        channels.append(summary)

    return {
        "total_channels": len(channels),
        "channels": channels,
    }


# ---------------------------------------------------------------------------
# Priority 3: ATS Intelligence & Company Directory
# ---------------------------------------------------------------------------

@mcp.tool(
    description=(
        "Look up a company across 27 ATS platforms (Workday, Greenhouse, Lever, Ashby, etc.) "
        "to check whether it is tracked, its platform slug, status (live vs dead/cooldown), "
        "and career board URL."
    ),
    annotations=READ_ONLY,
)
@_compact_by_default
def lookup_ats_company(
    query: Any,
    platform: Any = "",
    limit: Any = 10,
    format: Any = "compact",
) -> dict[str, Any] | str:
    from services import ats_service

    needle = _coerce_query_str(query).lower()
    if not needle:
        return {"error": "query cannot be empty"}

    lists = _company_lists()
    limit_val = _coerce_int(limit, 10, 1, 50)
    target_platform = str(platform).strip().lower() if platform else ""

    matches: list[dict[str, Any]] = []
    for plat, slugs in lists.items():
        if target_platform and plat != target_platform:
            continue
        dead_slugs = ats_service._load_dead_slugs(plat)
        for slug in slugs:
            if needle in slug.lower():
                is_dead = slug in dead_slugs
                url = _ats_board_url(plat, slug)
                matches.append({
                    "platform": plat,
                    "slug": slug,
                    "status": "dead/cooldown" if is_dead else "live",
                    "url": url,
                })
                if len(matches) >= limit_val:
                    break
        if len(matches) >= limit_val:
            break

    return {
        "query": needle,
        "platform_filter": target_platform or "all",
        "total_found": len(matches),
        "matches": matches,
    }


@mcp.tool(
    description=(
        "ATS scraping coverage per platform: how many company slugs are configured, "
        "how many are marked dead (404/empty), and platform refusal/circuit-breaker status."
    ),
    annotations=READ_ONLY,
)
@_compact_by_default
def ats_coverage(format: Any = "compact") -> dict[str, Any] | str:
    from services import ats_service

    lists = _company_lists()
    platforms = {}
    refusal_report = ats_service.refusal_report() if hasattr(ats_service, "refusal_report") else {}

    for platform in sorted(ats_service.ATS_PLATFORMS):
        slugs = lists.get(platform, [])
        dead = ats_service._load_dead_slugs(platform)
        platforms[platform] = {
            "configured": len(slugs),
            "dead": len(dead),
            "live": max(0, len(slugs) - len(dead)),
            "refusals": refusal_report.get(platform, 0),
        }

    return {
        "platforms": platforms,
        "total_configured": sum(p["configured"] for p in platforms.values()),
        "total_dead": sum(p["dead"] for p in platforms.values()),
        "company_lists_present": bool(lists),
    }


# ---------------------------------------------------------------------------
# Priority 4: Resume Profiles & Local Match Scoring (95%+ Token Reduction)
# ---------------------------------------------------------------------------

@mcp.tool(
    description=(
        "List all available user resume profiles in the local cache, showing presence of "
        "baseinfo.txt, instructions.txt, and LaTeX templates."
    ),
    annotations=READ_ONLY,
)
@_compact_by_default
def list_resume_profiles(format: Any = "compact") -> dict[str, Any] | str:
    if not RESUMES_CACHE_PATH.exists():
        return {"profiles": [], "message": "No resumes cache directory found"}

    profiles = []
    for d in sorted(RESUMES_CACHE_PATH.iterdir()):
        if d.is_dir() and not d.name.startswith("."):
            profiles.append({
                "profile_key": d.name,
                "has_baseinfo": (d / "baseinfo.txt").exists(),
                "has_instructions": (d / "instructions.txt").exists(),
                "has_template": (d / "template.tex").exists(),
                "has_structured": (d / "structured_config.json").exists(),
            })

    return {
        "total_profiles": len(profiles),
        "profiles": profiles,
    }


@mcp.tool(
    description=(
        "Retrieve resume profile information for a user. `section` can be 'baseinfo', "
        "'instructions', 'structured', or 'all'. Large templates are omitted by default."
    ),
    annotations=READ_ONLY,
)
@_compact_by_default
def get_resume_profile(
    profile_key: Any,
    section: Any = "baseinfo",
    max_chars: Any = 4000,
    format: Any = "compact",
) -> dict[str, Any] | str:
    from services.job_match import resolve_profile_dir

    pkey = _clean_profile_key(profile_key)
    pdir = resolve_profile_dir(pkey, RESUMES_CACHE_PATH)
    if not pdir.exists():
        return {"error": f"Profile '{pkey}' not found"}

    sec = str(section).strip().lower() if section else "baseinfo"
    max_c = _coerce_int(max_chars, 4000, 100, 25000)
    res: dict[str, Any] = {"profile_key": pkey}

    def _read_file(filename: str, limit: int | None = max_c) -> str | None:
        f = pdir / filename
        if f.exists():
            try:
                return f.read_text(encoding="utf-8", errors="replace")[:limit]
            except Exception:
                return None
        return None

    if sec in ("baseinfo", "base", "info", "all"):
        res["baseinfo"] = _read_file("baseinfo.txt")
    if sec in ("instructions", "prompt", "rules", "all"):
        res["instructions"] = _read_file("instructions.txt")
    if sec in ("structured", "json", "all"):
        # Whole file: cut at max_chars it is not JSON any more, and the tool raised.
        struct_text = _read_file("structured_config.json", limit=None)
        try:
            res["structured_config"] = json.loads(struct_text) if struct_text else None
        except json.JSONDecodeError as exc:
            res["structured_config"] = {"error": f"structured_config.json is not valid JSON: {exc}"}

    return res


def _best_jobs_report(
    profile_key: Any, window: Any, channel_id: Any, limit: int, neural: bool, dim: int | None,
) -> tuple[Any, str]:
    """job_match.best_jobs -- what .bestjobs runs -- or (None, why not).

    No LLM settings and no description fetching, so nothing is spent: the
    ranking is .bestjobs' own prefilter, and with ``neural`` its Nomic judge
    over the shortlist. ``channel_id`` scopes the archive to that channel's
    watcher settings the way the command does in the channel it is run from.
    """
    from services import job_match

    from services.resumes.resume import profile_cache_dir

    pkey = _clean_profile_key(profile_key)
    # The bot falls back to the example profile for a key with no seed; a
    # report for a named profile must not quietly rank somebody else's.
    resolved = job_match.resolve_profile_dir(pkey, RESUMES_CACHE_PATH)
    if resolved != profile_cache_dir(pkey, RESUMES_CACHE_PATH):
        return None, f"Profile '{pkey}' has no resume seed (.bestjobs would fall back to '{resolved.name}')"
    win = str(window or "day").strip().lower()
    if win not in job_match.WINDOW_DAYS:
        win = "day" if _coerce_int(window, 1, 1, 30) <= 1 else "week"
    scope: dict[str, Any] = {}
    if channel_id not in (None, ""):
        cid, error = _state_channel(channel_id)
        if error:
            return None, error
        settings = _open_store().get_job_settings(cid)
        scope = {
            "role_filters": settings["role_filters"],
            "exclusion_terms": settings["exclusion_terms"],
            "location": str(settings.get("location") or ""),
        }
    report = job_match.best_jobs(
        pkey,
        window=win,
        limit=limit,
        settings=None,
        cache_root=RESUMES_CACHE_PATH,
        enrich=False,
        use_neural_judge=neural,
        neural_dim=dim if neural else None,
        **scope,
    )
    return report, win


def _match_entry(match: Any) -> dict[str, Any]:
    job, score = match.job, match.score
    return {
        "score": round(score.total, 4),
        "title": job.title,
        "company": job.company,
        "location": job.location,
        "url": job.link,
        "source": job.site_label,
        "date_posted": job.date_posted,
        "matched_skills": list(score.matched_anchors),
        "matched_roles": list(score.matched_roles),
        "components": score.components,
        "judge_reason": score.llm_reason or "",
        "plan_entries": list(score.plan_entries or ()),
    }


@mcp.tool(
    description=(
        "Rank archived jobs for a resume profile with .bestjobs' own prefilter (job_match.best_jobs "
        "without a judge): the bot's window loading and dedup, then skill, role, level and location "
        "scoring. window: 'day' or 'week', the command's two windows. channel_id scopes the archive to "
        "that channel's role filters, exclusions and location, as the command does. Zero LLM cost."
    ),
    annotations=READ_ONLY,
)
def match_jobs_for_profile(
    profile_key: Any,
    window: Any = "day",
    channel_id: Any = None,
    limit: Any = 5,
    format: Any = "compact",
) -> dict[str, Any] | str:
    limit_val = _coerce_int(limit, 5, 1, 20)
    format_val = _coerce_format(format, "compact")
    report, win = _best_jobs_report(profile_key, window, channel_id, limit_val, neural=False, dim=None)
    if report is None:
        return {"error": win}
    matches = [_match_entry(m) for m in report.matches]
    if format_val == "json":
        return {
            "profile_key": report.profile_key,
            "window": win,
            "dates": report.dates,
            "scanned": report.scanned,
            "profile_empty": report.profile_empty,
            "matches": matches,
        }

    lines = [f"Top {len(matches)} matches for profile '{report.profile_key}' (window: {win}, scanned: {report.scanned}):"]
    if report.profile_empty:
        lines.append("Profile has no text; these scores carry no signal.")
    for idx, m in enumerate(matches, start=1):
        lines.append(f"#{idx} [{m['score']:.2f}] {m['title']} @ {m['company']} | {m['location']} | {m['source']}")
        lines.append(
            f"    Skills: {', '.join(m['matched_skills']) or 'none'} | Role: {', '.join(m['matched_roles']) or 'none'}"
            + (f" | {m['url']}" if m["url"] else "")
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Priority 5: Discord Portal & Live Channel Messages
# ---------------------------------------------------------------------------

def _discord_headers() -> dict[str, str] | None:
    token = os.getenv("discordtoken") or os.getenv("DISCORD_TOKEN")
    if not token:
        # The bot's own .env parser, so this works without python-dotenv installed.
        from config import load_env

        vals = load_env(ROOT / ".env")
        token = vals.get("discordtoken") or vals.get("DISCORD_TOKEN")
    if not token:
        return None
    return {
        "Authorization": f"Bot {token}",
        "User-Agent": "JobBot-MCP/1.0",
        "Accept": "application/json",
    }


@mcp.tool(
    description=(
        "Directly query the Discord API to list servers and channels the bot can see. "
        "Returns human-readable channel names, IDs, types (text/voice/announcement), and topics."
    ),
    annotations=READ_ONLY,
)
@_compact_by_default
def list_discord_channels(guild_id: Any = "", format: Any = "compact") -> dict[str, Any] | str:
    import requests

    headers = _discord_headers()
    if not headers:
        return {"error": "No discordtoken found in environment or .env"}

    gid_str = str(guild_id).strip() if guild_id else ""
    guild_ids: list[tuple[str, str]] = []
    if gid_str:
        guild_ids.append((gid_str, "Specified Guild"))
    else:
        try:
            r = requests.get("https://discord.com/api/v10/users/@me/guilds", headers=headers, timeout=5.0)
            if r.status_code == 200:
                guild_ids = [(str(g["id"]), str(g.get("name", "Unknown"))) for g in r.json()]
            else:
                return {"error": f"Failed to fetch guilds: HTTP {r.status_code}", "detail": r.text[:200]}
        except Exception as exc:
            return {"error": f"Network error contacting Discord: {exc}"}

    all_channels: list[dict[str, Any]] = []
    type_names = {0: "text", 2: "voice", 4: "category", 5: "announcement", 15: "forum"}

    for gid, gname in guild_ids:
        try:
            r = requests.get(f"https://discord.com/api/v10/guilds/{gid}/channels", headers=headers, timeout=5.0)
            if r.status_code != 200:
                continue
            for c in r.json():
                ctype = c.get("type", 0)
                cid = str(c["id"])
                cname = str(c.get("name", ""))
                _CHANNEL_NAME_CACHE[cname.lower()] = cid
                all_channels.append({
                    "id": cid,
                    "name": cname,
                    "type": type_names.get(ctype, f"type_{ctype}"),
                    "guild_id": gid,
                    "guild_name": gname,
                    "topic": c.get("topic") or "",
                })
        except Exception:
            continue

    return {
        "total_channels": len(all_channels),
        "channels": all_channels,
    }


@mcp.tool(
    description=(
        "Retrieve live messages directly from a Discord channel. `channel_id` accepts raw IDs ('1482891850439458857'), "
        "channel mentions ('<#1482891850439458857>'), or channel names ('ece-job-goon', '#general'). "
        "In 'compact' mode (default), returns clean single-line summaries of authors, text, and embeds."
    ),
    annotations=READ_ONLY,
)
def get_channel_messages(
    channel_id: Any,
    limit: Any = 5,
    format: Any = "compact",
) -> dict[str, Any] | str:
    import requests

    headers = _discord_headers()
    if not headers:
        return "Error: No discordtoken found in environment or .env"

    resolved_cid = _resolve_channel_id(channel_id)
    if not resolved_cid:
        return f"Error: Could not resolve channel '{channel_id}'"

    limit_val = _coerce_int(limit, 5, 1, 25)
    format_val = _coerce_format(format, "compact")

    try:
        url = f"https://discord.com/api/v10/channels/{resolved_cid}/messages?limit={limit_val}"
        r = requests.get(url, headers=headers, timeout=6.0)
        if r.status_code != 200:
            return f"Error: Failed to fetch messages from Discord: HTTP {r.status_code} ({r.text[:150]})"
        raw_msgs = r.json()
    except Exception as exc:
        return f"Error: Network failure contacting Discord: {exc}"

    messages = []
    for m in raw_msgs:
        author = m.get("author", {})
        username = author.get("username", "unknown")
        is_bot = author.get("bot", False)
        content = m.get("content", "").strip()

        embed_summaries = []
        for e in m.get("embeds", []):
            title = e.get("title") or ""
            desc = (e.get("description") or "").replace("\n", " ")[:60]
            fields = [f.get("name") for f in e.get("fields", []) if f.get("name")]
            parts = [p for p in (title, desc, f"Fields: {fields[:3]}" if fields else "") if p]
            if parts:
                embed_summaries.append(" | ".join(parts))

        attachments = [a.get("url") for a in m.get("attachments", []) if a.get("url")]

        messages.append({
            "id": str(m.get("id")),
            "author": username,
            "is_bot": is_bot,
            "timestamp": m.get("timestamp"),
            "content": content,
            "embeds": embed_summaries,
            "attachments": attachments,
        })

    if format_val == "compact":
        lines = [f"Retrieved {len(messages)} messages from channel {channel_id} (id: {resolved_cid}):", "-" * 60]
        for msg in messages:
            bot_tag = " [BOT]" if msg["is_bot"] else ""
            ts = (msg["timestamp"] or "")[:19].replace("T", " ")
            text = msg["content"].replace("\n", " ") if msg["content"] else ""
            embed_text = ""
            if msg["embeds"]:
                embed_text = f" [Embed: {' ; '.join(msg['embeds'])}]"
            attach_text = f" [Files: {len(msg['attachments'])}]" if msg["attachments"] else ""
            lines.append(f"[{ts}] {msg['author']}{bot_tag}: {text}{embed_text}{attach_text}")
        lines.append("-" * 60)
        return "\n".join(lines)

    return {
        "channel_id": resolved_cid,
        "returned": len(messages),
        "messages": messages,
    }


@mcp.tool(
    description=(
        "Retrieve pinned messages or cheatsheets from a Discord channel. `channel_id` accepts raw IDs, "
        "mentions ('<#1482891850439458857>'), or channel names ('ece-job-goon', '#general')."
    ),
    annotations=READ_ONLY,
)
def get_channel_pins(
    channel_id: Any,
    limit: Any = 5,
    format: Any = "compact",
) -> dict[str, Any] | str:
    import requests

    headers = _discord_headers()
    if not headers:
        return "Error: No discordtoken found in environment or .env"

    resolved_cid = _resolve_channel_id(channel_id)
    if not resolved_cid:
        return f"Error: Could not resolve channel '{channel_id}'"

    limit_val = _coerce_int(limit, 5, 1, 20)
    format_val = _coerce_format(format, "compact")

    try:
        url = f"https://discord.com/api/v10/channels/{resolved_cid}/pins"
        r = requests.get(url, headers=headers, timeout=6.0)
        if r.status_code != 200:
            return f"Error: Failed to fetch pins from Discord: HTTP {r.status_code} ({r.text[:150]})"
        raw_pins = r.json()[:limit_val]
    except Exception as exc:
        return f"Error: Network failure contacting Discord: {exc}"

    pins = []
    for m in raw_pins:
        author = m.get("author", {})
        username = author.get("username", "unknown")
        content = m.get("content", "").strip()
        embed_titles = [e.get("title") for e in m.get("embeds", []) if e.get("title")]

        pins.append({
            "id": str(m.get("id")),
            "author": username,
            "timestamp": m.get("timestamp"),
            "content": content,
            "embed_titles": embed_titles,
        })

    if format_val == "compact":
        lines = [f"Found {len(pins)} pinned messages in channel {channel_id} (id: {resolved_cid}):", "-" * 60]
        for p in pins:
            ts = (p["timestamp"] or "")[:10]
            embeds = f" (Embed: {', '.join(p['embed_titles'])})" if p["embed_titles"] else ""
            txt = f": {p['content'][:120]}" if p["content"] else ""
            lines.append(f"[id:{p['id']}] [{ts}] {p['author']}{embeds}{txt}")
        lines.append("-" * 60)
        return "\n".join(lines)

    return {
        "channel_id": resolved_cid,
        "total_pins": len(pins),
        "pins": pins,
    }


# ---------------------------------------------------------------------------
# 6. Additional Catalog Tools: Sites, Rotation, Scoring, PDF & Bot Config
# ---------------------------------------------------------------------------

@mcp.tool(
    name="all_supported_job_sites",
    description="Returns the full list of external job sites and ATS boards supported by the bot's scrapers and search engine.",
    annotations=READ_ONLY,
)
@_compact_by_default
def all_supported_job_sites(format: Any = "compact") -> dict[str, Any] | str:
    from services import job_service
    sites = job_service.all_supported_job_sites()
    return {
        "total": len(sites),
        "sites": sites,
    }


@mcp.tool(
    name="refusal_report",
    description="Check whether any ATS platforms (Workday, Greenhouse, Ashby, etc.) currently have tripped circuit breakers or refusal streaks (HTTP 403/429 rate limits).",
    annotations=READ_ONLY,
)
@_compact_by_default
def refusal_report(format: Any = "compact") -> dict[str, Any] | str:
    from services import ats_service
    breakers = ats_service.refusal_report()
    return {
        "status": "tripped" if breakers else "healthy",
        "open_breakers": breakers,
        "total_open": len(breakers),
    }


@mcp.tool(
    name="next_ats_rotation_batch",
    description="Inspect ATS company slug rotation progress and schedule across all 24 platforms. Shows completed cycles, head/tail progress, and next due platform.",
    annotations=READ_ONLY,
)
@_compact_by_default
def next_ats_rotation_batch(platform: Any = "", format: Any = "compact") -> dict[str, Any] | str:
    rotation_file = ROOT / ".bot_state.ats_rotation.json"
    if not rotation_file.exists():
        return {"error": "ATS rotation state file not found"}
    try:
        data = json.loads(rotation_file.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"error": f"Failed to read rotation state: {exc}"}

    plat_dict = data.get("platforms", {})
    target_platform = str(platform).strip().lower() if platform else ""
    if target_platform and target_platform in plat_dict:
        return {
            "platform": target_platform,
            "status": plat_dict[target_platform],
        }

    sorted_platforms = sorted(
        plat_dict.items(),
        key=lambda item: item[1].get("updated_at", 0),
    )
    summary = []
    for plat, info in sorted_platforms:
        summary.append({
            "platform": plat,
            "cycle_wraps": info.get("cycle_wraps", 0),
            "completed": info.get("fanout", {}).get("completed", 0),
            "submitted": info.get("fanout", {}).get("submitted", 0),
            "updated_at": info.get("updated_at"),
        })

    return {
        "total_platforms": len(plat_dict),
        "next_in_rotation": summary[0]["platform"] if summary else None,
        "platforms": summary,
    }


@mcp.tool(
    name="load_company_lists",
    description="Retrieve configured company slugs for an ATS platform (e.g. 'greenhouse', 'lever', 'ashby', 'workday') with pagination and search.",
    annotations=READ_ONLY,
)
@_compact_by_default
def load_company_lists(
    platform: Any = "greenhouse",
    limit: Any = 25,
    offset: Any = 0,
    search: Any = "",
    format: Any = "compact",
) -> dict[str, Any] | str:
    target_platform = str(platform or "greenhouse").strip().lower()
    lists = _company_lists()
    slugs = lists.get(target_platform, [])

    search_term = _coerce_query_str(search).lower()
    if search_term:
        slugs = [s for s in slugs if search_term in s.lower()]

    limit_val = _coerce_int(limit, 25, 1, 100)
    offset_val = _coerce_int(offset, 0, 0, 1000000)
    sliced = slugs[offset_val : offset_val + limit_val]

    return {
        "platform": target_platform,
        "total_companies": len(slugs),
        "offset": offset_val,
        "limit": limit_val,
        "companies": sliced,
    }


@mcp.tool(
    name="score_job",
    description="Deterministically score a specific job posting against a user's resume profile in local Python (0 LLM token cost). Returns breakdown of total score, matched skills, role fit, and seniority.",
    annotations=READ_ONLY,
)
def score_job(
    job_id: Any,
    profile_key: Any = "example",
    format: Any = "compact",
) -> dict[str, Any] | str:
    from services import job_match
    format_val = _coerce_format(format)
    raw_id = str(job_id or "").strip()
    # A URL is not an id: its digits run together would name some other row.
    is_url = "://" in raw_id
    resolved_id = None if is_url else _coerce_job_id(job_id)
    clean_pk = _clean_profile_key(profile_key) or "example"

    try:
        profile_dir = job_match.resolve_profile_dir(clean_pk)
        signal = job_match.build_profile_signal(profile_dir)
    except Exception as exc:
        return {"error": f"Failed to load profile '{clean_pk}': {exc}"}

    if not JOBS_DB_PATH.exists():
        return {"error": "jobs.db not found"}

    conn = None
    try:
        conn = _connect_jobs_db()
        if not conn:
            return {"error": "Failed to connect to jobs.db"}
        row = None
        if resolved_id is not None:
            row = conn.execute("SELECT id, date_key, data FROM jobs WHERE id = ?", (resolved_id,)).fetchone()
        elif is_url:
            # A non-ATS posting's dedup key is its URL, and that is indexed.
            # Only then the slow path: a substring scan of every stored record
            # (~1GB, seconds), which used to run for any id not found at all.
            row = conn.execute(
                "SELECT id, date_key, data FROM jobs WHERE dedup_key = ? LIMIT 1", (raw_id,)
            ).fetchone() or conn.execute(
                "SELECT id, date_key, data FROM jobs WHERE data LIKE ? LIMIT 1", (f"%{raw_id}%",)
            ).fetchone()
        if not row:
            return {"error": f"Job {job_id} not found in jobs.db, which holds only the current "
                             f"week; use find_specific_job or review_job_archives for older postings"}
        resolved_id = row[0]

        job_data = json.loads(row[2])
        job_data["id"] = row[0]
        archived_job = job_match._normalize_record(job_data)
        if not archived_job:
            return {"error": "Failed to normalize job record"}

        score = job_match.score_job(archived_job, signal)
    except Exception as exc:
        return {"error": f"Scoring failed: {exc}"}
    finally:
        if conn:
            conn.close()

    if format_val == "compact":
        return (
            f"Job #{resolved_id} '{archived_job.title}' @ {archived_job.company} scored {score.total:.2f} "
            f"for profile '{clean_pk}'.\n"
            f"Matched Skills: {', '.join(score.matched_anchors) or 'none'} | "
            f"Matched Roles: {', '.join(score.matched_roles) or 'none'} | "
            f"Components: {score.components}"
        )

    return {
        "job_id": resolved_id,
        "title": archived_job.title,
        "company": archived_job.company,
        "profile_key": clean_pk,
        "total_score": round(score.total, 4),
        "matched_skills": list(score.matched_anchors),
        "matched_roles": list(score.matched_roles),
        "components": score.components,
    }


@mcp.tool(
    name="audit_pdf_ats",
    description="Audit a resume PDF for ATS readability, extractable text, Type 3 bitmap fonts, and email detection. Zero LLM cost.",
    annotations=READ_ONLY,
)
@_compact_by_default
def audit_pdf_ats(
    profile_key: Any = "example",
    file_path: Any = "",
    format: Any = "compact",
) -> dict[str, Any] | str:
    from services.resumes import ats_check

    path: Path | None = None
    if file_path and str(file_path).strip():
        cand = Path(str(file_path).strip())
        if cand.is_file():
            path = cand
        elif (ROOT / cand).is_file():
            path = ROOT / cand

    if path is None:
        clean_pk = _clean_profile_key(profile_key) or "example"
        candidates = [
            ROOT / "tests" / "fixtures" / "ats" / "seed_pdflatex_ok.pdf",
            RESUMES_CACHE_PATH / clean_pk / "resume.pdf",
        ]
        for c in candidates:
            if c.is_file():
                path = c
                break

    if not path or not path.exists():
        return {"error": f"No PDF found to audit for profile '{profile_key}'"}

    try:
        audit = ats_check.audit_pdf_ats(path.read_bytes())
        return {
            "file": path.name,
            "status": audit.status,
            "summary": audit.summary(),
            "findings": audit.findings,
            "character_count": getattr(audit, "character_count", 0),
            "found_email": getattr(audit, "found_email", False),
        }
    except Exception as exc:
        return {"error": f"Failed to audit PDF: {exc}"}


@mcp.tool(
    name="get_browser_health",
    description="Check the health of the headless Playwright browser service used for Reddit and web scrapes. Returns ready state, session validity, and recent log events.",
    annotations=READ_ONLY,
)
@_compact_by_default
def get_browser_health(recent_lines: Any = 5, format: Any = "compact") -> dict[str, Any] | str:
    from services import browser_service
    limit_lines = _coerce_int(recent_lines, 5, 1, 50)

    ready = browser_service.is_ready()
    valid_session = browser_service.session_valid()

    raw_lines = _tail_lines(ROOT / ".browser_service.log", max_bytes=32768)
    tail_lines = [line.strip() for line in raw_lines[-limit_lines:] if line.strip()]

    return {
        "is_ready": ready,
        "session_valid": valid_session,
        "recent_logs": tail_lines,
    }


@mcp.tool(
    name="get_scheduler_diagnostics",
    description="Inspect live worker-to-request balance, thread pool capacity, active vs idle workers, queued commands vs background tasks, and in-flight blockers.",
    annotations=READ_ONLY,
)
def get_scheduler_diagnostics(format: Any = "compact") -> dict[str, Any] | str:
    format_val = _coerce_format(format)
    lines = _console_tail(max_bytes=65536)
    if not lines:
        return {"error": "No recent scheduler watchdog telemetry in bot logs"}

    sched_line = None
    flight_line = None
    for line in reversed(lines):
        if "[watchdog] scheduler:" in line and not sched_line:
            sched_line = line
        elif "[watchdog] scheduler oldest in-flight:" in line and not flight_line:
            flight_line = line
        if sched_line and flight_line:
            break

    if not sched_line:
        return {"error": "No recent scheduler watchdog telemetry in bot logs"}

    m = re.search(
        r"workers=(\d+)\(reserved=(\d+)\)\s+active=(\d+)\s+queued=(\d+)\s+"
        r"\(commands=(\d+),\s*aged=(\d+),\s*background=(\d+)\)\s+"
        r"completed=(\d+)\s+dropped=(\d+)\s+aged-up-total=(\d+)",
        sched_line,
    )
    if not m:
        return {"raw_scheduler_line": sched_line}

    (
        workers_str,
        reserved_str,
        active_str,
        queued_str,
        cmds_str,
        aged_str,
        bg_str,
        completed_str,
        dropped_str,
        aged_total_str,
    ) = m.groups()

    workers = int(workers_str)
    reserved = int(reserved_str)
    active = int(active_str)
    queued = int(queued_str)
    idle = max(0, workers - active)

    oldest_runners = []
    if flight_line:
        raw_flight = flight_line.split("oldest in-flight:", 1)[-1].strip()
        for item in raw_flight.split(","):
            item = item.strip()
            if "=" in item:
                lbl, dur = item.split("=", 1)
                oldest_runners.append({"label": lbl.strip(), "duration": dur.strip()})

    if workers > 0 and active >= workers and queued > 0:
        status_label = "[SATURATED]"
    elif queued > 0:
        status_label = "[QUEUE BUILDING]"
    else:
        status_label = "[BALANCED]"

    if format_val == "compact":
        runners_str = ", ".join(f"{r['label']} ({r['duration']})" for r in oldest_runners) or "none"
        return (
            f"Scheduler Balance: {status_label}\n"
            f"- Workers: {workers} total ({reserved} reserved for commands, {active} active, {idle} idle)\n"
            f"- Queue: {queued} waiting ({cmds_str} interactive, {aged_str} aged-up, {bg_str} background)\n"
            f"- Totals: {completed_str} completed, {dropped_str} dropped/cancelled, {aged_total_str} aged-up\n"
            f"- In-Flight Runners: {runners_str}"
        )

    return {
        "status": status_label.strip("[]").lower(),
        "workers_total": workers,
        "workers_reserved_interactive": reserved,
        "workers_active": active,
        "workers_idle": idle,
        "queue_total": queued,
        "queue_interactive": int(cmds_str),
        "queue_aged": int(aged_str),
        "queue_background": int(bg_str),
        "tasks_completed": int(completed_str),
        "tasks_dropped": int(dropped_str),
        "tasks_aged_up_total": int(aged_total_str),
        "oldest_in_flight": oldest_runners,
    }


LOOP_WATCH_LOG = ROOT / "logs" / "loop_watch.log"
# run.bat rotates the console log past 5MB, but only at startup, so one long
# run can leave a larger file; reading at most this much of each generation
# covers whole runs without loading anything unbounded.
_PERF_CONSOLE_BYTES = 12 * 1024 * 1024
_PERF_LOOP_BYTES = 4 * 1024 * 1024
# A run shorter than this cannot say anything about >5s stalls: the bot's
# long-run rate is about one every five hours.
_PERF_MIN_COMPARABLE_H = 12.0

_RE_LW_LINE = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d) \[loop-watch\] (.*)")
_RE_LW_LATE = re.compile(r"ran late (\d+)x")
_RE_LW_SITE = re.compile(r"(\d+)x (\w+) \(([\w.]+):\d+\)")
_RE_LW_STALL = re.compile(r"not ticked for ([\d.]+)s")
_RE_LW_BACK = re.compile(r"is back after a ([\d.]+)s stall")
_RE_LW_FRAME = re.compile(r'File "[^"]*?([\w.]+)", line (\d+), in (\w+)')
_RE_CONSOLE_TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]")
_RUN_START_MARK = "logging in using static token"
# Stands in for a login line the read cut off; see _perf_console_lines.
_RUN_CUT_MARK = "[perf-report] a run whose start was not read"


def _perf_console_lines(current: Path, rotated: Path, max_bytes: int) -> list[str]:
    """The rotated console log then the current one, each tailed to *max_bytes*.

    The current file always opens with a run's startup (run.bat rotates it
    only as a run starts). When the tail cuts that off, the run's events would
    otherwise be credited to the last run found in the rotated file, under that
    run's perf flags. A marker line starts an unknown-flags run where the cut
    one began: just after the rotated file's last write (`copy` keeps its
    mtime), and never later than the first timestamp the tail holds, which
    the cut run wrote.
    """
    lines = _tail_lines(current, max_bytes=max_bytes)
    try:
        cut = current.stat().st_size > max_bytes
    except OSError:
        cut = False
    if cut:
        stamped = (_RE_CONSOLE_TS.match(line) for line in lines)
        first = next((m for m in stamped if m), None)
        bounds = [datetime.fromisoformat(first.group(1))] if first else []
        try:
            bounds.append(datetime.fromtimestamp(int(rotated.stat().st_mtime)))
        except OSError:
            pass
        start = min(bounds, default=None)
        if start is not None:
            lines = [f"[{start:%Y-%m-%d %H:%M:%S}] {_RUN_CUT_MARK}"] + lines
    return _tail_lines(rotated, max_bytes=max_bytes) + lines


def _perf_runs(console_lines: list[str]) -> list[dict[str, Any]]:
    """Each bot run in the console log: when it logged in, the perf flags it
    printed at startup, and the gateway-watch warnings it emitted."""
    runs: list[dict[str, Any]] = []
    flags: str | None = None
    for line in console_lines:
        if line.startswith("[perf] "):
            flags = line[len("[perf] "):].strip()
        elif _RUN_START_MARK in line or _RUN_CUT_MARK in line:
            match = _RE_CONSOLE_TS.match(line)
            if match:
                if _RUN_CUT_MARK in line:
                    flags = "unknown (its startup is older than the console log read)"
                runs.append({
                    "start": datetime.fromisoformat(match.group(1)),
                    "flags": flags or "unknown (started before perf flags existed)",
                    "unacked_beats": 0,
                    "gateway_silences": 0,
                })
                flags = None
        elif line.startswith("[gateway-watch] ") and runs:
            if "went unacked" in line:
                runs[-1]["unacked_beats"] += 1
            elif "nothing received" in line:
                runs[-1]["gateway_silences"] += 1
    return runs


def _perf_events(loop_lines: list[str]) -> list[tuple[datetime, str, Any]]:
    """loop_watch.log as (time, kind, detail): ('late', (count, sites)) or
    ('stall', (seconds, innermost frame))."""
    events: list[tuple[datetime, str, Any]] = []
    stall: list[Any] | None = None  # [time, seconds, frame] while one is open
    for line in loop_lines:
        match = _RE_LW_LINE.match(line)
        if not match:
            frame = _RE_LW_FRAME.search(line) if stall is not None else None
            if frame:
                stall[2] = f"{frame.group(3)} ({frame.group(1)}:{frame.group(2)})"
            continue
        at, message = datetime.fromisoformat(match.group(1)), match.group(2)
        late = _RE_LW_LATE.search(message)
        if late:
            sites = [(int(n), f"{fn} ({path})") for n, fn, path in _RE_LW_SITE.findall(message)]
            events.append((at, "late", (int(late.group(1)), sites)))
            continue
        began = _RE_LW_STALL.search(message)
        if began:
            if stall is not None:
                events.append((stall[0], "stall", (stall[1], stall[2])))
            stall = [at, float(began.group(1)), None]
            continue
        back = _RE_LW_BACK.search(message)
        if back and stall is not None:
            # The recovery line has the stall's full length; the detection
            # line only how long it had lasted when first noticed.
            events.append((stall[0], "stall", (float(back.group(1)), stall[2])))
            stall = None
    if stall is not None:
        events.append((stall[0], "stall", (stall[1], stall[2])))
    return events


def _perf_report(loop_lines: list[str], console_lines: list[str], now: datetime, hours: float) -> dict[str, Any]:
    window_start = now - timedelta(hours=hours)
    runs = _perf_runs(console_lines)
    events = [e for e in _perf_events(loop_lines) if window_start <= e[0] <= now]

    # Runs that overlap the window, each clipped to it. Window time before the
    # first start found in the logs read is reported as an unattributed run.
    segments: list[dict[str, Any]] = []
    for i, run in enumerate(runs):
        end = runs[i + 1]["start"] if i + 1 < len(runs) else now
        if end <= window_start or run["start"] > now:
            continue
        segments.append({**run, "from": max(run["start"], window_start), "to": end})
    # (A few minutes' gap is that run's own startup, before it logged in.)
    if not segments or segments[0]["from"] - window_start > timedelta(minutes=5):
        first_known = segments[0]["from"] if segments else now
        segments.insert(0, {"start": None, "flags": "unknown (start not in the console logs read)",
                            "unacked_beats": None, "gateway_silences": None,
                            "from": window_start, "to": first_known})

    sites: Counter = Counter()
    report_runs = []
    for seg in segments:
        span_h = max((seg["to"] - seg["from"]).total_seconds() / 3600, 1e-9)
        late = submit = poll = 0
        stalls: list[tuple[float, str | None, datetime]] = []
        for at, kind, detail in events:
            if not (seg["from"] <= at < seg["to"]):
                continue
            if kind == "late":
                count, where = detail
                late += count
                for n, site in where:
                    sites[site] += n
                    if site.startswith("submit ("):
                        submit += n
                    elif site.startswith("_poll ("):
                        poll += n
            else:
                stalls.append((detail[0], detail[1], at))
        big = [s for s in stalls if s[0] > 5]
        entry: dict[str, Any] = {
            "started": seg["start"].isoformat(sep=" ") if seg["start"] else None,
            "flags": seg["flags"],
            "hours_in_window": round(span_h, 2),
            "late_ticks_per_h": round(late / span_h, 2),
            "submit_late_per_h": round(submit / span_h, 2),
            "poll_late_per_h": round(poll / span_h, 2),
            "stalls_over_5s": len(big),
            "stalls_over_5s_per_h": round(len(big) / span_h, 3),
            "max_stall_s": max((s[0] for s in stalls), default=0.0),
        }
        if seg["unacked_beats"] is not None:
            entry["gateway_warnings_whole_run"] = {
                "unacked_beats": seg["unacked_beats"], "silences": seg["gateway_silences"]}
        if big:
            entry["worst_stalls"] = [
                f"{at:%m-%d %H:%M} {secs:.1f}s at {frame or '?'}"
                for secs, frame, at in sorted(big, key=lambda s: s[0], reverse=True)[:3]
            ]
        if span_h < _PERF_MIN_COMPARABLE_H:
            entry["note"] = (f"only {span_h:.1f}h: too short to compare >5s stall rates "
                             f"(about one per 5h); late-tick rates are indicative at best")
        report_runs.append(entry)

    total_late = sum(detail[0] for _, kind, detail in events if kind == "late")
    big_all = [detail[0] for _, kind, detail in events if kind == "stall" and detail[0] > 5]
    return {
        "window": f"{window_start:%Y-%m-%d %H:%M} .. {now:%Y-%m-%d %H:%M} ({hours:g}h)",
        "totals": {
            "late_ticks_per_h": round(total_late / hours, 2),
            "stalls_over_5s": len(big_all),
            "stalls_over_5s_per_h": round(len(big_all) / hours, 3),
        },
        "runs": report_runs,
        "top_late_sites": [f"{n}x {site}" for site, n in sites.most_common(5)],
        "how_to_ab": "set BOT_PERF_<FLAG>=0 in the bot's environment and restart; "
                     "compare runs of 12h+ each",
    }


@mcp.tool(
    name="get_perf_report",
    description="Event-loop health per bot run for the last N hours (default 24): late ticks/h, >5s stalls with where they happened, gateway-watch warnings, and which BOT_PERF_* flags each run started with. For A/B-testing perf flags across restarts.",
    annotations=READ_ONLY,
)
@_compact_by_default
def get_perf_report(hours: Any = 24, format: Any = "compact") -> dict[str, Any] | str:
    span = _coerce_float(hours, 24.0, 1.0, 24.0 * 30)
    console = _perf_console_lines(
        BOT_CONSOLE_LOG, BOT_CONSOLE_LOG.with_name(BOT_CONSOLE_LOG.name + ".1"), _PERF_CONSOLE_BYTES)
    # loop_watch rotates itself to .1 at 2MB, so both generations hold the window.
    loop = (_tail_lines(LOOP_WATCH_LOG.with_name(LOOP_WATCH_LOG.name + ".1"), max_bytes=_PERF_LOOP_BYTES)
            + _tail_lines(LOOP_WATCH_LOG, max_bytes=_PERF_LOOP_BYTES))
    if not loop and not console:
        return {"error": f"no logs found at {LOOP_WATCH_LOG} or {BOT_CONSOLE_LOG}"}
    # loop_watch and the console both stamp local wall-clock time.
    return _perf_report(loop, console, datetime.now().replace(microsecond=0), span)


@mcp.tool(
    name="get_memory_trend",
    description="The bot process's memory across its current run, from the watchdog's sample every 5 min: private/RSS MB, the post-warm-up growth rate and fit, Python block, task and thread counts, and flags where growth looks steady. A surface signal for a closer look, not a leak verdict; Chrome's own processes are not included.",
    annotations=READ_ONLY,
)
@_compact_by_default
def get_memory_trend(hours: Any = 720, format: Any = "compact") -> dict[str, Any] | str:
    from services import memory_soak

    span = _coerce_float(hours, 720.0, 1.0, 24.0 * 60)
    now = time.time()
    rows = [r for r in memory_soak.load() if r["ts"] >= now - span * 3600]
    if not rows:
        return {"error": f"no memory samples in the last {span:g}h at {memory_soak.SAMPLE_LOG} "
                         "(the watchdog writes one every 5 min once the bot runs this code)"}
    report = memory_soak.trend(rows)

    def _reading(row: dict[str, Any]) -> str:
        stamp = datetime.fromtimestamp(row["ts"]).strftime("%m-%d %H:%M")
        return (f"{stamp} private={row.get('private_mb')}MB rss={row.get('rss_mb')}MB "
                f"blocks={row.get('py_blocks')} tasks={row.get('tasks')} threads={row.get('threads')}")

    report["first"] = _reading(report["first"])
    report["latest"] = _reading(report["latest"])
    report["flags"] = report["flags"] or ["none"]
    return report


@mcp.tool(
    name="get_channel_health",
    description="Get diagnostic health metrics for a channel watcher (e.g. #ece-job-goon): last scrape time, postings found, deduplication rate, consecutive error counts.",
    annotations=READ_ONLY,
)
def get_channel_health(
    channel_id: Any = None,
    format: Any = "compact",
) -> dict[str, Any] | str:
    format_val = _coerce_format(format)
    resolved_cid = _resolve_channel_id(channel_id)

    if not BOT_STATE_PATH.exists():
        return {"error": ".bot_state.json not found"}

    try:
        state = json.loads(BOT_STATE_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"error": f"Failed to read bot state: {exc}"}

    headers = _interaction_error_headers(max_bytes=32768)

    if not resolved_cid:
        # No channel named: one line per configured channel rather than the
        # health of channel "None".
        job_all = state.get("channel_job_settings") or {}
        reddit_all = state.get("channel_reddit_settings") or {}
        seen_all = state.get("channel_job_seen") or {}
        rows = []
        for cid in sorted(set(job_all) | set(reddit_all)):
            job = job_all.get(cid) or {}
            reddit = reddit_all.get(cid) or {}
            rows.append({
                "channel_id": cid,
                "job_watcher_enabled": bool(job.get("enabled")),
                "keywords": job.get("keywords", ""),
                "location": job.get("location", ""),
                "seen_jobs_count": len(seen_all.get(cid) or []),
                "reddit_watcher_enabled": bool(reddit.get("enabled")),
            })
        recent = headers[-3:]
        if format_val == "compact":
            lines = [f"Channel Health ({len(rows)} channels):"]
            for row in rows:
                lines.append(
                    f"- {row['channel_id']}: jobs {'ON' if row['job_watcher_enabled'] else 'off'}"
                    f" ('{row['keywords']}' @ '{row['location']}', seen {row['seen_jobs_count']}),"
                    f" reddit {'ON' if row['reddit_watcher_enabled'] else 'off'}"
                )
            lines.append(f"- Recent interaction errors ({_age_text(INTERACTION_ERRORS_LOG) or 'n/a'}): {recent or 'none'}")
            return "\n".join(lines)
        return {"channels": rows, "total_channels": len(rows), "recent_interaction_errors": recent}

    job_settings = state.get("channel_job_settings", {}).get(str(resolved_cid), {})
    reddit_settings = state.get("channel_reddit_settings", {}).get(str(resolved_cid), {})
    seen_jobs = len(state.get("channel_job_seen", {}).get(str(resolved_cid), []))

    # Entry headlines carry the view/context, not the channel id, so this is
    # the bot's latest interaction failures rather than this channel's alone.
    recent_errors = [line for line in headers if str(resolved_cid) in line][-3:] or headers[-3:]

    if format_val == "compact":
        return (
            f"Channel Health for {channel_id} (id: {resolved_cid}):\n"
            f"- Job Watcher: {'ENABLED' if job_settings.get('enabled') else 'DISABLED'} "
            f"(Keywords: '{job_settings.get('keywords', '')}', Location: '{job_settings.get('location', '')}', Seen: {seen_jobs})\n"
            f"- Reddit Watcher: {'ENABLED' if reddit_settings.get('enabled') else 'DISABLED'} "
            f"(Subs: {reddit_settings.get('subreddits', [])})\n"
            f"- Recent Error Excerpts: {recent_errors or 'none'}"
        )

    return {
        "channel_id": resolved_cid,
        "job_watcher_enabled": job_settings.get("enabled", False),
        "job_settings": job_settings,
        "seen_jobs_count": seen_jobs,
        "reddit_watcher_enabled": reddit_settings.get("enabled", False),
        "reddit_settings": reddit_settings,
        "recent_channel_errors": recent_errors,
    }


@mcp.tool(
    name="get_reddit_config",
    description="Inspect Reddit watcher settings and seen post caches for a Discord channel.",
    annotations=READ_ONLY,
)
@_compact_by_default
def get_reddit_config(channel_id: Any = None, format: Any = "compact") -> dict[str, Any] | str:
    resolved_cid = _resolve_channel_id(channel_id)
    if not BOT_STATE_PATH.exists():
        return {"error": ".bot_state.json not found"}

    try:
        state = json.loads(BOT_STATE_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"error": f"Failed to read bot state: {exc}"}

    cfg = state.get("channel_reddit_settings", {}).get(str(resolved_cid), {})

    seen_file = RUNTIME_DIR / f".reddit_seen_{resolved_cid}.json"
    seen_count = 0
    if seen_file.exists():
        try:
            seen_data = json.loads(seen_file.read_text(encoding="utf-8"))
            seen_count = len(seen_data) if isinstance(seen_data, list) else len(seen_data.keys())
        except Exception:
            pass

    return {
        "channel_id": resolved_cid,
        "settings": cfg,
        "seen_postings_count": seen_count,
    }


def _parse_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "on", "enable", "enabled", "allow", "allowed")
    return bool(value)


def _parse_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value)]


def _coerce_setting(value: Any, template: Any) -> Any:
    """Coerce ``value`` to the type of ``template``: the setting's current value, else its default."""
    if isinstance(template, bool):
        return _parse_bool(value)
    if isinstance(template, int):
        return _coerce_int(value, template, 0, 1_000_000)
    if isinstance(template, float):
        return _coerce_float(value, template, 0.0, 1.0)
    if isinstance(template, list):
        return _parse_list(value)
    if template is None and not isinstance(value, str):
        return value
    return str(value)


def _state_channel(channel_id: Any) -> tuple[int | None, str]:
    """A channel ID the state file can key on, or an error message."""
    resolved = _resolve_channel_id(channel_id)
    if not resolved.isdigit():
        return None, f"Could not resolve channel '{channel_id}' to an ID"
    return int(resolved), ""


def _open_store():
    """The bot's RuntimeStore over the live state file.

    Writing through it rather than the raw JSON means a save merges with
    whatever the running bot wrote meanwhile, and the bot pulls the change in
    within 30 seconds (its watchdog refresh) instead of overwriting it.
    """
    from state.store import RuntimeStore

    store = RuntimeStore(BOT_STATE_PATH)
    store.load()
    return store


_JOB_KEY_ALIASES = {
    "keyword": "keywords",
    "radius": "radius_miles",
    "hours": "hours_old",
    "interval": "refresh_seconds",
    "site": "sites",
    "exclusions": "exclusion_terms",
    "repeats": "allow_repeats",
    "cross_platform_repeats": "allow_repeats",
}


@mcp.tool(
    name="update_job_setting",
    description=(
        "Update a job watcher setting (e.g. 'keywords', 'location', 'radius_miles', 'hours_old', "
        "'enabled', 'exclusion_terms', 'semantic_threshold', 'repeats') for a Discord channel. "
        "Values are coerced to the setting's type. 'repeats' false (Blocked) holds the same "
        "company+title off another platform for 7 days; true (Allowed) posts each platform's copy. "
        "Either way a line already sent is held 45 days. The running bot picks the change up within 30s."
    ),
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True),
)
def update_job_setting(
    channel_id: Any,
    key: str,
    value: Any,
    format: Any = "compact",
) -> dict[str, Any] | str:
    from state.store import JOB_DEFAULTS

    fmt = _coerce_format(format, "compact")
    cid, error = _state_channel(channel_id)
    if cid is None:
        return _emit({"error": error}, fmt)
    clean_key = str(key).strip().lower()
    clean_key = _JOB_KEY_ALIASES.get(clean_key, clean_key)
    if clean_key not in JOB_DEFAULTS and clean_key != "allow_repeats":
        # A typo would otherwise be saved as a setting no watcher reads.
        return _emit({"error": f"Unknown job setting '{key}'. Known: {', '.join(sorted([*JOB_DEFAULTS, 'repeats']))}"}, fmt)

    try:
        store = _open_store()
        channel_cfg = store.channel_job_settings.setdefault(cid, {})
        if clean_key == "allow_repeats":
            new_value = _parse_bool(value)
            # The Repeats button writes both names; job_service.repeats_allowed reads either.
            channel_cfg["allow_repeats"] = new_value
            channel_cfg["cross_platform_repeats"] = new_value
        else:
            template = channel_cfg.get(clean_key, JOB_DEFAULTS.get(clean_key, ""))
            new_value = _coerce_setting(value, template)
            channel_cfg[clean_key] = new_value
        store.save()
    except Exception as exc:
        return _emit({"error": f"Failed to update setting: {exc}"}, fmt)
    return _emit(
        {"status": "success", "channel_id": str(cid), "updated_key": clean_key, "new_value": new_value},
        fmt,
    )


@mcp.tool(
    name="update_reddit_setting",
    description=(
        "Update a Reddit watcher setting (e.g. 'subreddits', 'sort', 'time_filter', 'media_mode', "
        "'limit', 'enabled') for a Discord channel. Values are coerced to the setting's type. "
        "The running bot picks the change up within 30s."
    ),
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True),
)
def update_reddit_setting(
    channel_id: Any,
    key: str,
    value: Any,
    format: Any = "compact",
) -> dict[str, Any] | str:
    from state.store import REDDIT_DEFAULTS

    fmt = _coerce_format(format, "compact")
    cid, error = _state_channel(channel_id)
    if cid is None:
        return _emit({"error": error}, fmt)
    clean_key = str(key).strip().lower()
    if clean_key == "subreddit":
        clean_key = "subreddits"
    if clean_key not in REDDIT_DEFAULTS:
        return _emit({"error": f"Unknown Reddit setting '{key}'. Known: {', '.join(sorted(REDDIT_DEFAULTS))}"}, fmt)

    try:
        store = _open_store()
        channel_cfg = store.channel_reddit_settings.setdefault(cid, {})
        if clean_key == "subreddits":
            new_value = [s[2:] if s.lower().startswith("r/") else s for s in _parse_list(value)]
        else:
            template = channel_cfg.get(clean_key, REDDIT_DEFAULTS.get(clean_key))
            new_value = _coerce_setting(value, template)
        channel_cfg[clean_key] = new_value
        store.save()
    except Exception as exc:
        return _emit({"error": f"Failed to update setting: {exc}"}, fmt)
    return _emit(
        {"status": "success", "channel_id": str(cid), "updated_key": clean_key, "new_value": new_value},
        fmt,
    )


@mcp.tool(
    name="clear_seen_jobs",
    description=(
        "Clear a Discord channel's seen-links cache so postings whose link was already sent are "
        "re-evaluated. The 45-day title dedupe (and the 7-day cross-platform one when Repeats is "
        "Blocked) still holds a posting whose line was sent, so this alone does not force reposts."
    ),
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True),
)
def clear_seen_jobs(channel_id: Any, format: Any = "compact") -> dict[str, Any] | str:
    fmt = _coerce_format(format, "compact")
    cid, error = _state_channel(channel_id)
    if cid is None:
        return _emit({"error": error}, fmt)
    try:
        store = _open_store()
        seen = store.channel_job_seen.get(cid)
        cleared_count = len(seen) if seen else 0
        if seen:
            seen.clear()
            store.save()
    except Exception as exc:
        return _emit({"error": f"Failed to clear seen jobs: {exc}"}, fmt)
    return _emit({"status": "success", "channel_id": str(cid), "cleared_postings_count": cleared_count}, fmt)


# ---------------------------------------------------------------------------
# Nomic Semantic Heads & Continuous Training Tools
# ---------------------------------------------------------------------------

@mcp.tool(
    name="list_semantic_heads",
    description=(
        "List all active Nomic Matryoshka classification heads (seniority, posting piece, custom heads), "
        "their classes, training dataset sizes, and multi-dimensional accuracy/F1 performance."
    ),
    annotations=READ_ONLY,
)
def list_semantic_heads(format: str = "compact") -> Any:
    from services.semantic.head_trainer import get_head_manager

    mgr = get_head_manager()
    heads = mgr.list_heads()
    fmt = _coerce_format(format, default="compact")

    if fmt == "json":
        return {"total_heads": len(heads), "heads": heads}

    lines = [
        f"Nomic Semantic Heads ({len(heads)} available, Backbone: nomic-embed-text-v1.5):",
        "=" * 76,
    ]
    for h in heads:
        kind = "Builtin" if h.get("is_builtin") else "Custom"
        classes_str = ", ".join(h.get("classes", []))
        acc768 = f"{h['acc_768']*100:.1f}%" if h.get("acc_768") is not None else "n/a"
        f1_768 = f"{h['macro_f1_768']:.3f}" if h.get("macro_f1_768") is not None else "n/a"
        acc384 = f"{h['acc_384']*100:.1f}%" if h.get("acc_384") is not None else "n/a"
        f1_384 = f"{h['macro_f1_384']:.3f}" if h.get("macro_f1_384") is not None else "n/a"
        weights_tag = "[weights ready]" if h.get("has_weights") else "[no weights]"
        lines.append(
            f"- [{h['head_name']}] {kind} {weights_tag} | Classes ({h['num_classes']}): {classes_str}\n"
            f"  Samples: {h.get('trained_samples', 0)} train, {h.get('val_samples', 0)} val | "
            f"768-d Acc: {acc768}, F1: {f1_768} | 384-d Acc: {acc384}, F1: {f1_384}"
        )
    return "\n".join(lines)


@mcp.tool(
    name="get_head_details",
    description=(
        "Inspect a semantic head's full metadata, per-class dataset distribution, "
        "and evaluation breakdown across all 6 Matryoshka dimensions (768 down to 64)."
    ),
    annotations=READ_ONLY,
)
def get_head_details(head_name: str, format: str = "compact") -> Any:
    from services.semantic.head_trainer import get_head_manager

    mgr = get_head_manager()
    details = mgr.get_head_details(str(head_name).strip())
    if "error" in details:
        return details

    fmt = _coerce_format(format, default="compact")
    if fmt == "json":
        return details

    meta = details.get("metadata", {})
    ds = details.get("dataset_stats", {})
    classes = meta.get("classes") or meta.get("labels") or []
    dims = meta.get("metrics_by_dimension", {})

    lines = [
        f"Semantic Head Details: [{details['head_name']}] ({'Builtin' if details.get('is_builtin') else 'Custom'})",
        f"Directory: {details.get('directory')}",
        f"Weights Ready: {details.get('has_weights')} | Embeddings Cache Ready: {details.get('has_embeddings_cache')}",
        f"Classes ({len(classes)}): {', '.join(classes)}",
        f"Dataset: {ds.get('total_items', 0)} total items (by split: {ds.get('by_split')}, by label: {ds.get('by_label')})",
        "Multi-Dimensional Metrics:",
    ]
    for d, m in dims.items():
        if isinstance(m, dict):
            lines.append(f"  - {d}-d: Acc {m.get('accuracy', 0.0)*100:.1f}%, Macro F1 {m.get('macro_f1', 0.0):.4f}")
    return "\n".join(lines)


@mcp.tool(
    name="ingest_head_data",
    description=(
        "Ingest labeled text examples into a semantic head's dataset. Dynamically creates new heads "
        "or appends to existing heads with automatic deduplication, validation, train/val split, "
        "and persistent 768-d embedding caching."
    ),
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False),
)
def ingest_head_data(
    head_name: str,
    examples: Any,
    labels: Any = None,
    split: str = "auto",
    auto_embed: bool = False,
    format: str = "compact",
) -> Any:
    from services.semantic.head_trainer import get_head_manager

    mgr = get_head_manager()
    clean_name = str(head_name).strip().lower()

    parsed_examples = examples
    if isinstance(examples, str):
        try:
            parsed_examples = json.loads(examples)
        except Exception:
            return {"error": "Invalid JSON format for 'examples' string"}

    parsed_labels: list[str] | None = None
    if labels:
        if isinstance(labels, str):
            parsed_labels = [l.strip() for l in labels.split(",") if l.strip()]
        elif isinstance(labels, (list, tuple)):
            parsed_labels = [str(l).strip() for l in labels if str(l).strip()]

    split_ratio = 0.2 if split == "auto" else (0.0 if split == "train" else 1.0)
    result = mgr.ingest_data(
        head_name=clean_name,
        examples=parsed_examples,
        classes=parsed_labels,
        split_ratio=split_ratio,
        auto_embed=bool(auto_embed),
    )

    fmt = _coerce_format(format, default="compact")
    if fmt == "json":
        return result

    return (
        f"Ingestion for [{result['head_name']}]: Added {result['added_samples']}, "
        f"Updated {result['updated_samples']}, Duplicates {result['duplicate_samples']}. "
        f"Total: {result['total_samples']} samples ({result['train_samples']} train, {result['val_samples']} val). "
        f"Classes: {', '.join(result['classes'])}. "
        f"Auto-embedded: {result['auto_embedded']} vectors."
    )


@mcp.tool(
    name="train_semantic_head",
    description=(
        "Train or fine-tune a Nomic Matryoshka classifier head across all 6 dimensions (768 to 64). "
        "Supports warm-start continuous fine-tuning, inverse-frequency class weighting, "
        "multi-dimensional evaluation, and zero-downtime hot-reloading into the live bot."
    ),
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False),
)
def train_semantic_head(
    head_name: str,
    epochs: Any = 15,
    lr: Any = 0.002,
    batch_size: Any = 32,
    warm_start: bool = True,
    format: str = "compact",
) -> Any:
    from services.semantic.head_trainer import get_head_manager

    mgr = get_head_manager()
    clean_name = str(head_name).strip().lower()
    ep = _coerce_int(epochs, default=15, low=1, high=200)
    l_rate = _coerce_float(lr, default=0.002, low=1e-6, high=1.0)
    bs = _coerce_int(batch_size, default=32, low=4, high=512)

    res = mgr.train_head(
        head_name=clean_name,
        epochs=ep,
        lr=l_rate,
        batch_size=bs,
        warm_start=bool(warm_start),
    )
    if "error" in res:
        return res

    fmt = _coerce_format(format, default="compact")
    if fmt == "json":
        return res

    m384 = res.get("metrics_384", {})
    m768 = res.get("metrics_768", {})
    m128 = res.get("metrics_128", {})
    return (
        f"Trained [{res['head_name']}] in {res['training_time_seconds']}s (Epochs: {res['epochs']}, "
        f"Warm-Start: {res['warm_started']}, Final Loss: {res['final_loss']}).\n"
        f"Dataset: {res['train_samples']} train, {res['val_samples']} val across classes: {', '.join(res['classes'])}.\n"
        f"Performance:\n"
        f"- 768-d: Acc {m768.get('accuracy', 0.0)*100:.1f}%, F1 {m768.get('macro_f1', 0.0):.4f}\n"
        f"- 384-d: Acc {m384.get('accuracy', 0.0)*100:.1f}%, F1 {m384.get('macro_f1', 0.0):.4f}\n"
        f"- 128-d: Acc {m128.get('accuracy', 0.0)*100:.1f}%, F1 {m128.get('macro_f1', 0.0):.4f}\n"
        f"Hot-Reloaded into SemanticEngine: {res['hot_reloaded']}"
    )


@mcp.tool(
    name="classify_with_head",
    description=(
        "Classify arbitrary text (e.g. job title, posting chunk, resume line) using any trained Nomic "
        "semantic head at a specified Matryoshka dimension (768, 512, 384, 256, 128, 64)."
    ),
    annotations=READ_ONLY,
)
def classify_with_head(
    head_name: str,
    text: str,
    dim: Any = None,
    format: str = "compact",
) -> Any:
    from services.semantic.head_trainer import get_head_manager

    mgr = get_head_manager()
    clean_name = str(head_name).strip().lower()
    clean_text = str(text).strip()
    if not clean_text:
        return {"error": "Text cannot be empty."}

    d = _coerce_matryoshka_dim(dim, default=384) if dim is not None else 384
    res = mgr.predict(clean_name, clean_text, dim=d)
    if not res or "error" in res:
        return res or {"error": "Prediction failed"}

    fmt = _coerce_format(format, default="compact")
    if fmt == "json":
        return res

    probs_str = " | ".join(f"{k}: {v*100:.1f}%" for k, v in res.get("probabilities", {}).items())
    return (
        f"Prediction for [{res['head_name']}] at {res['dimension']}-d: '{res['prediction']}' "
        f"(Confidence: {res['confidence']*100:.1f}%)\n"
        f"Probabilities: {probs_str}"
    )


# ---------------------------------------------------------------------------
# Extended Bot Operations: Archives, Neural Ranking, LaTeX, Geo & Reddit
# ---------------------------------------------------------------------------

@mcp.tool(
    name="review_job_archives",
    description=(
        "Inspect, review, and search historical job archives across month-by-month and "
        "week-by-week zip files and daily JSON logs in data/jba/jobs/. Supports listing "
        "all archived months and weeks, inspecting records in a specific week or day, "
        "or searching historical postings by keyword and company."
    ),
    annotations=READ_ONLY,
)
def review_job_archives(
    action: str = "list",
    month: Any = "",
    week: Any = "",
    date_str: Any = "",
    query: Any = "",
    company: Any = "",
    limit: Any = 10,
    format: str = "compact",
) -> Any:
    import zipfile
    clean_action = str(action or "list").strip().lower()
    archives_dir = ROOT / "data" / "jba" / "jobs"
    fmt = _coerce_format(format, default="compact")
    max_records = _coerce_int(limit, default=10, low=1, high=100)

    # 1. Action: list available months and weeks
    if clean_action in ("list", "summary", "overview"):
        months_found: list[dict[str, Any]] = []
        if archives_dir.is_dir():
            for m_dir in sorted(archives_dir.iterdir()):
                if m_dir.is_dir() and re.match(r"^\d{4}-\d{2}$", m_dir.name):
                    zips = sorted(m_dir.glob("*.zip"))
                    week_items = []
                    for z in zips:
                        size_mb = round(z.stat().st_size / (1024 * 1024), 2)
                        week_items.append({
                            "file": z.name,
                            "size_mb": size_mb,
                        })
                    months_found.append({
                        "month": m_dir.name,
                        "weeks_count": len(week_items),
                        "zips": week_items,
                    })

        live_info: dict[str, Any] = {"db": "jobs.db", "status": "active"}
        conn = _connect_jobs_db()
        if conn:
            try:
                row = conn.execute("SELECT MIN(date_key), MAX(date_key), COUNT(*) FROM jobs").fetchone()
                if row:
                    live_info["min_date"] = row[0]
                    live_info["max_date"] = row[1]
                    live_info["live_jobs_count"] = row[2]
            except Exception:
                pass
            finally:
                conn.close()

        payload = {
            "live_database": live_info,
            "archived_months": months_found,
            "total_archived_months": len(months_found),
        }
        if fmt == "json":
            return payload

        lines = [
            f"Job Archives Overview (Location: {archives_dir.name}/):",
            f"Live jobs.db: {live_info.get('live_jobs_count', 0):,} rows [{live_info.get('min_date', '')} to {live_info.get('max_date', '')}]",
            "Archived Months & Weekly Zips:",
        ]
        for m in months_found:
            zip_names = ", ".join(f"{z['file']} ({z['size_mb']}MB)" for z in m["zips"])
            lines.append(f"  - {m['month']}: {m['weeks_count']} archive(s) -> {zip_names or 'none'}")
        lines.append("\nTip: Call review_job_archives(action='inspect', month='2026-08', week='2026-08-w1') to inspect records.")
        return "\n".join(lines)

    # 2. Action: inspect records in a month, week, or date
    target_month = str(month or "").strip()
    target_week = str(week or "").strip()
    target_date = str(date_str or "").strip()
    clean_query = _coerce_query_str(query).lower()
    clean_company = str(company or "").strip().lower()

    if target_date and not target_month:
        target_month = target_date[:7]
    if target_week and not target_month:
        target_month = target_week[:7]

    records: list[dict[str, Any]] = []
    matched_files: list[str] = []

    # Search in zip archives
    if target_month and (archives_dir / target_month).is_dir():
        month_dir = archives_dir / target_month
        zip_files = []
        if target_week:
            cand = month_dir / (target_week if target_week.endswith(".zip") else f"{target_week}.zip")
            if cand.is_file():
                zip_files.append(cand)
        else:
            zip_files = sorted(month_dir.glob("*.zip"))

        for zf_path in zip_files:
            try:
                with zipfile.ZipFile(zf_path, "r") as zf:
                    for name in zf.namelist():
                        if not name.endswith(".json"):
                            continue
                        if target_date and not name.startswith(target_date):
                            continue
                        matched_files.append(f"{zf_path.name}/{name}")
                        try:
                            data = json.loads(zf.read(name).decode("utf-8"))
                            items = data if isinstance(data, list) else data.get("jobs", [])
                            for it in items:
                                title = str(it.get("title") or "")
                                comp = str(it.get("company") or "")
                                if clean_query and clean_query not in title.lower():
                                    continue
                                if clean_company and clean_company not in comp.lower():
                                    continue
                                records.append({
                                    "title": title,
                                    "company": comp,
                                    "location": it.get("location") or "Unknown",
                                    "date_posted": it.get("date_posted") or it.get("date") or name.replace(".json", ""),
                                    "source": it.get("source") or it.get("site") or "archive",
                                    "url": it.get("url") or it.get("job_url") or "",
                                    "archive_source": f"{zf_path.name}/{name}",
                                })
                                if len(records) >= max_records:
                                    break
                        except Exception:
                            continue
                        if len(records) >= max_records:
                            break
            except Exception:
                continue
            if len(records) >= max_records:
                break

    # If nothing in zip or target is in live window, check jobs.db
    if len(records) < max_records and (not target_month or target_month in ("2026-09", "2026-10")):
        conn = _connect_jobs_db()
        if conn:
            try:
                where_clauses = []
                params: list[Any] = []
                if target_date:
                    where_clauses.append("date_key = ?")
                    params.append(target_date)
                elif target_month:
                    where_clauses.append("date_key LIKE ?")
                    params.append(f"{target_month}%")
                if clean_query:
                    where_clauses.append("LOWER(json_extract(data, '$.title')) LIKE ?")
                    params.append(f"%{clean_query}%")
                if clean_company:
                    where_clauses.append("LOWER(json_extract(data, '$.company')) LIKE ?")
                    params.append(f"%{clean_company}%")

                clause = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
                sql = f"SELECT id, date_key, data FROM jobs {clause} ORDER BY date_key DESC LIMIT ?"
                params.append(max_records - len(records))
                for r in conn.execute(sql, params):
                    try:
                        d = json.loads(r[2])
                        records.append({
                            "id": r[0],
                            "title": d.get("title", ""),
                            "company": d.get("company", ""),
                            "location": d.get("location", "Unknown"),
                            "date_posted": d.get("date_posted") or r[1],
                            "source": d.get("source", "jobs.db"),
                            "url": d.get("url", ""),
                            "archive_source": f"jobs.db (id:{r[0]})",
                        })
                    except Exception:
                        continue
            except Exception:
                pass
            finally:
                conn.close()

    result_payload = {
        "action": clean_action,
        "matched_files_count": len(matched_files),
        "total_returned": len(records),
        "records": records,
    }
    if fmt == "json":
        return result_payload

    if not records:
        return f"No archive records found matching month='{target_month}', week='{target_week}', query='{clean_query}'."

    out_lines = [
        f"Archive Inspection ({len(records)} records shown from {len(matched_files)} archive file(s)):",
        "--------------------------------------------------------------------------------",
    ]
    for r in records:
        url_part = f"\n  Source: {r.get('archive_source')} | URL: {r.get('url')}" if r.get('url') else ""
        out_lines.append(
            f"[{r.get('source')}] {r.get('title')} @ {r.get('company')} | Loc: {r.get('location')} [{r.get('date_posted')}]{url_part}"
        )
    return "\n".join(out_lines)


@mcp.tool(
    name="rank_best_jobs_neural",
    description=(
        "Run .bestjobs for a resume profile: job_match.best_jobs with its Nomic neural judge, the "
        "ranking the command posts, minus the LLM fallback and description fetching so nothing is "
        "spent. window: 'day' or 'week'. channel_id scopes the archive to that channel's watcher "
        "settings as the command does. dim picks the Matryoshka size (64-768). Takes tens of seconds."
    ),
    annotations=READ_ONLY,
)
def rank_best_jobs_neural(
    profile_key: str = "example",
    window: Any = "day",
    channel_id: Any = None,
    top_n: Any = 5,
    dim: Any = 384,
    format: str = "compact",
) -> Any:
    top_limit = _coerce_int(top_n, default=5, low=1, high=25)
    dim_val = _coerce_matryoshka_dim(dim, default=384)
    fmt = _coerce_format(format, default="compact")
    report, win = _best_jobs_report(profile_key, window, channel_id, top_limit, neural=True, dim=dim_val)
    if report is None:
        return {"error": win}
    matches = [_match_entry(m) for m in report.matches]
    if fmt == "json":
        return {
            "profile_key": report.profile_key,
            "window": win,
            "ranker": report.ranker,
            "dimension": dim_val,
            "scanned": report.scanned,
            "profile_empty": report.profile_empty,
            "matches": matches,
        }

    lines = [
        f"Best jobs for '{report.profile_key}' (window: {win}, {dim_val}-d, scanned: {report.scanned}, ranker: {report.ranker}):"
    ]
    if not report.judged:
        lines.append("The judge did not run; these are prefilter scores.")
    for i, m in enumerate(matches, 1):
        plan = f" | Plan: {', '.join(m['plan_entries'])}" if m["plan_entries"] else ""
        lines.append(f"#{i} [{m['score'] * 100:.1f}%] {m['title']} @ {m['company']} ({m['location']})")
        lines.append(f"    {m['judge_reason'] or 'not judged'}{plan}" + (f" | {m['url']}" if m["url"] else ""))
    return "\n".join(lines)


@mcp.tool(
    name="preview_resume_compile",
    description=(
        "Test-compile a user's resume LaTeX template (or arbitrary LaTeX document) in a sandboxed "
        "temporary directory. Checks whether the resume fits on 1 page (or detects page overflow), "
        "detects LaTeX compilation errors, runs ATS parser checks, and reports automated lint repairs "
        "without modifying any stored profile files."
    ),
    annotations=READ_ONLY,
)
def preview_resume_compile(
    profile_key: str = "example",
    latex_code: Any = "",
    format: str = "compact",
) -> Any:
    from services.resumes.resume import compile_latex_to_pdf

    clean_profile = _clean_profile_key(profile_key)
    p_dir = RESUMES_CACHE_PATH / clean_profile
    if not p_dir.is_dir():
        clean_profile = "example"
        p_dir = RESUMES_CACHE_PATH / "example"

    tex_content = str(latex_code or "").strip()
    if not tex_content:
        template_file = p_dir / "template.tex"
        if template_file.is_file():
            tex_content = template_file.read_text(encoding="utf-8", errors="replace")

    if not tex_content:
        return {"error": f"No template.tex found for profile '{clean_profile}' and no latex_code provided."}

    fmt = _coerce_format(format, default="compact")
    res = compile_latex_to_pdf(
        latex_document=tex_content,
        job_title=f"{clean_profile}-preview",
        template_path=p_dir / "template.tex",
    )

    page_count = getattr(res, "page_count", 1) or 1
    status = getattr(res, "status", "unknown")
    overflow = page_count > 1

    payload = {
        "profile_key": clean_profile,
        "status": status,
        "page_count": page_count,
        "fits_single_page": not overflow,
        "overflow": overflow,
        "message": getattr(res, "message", ""),
        "repairs_applied": list(getattr(res, "repairs_applied", []) or []),
        "lint_findings": list(getattr(res, "findings", []) or []),
    }
    if fmt == "json":
        return payload

    rep_str = f", Auto-fixed: {', '.join(payload['repairs_applied'][:3])}" if payload['repairs_applied'] else ""
    page_status = "1 page (CLEAN FIT)" if not overflow else f"{page_count} pages (OVERFLOW! Must reduce length/margins)"
    return (
        f"Resume Compile Preview for '{clean_profile}': Status: {status.upper()} | Pages: {page_status}{rep_str}\n"
        f"Message: {payload['message']}"
    )


@mcp.tool(
    name="test_job_pipeline",
    description=(
        "Dry-run a job channel's filters over recent archived postings with the job watcher's own "
        "code: the channel's settings from the bot's store, each row shaped as the scraper shapes it "
        "(job_service.shape_job_item), then job_service.channel_prefilter (role filters, exclusion "
        "terms, location), the channel's sent-link check, and job_service.channel_semantic_filter. "
        "Reports what each stage dropped and the first survivors. The archive does not record which "
        "channel scraped a row, so the sample is the newest archived postings (narrowed by 'query' "
        "on the title when given), not the channel's own scrape. semantic=false skips the model."
    ),
    annotations=READ_ONLY,
)
def test_job_pipeline(
    channel_id: Any = None,
    limit: Any = 25,
    query: Any = "",
    semantic: Any = True,
    format: str = "compact",
) -> Any:
    from services import job_service

    cid, error = _state_channel(channel_id)
    if error:
        return {"error": error}
    store = _open_store()
    if cid not in store.channel_job_settings:
        return {"error": f"Channel {cid} has no job watcher configured."}
    settings = store.get_job_settings(cid)
    max_eval = _coerce_int(limit, default=25, low=5, high=200)
    title_q = _coerce_query_str(query).lower()
    run_semantic = str(semantic).strip().lower() not in ("false", "0", "no", "off")
    fmt = _coerce_format(format, default="compact")

    conn = _connect_jobs_db()
    if not conn:
        return {"error": "jobs.db unavailable"}
    sql, params = "SELECT id, data FROM jobs", []
    if title_q:
        sql += " WHERE LOWER(json_extract(data, '$.title')) LIKE ?"
        params.append(f"%{title_q}%")
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(max_eval)
    items: list[dict[str, Any]] = []
    try:
        for row in conn.execute(sql, params):
            try:
                record = json.loads(row["data"])
            except Exception:
                continue
            # A few archive rows are items the watcher already shaped and sent.
            if record.get("type") == "job" and record.get("link"):
                item = dict(record)
            else:
                item = job_service.shape_job_item(record, f"channel:{cid}")
            item["id"] = row["id"]
            items.append(item)
    finally:
        conn.close()

    evaluated = len(items)
    kept, dropped = job_service.channel_prefilter(items, settings)
    seen_keys = job_service.seen_link_keys(store.channel_job_seen.get(cid) or ())
    before = len(kept)
    kept = [i for i in kept if (key := job_service.item_link_key(i)) and key not in seen_keys]
    dropped["already_sent"] = before - len(kept)
    if run_semantic:
        before = len(kept)
        kept = job_service.channel_semantic_filter(kept, settings)
        dropped["semantic"] = before - len(kept)
    board_th, ats_th = job_service.channel_semantic_thresholds(settings)

    preview = [
        {
            "id": i.get("id"),
            "title": i.get("title"),
            "link": i.get("link"),
            "semantic_score": i.get("semantic_score"),
        }
        for i in kept[:5]
    ]
    payload = {
        "channel_id": str(cid),
        "keywords": settings.get("keywords"),
        "location": settings.get("location"),
        "semantic_threshold": board_th,
        "ats_semantic_threshold": ats_th,
        "evaluated": evaluated,
        "dropped": dropped,
        "passed": len(kept),
        "passing_preview": preview,
    }
    if fmt == "json":
        return payload

    stages = " -> ".join(f"-{n} {stage}" for stage, n in dropped.items())
    lines = [
        f"Job pipeline dry run, channel {cid} (the watcher's filters over the newest archived postings):",
        f"Keywords: '{settings.get('keywords')}' | Location: '{settings.get('location')}' | "
        f"Semantic: {board_th} (ATS {ats_th}){'' if run_semantic else ' [skipped]'}",
        f"Evaluated {evaluated} -> {stages} -> {len(kept)} passed",
    ]
    for p in preview:
        score = f" [{p['semantic_score']}]" if p["semantic_score"] is not None else ""
        lines.append(f"  - [id:{p['id']}]{score} {p['title']}")
    if not preview:
        lines.append("Nothing in this sample would be posted. Try 'query' to sample postings like the ones expected.")
    return "\n".join(lines)


@mcp.tool(
    name="resolve_geo_location",
    description=(
        "Read a location the way the bot does (services.places over geo.db) and, given a target, "
        "answer whether the bot's location filter would accept a posting there -- the same "
        "job_service.matches_channel_location call the job watcher and the ATS filter make. "
        "The target is 'target_location', or the location setting of 'channel_id'. "
        "The bot never filters by distance: a channel's radius is only passed to the job boards."
    ),
    annotations=READ_ONLY,
)
def resolve_geo_location(
    location: str,
    target_location: Any = "",
    channel_id: Any = None,
    format: str = "compact",
) -> Any:
    from services import places
    from services.ats_service import _place_index
    from services.job_service import matches_channel_location

    clean_loc = str(location or "").strip()
    if not clean_loc:
        return {"error": "Location parameter cannot be empty."}
    fmt = _coerce_format(format, default="compact")

    target = str(target_location or "").strip()
    radius = None
    if not target and channel_id not in (None, ""):
        cid, error = _state_channel(channel_id)
        if error:
            return {"error": error}
        settings = _open_store().get_job_settings(cid)
        target = str(settings.get("location") or "").strip()
        radius = settings.get("radius_miles")
        if not target:
            return {"error": f"Channel {cid} has no location setting, so it accepts every location."}

    index = _place_index()
    posted = places.read_posting(index, clean_loc) if index is not None else None
    wanted = places.read_setting(index, target) if index is not None and target else ()
    payload: dict[str, Any] = {
        "location": clean_loc,
        "reads_as": [str(p) for p in posted or ()],
        "geo_db_loaded": index is not None,
    }
    if target:
        payload.update({
            "target": target,
            "target_reads_as": [str(p) for p in wanted],
            "accepted": matches_channel_location(clean_loc, target),
        })
    if radius is not None:
        payload["board_radius_miles"] = radius
    if fmt == "json":
        return payload

    reads = ", ".join(payload["reads_as"]) or "no place (the bot falls back to comparing text)"
    lines = [f"'{clean_loc}' reads as: {reads}"]
    if not payload["geo_db_loaded"]:
        lines.append("geo.db is not loaded; the bot is matching by country and text only.")
    if target:
        target_reads = ", ".join(payload["target_reads_as"]) or "no place"
        verdict = "ACCEPTED" if payload["accepted"] else "REJECTED"
        lines.append(f"Target '{target}' reads as: {target_reads}")
        lines.append(f"Bot location filter: {verdict}")
    if radius is not None:
        lines.append(f"Radius {radius} mi is sent to the job boards; the bot does not filter by distance.")
    return "\n".join(lines)


@mcp.tool(
    name="clear_seen_reddit",
    description=(
        "Clear the seen Reddit post IDs and URLs for a Discord channel (every "
        ".reddit_seen_<channel_id>*.json file, one per subreddit when it follows several) so "
        "posts can be re-evaluated and re-posted. Same as the .clearredditseen bot command; "
        "a running watcher reloads the emptied list before its next poll."
    ),
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True),
)
def clear_seen_reddit(
    channel_id: Any,
    format: Any = "compact",
) -> dict[str, Any] | str:
    from services.reddit_service import clear_channel_seen_files

    fmt = _coerce_format(format, "compact")
    cid, error = _state_channel(channel_id)
    if cid is None:
        return _emit({"error": error}, fmt)
    try:
        cleared_count = clear_channel_seen_files(RUNTIME_DIR, cid)
    except Exception as exc:
        return _emit({"error": f"Failed to clear Reddit seen cache: {exc}"}, fmt)
    return _emit({"status": "success", "channel_id": str(cid), "cleared_reddit_posts_count": cleared_count}, fmt)


# ---------------------------------------------------------------------------
# Code Intelligence Tools (AST Symbol Search, Source Lookup, Clean Grep)
# ---------------------------------------------------------------------------

_EXCLUDED_CODE_DIRS = {
    "node_modules", ".venv", "venv", ".git", "__pycache__", ".pytest_cache",
    ".idea", ".vscode", "artifacts", "semantic_heads", "dist", "build",
    "chrome_profile", "chrome_profile_runtime",
}

# What grep reads when asked for every extension; anything else (jobs.db,
# PDFs, model weights) is binary or too big to be worth a line match.
_TEXT_EXTENSIONS = (
    ".py", ".js", ".cjs", ".mjs", ".ts", ".json", ".jsonl", ".md", ".txt", ".toml",
    ".yml", ".yaml", ".ini", ".cfg", ".tex", ".cls", ".html", ".css", ".sh", ".ps1", ".bat",
)
_GREP_MAX_FILE_BYTES = 2_000_000
# Scraped archives and model files: ~20MB of JSON that swamps a code search
# from the project root. Searched when 'path' points into them.
_BULK_DATA_DIRS = ("data", "models", "dedup_listings")

# Where a name defined in several places is most likely to mean.
_CODE_AREA_RANK = {"src": 0, "scripts": 1, "tests": 2}


def _searchable_dirs(dirs: list[str]) -> list[str]:
    # Hidden folders hold caches and scratch copies (.resume_lab keeps old
    # versions of src/), which only slow the walk and duplicate every match.
    return sorted(d for d in dirs if d not in _EXCLUDED_CODE_DIRS and not d.startswith("."))


def _code_target(sub: str) -> tuple[Path | None, str | None]:
    """A file or folder inside the project, or why ``sub`` is not one."""
    root = ROOT.resolve()
    target = (ROOT / sub).resolve() if sub else root
    try:
        target.relative_to(root)
    except ValueError:
        return None, f"Path is outside the project: {sub}"
    if not target.exists():
        return None, f"Path not found: {sub}"
    return target, None


def _walk_files(target: Path, extensions: tuple[str, ...], skip_top: tuple[str, ...] = ()) -> Iterator[Path]:
    """Files under ``target`` in a stable order, skipping caches and vendored folders."""
    if target.is_file():
        if target.name.endswith(extensions):
            yield target
        return
    for root, dirs, files in os.walk(target):
        dirs[:] = _searchable_dirs(dirs)
        if skip_top and Path(root) == target:
            dirs[:] = [d for d in dirs if d not in skip_top]
        for name in sorted(files):
            if name.endswith(extensions):
                yield Path(root) / name


def _rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _area_rank(rel_path: str) -> int:
    return _CODE_AREA_RANK.get(rel_path.split("/", 1)[0], 3)


def _def_signature(node: ast.AST) -> str:
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(b) for b in node.bases)
        return f"class {node.name}({bases})" if bases else f"class {node.name}"
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    sig = f"{prefix} {node.name}({ast.unparse(node.args)})"
    if node.returns is not None:
        sig += f" -> {ast.unparse(node.returns)}"
    return sig


def _index_symbols(tree: ast.Module) -> list[dict[str, Any]]:
    """Every def and class, named by where it sits (``RuntimeStore.save``)."""
    symbols: list[dict[str, Any]] = []

    def visit(body: list[ast.stmt], scope: list[str], in_class: bool) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if isinstance(node, ast.ClassDef):
                    kind = "class"
                elif in_class:
                    kind = "method"
                else:
                    kind = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
                doc = ast.get_docstring(node) or ""
                symbols.append({
                    "name": node.name,
                    "qualname": ".".join(scope + [node.name]),
                    "kind": kind,
                    "line": node.lineno,
                    # Decorators belong to the definition when showing its source.
                    "start_line": min([node.lineno] + [d.lineno for d in node.decorator_list]),
                    "end_line": getattr(node, "end_lineno", None) or node.lineno,
                    "signature": _def_signature(node),
                    "doc": doc.strip().split("\n")[0].strip(),
                })
                visit(node.body, scope + [node.name], isinstance(node, ast.ClassDef))
            elif isinstance(node, (ast.If, ast.Try, ast.With, ast.AsyncWith)):
                # Defs under `if TYPE_CHECKING:`, try/except imports and the like.
                for block in ("body", "orelse", "finalbody"):
                    visit(getattr(node, block, []) or [], scope, in_class)
                for handler in getattr(node, "handlers", []) or []:
                    visit(handler.body, scope, in_class)

    visit(tree.body, [], False)
    return symbols


# Each module's lines and symbols, reused while the file is unchanged:
# find_symbol walks the whole tree and re-parsing ~400 files cost ~2s a call.
_MODULE_CACHE: dict[Path, tuple[tuple[int, int], list[str], list[dict[str, Any]]]] = {}


def _module_index(file_path: Path) -> tuple[list[str], list[dict[str, Any]]] | None:
    try:
        st = file_path.stat()
    except OSError:
        return None
    signature = (st.st_mtime_ns, st.st_size)
    cached = _MODULE_CACHE.get(file_path)
    if cached is not None and cached[0] == signature:
        return cached[1], cached[2]
    try:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(content, filename=str(file_path))
    except (SyntaxError, ValueError, OSError):
        return None
    lines = content.splitlines()
    symbols = _index_symbols(tree)
    _MODULE_CACHE[file_path] = (signature, lines, symbols)
    return lines, symbols


def _symbol_rank(symbol: dict[str, Any], query: str) -> int | None:
    """0 exact, 1 prefix, 2 substring; None when the symbol does not match.

    A dotted query (``RuntimeStore.save``) is matched against the qualified
    name and counts as exact when it ends it (``Outer.Inner.run`` for ``Inner.run``).
    """
    if not query:
        return 2
    target = symbol["qualname"].lower() if "." in query else symbol["name"].lower()
    if target == query or ("." in query and target.endswith("." + query)):
        return 0
    if target.startswith(query):
        return 1
    if query in target:
        return 2
    return None


def _find_symbols(query: str, target: Path, kind: str = "all") -> list[dict[str, Any]]:
    matches = []
    for file_path in _walk_files(target, (".py",)):
        indexed = _module_index(file_path)
        if indexed is None:
            continue
        rel_path = _rel(file_path)
        for symbol in indexed[1]:
            if kind != "all" and kind not in symbol["kind"]:
                continue
            rank = _symbol_rank(symbol, query)
            if rank is None:
                continue
            matches.append({**symbol, "file": rel_path, "_rank": (rank, _area_rank(rel_path))})
    matches.sort(key=lambda m: (m["_rank"], m["file"], m["line"]))
    for m in matches:
        del m["_rank"]
    return matches


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


@mcp.tool(
    name="find_symbol",
    description=(
        "Find Python functions, methods and classes by name via AST (no code runs). Exact matches rank "
        "first, then prefix, then substring; src/ before scripts/ before tests/. 'name' may be qualified "
        "('RuntimeStore.save'); 'RuntimeStore.' lists a class's members. symbol_type: all|function|method|class|async_function. 'path' narrows to "
        "a folder or file. Returns qualified name, signature, file:line range and docstring summary."
    ),
    annotations=READ_ONLY,
)
def find_symbol(
    name: str = "",
    symbol_type: str = "all",
    path: str = "",
    limit: Any = 15,
    format: str = "compact",
) -> Any:
    query = str(name or "").strip().lower()
    kind = str(symbol_type or "all").strip().lower()
    lim = _coerce_int(limit, default=15, low=1, high=100)
    fmt = _coerce_format(format, default="compact")
    if kind not in ("all", "function", "method", "class", "async_function", "async"):
        return _emit({"error": f"Unknown symbol_type '{symbol_type}'; use all, function, method, class or async_function."}, fmt)

    target, error = _code_target(str(path or "").strip())
    if error:
        return _emit({"error": error}, fmt)

    matches = _find_symbols(query, target, kind)
    shown = matches[:lim]

    if fmt == "compact":
        if not matches:
            return f"No symbols matching '{query}' (type={kind})."
        head = f"{len(matches)} symbols matching '{query}'"
        head += f" (showing {len(shown)}; raise limit or narrow path):" if len(matches) > lim else ":"
        out = [head]
        for m in shown:
            doc = f"  # {_clip(m['doc'], 90)}" if m["doc"] else ""
            out.append(f"{m['file']}:{m['line']}-{m['end_line']} [{m['kind']}] {m['qualname']}: {_clip(m['signature'], 140)}{doc}")
        return "\n".join(out)

    return {"count": len(matches), "shown": len(shown), "symbols": shown}


@mcp.tool(
    name="get_function_source",
    description=(
        "Return the exact source (with decorators and line numbers) of a function, method or class. "
        "'name' may be qualified ('RuntimeStore.save') to pick one of several same-named definitions; "
        "'file_path' narrows to a file or folder. When the name is ambiguous the best match is shown "
        "(src/ first) and the other locations are listed."
    ),
    annotations=READ_ONLY,
)
def get_function_source(
    name: str = "",
    file_path: str = "",
    max_lines: Any = 150,
    format: str = "compact",
) -> Any:
    query = str(name or "").strip()
    max_l = _coerce_int(max_lines, default=150, low=5, high=1000)
    fmt = _coerce_format(format, default="compact")
    if not query:
        return _emit({"error": "Must specify a function or class 'name'."}, fmt)

    target, error = _code_target(str(file_path or "").strip())
    if error:
        return _emit({"error": error}, fmt)

    candidates = [m for m in _find_symbols(query.lower(), target) if _symbol_rank(m, query.lower()) == 0]
    if not candidates:
        near = [m["qualname"] for m in _find_symbols(query.split(".")[-1].lower(), target)[:5]]
        hint = f" Close matches: {', '.join(near)}." if near else ""
        return _emit({"error": f"Symbol '{query}' not found.{hint}"}, fmt)

    best = candidates[0]
    indexed = _module_index(ROOT / best["file"])
    lines = indexed[0] if indexed else []
    start, end = best["start_line"], best["end_line"]
    chunk = lines[start - 1 : end]
    truncated = len(chunk) > max_l
    chunk = chunk[:max_l]
    others = [f"{m['file']}:{m['line']} ({m['qualname']})" for m in candidates[1:]]

    if fmt == "compact":
        width = len(str(start + len(chunk)))
        out = [f"=== {best['kind']} {best['qualname']} @ {best['file']}:{start}-{end} ==="]
        out.extend(f"{str(start + i).rjust(width)}: {line}" for i, line in enumerate(chunk))
        if truncated:
            out.append(f"... [truncated at {max_l} of {end - start + 1} lines; raise max_lines]")
        if others:
            shown = others[:8]
            more = f" (+{len(others) - len(shown)} more)" if len(others) > len(shown) else ""
            out.append(f"Also defined at: {'; '.join(shown)}{more}. Pass a qualified name or file_path to pick one.")
        return "\n".join(out)

    return {
        "name": best["name"],
        "qualname": best["qualname"],
        "kind": best["kind"],
        "file": best["file"],
        "start_line": start,
        "end_line": end,
        "signature": best["signature"],
        "truncated": truncated,
        "source": "\n".join(chunk),
        "other_definitions": others,
    }


def _grep_extensions(value: str) -> tuple[str, ...]:
    raw = [e.strip().lower() for e in str(value or "").replace(";", ",").split(",") if e.strip()]
    if not raw or any(e in ("*", "all", "any") for e in raw):
        return _TEXT_EXTENSIONS
    return tuple(e if e.startswith(".") else f".{e.lstrip('*')}" for e in raw)


@mcp.tool(
    name="grep_codebase",
    description=(
        "Regex search over project text files, skipping node_modules, .venv, .git, caches, hidden folders "
        "and files over 2MB. file_extension: '.py' (default), a list ('.py,.cjs') or 'all' for every text "
        "type. A pattern that is not valid regex is searched literally. context adds lines around each "
        "match (0-5). Case-insensitive unless case_sensitive is true. Says when the limit cut results off."
    ),
    annotations=READ_ONLY,
)
def grep_codebase(
    pattern: str = "",
    path: str = "",
    file_extension: str = ".py",
    limit: Any = 25,
    context: Any = 0,
    case_sensitive: Any = False,
    format: str = "compact",
) -> Any:
    clean_pat = str(pattern or "")
    lim = _coerce_int(limit, default=25, low=1, high=200)
    ctx = _coerce_int(context, default=0, low=0, high=5)
    fmt = _coerce_format(format, default="compact")
    if not clean_pat.strip():
        return _emit({"error": "Must specify a search 'pattern'."}, fmt)

    flags = 0 if _parse_bool(case_sensitive) else re.IGNORECASE
    literal = False
    try:
        rx = re.compile(clean_pat, flags)
    except re.error:
        rx = re.compile(re.escape(clean_pat), flags)
        literal = True

    target, error = _code_target(str(path or "").strip())
    if error:
        return _emit({"error": error}, fmt)
    extensions = _grep_extensions(file_extension)
    skip_top = _BULK_DATA_DIRS if target == ROOT.resolve() else ()

    results: list[dict[str, Any]] = []
    more = False
    skipped_large = 0
    for fp in _walk_files(target, extensions, skip_top):
        try:
            if fp.stat().st_size > _GREP_MAX_FILE_BYTES:
                skipped_large += 1
                continue
            lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        rel_path = None
        for idx, line in enumerate(lines):
            if not rx.search(line):
                continue
            if len(results) >= lim:
                more = True
                break
            rel_path = rel_path or _rel(fp)
            hit: dict[str, Any] = {"file": rel_path, "line": idx + 1, "match": _clip(line.strip(), 200)}
            if ctx:
                lo, hi = max(0, idx - ctx), min(len(lines), idx + ctx + 1)
                # ">" marks the matching line, ":" the lines around it.
                hit["context"] = [
                    f"{n + 1}{'>' if n == idx else ':'} {_clip(lines[n].rstrip(), 200)}" for n in range(lo, hi)
                ]
            results.append(hit)
        if more:
            break

    notes = []
    if literal:
        notes.append("pattern is not valid regex; searched literally")
    if skipped_large:
        notes.append(f"skipped {skipped_large} files over 2MB")
    if skip_top and any(ext in (".json", ".jsonl", ".txt") for ext in extensions):
        notes.append("data/, models/, dedup_listings/ not searched; pass path='data' to include them")

    if fmt == "compact":
        if not results:
            tail = f" ({'; '.join(notes)})" if notes else ""
            return f"No matches for '{clean_pat}' in {', '.join(extensions) if len(extensions) < 6 else 'text files'}.{tail}"
        head = f"{len(results)} matches for '{clean_pat}'"
        if more:
            head += " (limit reached; more exist, raise limit or narrow path)"
        if notes:
            head += f" [{'; '.join(notes)}]"
        out = [head + ":"]
        last_file = None
        for r in results:
            if ctx:
                if r["file"] != last_file:
                    out.append(f"-- {r['file']}")
                    last_file = r["file"]
                else:
                    out.append("  ...")
                out.extend(r["context"])
            else:
                out.append(f"{r['file']}:{r['line']}: {r['match']}")
        return "\n".join(out)

    return {"pattern": clean_pat, "count": len(results), "more": more, "notes": notes, "matches": results}


# ---------------------------------------------------------------------------
# Code Quality (scripts/quality; read-only, never edits code or the baseline)
# ---------------------------------------------------------------------------

# mypy over the whole tree takes minutes, so the tool runs it only on a path.
_QUALITY_TIMEOUTS = {"lint": 60.0, "dead": 60.0, "types": 100.0}


@mcp.tool(
    name="check_code_quality",
    description=(
        "Run the repo's code-quality checks and compare them with quality_baseline.json, like "
        "'python scripts/code_quality.py'. families: comma list of hygiene,layers,design,invariants,lint,dead,types, "
        "'default' (all but types) or 'all'; types (mypy) needs a path. path narrows to a file or folder. "
        "rule narrows the listed findings ('QD', 'F401'); the verdict always covers everything that ran. "
        "Read-only: never edits code or the baseline. About 7s for the whole repo."
    ),
    annotations=READ_ONLY,
)
def check_code_quality(
    path: str = "",
    families: str = "default",
    rule: str = "",
    limit: Any = 20,
    format: str = "compact",
) -> Any:
    from quality import api

    fmt = _coerce_format(format, default="compact")
    spec = str(families or "default")
    wants_types = any(f.strip().lower() in ("types", "all") for f in spec.split(","))
    if wants_types and not str(path or "").strip():
        return _emit({"error": "types runs mypy, which takes minutes over the whole repo; give a path."}, fmt)
    try:
        result = api.check(str(path or ""), spec, str(rule or ""), _coerce_int(limit, default=20, low=0, high=200),
                           timeouts=_QUALITY_TIMEOUTS)
    except ValueError as exc:
        return _emit({"error": str(exc)}, fmt)
    return _emit(result, fmt)


@mcp.tool(
    name="code_structure_report",
    description=(
        "Read-only structure summaries from scripts/quality. kind=design: lines, functions, classes, complexity, "
        "mutable globals and import fan-in/fan-out per file (one .py path gives that file's detail); "
        "kind=complexity: functions at or above min_complexity, most complex first; kind=rules: what each "
        "quality rule checks. path narrows to a file or folder; top caps the rows."
    ),
    annotations=READ_ONLY,
)
def code_structure_report(
    kind: str = "design",
    path: str = "",
    top: Any = 15,
    min_complexity: Any = 10,
    format: str = "compact",
) -> Any:
    from quality import api

    fmt = _coerce_format(format, default="compact")
    try:
        result = api.report(str(kind or "design"), str(path or ""), _coerce_int(top, default=15, low=1, high=200),
                            _coerce_int(min_complexity, default=10, low=1, high=100))
    except ValueError as exc:
        return _emit({"error": str(exc)}, fmt)
    return _emit(result, fmt)


# ---------------------------------------------------------------------------
# Selftest & CLI Entrypoint
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def sandboxed_runtime():
    """Point every state-changing tool at a throwaway copy for the duration.

    The selftest and the test suite exercise update_job_setting,
    clear_seen_jobs, ingest_head_data and the rest. Run against the live
    files, they changed real channels' settings and trained test examples
    into real semantic heads on every run.
    """
    global BOT_STATE_PATH, RUNTIME_DIR
    from services.semantic.head_trainer import SemanticHeadManager

    saved = (BOT_STATE_PATH, RUNTIME_DIR, SemanticHeadManager._instance)
    with tempfile.TemporaryDirectory(prefix="jobbot-mcp-") as tmp:
        root = Path(tmp)
        state_copy = root / ".bot_state.json"
        if BOT_STATE_PATH.exists():
            shutil.copyfile(BOT_STATE_PATH, state_copy)
        BOT_STATE_PATH, RUNTIME_DIR = state_copy, root
        SemanticHeadManager._instance = SemanticHeadManager(heads_dir=root / "semantic_heads")
        try:
            yield root
        finally:
            BOT_STATE_PATH, RUNTIME_DIR, SemanticHeadManager._instance = saved


def _selftest() -> int:
    """Call each registered tool once, against a sandboxed copy of the bot state."""
    with sandboxed_runtime():
        return _run_selftest()


def _newest_job_id(default: int = 1408793) -> int:
    """A job id certain to be in jobs.db: the table keeps only the current week."""
    conn = _connect_jobs_db()
    if conn is None:
        return default
    try:
        row = conn.execute("SELECT max(id) FROM jobs").fetchone()
        return int(row[0]) if row and row[0] is not None else default
    except sqlite3.Error:
        return default
    finally:
        conn.close()


def _run_selftest() -> int:
    t0 = time.time()
    tools = asyncio.run(mcp.list_tools())
    job_id = _newest_job_id()
    calls: dict[str, dict[str, Any]] = {
        "search_jobs": {"query": ["engineer"], "days": "3", "limit": "3", "format": "text"},
        "get_job_details": {"job_id": f"id:{job_id}", "max_chars": "500"},
        "archive_stats": {"days": "3", "top": "5"},
        "archive_days": {"count_recent": "3"},
        "get_bot_status": {},
        "get_channel_config": {"channel_id": "#ece-job-goon", "kind": "jobs"},
        "lookup_ats_company": {"query": "spotify", "limit": "3"},
        "ats_coverage": {},
        "list_resume_profiles": {},
        "get_resume_profile": {"profile_key": "<@example>", "section": "info", "max_chars": "300"},
        "match_jobs_for_profile": {"profile_key": "example", "window": "day", "limit": "2", "format": "lines"},
        "list_discord_channels": {},
        "get_channel_messages": {"channel_id": "#ece-job-goon", "limit": "2", "format": "summary"},
        "get_channel_pins": {"channel_id": "ece-job-goon", "limit": "2", "format": "short"},
        "all_supported_job_sites": {},
        "refusal_report": {},
        "next_ats_rotation_batch": {},
        "load_company_lists": {"platform": "greenhouse", "limit": "5"},
        "score_job": {"job_id": str(job_id), "profile_key": "example", "format": "compact"},
        "audit_pdf_ats": {"profile_key": "example"},
        "get_browser_health": {"recent_lines": 3},
        "get_channel_health": {"channel_id": "ece-job-goon", "format": "compact"},
        "get_scheduler_diagnostics": {"format": "compact"},
        "get_perf_report": {"hours": "24"},
        "get_memory_trend": {"hours": "72"},
        "get_reddit_config": {"channel_id": "1482888064706674779"},
        "update_job_setting": {"channel_id": "1482891850439458857", "key": "radius_miles", "value": "100"},
        "update_reddit_setting": {"channel_id": "1482888064706674779", "key": "limit", "value": "10"},
        "clear_seen_jobs": {"channel_id": "999999999999999999"},
        "list_semantic_heads": {"format": "compact"},
        "get_head_details": {"head_name": "seniority", "format": "compact"},
        "ingest_head_data": {
            "head_name": "selftest_mode",
            "examples": [
                {"text": "Fully remote software engineer position", "label": "remote"},
                {"text": "Work from home with occasional team meetups", "label": "remote"},
                {"text": "100% remote role anywhere in Canada", "label": "remote"},
                {"text": "Onsite laboratory technician five days a week", "label": "onsite"},
                {"text": "In-person role at our manufacturing facility", "label": "onsite"},
                {"text": "On-site hardware testing engineer in Toronto", "label": "onsite"},
            ],
            "auto_embed": False,
            "format": "compact",
        },
        "train_semantic_head": {
            "head_name": "selftest_mode",
            "epochs": 2,
            "warm_start": True,
            "format": "compact",
        },
        "classify_with_head": {
            "head_name": "seniority",
            "text": "Principal Distributed Systems Architect",
            "dim": 384,
            "format": "compact",
        },
        "review_job_archives": {"action": "list", "format": "compact"},
        "rank_best_jobs_neural": {"profile_key": "example", "window": "day", "top_n": 2, "dim": 384, "format": "compact"},
        "preview_resume_compile": {"profile_key": "example", "format": "compact"},
        "test_job_pipeline": {"channel_id": "ece-job-goon", "limit": 10, "format": "compact"},
        "resolve_geo_location": {"location": "Waterloo, ON", "channel_id": "ece-job-goon", "format": "compact"},
        "clear_seen_reddit": {"channel_id": "999999999999999999"},
        "find_specific_job": {"query": "engineer", "limit": 2, "format": "compact"},
        "find_symbol": {"name": "matches_channel_location", "format": "compact"},
        "get_function_source": {"name": "matches_channel_location", "format": "compact"},
        "grep_codebase": {"pattern": "matches_channel_location", "limit": 5, "format": "compact"},
        "check_code_quality": {"path": "src/state", "families": "hygiene,layers,design", "limit": 5, "format": "compact"},
        "code_structure_report": {"kind": "design", "path": "src/state", "top": 5, "format": "compact"},
    }

    missing = {t.name for t in tools} - set(calls)
    if missing:
        print(f"selftest has no arguments for: {sorted(missing)}", file=sys.stderr)
        return 2

    failures = 0
    for name, kwargs in calls.items():
        step_t0 = time.time()
        try:
            result = asyncio.run(mcp.call_tool(name, kwargs))
        except Exception as exc:
            failures += 1
            print(f"--- {name} FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue

        if getattr(result, "is_error", False):
            failures += 1
            print(f"--- {name} returned an error result", file=sys.stderr)

        payload = getattr(result, "structured_content", None)
        if payload is None:
            payload = [getattr(c, "text", c) for c in getattr(result, "content", [])]
        step_ms = int((time.time() - step_t0) * 1000)
        print(f"--- {name} ({step_ms}ms)")
        out_str = json.dumps(payload, indent=2, default=str) if isinstance(payload, (dict, list)) else str(payload)
        print(out_str[:600] + ("..." if len(out_str) > 600 else ""))

    total_s = time.time() - t0
    print(f"\nAll {len(calls)} tools executed in {total_s:.2f}s with {failures} failures.")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true",
                        help="call every tool once and print the results")
    args = parser.parse_args()

    if args.selftest:
        return _selftest()

    mcp.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
