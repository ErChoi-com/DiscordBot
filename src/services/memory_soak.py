"""Memory over a bot run: a sample every few minutes, and the trend across a run.

The leak checks in the quality suite (QD004, the tracemalloc budget tests) see
only what a static pass or a short test can. Growth inside native libraries
(torch, Playwright, curl_cffi) or growth that takes days shows up only in the
live process, so the watchdog appends a sample here and `trend` reads the
latest run back.

The trend is a surface signal, not a diagnosis: a flag says where to look
closer, and warm-up, caches filling and the allocator keeping freed memory all
raise memory without a leak. Chrome runs as its own processes and is not
counted here.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

from services import platform_support

SAMPLE_LOG = Path(__file__).resolve().parents[2] / "logs" / "memory_soak.jsonl"
SAMPLE_LOG_ROTATE_BYTES = 1024 * 1024  # about 6,000 samples: three weeks at one per 5 min
SAMPLE_EVERY_S = 300.0

WARMUP_HOURS = 2.0      # models load and caches fill; growth here is expected
MIN_HOURS = 6.0         # less than this after warm-up says nothing about a trend
GROWTH_MB_PER_H = 2.0   # slower than this is noise for a process this size
GROWTH_MIN_MB = 50.0    # and the rise has to be this large in absolute terms
FIT_MIN_R2 = 0.5        # a sawtooth from GC and cache churn fits poorly


def sample() -> dict[str, Any]:
    """One reading of this process. Call it on the event loop: it counts that loop's tasks."""
    rss, private = platform_support.process_memory()
    try:
        tasks: int | None = len(asyncio.all_tasks())
    except RuntimeError:  # no running loop
        tasks = None
    return {
        "ts": round(time.time(), 1),
        "pid": os.getpid(),
        "rss_mb": None if rss is None else round(rss / 2**20, 1),
        "private_mb": None if private is None else round(private / 2**20, 1),
        # Python's own allocated blocks: cheap, unlike walking gc.get_objects()
        # over a heap with torch in it. Flat here while private memory climbs
        # points at native code rather than Python objects.
        "py_blocks": sys.getallocatedblocks(),
        "tasks": tasks,
        "threads": threading.active_count(),
    }


def record(row: dict[str, Any], path: Path | None = None) -> None:
    """Append one sample, rotating the file to .1 when it passes the size cap."""
    target = path or SAMPLE_LOG
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            if target.stat().st_size > SAMPLE_LOG_ROTATE_BYTES:
                os.replace(target, target.with_name(target.name + ".1"))
        except OSError:
            pass
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    except OSError:
        pass


def load(path: Path | None = None) -> list[dict[str, Any]]:
    """Every sample in the rotated and current files, oldest first; bad lines skipped."""
    target = path or SAMPLE_LOG
    rows: list[dict[str, Any]] = []
    for part in (target.with_name(target.name + ".1"), target):
        try:
            text = part.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and isinstance(row.get("ts"), (int, float)):
                rows.append(row)
    rows.sort(key=lambda r: r["ts"])
    return rows


def _fit(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Least-squares slope and r^2 of ys over xs."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0:
        return 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    r2 = (sxy * sxy) / (sxx * syy) if syy else 0.0
    return slope, r2


def _series(rows: list[dict[str, Any]], key: str, start: float) -> tuple[list[float], list[float]]:
    xs, ys = [], []
    for row in rows:
        value = row.get(key)
        if isinstance(value, (int, float)):
            xs.append((row["ts"] - start) / 3600.0)
            ys.append(float(value))
    return xs, ys


def trend(rows: list[dict[str, Any]], now: float | None = None) -> dict[str, Any]:
    """The latest run's memory after warm-up, and flags for growth worth a closer look."""
    if not rows:
        return {"status": "no_samples", "flags": []}
    pid = rows[-1].get("pid")
    run = [r for r in rows if r.get("pid") == pid]
    start = run[0]["ts"]
    end = now if now is not None else run[-1]["ts"]
    hours = (end - start) / 3600.0
    settled = [r for r in run if (r["ts"] - start) / 3600.0 >= WARMUP_HOURS]
    out: dict[str, Any] = {
        "pid": pid,
        "run_hours": round(hours, 1),
        "samples": len(run),
        "first": run[0],
        "latest": run[-1],
        "peak_private_mb": max((r["private_mb"] for r in run if isinstance(r.get("private_mb"), (int, float))),
                               default=None),
        "flags": [],
    }
    settled_hours = (settled[-1]["ts"] - settled[0]["ts"]) / 3600.0 if len(settled) > 1 else 0.0
    if settled_hours < MIN_HOURS:
        out["status"] = "too_early"
        out["needs_hours"] = round(WARMUP_HOURS + MIN_HOURS - hours, 1)
        return out

    xs, ys = _series(settled, "private_mb", start)
    if len(xs) < 3:
        xs, ys = _series(settled, "rss_mb", start)
    slope, r2 = _fit(xs, ys) if len(xs) >= 3 else (0.0, 0.0)
    rise = ys[-1] - ys[0] if ys else 0.0
    out.update(status="measured", settled_hours=round(settled_hours, 1),
               private_mb_per_h=round(slope, 2), fit_r2=round(r2, 2), settled_rise_mb=round(rise, 1))
    if slope >= GROWTH_MB_PER_H and rise >= GROWTH_MIN_MB and r2 >= FIT_MIN_R2:
        out["flags"].append(
            f"private memory up {rise:.0f} MB over {settled_hours:.1f}h after warm-up "
            f"({slope:.1f} MB/h, r^2={r2:.2f})")

    bx, by = _series(settled, "py_blocks", start)
    if len(by) >= 3 and by[0] > 0:
        b_slope, b_r2 = _fit(bx, by)
        b_share = (by[-1] - by[0]) / by[0]
        out["py_blocks_change_pct"] = round(100 * b_share, 1)
        if b_share >= 0.25 and b_r2 >= FIT_MIN_R2 and b_slope > 0:
            out["flags"].append(f"Python allocated blocks up {100 * b_share:.0f}% after warm-up")
        elif out["flags"] and b_share < 0.05:
            out["flags"].append("Python blocks flat while private memory grew: native-library side")
    for key, label in (("tasks", "asyncio tasks"), ("threads", "threads")):
        _, vals = _series(settled, key, start)
        if len(vals) >= 3 and vals[0] > 0 and min(vals[-3:]) >= vals[0] * 1.5 + 5:
            out["flags"].append(f"{label} {vals[0]:.0f} -> {vals[-1]:.0f} after warm-up")
    return out
