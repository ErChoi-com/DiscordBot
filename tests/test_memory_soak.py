"""memory_soak: the live process's memory readings, the sample log, and the trend flags.

The trend tests feed synthetic runs shaped like what the watchdog writes (one
sample per 5 min) and check that steady growth is flagged while warm-up,
a plateau and GC sawtooth are not.
"""
from __future__ import annotations

import asyncio
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from services import memory_soak  # noqa: E402
from services import platform_support  # noqa: E402

STEP_S = 300.0
T0 = 1_800_000_000.0


def _run(hours: float, private_at, *, pid: int = 4242, blocks_at=None, tasks_at=None, threads_at=None,
         start: float = T0) -> list[dict]:
    rows = []
    n = int(hours * 3600 / STEP_S) + 1
    for i in range(n):
        h = i * STEP_S / 3600.0
        rows.append({
            "ts": start + i * STEP_S, "pid": pid,
            "rss_mb": private_at(h) + 40.0, "private_mb": private_at(h),
            "py_blocks": int(blocks_at(h)) if blocks_at else 900_000,
            "tasks": int(tasks_at(h)) if tasks_at else 40,
            "threads": int(threads_at(h)) if threads_at else 60,
        })
    return rows


# --- the reader against this real process ---------------------------------

@pytest.mark.skipif(not platform_support.is_windows(), reason="the live reading is the host's own branch")
def test_windows_reading_tracks_a_real_allocation():
    rss0, private0 = platform_support.process_memory()
    assert rss0 and private0
    block = bytearray(128 * 2**20)
    block[::4096] = b"\x01" * len(block[::4096])  # touch every page so it is resident
    rss1, private1 = platform_support.process_memory()
    del block
    assert private1 - private0 >= 120 * 2**20
    assert rss1 - rss0 >= 120 * 2**20


def test_linux_reading_parses_proc_status(tmp_path, monkeypatch):
    status = tmp_path / "status"
    status.write_text("Name:\tpython\nVmPeak:\t  900000 kB\nVmRSS:\t  512000 kB\n"
                      "RssAnon:\t  400000 kB\nRssFile:\t  112000 kB\n", encoding="ascii")
    monkeypatch.setattr(platform_support, "PROC_SELF_STATUS", str(status))
    assert platform_support.process_memory("Linux") == (512000 * 1024, 400000 * 1024)


def test_linux_reading_without_proc_is_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(platform_support, "PROC_SELF_STATUS", str(tmp_path / "missing"))
    assert platform_support.process_memory("Linux") == (None, None)


def test_sample_counts_the_running_loops_tasks():
    async def main():
        sleepers = [asyncio.create_task(asyncio.sleep(10)) for _ in range(5)]
        row = memory_soak.sample()
        for t in sleepers:
            t.cancel()
        await asyncio.gather(*sleepers, return_exceptions=True)
        return row

    row = asyncio.run(main())
    assert row["tasks"] == 6  # main plus the five sleepers
    assert row["threads"] >= 1 and row["py_blocks"] > 0
    assert memory_soak.sample()["tasks"] is None  # no loop running here


# --- the sample log ---------------------------------------------------------

def test_record_rotates_and_load_reads_both_generations(tmp_path, monkeypatch):
    log = tmp_path / "logs" / "memory_soak.jsonl"
    monkeypatch.setattr(memory_soak, "SAMPLE_LOG_ROTATE_BYTES", 400)
    for i in range(20):
        memory_soak.record({"ts": T0 + i, "pid": 1, "private_mb": float(i)}, log)
    rotated = log.with_name(log.name + ".1")
    assert rotated.exists() and log.exists()
    assert log.stat().st_size <= 400 + 100
    with log.open("a", encoding="utf-8") as fh:
        fh.write("{not json\n" + json.dumps({"pid": 1}) + "\n")
    rows = memory_soak.load(log)
    # Only one generation is kept, so the oldest are gone; what is left is in order.
    tss = [r["ts"] for r in rows]
    assert tss == sorted(tss) and tss[-1] == T0 + 19
    assert len(rows) == len(set(tss))


# --- the trend --------------------------------------------------------------

def test_steady_growth_after_warmup_is_flagged():
    rows = _run(12, lambda h: 900 + 30 * min(h, 2) + 6 * max(h - 2, 0))
    report = memory_soak.trend(rows)
    assert report["status"] == "measured"
    assert 5.5 <= report["private_mb_per_h"] <= 6.5
    assert any("private memory up" in f for f in report["flags"])
    # Python's blocks stayed flat, which points away from Python objects.
    assert any("native-library" in f for f in report["flags"])


def test_warmup_rise_then_plateau_is_not_flagged():
    rows = _run(14, lambda h: 600 + 400 * (1 - math.exp(-2 * h)))
    report = memory_soak.trend(rows)
    assert report["status"] == "measured" and report["flags"] == []


def test_gc_sawtooth_without_drift_is_not_flagged():
    rows = _run(14, lambda h: 1000 + 80 * ((h * 4) % 1.0))
    assert memory_soak.trend(rows)["flags"] == []


def test_slow_growth_under_the_floor_is_not_flagged():
    rows = _run(12, lambda h: 1000 + 1.0 * h)  # perfectly linear, but 1 MB/h
    report = memory_soak.trend(rows)
    assert report["fit_r2"] > 0.99 and report["flags"] == []


def test_a_short_run_is_too_early_and_says_how_long_to_wait():
    report = memory_soak.trend(_run(5, lambda h: 900 + 50 * h))
    assert report["status"] == "too_early" and report["flags"] == []
    assert report["needs_hours"] == pytest.approx(3.0, abs=0.1)


def test_only_the_latest_run_is_judged():
    old = _run(12, lambda h: 900 + 20 * h, pid=1)
    new = _run(10, lambda h: 900.0, pid=2, start=old[-1]["ts"] + 600)
    report = memory_soak.trend(old + new)
    assert report["pid"] == 2 and report["flags"] == []


def test_growing_python_blocks_tasks_and_threads_are_flagged():
    rows = _run(12, lambda h: 900 + 8 * h,
                blocks_at=lambda h: 1_000_000 * (1 + 0.06 * h),
                tasks_at=lambda h: 40 + 10 * h,
                threads_at=lambda h: 60.0)
    flags = memory_soak.trend(rows)["flags"]
    assert any("Python allocated blocks up" in f for f in flags)
    assert any(f.startswith("asyncio tasks") for f in flags)
    assert not any(f.startswith("threads") for f in flags)
    assert not any("native-library" in f for f in flags)


def test_no_samples():
    assert memory_soak.trend([]) == {"status": "no_samples", "flags": []}


# --- the MCP tool -----------------------------------------------------------

def test_mcp_tool_reads_the_log(tmp_path, monkeypatch):
    import time

    import mcp_server

    log = tmp_path / "memory_soak.jsonl"
    now = time.time()
    for row in _run(12, lambda h: 900 + 6 * h, start=now - 12 * 3600):
        memory_soak.record(row, log)
    monkeypatch.setattr(memory_soak, "SAMPLE_LOG", log)
    text = mcp_server.get_memory_trend(hours=72)
    assert isinstance(text, str) and "private memory up" in text and "measured" in text
    as_json = mcp_server.get_memory_trend(hours="72", format="json")
    assert as_json["status"] == "measured" and as_json["latest"].endswith("threads=60")

    monkeypatch.setattr(memory_soak, "SAMPLE_LOG", tmp_path / "none.jsonl")
    assert "no memory samples" in mcp_server.get_memory_trend()
