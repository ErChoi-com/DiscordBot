"""The ATS cycle count survives a restart.

The loop allows four cycles a UTC day, six hours apart. It used to count them
in a local variable, so `.reset` (or a crash) started the day over at zero and
ran a fresh cycle immediately. The last four cycle times now live in a file;
the loop reads them at startup.
"""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from services import ats_run_log  # noqa: E402
from test_ats_cycle_pacing import _drive, _manager  # noqa: E402
from watchers import manager as manager_module  # noqa: E402


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


def test_record_keeps_only_the_newest_four(tmp_path):
    path = tmp_path / "runs.json"
    base = 1_700_000_000.0
    for i in range(6):
        runs = ats_run_log.record(path, base + i * 3600)
    assert runs == [base + i * 3600 for i in range(2, 6)]
    stored = json.loads(path.read_text(encoding="utf-8"))["runs"]
    assert stored == [_iso(base + i * 3600) for i in range(2, 6)]
    assert ats_run_log.load(path) == runs
    assert not (tmp_path / "runs.json.tmp").exists()


def test_missing_or_corrupt_file_reads_as_no_runs(tmp_path):
    assert ats_run_log.load(tmp_path / "absent.json") == []
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert ats_run_log.load(bad) == []
    bad.write_text(json.dumps({"runs": ["garbage"]}), encoding="utf-8")
    assert ats_run_log.load(bad) == []
    # And a corrupt file is replaced, not appended to, by the next record.
    assert ats_run_log.record(bad, 1_700_000_000.0) == [1_700_000_000.0]


def test_count_on_day_is_by_utc_date():
    midnight = datetime(2026, 10, 5, tzinfo=timezone.utc).timestamp()
    runs = [midnight - 1, midnight, midnight + 6 * 3600, midnight + 86399]
    assert ats_run_log.count_on_day(runs, "2026-10-05") == 3
    assert ats_run_log.count_on_day(runs, "2026-10-04") == 1
    assert ats_run_log.count_on_day(runs, "2026-10-06") == 0


def _write_runs(tmp_path: Path, stamps: list[float]) -> Path:
    path = tmp_path / manager_module._ATS_RUNS_STATE
    path.write_text(json.dumps({"runs": [_iso(t) for t in stamps]}), encoding="utf-8")
    return path


def test_a_restart_after_four_cycles_today_runs_none(tmp_path, monkeypatch):
    """The bug: a restart forgot the day's four cycles and started a fifth."""
    manager, health = _manager(tmp_path)
    monkeypatch.setattr(manager_module, "_ATS_PLATFORMS", ("greenhouse",))
    monkeypatch.setattr(manager_module, "_BAMBOOHR", "bamboohr")
    now = datetime.now(timezone.utc).timestamp()
    _write_runs(tmp_path, [now - k for k in (4, 3, 2, 1)])

    started = {"n": 0}

    async def _gather(platforms, scrape_one):
        started["n"] += 1
        return []

    monkeypatch.setattr(manager, "_gather_ats_platforms", _gather)
    asyncio.run(_drive(manager, lambda: health.get_ats_health().scrapes_today == 4, settle=0.3))
    assert started["n"] == 0
    assert health.get_ats_health().daily_cap == 4


def test_a_restart_inside_the_interval_waits_it_out(tmp_path, monkeypatch):
    """One cycle an hour ago: the restart must not run the next one now."""
    manager, health = _manager(tmp_path)
    monkeypatch.setattr(manager_module, "_ATS_PLATFORMS", ("greenhouse",))
    monkeypatch.setattr(manager_module, "_BAMBOOHR", "bamboohr")
    now = datetime.now(timezone.utc)
    # Clamped to today so the test means the same thing just after midnight.
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    last = max(midnight, now - timedelta(hours=1)).timestamp()
    _write_runs(tmp_path, [last])

    started = {"n": 0}

    async def _gather(platforms, scrape_one):
        started["n"] += 1
        return []

    monkeypatch.setattr(manager, "_gather_ats_platforms", _gather)
    asyncio.run(_drive(manager, lambda: health.get_ats_health().scrapes_today == 1, settle=0.3))
    assert started["n"] == 0


def test_a_new_cycle_is_written_and_the_oldest_dropped(tmp_path, monkeypatch):
    """Yesterday's four runs do not count today; the cycle that runs is
    appended and the oldest of the four falls off."""
    manager, health = _manager(tmp_path)
    monkeypatch.setattr(manager_module, "_ATS_PLATFORMS", ("greenhouse",))
    monkeypatch.setattr(manager_module, "_BAMBOOHR", "bamboohr")
    midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    old = [(midnight - timedelta(hours=h)).timestamp() for h in (24, 18, 12, 7)]
    path = _write_runs(tmp_path, old)

    started = {"n": 0}

    async def _gather_times_out(platforms, scrape_one):
        started["n"] += 1
        await asyncio.sleep(0)
        raise asyncio.TimeoutError()

    monkeypatch.setattr(manager, "_gather_ats_platforms", _gather_times_out)
    asyncio.run(_drive(manager, lambda: started["n"] >= 1 and len(ats_run_log.load(path)) == 4
                       and ats_run_log.load(path)[-1] > old[-1], settle=0.3))
    assert started["n"] == 1
    runs = ats_run_log.load(path)
    assert runs[:3] == old[1:]
    assert runs[-1] >= midnight.timestamp()
    assert health.get_ats_health().scrapes_today == 1
