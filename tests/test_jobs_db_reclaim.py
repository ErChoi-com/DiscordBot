"""The weekly archive must shrink jobs.db, not leave it at its high-water mark.

A DELETE only moves pages onto SQLite's freelist, so the live file used to
stay at the size of the biggest week (1.35 GB on disk for 0.27 GB of rows).
These run real rollovers against a real file and measure the file on disk.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.jba import merge_data  # noqa: E402

ROW_BYTES = 4000
ROWS_PER_DAY = 300  # ~1.2 MB per day of payload


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(merge_data, "_JOBS_DIR", tmp_path)
    monkeypatch.setattr(merge_data, "_DB_PATH", tmp_path / "jobs.db")
    monkeypatch.setattr(merge_data, "_last_archive_week", None)
    monkeypatch.setattr(merge_data, "_reclaim_retry_at", None)
    monkeypatch.setattr(merge_data._local, "conn", None, raising=False)
    yield tmp_path / "jobs.db"
    conn = getattr(merge_data._local, "conn", None)
    if conn is not None:
        conn.close()
        merge_data._local.conn = None


def _fill(days: list[str]) -> None:
    conn = merge_data._get_conn()
    for day in days:
        conn.executemany(
            "INSERT INTO jobs (date_key, dedup_key, scraped_at, data) VALUES (?, ?, ?, ?)",
            [
                (day, f"{day}-{i}", f"{day}T00:00:00",
                 json.dumps({"title": f"job {i}", "blob": "x" * ROW_BYTES}))
                for i in range(ROWS_PER_DAY)
            ],
        )
    conn.commit()


def _on_disk(path: Path) -> int:
    wal = path.with_name(path.name + "-wal")
    return path.stat().st_size + (wal.stat().st_size if wal.exists() else 0)


def _pragma(name: str) -> int:
    return merge_data._get_conn().execute(f"PRAGMA {name}").fetchone()[0]


# _week_label buckets by day of month (1-7, 8-14, 15-21, 22+), not by weekday.
LAST_WEEK = ["2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11", "2026-09-12"]
THIS_WEEK = ["2026-09-15", "2026-09-16"]
TODAY = "2026-09-17"
NEXT_WEEK = "2026-09-22"


def test_first_rollover_converts_and_shrinks_the_file(db):
    _fill(LAST_WEEK + THIS_WEEK)
    assert _pragma("auto_vacuum") == 0  # a pre-existing file starts without it
    before = _on_disk(db)

    merge_data._archive_old_weeks(TODAY)

    after = _on_disk(db)
    assert _pragma("auto_vacuum") == merge_data._AUTO_VACUUM_INCREMENTAL
    assert _pragma("freelist_count") == 0
    # 5 of 7 days left; the file must follow them down, not stay put.
    assert after < before * 0.45, (before, after)

    # The archived week really landed in its zip, and this week stayed live.
    zips = list(db.parent.glob("2026-09/*.zip"))
    assert len(zips) == 1
    with zipfile.ZipFile(zips[0]) as zf:
        assert sorted(zf.namelist()) == [f"{d}.json" for d in LAST_WEEK]
        assert len(json.loads(zf.read("2026-09-08.json"))) == ROWS_PER_DAY
    live = merge_data._get_conn().execute("SELECT DISTINCT date_key FROM jobs").fetchall()
    assert sorted(r[0] for r in live) == THIS_WEEK


def test_later_rollovers_reclaim_incrementally(db):
    _fill(LAST_WEEK)
    merge_data._archive_old_weeks(TODAY)  # converts
    empty = _on_disk(db)

    _fill(THIS_WEEK + ["2026-09-17", "2026-09-18", "2026-09-19"])
    peak = _on_disk(db)
    assert peak > empty * 5

    vacuums = []
    merge_data._get_conn().set_trace_callback(vacuums.append)
    try:
        merge_data._archive_old_weeks(NEXT_WEEK)
    finally:
        merge_data._get_conn().set_trace_callback(None)

    # Already converted, so no full rewrite: only the incremental pass.
    assert "VACUUM" not in vacuums
    assert "PRAGMA incremental_vacuum" in vacuums
    assert _pragma("freelist_count") == 0
    assert _on_disk(db) < peak * 0.2, (peak, _on_disk(db))


def test_nothing_to_archive_leaves_the_file_alone(db):
    _fill(THIS_WEEK)
    before = _on_disk(db)
    merge_data._archive_old_weeks(TODAY)
    assert _pragma("auto_vacuum") == 0
    assert _on_disk(db) == before


def test_a_reader_blocking_the_checkpoint_schedules_a_retry(db, monkeypatch):
    # The real failure: another thread's connection is mid-read. VACUUM and
    # the pragma both "succeed", but the checkpoint reports busy and the file
    # keeps its size. It must be retried, not forgotten for a week.
    _fill(LAST_WEEK)
    # The bot waits up to 10s for the lock; the outcome is the same at 0.2s.
    merge_data._get_conn().execute("PRAGMA busy_timeout = 200")
    reader = sqlite3.connect(str(db))
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM jobs").fetchone()
    now = [1000.0]
    monkeypatch.setattr(merge_data.time, "monotonic", lambda: now[0])
    try:
        big = _on_disk(db)
        merge_data._archive_old_weeks(TODAY)
        assert merge_data._reclaim_retry_at == 1000.0 + merge_data._RECLAIM_RETRY_S
        assert _on_disk(db) > big * 0.5  # nothing reached the file yet

        # Still inside the back-off: a later log call must not retry yet.
        merge_data._archive_old_weeks(TODAY)
        assert merge_data._reclaim_retry_at == 1000.0 + merge_data._RECLAIM_RETRY_S
    finally:
        reader.rollback()
        reader.close()

    now[0] += merge_data._RECLAIM_RETRY_S
    merge_data._archive_old_weeks(TODAY)  # the next log call in the same week
    assert merge_data._reclaim_retry_at is None
    assert _pragma("auto_vacuum") == merge_data._AUTO_VACUUM_INCREMENTAL
    assert _on_disk(db) < big * 0.1, (big, _on_disk(db))
