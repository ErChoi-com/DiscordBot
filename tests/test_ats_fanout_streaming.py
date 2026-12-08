"""A streaming fan-out hands its rows on as companies finish.

Each platform's fan-out used to hold every company's postings until the last
company answered, then return them all. With a dozen platforms running at once
that was 215k postings (~1GB of descriptions) sitting in finished futures in
the live bot, which climbed ~70MB a minute toward 7GB. With on_rows the rows
leave in chunks, and nothing keeps a finished company's result.
"""
from __future__ import annotations

import gc
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services import ats_etags, ats_service  # noqa: E402

PLATFORM = "greenhouse"


@pytest.fixture
def platform(monkeypatch):
    calls = {"dedup": 0}

    def _scrape(slug, keywords, location, max_jobs):
        return [{"title": f"{slug}-{i}", "job_url": f"https://x/{slug}/{i}"} for i in range(3)]

    def _dedup(p, rows):
        calls["dedup"] += 1
        return rows

    monkeypatch.setitem(ats_service._SCRAPERS, PLATFORM, _scrape)
    monkeypatch.setitem(ats_service.PLATFORM_WORKERS, PLATFORM, 2)
    monkeypatch.setattr(ats_service, "reset_refusal_breaker", lambda p: None)
    monkeypatch.setattr(ats_service, "flush_dead_slugs", lambda: None)
    monkeypatch.setattr(ats_service, "_drop_already_archived", _dedup)
    monkeypatch.setattr(ats_service, "_stamp_levels", lambda rows, levels: rows)
    monkeypatch.setattr(ats_service, "ATS_STREAM_CHUNK_ROWS", 5)
    monkeypatch.setattr(ats_service, "LAST_FANOUT", {})
    return calls


def test_rows_arrive_in_chunks_and_none_are_returned(platform):
    chunks: list[list[dict]] = []
    slugs = [f"c{i}" for i in range(10)]

    returned = ats_service.scrape_ats_platform(
        PLATFORM, "", "", 0, company_slugs=slugs, max_seconds=30, on_rows=chunks.append)

    assert returned == []
    assert len(chunks) > 1, "everything arrived at once; nothing streamed"
    assert all(len(c) <= 5 + 2 for c in chunks[:-1])      # a chunk overshoots by at most one company
    urls = sorted(r["job_url"] for c in chunks for r in c)
    assert urls == sorted(f"https://x/c{i}/{j}" for i in range(10) for j in range(3))
    assert platform["dedup"] == len(chunks), "every chunk is deduped against the archive"
    assert ats_service.LAST_FANOUT[PLATFORM].items() >= {"submitted": 10, "completed": 10}.items()  # plus its stamp


def test_without_a_sink_the_rows_are_returned_as_before(platform):
    rows = ats_service.scrape_ats_platform(
        PLATFORM, "", "", 0, company_slugs=["a", "b"], max_seconds=30)
    assert len(rows) == 6
    assert platform["dedup"] == 1, "one dedup over the whole batch, as before"


def test_a_handed_on_result_is_not_kept_by_the_fanout(platform, monkeypatch):
    """The point of the change: once on_rows has a company's rows, the fan-out
    must hold no reference to them."""
    import weakref

    class Row(dict):
        pass

    refs: list[weakref.ref] = []

    def _scrape(slug, keywords, location, max_jobs):
        row = Row(title=slug, job_url=f"https://x/{slug}")
        refs.append(weakref.ref(row))
        return [row]

    monkeypatch.setitem(ats_service._SCRAPERS, PLATFORM, _scrape)
    seen_alive: list[int] = []

    def _sink(rows):
        del rows[:]
        gc.collect()
        seen_alive.append(sum(1 for r in refs if r() is not None))

    ats_service.scrape_ats_platform(
        PLATFORM, "", "", 0, company_slugs=[f"c{i}" for i in range(20)],
        max_seconds=30, on_rows=_sink)

    # At each flush only rows of companies finished since that flush (and
    # being collected right now) may still be alive, never the whole fleet.
    assert seen_alive and max(seen_alive) < 20


def test_a_failing_sink_cancels_the_queued_fetches(platform, monkeypatch):
    started = {"n": 0}
    lock = threading.Lock()

    def _slow(slug, keywords, location, max_jobs):
        with lock:
            started["n"] += 1
        time.sleep(0.05)
        return [{"title": slug, "job_url": f"https://x/{slug}/{i}"} for i in range(5)]

    monkeypatch.setitem(ats_service._SCRAPERS, PLATFORM, _slow)

    def _boom(rows):
        raise RuntimeError("sink broke")

    t0 = time.monotonic()
    with pytest.raises(RuntimeError):
        ats_service.scrape_ats_platform(
            PLATFORM, "", "", 0, company_slugs=[f"c{i}" for i in range(200)],
            max_seconds=30, on_rows=_boom)
    assert time.monotonic() - t0 < 2.0
    assert started["n"] < 200, "the queued fetches ran anyway"


# ── the manager side ───────────────────────────────────────────────────────

def _manager(tmp_path, monkeypatch, health):
    from types import SimpleNamespace

    from watchers.manager import WatcherManager

    mgr = WatcherManager.__new__(WatcherManager)
    mgr.store = SimpleNamespace(channel_job_settings={})
    mgr.config = SimpleNamespace(base_dir=tmp_path)
    mgr.health = SimpleNamespace(record_ats_platform_result=lambda *a, **k: health.append((a, k)))
    monkeypatch.setattr(mgr, "_ordered_slugs", lambda p: ["a"])
    monkeypatch.setattr(mgr, "_remember_fanout", lambda *a, **k: None)
    monkeypatch.setattr(mgr, "_ats_last_fanout", lambda p: {"submitted": 1, "completed": 1})
    monkeypatch.setattr(mgr, "_ats_fanout_budget_seconds", lambda: 30)
    return mgr


def _streaming_scrape(chunks):
    def _scrape(**kw):
        for chunk in chunks:
            kw["on_rows"](chunk)
        return []
    return _scrape


def test_the_manager_writes_each_chunk_and_counts_them(tmp_path, monkeypatch):
    health: list = []
    logged: list[int] = []
    order: list[str] = []
    mgr = _manager(tmp_path, monkeypatch, health)
    monkeypatch.setattr("watchers.manager._scrape_ats_platform",
                        _streaming_scrape([[{"job_url": "1"}] * 3, [{"job_url": "2"}] * 2]))
    monkeypatch.setattr("services.jba.merge_data.log_jobs",
                        lambda rows: order.append("log") or logged.append(len(rows)) or 1)
    monkeypatch.setattr(ats_etags, "commit", lambda p: order.append("commit") or 0)

    assert mgr._scrape_one_platform(PLATFORM) == 5
    assert logged == [3, 2]
    assert order == ["log", "log", "commit"]
    (_, count), kw = health[-1]
    assert (count, kw["new_count"]) == (5, 2)


def test_one_failed_chunk_withholds_the_validator_commit(tmp_path, monkeypatch):
    health: list = []
    committed: list[str] = []
    mgr = _manager(tmp_path, monkeypatch, health)
    monkeypatch.setattr("watchers.manager._scrape_ats_platform",
                        _streaming_scrape([[{"job_url": "1"}], [{"job_url": "2"}]]))
    calls = {"n": 0}

    def _log(rows):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("database locked")
        return len(rows)

    monkeypatch.setattr("services.jba.merge_data.log_jobs", _log)
    monkeypatch.setattr(ats_etags, "commit", lambda p: committed.append(p) or 0)

    assert mgr._scrape_one_platform(PLATFORM) == 2
    assert calls["n"] == 2, "a later chunk is still written"
    assert committed == []
    (_, count), kw = health[-1]
    assert (count, kw["new_count"]) == (2, 1)
