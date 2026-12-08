"""The Go ATS fleet adapter: routing, the subprocess protocol, and the
bookkeeping scrape_ats_platform keeps doing in Python for a Go fan-out.

The end-to-end test drives the real binary (ats_fleet/bin) with every slug
already marked dead in a temporary data dir, so it runs the whole protocol
without sending a request anywhere.
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import time
from datetime import date
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services import ats_dead_slugs, ats_etags, ats_fleet_go, ats_service  # noqa: E402

PLATFORM = "greenhouse"


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """Go routing on for greenhouse; every state path under tmp_path."""
    data = tmp_path / "data"
    (data / "dead_slugs").mkdir(parents=True)
    monkeypatch.setenv(ats_fleet_go.ENV_PLATFORMS, PLATFORM)
    monkeypatch.setattr(ats_fleet_go, "DATA_DIR", data)
    monkeypatch.setattr(ats_service._dead_book, "folder", data / "dead_slugs")
    monkeypatch.setattr(ats_service, "LAST_FANOUT", {})
    monkeypatch.setattr(ats_service, "_flush_company_names", lambda: None)
    monkeypatch.setattr(ats_service, "_resolve_names", lambda p, pending: None)
    ats_service.clear_dead_slugs()
    ats_service.reset_refusal_breaker(PLATFORM)
    ats_etags.clear_all()
    yield data
    ats_service.clear_dead_slugs()
    ats_service.reset_refusal_breaker(PLATFORM)
    ats_etags.clear_all()


def test_only_unfiltered_scrapes_of_listed_platforms_route(monkeypatch):
    monkeypatch.setenv(ats_fleet_go.ENV_PLATFORMS, " Greenhouse , lever")
    monkeypatch.setattr(ats_fleet_go, "binary", lambda: Path(__file__))
    assert ats_fleet_go.should_route("greenhouse", "", "")
    assert ats_fleet_go.should_route("lever", "  ", None)
    assert not ats_fleet_go.should_route("ashby", "", "")
    assert not ats_fleet_go.should_route("greenhouse", "python", "")
    assert not ats_fleet_go.should_route("greenhouse", "", "Toronto")
    monkeypatch.setattr(ats_fleet_go, "binary", lambda: None)
    assert not ats_fleet_go.should_route("greenhouse", "", "")


def _fake_child(monkeypatch, tmp_path, body: str) -> None:
    """Make run_scrape start `python <script>` in place of the binary."""
    script = tmp_path / "fake_atsfleet.py"
    script.write_text(textwrap.dedent(body), encoding="utf-8")
    monkeypatch.setattr(ats_fleet_go, "binary", lambda: script)
    monkeypatch.setattr(ats_fleet_go.platform_support, "low_priority_popen_args",
                        lambda cmd: ([sys.executable, str(script)], {}))


def test_client_streams_chunks_and_returns_the_summary(monkeypatch, tmp_path, capsys):
    _fake_child(monkeypatch, tmp_path, """
        import json, sys
        req = json.loads(sys.stdin.read())
        print("[ats] hello from go", file=sys.stderr)
        for i in range(3):
            rows = [{"job_url": f"u{i}-{j}", "slug": s} for j, s in enumerate(req["slugs"])]
            print(json.dumps({"type": "rows", "rows": rows}), flush=True)
        print(json.dumps({"type": "summary", "submitted": len(req["slugs"]), "completed": 2}))
    """)
    chunks = []
    summary = ats_fleet_go.run_scrape({"slugs": ["a", "b"], "budget_s": 30}, chunks.append)
    assert [len(c) for c in chunks] == [2, 2, 2]
    assert summary["submitted"] == 2 and summary["completed"] == 2
    assert summary["rows_received"] == 6
    assert "[ats] hello from go" in capsys.readouterr().out


def test_a_hung_child_is_killed_after_budget_plus_grace(monkeypatch, tmp_path):
    _fake_child(monkeypatch, tmp_path, """
        import json, sys, time
        sys.stdin.read()
        print(json.dumps({"type": "rows", "rows": [{"job_url": "x"}]}), flush=True)
        time.sleep(60)
    """)
    monkeypatch.setattr(ats_fleet_go, "KILL_GRACE_S", 0.5)
    started = time.monotonic()
    chunks = []
    summary = ats_fleet_go.run_scrape({"slugs": ["a"], "budget_s": 0.5}, chunks.append)
    assert time.monotonic() - started < 20
    assert "error" in summary and "submitted" not in summary
    assert summary["rows_received"] == 1 and len(chunks) == 1


def test_go_fanout_bookkeeping_matches_the_python_path(isolated, monkeypatch):
    seen_requests = []
    dedup_calls = []
    committed = []

    def fake_run(request, on_chunk):
        seen_requests.append(request)
        on_chunk([{"job_url": "https://x/1", "company": "a"}, {"job_url": "https://x/old", "company": "a"}])
        on_chunk([{"job_url": "https://x/2", "company": "b"}])
        return {"type": "summary", "submitted": 3, "completed": 2, "unchanged": 4,
                "refusals": 30, "pending_etags": 2, "rows_received": 3}

    def dedup(platform, rows):
        dedup_calls.append(len(rows))
        return [r for r in rows if not r["job_url"].endswith("old")]

    monkeypatch.setattr(ats_fleet_go, "binary", lambda: Path(__file__))
    monkeypatch.setattr(ats_fleet_go, "run_scrape", fake_run)
    monkeypatch.setattr(ats_fleet_go, "commit", lambda p, run_id: committed.append((p, run_id)) or 2)
    monkeypatch.setattr(ats_service, "_drop_already_archived", dedup)
    monkeypatch.setattr(ats_service, "_SCRAPERS", {PLATFORM: lambda *a: pytest.fail("Python path ran")})

    chunks = []
    out = ats_service.scrape_ats_platform(PLATFORM, "", "", 0, company_slugs=["a", "b", "c"],
                                          max_seconds=40, on_rows=chunks.append)
    assert out == []
    assert dedup_calls == [2, 1], "each chunk is deduped against the archive as it arrives"
    assert [r["job_url"] for c in chunks for r in c] == ["https://x/1", "https://x/2"]
    request = seen_requests[0]
    assert request["slugs"] == ["a", "b", "c"] and request["budget_s"] == 40.0
    assert request["max_per_company"] == 10_000 and request["data_dir"] == str(isolated)
    assert ats_service.LAST_FANOUT[PLATFORM].items() >= {"submitted": 3, "completed": 2}.items()  # plus its stamp
    assert ats_service.refusal_report() == {PLATFORM: 30}
    assert ats_etags.unchanged_count(PLATFORM) == 4

    # Validators are committed only when the caller says the rows are logged.
    assert committed == []
    assert ats_etags.commit(PLATFORM) == 2
    assert committed == [(PLATFORM, request["run_id"])]
    assert ats_etags.commit(PLATFORM) == 0, "a run commits once"


def test_a_failed_go_run_commits_nothing_and_records_no_coverage(isolated, monkeypatch):
    committed = []

    def dying_run(request, on_chunk):
        on_chunk([{"job_url": "https://x/1", "company": "a"}])
        return {"error": "atsfleet exited 1 without a summary", "rows_received": 1}

    monkeypatch.setattr(ats_fleet_go, "binary", lambda: Path(__file__))
    monkeypatch.setattr(ats_fleet_go, "run_scrape", dying_run)
    monkeypatch.setattr(ats_fleet_go, "commit", lambda p, run_id: committed.append(run_id) or 1)
    monkeypatch.setattr(ats_service, "_drop_already_archived", lambda p, rows: rows)
    chunks = []
    ats_service.scrape_ats_platform(PLATFORM, "", "", 0, company_slugs=["a", "b"],
                                    max_seconds=30, on_rows=chunks.append)
    assert [r["job_url"] for c in chunks for r in c] == ["https://x/1"], "arrived rows are kept"
    assert ats_etags.commit(PLATFORM) == 0 and committed == []
    assert PLATFORM not in ats_service.LAST_FANOUT


def test_python_save_keeps_what_go_wrote_meanwhile(isolated):
    """Both processes write the same dead-slug file; neither may undo the other."""
    today = date.today().isoformat()
    path = isolated / "dead_slugs" / f"{PLATFORM}.json"
    path.write_text(json.dumps({"go-clears": today, "py-clears": today}), encoding="utf-8")
    assert ats_service._is_dead(PLATFORM, "go-clears")      # Python loads its cache now
    ats_service._mark_dead(PLATFORM, "py-marks")
    ats_service._mark_alive(PLATFORM, "py-clears")
    # Go's run, meanwhile: clears one slug, marks another.
    path.write_text(json.dumps({"py-clears": today, "go-marks": today}), encoding="utf-8")

    ats_service.flush_dead_slugs()
    ats_service._hand_dead_slugs_to_file(PLATFORM)

    assert json.loads(path.read_text(encoding="utf-8")) == {"go-marks": today, "py-marks": today}
    assert ats_service._is_dead(PLATFORM, "go-marks") and not ats_service._is_dead(PLATFORM, "go-clears")


def test_python_never_saves_over_an_unreadable_dead_file(isolated):
    path = isolated / "dead_slugs" / f"{PLATFORM}.json"
    half = '{"a": "2026-11-01", "b": "2026-11'
    path.write_text(half, encoding="utf-8")
    ats_service._mark_dead(PLATFORM, "new")
    ats_service.flush_dead_slugs()
    assert path.read_text(encoding="utf-8") == half
    # The mark waits; once the file reads again, it is saved.
    path.write_text(json.dumps({"a": "2026-11-01"}), encoding="utf-8")
    ats_service.flush_dead_slugs()
    assert set(json.loads(path.read_text(encoding="utf-8"))) == {"a", "new"}


def test_an_uncommitted_go_run_is_dropped_by_the_next_reset(isolated, monkeypatch):
    committed = []
    ats_etags.adopt_external(PLATFORM, 1, lambda: committed.append(1) or 1)
    ats_etags.reset(PLATFORM)
    assert ats_etags.commit(PLATFORM) == 0 and committed == []


def test_a_binary_that_fails_before_any_row_falls_back_to_python(isolated, monkeypatch):
    monkeypatch.setattr(ats_fleet_go, "binary", lambda: Path(__file__))
    monkeypatch.setattr(ats_fleet_go, "run_scrape",
                        lambda request, on_chunk: {"error": "boom", "rows_received": 0})
    monkeypatch.setattr(ats_service, "_SCRAPERS",
                        {PLATFORM: lambda slug, k, loc, n: [{"job_url": f"https://x/{slug}", "company": slug}]})
    monkeypatch.setattr(ats_service, "_drop_already_archived", lambda p, rows: rows)
    rows = ats_service.scrape_ats_platform(PLATFORM, "", "", 0, company_slugs=["a", "b"], max_seconds=30)
    assert sorted(r["job_url"] for r in rows) == ["https://x/a", "https://x/b"]


needs_binary = pytest.mark.skipif(
    ats_fleet_go._DEFAULT_BINARY.is_file() is False,
    reason="ats_fleet/bin not built (go build -o bin/atsfleet.exe ./cmd/atsfleet)")


def _binary_json(*args: str):
    done = subprocess.run([str(ats_fleet_go._DEFAULT_BINARY), *args],
                          capture_output=True, timeout=30, check=True)
    return json.loads(done.stdout)


@needs_binary
def test_settings_copied_into_go_still_match_python():
    """A Python edit to any of these must be made in ats_fleet/fleet too."""
    go = _binary_json("constants")
    python = {
        "USER_AGENTS": ats_service.USER_AGENTS,
        # urllib3 builds it from the codecs this interpreter has.
        "ACCEPT_ENCODING": requests.utils.default_headers()["Accept-Encoding"],
        "ATS_REVALIDATED_PLATFORMS": sorted(ats_service.ATS_REVALIDATED_PLATFORMS),
        "REQUEST_TIMEOUT": float(ats_service.REQUEST_TIMEOUT),
        "DEAD_SLUG_TTL_DAYS": ats_dead_slugs.DEAD_SLUG_TTL_DAYS,
        "DEAD_SLUG_RECHECK_DAYS": ats_dead_slugs.DEAD_SLUG_RECHECK_DAYS,
        "DEAD_SLUG_RECHECK_SPREAD_DAYS": ats_dead_slugs.DEAD_SLUG_RECHECK_SPREAD_DAYS,
        "_REFUSAL_TRIP": ats_service._REFUSAL_TRIP,
        "ats_etags.TTL_S": ats_etags.TTL_S,
        "ats_etags.PRUNE_AGE_S": ats_etags.PRUNE_AGE_S,
    }
    assert go == python


@needs_binary
def test_the_built_binary_is_not_older_than_its_source():
    built = ats_fleet_go._DEFAULT_BINARY.stat().st_mtime
    source = ats_fleet_go._REPO_ROOT / "ats_fleet"
    newer = [p.name for p in source.rglob("*.go")
             if not p.name.endswith("_test.go") and p.stat().st_mtime > built]
    assert not newer, f"rebuild ats_fleet/bin (go build -o bin/atsfleet.exe ./cmd/atsfleet): {newer} changed"


@needs_binary
def test_every_go_platform_has_a_python_scraper_to_fall_back_to():
    assert set(_binary_json("platforms")) <= set(ats_service._SCRAPERS)


@needs_binary
def test_real_binary_end_to_end_without_network(isolated, monkeypatch):
    """Every slug is dead as of today, so Go answers from its own state alone."""
    monkeypatch.delenv(ats_fleet_go.ENV_BINARY, raising=False)
    slugs = ["acme-one", "acme-two"]
    today = date.today().isoformat()
    dead_file = isolated / "dead_slugs" / f"{PLATFORM}.json"
    dead_file.write_text(json.dumps({s: today for s in slugs}), encoding="utf-8")
    # A cache Python loaded before the run must not outlive it.
    assert ats_service._is_dead(PLATFORM, "acme-one")

    chunks = []
    out = ats_service.scrape_ats_platform(PLATFORM, "", "", 0, company_slugs=slugs,
                                          max_seconds=30, on_rows=chunks.append)
    assert out == [] and chunks == []
    assert ats_service.LAST_FANOUT[PLATFORM].items() >= {"submitted": 2, "completed": 2}.items()  # plus its stamp
    assert PLATFORM not in ats_service._dead_book.dates, "Python's stale cache was kept"
    assert json.loads(dead_file.read_text(encoding="utf-8")) == {s: today for s in slugs}
    assert ats_etags.commit(PLATFORM) == 0
    assert (isolated / "ats_fleet" / "etags.db").is_file()
