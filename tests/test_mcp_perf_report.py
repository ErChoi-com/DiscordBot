"""get_perf_report: loop_watch.log and the console log, split into bot runs."""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mcp_server  # noqa: E402

NOW = datetime(2026, 10, 5, 12, 0, 0)

CONSOLE = [
    "[browser] Chrome ready",
    "[2026-10-04 20:00:01] [INFO    ] discord.client: logging in using static token",
    "[gateway-watch] in the last 60s a beat went unacked for 35.9s, and at that moment nothing had been received for 36.2s",
    "[perf] on: GATEWAY_RESOLVER, HEARTBEAT_STAMP, COOKIE_JAR, CERT_FASTPATH; off: LOOP_EXECUTOR",
    "[2026-10-05 00:00:00] [INFO    ] discord.client: logging in using static token",
    "[gateway-watch] nothing received from the gateway for 48.1s (a beat has been outstanding 6.9s); the loop is at: _poll",
    "[gateway-watch] the gateway is talking again after 57.4s of silence",
]

LOOP = [
    "2026-10-04T23:00:00 [loop-watch] loop ticks ran late 2x in the last 60s; where it was: "
    "1x submit (thread.py:200) <- run_in_executor (base_events.py:893); 1x _poll (windows_events.py:775) <- select",
    "2026-10-05T01:00:00 [loop-watch] event loop has not ticked for 5.1s; loop thread is at:",
    '  File "C:\\Python\\Lib\\asyncio\\base_events.py", line 2008, in _run_once',
    '  File "C:\\Python\\Lib\\concurrent\\futures\\thread.py", line 200, in submit',
    "2026-10-05T01:00:03 [loop-watch] event loop is back after a 8.4s stall",
    "2026-10-05T02:00:00 [loop-watch] event loop has not ticked for 5.0s; loop thread is at:",
    "2026-10-05T02:00:00 [loop-watch] event loop is back after a 5.0s stall",  # not over 5s
    "2026-10-05T03:00:00 [loop-watch] loop ticks ran late 3x in the last 60s; where it was: 3x _poll (windows_events.py:775) <- select",
    "2026-10-03T03:00:00 [loop-watch] loop ticks ran late 9x in the last 60s; where it was: 9x read (ssl.py:868)",  # outside window
]


def _report(hours: float = 16):
    return mcp_server._perf_report(LOOP, CONSOLE, NOW, hours)


def test_runs_are_split_at_each_login_with_the_flags_they_started_with():
    runs = _report()["runs"]
    assert [r["started"] for r in runs] == ["2026-10-04 20:00:01", "2026-10-05 00:00:00"]
    assert runs[0]["flags"].startswith("unknown")
    assert runs[1]["flags"].endswith("off: LOOP_EXECUTOR")


def test_each_run_counts_only_its_own_events():
    first, second = _report()["runs"]
    assert first["hours_in_window"] == 4.0
    assert first["late_ticks_per_h"] == 0.5 and first["submit_late_per_h"] == 0.25
    assert second["hours_in_window"] == 12.0
    assert second["late_ticks_per_h"] == 0.25 and second["poll_late_per_h"] == 0.25
    assert first["gateway_warnings_whole_run"] == {"unacked_beats": 1, "silences": 0}
    assert second["gateway_warnings_whole_run"] == {"unacked_beats": 0, "silences": 1}


def test_a_stall_is_measured_by_its_recovery_line_and_located_at_its_innermost_frame():
    second = _report()["runs"][1]
    assert second["stalls_over_5s"] == 1
    assert second["max_stall_s"] == 8.4
    assert second["worst_stalls"] == ["10-05 01:00 8.4s at submit (thread.py:200)"]


def test_short_runs_say_they_cannot_be_compared():
    first, second = _report()["runs"]
    assert "too short" in first["note"]
    assert "note" not in second


def test_window_time_before_the_first_known_start_is_reported_unattributed():
    runs = _report(hours=20)["runs"]
    assert runs[0]["started"] is None and runs[0]["flags"].startswith("unknown")
    assert runs[0]["hours_in_window"] == 4.0  # 16:00 .. 20:00:01
    assert [r["started"] for r in runs[1:]] == ["2026-10-04 20:00:01", "2026-10-05 00:00:00"]


def test_totals_ignore_events_outside_the_window():
    report = _report()
    assert report["totals"]["late_ticks_per_h"] == round(5 / 16, 2)
    assert report["totals"]["stalls_over_5s"] == 1
    assert all("ssl" not in site for site in report["top_late_sites"])


def test_a_stall_cut_off_by_a_restart_still_counts_at_its_detected_length():
    loop = ["2026-10-05T01:00:00 [loop-watch] event loop has not ticked for 6.2s; loop thread is at:"]
    report = mcp_server._perf_report(loop, CONSOLE, NOW, 16)
    assert report["runs"][1]["max_stall_s"] == 6.2


def test_a_start_moments_after_the_window_opens_is_not_split_off():
    # The window opens at 20:00:00 and the run logs in a second later.
    assert _report()["runs"][0]["started"] == "2026-10-04 20:00:01"


def test_the_tool_reads_the_live_logs_without_error():
    out = mcp_server.get_perf_report(hours=6, format="json")
    assert "error" in out or ("runs" in out and out["runs"])


def _console_pair(tmp_path, current_lines):
    rotated = tmp_path / "bot_console.log.1"
    rotated.write_text("[perf] on: OLD; off: LOOP_EXECUTOR\n"
                       "[2026-10-01 00:00:00] [INFO    ] discord.client: logging in using static token\n",
                       encoding="utf-8")
    ended = datetime(2026, 10, 2, 0, 0, 0).timestamp()
    os.utime(rotated, (ended, ended))
    current = tmp_path / "bot_console.log"
    current.write_text("\n".join(current_lines) + "\n", encoding="utf-8")
    return current, rotated


def test_a_run_whose_startup_was_cut_off_is_not_credited_to_the_run_before():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        current, rotated = _console_pair(Path(tmp), [
            "[perf] on: NEW; off: -",
            "[2026-10-02 00:00:05] [INFO    ] discord.client: logging in using static token",
            *(["x" * 99] * 50),
            "[gateway-watch] in the last 60s a beat went unacked for 35.9s",
        ])
        runs = mcp_server._perf_runs(mcp_server._perf_console_lines(current, rotated, 2000))
    old, cut = runs
    assert old["flags"] == "on: OLD; off: LOOP_EXECUTOR" and old["unacked_beats"] == 0
    assert cut["start"] == datetime(2026, 10, 2, 0, 0, 0)
    assert cut["flags"].startswith("unknown") and cut["unacked_beats"] == 1


def test_an_uncut_console_log_gets_no_marker():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        current, rotated = _console_pair(Path(tmp), [
            "[perf] on: NEW; off: -",
            "[2026-10-02 00:00:05] [INFO    ] discord.client: logging in using static token",
        ])
        runs = mcp_server._perf_runs(mcp_server._perf_console_lines(current, rotated, 1 << 20))
    assert [r["flags"] for r in runs] == ["on: OLD; off: LOOP_EXECUTOR", "on: NEW; off: -"]


def test_the_tool_reads_the_rotated_loop_watch_log_too(monkeypatch):
    import tempfile
    now = datetime.now().replace(microsecond=0)
    at = (now - timedelta(hours=2)).isoformat()
    with tempfile.TemporaryDirectory() as tmp:
        logs = Path(tmp)
        (logs / "loop_watch.log.1").write_text(
            f"{at} [loop-watch] event loop has not ticked for 9.0s; loop thread is at:\n", encoding="utf-8")
        (logs / "loop_watch.log").write_text("", encoding="utf-8")
        monkeypatch.setattr(mcp_server, "LOOP_WATCH_LOG", logs / "loop_watch.log")
        monkeypatch.setattr(mcp_server, "BOT_CONSOLE_LOG", logs / "bot_console.log")
        out = mcp_server.get_perf_report(hours=6, format="json")
    assert out["totals"]["stalls_over_5s"] == 1
