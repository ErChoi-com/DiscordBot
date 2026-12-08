"""After a .reset the bot's output has to land in a file, not a console window.

`.reset` starts `run.py --forcerun` with DETACHED_PROCESS, so run.py has no
console, and run.py started the bot with a bare Popen. A console program
started from a process with no console gets a brand-new visible console window,
and Popen with no stdio arguments does not pass the detached parent's
redirected handles on. So from 2026-09-22 to 2026-09-26 every line the bot
printed went into a window instead of any log -- including loop_watch's stack
for the stall that finally froze it, lost when the frozen process was killed.

These tests run the real chain: platform_support.spawn_detached (what .reset
calls) -> run.py's main() -> a stand-in bot, and read what actually happened.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

import run as run_module  # noqa: E402
from services import platform_support  # noqa: E402

# spawn_detached lets go of a child that is still running: outliving the
# caller is its whole job. Python warns about every such Popen, so only that
# warning is allowed here; every other leak is still an error (pytest.ini).
pytestmark = pytest.mark.filterwarnings(r"ignore:subprocess \d+ is still running:ResourceWarning")

# The real interpreter, not a venv's python.exe. That one is a launcher stub
# that re-spawns the real interpreter, and a stub with no console gives it a
# console of its own -- which the bot then shares, hiding the very bug these
# tests are for. The bot runs under a real interpreter; so does this chain.
# Everything in it (run.py, platform_support, the stand-ins) is stdlib-only.
INTERPRETER = getattr(sys, "_base_executable", None) or sys.executable

STAND_IN_BOT = textwrap.dedent(
    """
    import ctypes, os, sys
    print("BOT STDOUT LINE", flush=True)
    print("BOT STDERR LINE", file=sys.stderr, flush=True)
    if os.name == "nt":
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        visible = bool(hwnd) and bool(ctypes.windll.user32.IsWindowVisible(hwnd))
    else:
        visible = False
    with open(sys.argv[0] + ".window", "w") as fh:
        fh.write("visible" if visible else "hidden")
    """
)

# run.py's main(), pointed at the stand-in and at throwaway ownership files, so
# neither the live bot's lock nor its .last_start.txt is touched.
DRIVER = textwrap.dedent(
    """
    import os, sys
    from pathlib import Path
    tmp = Path(sys.argv[1])
    os.environ.pop("PYTHON_EXE", None)   # the stand-in runs under this interpreter
    sys.path.insert(0, {repo!r})
    import run
    run.APP = tmp / "bot.py"
    run.OWNERSHIP_FILES = (tmp / ".bot.lock", tmp / ".bot.pid")
    run.LAST_START_FILE = tmp / ".last_start.txt"
    sys.argv = ["run.py", "--forcerun", "--skip-ats-sync", *sys.argv[2:]]
    code = run.main()
    (tmp / "driver.done").write_text(str(code))
    """
)


def _reset_chain(tmp_path: Path, *run_args: str) -> None:
    (tmp_path / "bot.py").write_text(STAND_IN_BOT, encoding="utf-8")
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER.format(repo=str(REPO_ROOT)), encoding="utf-8")
    ok, detail = platform_support.spawn_detached(
        [INTERPRETER, str(driver), str(tmp_path), *run_args],
        cwd=tmp_path,
        log_path=tmp_path / ".restart.log",
        settle_seconds=0,
    )
    assert ok, detail
    deadline = time.monotonic() + 30
    while not (tmp_path / "driver.done").exists():
        assert time.monotonic() < deadline, (
            "run.py never finished; launcher log:\n"
            + (tmp_path / ".restart.log").read_text(encoding="utf-8", errors="replace")
        )
        time.sleep(0.1)
    assert (tmp_path / "driver.done").read_text() == "0"


def test_a_reset_bot_writes_to_the_log_passed_with_dash_dash_log(tmp_path):
    log = tmp_path / "logs" / "bot_console.log"
    _reset_chain(tmp_path, "--log", str(log))

    text = log.read_text(encoding="utf-8", errors="replace")
    assert "BOT STDOUT LINE" in text
    assert "BOT STDERR LINE" in text, "tracebacks go to stderr; they must not be lost either"
    launcher = (tmp_path / ".restart.log").read_text(encoding="utf-8", errors="replace")
    assert "[run] starting:" in launcher


def test_without_dash_dash_log_the_bot_inherits_the_launcher_log(tmp_path):
    """The old .reset call shape: its output belongs in .restart.log, which is
    exactly where it was not going."""
    _reset_chain(tmp_path)

    text = (tmp_path / ".restart.log").read_text(encoding="utf-8", errors="replace")
    assert "BOT STDOUT LINE" in text
    assert "BOT STDERR LINE" in text


@pytest.mark.skipif(os.name != "nt", reason="console windows are a Windows property")
def test_a_reset_bot_draws_no_console_window(tmp_path):
    """A visible console is also a way to freeze the bot: a QuickEdit selection
    in it blocks every write, the event loop's included."""
    _reset_chain(tmp_path, "--log", str(tmp_path / "bot.log"))

    assert (tmp_path / "bot.py.window").read_text() == "hidden"


def test_the_log_rotates_once_it_passes_the_limit(monkeypatch, tmp_path):
    log = tmp_path / "bot_console.log"
    log.write_bytes(b"old" * 20)
    monkeypatch.setattr(run_module, "LOG_ROTATE_BYTES", 32)

    handle = run_module._open_bot_log(log)
    try:
        handle.write(b"new\n")
    finally:
        handle.close()

    assert (tmp_path / "bot_console.log.1").read_bytes() == b"old" * 20
    assert log.read_bytes() == b"new\n"


def test_a_small_log_is_appended_to_not_rotated(tmp_path):
    log = tmp_path / "bot_console.log"
    log.write_bytes(b"earlier\n")

    handle = run_module._open_bot_log(log)
    try:
        handle.write(b"later\n")
    finally:
        handle.close()

    assert log.read_bytes() == b"earlier\nlater\n"
    assert not (tmp_path / "bot_console.log.1").exists()


SURVIVOR = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    time.sleep(2)
    Path(sys.argv[1]).write_text("outlived")
    """
)

DOOMED_PARENT = textwrap.dedent(
    """
    import os, subprocess, sys
    sys.path.insert(0, {src!r})
    from services import platform_support
    ok, _ = platform_support.spawn_detached(
        [sys.executable, sys.argv[1], sys.argv[2]], settle_seconds=0.3
    )
    # What forcerun does to the bot that ran .reset: taskkill /F, no clean exit.
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/PID", str(os.getpid())],
                       **platform_support.no_window_kwargs())
    os._exit(0 if ok else 1)
    """
)


def test_the_spawned_child_outlives_a_force_killed_parent(tmp_path):
    """The whole point of spawn_detached: the forcerun it starts kills the
    process that started it, and must keep running afterwards."""
    survivor = tmp_path / "survivor.py"
    survivor.write_text(SURVIVOR, encoding="utf-8")
    parent = tmp_path / "parent.py"
    parent.write_text(DOOMED_PARENT.format(src=str(REPO_ROOT / "src")), encoding="utf-8")
    marker = tmp_path / "survived.txt"

    subprocess.run([INTERPRETER, str(parent), str(survivor), str(marker)],
                   timeout=30, **platform_support.no_window_kwargs())

    deadline = time.monotonic() + 15
    while not marker.exists():
        assert time.monotonic() < deadline, "the child died with its parent"
        time.sleep(0.1)
    assert marker.read_text() == "outlived"