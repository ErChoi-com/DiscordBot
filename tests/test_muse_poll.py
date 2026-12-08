"""The poll hook in .muse/poll.md, run for real: the bash script is cut out of
the brief and run under bash with only its outside world stubbed (curl serves
a jobs.json from disk or fails; wake/silent write to a log).

Two templates, filled in with the hook:

- stateful: any history of queue changes, outages, polls and dry-run polls
  gives the reports a plain model of the brief's promises gives. The model:
  a posting is reported the first time a poll sees it and never again; the
  first poll only records; an outage is reported once, recovery not at all;
  a dry run reports but changes nothing.
- idempotent_in_place: polling again leaves the saved state polling once
  left (the report is news once, so it is not compared).
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import sys
from itertools import count
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import properties as P  # noqa: E402

BRIEF = Path(__file__).resolve().parents[1] / ".muse" / "poll.md"
POOL = [f"j{i}" for i in range(8)]


def _bash() -> str | None:
    if os.name != "nt":
        return shutil.which("bash")
    # System32/WindowsApps bash is WSL, which sees neither these paths nor this Python.
    git = shutil.which("git")
    candidates = [Path(git).parents[1] / "bin" / "bash.exe"] if git else []
    candidates.append(Path(r"C:\Program Files\Git\bin\bash.exe"))
    return next((str(c) for c in candidates if c.exists()), None)


BASH = _bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="needs Git Bash (or any bash on POSIX)")


def _posix(path: Path | str) -> str:
    return str(path).replace("\\", "/")


def _script() -> str:
    match = re.search(r"## ~/hooks/scripts/job-queue-poll\.sh\s*```bash\n(.*?)```", BRIEF.read_text(encoding="utf-8"),
                      re.DOTALL)
    assert match, "poll.md no longer has the script block"
    return match.group(1)


def _write_lf(path: Path, text: str) -> None:
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


class Poller:
    """A home directory with the hook installed and a queue it can be pointed at."""

    def __init__(self, home: Path):
        self.home = home
        home.mkdir(parents=True, exist_ok=True)
        self.bin = home / "bin"
        self.bin.mkdir()
        self.state = home / "hooks" / "state" / "job-queue-poll"
        self.state.mkdir(parents=True)
        (self.state / "queue_url").write_text("https://queue.invalid/q\n", encoding="utf-8")
        self.hidden = home / "workspace" / "goals" / "job-applications" / "hidden_files"
        self.hidden.mkdir(parents=True)
        self.jobs = home / "served_jobs.json"
        self.log = home / "events.log"
        _write_lf(home / "poll.sh", _script())
        _write_lf(home / "runtime.sh",
                  'wake()   { printf "wake\\t%s\\t%s\\n" "$1" "$2" >> "$EVENT_LOG"; }\n'
                  'silent() { printf "silent\\t%s\\t%s\\n" "$1" "$2" >> "$EVENT_LOG"; }\n')
        _write_lf(self.bin / "curl",
                  '#!/usr/bin/env bash\n'
                  '[ -f "$FAKE_JOBS" ] || exit 22\n'
                  'while [ $# -gt 0 ]; do if [ "$1" = "-o" ]; then cp "$FAKE_JOBS" "$2"; fi; shift; done\n')
        _write_lf(self.bin / "python3", f'#!/usr/bin/env bash\nexec "{_posix(sys.executable)}" "$@"\n')
        self.serve([])

    def serve(self, ids: list[str] | None) -> None:
        """Put these postings on the queue; None takes the queue down."""
        if ids is None:
            self.jobs.unlink(missing_ok=True)
            return
        self.jobs.write_text(json.dumps([
            {"id": i, "title": f"Role {i}", "company": f"Co {i}", "location": "Toronto", "updated": "x", "page": "y"}
            for i in ids]), encoding="utf-8")

    def poll(self, dry_run: bool = False) -> tuple[str, str, list[str]]:
        """Run the hook once; returns (wake|silent, reason, ids reported)."""
        self.log.write_text("", encoding="utf-8")
        env = dict(os.environ, HOME=_posix(self.home), HATCH_HOOK_RUNTIME=_posix(self.home / "runtime.sh"),
                   EVENT_LOG=_posix(self.log), FAKE_JOBS=_posix(self.jobs),
                   HATCH_HOOK_DRY_RUN="1" if dry_run else "0", STUB_BIN=_posix(self.bin))
        # Git's bash.exe puts /mingw64/bin (with the real curl) first, so the
        # stubs go in front from inside bash, not through the inherited PATH.
        done = subprocess.run([BASH, "-c", 'PATH="$(cd "$STUB_BIN" && pwd):$PATH" exec bash "$1"', "poll",
                               _posix(self.home / "poll.sh")], env=env, capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stdout + done.stderr
        events = [line.split("\t") for line in self.log.read_text(encoding="utf-8").splitlines() if line]
        assert len(events) == 1, f"expected one wake or silent, got {events}"
        kind, reason, payload = events[0]
        ids = [j["id"] for j in json.loads(payload).get("new_jobs", [])] if kind == "wake" and payload else []
        return kind, reason, ids

    def saved_state(self) -> dict[str, bytes]:
        """Everything the hook keeps between polls."""
        return {_posix(p.relative_to(self.home)): p.read_bytes()
                for folder in (self.state, self.hidden) for p in sorted(folder.rglob("*")) if p.is_file()}


# ── the model: what the brief promises, written the obvious way ──────────────

def _new_model() -> dict[str, Any]:
    return {"queue": [], "seen": None, "down": False}   # seen None: no poll has recorded a baseline


def _model_poll(model: dict[str, Any], dry_run: bool = False) -> tuple[str, str, list[str]]:
    m = copy.deepcopy(model) if dry_run else model      # a dry run reports, then forgets
    if m["queue"] is None:
        if m["down"]:
            return "silent", "endpoint still down, already reported", []
        m["down"] = True
        return "wake", "endpoint_down", []
    m["down"] = False
    if m["seen"] is None:
        m["seen"] = set(m["queue"])
        return "silent", "no new postings", []
    new = [i for i in m["queue"] if i not in m["seen"]]
    m["seen"] |= set(m["queue"])
    return ("wake", "new_postings", new) if new else ("silent", "no new postings", [])


def _serve_model(model: dict[str, Any], ids: list[str] | None) -> None:
    model["queue"] = ids


STEPS = [
    P.Step("serve", lambda rng: (rng.sample(POOL, rng.randint(0, 5)),), Poller.serve, _serve_model),
    P.Step("go_down", lambda rng: (None,), Poller.serve, _serve_model),
    P.Step("poll", lambda rng: (), Poller.poll, _model_poll),
    P.Step("poll", lambda rng: (), Poller.poll, _model_poll),
    P.Step("dry_poll", lambda rng: (True,), Poller.poll, _model_poll),
]


def test_any_history_of_polls_reports_what_the_brief_promises(tmp_path: Path):
    homes = count()
    P.stateful(lambda: Poller(tmp_path / f"h{next(homes)}"), _new_model, STEPS, length=(6, 14), seeds=range(16))


def test_polling_twice_leaves_the_state_polling_once_leaves(tmp_path: Path):
    homes = count()

    def hooks(rng):
        """A hook some real history brought to its present state, and the queue it sees next."""
        poller = Poller(tmp_path / f"h{next(homes)}")
        for _ in range(rng.randint(0, 3)):
            poller.serve(rng.choice([None, rng.sample(POOL, rng.randint(0, 5))]))
            poller.poll()
        poller.serve(rng.choice([None, rng.sample(POOL, rng.randint(0, 5))]))
        return poller

    # The report is news once and silent after, so only the saved state must settle.
    P.idempotent_in_place(Poller.poll, hooks, observe=Poller.saved_state, same_result=False, seeds=range(8))
