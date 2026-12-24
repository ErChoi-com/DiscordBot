"""The last few ATS scrape cycle times, kept on disk.

The ATS loop runs four cycles a UTC day, six hours apart, and counted them in
a local variable. A restart -- `.reset`, a crash, a deploy -- started that
count at zero, so a bot restarted twice ran up to twelve cycles that day, each
one a full pass over every platform, and ran the first of them immediately
whatever the spacing said.

The file holds the most recent KEEP cycle completion times, oldest first. Recording a new one appends it and drops whatever falls beyond KEEP, so
it never grows. KEEP equals the daily limit, which is all the loop needs: the
count for today and the time of the last run.

Every failure is soft. An unreadable file reads as "no runs", which is exactly
the behaviour before this file existed, and a failed write costs the next
restart its memory of this run, never the run itself.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

KEEP = 4


def _parse(text: str) -> list[float]:
    try:
        runs = [datetime.fromisoformat(str(stamp)).timestamp() for stamp in json.loads(text).get("runs", [])]
    except Exception:
        return []
    return sorted(runs)[-KEEP:]


def load(path: Path) -> list[float]:
    """Recorded run times as UTC epoch seconds, oldest first; [] if none."""
    try:
        return _parse(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return []


def record(path: Path, ts: float) -> list[float]:
    """Append *ts*, keep the newest KEEP, write atomically; return the new list."""
    path = Path(path)
    try:
        known = _parse(path.read_text(encoding="utf-8", errors="replace")) if path.exists() else []
    except OSError as exc:  # unreadable is not empty: saving now would drop the runs in it
        print(f"[ats-scrape] could not read {path.name}, so this run is not recorded ({exc})")
        return [ts]
    runs = sorted([*known, ts])[-KEEP:]
    payload = {"runs": [datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")
                        for t in runs]}
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    except Exception as exc:
        print(f"[ats-scrape] could not record the run time in {path.name} ({exc})")
    return runs


def count_on_day(runs: list[float], day: str) -> int:
    """How many of *runs* fall on the UTC date *day* ('YYYY-MM-DD')."""
    return sum(1 for t in runs
               if datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d") == day)
