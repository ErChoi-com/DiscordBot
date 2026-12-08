"""pytest plugin: record which lines of some files ran. Loaded by quality.testrun.

    QUALITY_LINECOV_FILES   the files to watch, os.pathsep-separated
    QUALITY_LINECOV_OUT     where to write {file: [lines]} as JSON at the end

Built on sys.monitoring (Python 3.12+). Each line location reports once and
is then switched off, so a traced run costs little more than an untraced one.
Tracing starts when the plugin is imported, so modules a conftest imports are
traced too.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from quality.testrun import norm


class _Tracer:
    def __init__(self, files: str) -> None:
        self.watch = {norm(p) for p in files.split(os.pathsep) if p}
        self.hits: dict[str, set[int]] = {}
        self.known: dict[str, str | None] = {}
        self.tool: int | None = None

    def on_line(self, code: Any, line: int) -> Any:
        name = code.co_filename
        if name not in self.known:
            self.known[name] = norm(name) if norm(name) in self.watch else None
        target = self.known[name]
        if target is not None:
            self.hits.setdefault(target, set()).add(line)
        return sys.monitoring.DISABLE

    def start(self) -> None:
        if not self.watch:
            return
        mon = sys.monitoring
        for tool in (mon.COVERAGE_ID, mon.OPTIMIZER_ID):
            try:
                mon.use_tool_id(tool, "quality-linecov")
            except ValueError:
                continue
            self.tool = tool
            mon.register_callback(tool, mon.events.LINE, self.on_line)
            mon.set_events(tool, mon.events.LINE)
            return
        raise RuntimeError("quality.linecov: no free sys.monitoring tool id (is another coverage tool running?)")

    def stop(self, out: str | None) -> None:
        if self.tool is not None:
            sys.monitoring.set_events(self.tool, 0)
            sys.monitoring.free_tool_id(self.tool)
            self.tool = None
        if out and self.watch:
            Path(out).write_text(json.dumps({k: sorted(v) for k, v in self.hits.items()}), encoding="utf-8")


_TRACER = _Tracer(os.environ.get("QUALITY_LINECOV_FILES", ""))
_TRACER.start()


def pytest_unconfigure(config: Any) -> None:
    _TRACER.stop(os.environ.get("QUALITY_LINECOV_OUT"))
