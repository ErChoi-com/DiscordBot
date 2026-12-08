"""What the test-driven checks share: changed lines, test selection, line tracing.

The static families read code; `coverage` and `mutate` run the tests. Both
ask the same three questions first, answered here:

    changed_lines     which lines of a file the working tree changed since HEAD
    executable_lines  which lines of a file hold code at all
    run_traced        run pytest on some tests and return the lines they ran

Tracing is stdlib only: a pytest plugin (quality.linecov) on sys.monitoring,
which costs one callback per line the first time that line runs, then nothing.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import types
from dataclasses import dataclass
from pathlib import Path

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def norm(path: str | Path) -> str:
    """One spelling per file, so a traced filename and a target compare equal."""
    return os.path.normcase(os.path.abspath(str(path)))


def changed_lines(root: Path, path: Path) -> set[int] | None:
    """Lines of `path` added or changed since HEAD; None means the whole file.

    A file git does not know (new, untracked, or no repository at all) is all
    new, so None. Deleted lines leave nothing to check and are not reported.
    """
    rel = path.resolve().relative_to(root.resolve()).as_posix()
    try:
        known = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=root,
                               capture_output=True, text=True, encoding="utf-8")
        head = subprocess.run(["git", "rev-parse", "--verify", "-q", "HEAD"], cwd=root,
                              capture_output=True, text=True, encoding="utf-8")
        if known.returncode != 0 or head.returncode != 0:
            return None
        diff = subprocess.run(["git", "diff", "--unified=0", "--no-color", "HEAD", "--", rel],
                              cwd=root, capture_output=True, text=True, encoding="utf-8", check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    lines: set[int] = set()
    for match in _HUNK.finditer(diff.stdout):
        start, count = int(match.group(1)), int(match.group(2) or 1)
        lines.update(range(start, start + count))
    return lines


def executable_lines(source: str, filename: str = "<target>") -> set[int]:
    """Every line the compiler emitted code for, in all nested functions and classes."""
    found: set[int] = set()
    stack = [compile(source, filename, "exec")]
    while stack:
        code = stack.pop()
        if code.co_name == "__annotate__":
            # Python 3.14 compiles annotations into a function that runs only
            # when something asks for them; its lines are not behaviour.
            continue
        found.update(line for _, _, line in code.co_lines() if line is not None)
        stack.extend(c for c in code.co_consts if isinstance(c, types.CodeType))
    found.discard(0)
    return found


def public_names(source: str) -> set[str]:
    """Top-level functions and classes a test could call by name (private ones too, but not dunders)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    return {node.name for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and not node.name.startswith("__") and len(node.name) > 3}


def select_tests(root: Path, target: Path, tests_dir: str = "tests") -> list[Path]:
    """Test files that import the target module by name.

    When none does (the module is reached through another one, or loaded by
    path), fall back to test files that name one of its top-level functions
    or classes. Too wide is only slower; too narrow hides the tests that count.
    """
    stem = re.escape(target.stem)
    pattern = re.compile(rf"^\s*(?:from\s+[\w.]*\b{stem}\b[\w.]*\s+import|from\s+[\w.]+\s+import\s+[^#\n]*\b{stem}\b"
                         rf"|import\s+[\w.]*\b{stem}\b)", re.MULTILINE)
    texts: dict[Path, str] = {}
    for path in sorted((root / tests_dir).glob("test_*.py")):
        try:
            texts[path] = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    found = [path for path, text in texts.items() if pattern.search(text)]
    if found:
        return found
    try:
        names = public_names(target.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return []
    if not names:
        return []
    by_name = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in sorted(names)) + r")\b")
    return [path for path, text in texts.items() if by_name.search(text)]


@dataclass
class TestRun:
    passed: bool
    returncode: int
    seconds: float
    timed_out: bool
    output: str
    lines: dict[str, set[int]]


def run_traced(cwd: Path, tests: list[Path], trace: list[Path] | None = None,
               timeout: float | None = None, stop_first: bool = False) -> TestRun:
    """Run pytest in `cwd` on `tests`; with `trace`, also record the lines of those files that ran.

    PYTHONPATH is replaced, not extended, so a run in a scratch copy imports
    the copy's code and never the original's.
    """
    scripts = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="quality-trace-") as scratch:
        out = Path(scratch) / "lines.json"
        env = dict(os.environ, PYTHONPATH=str(scripts), PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-rN"]
        if stop_first:
            cmd.append("-x")
        if trace:
            cmd += ["-p", "quality.linecov"]
            env["QUALITY_LINECOV_FILES"] = os.pathsep.join(str(p) for p in trace)
            env["QUALITY_LINECOV_OUT"] = str(out)
        cmd += [str(t) for t in tests]
        started = time.monotonic()
        try:
            done = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=timeout)
            code, text, timed_out = done.returncode, done.stdout + done.stderr, False
        except subprocess.TimeoutExpired as exc:
            code, timed_out = -1, True
            text = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        seconds = time.monotonic() - started
        lines: dict[str, set[int]] = {}
        if trace and out.exists():
            lines = {path: set(found) for path, found in json.loads(out.read_text(encoding="utf-8")).items()}
    return TestRun(code == 0, code, seconds, timed_out, text, lines)
