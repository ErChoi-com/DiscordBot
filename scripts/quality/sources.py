"""Which files the run sees, and each one read and parsed at most once."""
from __future__ import annotations

import ast
import os
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path

MAX_TEXT_BYTES = 2_000_000

_TEXT_SUFFIXES = frozenset({
    ".py", ".pyi", ".md", ".txt", ".rst", ".toml", ".yml", ".yaml", ".json", ".ini", ".cfg",
    ".js", ".cjs", ".mjs", ".ts", ".html", ".css", ".tex", ".cls", ".sty", ".sh", ".ps1",
    ".bat", ".cmd", ".vbs", ".sql", ".csv",
})
_TEXT_NAMES = frozenset({"Dockerfile", "Makefile", ".gitignore", ".gitattributes", ".editorconfig", ".dockerignore"})


def under(path: str, roots: Iterable[str]) -> bool:
    """Whether a posix path is one of the roots or inside one."""
    return any(path == r or path.startswith(r.rstrip("/") + "/") for r in roots if r)


def no_window() -> int:
    # The MCP server has no console; without this each subprocess on Windows
    # opens a terminal window for as long as it runs.
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def git(root: Path, *args: str) -> bytes | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, timeout=60, check=True, creationflags=no_window(),
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def list_files(root: Path) -> list[str]:
    """Tracked and untracked-but-not-ignored files, as posix paths from the root."""
    out = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    if out is None:
        return _walk_files(root)
    names = {n for n in out.decode("utf-8", "surrogateescape").split("\0") if n}
    return sorted(n for n in names if (root / n).is_file())


def _walk_files(root: Path) -> list[str]:
    out = []
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "node_modules"))
        out.extend((Path(dirpath) / name).relative_to(root).as_posix() for name in files)
    return sorted(out)


def index_line_endings(root: Path, paths: Iterable[str]) -> dict[str, str]:
    """git's view of how each of these tracked files is stored: 'lf', 'crlf', 'mixed', 'none' or '-text'.

    The paths are named explicitly because finding a file's stored endings
    reads its blob; across a whole checkout with large data archives that
    alone takes seconds. They go in chunks to stay under the Windows
    command-line limit (ls-files has no --pathspec-from-file).
    """
    out: dict[str, str] = {}
    for chunk in _chunks(list(paths), max_chars=ARG_BUDGET):
        raw = git(root, "--literal-pathspecs", "ls-files", "-z", "--format=%(eolinfo:index)%x09%(path)", "--", *chunk)
        for entry in (raw or b"").decode("utf-8", "surrogateescape").split("\0"):
            eol, sep, path = entry.partition("\t")
            if sep:
                out[path] = eol
    return out


# Windows caps a command line at 32767 characters; leave room for the rest of it.
ARG_BUDGET = 24_000


def _chunks(items: list[str], max_chars: int) -> Iterator[list[str]]:
    chunk: list[str] = []
    size = 0
    for item in items:
        if chunk and size + len(item) + 1 > max_chars:
            yield chunk
            chunk, size = [], 0
        chunk.append(item)
        size += len(item) + 1
    if chunk:
        yield chunk


def is_text(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return name in _TEXT_NAMES or Path(name).suffix.lower() in _TEXT_SUFFIXES


def python_files(files: Iterable[str], roots: Iterable[str]) -> Iterator[str]:
    roots = tuple(roots)
    return (f for f in files if f.endswith(".py") and under(f, roots))


class SourceCache:
    """Text and AST per file, shared by every check in one run."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._text: dict[str, str | None] = {}
        self._tree: dict[str, ast.Module | None] = {}

    def text(self, rel: str) -> str | None:
        if rel not in self._text:
            try:
                raw = (self.root / rel).read_bytes()
                self._text[rel] = raw.decode("utf-8-sig") if len(raw) <= MAX_TEXT_BYTES else None
            except (OSError, UnicodeDecodeError):
                self._text[rel] = None
        return self._text[rel]

    def tree(self, rel: str) -> ast.Module | None:
        if rel not in self._tree:
            text = self.text(rel)
            try:
                self._tree[rel] = ast.parse(text, filename=rel) if text is not None else None
            except (SyntaxError, ValueError):
                # ruff reports the syntax error itself.
                self._tree[rel] = None
        return self._tree[rel]

    def line(self, rel: str, lineno: int) -> str:
        text = self.text(rel)
        if text is None:
            return ""
        lines = text.splitlines()
        return lines[lineno - 1] if 0 < lineno <= len(lines) else ""
