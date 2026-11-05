"""Encoding, line endings, invisible characters and implicit text encodings (QH)."""
from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from quality.astutil import dotted
from quality.rules import Finding
from quality.sources import MAX_TEXT_BYTES, index_line_endings, is_text, python_files, under

if TYPE_CHECKING:
    from quality.runner import RunContext

# Where an invisible character changes what code means rather than how prose reads.
_CODE_SUFFIXES = frozenset({
    ".py", ".pyi", ".js", ".cjs", ".mjs", ".ts", ".ps1", ".sh", ".bat", ".cmd", ".vbs",
    ".toml", ".yml", ".yaml", ".ini", ".cfg", ".json",
})
_BOM_ALLOWED = frozenset({".ps1"})
_BOM = b"\xef\xbb\xbf"
_BOM_CHAR = _BOM.decode("utf-8")
_REPLACEMENT_CHAR = chr(0xFFFD)

# Zero-width space, bidi marks/embeddings/overrides/isolates, word joiner and a
# stray BOM. Not U+200C/U+200D: emoji sequences and Persian or Arabic text need
# the zero-width (non-)joiner. Built from code points so this file holds none.
_INVISIBLE_CODEPOINTS = (0x200B, 0x200E, 0x200F, *range(0x202A, 0x202F), 0x2060, *range(0x2066, 0x206A), 0xFEFF)
_INVISIBLE = re.compile("[" + "".join(re.escape(chr(c)) for c in _INVISIBLE_CODEPOINTS) + "]")

_SUBPROCESS_TEXT_CALLS = frozenset({"run", "check_output", "Popen", "call", "check_call"})


def _mojibake_pattern() -> re.Pattern[str]:
    """What common non-ASCII text looks like after a UTF-8 -> cp1252 misread."""
    sources = "éèêëàâäáíîïóôöúûüùçñÉÈÀÇÑ’‘“”–—…•€©®°±×·«»" + chr(0xA0) + _BOM_CHAR
    found = {_REPLACEMENT_CHAR}
    for ch in sources:
        try:
            found.add(ch.encode("utf-8").decode("cp1252"))
        except UnicodeDecodeError:
            continue
    # Some curly quotes end in a byte cp1252 leaves undefined; match their shared lead.
    found.add("’".encode("utf-8")[:2].decode("cp1252"))
    return re.compile("|".join(re.escape(s) for s in sorted(found, key=len, reverse=True)))


_MOJIBAKE = _mojibake_pattern()


def run(ctx: RunContext) -> list[Finding]:
    return file_findings(ctx) + encoding_call_findings(ctx)


# ---------------------------------------------------------------------------
# Bytes on disk and in the index
# ---------------------------------------------------------------------------

def file_findings(ctx: RunContext, index_eol: dict[str, str] | None = None) -> list[Finding]:
    cfg = ctx.cfg
    wanted = [rel for rel in ctx.files if is_text(rel) and not under(rel, cfg.hygiene_exclude)]
    findings: list[Finding] = []
    for rel in wanted:
        try:
            raw = (cfg.root / rel).read_bytes()
        except OSError:
            continue
        if len(raw) <= MAX_TEXT_BYTES:
            findings.extend(bytes_findings(rel, raw))
    if index_eol is None:
        index_eol = index_line_endings(cfg.root, wanted)
    wanted_set = set(wanted)
    for rel, eol in sorted(index_eol.items()):
        if rel in wanted_set and eol in ("crlf", "mixed"):
            findings.append(Finding("QH004", rel, 1, f"stored with {eol} line endings; re-add it so git stores LF"))
    return findings


def bytes_findings(rel: str, raw: bytes) -> Iterator[Finding]:
    """QH001-QH003, QH005 and QH006 for one file's bytes."""
    suffix = Path(rel).suffix.lower()
    if raw.startswith(_BOM) and suffix not in _BOM_ALLOWED:
        yield Finding("QH002", rel, 1, "starts with a UTF-8 byte-order mark")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        line = raw[:exc.start].count(b"\n") + 1
        yield Finding("QH001", rel, line, f"not UTF-8 (byte 0x{raw[exc.start]:02x}); re-save it as UTF-8")
        return
    crlf = raw.count(b"\r\n")
    lone_lf = raw.count(b"\n") - crlf
    if crlf and lone_lf:
        yield Finding("QH003", rel, _first_minority_ending(text, crlf >= lone_lf), f"{crlf} CRLF and {lone_lf} LF endings")
    # Whole-text searches, then line numbers only for the hits: most files have none.
    if suffix in _CODE_SUFFIXES:
        hits = (m for m in _INVISIBLE.finditer(text) if m.start() or m.group() != _BOM_CHAR)
        yield from _one_per_line(rel, "QH005", text, hits, lambda m: f"U+{ord(m.group()):04X} in the text; write it as an escape")
    yield from _one_per_line(rel, "QH006", text, _MOJIBAKE.finditer(text), lambda m: f"{m.group()!r} looks like misdecoded UTF-8")


def _one_per_line(rel: str, rule: str, text: str, matches: Iterable[re.Match[str]],
                  message: Callable[[re.Match[str]], str]) -> Iterator[Finding]:
    seen: set[int] = set()
    for m in matches:
        lineno = text.count("\n", 0, m.start()) + 1
        if lineno not in seen:
            seen.add(lineno)
            yield Finding(rule, rel, lineno, message(m))


def _first_minority_ending(text: str, crlf_majority: bool) -> int:
    for lineno, line in enumerate(text.split("\n")[:-1], 1):
        if line.endswith("\r") != crlf_majority:
            return lineno
    return 1


# ---------------------------------------------------------------------------
# Text I/O that leaves the encoding to the platform (QH007)
# ---------------------------------------------------------------------------

def encoding_call_findings(ctx: RunContext) -> list[Finding]:
    # Tests are left out: their fixtures are ASCII and they do not ship.
    findings = []
    for rel in python_files(ctx.files, ctx.cfg.python_roots):
        if under(rel, ctx.cfg.test_roots):
            continue
        tree = ctx.sources.tree(rel)
        if tree is not None:
            findings.extend(Finding("QH007", rel, line, msg) for line, msg in implicit_encoding_calls(tree))
    return findings


def implicit_encoding_calls(tree: ast.AST) -> Iterator[tuple[int, str]]:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or any(k.arg is None for k in node.keywords):
            continue
        keywords = {k.arg: k.value for k in node.keywords}
        if "encoding" in keywords:
            continue
        func = node.func
        if _is_builtin_open(func):
            mode = node.args[1] if len(node.args) > 1 else keywords.get("mode")
            if mode is not None and not (isinstance(mode, ast.Constant) and isinstance(mode.value, str)):
                continue  # a mode computed at runtime may well be binary
            if (mode is not None and "b" in mode.value) or len(node.args) >= 4:
                continue
            yield node.lineno, "open() in text mode without encoding="
        elif isinstance(func, ast.Attribute) and func.attr == "read_text" and not node.args:
            yield node.lineno, "read_text() without encoding="
        elif isinstance(func, ast.Attribute) and func.attr == "write_text" and len(node.args) < 2:
            yield node.lineno, "write_text() without encoding="
        elif _is_subprocess_call(func) and _text_mode(keywords):
            yield node.lineno, f"subprocess.{func.attr}(text=True) without encoding="


def _is_builtin_open(func: ast.expr) -> bool:
    if isinstance(func, ast.Name):
        return func.id == "open"
    return isinstance(func, ast.Attribute) and func.attr == "open" and dotted(func.value) == "io"


def _is_subprocess_call(func: ast.expr) -> bool:
    return isinstance(func, ast.Attribute) and func.attr in _SUBPROCESS_TEXT_CALLS and dotted(func.value) == "subprocess"


def _text_mode(keywords: dict[str | None, ast.expr]) -> bool:
    for key in ("text", "universal_newlines"):
        value = keywords.get(key)
        if value is not None and not (isinstance(value, ast.Constant) and not value.value):
            return True
    return False
