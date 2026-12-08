"""Lint a resume an outside agent tailored itself (the Muse app, through the
apply queue's lint route): compile it here and report what would make it a
worse page than the bot's own builds.

The agent writes the LaTeX; this holds it to what the bot's pipeline holds its
own output to, so it can fix and resubmit until clean:

- it compiles (the bot's compile, with its repairs), on one page;
- the page is filled to this template's measured text-area bottom
  (page_fit.fill_targets), not left a third empty;
- an ATS can read it (ats_check.audit_pdf_ats: no Type 3 bitmap text, the
  email survives extraction);
- no two bullets say the same thing.

Figures are not checked against the facts: the owner allows estimated ones.

Only problems are reported: a clean report means upload it.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .ats_check import audit_pdf_ats
from .page_fit import fill_targets, measure_page_fill

#: Word overlap at which two bullets read as one claim made twice.
DUPLICATE_OVERLAP = 0.6

_ITEM = re.compile(r"^\s*\\item\s+(.+?)\s*$", re.M)
_COMMAND = re.compile(r"\\[a-zA-Z]+\*?")
_WORD = re.compile(r"[a-z0-9+#.]+")


@dataclass
class LintReport:
    ok: bool = False
    problems: list[str] = field(default_factory=list)
    pages: int | None = None
    fill: float | None = None
    fill_target: float | None = None
    pdf: bytes | None = None

    def as_json(self) -> dict[str, Any]:
        return {"ok": self.ok, "problems": self.problems, "pages": self.pages,
                "fill": None if self.fill is None else round(self.fill, 3),
                "fill_target": None if self.fill_target is None else round(self.fill_target, 3)}


def _visible(latex: str) -> str:
    """A bullet's words as printed: commands dropped, braces and escapes gone."""
    text = latex.replace("\\%", "%").replace("\\&", "&").replace("\\_", "_").replace("\\$", "$")
    return " ".join(_COMMAND.sub(" ", text).replace("{", " ").replace("}", " ").split())


def bullets(latex: str) -> list[str]:
    """Every \\item's source line (comments dropped)."""
    body = "\n".join(line for line in latex.splitlines() if not line.lstrip().startswith("%"))
    return [m.group(1) for m in _ITEM.finditer(body)]


def duplicate_bullets(latex: str) -> list[tuple[str, str]]:
    """Pairs of bullets whose words overlap past DUPLICATE_OVERLAP."""
    items = [(b, set(_WORD.findall(_visible(b).lower()))) for b in bullets(latex)]
    pairs = []
    for i, (a, wa) in enumerate(items):
        for b, wb in items[i + 1:]:
            if wa and wb and len(wa & wb) / len(wa | wb) >= DUPLICATE_OVERLAP:
                pairs.append((a, b))
    return pairs


def _short(bullet: str, width: int = 70) -> str:
    text = _visible(bullet)
    return text if len(text) <= width else text[:width].rsplit(" ", 1)[0] + "..."


def lint_resume(latex: str, compile_fn: Callable[[str], Any]) -> LintReport:
    """Compile `latex` with `compile_fn` (the bot's compile for this profile)
    and report its problems. Blocking."""
    report = LintReport()
    for a, b in duplicate_bullets(latex):
        report.problems.append(f"two bullets say the same thing: '{_short(a)}' / '{_short(b)}'")

    compiled = compile_fn(latex)
    if getattr(compiled, "status", None) != "ok" or not getattr(compiled, "pdf_bytes", None):
        excerpt = str(getattr(compiled, "log_excerpt", "") or "").strip()[-600:]
        report.problems.append(f"does not compile: {getattr(compiled, 'message', '')} {excerpt}".strip())
        return report
    report.pdf = compiled.pdf_bytes
    audit = audit_pdf_ats(compiled.pdf_bytes)
    report.pages = audit.page_count or getattr(compiled, "page_count", None)
    if report.pages and report.pages > 1:
        report.problems.append(f"runs to {report.pages} pages: cut it to one (shorten or drop the weakest bullets)")
    if audit.status in ("unreadable", "degraded"):
        report.problems.append("an ATS cannot read it: " + "; ".join(audit.findings + audit.degradations))
    report.fill = measure_page_fill(compiled.pdf_bytes)
    if report.pages == 1 and report.fill is not None:
        underfill, _spread = fill_targets(latex, compiled, compile_fn)
        report.fill_target = underfill
        if report.fill < underfill:
            report.problems.append(
                f"page underfilled: text ends {report.fill:.0%} of the way down, fill it to at least "
                f"{underfill:.0%} (add a bullet or detail the facts support)")
    report.ok = not report.problems
    return report
