"""Page fit for structured builds: measure how full the last page is, shed
bullets until the page budget holds, grow back into a short page, and
spread leftover space without changing content.

Everything here is deterministic and drives the compiler through a
caller-supplied `compiler`; it never calls a model. Moved out of
listing.py, which re-exports these names.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable


#: Bullet counts a deterministic refit sheds, in order, before giving up. One
#: at a time to 4, then coarser: a page 30% onto page two needed 6 (2026-09-15).
SHED_STEPS = (1, 2, 3, 4, 6, 8)
#: A last page filled below this fraction gets bullets back (see
#: fit_structured_to_pages). A full page with 0.5in margins measures ~0.95;
#: at 0.85, pages at 0.88-0.90 shipped four blank lines over the margin
#: (3 of 9 live builds, 2026-09-28).
UNDERFILL_FRACTION = 0.92
#: Text reaching further down than this does not fit, whatever the page count
#: says. Templates end sections on \vspace{-24pt}, which lets TeX pack a line
#: past the text area; with a 0.25in bottom margin it printed on the paper's
#: edge as a "1 page" build (2026-09-28). 1 - 12pt/792pt: about the band a
#: printer cannot reach.
MAX_PAGE_FILL = 0.985
#: Growth steps tried largest first; each costs one compile (~5s).
GROW_STEPS = (4, 2, 1)
#: A page still under UNDERFILL_FRACTION once no bullet can be added has its
#: spare room spread over line spacing and section gaps, within these bounds.
#: 63 replayed ephlex builds (17 bullets in the whole profile, 15 renderable)
#: stopped at 71-84% full, as did strong-mode pages of short bullets at the
#: 16-bullet ceiling (2026-09-27).
SPREAD_LINESPREADS = (1.1, 1.05, 1.025)
SPREAD_MAX_SECTION_GAP_PT = 12.0
#: Shares of the spare room tried as section gaps, largest first.
SPREAD_GAP_SHARES = (1.0, 0.5, 0.25)
SPREAD_TARGET_FILL = 0.93
#: Where a template's text area ends (layout.text_area_bottom) is what a full
#: page measures: 0.954 with a 0.5in bottom margin, 0.977 with 0.25in. The
#: fixed fractions above are the fallback when no probe can answer; against
#: them a 0.25in-margin page stopped 2.5 lines short and an ephlex page 1.5,
#: and both counted as full (13 of 30 trial builds at 93-94%, 2026-10-14).
#: A page more than FULL_SLACK_PT above that line is grown, then spread to
#: within SPREAD_SLACK_PT of it.
FULL_SLACK_PT = 9.0
SPREAD_SLACK_PT = 2.0
_LIVE_SECTION_LINE = re.compile(r"^[ \t]*\\section\*?\{", re.MULTILINE)


def _report_pdf_read_failure(where: str, exc: BaseException) -> None:
    """Say why a PDF could not be read. Page fit treats an unreadable page as
    full, so a failure here ships the page unfilled; swallowing it silently
    hid exactly that in the live bot (2026-11-05)."""
    print(f"[resume] page fill: {where} failed: {type(exc).__name__}: {exc}")


def _last_page(pdf_bytes: bytes | None):
    if not pdf_bytes:
        return None
    try:
        import io

        from pypdf import PdfReader

        return PdfReader(io.BytesIO(pdf_bytes)).pages[-1]
    except Exception as exc:
        _report_pdf_read_failure("reading the PDF", exc)
        return None


def measure_page_fill(pdf_bytes: bytes | None) -> float | None:
    """How far down the last page the lowest text reaches, 0..1 (None if unknown)."""
    page = _last_page(pdf_bytes)
    if page is None:
        return None
    try:
        height = float(page.mediabox.height)
        lows: list[float] = []

        def visit(text, cm, tm, _font, _size):
            y = tm[5] * cm[3] + cm[5]
            # y <= 0 is text pypdf could not place (math-mode "$|$" header
            # separators come back at the origin), not text at the paper's
            # edge; counting it read one template as 100% full on every build.
            if text.strip() and y > 0:
                lows.append(y)

        page.extract_text(visitor_text=visit)
        return (1.0 - min(lows) / height) if lows and height else None
    except Exception as exc:
        _report_pdf_read_failure("measuring the page", exc)
        return None


def _fits_pages(
    result: Any, limit: int, page_fill: Callable[[bytes | None], float | None]
) -> bool:
    """Compiled, within the page budget, and no text past MAX_PAGE_FILL."""
    pages = getattr(result, "page_count", None) or 0
    if getattr(result, "status", None) != "ok" or not 0 < pages <= limit:
        return False
    fill = page_fill(getattr(result, "pdf_bytes", None))
    return fill is None or fill <= MAX_PAGE_FILL


def fill_targets(latex_document: str, compile_result: Any, compiler: Callable[[str], Any]) -> tuple[float, float]:
    """(underfilled below, spread up to) as page fill fractions for this
    document's template. Probed only for a compile that returned a PDF: a
    compiler without one cannot report the text area either."""
    if getattr(compile_result, "pdf_bytes", None):
        from . import layout

        try:
            area = layout.text_area_bottom(latex_document, compiler)
        except Exception as exc:  # the probe refines the targets; the fixed ones still work
            print(f"[resume] text area probe failed: {type(exc).__name__}: {exc}")
            area = None
        if area is not None and 0.5 < area[0] <= MAX_PAGE_FILL:
            bottom, paper_pt = area
            return bottom - FULL_SLACK_PT / paper_pt, bottom - SPREAD_SLACK_PT / paper_pt
    return UNDERFILL_FRACTION, SPREAD_TARGET_FILL


def spread_to_fill(
    latex_document: str,
    compile_result: Any,
    max_pages: int,
    compiler: Callable[[str], Any],
    page_fill: Callable[[bytes | None], float | None] = measure_page_fill,
    targets: tuple[float, float] | None = None,
) -> tuple[str, Any]:
    """Spread an underfilled page's spare room over its layout, no content added.

    Tries the largest SPREAD_LINESPREADS step that still fits the page budget,
    then widens the gap before each section after the first by up to
    SPREAD_MAX_SECTION_GAP_PT, aiming at the template's spread target
    (fill_targets). Every step is compiled and kept only if it still fits and
    fills more, so the result is never worse than the input.
    """
    limit = max(1, int(max_pages))
    fill = page_fill(getattr(compile_result, "pdf_bytes", None))
    begin = latex_document.find("\\begin{document}")
    if fill is None or begin < 0:
        return latex_document, compile_result
    underfill, target = targets or fill_targets(latex_document, compile_result, compiler)
    if fill >= underfill:
        return latex_document, compile_result
    begin += len("\\begin{document}")
    head, body = latex_document[:begin], latex_document[begin:]

    def attempt(candidate: str):
        result = compiler(candidate)
        if not _fits_pages(result, limit, page_fill):
            return None
        new_fill = page_fill(getattr(result, "pdf_bytes", None))
        return (result, new_fill) if new_fill is not None else None

    best_doc, best_result, best_fill = latex_document, compile_result, fill
    for spread in SPREAD_LINESPREADS:
        candidate = f"{head}\n\\linespread{{{spread}}}\\selectfont{body}"
        outcome = attempt(candidate)
        if outcome and outcome[1] > best_fill:
            best_doc, (best_result, best_fill) = candidate, outcome
            break

    page = _last_page(getattr(best_result, "pdf_bytes", None))
    sections = list(_LIVE_SECTION_LINE.finditer(best_doc, pos=best_doc.find("\\begin{document}")))[1:]
    if page is not None and sections and best_fill < target:
        spare_pt = (target - best_fill) * float(page.mediabox.height)
        # Halved on overflow: 7.7pt over three headings with 9.7pt to spare
        # still broke the page (the last line's depth and the heading glue
        # count too), and giving up there left three ephlex builds 1.5 lines
        # short (2026-10-14).
        for share in SPREAD_GAP_SHARES:
            gap = min(SPREAD_MAX_SECTION_GAP_PT, share * spare_pt / len(sections))
            candidate = best_doc
            for match in reversed(sections):
                candidate = f"{candidate[:match.start()]}\\vspace{{{gap:.1f}pt}}\n{candidate[match.start():]}"
            outcome = attempt(candidate)
            if outcome and outcome[1] > best_fill:
                best_doc, (best_result, best_fill) = candidate, outcome
                break
    return best_doc, best_result


#: Layout-model fit (see _fit_by_layout): bullets tried either side of the
#: rendered count, and compiles spent confirming a prediction before the
#: compile-and-measure loop takes over.
LAYOUT_FIT_RANGE = 8
LAYOUT_FIT_COMPILES = 3


def _fit_by_layout(
    latex_document: str,
    compile_result: Any,
    refit: Callable[[int], tuple[str, int]],
    compiler: Callable[[str], Any],
    page_fill: Callable[[bytes | None], float | None],
    targets: tuple[float, float] | None = None,
) -> tuple[str, Any, int] | None:
    """One page by prediction instead of trial compiles.

    Renders every bullet count within LAYOUT_FIT_RANGE, has the layout model
    (one probe compile, font-exact line breaking) predict which fit on the
    page, with and without autofit, and compiles the fullest to confirm. None
    when the model cannot measure this template or no prediction held up.
    """
    from . import layout

    options: dict[str, int] = {latex_document: 0}
    for n in range(-LAYOUT_FIT_RANGE, LAYOUT_FIT_RANGE + 1):
        if n:
            doc, removed = refit(n)
            options.setdefault(doc, removed)
    metrics = layout.measure_layout(list(options), compiler)
    if metrics is None or not metrics.anchors:
        return None
    ranked: list[tuple[int, bool, str]] = []
    for doc, removed in options.items():
        fitted = layout.autofit(doc, metrics)[0]
        for variant in (doc, fitted) if fitted != doc else (doc,):
            over = metrics.overflow(variant)
            if over is not None and over <= 0:
                ranked.append((removed, variant is fitted, variant))
                break  # autofit only when the plain page does not fit
    ranked.sort(key=lambda item: (item[0], item[1]))  # most bullets, then plain
    for removed, _autofit, doc in ranked[:LAYOUT_FIT_COMPILES]:
        result = compile_result if doc == latex_document else compiler(doc)
        if _fits_pages(result, 1, page_fill):
            doc, result = spread_to_fill(doc, result, 1, compiler, page_fill, targets)
            return doc, result, removed
    return None


def fit_structured_to_pages(
    latex_document: str,
    compile_result: Any,
    max_pages: int,
    refit: Callable[[int], tuple[str, int]] | None,
    compiler: Callable[[str], Any],
    page_fill: Callable[[bytes | None], float | None] = measure_page_fill,
) -> tuple[str, Any, int]:
    """_fit_structured_to_pages, with one log line saying what it did. A fit
    that returned untouched used to leave no trace: pages shipped at 83% full
    with nothing in the log to say the fill never ran (2026-11-05)."""
    started = time.monotonic()
    before = page_fill(getattr(compile_result, "pdf_bytes", None))
    doc, result, removed = _fit_structured_to_pages(
        latex_document, compile_result, max_pages, refit, compiler, page_fill
    )
    if refit is None:
        skipped = "no refit"
    elif getattr(compile_result, "status", None) != "ok":
        skipped = "compile not ok"
    elif not getattr(compile_result, "page_count", None):
        skipped = "no page count"
    else:
        skipped = ""
    after = page_fill(getattr(result, "pdf_bytes", None)) if result is not compile_result else before
    print(
        f"[resume] page fit: fill {_fmt_fill(before)} -> {_fmt_fill(after)}, "
        f"pages {getattr(result, 'page_count', None)}, bullets {-removed:+d}, "
        f"{time.monotonic() - started:.1f}s" + (f" (skipped: {skipped})" if skipped else "")
    )
    return doc, result, removed


def _fmt_fill(fill: float | None) -> str:
    return "?" if fill is None else f"{fill:.3f}"


def _fit_structured_to_pages(
    latex_document: str,
    compile_result: Any,
    max_pages: int,
    refit: Callable[[int], tuple[str, int]] | None,
    compiler: Callable[[str], Any],
    page_fill: Callable[[bytes | None], float | None] = measure_page_fill,
) -> tuple[str, Any, int]:
    """Fit a structured build to its page budget by re-rendering, no LLM.

    Overflow (too many pages, or text past MAX_PAGE_FILL): shed bullets by the
    renderer's depth-first rules until it fits.
    Underfilled (below fill_targets: short of the template's text area bottom,
    or UNDERFILL_FRACTION where it cannot be probed): add bullets back, largest step that fits,
    then spread_to_fill whatever room no bullet could take.
    Capacity is template-specific, so the compile is the measurement. Returns
    (document, compile_result, bullets_removed); negative means bullets added.
    """
    pages = getattr(compile_result, "page_count", None)
    limit = max(1, int(max_pages))
    if refit is None or getattr(compile_result, "status", None) != "ok" or not pages:
        return latex_document, compile_result, 0
    targets = fill_targets(latex_document, compile_result, compiler)
    underfill = targets[0]
    already_full = _fits_pages(compile_result, limit, page_fill) and (
        (page_fill(getattr(compile_result, "pdf_bytes", None)) or 1.0) >= underfill
    )
    # The model reads its probe back from the PDF; a compiler that returns no
    # PDF bytes cannot answer one.
    if limit == 1 and not already_full and getattr(compile_result, "pdf_bytes", None):
        try:
            fitted = _fit_by_layout(latex_document, compile_result, refit, compiler, page_fill, targets)
        except Exception as exc:  # the model is an optimisation; the loop below is the fallback
            print(f"[resume] layout fit failed, using compile loop: {type(exc).__name__}: {exc}")
            fitted = None
        if fitted is not None:
            return fitted
    tried: set[str] = set()
    if _fits_pages(compile_result, limit, page_fill):
        fill = page_fill(getattr(compile_result, "pdf_bytes", None))
        if fill is None or fill >= underfill:
            return latex_document, compile_result, 0
        # Greedy: keep the largest step that still fits, then re-measure. One
        # step and done left a fifth of a page blank (2026-09-15).
        best, added = (latex_document, compile_result, 0), 0
        for more in GROW_STEPS:
            while True:
                candidate, removed = refit(-(added + more))
                if removed >= -added or candidate in tried:
                    break  # nothing left to add at this step
                tried.add(candidate)
                result = compiler(candidate)
                if not _fits_pages(result, limit, page_fill):
                    break
                best, added = (candidate, result, removed), -removed
                fill = page_fill(getattr(result, "pdf_bytes", None))
                if fill is None or fill >= underfill:
                    return best
        # Out of bullets that fit: spread what room is left instead.
        doc, result = spread_to_fill(best[0], best[1], limit, compiler, page_fill, targets)
        return doc, result, best[2]
    for fewer in SHED_STEPS:
        candidate, removed = refit(fewer)
        # A step may remove more than asked when the trim drops a whole entry;
        # giving up there shipped a 2-page resume that one more bullet fixed
        # (2026-09-15). The step count above is the bound.
        if candidate in tried or candidate == latex_document:
            continue  # this step rendered the same page as a previous one
        tried.add(candidate)
        result = compiler(candidate)
        if _fits_pages(result, limit, page_fill):
            # A step that dropped a whole entry can leave the page short.
            doc, result = spread_to_fill(candidate, result, limit, compiler, page_fill, targets)
            return doc, result, removed
    return latex_document, compile_result, 0
