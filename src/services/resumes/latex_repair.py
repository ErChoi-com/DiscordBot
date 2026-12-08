"""LaTeX repair and condensing: the model passes that fix a document after
the compiler rejected it, or cut one that overflows its page budget.

Each is best-effort: a fix is adopted only when it is a complete document
that differs from the input, and a condensed one only when it compiles to
fewer pages. Moved out of listing.py, which re-exports these names.
"""

from __future__ import annotations

from typing import Any, Callable

from . import providers
from .configkey import GeminiSettings
from .resume import extract_latex_document


def build_latex_repair_prompt(broken_latex: str, compile_error_excerpt: str) -> str:
    return (
        "<task>\n"
        "The LaTeX document in <broken_latex> failed to compile with pdflatex/xelatex. "
        "The compiler's error output is in <compile_error>. Fix ONLY the syntax that is "
        "breaking compilation. Do not rewrite, reword, shorten, expand, or restructure "
        "any content — every word, bullet, section, and command that isn't the direct "
        "cause of the compile error must remain byte-for-byte identical.\n"
        "</task>\n\n"
        "<compile_error>\n"
        f"{compile_error_excerpt[-3000:]}\n"
        "</compile_error>\n\n"
        "<broken_latex>\n"
        f"{broken_latex}\n"
        "</broken_latex>\n\n"
        "<output_format>\n"
        "1. Return the complete corrected LaTeX document — not just the fixed line/section.\n"
        "2. Append exactly one <latex>...</latex> block containing that document.\n"
        "3. Do not add commentary, explanations, or markdown fences outside the tag.\n"
        "</output_format>"
    )


def _generate_fixed_latex_with_providers(
    prompt: str,
    original_latex: str,
    settings: GeminiSettings,
    client_factory: Callable[[str], Any] | None = None,
) -> tuple[str | None, str | None]:
    """Run a LaTeX-fixing prompt through the provider fallback chain and
    return the first response containing a complete LaTeX document different
    from the input. Returns (fixed_latex, provider_name) or (None, None)."""

    def _validate(text: str) -> str | None:
        fixed = extract_latex_document(text)
        if fixed and "\\documentclass" in fixed and "\\end{document}" in fixed and fixed != original_latex:
            return fixed
        return None

    return providers.generate_validated_with_providers(prompt, settings, _validate, client_factory)


def repair_latex_with_llm(
    broken_latex: str,
    compile_error_excerpt: str,
    settings: GeminiSettings,
    client_factory: Callable[[str], Any] | None = None,
) -> tuple[str | None, str | None]:
    """Ask an available LLM provider to fix a LaTeX document that failed to
    compile, as a last resort after the deterministic auto-fix passes in
    resume.py's `compile_latex_to_pdf` have been exhausted.

    Returns (fixed_latex, provider_name), or (None, None) if no configured
    provider produced a usable fix.
    """
    prompt = build_latex_repair_prompt(broken_latex, compile_error_excerpt)
    return _generate_fixed_latex_with_providers(prompt, broken_latex, settings, client_factory)


def repair_latex_until_compiles(
    latex_document: str,
    initial_result: Any,
    settings: GeminiSettings,
    compiler: Callable[[str], Any],
    max_rounds: int = 2,
    client_factory: Callable[[str], Any] | None = None,
) -> tuple[str, Any, str | None, int]:
    """Iteratively LLM-repair a failing LaTeX document, feeding each new
    compile error back to the model, until it compiles or rounds run out.

    A single repair pass often trades one compile error for another (fixing
    an unclosed brace can expose a bad macro further down); iterating on the
    *fresh* error each round converges where the one-shot approach gave up.

    `compiler` maps a LaTeX document to a LatexCompileResult-like object
    (duck-typed: `.status` and `.log_excerpt` are used). Returns
    (final_document, final_result, provider_name, rounds_attempted); the
    original inputs come back unchanged when no repair succeeded, so callers
    can use the result unconditionally.
    """
    current_document = latex_document
    current_result = initial_result
    rounds_attempted = 0

    for _ in range(max(0, int(max_rounds))):
        if getattr(current_result, "status", None) != "error" or not getattr(current_result, "log_excerpt", None):
            break
        fixed_latex, provider = repair_latex_with_llm(
            current_document,
            current_result.log_excerpt,
            settings,
            client_factory,
        )
        if not fixed_latex:
            break
        rounds_attempted += 1
        repaired_result = compiler(fixed_latex)
        if getattr(repaired_result, "status", None) == "ok":
            return fixed_latex, repaired_result, provider, rounds_attempted
        current_document = fixed_latex
        current_result = repaired_result

    return latex_document, initial_result, None, rounds_attempted


def build_latex_condense_prompt(latex_document: str, page_count: int, max_pages: int) -> str:
    return (
        "<task>\n"
        f"The LaTeX resume in <overflowing_latex> compiles cleanly but produces {page_count} pages; "
        f"the expected format is at most {max_pages} page(s). Reduce it to fit by commenting out the "
        "LEAST relevant bullet points using a leading % (never delete lines, never use "
        "\\begin{comment}). Prefer commenting out whole bullets over rewording. You may tighten "
        "wording only where a bullet barely wraps onto a new line. Do not remove or comment out "
        "section headers, education, contact details, or entire experience/project blocks, and do "
        "not change the preamble, packages, or any formatting commands.\n"
        "</task>\n\n"
        "<overflowing_latex>\n"
        f"{latex_document}\n"
        "</overflowing_latex>\n\n"
        "<output_format>\n"
        "1. Return the complete condensed LaTeX document — every line of the original must still be "
        "present, either active or %-commented.\n"
        "2. Append exactly one <latex>...</latex> block containing that document.\n"
        "3. Do not add commentary, explanations, or markdown fences outside the tag.\n"
        "</output_format>"
    )


def condense_latex_if_overflowing(
    latex_document: str,
    compile_result: Any,
    max_pages: int,
    settings: GeminiSettings,
    compiler: Callable[[str], Any],
    client_factory: Callable[[str], Any] | None = None,
) -> tuple[str, Any, str | None]:
    """If a compiled resume exceeds the page budget, ask an LLM to comment
    out the least-relevant bullets and recompile. Strictly best-effort: the
    condensed version is only adopted when it compiles AND has fewer pages
    than the original, so the caller can never end up worse off.

    Returns (document, compile_result, provider_name); provider_name is None
    when the original was kept.
    """
    page_count = getattr(compile_result, "page_count", None)
    if (
        getattr(compile_result, "status", None) != "ok"
        or not page_count
        or page_count <= max(1, int(max_pages))
    ):
        return latex_document, compile_result, None

    prompt = build_latex_condense_prompt(latex_document, page_count, max_pages)
    condensed_latex, provider = _generate_fixed_latex_with_providers(prompt, latex_document, settings, client_factory)
    if not condensed_latex:
        return latex_document, compile_result, None

    condensed_result = compiler(condensed_latex)
    condensed_pages = getattr(condensed_result, "page_count", None)
    if (
        getattr(condensed_result, "status", None) == "ok"
        and condensed_pages is not None
        and condensed_pages < page_count
    ):
        return condensed_latex, condensed_result, provider

    return latex_document, compile_result, None
