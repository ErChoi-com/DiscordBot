"""Posting words pasted into bullets with their heading casing get lowercased.

Real outputs 2026-09-14 (six profiles, 57 of 381 bullets): "delivered targeted
Math instruction", "scaled internal Data infrastructure", "supported Learning
of visualization techniques".
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.resumes.structured import RenderConfig, validate_tailored_bullet  # noqa: E402

KEYWORDS = ("High School", "Mathematics", "Math", "Science", "Learning", "Data", "Oxford Learning Center")
CANONICAL = "Tutored 5 students in algebra each week."


def _validate(text: str, context: str = CANONICAL, anchors: tuple[str, ...] = ()) -> str:
    out, reason = validate_tailored_bullet(
        text, CANONICAL, RenderConfig(), anchors, entry_context=context, listing_keywords=KEYWORDS
    )
    assert out is not None, reason
    return out


def test_heading_cased_keyword_words_are_lowercased_mid_sentence() -> None:
    assert _validate("Delivered targeted Math instruction to 5 students each week.") == (
        "Delivered targeted math instruction to 5 students each week."
    )
    assert "supported learning of" in _validate("Tutored 5 students weekly and supported Learning of algebra.")


def test_names_sentence_starts_owned_tools_and_grounded_capitals_are_kept() -> None:
    assert "Oxford Learning Center" in _validate("Tutored 5 students at the Oxford Learning Center each week.")
    assert _validate("Science tutoring for 5 students each week.").startswith("Science")
    grounded = CANONICAL + " Coached the Science team and ran the Science Olympiad."
    assert "the Science team" in _validate("Tutored 5 students and coached the Science team.", context=grounded)


def test_words_that_are_not_listing_keywords_are_untouched() -> None:
    assert "weekly Algebra drills" in _validate("Tutored 5 students with weekly Algebra drills.")


def test_a_capital_inside_a_name_does_not_license_a_lone_capital() -> None:
    context = CANONICAL + " Machine Learning Intern at Goopter."
    assert "while learning new" in _validate("Tutored 5 students weekly while Learning new methods.", context=context)


def test_nul_wrapped_emphasis_becomes_bold_and_never_reaches_latex() -> None:
    """gemini-flash output 2026-09-14: every emphasised term arrived as
    NUL NUL term NUL NUL, and pdflatex aborted the whole build on it."""
    raw = "Tutored 5 students each week in \x00\x00algebra\x00\x00 drills\x07."
    out = _validate(raw)
    # Emphasis on a non-tool word is then demoted by the bold policy; what
    # matters is readable text with no control characters left.
    assert "each week in algebra drills." in out
    assert not any(ord(ch) < 32 for ch in out)


def test_bolded_heading_cased_keyword_loses_capital_and_bold_but_names_keep_both() -> None:
    r"""Real xboxsignout build: "in a \textbf{Business} environment" — the capital
    made a plain listing word look like a tool, so its bold survived."""
    global KEYWORDS
    saved = KEYWORDS
    KEYWORDS = ("Business Applications", "Implementations")
    try:
        out = _validate(r"Tutored 5 students each week in a \textbf{Business} setting.")
        assert "in a business setting" in out and r"\textbf" not in out
        kept = _validate(r"Tutored 5 students each week on \textbf{Business} Applications.")
        assert "Business" in kept and "business" not in kept
    finally:
        KEYWORDS = saved


def test_html_style_emphasis_and_unicode_hyphens_are_translated_not_rejected() -> None:
    """Groq returned <bold>React</bold> with non-breaking hyphens; the angle-
    bracket guard rejected every bullet and the page shipped untailored."""
    out = _validate("Tutored 5 students each week using <bold>Python</bold> drills in a cross\u2011functional <em>pilot</em>.")
    assert "<" not in out and ">" not in out
    assert "cross-functional" in out
    # Translated, then unwrapped: this entry's own bullets use no italics.
    assert "functional pilot." in out and r"\textit" not in out
    assert r"by 40\%" in _validate("Tutored 5 students each week, lifting scores by 40 \\%.")


def test_currency_dollars_are_escaped_not_math() -> None:
    from services.resumes.structured import validate_tailored_bullet

    text, reason = validate_tailored_bullet(
        "Secured $5000 in seed funding and $300 in grants for the prototype.",
        "Secured seed funding for the prototype.",
    )
    assert reason is None, reason
    assert r"\$5000" in text and r"\$300" in text


def test_thousands_separated_figures_are_whole_numbers() -> None:
    from services.resumes.structured import _significant_numbers

    assert _significant_numbers("Managed a $50,000 budget for 1,000+ members, 206,775 postings and a MAX30102.") == {
        "50000", "1000", "206775"}


def test_a_bounded_figure_keeps_its_bound() -> None:
    from services.resumes.structured import validate_tailored_bullet

    canonical = r"Built a wearable Arduino circuit for rehabilitation, achieving accuracy within 3\%."
    flipped, reason = validate_tailored_bullet(
        r"Engineered an Arduino accelerometer circuit, achieving 3\% measurement accuracy.", canonical)
    assert flipped is None and "lost its bound" in reason
    kept, reason = validate_tailored_bullet(
        r"Engineered an Arduino accelerometer circuit with angle accuracy within 3\%.", canonical)
    assert reason is None, reason


def test_markdown_code_spans_do_not_reach_latex() -> None:
    from services.resumes.structured import validate_tailored_bullet

    text, reason = validate_tailored_bullet(
        "Documented comprehensive `project methods` and `results` in a structured technical report.",
        "Documented methods, results and analyses in a structured technical report.",
    )
    assert reason is None, reason
    assert "`" not in text and "project methods and results" in text


def test_rewrites_follow_the_entrys_own_emphasis_style() -> None:
    from services.resumes.structured import _match_entry_emphasis

    plain_entry = r"Processed reimbursement requests with \textbf{Excel}."
    assert _match_entry_emphasis(
        r"Coached \textit{children} and processed \textbf{\$5000} with \textbf{Excel} at \textbf{90\%}.", plain_entry
    ) == r"Coached children and processed \$5000 with \textbf{Excel} at 90\%."
    # Raw model output: a figure bold that runs into a word, % not yet escaped.
    assert _match_entry_emphasis(r"hit \textbf{90% accuracy} in \textbf{3D} scans", plain_entry) == (
        r"hit 90% accuracy in \textbf{3D} scans")
    styled_entry = r"Cut costs by \textbf{30\%} in \textit{Phase II}."
    kept = r"Saved \textbf{\$5000} in \textit{Phase III}."
    assert _match_entry_emphasis(kept, styled_entry) == kept
