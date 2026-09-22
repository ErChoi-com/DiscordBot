"""Legacy profiles joining the structured pipeline on their own.

Until now a profile reached the structured pipeline only if somebody hand-wrote
its first ``% [category]`` tag: the auto-sync could add the second tag and every
one after it, but never the first. Eight of the nine live profiles — the example
seed among them, which every new profile is copied from — sat on the legacy
free-form path for that reason alone.

Seven of those eight migrate. The two that do not are the point of the last
tests here: a template that does not compile as written cannot be rendered
verbatim, and is better served by the legacy path than by a faithful copy of a
broken document.

These tests drive the real loader over the real seed template and over the
Jake-style layout another live profile uses, and check what actually lands on
disk, because everything here writes to the profile folder.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.resumes.resume import (  # noqa: E402
    RESUMES_CACHE_ROOT,
    ensure_profile_cache,
)
from services.resumes.structured import (  # noqa: E402
    StructuredSelection,
    lint_render_fidelity,
    load_structured_profile,
    parse_template_catalog,
    render_structured_resume,
)

EXAMPLE_PROFILE = RESUMES_CACHE_ROOT / "example"

# A Jake-style template: the header is a bare macro whose braced arguments open
# on the NEXT line, the macro is also defined in the preamble, and every header
# line is byte-identical to the others.
JAKE_TEMPLATE = r"""\documentclass{article}
\newcommand{\resumeItem}[1]{\item\small{#1}}
\newcommand{\resumeSubheading}[4]{\item\textbf{#1} \hfill #2 \\ \textit{#3} \hfill #4}
\newcommand{\resumeItemListStart}{\begin{itemize}}
\newcommand{\resumeItemListEnd}{\end{itemize}}
\begin{document}
\textbf{\Huge Ada Byron} \\ ada@example.com

\section{Education}
    \resumeSubheading
      {\textbf{\normalsize BEng, Biomedical Engineering}}{2023 -- 2027}{Toronto Metropolitan University}{Toronto, ON}
      \resumeItemListStart
        \resumeItem{Cumulative GPA 3.9/4.3.}
      \resumeItemListEnd

\section{Projects}
    \resumeSubheading
      {\textbf{\normalsize Fall Detection System}}{2025}{TMU}{Toronto, ON}
      \resumeItemListStart
        \resumeItem{Detected falls with 90\% accuracy using an embedded C program.}
        \resumeItem{Documented methods and results in a technical report.}
      \resumeItemListEnd

    \resumeSubheading
      {\textbf{\normalsize Range of Motion Detector}}{2026}{TMU}{Toronto, ON}
      \resumeItemListStart
        \resumeItem{Measured arm range of motion within 3\% accuracy on an Arduino.}
        \resumeItem{Soldered the accelerometer into an insulated casing.}
      \resumeItemListEnd

\section{Work Experience}
    \resumeSubheading
      {\textbf{\normalsize Pharmacy Assistant}}{2021 -- 2022}{Shoppers Drug Mart}{Mississauga, ON}
      \resumeItemListStart
        \resumeItem{Documented deliveries and prescriptions under provincial guidelines.}
      \resumeItemListEnd

\end{document}
"""


def _profile(tmp_path: Path, template: str, baseinfo: str = "") -> tuple[Path, Path]:
    template_path = tmp_path / "template.tex"
    baseinfo_path = tmp_path / "baseinfo.txt"
    template_path.write_text(template, encoding="utf-8")
    baseinfo_path.write_text(baseinfo, encoding="utf-8")
    return template_path, baseinfo_path


def _copy_example(tmp_path: Path) -> tuple[Path, Path]:
    """The shipped seed profile as it was BEFORE any migration.

    Copied so the live folder is never touched, then stripped back to the
    legacy state — no tags, no baseinfo — so these tests keep exercising the
    migration against the real seed layout rather than against its result.
    """
    work = tmp_path / "example"
    shutil.copytree(EXAMPLE_PROFILE, work)
    template_path = work / "template.tex"
    baseinfo_path = work / "baseinfo.txt"
    template_path.write_text(
        "\n".join(
            line
            for line in template_path.read_text(encoding="utf-8").split("\n")
            if not line.startswith("% [")
        ),
        encoding="utf-8",
    )
    baseinfo_path.write_text("", encoding="utf-8")
    return template_path, baseinfo_path


def _tag_lines(template_path: Path) -> list[str]:
    return [
        line
        for line in template_path.read_text(encoding="utf-8").split("\n")
        if line.startswith("% [")
    ]


# ---------------------------------------------------------------------------
# The seed profile every new profile is copied from
# ---------------------------------------------------------------------------


def test_example_seed_migrates_and_renders_on_load(tmp_path: Path) -> None:
    template_path, baseinfo_path = _copy_example(tmp_path)
    # Untagged, exactly as the seed shipped: the parser refuses it outright.
    assert parse_template_catalog(template_path.read_text(encoding="utf-8")) is None

    catalog = load_structured_profile(template_path, baseinfo_path)

    assert catalog is not None, "the seed template must reach the structured path"
    # Four experience entries and three projects, in template order.
    assert [entry.entry_id for entry in catalog.entries] == [
        "job-title-company",
        "job-title-company-2",
        "job-title-company-3",
        "job-title-company-4",
        "project-title",
        "project-title-2",
        "project-title-3",
    ]
    # Tags reached the file, at column zero where the parser can read them back.
    assert len(_tag_lines(template_path)) == 7
    # Each tagged entry got a baseinfo block to hold its facts.
    baseinfo = baseinfo_path.read_text(encoding="utf-8")
    assert "== EXPERIENCE ==" in baseinfo
    assert "== PROJECTS ==" in baseinfo

    document, report = render_structured_resume(catalog, StructuredSelection())
    assert report.fidelity_findings == []
    assert report.visible_bullet_count > 0
    assert document.count("\\begin{itemize}") == document.count("\\end{itemize}")


def test_a_newly_seeded_profile_is_structured_from_birth(tmp_path: Path) -> None:
    """A new profile is copied from the live example folder, byte for byte.

    So whether a first-time user gets the structured pipeline is decided by the
    state of that folder, not by anything the user does.
    """
    cache_root = tmp_path / "resumes_cache"
    shutil.copytree(EXAMPLE_PROFILE, cache_root / "example")

    profile_dir = ensure_profile_cache("newcomer", cache_root)

    catalog = load_structured_profile(
        profile_dir / "template.tex", profile_dir / "baseinfo.txt"
    )
    assert catalog is not None
    assert catalog.entries


def test_migration_writes_once_and_stays_put(tmp_path: Path) -> None:
    """A second load must not re-tag anything already tagged."""
    template_path, baseinfo_path = _copy_example(tmp_path)
    load_structured_profile(template_path, baseinfo_path)
    after_first = (template_path.read_bytes(), baseinfo_path.read_bytes())

    catalog = load_structured_profile(template_path, baseinfo_path)

    assert catalog is not None
    assert (template_path.read_bytes(), baseinfo_path.read_bytes()) == after_first


def test_skills_line_does_not_become_an_entry(tmp_path: Path) -> None:
    """The last Skills line sits right above the first entry's bullet list.

    It is `\\textbf{Analysis:} Thermal Desktop, Abaqus...` in the seed, and it
    used to claim the Experience section's first itemize as its own bullets.
    """
    template_path, baseinfo_path = _copy_example(tmp_path)

    load_structured_profile(template_path, baseinfo_path)

    template = template_path.read_text(encoding="utf-8")
    assert "% [analysis]" not in template
    assert "% [cad]" not in template
    assert "[analysis]" not in baseinfo_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Jake-style templates (bare macro headers, arguments on the next line)
# ---------------------------------------------------------------------------


def test_jake_style_headers_are_tagged_in_place(tmp_path: Path) -> None:
    template_path, baseinfo_path = _profile(tmp_path, JAKE_TEMPLATE)

    catalog = load_structured_profile(template_path, baseinfo_path)

    assert catalog is not None
    assert [entry.entry_id for entry in catalog.entries] == [
        "fall-detection-system",
        "range-of-motion-detector",
        "pharmacy-assistant",
    ]
    lines = template_path.read_text(encoding="utf-8").split("\n")
    # Every tag sits directly above a header macro, and none of them landed on
    # the \newcommand that defines that macro.
    for index, line in enumerate(lines):
        if line.startswith("% ["):
            assert lines[index + 1].strip() == "\\resumeSubheading"
    preamble = "\n".join(lines[: next(
        i for i, line in enumerate(lines) if "\\begin{document}" in line
    )])
    assert "% [" not in preamble

    _, report = render_structured_resume(catalog, StructuredSelection())
    assert report.fidelity_findings == []


def test_education_entries_are_left_untagged(tmp_path: Path) -> None:
    """Education is rendered verbatim, so a degree is not an entry to rank."""
    template_path, baseinfo_path = _profile(tmp_path, JAKE_TEMPLATE)

    catalog = load_structured_profile(template_path, baseinfo_path)

    assert catalog is not None
    assert not any("beng" in entry.entry_id for entry in catalog.entries)
    document, _ = render_structured_resume(catalog, StructuredSelection())
    assert "Cumulative GPA 3.9/4.3." in document


# ---------------------------------------------------------------------------
# What must NOT be migrated
# ---------------------------------------------------------------------------


def test_unparseable_template_keeps_legacy_path_untouched(tmp_path: Path) -> None:
    """One live profile holds pasted web text with no document environment.

    It cannot be structured, and a half-tagged file would be worse than the
    legacy path, so nothing may be written.
    """
    junk = "Lorem ipsum dolor sit amet\n\\end{document}\n"
    template_path, baseinfo_path = _profile(tmp_path, junk)
    before = (template_path.read_bytes(), baseinfo_path.read_bytes())

    assert load_structured_profile(template_path, baseinfo_path) is None
    assert (template_path.read_bytes(), baseinfo_path.read_bytes()) == before


def test_unclosed_section_wrapper_is_closed_and_the_profile_migrates(tmp_path: Path) -> None:
    """One live profile opens four section wrappers and closes one. It used to
    stay on the legacy path, whose output scored ~3/10 in a blind read (stray
    "&", run-together fields); closing each wrapper before the next section
    makes it compile and parse (2026-09-14)."""
    unclosed = JAKE_TEMPLATE.replace(
        "\\newcommand{\\resumeItemListEnd}{\\end{itemize}}",
        "\\newcommand{\\resumeItemListEnd}{\\end{itemize}}\n"
        "\\newcommand{\\resumeSubHeadingListStart}{\\begin{itemize}}\n"
        "\\newcommand{\\resumeSubHeadingListEnd}{\\end{itemize}}",
    ).replace(
        "\\section{Projects}",
        "\\section{Projects}\n  \\resumeSubHeadingListStart",
    )
    template_path, baseinfo_path = _profile(tmp_path, unclosed)

    assert load_structured_profile(template_path, baseinfo_path) is not None
    assert "\\resumeSubHeadingListEnd" in template_path.read_text(encoding="utf-8").split("\\begin{document}")[1]


def test_imbalance_the_repair_cannot_fix_keeps_legacy_path_untouched(tmp_path: Path) -> None:
    """A close with no open cannot be repaired by adding closes."""
    unbalanced = JAKE_TEMPLATE.replace(
        "\\newcommand{\\resumeItemListEnd}{\\end{itemize}}",
        "\\newcommand{\\resumeItemListEnd}{\\end{itemize}}\n"
        "\\newcommand{\\resumeSubHeadingListEnd}{\\end{itemize}}",
    ).replace(
        "\\section{Projects}",
        "\\section{Projects}\n  \\resumeSubHeadingListEnd",
    )
    template_path, baseinfo_path = _profile(tmp_path, unbalanced)
    before = (template_path.read_bytes(), baseinfo_path.read_bytes())

    assert load_structured_profile(template_path, baseinfo_path) is None
    assert (template_path.read_bytes(), baseinfo_path.read_bytes()) == before


def test_balanced_template_with_the_same_wrappers_does_migrate(tmp_path: Path) -> None:
    """The gate is about balance, not about section wrappers existing."""
    balanced = JAKE_TEMPLATE.replace(
        "\\newcommand{\\resumeItemListEnd}{\\end{itemize}}",
        "\\newcommand{\\resumeItemListEnd}{\\end{itemize}}\n"
        "\\newcommand{\\resumeSubHeadingListStart}{\\begin{itemize}}\n"
        "\\newcommand{\\resumeSubHeadingListEnd}{\\end{itemize}}",
    ).replace(
        "\\section{Projects}",
        "\\section{Projects}\n  \\resumeSubHeadingListStart",
    ).replace(
        "\\section{Work Experience}",
        "  \\resumeSubHeadingListEnd\n\\section{Work Experience}",
    )
    template_path, baseinfo_path = _profile(tmp_path, balanced)

    catalog = load_structured_profile(template_path, baseinfo_path)

    assert catalog is not None
    assert [entry.entry_id for entry in catalog.entries] == [
        "fall-detection-system",
        "range-of-motion-detector",
        "pharmacy-assistant",
    ]


def test_prose_only_template_keeps_legacy_path_untouched(tmp_path: Path) -> None:
    """A document with sections but no entry-shaped block stays legacy."""
    prose = (
        "\\documentclass{article}\n\\begin{document}\n"
        "\\section{Summary}\nA paragraph about the candidate.\n"
        "\\end{document}\n"
    )
    template_path, baseinfo_path = _profile(tmp_path, prose)
    before = (template_path.read_bytes(), baseinfo_path.read_bytes())

    assert load_structured_profile(template_path, baseinfo_path) is None
    assert (template_path.read_bytes(), baseinfo_path.read_bytes()) == before


# ---------------------------------------------------------------------------
# Fidelity lint
# ---------------------------------------------------------------------------


MINI_TEMPLATE = (
    "\\documentclass{article}\n"
    "\\usepackage{verbatim}  % enable \\begin{comment}...\\end{comment} blocks\n"
    "\\begin{document}\n"
    "\\textbf{\\Huge Ada Byron}\n\n"
    "\\section*{Experience}\n"
    "% [ml]\n"
    "\\textbf{ML Intern,} {BigCo} \\hfill 2025 \\\\\n"
    "\\begin{itemize}\n  \\item Trained models on real data.\n\\end{itemize}\n"
    "\\end{document}\n"
)


def test_comment_environment_named_in_a_latex_comment_is_not_a_leak() -> None:
    """The seed preamble documents \\begin{comment} in a % comment.

    Reading that as a leaked environment put a fidelity finding on every render
    of every profile seeded from it — and bootstrap refuses a profile whose
    baseline render has findings.
    """
    catalog = parse_template_catalog(MINI_TEMPLATE)
    assert catalog is not None

    _, report = render_structured_resume(catalog, StructuredSelection())

    assert report.fidelity_findings == []


def test_real_comment_environment_is_still_reported() -> None:
    catalog = parse_template_catalog(MINI_TEMPLATE)
    assert catalog is not None
    document, _ = render_structured_resume(catalog, StructuredSelection())

    leaked = document.replace(
        "\\section*{Experience}",
        "\\begin{comment}\nhidden\n\\end{comment}\n\\section*{Experience}",
    )

    assert "comment environment leaked into output" in lint_render_fidelity(
        catalog, leaked, list(catalog.entries)
    )
