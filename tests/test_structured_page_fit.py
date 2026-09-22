"""Deterministic page fit for structured builds (listing.fit_structured_to_pages).

The refit closure re-renders the same selection with fewer bullets; the compiler
here is a stand-in whose page count is a function of the rendered bullets, so
the test exercises the real renderer and the real fit loop without pdflatex.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.resumes.listing import fit_structured_to_pages, measure_page_fill  # noqa: E402
from services.resumes.structured import (  # noqa: E402
    StructuredSelection,
    MAX_VISIBLE_BULLETS,
    parse_template_catalog,
    structured_refit,
)


def _entry(tag: str, title: str, n: int) -> str:
    items = "\n".join(f"  \\item {title} bullet {i} shipped a measurable result for the team." for i in range(n))
    return f"% [{tag}]\n\\textbf{{{title}}} \\hfill 2024 \\\\\n\\begin{{itemize}}\n{items}\n\\end{{itemize}}\n"


TEMPLATE = (
    "\\documentclass{article}\n\\begin{document}\n\\centerline{Jane Doe}\n"
    "\\section*{Experience}\n"
    + _entry("a", "Alpha Corp", 4) + _entry("b", "Beta Corp", 3) + _entry("c", "Gamma Corp", 3)
    + "\\section*{Projects}\n"
    + _entry("p", "Parser", 3) + _entry("q", "Queue", 2)
    + "\\section*{Education}\nSome University\n\\end{document}\n"
)


@dataclass
class _Compiled:
    status: str
    page_count: int
    pdf_bytes: bytes | None = None


def _pages_by_bullets(capacity: int):
    calls: list[int] = []

    def compiler(latex: str) -> _Compiled:
        bullets = latex.count("\\item")
        calls.append(bullets)
        return _Compiled("ok", 1 if bullets <= capacity else 2)

    return compiler, calls


def _build(max_bullets: int):
    catalog = parse_template_catalog(TEMPLATE)
    assert catalog is not None
    catalog = replace(catalog, render_config=replace(
        catalog.render_config, min_visible_bullets=1, max_visible_bullets=max_bullets,
        max_total_bullet_chars=100_000))
    selection = StructuredSelection(ranking=["alpha-corp", "parser", "beta-corp", "gamma-corp", "queue"])
    return structured_refit(catalog, selection)


def test_sheds_the_fewest_bullets_that_fit_and_keeps_the_top_entry_whole() -> None:
    latex, report, refit = _build(max_bullets=15)
    assert report.visible_bullet_count == 15
    compiler, calls = _pages_by_bullets(capacity=13)

    fitted, result, shed = fit_structured_to_pages(latex, compiler(latex), 1, refit, compiler)

    assert result.page_count == 1
    # One step dropped the lowest-ranked 2-bullet entry whole; the reported
    # count is the bullets actually removed, not the step number.
    assert fitted.count("\\item") == 13
    assert shed == 2
    assert "Queue bullet" not in fitted
    # Depth-first: the top-ranked entry keeps every bullet it had.
    assert fitted.count("Alpha Corp bullet") == latex.count("Alpha Corp bullet") == 4
    assert calls == [15, 13]


def test_fitting_page_is_left_alone_and_nothing_recompiles() -> None:
    latex, _report, refit = _build(max_bullets=15)
    compiler, calls = _pages_by_bullets(capacity=20)
    first = compiler(latex)

    fitted, result, shed = fit_structured_to_pages(latex, first, 1, refit, compiler)

    assert (fitted, result, shed) == (latex, first, 0)
    assert calls == [15]


def test_gives_up_unchanged_when_no_refit_within_budget_fits() -> None:
    latex, _report, refit = _build(max_bullets=15)
    compiler, _calls = _pages_by_bullets(capacity=3)
    first = compiler(latex)

    fitted, result, shed = fit_structured_to_pages(latex, first, 1, refit, compiler)

    assert (fitted, result, shed) == (latex, first, 0)


def test_a_step_that_drops_a_whole_entry_is_still_accepted() -> None:
    """Shedding 4 dropped a 2-bullet entry (5 removed) and the fit gave up,
    shipping a 2-page resume that step fixed (2026-09-15)."""
    removed_for = {1: 1, 2: 2, 3: 3, 4: 5}

    def refit(fewer: int) -> tuple[str, int]:
        return f"doc minus {removed_for[fewer]}", removed_for[fewer]

    def compiler(doc: str) -> _Compiled:
        return _Compiled("ok", 1 if doc.endswith("minus 5") else 2)

    fitted, result, shed = fit_structured_to_pages("doc", _Compiled("ok", 2), 1, refit, compiler)

    assert (fitted, result.page_count, shed) == ("doc minus 5", 1, 5)


def test_non_structured_builds_have_no_refit() -> None:
    compiler, calls = _pages_by_bullets(capacity=0)
    first = _Compiled("ok", 3)
    assert fit_structured_to_pages("doc", first, 1, None, compiler) == ("doc", first, 0)
    assert calls == []


def test_underfilled_page_grows_by_the_largest_step_that_still_fits() -> None:
    latex, report, refit = _build(max_bullets=11)
    assert report.visible_bullet_count == 10
    compiler, calls = _pages_by_bullets(capacity=13)

    fitted, result, change = fit_structured_to_pages(
        latex, compiler(latex), 1, refit, compiler, page_fill=lambda _pdf: 0.7)

    assert result.page_count == 1
    # The +4 step lands on 13, not 14: reaching 14 would leave the 2-bullet
    # Queue entry to be thinned, so the depth-first trim drops it whole.
    assert change == -3
    assert fitted.count("\\item") == 13
    assert "Queue bullet" not in fitted
    assert calls == [10, 13, 15]  # still underfilled at 13, so it tried more


def test_growth_continues_until_the_page_is_full() -> None:
    """One grow step and done left a fifth of a page blank (2026-09-15)."""
    latex, _report, refit = _build(max_bullets=11)
    compiler, calls = _pages_by_bullets(capacity=30)
    fills = {10: 0.5, 13: 0.7}

    fitted, result, change = fit_structured_to_pages(
        latex, compiler(latex), 1, refit, compiler,
        page_fill=lambda _pdf: fills.get(calls[-1], 0.9))

    assert change < -3 and calls[1] == 13 and len(calls) == 3


def test_growth_that_overflows_falls_back_to_a_smaller_step() -> None:
    latex, _report, refit = _build(max_bullets=11)
    compiler, calls = _pages_by_bullets(capacity=12)

    fitted, result, change = fit_structured_to_pages(
        latex, compiler(latex), 1, refit, compiler, page_fill=lambda _pdf: 0.7)

    assert (result.page_count, change, fitted.count("\\item")) == (1, -2, 12)
    assert calls == [10, 13, 12]


def test_full_page_is_not_grown() -> None:
    latex, _report, refit = _build(max_bullets=11)
    compiler, calls = _pages_by_bullets(capacity=13)
    first = compiler(latex)

    assert fit_structured_to_pages(latex, first, 1, refit, compiler, page_fill=lambda _pdf: 0.95) == (latex, first, 0)
    assert calls == [10]


def test_measure_page_fill_on_real_pdfs() -> None:
    """A committed fixture PDF (a compiled one-page resume) vs a blank page."""
    import io

    from pypdf import PdfWriter

    fixture = Path(__file__).resolve().parent / "fixtures" / "ats" / "seed_pdflatex_ok.pdf"
    fill = measure_page_fill(fixture.read_bytes())
    assert fill is not None and 0.3 < fill <= 1.0

    blank = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(612, 792)
    writer.write(blank)
    assert measure_page_fill(blank.getvalue()) is None
    assert measure_page_fill(None) is None


def test_swapped_rewrite_does_not_render_next_to_its_own_canonical() -> None:
    """Real ephlex build: slot 0's rewrite was rejected, slot 1's rewrite
    carried slot 0's content, and both versions rendered one above the other."""
    from services.resumes.structured import drop_swapped_canonical_duplicates

    keys = [("lead", 0), ("lead", 1), ("lead", 2)]
    canonicals = {
        ("lead", 0): r"Managed component distribution using \textbf{Bambu Studio} and coordinated meetings to accelerate timelines.",
        ("lead", 1): "Hosted circuit design workshops, leveraging strong verbal communication to train 20+ peers.",
        ("lead", 2): "Led cross-functional workflows, managing team communications and email outreach.",
    }
    resolved = dict(canonicals)
    resolved[("lead", 1)] = r"Managed component distribution and assembly workflows in \textbf{Bambu Studio}, accelerating project timelines by 15%."
    tailored = {("lead", 0): False, ("lead", 1): True, ("lead", 2): False}
    kept = {"lead": [0, 1, 2]}

    reasons = drop_swapped_canonical_duplicates(keys, canonicals, resolved, tailored, kept)

    assert kept == {"lead": [1, 2]}
    assert reasons == ["lead[0]: dropped, its content is carried by rewritten bullet 1"]

    # A rewrite of its OWN slot that happens to share words never drops anything.
    resolved[("lead", 1)] = "Hosted circuit design workshops on component distribution, training 20+ peers."
    kept = {"lead": [0, 1, 2]}
    assert drop_swapped_canonical_duplicates(keys, canonicals, resolved, tailored, kept) == []
    assert kept == {"lead": [0, 1, 2]}


def test_a_template_that_is_not_latex_stops_before_any_scrape_or_llm_call(tmp_path) -> None:
    from services.resumes.configkey import GeminiSettings
    from services.resumes.listing import JobContext, generate_resume_rewrite

    template = tmp_path / "template.tex"
    template.write_text("Lorem Ipsum\nWhat is Lorem Ipsum? It is dummy text.\n", encoding="utf-8")
    calls: list[str] = []

    def scraper(url: str):
        calls.append(url)
        raise AssertionError("must not scrape")

    result = generate_resume_rewrite(
        GeminiSettings(api_key="k", model="m"),
        JobContext(title="Analyst", posting_url="https://example.com/job", apply_url=None, source_message="Analyst"),
        None,
        baseinfo_paths=[tmp_path / "baseinfo.txt"],
        template_path=template,
        scraper=scraper,
        client_factory=lambda _key: (_ for _ in ()).throw(AssertionError("must not call an LLM")),
    )

    assert result.status == "error"
    assert "not a LaTeX document" in result.message
    assert calls == []


def test_the_unfilled_seed_template_stops_before_any_scrape_or_llm_call(tmp_path) -> None:
    """Every new profile gets the seed template; built unedited it printed
    "Job Title, Company -- City, ST" above invented bullets."""
    from services.resumes.configkey import GeminiSettings
    from services.resumes.listing import JobContext, generate_resume_rewrite
    from services.resumes.resume import EXAMPLE_PROFILE_KEY, RESUMES_CACHE_ROOT

    seed = RESUMES_CACHE_ROOT / EXAMPLE_PROFILE_KEY / "template.tex"
    result = generate_resume_rewrite(
        GeminiSettings(api_key="k", model="m"),
        JobContext(title="Analyst", posting_url="https://example.com/job", apply_url=None, source_message="Analyst"),
        None,
        baseinfo_paths=[tmp_path / "baseinfo.txt"],
        template_path=seed,
        scraper=lambda _url: (_ for _ in ()).throw(AssertionError("must not scrape")),
        client_factory=lambda _key: (_ for _ in ()).throw(AssertionError("must not call an LLM")),
    )

    assert result.status == "error"
    assert "unfilled sample" in result.message and "Job Title" in result.message


def test_surplus_invented_outcome_tails_are_cut_grounded_ones_stay() -> None:
    from services.resumes.structured import trim_formulaic_outcome_tails

    keys = [("a", i) for i in range(6)]
    resolved = {
        ("a", 0): r"Built dashboards in Tableau, cutting report time by 30\%.",
        ("a", 1): r"Built an API in Flask, reducing latency by 20\%.",
        ("a", 2): r"Wrote tests in pytest, improving coverage by 15\%.",
        ("a", 3): r"Tuned SQL queries, reducing load time by 41\%.",
        ("a", 4): "Mentored two interns on code review.",
        ("a", 5): "Documented the deployment runbook.",
    }
    tailored = {key: True for key in keys}
    reasons = trim_formulaic_outcome_tails(keys, resolved, tailored, {"a": "Cut downtime by 41%."})

    assert resolved[("a", 1)].endswith(r"by 20\%.")  # within the 1/3 share
    assert resolved[("a", 2)] == "Wrote tests in pytest."  # surplus, invented
    assert resolved[("a", 3)].endswith(r"by 41\%.")  # surplus but grounded
    assert len(reasons) == 1


def test_surplus_scene_setting_openers_are_cut() -> None:
    from services.resumes.structured import trim_formulaic_outcome_tails

    keys = [("a", i) for i in range(6)]
    resolved = {key: f"For the robotics team, led task {key[1]}." for key in keys}
    resolved[("a", 5)] = "For the Toronto Raptors, Nike and Adidas sponsored the event."
    tailored = {key: True for key in keys}
    reasons = trim_formulaic_outcome_tails(keys, resolved, tailored, {})

    assert resolved[("a", 1)] == "For the robotics team, led task 1."  # within the 1/3 share
    assert resolved[("a", 2)] == "Led task 2."
    assert resolved[("a", 5)].startswith("For the Toronto Raptors,")  # not followed by a verb
    assert len(reasons) == 3


def test_a_page_well_onto_page_two_sheds_past_four_bullets() -> None:
    """15 bullets ran 30% onto page two; 4 left it at two pages, 6 fit (2026-09-15)."""
    latex, _report, refit = _build(max_bullets=15)
    compiler, calls = _pages_by_bullets(capacity=9)

    fitted, result, shed = fit_structured_to_pages(latex, compiler(latex), 1, refit, compiler)

    assert result.page_count == 1
    assert fitted.count("\item") <= 9 and shed >= 6


def test_a_message_whose_only_line_is_a_link_is_not_a_listing() -> None:
    from services.resumes.listing import extract_job_context_from_message

    assert extract_job_context_from_message("https://www.linkedin.com/in/someone/") is None
    job = extract_job_context_from_message(
        "https://www.linkedin.com/jobs/view/4465638990\n[LinkedIn/Tenstorrent] PCB Layout Engineer (Toronto)")
    assert job is not None and job.title.startswith("PCB Layout Engineer")


def test_growth_never_passes_the_page_bullet_ceiling() -> None:
    """Short bullets let page fit grow one page to 19 one-liners (2026-09-15)."""
    big = TEMPLATE.replace(_entry("q", "Queue", 2), _entry("q", "Queue", 4) + _entry("r", "Router", 4) + _entry("s", "Store", 3))
    catalog = parse_template_catalog(big)
    catalog = replace(catalog, render_config=replace(
        catalog.render_config, min_visible_bullets=1, max_visible_bullets=10, max_total_bullet_chars=100_000))
    selection = StructuredSelection(ranking=["alpha-corp", "parser", "beta-corp", "gamma-corp", "queue", "router", "store"])
    latex, report, refit = structured_refit(catalog, selection)
    assert report.visible_bullet_count == 10
    compiler, _calls = _pages_by_bullets(capacity=99)

    # Every page measures half-empty, so only the ceiling can stop growth.
    fitted, result, shed = fit_structured_to_pages(latex, compiler(latex), 1, refit, compiler, page_fill=lambda _pdf: 0.5)

    assert 10 < fitted.count("\item") <= MAX_VISIBLE_BULLETS
    assert shed == 10 - fitted.count("\item")


def _uniform_template(entries: int, bullets_each: int, bullet_chars: int) -> str:
    """A page whose every entry carries exactly `bullets_each` long bullets."""
    filler = "x" * max(bullet_chars - 40, 10)
    body = ""
    for i in range(entries):
        items = "\n".join(
            f"  \\item Delivered measurable result {j} for the team {filler}."
            for j in range(bullets_each)
        )
        body += (
            f"% [e{i}]\n\\textbf{{Entry {i}}} \\hfill 2024 \\\\\n"
            f"\\begin{{itemize}}\n{items}\n\\end{{itemize}}\n"
        )
    return (
        "\\documentclass{article}\n\\begin{document}\n\\centerline{Jane Doe}\n"
        "\\section*{Experience}\n" + body
        + "\\section*{Education}\nSome University\n\\end{document}\n"
    )


def _render_uniform(entries: int, bullets_each: int, bullet_chars: int, char_budget: int):
    from services.resumes.structured import render_structured_resume

    catalog = parse_template_catalog(_uniform_template(entries, bullets_each, bullet_chars))
    assert catalog is not None
    catalog = replace(catalog, render_config=replace(
        catalog.render_config, min_visible_bullets=1, max_visible_bullets=30,
        max_total_bullet_chars=char_budget))
    return render_structured_resume(catalog, StructuredSelection())


def test_char_pressure_still_trims_when_every_entry_sits_at_min_entry_depth() -> None:
    """Regression: the trim loop must not deadlock at a structural floor.

    Flooring the loop at MIN_ENTRY_DEPTH per included entry reads as the
    natural way to stop the page stubbing every listing, but once every entry
    is already at that depth the floor equals the bullet total, the loop's own
    guard goes false, and trimming stops with the page still far over its
    character budget -- the drop step that would relieve the pressure lives
    inside the loop that just switched itself off.
    """
    _latex, report = _render_uniform(entries=5, bullets_each=2, bullet_chars=250, char_budget=600)

    # 5 entries x 2 bullets is ~2500 visible characters against a 600 budget.
    # The trim has to pay that down by giving up whole entries.
    assert report.visible_bullet_count < 10, (
        f"trim deadlocked at {report.visible_bullet_count} bullets while over budget"
    )


def test_char_pressure_trim_still_runs_when_entries_are_deeper_than_the_floor() -> None:
    """Companion guard: ordinary character trimming keeps working."""
    _latex, report = _render_uniform(entries=4, bullets_each=4, bullet_chars=220, char_budget=800)

    assert report.visible_bullet_count < 16
