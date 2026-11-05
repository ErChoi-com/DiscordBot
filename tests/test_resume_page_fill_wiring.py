"""`.resumebuild` must run the deterministic page fit, not only the LLM condense.

fit_structured_to_pages has its own tests (test_structured_page_fit), but the
handler stopped calling it when the resume subsystem was ported forward, and
nothing noticed: every structured build shipped exactly as first rendered, so
an under-full page kept its blank space and the grow path never ran. This drives
`CommandRouter.handle_resume` with a real structured render of a real profile,
compiled by real pdflatex, and checks the PDF the handler sends.
"""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from commands import handlers as handlers_module  # noqa: E402
from commands.handlers import CMD_RESUME, CommandRouter, _ResumeRequest  # noqa: E402
from services.resumes import layout  # noqa: E402
from services.resumes.listing import (  # noqa: E402
    SPREAD_MAX_SECTION_GAP_PT,
    UNDERFILL_FRACTION,
    JobContext,
    fill_targets,
    measure_page_fill,
    spread_to_fill,
)
from services.resumes.resume import compile_latex_to_pdf  # noqa: E402
from services.resumes.structured import (  # noqa: E402
    StructuredSelection,
    load_structured_profile,
    structured_refit,
)

PROFILE_DIR = ROOT / "src" / "services" / "resumes" / "resumes_cache" / "xboxsignout._"

pytestmark = [
    pytest.mark.skipif(not (PROFILE_DIR / "template.tex").exists(), reason="needs the xboxsignout._ profile cache"),
    pytest.mark.skipif(shutil.which("pdflatex") is None, reason="needs pdflatex"),
]

# Few enough canonical bullets that this profile's page is clearly under-full.
SHORT_PAGE_BULLETS = 6


class _Channel:
    def __init__(self) -> None:
        self.sent: list[tuple[str, bytes | None]] = []

    async def send(self, content=None, file=None, **kwargs):
        data = None
        if file is not None:
            file.fp.seek(0)
            data = file.fp.read()
        self.sent.append((str(content), data))
        return SimpleNamespace(id=1)


@pytest.fixture
def profile(tmp_path: Path) -> Path:
    # Loading a profile can rewrite its files (tag seeding, baseinfo sync).
    copy = tmp_path / "xboxsignout._"
    shutil.copytree(PROFILE_DIR, copy)
    return copy


def _short_render(profile: Path):
    catalog = load_structured_profile(profile / "template.tex", profile / "baseinfo.txt")
    assert catalog is not None
    catalog = replace(catalog, render_config=replace(
        catalog.render_config,
        max_visible_bullets=SHORT_PAGE_BULLETS,
        min_visible_bullets=SHORT_PAGE_BULLETS,
        min_page_bullets=0,
    ))
    latex, report, refit = structured_refit(catalog, StructuredSelection())
    assert report.visible_bullet_count == SHORT_PAGE_BULLETS
    return latex, report, refit


def _router(monkeypatch, tmp_path: Path, profile: Path, rewrite_result) -> CommandRouter:
    router = object.__new__(CommandRouter)
    router.config = SimpleNamespace(
        resume_cache_dir=tmp_path / ".resume_cache",
        resume_normalize_json_latex=False,
        resume_max_pages=1,
    )

    async def _run_interactive(fn, *args, cost=None, label=None, **kwargs):
        return fn(*args, **kwargs)

    router._run_interactive = _run_interactive

    async def _prepare(message, command, slash_command):
        return _ResumeRequest(
            settings=SimpleNamespace(api_key="", openrouter_api_key="k", groq_api_key="", model="m"),
            job=JobContext(title="Software Engineer Co-op", posting_url="http://example.test/job",
                           apply_url="", source_message=""),
            profile_key=profile.name,
            profile_dir=profile,
            template_path=profile / "template.tex",
            cache_scope="test",
            reply_send_kwargs={},
        )

    router._prepare_resume_request = _prepare
    monkeypatch.setattr(handlers_module, "generate_resume_rewrite", lambda *a, **k: rewrite_result)
    return router


def _build(monkeypatch, tmp_path, profile, refit) -> tuple[str, bytes | None]:
    latex, report, fit = _short_render(profile)
    result = SimpleNamespace(
        status="ok", message="ok", used_provider="gemini", latex_document=latex,
        rewritten_resume=json.dumps({"mode": "structured", "tailored_bullets_used": 0,
                                     "visible_bullet_count": report.visible_bullet_count}),
        refit=fit if refit else None,
    )
    router = _router(monkeypatch, tmp_path, profile, result)
    message = SimpleNamespace(content=CMD_RESUME, guild=SimpleNamespace(owner_id=50),
                              author=SimpleNamespace(id=50, name="author", display_name="author"),
                              channel=_Channel(), id=999)
    assert asyncio.run(router.handle_resume(message)) is True
    pdfs = [(text, data) for text, data in message.channel.sent if data]
    assert len(pdfs) == 1, f"expected one PDF, got: {[t for t, _ in message.channel.sent]}"
    return pdfs[0]


def test_the_short_page_really_is_short(profile):
    """The premise: without page fit, this render leaves the page under-full."""
    latex, _report, _refit = _short_render(profile)
    result = compile_latex_to_pdf(latex, "premise", profile / "template.tex")
    assert result.status == "ok" and result.page_count == 1
    assert measure_page_fill(result.pdf_bytes) < UNDERFILL_FRACTION


def test_an_underfull_page_is_filled_before_it_is_sent(monkeypatch, tmp_path, profile):
    text, pdf = _build(monkeypatch, tmp_path, profile, refit=True)

    before = compile_latex_to_pdf(_short_render(profile)[0], "before", profile / "template.tex")
    after_fill = measure_page_fill(pdf)
    assert after_fill > measure_page_fill(before.pdf_bytes), "the sent page is no fuller than the first render"
    assert "Added" in text and "to fill the page" in text, text

    from pypdf import PdfReader
    import io
    assert len(PdfReader(io.BytesIO(pdf)).pages) == 1, "filling the page pushed it onto a second"


def _item_lines(latex: str) -> list[str]:
    return [line.strip() for line in latex.splitlines() if line.strip().startswith("\\item")]


def test_a_page_out_of_bullets_is_spread_not_padded(profile):
    """ephlex has 17 bullets in its whole profile and stopped at 71-84% full on
    26 of 63 replayed builds: no bullet was left to add. The spare room goes to
    line spacing and section gaps; the text itself is unchanged."""
    latex, _report, _refit = _short_render(profile)
    compiler = lambda doc: compile_latex_to_pdf(doc, "spread", profile / "template.tex")  # noqa: E731
    before = compiler(latex)
    before_fill = measure_page_fill(before.pdf_bytes)

    spread, result = spread_to_fill(latex, before, 1, compiler)

    assert result.status == "ok" and result.page_count == 1
    assert measure_page_fill(result.pdf_bytes) > before_fill + 0.05
    assert _item_lines(spread) == _item_lines(latex)
    assert "\\linespread{1.1}" in spread and "pt}\n\\section" in spread
    gaps = [float(g) for g in re.findall(r"\\vspace\{([\d.]+)pt\}\n\\section", spread)]
    assert gaps and max(gaps) <= SPREAD_MAX_SECTION_GAP_PT


def test_spread_backs_off_rather_than_spill_onto_a_second_page(profile):
    """A spacing step that would push the page over is dropped for a smaller
    one; the compile, not an estimate, decides."""
    latex, _report, _refit = _short_render(profile)
    real = lambda doc: compile_latex_to_pdf(doc, "spread", profile / "template.tex")  # noqa: E731

    def tight_page(doc: str):
        result = real(doc)
        if "\\linespread{1.1}" in doc or re.search(r"\\vspace\{[\d.]+pt\}\n\\section", doc):
            result.page_count = 2  # as if this step overflowed
        return result

    spread, result = spread_to_fill(latex, real(latex), 1, tight_page)

    assert result.page_count == 1
    assert "\\linespread{1.05}" in spread and "\\linespread{1.1}" not in spread


def test_the_text_area_probe_reads_each_templates_bottom_margin(profile):
    """A full page's lowest line sits where the text area ends, and the bottom
    margin sets that: 0.954 at 0.5in, 0.977 at 0.25in. The fixed 0.92 cutoff
    called a 0.25in-margin page full with 2.5 lines blank (2026-10-14)."""
    latex, _report, _refit = _short_render(profile)
    compiler = lambda doc: compile_latex_to_pdf(doc, "probe", profile / "template.tex")  # noqa: E731
    assert "bottom=0.5in" in latex

    half = layout.text_area_bottom(latex, compiler)
    quarter = layout.text_area_bottom(latex.replace("bottom=0.5in", "bottom=0.25in", 1), compiler)

    assert half is not None and half[0] == pytest.approx(1 - 0.5 / 11, abs=1e-3)
    assert quarter is not None and quarter[0] == pytest.approx(1 - 0.25 / 11, abs=1e-3)


def test_a_page_past_the_old_cutoff_but_short_of_its_margin_is_spread(profile):
    """ephlex pages stopped at 93%, 1.5 lines above a 0.5in margin, and shipped:
    93% cleared the fixed cutoff. Measured against the template's own text
    area, the page is short and gets spread down to it."""
    latex, _report, _refit = _short_render(profile)
    compiler = lambda doc: compile_latex_to_pdf(doc, "spread", profile / "template.tex")  # noqa: E731
    first = compiler(latex)
    underfill, target = fill_targets(latex, first, compiler)
    assert UNDERFILL_FRACTION < underfill < target

    # Push the short page down to between the old cutoff and the new one; the
    # template's glue moves with it, so the second compile corrects the first.
    want = (UNDERFILL_FRACTION + underfill) / 2
    shift, before = 0.0, first
    for _ in range(3):
        shift += (want - measure_page_fill(before.pdf_bytes)) * 792
        pushed = latex.replace("\\begin{document}", f"\\begin{{document}}\n\\vspace*{{{shift:.1f}bp}}", 1)
        before = compiler(pushed)
    assert UNDERFILL_FRACTION <= measure_page_fill(before.pdf_bytes) < underfill

    spread, result = spread_to_fill(pushed, before, 1, compiler)

    assert result.status == "ok" and result.page_count == 1
    assert measure_page_fill(result.pdf_bytes) >= underfill
    assert _item_lines(spread) == _item_lines(pushed)


def test_a_build_without_a_refit_is_sent_as_rendered(monkeypatch, tmp_path, profile):
    """Legacy (non-structured) builds carry no refit; the handler must not
    call page fit on them or claim to have added anything."""
    text, pdf = _build(monkeypatch, tmp_path, profile, refit=False)
    assert "Added" not in text and "Dropped" not in text
    assert measure_page_fill(pdf) < UNDERFILL_FRACTION
