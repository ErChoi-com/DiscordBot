"""Build a resume PDF tailored to one posting, outside a Discord command.

The steps the .resumebuild handler runs (handlers.handle_resume): rewrite ->
compile -> LLM compile repair -> structured page fit -> condense. Used by
scripts/build_resume_pdf.py and by the apply queue, which builds a posting's
resume the first time the applying agent opens it (services.apply_endpoint).
Blocking and slow (about a minute, LLM calls included): run it off the loop.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from config import load_config
from services.resumes.configkey import load_gemini_settings
from services.resumes.listing import (
    JobContext,
    condense_latex_if_overflowing,
    fit_structured_to_pages,
    generate_resume_rewrite,
    repair_latex_until_compiles,
)
from services.resumes.resume import compile_latex_to_pdf
from services.resumes.tex_lint import LintReport, lint_resume

PROFILES = Path(__file__).resolve().parent / "resumes_cache"
_NAME_LINE = re.compile(r"^\s*-?\s*Name:\s*(.+?)\s*$", re.M)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def resume_kit(profile: str) -> dict[str, str]:
    """What an outside agent needs to tailor this profile's resume itself: the
    LaTeX template (also the canonical resume) and the rewrite rules the bot's
    own writer follows. Never the applicant's baseinfo.txt: this reaches the
    public apply queue. "" for each file the profile lacks."""
    folder = PROFILES / profile
    return {"template_tex": _read(folder / "template.tex"),
            "rules": _read(folder / "instructions.txt")}


def lint(profile: str, latex: str, title: str = "") -> LintReport:
    """Compile an outside agent's tailored `latex` the way this profile's own
    builds compile, and report what is wrong with it (tex_lint). Blocking:
    a compile, and a second for the text-area probe."""
    config = load_config()
    template = PROFILES / profile / "template.tex"
    log_path = config.resume_cache_dir / "compile_logs" / f"{profile}.lint.log"

    def compile_fn(document: str) -> Any:
        return compile_latex_to_pdf(document, title or "resume", template, log_path, config.resume_normalize_json_latex)

    return lint_resume(latex, compile_fn)


def resume_file_name(profile: str) -> str:
    """"First_Last_Resume.pdf" from the profile's "Name:" fact, else "Resume.pdf"."""
    try:
        found = _NAME_LINE.search((PROFILES / profile / "baseinfo.txt").read_text(encoding="utf-8"))
    except OSError:
        found = None
    name = re.sub(r"[^A-Za-z0-9]+", "_", found.group(1)).strip("_") if found else ""
    return f"{name}_Resume.pdf" if name else "Resume.pdf"


def build(url: str, profile: str, mode: str, out_dir: Path, name: str, title: str) -> dict:
    config = load_config()
    settings = load_gemini_settings(config)
    profile_dir = PROFILES / profile
    template = profile_dir / "template.tex"
    log_path = config.resume_cache_dir / "compile_logs" / f"{profile}.log"
    job = JobContext(title=title or url, posting_url=url, apply_url=url, source_message=title or url)
    result = generate_resume_rewrite(
        settings, job, None, [profile_dir / "baseinfo.txt"], [profile_dir / "instructions.txt"], template,
        aggressive=mode in ("aggressive", "strong"), strong_aggressive=mode == "strong")
    if result.status != "ok" or not result.latex_document:
        return {"status": "error", "message": f"rewrite: {result.message}"}
    job_title = (result.scraped_job.title if result.scraped_job else None) or job.title

    def recompile(latex: str):
        return compile_latex_to_pdf(latex, job_title, template, log_path, config.resume_normalize_json_latex)

    latex = result.latex_document
    compiled = recompile(latex)
    if compiled.status == "error" and compiled.log_excerpt:
        repaired, compiled, provider, _rounds = repair_latex_until_compiles(latex, compiled, settings, recompile)
        if provider:
            latex = repaired
    if compiled.status == "ok" and result.refit is not None:
        latex, compiled, _shed = fit_structured_to_pages(latex, compiled, config.resume_max_pages, result.refit, recompile)
    if compiled.status == "ok":
        condensed, compiled, provider = condense_latex_if_overflowing(
            latex, compiled, config.resume_max_pages, settings, recompile)
        if provider:
            latex = condensed
    if compiled.status != "ok" or not compiled.pdf_bytes:
        return {"status": "error", "message": f"compile: {compiled.message}"}
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / name
    pdf.write_bytes(compiled.pdf_bytes)
    (out_dir / "resume.tex").write_text(latex, encoding="utf-8")
    return {"status": "ok", "pdf": str(pdf), "pages": getattr(compiled, "page_count", None),
            "provider": result.used_provider, "title": job_title,
            "company": result.scraped_job.company if result.scraped_job else None,
            "location": result.scraped_job.location if result.scraped_job else None,
            "description": result.scraped_job.description if result.scraped_job else ""}
