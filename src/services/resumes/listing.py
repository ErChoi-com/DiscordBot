from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from . import providers, resume_auditor, resume_writer, revisions
from .configkey import GeminiSettings
from .posting_scrape import (  # noqa: F401  (re-exported: callers import these from listing)
    PostingRateLimitedError,
    PostingUnavailableError,
    SCRAPE_TELEMETRY_PATH,
    ScrapedJobPosting,
    _DIRECT_API_SCRAPERS,
    _extract_ashby_job_ref,
    _extract_greenhouse_job_ref,
    _extract_lever_posting_ref,
    _extract_linkedin_job_id,
    _extract_workday_job_ref,
    _fallback_scrape_job_posting_with_job_service,
    _fetch_page_impersonated,
    _get_with_retry,
    _greenhouse_job_refs,
    _read_dotenv_value,
    _record_scrape_outcome,
    _redirected_off_posting,
    _scrape_glassdoor_job_posting_with_graph,
    _scrape_linkedin_job_posting_with_guest_api,
    clean_title,
    extract_first_url,
    extract_message_lines,
    normalize_space,
    scrape_job_posting,
    scrape_job_posting_direct,
)
from .providers import (  # noqa: F401  (re-exported: callers import these from listing)
    PROVIDER_COOLDOWN_SECONDS,
    ResumeProviderCandidate,
    _PROVIDER_COOLDOWN_UNTIL,
    _iter_provider_responses,
    _provider_switch_candidates,
    _truncate_prompt_for_provider,
    generate_validated_with_providers,
)
from .page_fit import (  # noqa: F401  (re-exported: callers import these from listing)
    FULL_SLACK_PT,
    GROW_STEPS,
    LAYOUT_FIT_COMPILES,
    LAYOUT_FIT_RANGE,
    MAX_PAGE_FILL,
    SHED_STEPS,
    SPREAD_GAP_SHARES,
    SPREAD_LINESPREADS,
    SPREAD_MAX_SECTION_GAP_PT,
    SPREAD_SLACK_PT,
    SPREAD_TARGET_FILL,
    UNDERFILL_FRACTION,
    _LIVE_SECTION_LINE,
    _fit_by_layout,
    _fit_structured_to_pages,
    _fits_pages,
    _fmt_fill,
    _last_page,
    _report_pdf_read_failure,
    fill_targets,
    fit_structured_to_pages,
    measure_page_fill,
    spread_to_fill,
)
from .latex_repair import (  # noqa: F401  (re-exported: callers import these from listing)
    _generate_fixed_latex_with_providers,
    build_latex_condense_prompt,
    build_latex_repair_prompt,
    condense_latex_if_overflowing,
    repair_latex_until_compiles,
    repair_latex_with_llm,
)
from .resume import TEMPLATE_PATH, extract_latex_document, read_resume_template
from .structured import (
    TemplateCatalog,
    printed_skills,
    render_structured_resume,
    structured_refit,
    _build_user_request_block,
    _extract_jd_tools,
    build_structured_prompt,
    excerpt_job_description,
    gather_rewritten_bullet_text,
    load_structured_profile,
    THIN_JOB_DESCRIPTION_CHARS,
    usable_job_description_chars,
)


DEFAULT_BASEINFO_PATH = Path(__file__).resolve().parent / "resumes_cache" / "baseinfo.txt"
DEFAULT_INSTRUCTIONS_PATH = Path(__file__).resolve().parent / "resumes_cache" / "instructions.txt"


@dataclass(slots=True)
class JobContext:
    title: str
    posting_url: str
    apply_url: str | None
    source_message: str


@dataclass(slots=True)
class ResumeRewriteResult:
    status: str
    message: str
    rewritten_resume: str | None = None
    prompt_preview: str | None = None
    scraped_job: ScrapedJobPosting | None = None
    used_cache_name: str | None = None
    latex_document: str | None = None
    used_provider: str | None = None
    # Structured builds only: re-render the SAME selection with `k` fewer
    # visible bullets (negative k: more) and no LLM call, returning
    # (latex, bullets_removed). See fit_structured_to_pages.
    refit: Callable[[int], tuple[str, int]] | None = None
    # Structured builds only: the writer's decisions as the auditor left them,
    # recorded with the posted PDF so a reply to it can revise this draft.
    selection: Any = None


def load_baseinfo_text(extra_paths: list[Path] | None = None) -> str:
    candidates = list(extra_paths or []) + [DEFAULT_BASEINFO_PATH]
    sections: list[str] = []
    for path in candidates:
        if not path.exists() or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if text:
            if path.name == "baseinfo.txt":
                sections.append(f"<context>\n{text}\n</context>")
            else:
                sections.append(text)
    return "\n\n".join(sections)


def load_supporting_prompt_context(
    extra_paths: list[Path] | None = None,
    template_path: Path = TEMPLATE_PATH,
) -> str:
    candidates = list(extra_paths or []) + [DEFAULT_INSTRUCTIONS_PATH]
    sections: list[str] = []
    for path in candidates:
        if not path.exists() or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if text:
            if path.name == "instructions.txt":
                sections.append(f"<instructions>\n{text}\n</instructions>")
            else:
                sections.append(text)

    template_text = read_resume_template(template_path).strip() if template_path.exists() else ""
    if template_text:
        sections.append(f"<template>\n{template_text}\n</template>")

    return "\n\n".join(sections)


def build_resume_rewrite_prompt(
    job: JobContext,
    scraped_job: ScrapedJobPosting,
    baseinfo: str,
    supporting_context: str,
    user_directive: str = "",
) -> str:
    highlights = "\n".join(f"- {line}" for line in scraped_job.highlights[:10]) or "- No specific highlights parsed"
    company_text = scraped_job.company or "Unknown company"
    location_text = scraped_job.location or "Unknown location"
    # Most profiles are legacy (non-structured), so without this the ``(...)``
    # argument would be accepted and silently do nothing for nearly everyone.
    directive_section = _build_user_request_block(user_directive, "a compilable LaTeX document as <output_format> specifies")

    return (
        "<task>\n"
        "Tailor the resume for the job in <input>. Only use facts present in <context> — do not invent achievements, employers, dates, certifications, or technologies. Follow the structure and style of <template> exactly.\n"
        "Where sections or bullets are irrelevant to the listing, comment them out using % for single lines or \\begin{comment}...\\end{comment} for multi-line blocks. Where commented-out sections are relevant, uncomment them. Only include content that meaningfully matches the role.\n"
        "</task>\n\n"
        "<input>\n"
        "Job metadata:\n"
        f"- Requested title: {job.title}\n"
        f"- Posting URL: {job.posting_url}\n"
        f"- Page title: {scraped_job.title}\n"
        f"- Company: {company_text}\n"
        f"- Location: {location_text}\n\n"
        "Job highlights:\n"
        f"{highlights}\n\n"
        "Job description excerpt:\n"
        f"{excerpt_job_description(scraped_job.description)}\n"
        "</input>\n\n"
        f"{baseinfo or '<context>No baseinfo content available.</context>'}\n\n"
        f"{supporting_context or '<instructions>No additional instructions provided.</instructions>'}\n\n"
        f"{directive_section}"
        "<output_format>\n"
        "1. rewritten_tex: a complete compilable standalone LaTeX document that follows template.tex.\n"
        "2. Append exactly one <latex>...</latex> block containing the same rewritten_tex document.\n"
        "3. Write concisely — do not pad bullets, summaries, or descriptions. Every line must earn its place or the PDF will overflow.\n"
        "4. PROSE QUALITY — every bullet must read as one coherent sentence a human editor would sign off on:\n"
        "   - Lead with a strong past-tense verb and keep one idea per bullet; tie each named tool to the specific thing it did rather than chaining names ('pipeline using Kafka using Python' and 'to serve as X, serving as Y' are forbidden shapes).\n"
        "   - Use 'using' at most once per bullet, and vary sentence structure across bullets so consecutive bullets never share the same shape or opening verb.\n"
        "   - Keep each metric attached to work that could plausibly have produced it, and never end a bullet with a vague gerund tail (', ensuring reliability and performance') — state a concrete outcome or stop at the fact.\n"
        "   - Calibrate credit to <context>: solo-ownership verbs (Owned, Led, Spearheaded, Directed) only where the background states individual ownership or leadership; otherwise open with an active collaborative verb (Built, Developed, Engineered, Co-led). Where the background states a scope fact (team size, user base, live operation), state it early in the bullet — scope before tool names.\n"
        "   - ADOPT THE LISTING'S LANGUAGE wherever it truthfully describes the work: mirror the posting's exact terminology and functional vocabulary, aiming for every bullet to carry at least one listing term. Spread DIFFERENT terms across bullets rather than repeating one, and never claim a named tool, system, or certification absent from <context>.\n"
        "   - Read each rewritten bullet back to itself: if any clause would make a domain expert wince or a recruiter stumble, restructure the sentence around its strongest fact before returning.\n"
        "5. LaTeX comment environments use \\begin{comment}...\\end{comment} to close — NEVER </comment> (that is an HTML closing tag and will cause a fatal pdflatex error).\n"
        "6. STRICTLY FORBIDDEN IN OUTPUT (examples):\n"
        "   - Adding non-template sections such as 'Summary', 'Objective', or standalone 'Contact Information'.\n"
        "   - Placeholder identity/contact text such as '[Insert Address]', '[Insert Phone Number]', 'example.com', or dummy numbers.\n"
        "   - Replacing real candidate details with fake identities (for example 'John Doe').\n"
        "   - HTML tags in LaTeX output (for example </comment>, </ul>, </li>).\n"
        "   - Unsupported domain claims/terms not grounded in baseinfo (for example power systems hardware, SCADA, HVAC, substation work).\n"
        "7. If any forbidden pattern appears, regenerate before returning.\n"
        "</output_format>"
    )


def _within_allowance(allowance: Any, feature: str) -> bool:
    """Whether an optional model call is inside the caller's quota share.

    `None` means no quota applies (the owner, a scheduled job, a direct API
    caller), so every pass runs -- the quota system must never change what
    happens when nobody has configured one.
    """
    return allowance is None or bool(allowance.permits(feature))


def _apply_mode(catalog: TemplateCatalog, aggressive: bool, strong_aggressive: bool) -> None:
    """Set the mode on the catalog before the prompt is built and before
    rendering, so both stay in sync (see structured._effective_render_config).
    Aggressive never touches number/employer/title/date/certification
    grounding, only the style/conservatism guards; strong-aggressive is a
    superset that fabricates all content from the JD."""
    if strong_aggressive:
        catalog.render_config.strong_aggressive = True
        catalog.render_config.aggressive = True
    elif aggressive:
        catalog.render_config.aggressive = True


def _audit_selection(
    settings: GeminiSettings,
    catalog: TemplateCatalog,
    written: resume_writer.WrittenSelection,
    job: JobContext,
    scraped_job: ScrapedJobPosting,
    client_factory: Callable[[str], Any] | None,
    user_directive: str,
    plan: resume_auditor.AuditPlan,
) -> resume_auditor.ResumeAudit:
    """The auditor's pass over the writer's selection, and over the
    model-written Skills section when there is one.

    Cached selections are audited too: they are model output. A deterministic
    render carries no rewrites, and no provider answered for it, so there is
    nothing to audit and no one to ask.

    The fabrication check is not time-budgeted: in modes that check it this is
    the only guard against invented claims, and skipping it shipped a
    fabricated plant dashboard (2026-09-15). Provider calls have hard
    deadlines. Past the budget _audit_plan drops the polish checks: entry
    fit, figures and filler.
    """
    if written.deterministic:
        return resume_auditor.ResumeAudit("disabled", resume_auditor.AuditPlan(False, False, False, False))
    return resume_auditor.run_resume_audit(
        settings, catalog, written.selection, plan, job.title, scraped_job.description or "",
        client_factory, user_directive,
    )


def _audit_plan(catalog: TemplateCatalog, allowance: Any, over_budget: bool) -> resume_auditor.AuditPlan:
    """The checks this build asks for; past the time budget, fabrication only."""
    plan = resume_auditor.plan_for(catalog, lambda feature: _within_allowance(allowance, feature))
    return replace(plan, entry_fit=False, figures=False, filler=False, wording=False) if over_budget else plan


def _rewrite_skills(
    settings: GeminiSettings,
    catalog: TemplateCatalog,
    written: resume_writer.WrittenSelection,
    job: JobContext,
    scraped_job: ScrapedJobPosting,
    client_factory: Callable[[str], Any] | None,
    *,
    cache_mode: str,
    jd_tools: tuple[str, ...],
) -> tuple[str, dict[str, list[str]] | None]:
    """Strong-aggressive's Skills section writer.

    Audited in code (normalize_skills_rewrite_payload keeps only owned
    skills), not by the auditor: that grounding_audit flag exempts aggressive
    modes from anti-fabrication checks, and this pass IS the anti-fabrication
    guard for the skills section. jd_tools is passed through so its stricter
    "owned skills only" validation keeps the deterministic path's sanctioned
    JD-tool injection (structured._extract_jd_tools).

    It has its own cache entry (the mode suffix keeps it apart from the
    selection cache), so rebuilding the same listing reuses the validated
    rewrite instead of paying for a second call.
    """
    skills_cache_path = resume_writer._selection_cache_path(
        job.posting_url, catalog.header_block, scraped_job.description, mode=cache_mode + "-skills"
    )
    return resume_writer._llm_rewrite_skills(
        settings,
        catalog,
        job.title,
        scraped_job.description or "",
        gather_rewritten_bullet_text(catalog, written.selection),
        written.selection.keywords,
        client_factory,
        cache_path=skills_cache_path,
        jd_inject_tools=jd_tools,
    )


def _build_message(
    report: Any,
    written: resume_writer.WrittenSelection,
    scraped_job: ScrapedJobPosting,
    aggressive: bool,
    strong_aggressive: bool,
) -> str:
    aggressive_suffix = (
        " [strong-aggressive mode]" if strong_aggressive
        else " [aggressive mode]" if aggressive
        else ""
    )
    if written.deterministic:
        message = (
            "Structured resume rendered deterministically with extracted listing keywords "
            "(all LLM providers failed: "
            + ("; ".join(written.errors) or "none attempted")
            + ")."
        )
    elif written.provider == "cache":
        message = (
            f"Structured resume rebuilt from cached selection (providers unavailable): "
            f"{report.visible_bullet_count} bullets, "
            f"{report.tailored_bullets_used} tailored.{aggressive_suffix}"
        )
    else:
        message = (
            f"Structured resume tailored via {written.provider}: "
            f"{report.visible_bullet_count} bullets, {report.tailored_bullets_used} tailored.{aggressive_suffix}"
        )

    # Say so when there was nothing to tailor against. A scrape that returns
    # only its metadata header still produces a confident-looking "N tailored"
    # line, and without this the reader cannot tell that those rewrites were
    # steered by the job title alone.
    usable_chars = usable_job_description_chars(scraped_job.description)
    if usable_chars < THIN_JOB_DESCRIPTION_CHARS:
        message += (
            f" WARNING: the posting scrape returned only {usable_chars} characters "
            "of description, so the tailoring is based on the title alone — "
            "re-run once the listing loads, or paste the description in."
        )
    return message


def _build_summary(
    report: Any,
    written: resume_writer.WrittenSelection,
    audit: resume_auditor.ResumeAudit,
    skills_rewrite_status: str,
    aggressive: bool,
    strong_aggressive: bool,
) -> dict[str, Any]:
    # A claim the auditor left standing is reported in its status, never
    # added to canonical_fallbacks: only bullets it reverted fell back.
    return {
        "mode": "structured",
        "rewrite_scope": report.rewrite_scope,
        "visible_entries": report.visible_entries,
        "hidden_entries": report.hidden_entries,
        "visible_bullet_count": report.visible_bullet_count,
        "tailored_bullets_used": report.tailored_bullets_used,
        "canonical_fallbacks": report.canonical_fallbacks + audit.grounding_flagged,
        **resume_auditor.describe(audit),
        "skills_rewrite": skills_rewrite_status,
        "excluded_entries": report.excluded_entries,
        "ignored_exclusions": report.ignored_exclusions,
        "domain_gated_entries": report.domain_gated_entries,
        "header_tech_applied": report.header_tech_applied,
        "header_tech_rejected": report.header_tech_rejected,
        "fidelity_findings": report.fidelity_findings,
        "keywords": written.selection.keywords,
        "core_work": written.selection.core_work,
        "deterministic_fallback": written.deterministic,
        "provider_errors": written.errors,
        "aggressive": aggressive,
        "strong_aggressive": strong_aggressive,
    }


def _record_build(
    job: JobContext,
    report: Any,
    written: resume_writer.WrittenSelection,
    audit: resume_auditor.ResumeAudit,
    skills_rewrite_status: str,
) -> None:
    resume_writer._append_structured_telemetry(
        {
            "ts": round(time.time(), 1),
            "title": job.title[:120],
            "url": job.posting_url,
            "provider": written.provider or ("deterministic" if written.deterministic else None),
            "bullets": report.visible_bullet_count,
            "tailored": report.tailored_bullets_used,
            "fallback_count": len(report.canonical_fallbacks),
            "fallback_reasons": report.canonical_fallbacks,
            "fidelity_count": len(report.fidelity_findings),
            "header_tech_applied": len(report.header_tech_applied),
            **resume_auditor.describe(audit),
            "skills_rewrite": skills_rewrite_status,
            "deterministic": written.deterministic,
            "provider_error_count": len(written.errors),
        }
    )


def _generate_structured_rewrite(
    settings: GeminiSettings,
    job: JobContext,
    scraped_job: ScrapedJobPosting,
    catalog: Any,
    client_factory: Callable[[str], Any] | None,
    aggressive: bool = False,
    strong_aggressive: bool = False,
    user_directive: str = "",
    allowance: Any = None,
    revise_from: dict[str, Any] | None = None,
) -> ResumeRewriteResult:
    """Structured pipeline: the writer returns JSON decisions, the auditor
    checks them, Python renders LaTeX.

    1. Writer (resume_writer.write_selection): degrades to a cached selection
       and then to a deterministic render, so a resume is always produced.
    2. Auditor (resume_auditor): one call for fabrication, filler, figures and
       entry fit, as the mode asks.
    3. Strong-aggressive only: the Skills section writer, audited in code.
    4. Render, fitted to the page by structured_refit.

    `user_directive` is the caller's free-form ``(...)`` steer, passed to the
    writer and the figures check as a request honoured only within the rules.
    With `revise_from` (a posted build's draft, see revisions) the writer edits
    that draft as the directive asks instead of writing a new one.
    """
    build_started = time.monotonic()
    _apply_mode(catalog, aggressive, strong_aggressive)
    job_text = f"{job.title}\n{scraped_job.title}\n{scraped_job.description}"
    prompt = build_structured_prompt(
        job_title=job.title,
        job_description=scraped_job.description,
        job_highlights=scraped_job.highlights,
        catalog=catalog,
        extra_guidance=catalog.guidance,
        user_directive=user_directive,
    )
    if revise_from is not None:
        prompt += revisions.revision_prompt_block(revise_from, user_directive)

    # Keyed by listing URL + the profile's name/contact block (profile-unique)
    # + the scraped description, so a reposted/edited listing never reuses a
    # selection made against the old text.
    cache_mode = resume_writer.selection_cache_mode(aggressive, strong_aggressive, user_directive)
    if revise_from is not None:
        # A revision is keyed by the draft it edits too: the same request on
        # another draft is another answer.
        cache_mode += "-revise-" + hashlib.sha256(json.dumps(revise_from, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    cache_path = resume_writer._selection_cache_path(
        job.posting_url, catalog.header_block, scraped_job.description, mode=cache_mode
    )
    written = resume_writer.write_selection(
        settings, catalog, prompt, client_factory,
        cache_path=cache_path, job_text=job_text, strong_aggressive=strong_aggressive,
    )
    jd_tools = (
        tuple(_extract_jd_tools(job_text, catalog.skill_anchors))
        if catalog.render_config.aggressive
        else ()
    )
    skills_rewrite_status = "disabled"
    llm_rewritten_skills: dict[str, list[str]] | None = None
    if (
        (catalog.render_config.strong_aggressive
         or (LLM_SKILLS_IN_AGGRESSIVE and catalog.render_config.aggressive))
        and not written.deterministic
        and _within_allowance(allowance, "skills_rewrite")
        and time.monotonic() - build_started < OPTIONAL_PASS_TIME_BUDGET_SECONDS
    ):
        skills_rewrite_status, llm_rewritten_skills = _rewrite_skills(
            settings, catalog, written, job, scraped_job, client_factory,
            cache_mode=cache_mode, jd_tools=jd_tools,
        )
    # The skills writer runs before the auditor so one auditor call checks
    # both the bullets and the Skills lines as they will print (the render
    # injects listing tools and refills short lines after any model's turn).
    plan = _audit_plan(catalog, allowance, time.monotonic() - build_started >= OPTIONAL_PASS_TIME_BUDGET_SECONDS)
    if plan.any and catalog.render_config.aggressive:
        preview, _ = render_structured_resume(
            catalog, written.selection, jd_tools, jd_text=scraped_job.description or "",
            llm_rewritten_skills=llm_rewritten_skills,
        )
        plan = replace(plan, skills=printed_skills(preview) or None)
    audit = _audit_selection(settings, catalog, written, job, scraped_job, client_factory, user_directive, plan)

    latex_document, report, refit = structured_refit(
        catalog,
        written.selection,
        jd_tools,
        jd_text=scraped_job.description or "",
        llm_domain_gated=audit.gated,
        llm_rewritten_skills=llm_rewritten_skills,
        skills_vetoed=audit.skills_removed,
    )
    summary =_build_summary(report, written, audit, skills_rewrite_status, aggressive, strong_aggressive)
    _record_build(job, report, written, audit, skills_rewrite_status)

    return ResumeRewriteResult(
        status="ok",
        message=_build_message(report, written, scraped_job, aggressive, strong_aggressive),
        rewritten_resume=json.dumps(summary, indent=2, ensure_ascii=True),
        prompt_preview=prompt[:500],
        scraped_job=scraped_job,
        latex_document=latex_document,
        used_provider=written.provider,
        refit=refit,
        selection=written.selection,
    )


_TEMPLATE_PLACEHOLDER = re.compile(
    r"\b(Job Title|Project Title|Company Name|Your Name|School Name|City, ST|Month Year)\b|\{(Company|School)\}")


def _template_placeholders(template_text: str) -> list[str]:
    """Every sample-template placeholder on live (uncommented) template lines."""
    found: list[str] = []
    for line in template_text.splitlines():
        live = re.split(r"(?<!\\)%", line, maxsplit=1)[0]
        found += [match.group(0) for match in _TEMPLATE_PLACEHOLDER.finditer(live)]
    return found


def posting_from_listing_message(job: JobContext) -> ScrapedJobPosting | None:
    """A minimal posting built from the Discord listing when the page cannot
    be loaded: its title line plus any other message text, links removed."""
    title = normalize_space(job.title)
    if not title:
        return None
    lines = [
        # The "[Oracle/Fa Evmr ...]" routing tag named a vendor the model then wrote in as a skill.
        normalize_space(re.sub(r"https?://\S+|^\s*\[[^\]]*\]", "", line))
        for line in (job.source_message or "").splitlines()
    ]
    body = "\n".join(line for line in lines if line and line != title)
    return ScrapedJobPosting(
        title=title,
        company=None,
        location=None,
        description=f"Title: {title}\n{body}".strip(),
        highlights=[],
        source_url=job.posting_url,
    )


def generate_resume_rewrite(
    settings: GeminiSettings,
    job: JobContext,
    cache_name: str | None,
    baseinfo_paths: list[Path] | None = None,
    support_paths: list[Path] | None = None,
    template_path: Path = TEMPLATE_PATH,
    scraper: Callable[[str], ScrapedJobPosting] | None = None,
    client_factory: Callable[[str], Any] | None = None,
    aggressive: bool = False,
    strong_aggressive: bool = False,
    user_directive: str = "",
    allowance: Any = None,
    revise_from: dict[str, Any] | None = None,
) -> ResumeRewriteResult:
    try:
        template_text = read_resume_template(template_path)
    except OSError:
        template_text = None  # missing templates are handled by the paths below
    if template_text is not None and (
        "\\documentclass" not in template_text or "\\begin{document}" not in template_text
    ):
        # A saved "template" that is not a LaTeX document (one profile held a
        # pasted Lorem Ipsum web page) produced an empty PDF after spending
        # every LLM call. Say so before any of that work.
        return ResumeRewriteResult(
            status="error",
            message=(
                "Your saved resume template is not a LaTeX document (no \\documentclass / "
                "\\begin{document}). Re-upload your resume's .tex file, then run this again."
            ),
        )
    placeholders = _template_placeholders(template_text or "")
    if len(placeholders) >= 3:
        # 6 of 9 saved profiles were an unfilled sample; every build printed
        # "Job Title, Company -- City, ST" above invented bullets (2026-09-15).
        return ResumeRewriteResult(
            status="error",
            message=(
                "Your saved resume template is still the unfilled sample (it contains "
                + ", ".join(f'"{p}"' for p in list(dict.fromkeys(placeholders))[:3])
                + "). Replace those with your own jobs, projects and school, re-upload it, then run this again."
            ),
        )

    scrape = scraper or scrape_job_posting
    try:
        scraped_job = scrape(job.posting_url)
    except Exception as exc:
        # An unreachable posting used to end the build with no resume at all.
        # The Discord listing still names the role (and often company and
        # location), which is exactly what the thin-description path below
        # already tailors from and warns about.
        fallback = posting_from_listing_message(job)
        if fallback is None:
            return ResumeRewriteResult(status="error", message=f"Failed to scrape posting URL: {exc}")
        scraped_job = fallback
    else:
        # A JS-shell page "succeeds" with no description; the listing's own
        # preview text is then the better source.
        from_message = posting_from_listing_message(job)
        scraped_body = scraped_job.description.partition("Description:")[2].strip()
        if from_message is not None and len(from_message.description) > len(scraped_body) + 150:
            scraped_job = replace(scraped_job, description=f"{scraped_job.description}\n{from_message.description}")

    # Profiles whose template uses the % [category] convention get the
    # structured pipeline: the LLM only returns JSON decisions and the LaTeX is
    # rendered deterministically from template parts, so it always compiles.
    baseinfo_path = (baseinfo_paths or [DEFAULT_BASEINFO_PATH])[0]
    catalog = load_structured_profile(template_path, baseinfo_path)
    if catalog is not None:
        return _generate_structured_rewrite(
            settings,
            job,
            scraped_job,
            catalog,
            client_factory,
            aggressive=aggressive,
            strong_aggressive=strong_aggressive,
            user_directive=user_directive,
            allowance=allowance,
            revise_from=revise_from,
        )

    baseinfo = load_baseinfo_text(baseinfo_paths)
    supporting_context = load_supporting_prompt_context(support_paths, template_path=template_path)
    prompt = build_resume_rewrite_prompt(
        job, scraped_job, baseinfo, supporting_context, user_directive
    )

    provider_errors: list[str] = []
    text = ""
    used_provider: str | None = None

    # Context caching is Gemini-only; the iterator suppresses cache_name for
    # providers that do not support cachedContents to avoid silent failures.
    for provider_name, text in providers._iter_provider_responses(
        settings,
        prompt,
        client_factory,
        cache_name=cache_name,
        errors=provider_errors,
    ):
        # Validate LaTeX extraction before committing to this provider.
        # Some models return non-empty text that contains no valid LaTeX document
        # (e.g. a refusal, a truncated response, or a plain-text resume). Fall
        # through to the next provider in that case rather than returning
        # latex_document=None to the caller.
        _candidate: str | None = None
        try:
            _parsed_check = json.loads(text)
            if isinstance(_parsed_check, dict):
                for _key in ("rewritten_tex", "latex", "latex_document"):
                    _val = _parsed_check.get(_key)
                    if isinstance(_val, str) and "\\documentclass" in _val and "\\end{document}" in _val:
                        _candidate = _val.strip()
                        break
        except json.JSONDecodeError:
            pass
        if _candidate is None:
            _candidate = extract_latex_document(text)
        if _candidate is not None:
            used_provider = provider_name
            break
        provider_errors.append(f"{provider_name}: response contained no valid LaTeX document")

    # Not `if not text`: when every provider answered without a LaTeX document,
    # text holds the last refusal and would pass as an ok result with no resume.
    if used_provider is None:
        details = "; ".join(provider_errors) if provider_errors else "No providers attempted"
        return ResumeRewriteResult(
            status="error",
            message=f"All resume providers failed: {details}",
            prompt_preview=prompt[:500],
            scraped_job=scraped_job,
            used_cache_name=cache_name,
        )

    parsed_payload: dict[str, Any] | None = None

    # Keep response machine-readable when possible.
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            parsed_payload = parsed
        pretty_text = json.dumps(parsed, indent=2, ensure_ascii=True)
    except json.JSONDecodeError:
        pretty_text = text

    latex_document: str | None = None
    if parsed_payload is not None:
        for key in ("rewritten_tex", "latex", "latex_document"):
            value = parsed_payload.get(key)
            if not isinstance(value, str):
                continue
            candidate = value.strip()
            if "\\documentclass" in candidate and "\\end{document}" in candidate:
                latex_document = candidate
                break
    if latex_document is None:
        latex_document = extract_latex_document(text)

    return ResumeRewriteResult(
        status="ok",
        message=f"Generated tailored resume content from job posting context via {used_provider or 'unknown provider'}.",
        rewritten_resume=pretty_text,
        prompt_preview=prompt[:500],
        scraped_job=scraped_job,
        used_cache_name=cache_name,
        latex_document=latex_document,
        used_provider=used_provider or None,
    )


#: Seconds into a build after which the optional LLM passes (grounding and
#: domain-fit audits, metric injection, skills rewrite) are skipped, exactly as
#: when their providers fail. A build on fallback providers (300s timeouts)
#: took 31 minutes end to end (2026-09-14).
OPTIONAL_PASS_TIME_BUDGET_SECONDS = 180

#: RESUME_LLM_SKILLS=1: aggressive mode's Skills section from the skills
#: writer and the auditor (owned skills plus the listing's tools only), as
#: strong mode does, instead of the deterministic reorder. A trial switch.
LLM_SKILLS_IN_AGGRESSIVE = os.getenv("RESUME_LLM_SKILLS", "0").strip() == "1"


def extract_job_urls(lines: list[str], message_content: str) -> tuple[str | None, str | None]:
    posting_url: str | None = None
    apply_url: str | None = None

    for line in lines[1:]:
        lowered = line.lower()
        if lowered.startswith("apply:"):
            apply_url = apply_url or extract_first_url(line)
            continue
        posting_url = posting_url or extract_first_url(line)

    return posting_url or extract_first_url(message_content), apply_url


def extract_job_context_from_message(message_content: str) -> JobContext | None:
    lines = extract_message_lines(message_content)
    if not lines:
        return None

    posting_url, apply_url = extract_job_urls(lines, message_content)
    # A bare link is not a title: a pasted LinkedIn profile URL was built
    # against as a job named "https://www.linkedin.com/in/..." (2026-09-15).
    title = next((line for line in lines if not re.fullmatch(r"<?https?://\S+>?", line.strip())), None)
    if posting_url is None or title is None:
        return None

    return JobContext(
        title=clean_title(title),
        posting_url=posting_url,
        apply_url=apply_url,
        source_message=message_content.strip(),
    )