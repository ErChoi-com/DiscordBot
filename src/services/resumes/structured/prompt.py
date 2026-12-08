"""The writer prompt: build_structured_prompt, the user's directive block,
and the per-entry scope and metric menus it offers the model.
"""

from __future__ import annotations

import json
import re

from .catalog import MATH_SPAN_PATTERN, MENU_CLAUSE_BREAK_PATTERN, MENU_LEADING_CONJUNCTION_PATTERN, MENU_NUMBER_PATTERN, MENU_UNIT_SUFFIX_PATTERN, METRIC_CATEGORY_LABEL_PATTERN, TemplateCatalog, TemplateEntry, _effective_render_config
from .jd_text import excerpt_job_description, strip_listing_plumbing
from .jd_tools import _courses_from_tail, _extract_jd_tools
from .listing_keywords import extract_listing_keywords
from .bullet_text import _whole_token_search
from .consistency import MAX_BOLD_TERM_BULLETS


# Hard ceiling on a free-form directive at the prompt layer. The Discord
# handler already clamps, but CLI entry points (scripts/e2e_pipeline.py) pass argv
# straight through, so the guarantee has to live where the prompt is actually assembled.
MAX_USER_DIRECTIVE_CHARS = 600


def _build_user_request_block(user_directive: str, output_contract: str) -> str:
    """Render a caller's free-form steer as a sanitised, top-priority block.

    The person typing the directive is the one who will send the document,
    so it outranks the durable profile guidance and every style, length,
    ranking and figure rule. Only truth and ``output_contract`` (the format
    the caller parses) outrank it, and the validators enforce truth anyway.

    Angle brackets are stripped, not escaped: the directive is interpolated
    between real prompt tags, so a directive containing "</user_request>" would
    otherwise close the block early and let the text that follows read as
    top-level instructions, outside the truth guard. Returns "" for an empty
    directive so no block is emitted.
    """
    text = " ".join(str(user_directive or "").replace("<", " ").replace(">", " ").split())
    if not text:
        return ""
    text = text[:MAX_USER_DIRECTIVE_CHARS]
    return (
        "\n<user_request>\n"
        "HIGHEST PRIORITY: a direct instruction from the person who will send\n"
        "this document. It overrides the profile_guidance block and every style, length,\n"
        "selection, ordering, emphasis and figure rule below; where they conflict,\n"
        "follow the request. Only two things outrank it: truth (never invent an\n"
        "employer, title, date, certification or tool the rules forbid) and\n"
        f"{output_contract}.\n"
        f"{text}\n"
        "</user_request>\n"
    )


def build_structured_prompt(
    job_title: str,
    job_description: str,
    job_highlights: list[str],
    catalog: TemplateCatalog,
    extra_guidance: str = "",
    user_directive: str = "",
) -> str:
    job_description = strip_listing_plumbing(job_description)
    job_highlights = [line for line in map(strip_listing_plumbing, job_highlights) if line]
    highlight_lines = "\n".join(f"- {line}" for line in job_highlights[:10]) or "- (none parsed)"

    # Read every render_config field through the aggressive-mode scaler so the
    # prompt's own notes (rewrite scope, anchor-boundary wording) match what
    # the validator will actually allow — otherwise the model stays
    # conservative out of habit even after the guardrails loosen.
    render_config = _effective_render_config(catalog.render_config)
    scope = render_config.rewrite_scope
    if scope == "selection":
        rewrite_scope_note = (
            "13. THIS PROFILE RENDERS ALL BULLET TEXT CANONICALLY: your 'bullets' values\n"
            "    are ignored, so return an empty object for 'bullets' and spend your\n"
            "    effort on ranking, bullet_order, weak_bullets, exclude, and keywords\n"
            "    instead.\n"
        )
    elif scope == "limited":
        rewrite_scope_note = (
            f"13. REWRITE BUDGET: only the first {render_config.limited_rewrite_bullets}\n"
            "    bullets of the final document use your rewrites — everything after\n"
            "    renders canonically. Concentrate your best rewrites in the entries you\n"
            "    rank most relevant; skip rewriting bullets that will fall outside the\n"
            "    budget.\n"
        )
    else:
        rewrite_scope_note = ""

    jd_inject_tools = (
        _extract_jd_tools(job_description, catalog.skill_anchors)
        if render_config.aggressive
        else []
    )

    entry_blocks: list[str] = []
    for entry in catalog.entries:
        if render_config.strong_aggressive:
            block = (
                f'entry_id: {entry.entry_id}\n'
                f'  section: {entry.section}\n'
                f'  title: {entry.title}\n'
                f'  bullet_count: {len(entry.bullets)}  (write EXACTLY this many NEW\n'
                f'  bullets. A shorter list is allowed ONLY as the depth trade described\n'
                f'  below — every slot you leave unwritten is blank space on the page)\n'
                f'  NOTE: Ignore canonical content. Write new bullets entirely from the\n'
                f'  JD, as if this candidate performed that work here.'
            )
        else:
            bullet_lines = "\n".join(
                f'    "{index}": {json.dumps(bullet)}' for index, bullet in enumerate(entry.bullets)
            )
            block = (
                f'entry_id: {entry.entry_id}\n'
                f'  section: {entry.section}\n'
                f'  title: {entry.title}\n'
                f'  canonical bullets:\n{bullet_lines}'
            )
            background_parts = [
                catalog.baseinfo_blocks[tag]
                for tag in entry.categories
                if tag in catalog.baseinfo_blocks
            ]
            background = "\n".join(dict.fromkeys(background_parts))
            scope_menu = _entry_scope_menu(entry, background)
            # Scope lines appear once, in their own menu below; bare "Notes:" is noise.
            shown = [
                line for line in background.splitlines()
                if line.strip().lower() != "notes:"
                and not any(line.strip().endswith(item) for item in scope_menu)
            ]
            # Field labels are explained once in the <resume_entries> legend;
            # repeating the explanation under every entry cost ~3k characters
            # on a 12-entry profile and told the model nothing new.
            if shown:
                indented = "\n".join(f"    {line}" for line in shown)
                block += f"\n  verified background:\n{indented}"
            grounding = f"{' '.join(entry.bullets)} {entry.header} {background}"
            verified_tools = [
                catalog.skill_anchor_display.get(anchor, anchor)
                for anchor in catalog.skill_anchors
                if _whole_token_search(grounding, anchor)
            ]
            if verified_tools:
                block += f"\n  verified tools: {', '.join(verified_tools)}"
            if scope_menu:
                block += "\n  scope on offer:\n" + "\n".join(f"    - {item}" for item in scope_menu)
            metric_menu = _entry_metric_menu(entry, background)
            if metric_menu:
                block += "\n  metrics on offer:\n" + "\n".join(f"    - {item}" for item in metric_menu)
        entry_blocks.append(block)
    entries_text = "\n\n".join(entry_blocks)
    if render_config.strong_aggressive:
        entries_legend = ""
    else:
        entries_legend = (
            "Per entry: canonical bullets by index. 'verified background' = more TRUE\n"
            "facts, usable in any of that entry's bullets. 'verified tools' = tools\n"
            "grounded in that entry: safe to name and bold there, and the only valid\n"
            "header_tech choices. 'scope on offer' = the scale the work ran at (rule 4's\n"
            "SITUATION). 'metrics on offer' = real figures: digits exact, each kept\n"
            "tied to what it measured.\n\n"
        )

    profile_section = (
        "\n<candidate_facts>\n"
        f"{catalog.baseinfo_profile}\n"
        "</candidate_facts>\n"
        if catalog.baseinfo_profile
        else ""
    )

    # Strong-aggressive strips every entry down to title/dates and tells the
    # model to invent the rest from the JD, so it writes with no idea what this
    # candidate has actually studied — a coursework list is the one piece of
    # real background that stays true no matter which employer the bullet is
    # attributed to, and it is what lets a fabricated bullet reach for
    # "Operating Systems" rather than a subject the candidate never took.
    # Deliberately the ONLY candidate content added back in this mode: canonical
    # bullets, verified background, metric menus and per-entry tool lists all
    # stay withheld, because re-admitting them would turn the mode back into
    # normal tailoring.
    courses_section = ""
    if render_config.strong_aggressive:
        courses = _courses_from_tail(catalog.tail)
        if courses:
            courses_section = (
                "\n<candidate_courses>\n"
                "Coursework the candidate has genuinely completed. This is the only\n"
                "real background you are given: prefer these subjects when a bullet\n"
                "needs academic grounding, and never claim a subject absent here.\n"
                f"{', '.join(courses)}\n"
                "</candidate_courses>\n"
            )

    combined_guidance = extra_guidance.strip()
    if render_config.strong_aggressive:
        jd_tools = _extract_jd_tools(job_description, catalog.skill_anchors)
        jd_tools_block = ""
        if jd_tools:
            tool_list = ", ".join(jd_tools[:40])
            jd_tools_block = (
                f"\n<jd_keywords_to_inject>\n"
                f"ALL of these JD tools MUST appear in your bullets, wrapped in\n"
                f"\\textbf{{}}, with 1-3 bolded terms in a bullet. Spread them: no\n"
                f"term may be bolded in more than {MAX_BOLD_TERM_BULLETS} bullets. Past\n"
                f"that, the extra bullets are REPLACED with the candidate's own text,\n"
                f"so a term repeated down the page costs you the bullets it is in.\n"
                f"A bullet with no bolded term beats a fifth repeat of one.\n"
                f"The Skills section is rewritten automatically.\n"
                f"ONE exception: this list is extracted, not curated, so a\n"
                f"department name, job code or abbreviation can slip in. Drop an\n"
                f"entry that is not a tool, system, standard or credential — never\n"
                f"bold 'e.g' or a company name. Everything that IS one, place.\n"
                f"{tool_list}\n"
                f"</jd_keywords_to_inject>\n"
            )
        strong_aggressive_note = (
            "STRONG AGGRESSIVE MODE — FULL FABRICATION FROM JOB DESCRIPTION.\n"
            "You are writing resume bullets FROM SCRATCH to match this JD.\n"
            "The candidate's original bullet text is IRRELEVANT — ignore it.\n"
            "Use ONLY entry titles/headers (job title, company, dates) as your\n"
            "structural framework. Everything else comes from the JD.\n\n"
            "FOR EACH ENTRY:\n"
            "  1. Read the JD requirements and responsibilities.\n"
            "  2. Write NEW bullet points describing work that matches those\n"
            "     requirements, as if the candidate performed it at this employer.\n"
            "  3. Every bullet MUST contain at least one \\textbf{keyword} from the JD.\n"
            "  4. Bold ALL technology/tool names that appear in the JD.\n"
            "  5. Bullets without JD keywords will be scrapped — make every one count.\n\n"
            "KEYWORD BOLDING RULES:\n"
            "  - Bold every JD technology, tool, platform, language, framework.\n"
            "  - Aim for 1-3 bolded terms per bullet — five bolded names in one\n"
            "    sentence reads as a parts list on the rendered page.\n"
            "  - Each bolded keyword MUST also appear in the Skills section.\n\n"
            "QUALITY (survive a recruiter's 6-second skim):\n"
            "  - Each bullet: PAST-TENSE action verb → specific technical work →\n"
            "    measurable outcome. Built, Automated, Engineered — never the JD's\n"
            "    imperative present tense ('Translate', 'Refine', 'Maintain').\n"
            "  - Give EVERY entry exactly one bullet with a plausible figure (invent\n"
            "    one where the entry has none), mostly counts and units (team sizes,\n"
            "    scale numbers, latencies); at most one percentage per entry.\n"
            "  - Write as a senior professional — no student/intern language.\n"
            "  - Vary action verbs — no two bullets start the same way.\n"
            "  - Each bullet is a self-contained achievement, not a task list.\n"
            "  - Employers, titles, and dates are FIXED — never alter header content.\n"
            "  - No keyword stuffing — each term in a grammatically natural clause.\n"
            "  - Match the JD's tone: if enterprise, write enterprise; if startup, lean.\n\n"
            "COHERENCE IS MANDATORY — fabrication is not licence to be absurd.\n"
            "This mode invents the WORK; it does not invent a different person or a\n"
            "different project. Every bullet must still be plausible for the entry it\n"
            "sits under, and the page must read as ONE person's career:\n"
            "  - The entry stays what it is. A student rocketry club does not run\n"
            "    \\textbf{VPN} tunnels; a mobile robot is not tested on \\textbf{Hyper-V};\n"
            "    a course project does not deploy \\textbf{Kubernetes}. Invent work the\n"
            "    entry could credibly have contained, not work from another industry.\n"
            "  - Scope stays student/intern-sized. Invented figures are believable at\n"
            "    that scale — never company-wide claims, never '10x', never '$2M'.\n"
            "  - No equipment, certification, clearance or facility a student would\n"
            "    have no access to.\n"
            "  - A domain expert reading the bullet must not wince, and an interviewer\n"
            "    must be able to ask 'how did you do that?' without the answer being\n"
            "    obviously impossible. A claim that collapses under one question costs\n"
            "    more than the keyword it carried.\n\n"
            "DEPTH OVER BREADTH — OPTIONAL, only when it genuinely helps\n"
            "(overrides rule 1's same-number requirement and rule 7's 260-character\n"
            "guidance when used):\n"
            "  - DEFAULT: fill bullet_count for every included entry, as above.\n"
            "  - HARD FLOOR: the finished page must carry at least "
            f"{render_config.min_visible_bullets} bullets in\n"
            "    total across all included entries. Short lists that would drop the\n"
            "    page below that floor are refilled from canonical text instead — you\n"
            "    lose the tailoring rather than gaining depth, so never go under it.\n"
            "  - But when the JD is narrow, or hitting the full count would force\n"
            "    thin bullets that repeat each other, you MAY exclude entries that\n"
            "    serve this JD poorly and return FEWER bullets than bullet_count\n"
            "    (a shorter list drops the trailing slots) — then expand the\n"
            "    bullets you do write.\n"
            "  - An expanded bullet may run to ~450 characters: one dense sentence,\n"
            "    or two tightly-linked clauses, covering the requirement end-to-end —\n"
            "    what was built, with which JD tools, at what scale, to what outcome.\n"
            "  - Never pad with filler just to hit a count, and never cut real\n"
            "    coverage just to be shorter. Every JD requirement should still be\n"
            "    covered somewhere either way.\n"
        )
        combined_guidance = (
            f"{combined_guidance}\n\n{strong_aggressive_note}"
            if combined_guidance else strong_aggressive_note
        )
        if jd_tools_block:
            combined_guidance += jd_tools_block
    elif render_config.aggressive:
        jd_tools = _extract_jd_tools(job_description, catalog.skill_anchors)
        jd_tools_block = ""
        if jd_tools:
            tool_list = ", ".join(jd_tools[:25])
            jd_tools_block = (
                f"\n<jd_keywords_to_inject>\n"
                f"These terms appear in the job description but NOT in the candidate's\n"
                f"existing skills. Weave each into a bullet WHERE IT FITS NATURALLY\n"
                f"and wrap in \\textbf{{}}. Place each term in the entry whose work\n"
                f"most plausibly involves it — skip any term that has no natural home.\n"
                f"The Skills section is handled automatically; focus on bullet text.\n"
                f"{tool_list}\n"
                f"</jd_keywords_to_inject>\n"
            )
        aggressive_note = (
            "AGGRESSIVE MODE — maximize JD keyword presence in bullet text.\n"
            "Check <jd_keywords_to_inject> for terms to place. For each one,\n"
            "find a bullet whose work COULD PLAUSIBLY involve it and weave it in\n"
            "wrapped in \\textbf{}. Placement strategy:\n"
            "  - A tracking/scheduling system? → the planning or coordination bullet\n"
            "  - An operational or infrastructure system? → the running/maintaining\n"
            "    bullet (deployment for software, equipment for a lab or shop floor,\n"
            "    charting for a clinical entry, ledgers for a finance entry)\n"
            "  - A core working tool of the field? → the closest hands-on bullet\n"
            "  - A standard or credential (ISO 9001, HIPAA, GAAP, ACLS)? → the bullet\n"
            "    whose work was actually governed by it, never as decoration\n"
            "You MAY claim the candidate used a JD tool they haven't explicitly\n"
            "listed — but ONLY where it is PLAUSIBLE given the entry's actual work.\n"
            "A deployment bullet can plausibly mention \\textbf{Docker}.\n"
            "A hardware debugging bullet CANNOT plausibly mention \\textbf{ServiceNow}.\n"
            "SKIP any term that has no natural home — the Skills section is\n"
            "auto-populated with JD tools, so forced bullet placement hurts more\n"
            "than it helps.\n"
            "PRIORITY ORDER for bullet content:\n"
            "  1. NAMED THINGS — the tools, systems, platforms, instruments,\n"
            "     standards or credentials this field actually names. Every bullet\n"
            "     should name at least one. What counts depends entirely on the\n"
            "     field: Python and PostgreSQL for a developer, Epic and PACS for a\n"
            "     nurse, CATIA and GD&T for a mechanical designer, Westlaw for a\n"
            "     paralegal, QuickBooks and IFRS for an accountant, PowerSchool for\n"
            "     a teacher. Take them from <jd_keywords_to_inject>.\n"
            "  2. Concrete actions — what was actually done, in this field's own\n"
            "     verbs (built, deployed, tested; assessed, charted, triaged;\n"
            "     reconciled, audited, filed; drafted, taught, dispatched).\n"
            "  3. Measurable outcomes — metrics, percentages, efficiency gains.\n"
            "  4. Vague competency language is LAST — do NOT spend bullet space on\n"
            "     'leadership', 'communication', 'collaboration' or 'teamwork' as\n"
            "     bare assertions. This is not a rule against people-work: it is a\n"
            "     rule against unfalsifiable phrasing. Where the work genuinely WAS\n"
            "     people-work, state it concretely and it counts as content —\n"
            "     'collaborated with the team' is filler, 'led daily handover for a\n"
            "     6-nurse unit' is not.\n"
            "WHAT TO BOLD — only specific proper names, whatever the field: Python,\n"
            "  Docker, PostgreSQL, Epic, CATIA, Westlaw, QuickBooks, PowerSchool,\n"
            "  ISO 9001, ACLS. Do NOT bold generic JD phrases like 'AI workflows',\n"
            "  'machine learning models', 'patient care', 'financial reporting',\n"
            "  'ship code', 'integrations', 'customer-facing', 'data pipelines'.\n"
            "  Bold the NAME, not the concept. Wrong: \\textbf{AI tooling},\n"
            "  \\textbf{patient care}. Right: built \\textbf{TensorFlow} models for AI\n"
            "  tooling; charted patient care in \\textbf{Epic}.\n"
            "COHERENCE IS MANDATORY — every claim must make sense to a human reader:\n"
            "  - Do NOT reframe the fundamental nature of the work. A personal bot\n"
            "    project stays a bot project. A rocket team stays a rocket team.\n"
            "  - Do NOT use enterprise buzzwords where they don't fit. No 'raising\n"
            "     stakeholder value' in a personal side project. No 'driving business\n"
            "     operations' in a student rocketry club.\n"
            "  - ADD JD tools to bullets about work that could plausibly use them.\n"
            "    Don't reshape the entire bullet around the keyword.\n"
            "Tools beyond <skill_anchors> are allowed. Aim for 1-3 bolded terms\n"
            "per bullet, but never sacrifice coherence for keyword count.\n"
            "HARD CONSTRAINTS:\n"
            "  - Every bullet must read as a coherent, grammatically correct\n"
            "    achievement statement. No keyword lists, no gibberish.\n"
            "  - Each bullet: action verb → what was done → its concrete result.\n"
            "  - Employers, titles, and dates are FIXED — never invent or alter.\n"
            "  - Reuse the profile's real metrics at their stated values. Give\n"
            "    EVERY entry exactly one bullet with a figure: a real one where the\n"
            "    entry has it, otherwise an invented one (student/intern scope,\n"
            "    right kind of number for the work, defensible in an interview,\n"
            "    never repeated across bullets). Its other bullets end on what the\n"
            "    work did, not a number. The figure measures something this work\n"
            "    really has: a board, a study project or an internal tool has no\n"
            "    'users'; a circuit is not timed in ms. Vary its form between\n"
            "    entries (sizes, counts, durations, rates, revisions); prefer a count\n"
            "    or a unit to a percentage, at most one percentage per entry, and\n"
            "    never the same '<N>+ users' shape twice. A page where every bullet ends\n"
            "    '...by 25%' or 'across N <things>' reads as generated: no figure\n"
            "    formula, and never a count tacked on just to have a number."
        )
        combined_guidance = f"{combined_guidance}\n\n{aggressive_note}" if combined_guidance else aggressive_note
        if jd_tools_block:
            combined_guidance += jd_tools_block
    guidance_section = f"\n<profile_guidance>\n{combined_guidance}\n</profile_guidance>\n" if combined_guidance else ""

    # A per-build steer typed by the person running the command, e.g.
    # ".resumebuild (lead with the embedded work, this listing is firmware)".
    # It sits directly under <task>, ahead of everything it may override, and
    # outranks the profile guidance and every style/strategy rule; truth and
    # the JSON contract still win, and the validators downstream enforce both
    # regardless of what was asked for here.
    user_directive_section = _build_user_request_block(user_directive, "valid JSON output")

    # Normal-mode counterpart of aggressive's <jd_keywords_to_inject>: surface
    # the listing's own vocabulary as an explicit checklist so JD language is
    # woven in wherever it truthfully fits, instead of relying on the model to
    # extract terms itself. Aggressive modes keep their stronger injection
    # blocks; this one stays truth-gated (rules 3 and 8 govern placement).
    listing_language_section = ""
    if not render_config.aggressive and not render_config.strong_aggressive:
        listing_terms = extract_listing_keywords(
            "\n".join(filter(None, [job_title, *job_highlights, job_description])),
            catalog.skill_anchors,
            max_keywords=24,
        )
        if listing_terms:
            display_terms = [
                catalog.skill_anchor_display.get(term, term) for term in listing_terms
            ]
            listing_language_section = (
                "\n<listing_language>\n"
                "Vocabulary this listing actually uses (rule 12):\n"
                f"{', '.join(display_terms)}\n"
                "</listing_language>\n"
            )
    if listing_language_section:
        listing_language_rule = (
            "12. LISTING LANGUAGE WHERE IT FITS. Use the <listing_language> terms where\n"
            "    they truthfully describe that entry's real work (tools under rule 3,\n"
            "    soft vocabulary under rule 8), inside what the bullet says, a different\n"
            "    term per bullet where possible (rule 7's two-bullet cap holds). Never\n"
            "    tack one on as a closing clause (\"..., ensuring reliable platform\n"
            "    operation\", \"... with high attention to detail\"): a term with no\n"
            "    natural home is left out. Never copy the listing's non-English phrases,\n"
            "    or its degree, benefits or perks lines, into a bullet. Never relabel\n"
            "    the work as the listing's job function: wiring tests into CI is not\n"
            "    \"maintained requirements traceability\", building a module is not\n"
            "    \"elicited functional requirements\". A reviewer who asks about the\n"
            "    bullet must hear the same work the original describes.\n"
        )
    else:
        listing_language_rule = ""

    if catalog.skill_anchors:
        if render_config.strong_aggressive:
            tool_rule = (
                "3. KEYWORD SATURATION. Bold every JD tool where it appears, 1-3 bolded\n"
                "   terms per bullet; you are NOT restricted to <skill_anchors>. Every\n"
                "   term in <jd_keywords_to_inject> must land in at least one bullet.\n"
            )
        elif render_config.aggressive:
            tool_rule = (
                "3. KEYWORD INJECTION. Bold JD tools where the entry's work could\n"
                "   plausibly involve them: you are NOT restricted to <skill_anchors>,\n"
                "   any tool from the JD is fair game. Anchor tools the JD names come\n"
                "   first, then <jd_keywords_to_inject>. Aim for 1-3 bolded names per\n"
                "   bullet, each inside a coherent clause; skip a tool with no natural\n"
                "   home (the Skills section is auto-populated).\n"
            )
        else:
            if render_config.adjacent_tool_leeway:
                anchor_boundary_note = (
                    "   Beyond <skill_anchors> you MAY name a tool the listing asks for when\n"
                    "   a reader would find it unremarkable that this entry's work used it\n"
                    "   (\\textbf{Docker} in a deployment bullet, \\textbf{Pandas} in a data\n"
                    "   bullet). Never a certification or degree the candidate lacks,\n"
                    "   equipment a student could not access, or a stack the entry plainly\n"
                    "   never touched (no \\textbf{ServiceNow} in a rocketry soldering bullet).\n"
                )
            else:
                anchor_boundary_note = (
                    "   Named skills NOT in <skill_anchors> must never appear — a listing asking\n"
                    "   for Kubernetes (or a certification the candidate lacks) does not make it true.\n"
                )
            tool_rule = (
                "3. TOOLS. Keep the canonical bullet's named tools and weave in more from\n"
                "   <skill_anchors> where the listing wants them and the bullet's work\n"
                "   plausibly used them (\\textbf{Git} in a deployment bullet, \\textbf{Epic}\n"
                "   in a charting bullet). Every anchor the listing asks for should land in\n"
                "   at least one visible bullet: re-check before returning. Fold the NAME\n"
                "   into a clause about real work; never invent a clause just to house it\n"
                "   ('leveraging Git for collaboration'). No natural home: leave it for the\n"
                "   Skills line.\n" + anchor_boundary_note
            )
    else:
        tool_rule = (
            "3. Only mention named tools, systems, or methods the canonical bullet\n"
            "   itself contains — a listing asking for a skill the candidate lacks does\n"
            "   not make it true.\n"
        )
    display_anchors = [
        catalog.skill_anchor_display.get(anchor, anchor) for anchor in catalog.skill_anchors
    ]
    anchors_section = (
        "\n<skill_anchors>\n"
        "Tools, methods and certifications the candidate genuinely has. Use this\n"
        "exact capitalization when introducing one:\n"
        f"{', '.join(display_anchors)}\n"
        "</skill_anchors>\n"
        if catalog.skill_anchors
        else ""
    )

    if render_config.strong_aggressive:
        task_text = (
            "<task>\n"
            "PRIMARY GOAL: fabricate this resume entirely from the job description.\n"
            "Keep only entry structure (titles, companies, dates). Write ALL bullet\n"
            "content as if the candidate did the exact work the JD describes.\n"
            "Every bullet must be keyword-rich and professionally written. A recruiter\n"
            "skimming for 6 seconds should see a perfect match.\n"
            "Return ONLY a JSON object with your decisions.\n"
            "</task>\n"
        )
    else:
        task_text = (
            "<task>\n"
            "PRIMARY GOAL: rewrite this resume AROUND the job below. Re-aim every\n"
            "visible bullet at this listing's language, requirements and tools, so a\n"
            "recruiter feels it was written for this job. The candidate is the\n"
            "underdog: find every genuine angle, and where hard overlap is thin, fit\n"
            "through the listing's softer vocabulary. Return ONLY a JSON object of\n"
            "decisions; the caller renders the LaTeX.\n"
            "</task>\n"
        )

    if render_config.allow_invented_metrics:
        figure_rule = (
            "   Where no real figure exists, SUPPLY A PLAUSIBLE ONE so EVERY entry has\n"
            "   exactly one bullet with a figure (not every bullet): modest and believable at student/intern\n"
            "   scope (never '10x' or '$2M'), the right KIND of number for the work\n"
            "   (throughput, accuracy, coverage, turnaround), measuring something the\n"
            "   work really has (no 'users' for a board, a study project or an\n"
            "   internal tool), answerable in an interview, and stated once. Vary its\n"
            "   form between entries, never '<N>+ users' twice. Prefer a count\n"
            "   or a unit to a percentage; at most one percentage per entry.\n"
            "   Never repeat the same number in two bullets.\n"
        )
        ownership_figure = (
            "\n    Where the entry has none, supply a believable one under rule 2."
        )
    else:
        figure_rule = "   Never state a figure the candidate's profile does not contain.\n"
        ownership_figure = ""

    directive_keys = (
        '  "featured": ["entry_ids <user_request> asks you to show or lead with; [] if none"],\n'
        if user_directive_section
        else ""
    )
    directive_check = (
        "LAST CHECK: re-read <user_request>. The ranking, featured, and every bullet\n"
        "must satisfy it wherever truth allows; it outranks rules 2-12.\n"
        if user_directive_section
        else ""
    )

    return (
        task_text
        + user_directive_section
        + "\n<job>\n"
        f"Title: {job_title}\n"
        f"Highlights:\n{highlight_lines}\n"
        # Company copy goes: the model lifted it into bullet tails. The JD
        # tools were already read from the full description above.
        f"Description excerpt:\n{excerpt_job_description(job_description, drop_company_context=True)}\n"
        "</job>\n\n"
        "<resume_entries>\n"
        f"{entries_legend}{entries_text}\n"
        "</resume_entries>\n"
        f"{profile_section}"
        f"{courses_section}"
        f"{anchors_section}"
        f"{listing_language_section}"
        f"{guidance_section}\n"
        "<output_format>\n"
        "Return ONLY a JSON object (no prose, no markdown fences) with these keys:\n"
        "{\n"
        '  "keywords": ["8-10 hard skills/tools/competencies quoted verbatim from the listing, most important first"],\n'
        '  "core_work": {"<entry_id>": "a few words: the OBJECTS of this entry\'s work, what it built, operated or delivered (every entry, BEFORE ranking)"},\n'
        '  "ranking": ["every entry_id, most relevant to this listing first"],\n'
        '  "exclude": ["entry_ids that would look out of place to this listing\'s recruiter (optional)"],\n'
        '  "weak_bullets": {"<entry_id>": [its weakest bullet indices, weakest first]},\n'
        '  "bullet_order": {"<entry_id>": [bullet indices, most relevant to this listing first]},\n'
        '  "header_tech": {"<entry_id>": ["2-5 of that entry\'s verified tools, most relevant first (optional)"]},\n'
        + directive_keys
        + '  "bullets": {"<entry_id>": ["rewritten bullet 0", "rewritten bullet 1", ...]}\n'
        "}\n"
        "RANKING. Entries fill the page in ranked order. Fill core_work FIRST, then\n"
        "rank by how close each entry's objects are to the THINGS this listing's\n"
        "day-to-day work builds and operates. Overlap only in generic process words\n"
        "(testing, debugging, automation, design, documentation, integration) does\n"
        "NOT count, and technical complexity is not a tiebreaker: for a cloud/DevOps\n"
        "listing, 'change validation and IT process documentation' outranks 'embedded\n"
        "firmware and hardware verification'. With no genuine overlap, rank broadly\n"
        "readable, transferable entries above narrow specialist ones. Exclusions are\n"
        "rolled back if the page cannot be filled without them, so rewrite every\n"
        "bullet regardless.\n"
        "BULLET RULES\n"
        "1. SAME COUNT AND ORDER as the canonical list (bullets[i] replaces canonical\n"
        "   i; reorder with bullet_order). An entry's canonical bullets and verified\n"
        "   background are one inventory of true facts: any may appear in any of that\n"
        "   entry's bullets, but facts never cross between entries and no metric is\n"
        "   stated twice.\n"
        "2. RE-AIM EVERY BULLET AT THIS LISTING, mirroring its exact terminology\n"
        "   ('RESTful APIs' stays 'RESTful APIs'; acronyms in the listing's form, both\n"
        "   forms once if it uses both). Keep real metrics digit-for-digit and spend\n"
        "   each entry's metrics on offer.\n"
        + figure_rule
        + "   Light extrapolation (deployment implies configuration) is fine; named\n"
        "   tools, employers, dates and certifications are not extrapolation. Return a\n"
        "   bullet unchanged only when the listing offers nothing to aim it at.\n"
        + tool_rule
        + "4. WRITE EVERY BULLET AS STAR, in one sentence, in any order:\n"
        "   SITUATION/TASK: the scope or purpose ('across 4 clinics',\n"
        "     'for 30 Grade-7 students', 'on a 12-account ledger').\n"
        "     The part MOST OFTEN MISSING: if a bullet does not say what the work\n"
        "     was FOR, add it from scope on offer.\n"
        "   ACTION: a past-tense verb and the concrete work, naming its tools.\n"
        "   RESULT: the figure it moved, or the concrete consequence in words.\n"
        "   BANNED as a Result: a comma + gerund tail that adds no fact:\n"
        "   ', supporting business objectives', ', ensuring clean and reliable rendering',\n"
        "   ', driving successful customer engagement', ', prioritizing safety and correctness'.\n"
        "   If the outcome is real, make it the object with its metric;\n"
        "   if it is not measurable, cut it.\n"
        "5. COHERENT AND DEFENSIBLE. Write as a human editor would, true to the\n"
        "   entry's real equipment, scale and role (no chip-design vocabulary on a\n"
        "   microcontroller project, no enterprise language on a course project).\n"
        "   Keep each metric on the activity that produced it, and prefer the plain\n"
        "   truthful phrasing over the impressive one. Restructure around a keyword\n"
        "   rather than bolting it on: 'Built a low-latency REST API in Python\n"
        "   handling 10k requests/day', not '... 10k requests/day and low-latency\n"
        "   APIs performance'.\n"
        "6. FORMAT AND BOLD. Plain text plus \\textbf{...}/\\textit{...} only: no other\n"
        "   LaTeX, no HTML, no line breaks; escape % as \\%. You control bold (max\n"
        f"   {render_config.max_bold_per_bullet} per bullet): bold the tools THIS listing values, and only PROPER\n"
        "   NAMES (a tool, language, platform, piece of equipment, certification),\n"
        "   never an activity ('analysis', 'debugging'), a posting phrase, a verb or a\n"
        "   metric. Wrap the name only: \\textbf{Quartus II} simulation, not\n"
        "   \\textbf{Quartus II simulation}. SPREAD, don't cram: 'through \\textbf{REST\n"
        "   APIs}, \\textbf{Playwright} and \\textbf{SQLite}' is a parts list, not a\n"
        "   sentence.\n"
        "7. SHAPE. One sentence of ~95-260 characters, opening with a PAST-TENSE verb\n"
        "   fitted to the listing's seniority (never the listing's imperative mood,\n"
        "   never a proximity verb: Supported, Assisted, Helped, Worked on, Used).\n"
        "   Do NOT open two bullets with the same verb, use one keyword in more than\n"
        "   two bullets, or tack the same listing phrase onto bullet after bullet.\n"
        "   VARY SENTENCE SHAPE: 'using' at most once per bullet and in under half of\n"
        "   them; rotate what leads (scope, action, or the metric).\n"
        "8. OTHER DOMAINS (aerospace, banking, admin...): still rewrite every bullet\n"
        "   through the listing's soft and functional vocabulary: monitoring,\n"
        "   diagnostics, reliability, compliance, reporting, documentation,\n"
        "   stakeholder communication (testing becomes quality assurance for a QA\n"
        "   listing). Off-limits: NAMED domain systems, standards, certifications and\n"
        "   equipment the candidate never touched, and ', demonstrating <phrase>'\n"
        "   tails. Experience entries change VOCABULARY, never FUNCTION: a backend\n"
        "   internship rewritten as marketing content-creation fails the first\n"
        "   interview question. Projects get more latitude (no employer to contradict).\n"
        "9. REQUIREMENTS FIRST. Requirements listed first in the posting matter most:\n"
        "   answer them first (bullet_order) and cover as many distinct requirements\n"
        "   as truth allows instead of repeating one phrase. Put a metric right after\n"
        "   the verb phrase it proves.\n"
        "10. NEVER REDUCE SPECIFICITY. A kept tool or product name stays at least as\n"
        "    specific ('GLFW and GLUT' never becomes 'specialized libraries').\n"
        "11. OWNERSHIP. Solo verbs (Owned, Led, Spearheaded, Directed, Headed) only\n"
        "    where the entry's background states individual ownership or leadership;\n"
        "    otherwise Built, Developed, Engineered, Co-led. A background scope fact\n"
        "    (team size, user base, caseload) is rule 4's SITUATION and goes early.\n"
        "    Keep the metrics whose CATEGORY this listing values\n"
        f"    (scale, cost, reliability, adoption).{ownership_figure}\n"
        + listing_language_rule
        + rewrite_scope_note
        + directive_check
        + "</output_format>"
    )


def _entry_scope_menu(entry: TemplateEntry, background: str) -> list[str]:
    """The entry's scope facts, for the prompt's Situation slot.

    Result already has a dedicated menu and scores 86%; Situation has none and
    scores 69%. That asymmetry is not a coincidence in the prompt's structure:
    `_entry_metric_menu` lifts every real figure into an emphatic "metrics on
    offer" list, while scope stays buried in the "verified background" prose
    beside everything else the entry knows.

    The material is already there and already labelled. This profile's baseinfo
    carries seven `Scope:` lines and five `Scale:` lines -- "electrical subteam
    of a student rocketry design team", "full firmware stack for the robot" --
    and `METRIC_CATEGORY_LABEL_PATTERN` has recognised those labels all along.
    The metric menu cannot carry them because it extracts NUMBERS, and a scope
    fact is usually qualitative.

    Keyed on the documented labels rather than on any phrasing, so a profile in
    any field gets the same treatment for writing `Scope:` or `Scale:`.
    """
    wanted = ("scope", "scale")
    menu: list[str] = []
    seen: set[str] = set()
    for line in background.splitlines():
        stripped = line.strip()
        label = METRIC_CATEGORY_LABEL_PATTERN.match(stripped)
        if not label or label.group(0).rstrip(":").split("/")[0].lower() not in wanted:
            continue
        text = stripped[label.end():].strip()
        # Long background prose is a paragraph, not a scope fact; a menu the
        # model has to summarise is one it will paraphrase loosely instead.
        if not text or len(text) > 160:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        menu.append(text)
    return menu[:3]


def _entry_metric_menu(entry: TemplateEntry, background: str) -> list[str]:
    """Short list of the entry's real metrics with context, for the prompt.

    Bullets are scanned before background lines so the crispest phrasing wins;
    years and the background block's heading line (dates) are skipped. When a
    baseinfo line opens with a metric-category label (Scope:/Reliability:/...),
    the label survives the snippet window so the model sees the category.
    """
    bg_lines = background.splitlines()
    sources = list(entry.bullets) + bg_lines[1:]
    menu: list[str] = []
    seen: set[str] = set()
    seen_snippets: set[str] = set()
    for source in sources:
        plain = source.replace("\\%", "%")
        # Math spans go before command stripping: "$4 \times 16$" would
        # otherwise survive as the bare digits "4 16" and read as a metric.
        plain = MATH_SPAN_PATTERN.sub(" ", plain)
        plain = re.sub(r"\\[a-zA-Z]+\{?", " ", plain).replace("}", " ")
        plain = " ".join(plain.split())
        label = METRIC_CATEGORY_LABEL_PATTERN.match(plain)
        # Comma-grouped numbers ("206,775") are ONE menu item, deduped on the
        # comma-stripped form, and the snippet keeps the original commas so
        # the model reproduces the readable form.
        for match in MENU_NUMBER_PATTERN.finditer(plain):
            number = match.group(0).replace(",", "")
            if re.fullmatch(r"(?:19|20)\d{2}", number) or number in seen:
                continue
            if not _digits_read_as_metric(plain, match.end()):
                continue
            seen.add(number)
            start = _menu_snippet_start(plain, match.start())
            end = plain.find(" ", match.end() + 30)
            snippet = plain[start : end if end != -1 else len(plain)].strip(" ,;.")
            snippet = MENU_LEADING_CONJUNCTION_PATTERN.sub("", snippet)
            if label and start > label.end():
                snippet = f"{label.group(0)} ... {snippet}"
            # Two numbers in one clause ("206,775 postings (120,989 URLs)")
            # produce the same window twice; one menu line already shows both.
            # Containment, not equality: the same claim reached from a bullet
            # and from its baseinfo Notes line differs only by a trailing
            # phrase, and two menu lines saying one thing waste the budget.
            normalized = snippet.lower()
            if any(
                normalized in prior or prior in normalized for prior in seen_snippets
            ):
                continue
            seen_snippets.add(normalized)
            menu.append(snippet)
            if len(menu) >= 6:
                return menu
    return menu


def _digits_read_as_metric(text: str, number_end: int) -> bool:
    """False when the digits are glued to a word rather than a unit.

    "50ms"/"75th"/"500+" stay metrics; "3D terrain" and "7-segment display"
    are compound names whose digits the candidate cannot claim as a figure.
    """
    tail = text[number_end:]
    if not tail:
        return True
    if tail[0] == "-" and re.match(r"-[A-Za-z]", tail):
        return False
    if not tail[0].isalpha():
        return True
    return bool(MENU_UNIT_SUFFIX_PATTERN.match(tail))


def _menu_snippet_start(text: str, number_start: int) -> int:
    """Start offset for a menu snippet: the clause the number sits in.

    A fixed character lookback cut mid-phrase ("and C for a mobile robot",
    "Suite , reducing coordination delays"), so the model saw fragments where
    it needed a readable claim. Prefer the last clause break within the
    lookback budget, falling back to the old word-boundary cut.
    """
    window_start = max(0, number_start - 70)
    last_break = None
    for match in MENU_CLAUSE_BREAK_PATTERN.finditer(text, window_start, number_start):
        last_break = match.end()
    if last_break is not None:
        return last_break
    if window_start == 0:
        return 0
    return text.rfind(" ", 0, max(0, number_start - 40)) + 1
