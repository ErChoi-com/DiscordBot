"""Structured resume tailoring: the LLM returns JSON decisions, Python renders LaTeX.

The legacy pipeline asked the LLM to rewrite the entire .tex document, which
produced a long tail of structural failures (broken preambles, HTML tags,
unclosed comment environments, invented entries, dropped metrics). This module
removes LaTeX authoring from the LLM entirely:

  1. `parse_template_catalog` reads the profile's template.tex into a catalog of
     entries keyed by the `% [category]` tag convention. Preamble, headers,
     skills, and education are kept verbatim and never touch the LLM.
  2. Every entry is eligible for every listing — there is no fixed
     category-to-visibility mapping. The LLM is asked for a small JSON object:
     a relevance ranking over all entries, optional exclusions for entries
     that genuinely do not fit the listing, and tailored bullet texts.
  3. `render_structured_resume` includes entries in ranked order until the
     bullet budget is met, honouring exclusions unless dropping them would
     leave the page under-full (excluded entries are then restored in ranked
     order — a capacity-based safety net rather than a category one). It also
     enforces bullet counts, metric preservation, and bullet-text
     sanitisation, then renders the document from template parts. Any bullet
     that fails validation falls back to its canonical template text, so the
     output always compiles.

Profiles whose template has no `% [category]` tags keep the legacy free-form
path (see listing.generate_resume_rewrite).
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from services.resumes.posting_classifier import (
    SKILL_TERM_MARGIN,
    extract_posting_terms,
    retain_resume_relevant_text,
    score_skill_terms,
)

# Bullet-count window required by the profile instructions ("fill the page").
# The ceiling is 16 rather than the instructions' historical 18: sample compiles
# showed 17 bullets across 6 entries overflow to a second page. Profiles can
# override these via structured_config.json (see RenderConfig).
MIN_VISIBLE_BULLETS = 14
MAX_VISIBLE_BULLETS = 16
MAX_BULLET_CHARS = 400
# Strong-aggressive may return fewer bullets than an entry has slots, but only
# as a trade for heavier ones. The trade is measured in TOTAL characters, not
# mean bullet length: a mean-length check clears at 1.15x while three bullets
# replace five slots and the entry loses a third of its text. The written set
# must carry at least this multiple of the text in the canonical slots it
# stands in for; anything thinner keeps the trailing slots so the page fills.
STRONG_DEPTH_LENGTH_RATIO = 1.0
# Least share of its canonical bullet's visible text a rewrite may render with.
# A rewrite can say the same thing in other words; it may not say much less.
# Every tail cut (the filler-clause strip, the grounding audit's clause trim,
# the repeated-outcome trim) shortens text without knowing what the canonical
# carried, and over 600 builds (2026-09) the filler strip alone left 548 of its
# 2,073 bullets under 60% of the canonical — "…in 64 KiB-aligned regions."
# where the original went on to say what that bought. Bullets the model wrote
# whole sit at a median 1.15x and 3% fall under the line, so it only catches a
# bullet that lost its substance. Below it, the canonical bullet renders: the
# candidate's own complete sentence beats a tailored stub.
MIN_REWRITE_CANONICAL_SHARE = 0.6
# Entry headers a page carries before strong-aggressive starts charging them
# against the character budget (see _estimated_chars).
STRONG_FREE_ENTRY_HEADERS = 6
# Per-entry depth bounds (2026-09-14: 9 one-bullet entries on one build, 7
# bullets under one role on another).
#
# The contract: the renderer never THINS an entry below MIN_ENTRY_DEPTH, and
# never shows more than MAX_ENTRY_DEPTH. A job header with one line under it
# reads as a stub whatever the page total says, so depth is spent by dropping
# whole entries, never by thinning one into a stub.
#
# "Never thins" rather than "never shows": an entry whose template gives it a
# single bullet renders at 1, and should. Two profiles list a publication that
# way, and readers of those pages flagged the lone line — but the fix for it is
# in the profile, not here. Dropping the entry to satisfy a floor would delete a
# peer-reviewed paper off a student's resume to improve its margins. So the
# floor governs what this module removes, not what the profile wrote, and the
# trial harness scores a stub only where the template had more to give.
#
# It only holds if EVERY path that can shorten an entry honours it, and the
# page total is not a proxy for it — a page can sit comfortably at
# min_visible_bullets with one entry collapsed to a single line. The four:
#
#   * the budget trim loop (_trim_depth_first) trims to MIN, then drops whole
#     — with one deliberate escape: if every entry already sits at MIN and the
#     page still overflows, it thins below MIN rather than spill onto page two,
#     which is the worse outcome. Sweeping every bullet and character budget
#     over two templates x three modes never reached it;
#   * _filter_keywordless_bullets stops scrapping at MIN;
#   * the strong-aggressive depth trade refuses a trade that lands below MIN;
#   * drop_swapped_canonical_duplicates, at the floor, reverts the swapped
#     rewrite instead of dropping the fallback it duplicates.
#
# The last two are the ones the rebuild was still shipping stubs through: both
# guarded only the page total, and both run after or outside the trim loop, so
# nothing downstream put the bullet back.
#
# The ceiling is enforced once, where kept indices are chosen, because nothing
# downstream adds bullets. MAX is 4 rather than the template's full list: past
# four, the fifth bullet displaces a whole entry that a recruiter would rather
# see, and the tail of a long list is where the weakest bullets sit.
MIN_ENTRY_DEPTH = 2
MAX_ENTRY_DEPTH = 4
# Least bullets a page keeps after exclusions/domain gating (capacity rollback).
MIN_PAGE_BULLETS = MIN_VISIBLE_BULLETS
# LaTeX markup that takes no width on the page.
_LATEX_MARKUP_PATTERN = re.compile(r"\\[a-zA-Z]+\*?|[{}]")
STRUCTURED_CONFIG_FILENAME = "structured_config.json"
STRUCTURED_GUIDANCE_FILENAME = "instructions.txt"

# LaTeX commands allowed inside an LLM-tailored bullet. Anything else means the
# model tried to write structure, which is exactly what this pipeline forbids.
ALLOWED_BULLET_COMMANDS = frozenset(
    {"textbf", "textit", "texttt", "emph", "times", "%", "&", "_", "#", "$"}
)

# There is no static "never claim X" word list: what counts as an off-limits
# claim is per-candidate (one candidate's "never claim Rust" is another's core
# skill) and a fixed list can never enumerate every risky term anyway. Instead
# the candidate's real skill_anchors are the single source of truth for what
# they have, and the LLM grounding audit (see GROUNDING_AUDIT_PROMPT_HEADER)
# is the plausibility arbiter for anything named that isn't in that list.

CATEGORY_TAG_PATTERN = re.compile(r"^%\s*\[([a-z][a-z0-9_, ]*)\]\s*$", re.MULTILINE)
# Both \section{...} and \section*{...} — templates differ.
SECTION_PATTERN = re.compile(r"\\section\*?\{([^}]*)\}")

# Known bullet-list conventions, tried in order. Each is (list_begin_pattern,
# list_end_pattern, item_style). "env" = \begin{itemize}...\item...\end{itemize};
# "braced" = Jake-style \resumeItemListStart...\resumeItem{...}...\resumeItemListEnd.
LIST_CONVENTIONS: tuple[tuple[str, str, str, str], ...] = (
    (r"\\begin\{itemize\}", r"\\end\{itemize\}", r"\\item\b", "env"),
    (r"\\resumeItemListStart", r"\\resumeItemListEnd", r"\\resumeItem", "braced"),
)
LATEX_COMMAND_PATTERN = re.compile(r"\\([a-zA-Z]+|.)")
NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")
# Numbers that stand as metrics, not digits embedded in identifiers: "32" in
# "STM32" or "12" in "HCS12" is part of a product name, not a figure the
# candidate can claim. Letter-prefixed digits are excluded; unit suffixes
# ("50ms", "75th", "10k") keep matching because the digits lead the token.
STANDALONE_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?")
# Comma-grouped variant for the prompt's metric menu ("206,775" is one number).
# Carries the same identifier guard as STANDALONE_NUMBER_PATTERN: without it
# the menu offered "STM32" and "HCS12" to the model as metrics it could
# reproduce, which is prompt budget spent on part numbers.
MENU_NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
)
# Unit suffixes that keep a number a metric ("50ms", "75th", "10k", "500+").
# Any OTHER letter or hyphenated word glued to the digits makes it a compound
# name, not a figure: "3D terrain", "7-segment display", "4-month term".
MENU_UNIT_SUFFIX_PATTERN = re.compile(
    r"(?:ms|s|m|h|k|b|x|%|\+|st|nd|rd|th|gb|mb|kb|tb|hz|khz|mhz|ghz|fps|px|pt|"
    r"min|hr|hrs|sec|secs)(?![A-Za-z0-9])",
    re.I,
)
# Math spans are structural notation ("$4 \times 16$ decoder"), never metrics.
MATH_SPAN_PATTERN = re.compile(r"(?<!\\)\$[^$]*(?<!\\)\$")
# Where a metric menu snippet should start: the clause the number lives in.
# Punctuation is the strongest break, but a metric clause is just as often
# joined by a conjunction with no comma ("… on the board and trimmed memory
# by 12%"), and cutting mid-phrase there reads as a fragment.
MENU_CLAUSE_BREAK_PATTERN = re.compile(
    r"[,;:]\s|(?<![A-Za-z])(?:and|or|but|then|while|which|that)\s", re.I
)
# A clause cut can leave a dangling conjunction ("and trimmed memory by 12%").
MENU_LEADING_CONJUNCTION_PATTERN = re.compile(r"^(?:and|or|but|then|which|that)\s+", re.I)
UNESCAPED_SPECIAL_PATTERN = re.compile(r"(?<!\\)([&%#_])")

# Candidate tokens for the unbolded-claim guard: word-ish runs that can name
# a product ("Riverpod", "HTML5", "Node.js", "PyTorch").
PRODUCT_TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9.+#-]*")

# Metric-category labels used by baseinfo Notes lines ("Reliability: cut
# downtime 41%"). The prompt's metric menu keeps the label visible so the
# model knows which KIND of number it is picking.
METRIC_CATEGORY_LABEL_PATTERN = re.compile(
    r"(?:Scope|Scale|Cost|Reliability|Adoption|Ownership|Impact)(?:/[A-Za-z]+)?:"
)

# Solo-ownership opening verbs need grounding: an intern's rewrite must not
# open with "Led"/"Owned" unless the entry's own grounding states leadership
# or solo ownership (an "Ownership:" baseinfo line counts as the profile
# author's explicit license). Demote-not-veto — the verb is swapped for an
# active collaborative one and the rest of the rewrite is kept.
# Present/imperative resume openers and their past forms. The tense guard used
# to work only by stem-matching the canonical opener, which silently missed a
# bullet whenever the model returned its bullets in a different order — index
# n's rewrite is then compared against a different canonical bullet. Observed
# live: "Integrate frontend web services…" and "Build production-grade web
# applications…" both reached a rendered page. Irregular forms are listed
# explicitly because naive suffixing produces "Builded".
PRESENT_TO_PAST_OPENERS = {
    "build": "Built", "write": "Wrote", "lead": "Led", "run": "Ran",
    "make": "Made", "drive": "Drove", "teach": "Taught", "hold": "Held",
    "bring": "Brought", "grow": "Grew", "meet": "Met", "send": "Sent",
    "integrate": "Integrated", "maintain": "Maintained", "track": "Tracked",
    "validate": "Validated", "design": "Designed", "develop": "Developed",
    "deploy": "Deployed", "create": "Created", "manage": "Managed",
    "test": "Tested", "analyze": "Analyzed", "analyse": "Analysed",
    "implement": "Implemented", "automate": "Automated", "support": "Supported",
    "coordinate": "Coordinated", "collaborate": "Collaborated",
    "document": "Documented", "monitor": "Monitored", "configure": "Configured",
    "optimize": "Optimized", "optimise": "Optimised", "engineer": "Engineered",
    "prototype": "Prototyped", "present": "Presented", "review": "Reviewed",
    "debug": "Debugged", "refactor": "Refactored", "migrate": "Migrated",
}

OWNERSHIP_VERB_SWAPS = {
    "led": "Co-led",
    "spearheaded": "Co-led",
    "headed": "Co-led",
    "owned": "Developed",
    "managed": "Coordinated",
    "directed": "Coordinated",
    "oversaw": "Coordinated",
}
# Only EXPLICIT ownership facts count as evidence. Generic verb-family words
# (management, leadership, head, oversee) appear incidentally in ordinary
# resume prose ("reported progress to management") and must NOT license a
# solo-ownership opener; the canonical-verb case ("Managed windowing…" in the
# grounding licenses a "Managed …" rewrite) is handled separately by an
# exact-verb whole-word search in validate_tailored_bullet.
OWNERSHIP_EVIDENCE_PATTERN = re.compile(
    r"\b(?:sole|solo|solely|independently|single-handed(?:ly)?"
    r"|own(?:ed|er|ership)|spearheaded|founder|founded|president|captain"
    r"|instructor)\b"
    r"|\bend-to-end\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class RenderConfig:
    """Per-profile rendering knobs, optionally loaded from structured_config.json."""

    min_visible_bullets: int = MIN_VISIBLE_BULLETS
    max_visible_bullets: int = MAX_VISIBLE_BULLETS
    # Floor the capacity rollback restores after exclusions and domain gating,
    # independent of min_visible_bullets (see MIN_PAGE_BULLETS). 0 disables.
    min_page_bullets: int = MIN_PAGE_BULLETS
    max_bullet_chars: int = MAX_BULLET_CHARS
    # Total characters across all rendered bullets; the one-page ceiling.
    # Canonical bullets average ~190 chars; 14-15 x 190 ≈ 2800.
    max_total_bullet_chars: int = 2800
    # How much text authority the LLM gets. Selection decisions (ranking,
    # ordering, exclusions) always come from the model; this dial
    # controls only bullet REWRITES, the sole source of prose defects:
    #   "full"      — every visible bullet may be rewritten (legacy behavior)
    #   "limited"   — only the first `limited_rewrite_bullets` bullets in
    #                 final document order may be rewritten; the rest render
    #                 canonical. Bounds slop to the bullets recruiters read.
    #   "selection" — no rewrites at all; every bullet renders canonical.
    rewrite_scope: str = "full"
    limited_rewrite_bullets: int = 5
    # Whether a rewrite may state a figure the profile never supplied.
    # Enabled by profile-owner decision (2026-08-25): invented metrics are
    # acceptable on this bot's output. The duplicate-metric guard still
    # applies — two bullets claiming the same number reads as an error
    # regardless of where the number came from.
    allow_invented_metrics: bool = True
    # Bolding beyond this many \textbf{} per bullet reads as keyword farming;
    # extras are demoted to plain text (listing-relevant bolds kept first).
    max_bold_per_bullet: int = 4
    # Ceiling on bolds inside ONE clause. The per-bullet cap cannot see
    # distribution, so a bullet within budget could still stack three tool
    # names into a single clause and read as a parts list.
    max_bold_per_clause: int = 2
    # When true, a tailored bullet may name a tool OUTSIDE the skill anchors
    # if it is closely adjacent to work the entry verifiably did (same
    # ecosystem — e.g. an AI-integration library in a bullet about real
    # OpenAI-API work). The deterministic invented-tool rejection is skipped;
    # the LLM grounding audit remains the plausibility arbiter for concrete
    # ungrounded claims either way.
    adjacent_tool_leeway: bool = False
    # When > 0, each Skills-section line is trimmed to this many items after
    # reordering. Items matching the listing always
    # survive (even past the cap); canonical-order extras fill up to the cap;
    # the rest are cut. 0 keeps every item (reorder-only legacy behavior).
    max_skill_items_per_line: int = 0
    # How lean the Skills section is, as a PERCENTAGE of each line's own
    # length: 100 keeps every item, 50 keeps half, 25 is aggressively lean.
    # This is the dial to turn for "less/more stripping"; it exists alongside
    # max_skill_items_per_line because an absolute item count cannot serve
    # lines of different natural length. On this profile one cap of 8 leaves
    # the 12-item Languages line nearly intact while cutting 12 of 20 Relevant
    # Courses — the courses line is not 60% noisier, it is just longer.
    # A percentage self-scales, so one number moves the whole section
    # proportionally. Both limits apply when both are set (the stricter wins);
    # every line keeps at least one item, and listing-matched items still
    # survive either cap exactly as before.
    skills_generosity: int = 100
    # [floor, ceiling] for the coursework line, which opts it OUT of the two
    # caps above and sizes it by relevance instead: it renders as many courses
    # as actually fit the listing, clamped into these bounds. None (the
    # default) leaves coursework under the normal caps, where its length is a
    # fixed number that says nothing about the posting.
    course_item_bounds: tuple[int, int] | None = None
    # LLM grounding audit: one batched judge call checks every tailored bullet
    # against its entry's verified background and demotes bullets that claim a
    # domain/industry/equipment the candidate never touched. Fail-open — a
    # judge failure leaves rewrites untouched, so this can default on.
    grounding_audit: bool = True
    # Per-build opt-in (never read from structured_config.json — set only by
    # the caller for an explicit ".resumebuild --aggressive" request). Loosens
    # the STYLE/conservatism guards (bold density, filler-clause stripping,
    # quoted-phrase rejection, cross-bullet repetition caps) and forces
    # adjacent_tool_leeway + grounding_audit on, so the LLM grounding judge is
    # always the plausibility backstop when the tool-name guard steps back.
    # Never loosens: number/metric grounding, invented-employer/title/date/
    # certification protection (those are structural — headers are template-
    # verbatim and never LLM-authored, regardless of this flag), or the
    # compile-safety checks (LaTeX command allowlist, brace/math balance).
    aggressive: bool = False
    # Per-build opt-in (caller-set only, like aggressive). Superset of
    # aggressive: keeps entry headers but fabricates ALL bullet content from the
    # JD. Skills section is rewritten (not just reordered) to match JD keywords,
    # all grounding/validation guards bypassed, bold density uncapped.
    strong_aggressive: bool = False
    # Category -> domain-signal terms (lowercase). An entry tagged with one of
    # these categories only earns ranking-eligibility when at least one of its
    # category's terms appears as a whole token in the JD text. This targets
    # narrow specialist entries (e.g. hardware/electrical work) that the
    # ranking prompt's own guidance ("generic process-word overlap does NOT
    # count") is supposed to rank low but sometimes doesn't (found live: an
    # avionics entry ranked mid-page on an unrelated AI-intern listing via a
    # thin "automation"/"data handling" bridge). Gated entries are still
    # admitted through the existing capacity rollback if the page cannot reach
    # min_visible_bullets without them — same safety net as any other
    # exclusion, not a hard category bar.
    specialist_categories: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: Path) -> "RenderConfig":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        if not isinstance(payload, dict):
            return cls()
        config = cls()
        for field_name in (
            "min_visible_bullets",
            "max_visible_bullets",
            "max_bullet_chars",
            "max_total_bullet_chars",
            "limited_rewrite_bullets",
            "max_bold_per_bullet",
            "max_skill_items_per_line",
        ):
            value = payload.get(field_name)
            if isinstance(value, int) and value > 0:
                setattr(config, field_name, value)
        page_floor = payload.get("min_page_bullets")
        if isinstance(page_floor, int) and page_floor >= 0:
            config.min_page_bullets = page_floor
        # Clamped rather than accepted verbatim by the loop above: values over
        # 100 are meaningless (a line cannot keep more items than it has) and
        # 0 would empty the section, so it floors at 1 — "leanest" is one item
        # per line, never a blank Skills block.
        generosity = payload.get("skills_generosity")
        if isinstance(generosity, int) and not isinstance(generosity, bool):
            config.skills_generosity = max(1, min(100, generosity))
        bounds = payload.get("course_item_bounds")
        if (
            isinstance(bounds, list)
            and len(bounds) == 2
            and all(isinstance(b, int) and not isinstance(b, bool) and b > 0 for b in bounds)
        ):
            # Sorted rather than rejected when reversed: [10, 4] is a typo with
            # an obvious intent, and refusing it would silently fall back to
            # the fixed cap the profile was trying to leave.
            low, high = sorted(bounds)
            config.course_item_bounds = (low, high)
        scope = payload.get("rewrite_scope")
        if isinstance(scope, str) and scope.strip().lower() in ("full", "limited", "selection"):
            config.rewrite_scope = scope.strip().lower()
        leeway_flag = payload.get("adjacent_tool_leeway")
        if isinstance(leeway_flag, bool):
            config.adjacent_tool_leeway = leeway_flag
        audit_flag = payload.get("grounding_audit")
        if isinstance(audit_flag, bool):
            config.grounding_audit = audit_flag
        specialist_raw = payload.get("specialist_categories")
        if isinstance(specialist_raw, dict):
            parsed_specialist: dict[str, tuple[str, ...]] = {}
            for category, terms in specialist_raw.items():
                if not isinstance(category, str) or not isinstance(terms, list):
                    continue
                cleaned = tuple(
                    term.strip().lower()
                    for term in terms
                    if isinstance(term, str) and term.strip()
                )
                if cleaned:
                    parsed_specialist[category.strip().lower()] = cleaned
            if parsed_specialist:
                config.specialist_categories = parsed_specialist
        if config.min_visible_bullets > config.max_visible_bullets:
            config.min_visible_bullets, config.max_visible_bullets = (
                config.max_visible_bullets,
                config.min_visible_bullets,
            )
        return config


# Aggressive-mode scaling, applied once at the top of render_structured_resume
# so every downstream numeric knob (bold cap) and the adjacent_tool_leeway/
# grounding_audit flags stay consistent for the rest of the render.
# max_bullet_chars is deliberately NOT raised here even though it looks like a
# "style" knob: live-trial evidence (2026-07-12, real Operations Development
# listing) showed raising it let much longer bullets survive validation,
# which silently broke the page-character-budget calibration and pushed a
# real render from 1 page to 2 — the trim loop's structural floor stops
# shrinking bullet COUNT once every entry sits at MIN_ENTRY_DEPTH regardless
# of how long each surviving bullet is, so a systematic length increase defeats
# it. Bullet-count and page-character budgets stay untouched too — those are
# physical page-fit limits, not tailoring conservatism, and loosening them
# risks a second page rather than buying more content freedom.
def _effective_render_config(config: RenderConfig) -> RenderConfig:
    if config.strong_aggressive:
        return replace(
            config,
            aggressive=True,
            strong_aggressive=True,
            adjacent_tool_leeway=True,
            grounding_audit=False,
            # +1, not +4. The old ceiling of 8 let a single sentence carry
            # eight bolded names, which reads as a parts list on the rendered
            # page no matter how true it is: "Administered Windows 10/11
            # workstations and Windows Server 2012/2016 environments over
            # TCP/IP and LAN" is five. Measured across 388 rendered bullets
            # the mean is 0.93, so the ceiling was never the thing producing
            # density — it only permitted the worst outliers.
            max_bold_per_bullet=config.max_bold_per_bullet + 1,
            rewrite_scope="full",
            # Depth over breadth (per profile owner 2026-07-17): fewer,
            # heavier bullets are allowed — raise the per-bullet ceiling and
            # lower the page-fill minimum so the model can trade count for
            # substance without triggering exclusion rollbacks.
            #
            # The minimum was -5 (a 9-bullet page), which assumed the freed
            # count would come back as length. Measured 2026-08-26 over the
            # 14-JD corpus it did not: strong-aggressive settled at exactly
            # the 9-bullet floor carrying ~1,200-1,500 characters against
            # normal mode's ~2,170 — a visibly half-empty page. -2 keeps the
            # depth trade available while holding the page's text volume at
            # roughly normal mode's, since each bullet may also run 120
            # characters longer.
            #
            # 2026-08-26, second pass: the floor is where these pages actually
            # LAND, because the keywordless-bullet filter drops bullets down to
            # it. So it is not a safety net here, it is the page length. The
            # character budget — which the same trials showed sitting ~500
            # characters under its ceiling at 14-15 bullets — is what protects
            # page fit, and it keeps its own lower floor (min - 6) for the
            # genuinely long-bullet builds. Fill the page like every other
            # mode and let the budget trim back when it must.
            max_bullet_chars=config.max_bullet_chars + 120,
            # Skills stay MORE generous here than in normal mode, but not
            # unbounded. Every bullet is written from the JD and the prompt
            # requires each bolded keyword to also appear in Skills, so a lean
            # section fights the mode's own goal — the profile's cap of 8 cuts
            # a 20-item courses line to 8 and takes matched-but-unbolded
            # vocabulary with it. Both limits are therefore loosened rather
            # than switched off: the absolute cap gains headroom for injected
            # JD tools, and the percentage sits above the profile's own so the
            # section still scales with each line's length instead of running
            # off the page. Listing-matched items survive either cap anyway,
            # so the loosening only ever protects unmatched vocabulary.
            max_skill_items_per_line=(
                config.max_skill_items_per_line + 3
                if config.max_skill_items_per_line > 0
                else 0
            ),
            skills_generosity=max(config.skills_generosity, 75),
            # Aggressive modes exist specifically to permit cross-domain
            # reframing (per profile owner: "domain fabrication is allowed,
            # I'm just stress testing it") — the specialist domain-fit gate
            # would fight that goal, so it's off here.
            specialist_categories={},
        )
    if not config.aggressive:
        return config
    return replace(
        config,
        adjacent_tool_leeway=True,
        # ON, not off. The `aggressive` field's own docstring says this mode
        # "forces adjacent_tool_leeway + grounding_audit on, so the LLM
        # grounding judge is always the plausibility backstop when the
        # tool-name guard steps back" — and the code did the exact opposite.
        # Aggressive only LIGHTLY fabricates and is meant to stay mostly true,
        # so switching off the truth judge at the same moment adjacent_tool_
        # leeway relaxes the deterministic guard removes every check at once.
        # That is what produced "Configured VPN tunnels ... during rocket test
        # campaigns" on a student rocketry club. The judge fails open, so
        # turning it on cannot break a build.
        #
        # INHERITED, not forced True: the field already defaults to True, so
        # dropping the override gives default profiles the documented backstop
        # while a profile that explicitly sets `grounding_audit: false` in its
        # structured_config.json still keeps it off.
        max_bold_per_bullet=config.max_bold_per_bullet + 1,
        # Scale the per-clause ceiling with the per-bullet one: leaving it
        # fixed would let this mode raise the bullet's budget and then throttle
        # it back at the clause, which is the density aggressive exists for.
        # Still a ceiling, not a licence — a bare run of names reads as a parts
        # list at any keyword budget.
        # 0 means "disabled" for this knob, and scaling must not resurrect a
        # cap the profile explicitly switched off.
        max_bold_per_clause=(
            config.max_bold_per_clause + 1 if config.max_bold_per_clause > 0 else 0
        ),
        specialist_categories={},
    )


@dataclass(slots=True)
class TemplateEntry:
    entry_id: str
    section: str
    categories: tuple[str, ...]
    header: str  # verbatim header line(s), including trailing \\ and % comments
    bullets: tuple[str, ...]  # verbatim item bodies
    title: str
    smallskip: bool = False  # entry was preceded by \smallskip in the template
    # The entry's own list convention, captured from the template so the
    # renderer emits exactly the structure the template used.
    list_begin: str = "\\begin{itemize}"
    list_end: str = "\\end{itemize}"
    item_command: str = "\\item"
    item_style: str = "env"  # "env" -> "\item text"; "braced" -> "\cmd{text}"


@dataclass(slots=True)
class TemplateCatalog:
    preamble: str  # through \begin{document}
    header_block: str  # NAME + CONTACT block, verbatim
    entry_sections: tuple[str, ...]  # section names containing tagged entries
    entries: list[TemplateEntry]
    tail: str  # non-entry sections AFTER the first tagged one, verbatim
    # Non-entry sections BEFORE the first tagged one (commonly Education on
    # Jake-style templates). Rendered between the header block and the entry
    # sections so they keep their place at the top of the page.
    head_sections: str = ""
    render_config: RenderConfig = field(default_factory=RenderConfig)
    guidance: str = ""  # optional per-profile prompt guidance
    # Tools/technologies the candidate genuinely has (parsed from baseinfo's
    # SKILL ANCHORS section). Empty tuple disables the invented-tool check.
    # Always lowercase — matching is case-insensitive throughout this module.
    skill_anchors: tuple[str, ...] = ()
    # Same tools with their original baseinfo casing (e.g. "PostgreSQL", not
    # "postgresql"), keyed by the lowercase anchor. Display-only: shown to the
    # model in the prompt so a freshly patched-in tool (one with no existing
    # occurrence in that bullet to copy casing from) gets written correctly,
    # instead of echoing the lowercase form used for internal matching.
    skill_anchor_display: dict[str, str] = field(default_factory=dict)
    # Verbatim \section command per entry section (templates vary: \section vs
    # \section*), and any section-level wrapper lines that sit between the
    # section command and the first entry / after the last entry (e.g.
    # Jake-style \resumeSubHeadingListStart / \resumeSubHeadingListEnd).
    section_headers: dict[str, str] = field(default_factory=dict)
    section_chrome: dict[str, tuple[str, str]] = field(default_factory=dict)
    # Extra verified facts from baseinfo.txt, keyed by category tag — baseinfo
    # entries carry the same [tag] labels as the template. Shown to the model
    # per-entry and used as additional validation grounding.
    baseinfo_blocks: dict[str, str] = field(default_factory=dict)
    # Candidate-level facts (the baseinfo header before the first == section).
    baseinfo_profile: str = ""
    # Every live section name in template order. The render keeps this order:
    # only entry sections trade places among their own slots, everything else
    # stays where the template put it. Empty (hand-built catalogs) falls back
    # to head sections, entry sections, tail.
    section_layout: tuple[str, ...] = ()

    def entry(self, entry_id: str) -> TemplateEntry | None:
        for item in self.entries:
            if item.entry_id == entry_id:
                return item
        return None


@dataclass(slots=True)
class StructuredSelection:
    """Validated LLM decisions (or deterministic defaults when the LLM fails)."""

    ranking: list[str] = field(default_factory=list)
    bullets: dict[str, list[str]] = field(default_factory=dict)
    keywords: list[str] = field(default_factory=list)
    # Per-entry "what this entry actually built/operated" phrases, written by
    # the model BEFORE ranking. A chain-of-thought scaffold: articulating each
    # entry's objects of work stops keyword-overlap bias (shared process words
    # like "debugging"/"testing" ranking a hardware entry high for a cloud
    # listing). Not used at render; kept for logging and tests.
    core_work: dict[str, str] = field(default_factory=dict)
    # Entries the model judges a poor fit for this specific listing. Honoured
    # in ranked order, but rolled back if the page cannot be filled without
    # them — the capacity floor, not a category identity, is the guarantee.
    exclusions: list[str] = field(default_factory=list)
    # Per-entry bullet indices the model considers weakest (weakest first);
    # used to steer trimming when the render is over budget.
    weak_bullets: dict[str, list[int]] = field(default_factory=dict)
    # Per-entry bullet display order, most relevant first ("front-load the
    # page"). Canonical indices; invalid/partial orders are merged tolerantly.
    bullet_order: dict[str, list[int]] = field(default_factory=dict)
    # Per-entry replacement for the header's \textit{...} technology list.
    # Every tool must be grounded in that entry's own bullets/baseinfo block
    # (validated at render); ungrounded lists are rejected wholesale.
    header_tech: dict[str, list[str]] = field(default_factory=dict)
    # Entries the build's ``(...)`` directive asked to show or lead with. The
    # person typing it outranks every relevance heuristic, so these skip the
    # model's own exclusions and both domain gates, and rank first.
    featured: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RenderReport:
    visible_entries: list[str]
    hidden_entries: list[str]  # entries that did not make THIS render (excluded or out of budget)
    visible_bullet_count: int
    tailored_bullets_used: int
    canonical_fallbacks: list[str]  # "entry_id[index]: reason"
    excluded_entries: list[str] = field(default_factory=list)  # exclusions honoured
    ignored_exclusions: list[str] = field(default_factory=list)  # rolled back to fill the page
    domain_gated_entries: list[str] = field(default_factory=list)  # specialist entries with no JD signal
    fidelity_findings: list[str] = field(default_factory=list)  # template-structure drift
    rewrite_scope: str = "full"  # which rewrite dial rendered this document
    header_tech_applied: list[str] = field(default_factory=list)  # entries with retargeted \textit lists
    header_tech_rejected: list[str] = field(default_factory=list)  # "entry_id: reason"
    # Bullets rendered under each visible entry — the MIN/MAX_ENTRY_DEPTH
    # contract, stated by the renderer instead of inferred from the document.
    # Counting \item between headers in the rendered LaTeX looks equivalent and
    # is not: profiles differ in list convention, in whether entries carry a
    # "% [tag]" marker, and in whether a section holds one list or one per
    # entry, so the same parse over-counts on one template and under-counts on
    # the next. Depth is the renderer's own decision, so the renderer reports it.
    entry_depths: dict[str, int] = field(default_factory=dict)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "entry"


# Font-size and shape declarations carry no meaning in a title, but they sit
# INSIDE the braces on Jake-style headers ({\textbf{\normalsize Project Name}}),
# so they leaked into the entry title and its slugged entry_id — the model was
# shown "normalsize Accelerometer-Based Range of Motion Detector" and asked to
# rank it.
_TITLE_FONT_MACRO_PATTERN = re.compile(
    r"\\(?:tiny|scriptsize|footnotesize|small|normalsize|large|Large|LARGE|huge|Huge"
    r"|bfseries|itshape|slshape|scshape|upshape|mdseries|rmfamily|sffamily|ttfamily)"
    r"(?![a-zA-Z])"
)


def _clean_entry_title(title: str) -> str:
    return " ".join(_TITLE_FONT_MACRO_PATTERN.sub(" ", title).split()).strip().rstrip(",")


def _extract_entry_title(header: str) -> str:
    match = re.search(r"\\textbf\{([^}]*)\}", header)
    if match:
        title = _clean_entry_title(match.group(1))
        brace = re.search(r"\\textbf\{[^}]*\}\s*\{([^}]*)\}", header)
        if brace and brace.group(1).strip():
            title = f"{title} {_clean_entry_title(brace.group(1))}"
        return title.strip()
    # Macro-style headers (\resumeSubheading{Title}{...}{...}{...}): the first
    # braced argument is the title.
    macro = re.search(r"\\[a-zA-Z]+\s*\{([^{}]*)\}", header)
    if macro and macro.group(1).strip():
        return _clean_entry_title(macro.group(1))
    return _clean_entry_title(header)


def refit_render_config(config: RenderConfig, visible_bullets: int, fewer: int) -> RenderConfig:
    """Budget to re-render a selection with `fewer` bullets (negative: more).
    Growing retires the char estimate; the compile that follows judges fit.
    """
    target = max(1, visible_bullets - fewer)
    if fewer >= 0:
        return replace(
            config,
            max_visible_bullets=target,
            min_visible_bullets=min(config.min_visible_bullets, target),
        )
    return replace(
        config,
        max_visible_bullets=target,
        min_visible_bullets=target,
        max_total_bullet_chars=10**6,
    )


def structured_refit(catalog: "TemplateCatalog", selection: "StructuredSelection", *args: Any, **kwargs: Any):
    """Render once and return (latex, report, refit) for page fit.

    refit(n) re-renders the same selection with n fewer bullets (negative:
    more) and reports how many it actually removed. Growth never passes the
    page's bullet ceiling: short bullets let one page grow to 19 one-liners
    (2026-09-15). A growth step that would returns "nothing added", which
    sends page fit on to its next, smaller step.
    """
    latex_document, report = render_structured_resume(catalog, selection, *args, **kwargs)
    rendered = report.visible_bullet_count

    def refit(fewer: int) -> tuple[str, int]:
        config = refit_render_config(catalog.render_config, rendered, fewer)
        latex, new = render_structured_resume(replace(catalog, render_config=config), selection, *args, **kwargs)
        if fewer < 0 and new.visible_bullet_count > max(MAX_VISIBLE_BULLETS, rendered):
            return latex_document, 0
        return latex, rendered - new.visible_bullet_count

    return latex_document, report, refit


_LINE_BROKEN_HYPHEN = re.compile(r"(?<=[A-Za-z])-[ \t]*\r?\n\s*(?=[a-z])")


def _join_line_broken_hyphens(text: str) -> str:
    """Rejoin "cross-<newline>functional"; LaTeX printed it as "cross- functional"."""
    return _LINE_BROKEN_HYPHEN.sub("-", text)


def _live_section_matches(body: str) -> list[re.Match[str]]:
    """Section commands not on a commented line. A commented heading used to
    split the body and render live (phantom "Projects" over "Education").
    """
    live = []
    for match in SECTION_PATTERN.finditer(body):
        line_start = body.rfind("\n", 0, match.start()) + 1
        if not re.search(r"(?<!\\)%", body[line_start : match.start()]):
            live.append(match)
    return live


def _split_live_sections(text: str) -> list[tuple[str, str]]:
    """Split verbatim section text into (section name, section text) chunks.

    Text before the first live \\section (or text with none) comes back as one
    chunk named "".
    """
    if not text.strip():
        return []
    matches = _live_section_matches(text)
    chunks: list[tuple[str, str]] = []
    lead = text[: matches[0].start()] if matches else text
    if lead.strip():
        chunks.append(("", lead.strip("\n")))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        chunks.append((match.group(1).strip(), text[match.start() : end].strip("\n")))
    return chunks


def _arrange_sections(catalog: "TemplateCatalog", entry_chunks: list[str], tail: str) -> str:
    """Join the rendered sections in template order.

    Entry sections fill the template's entry-section slots in the order the
    render chose, so Experience and Projects can trade places. Every other
    section (Education, Skills, Awards…) keeps the slot the template gave it.
    """
    head = _split_live_sections(catalog.head_sections)
    if not catalog.section_layout:
        return "\n\n".join(
            [text for _, text in head] + entry_chunks + ([tail] if tail else [])
        )
    pending_entries = iter(entry_chunks)
    pending_verbatim: dict[str, list[str]] = {}
    for name, text in head + _split_live_sections(tail):
        pending_verbatim.setdefault(name, []).append(text)
    placed: list[str] = []
    for name in catalog.section_layout:
        if name in catalog.entry_sections:
            chunk = next(pending_entries, None)
        else:
            queue = pending_verbatim.get(name)
            chunk = queue.pop(0) if queue else None
        if chunk:
            placed.append(chunk)
    # Anything the layout had no slot for still renders, at the end.
    placed += list(pending_entries)
    placed += [text for queue in pending_verbatim.values() for text in queue]
    return "\n\n".join(placed)


def parse_template_catalog(template_text: str) -> TemplateCatalog | None:
    """Parse a template that follows the `% [category]` entry convention.

    Returns None when the template does not use the convention, signalling the
    caller to keep the legacy free-form pipeline for this profile.
    """
    begin_doc = template_text.find("\\begin{document}")
    end_doc = template_text.rfind("\\end{document}")
    if begin_doc == -1 or end_doc == -1:
        return None
    if not CATEGORY_TAG_PATTERN.search(template_text):
        return None

    preamble = template_text[: begin_doc + len("\\begin{document}")]
    body = template_text[begin_doc + len("\\begin{document}") : end_doc]

    sections = _live_section_matches(body)
    if not sections:
        return None

    header_block = body[: sections[0].start()].strip("\n")

    entries: list[TemplateEntry] = []
    entry_sections: list[str] = []
    section_headers: dict[str, str] = {}
    section_chrome: dict[str, tuple[str, str]] = {}
    # Non-entry sections (Skills, Education, Awards…) are kept verbatim and
    # split by whether they precede the first tagged section. A single
    # contiguous "everything from here to \end{document}" tail was wrong twice
    # over on the common Jake-style layout, where Skills sits BETWEEN entry
    # sections: the tail swallowed every later entry section and rendered it a
    # second time, while any non-entry section before the first tagged one
    # (Education, on that layout) was dropped from the document entirely.
    head_section_texts: list[str] = []
    tail_section_texts: list[str] = []

    for index, section_match in enumerate(sections):
        section_name = section_match.group(1).strip()
        section_end = sections[index + 1].start() if index + 1 < len(sections) else len(body)
        section_text = body[section_match.start() : section_end]

        section_entries, prefix, suffix = _parse_section_entries(section_name, section_text)
        if section_entries:
            entries.extend(section_entries)
            entry_sections.append(section_name)
            section_headers[section_name] = section_match.group(0)
            section_chrome[section_name] = (prefix, suffix)
        elif entry_sections:
            tail_section_texts.append(section_text.strip("\n"))
        else:
            head_section_texts.append(section_text.strip("\n"))

    if not entries:
        return None

    # Kept as two strings because the Skills rewriters work on the tail as a
    # whole; the render splits them back into sections and puts each one at
    # its template position via section_layout.
    tail = "\n\n".join(text for text in tail_section_texts if text)
    head_sections = "\n\n".join(text for text in head_section_texts if text)

    seen: set[str] = set()
    for entry in entries:
        base = entry.entry_id
        suffix_n = 2
        while entry.entry_id in seen:
            entry.entry_id = f"{base}-{suffix_n}"
            suffix_n += 1
        seen.add(entry.entry_id)

    return TemplateCatalog(
        preamble=preamble,
        header_block=header_block,
        head_sections=head_sections,
        entry_sections=tuple(entry_sections),
        entries=entries,
        tail=tail,
        section_headers=section_headers,
        section_chrome=section_chrome,
        section_layout=tuple(match.group(1).strip() for match in sections),
    )


# Lines that are template plumbing rather than entry content. They must never
# survive into a parsed header: the renderer emits its own structure, so a
# leaked \begin{comment} or \smallskip would unbalance the output.
_HEADER_NOISE_PATTERN = re.compile(
    r"^\s*(\\begin\{comment\}|\\end\{comment\}|\\smallskip|\\medskip|\\bigskip)\s*$"
)


def _clean_header_lines(raw_header: str) -> tuple[str, bool]:
    """Strip structural noise from a captured header; returns (header, smallskip)."""
    kept: list[str] = []
    smallskip = False
    for line in raw_header.splitlines():
        if _HEADER_NOISE_PATTERN.match(line):
            if "skip" in line:
                smallskip = True
            continue
        if line.strip():
            kept.append(line.rstrip())
    return "\n".join(kept).strip(), smallskip


def _preceded_by_smallskip(section_text: str, match_start: int) -> bool:
    """True when the lines just before an entry's tag contain \\smallskip."""
    preceding = section_text[:match_start].splitlines()
    for line in reversed(preceding[-4:]):
        stripped = line.strip()
        if not stripped or stripped in ("\\begin{comment}", "\\end{comment}"):
            continue
        return stripped in ("\\smallskip", "\\medskip", "\\bigskip")
    return False


def _extract_braced_items(body: str, item_command_pattern: str) -> list[str]:
    """Extract brace-balanced arguments of item macros like \\resumeItem{...}."""
    items: list[str] = []
    for match in re.finditer(item_command_pattern + r"\s*\{", body):
        depth = 1
        index = match.end()
        start = index
        while index < len(body) and depth:
            char = body[index]
            if char == "{" and body[index - 1] != "\\":
                depth += 1
            elif char == "}" and body[index - 1] != "\\":
                depth -= 1
            index += 1
        if depth == 0:
            item = body[start : index - 1].strip()
            if item:
                items.append(item)
    return items


def _clean_chrome_lines(raw: str) -> str:
    """Keep section-level wrapper lines, dropping comment/skip plumbing."""
    kept = [
        line.rstrip()
        for line in raw.splitlines()
        if line.strip() and not _HEADER_NOISE_PATTERN.match(line)
    ]
    return "\n".join(kept)


def _parse_section_entries(
    section_name: str, section_text: str
) -> tuple[list[TemplateEntry], str, str]:
    """Parse a section's tagged entries; returns (entries, prefix, suffix).

    prefix/suffix are section-level wrapper lines around the entries (e.g.
    Jake-style \\resumeSubHeadingListStart / \\resumeSubHeadingListEnd) that
    must be re-emitted for the render to match the template's structure.
    """
    for list_begin_pat, list_end_pat, item_pat, item_style in LIST_CONVENTIONS:
        pattern = re.compile(
            r"^%\s*\[([a-z][a-z0-9_, ]*)\]\s*\n(.*?)"
            + list_begin_pat
            + r"(.*?)"
            + list_end_pat,
            re.MULTILINE | re.DOTALL,
        )
        matches = list(pattern.finditer(section_text))
        if not matches:
            continue

        entries: list[TemplateEntry] = []
        for match in matches:
            categories = tuple(
                part.strip() for part in match.group(1).split(",") if part.strip()
            )
            header, header_smallskip = _clean_header_lines(match.group(2))
            if not header:
                continue
            list_begin = list_begin_pat.replace("\\\\", "\\").replace("\\{", "{").replace("\\}", "}")
            if item_style == "env":
                # Text before the first \item is list preamble — e.g.
                # [leftmargin=0.15in, label={...}] — never a bullet; it rendered
                # as stray "in, label=" text (rickydisappoints, 2026-09-14).
                preamble, *items = re.split(item_pat, match.group(3))
                options = preamble.strip()
                if options.startswith("["):
                    list_begin += options
                bullets = tuple(
                    _join_line_broken_hyphens(bullet.strip()) for bullet in items if bullet.strip()
                )
            else:
                bullets = tuple(
                    _join_line_broken_hyphens(bullet)
                    for bullet in _extract_braced_items(match.group(3), item_pat)
                )
            if not bullets:
                continue
            title = _extract_entry_title(header)
            entries.append(
                TemplateEntry(
                    entry_id=_slugify(title),
                    section=section_name,
                    categories=categories,
                    header=header,
                    bullets=bullets,
                    title=title,
                    smallskip=header_smallskip
                    or _preceded_by_smallskip(section_text, match.start()),
                    list_begin=list_begin,
                    list_end=list_end_pat.replace("\\\\", "\\").replace("\\{", "{").replace("\\}", "}"),
                    item_command=item_pat.replace("\\\\", "\\").replace(r"\b", ""),
                    item_style=item_style,
                )
            )
        if not entries:
            continue

        section_command_end = SECTION_PATTERN.search(section_text)
        content_start = section_command_end.end() if section_command_end else 0
        prefix = _clean_chrome_lines(section_text[content_start : matches[0].start()])
        suffix = _clean_chrome_lines(section_text[matches[-1].end() :])
        return entries, prefix, suffix

    return [], "", ""


def parse_baseinfo_blocks(baseinfo_text: str) -> tuple[dict[str, str], str]:
    """Extract per-entry background facts and candidate-level profile facts.

    Baseinfo entries start with the same "[tag] Title..." labels the template
    uses, so each block maps to catalog entries by category tag. Returns
    ({tag: block_text}, profile_header_text). Machine-oriented sections like
    SKILL ANCHORS carry no [tag] blocks and are naturally skipped.
    """
    scope = baseinfo_text

    first_section = re.search(r"^==\s", scope, re.MULTILINE)
    profile = scope[: first_section.start()].strip() if first_section else scope.strip()

    blocks: dict[str, str] = {}
    block_pattern = re.compile(
        r"^\[([a-z][a-z0-9_, ]*)\]\s*(.+?)(?=^\[[a-z]|^==\s|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    for match in block_pattern.finditer(scope):
        text = match.group(2).strip()
        if not text:
            continue
        for tag in match.group(1).split(","):
            tag = tag.strip()
            if tag:
                blocks[tag] = f"{blocks[tag]}\n{text}" if tag in blocks else text
    return blocks, profile


#: Words that name a KIND of role or project rather than which one it is, so a
#: shared one proves nothing about two headings describing the same entry.
_GENERIC_HEADING_WORDS = frozenset(
    "intern internship co-op coop student developer development engineer engineering "
    "software hardware technical team member lead senior junior assistant analyst "
    "specialist manager instructor project projects system systems app application "
    "remote present and the for with of in at on to".split()
)


def _heading_identity(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9][a-z0-9+#-]{2,}", text.lower())
        if word not in _GENERIC_HEADING_WORDS
    }


_MONTH_WORDS = frozenset(
    "jan feb mar apr may jun jul aug sep sept oct nov dec january february march "
    "april june july august september october november december".split()
)

#: The first "[tag] heading" line of each baseinfo block; same shape
#: parse_baseinfo_blocks reads.
_BASEINFO_LABEL_PATTERN = re.compile(r"^\[([a-z][a-z0-9_, ]*)\][ \t]*(.*)$", re.MULTILINE)


def _heading_slug(heading: str, taken: set[str]) -> str:
    """A tag naming the role a heading describes: "City of Markham" -> city_markham.

    Dates and months are skipped so the tag names the role, not when it ran.
    """
    words = [
        word
        for word in re.findall(r"[a-z][a-z0-9]*", heading.lower().split("—")[0])
        if word not in _GENERIC_HEADING_WORDS and word not in _MONTH_WORDS
    ]
    base = "_".join(words[:2]) or "retired"
    slug, n = base, 2
    while slug in taken:
        slug, n = f"{base}{n}", n + 1
    return slug


def reconcile_baseinfo_blocks(
    baseinfo_path: Path,
    catalog: "TemplateCatalog",
    baseinfo_text: str,
    dry_run: bool = False,
) -> tuple[str, list[str]]:
    """Re-point baseinfo blocks the template has moved away from, on disk.

    A block whose heading names none of the entries carrying its tag is either
    tagged for a different entry (retag it to that entry) or describes a role
    the template no longer has (give it its own tag, so its facts stay in the
    file without attaching to the entry that replaced it). An entry left
    without any block gets an empty stub to fill in. Ambiguous cases — the
    heading names two entries equally — are left for drop_mismatched_baseinfo_blocks.
    """
    labels = list(_BASEINFO_LABEL_PATTERN.finditer(baseinfo_text))
    if not labels:
        return baseinfo_text, []

    def owners(tags: set[str]) -> list[TemplateEntry]:
        return [e for e in catalog.entries if tags & set(e.categories)]

    def describes(entry: TemplateEntry, heading_words: set[str]) -> bool:
        entry_words = _heading_identity(entry.title)
        return not entry_words or not heading_words or bool(entry_words & heading_words)

    parsed = []
    for match in labels:
        tags = {t.strip() for t in match.group(1).split(",") if t.strip()}
        parsed.append((match, tags, _heading_identity(match.group(2))))

    # Entries some block already describes correctly: never retag onto those.
    described = {
        entry.entry_id
        for _, tags, words in parsed
        for entry in owners(tags)
        if describes(entry, words)
    }
    taken = {t for _, tags, _ in parsed for t in tags} | {
        t for e in catalog.entries for t in e.categories
    }

    replacements: list[tuple[int, int, str]] = []
    messages: list[str] = []
    for match, tags, words in parsed:
        tag_owners = owners(tags)
        if not tag_owners or not words or any(describes(e, words) for e in tag_owners):
            continue
        scored = sorted(
            ((len(_heading_identity(e.title) & words), e) for e in catalog.entries),
            key=lambda pair: -pair[0],
        )
        best_score, best = scored[0] if scored else (0, None)
        tied = len(scored) > 1 and scored[1][0] == best_score
        heading = match.group(2).strip()[:60]
        if best is not None and best_score > 0:
            if tied or best.entry_id in described:
                continue
            new_label = ", ".join(best.categories)
            described.add(best.entry_id)
            messages.append(f"Retagged baseinfo [{match.group(1)}] {heading!r} as [{new_label}] to match the template")
        else:
            new_label = _heading_slug(heading, taken)
            messages.append(
                f"Baseinfo [{match.group(1)}] {heading!r} is no longer in the template; "
                f"kept its facts under [{new_label}]"
            )
        taken.add(new_label)
        replacements.append((match.start(1), match.end(1), new_label))

    if not replacements:
        return baseinfo_text, []

    new_text = baseinfo_text
    for start, end, label in sorted(replacements, reverse=True):
        new_text = new_text[:start] + label + new_text[end:]

    # Stub every entry left without a block at the end of its baseinfo section.
    covered = set(parse_baseinfo_blocks(new_text)[0])
    for entry in catalog.entries:
        if covered & set(entry.categories):
            continue
        label = ", ".join(entry.categories)
        stub = f"[{label}] {entry.title}\nNotes:\n\n"
        section = _infer_baseinfo_section(entry.section)
        header = re.search(rf"^==\s*{re.escape(section)}\s*==[ \t]*\n", new_text, re.MULTILINE | re.IGNORECASE)
        if header:
            nxt = re.search(r"^==\s", new_text[header.end():], re.MULTILINE)
            pos = header.end() + nxt.start() if nxt else len(new_text)
            new_text = new_text[:pos].rstrip() + "\n\n" + stub + new_text[pos:]
        else:
            new_text = new_text.rstrip() + f"\n\n== {section} ==\n\n" + stub
        covered.update(entry.categories)
        messages.append(f"Added baseinfo stub for [{label}] {entry.title}")

    if not dry_run:
        try:
            baseinfo_path.write_text(new_text, encoding="utf-8")
        except OSError as exc:
            messages.append(f"could not write {baseinfo_path.name}: {exc}")
    return new_text, messages


def drop_mismatched_baseinfo_blocks(catalog: "TemplateCatalog") -> list[str]:
    """Detach [tag] background blocks whose heading names a different entry.

    A replaced template entry otherwise inherits the old role's "verified" facts
    (2026-09-14: Markham metrics printed under Constellation). Kept when either
    side has no distinctive words to compare.
    """
    messages: list[str] = []
    for entry in catalog.entries:
        entry_words = _heading_identity(entry.title)
        for tag in entry.categories:
            block = catalog.baseinfo_blocks.get(tag)
            if not block or not entry_words:
                continue
            heading_words = _heading_identity(block.strip().splitlines()[0])
            if heading_words and not (entry_words & heading_words):
                del catalog.baseinfo_blocks[tag]
                messages.append(
                    f"{entry.entry_id}: ignoring baseinfo [{tag}] — it describes "
                    f"{block.strip().splitlines()[0][:60]!r}, not this entry"
                )
    return messages


def parse_skill_anchors(baseinfo_text: str) -> tuple[str, ...]:
    """Parse the candidate's real toolset from baseinfo's SKILL ANCHORS section.

    Lines look like "Languages: JavaScript/Node.js, Java, Python, ..." — every
    comma-separated token after a label is an anchor. Returns lowercase tokens;
    empty when the profile has no such section (check disabled).
    """
    match = re.search(
        r"==\s*SKILL ANCHORS\s*==(.*?)(?:\n==\s|\Z)",
        baseinfo_text,
        re.DOTALL | re.IGNORECASE,
    )
    if not match:
        return ()
    anchors: list[str] = []
    for line in match.group(1).splitlines():
        _, _, values = line.partition(":")
        for token in (values if values else line).split(","):
            cleaned = token.strip().lower()
            if cleaned and len(cleaned) < 60:
                anchors.append(cleaned)
                # "JavaScript/Node.js" should also anchor its parts.
                for part in cleaned.split("/"):
                    part = part.strip()
                    if part and part not in anchors:
                        anchors.append(part)
    return tuple(dict.fromkeys(anchors))


def parse_skill_anchor_display(baseinfo_text: str) -> dict[str, str]:
    """Map each lowercase skill anchor to its originally-cased form.

    Mirrors parse_skill_anchors' tokenizing exactly, but keeps the raw casing
    ("PostgreSQL") instead of lowercasing, so the prompt can show tools with
    correct capitalization instead of the lowercase form used for matching.
    First occurrence wins; empty when the profile has no SKILL ANCHORS section.
    """
    match = re.search(
        r"==\s*SKILL ANCHORS\s*==(.*?)(?:\n==\s|\Z)",
        baseinfo_text,
        re.DOTALL | re.IGNORECASE,
    )
    if not match:
        return {}
    display: dict[str, str] = {}
    for line in match.group(1).splitlines():
        _, _, values = line.partition(":")
        for token in (values if values else line).split(","):
            cleaned = token.strip()
            key = cleaned.lower()
            if cleaned and len(cleaned) < 60:
                display.setdefault(key, cleaned)
                for part in cleaned.split("/"):
                    part = part.strip()
                    part_key = part.lower()
                    if part:
                        display.setdefault(part_key, part)
    return display


# ---------------------------------------------------------------------------
# Prompt + response parsing
# ---------------------------------------------------------------------------

# Character budget for the job-description excerpt inside prompts. Kept at
# 4500 because the whole prompt must fit Groq's 24k ceiling and
# _truncate_prompt_for_provider cuts from the END — where the output-format
# rules live — so inflating the excerpt risks losing the JSON contract.
JOB_DESCRIPTION_EXCERPT_CHARS = 4500

# Below this much real posting body, "tailoring" is guesswork off the job
# title. Observed on a Glassdoor listing whose scrape returned nothing but the
# metadata header, where the build still reported "14 bullets, 10 tailored" —
# ten bullets rewritten toward a posting the model had never seen.
THIN_JOB_DESCRIPTION_CHARS = 400


def usable_job_description_chars(description: str) -> int:
    """Length of the real posting body, ignoring the scraper's metadata header.

    A description that is only "Source site: …/Posting URL: …/Title: …" is
    ~200 characters of plumbing and zero characters of job, so raw ``len()``
    cannot tell a thin scrape from a short posting.
    """
    body: list[str] = []
    for line, header in _listing_lines(description or ""):
        if not line.strip():
            continue
        if header:
            # Only the description label carries body text worth counting;
            # the title is what the thin-scrape case already has.
            if header.group(1).lower() == "description":
                body.append(header.group(2))
            continue
        body.append(line)
    return len(URL_IN_TEXT_PATTERN.sub(" ", " ".join(body)).strip())

_REQUIREMENT_SEGMENT_PATTERN = re.compile(
    r"requir|qualif|skill|proficien|experience (?:with|in)|must[- ]have"
    r"|nice[- ]to[- ]have|familiar|degree|years of|knowledge of|competenc",
    re.IGNORECASE,
)


_EEO_EMPLOYER = re.compile(
    r"\b([A-Z][\w&.-]*(?: [A-Z][\w&.-]*){0,3}) is (?:an? |proud to be an? )?equal (?:employment )?opportunity"
)


#: "Powered by JazzHR 474VKBnjZW" -- the ATS vendor's footer and its tracking
#: id. Anchored on the vendor NAME, never on "powered by" alone: 25 of 1,302
#: harvested descriptions match the bare phrase and they include real job text
#: like "powered by our electricity", which must survive (2026-09-16).
#: The vendor list is the scraper's own, not one hand-copied from the postings
#: that happened to be looked at: data/dead_slugs/<vendor>.json is the
#: authoritative set this bot already tracks. Hardcoding the handful of names
#: seen during one investigation let "Powered by Oracle <trackingid>" through
#: while JazzHR was caught, even though oracle.json sits in that directory.
ATS_VENDOR_NAMES = (
    "applicantpro", "ashby", "bamboohr", "breezy", "greenhouse", "icims",
    "jazzhr", "jobvite", "lever", "oracle", "paylocity", "personio",
    "recruitee", "rippling", "smartrecruiters", "teamtailor", "workable",
    "workday", "taleo", "myworkdayjobs", "ukg", "ultipro", "adp", "eightfold",
    "gem", "manatal", "pinpoint",
)
_ATS_FOOTER = re.compile(
    r"(?i)powered by\s+(?:" + "|".join(ATS_VENDOR_NAMES) + r")\b\S*(?:\s+[A-Za-z0-9]{5,})?"
)

#: The job board's own metadata block, which the scrape flattens into the end of
#: the description: "Seniority level Not Applicable Employment type Full-time
#: Job function Quality Assurance Industries Appliances, Electrical, and
#: Electronics Manufacturing". Present in 4.7% of 1,302 harvested descriptions.
#: The Industries VALUE was bolded into a rendered bullet as a domain the
#: candidate claimed expertise in ("...quality control metrics for
#: \textbf{Appliances,} Electrical, and Electronics Manufacturing", 2026-09-16).
#: Anchored to the trailing block so a posting that uses the words in real prose
#: ("this is a senior level role") is untouched.
_BOARD_META_FOOTER = re.compile(
    r"(?i)\s*Seniority level\b.{0,500}$"
)


# Boilerplate families identified empirically (2026-09-16) by counting how
# many DISTINCT COMPANIES repeat each sentence across 1,281 harvested Discord
# postings. Counting companies rather than postings matters: one employer
# posting 40 near-identical roles would otherwise look like boilerplate.
#
# These run BEFORE the MiniLM classifier, not instead of it. Scored against
# the deployed posting_encoder, only the EEO family clears the 0.70
# threshold (p=0.888); accommodation lands at 0.578, apply-anyway at 0.46-0.50,
# "only those selected" is called COMPANY_CONTEXT at 0.380 and the AI-screening
# disclosure SKILL_DUTY at 0.437. Dropping the rules for the model alone
# therefore let four of the five families straight back into the prompt the
# LLM reads and into _extract_jd_tools. The model still earns its keep on the
# long tail no rule enumerates; the rules pin down the fixed-phrasing families
# the model is soft on.
#
# Each cue must identify the family by wording no real requirement sentence
# uses -- "do not meet all", "replace human judgment", "only those selected"
# -- because a whole sentence is dropped on a match.
_BOILERPLATE_FAMILY_CUES = tuple(re.compile(pattern, re.I) for pattern in (
    # Perks and benefits runs. Scrapers flatten these into one long line with
    # no sentence punctuation, so a company name inside one ("GEI University
    # (GEIU) with Continuing Education Assistance") reads to the tool
    # extractor exactly like a capitalised product name.
    r"\b(?:cell\s+phone|clothing|wellness|fitness|commuter|tuition)\s+(?:stipend|allowance|reimbursement|subsid)",
    r"\bcontinuing\s+education\s+assistance\b",
    r"\b(?:tuition|education)\s+reimbursement\b",
    r"\bhybrid\s+work\s+schedule",
    r"\bpaid\s+(?:time\s+off|parental\s+leave|vacation|holidays)\b",
    r"\b401\s?\(?k\)?|\brrsp\b|\bresp\b",
    r"\b(?:health|medical|dental|vision)\s*(?:,|and|&|/)?\s*(?:dental|vision|medical|insurance|benefits)\b",
    r"\bemployee\s+assistance\s+program\b",
    # Export-control and statute recitals. These name laws, not tools, but
    # "(EAR)" and "8 U.S.C." are shaped exactly like the acronyms the tool
    # extractor is looking for.
    r"\bexport\s+(?:control|administration\s+regulations)\b",
    r"\b(?:itar|ear)\s+(?:regulations|controlled|restrictions)\b",
    r"\b\d+\s*u\.?\s?s\.?\s?c\.?(?:\s|$)",
    r"\bprotected\s+individuals?\b",
    # Equal-opportunity / non-discrimination statements.
    r"equal\s+(?:employment\s+)?opportunit(?:y|ies)\s+(?:employer|workplace|provider)",
    r"without\s+regard\s+to\s+(?:age|race|gender|sex|ancestry|citizenship|colou?r|religion|national)",
    r"\bcommitted\s+to\s+(?:building\s+|fostering\s+|creating\s+)?(?:an?\s+)?(?:diverse|inclusive|equitable)\b",
    # The standalone diversity statement. Named as a noun phrase it is always
    # a values blurb, never a duty, and "Diversity & Inclusion is part of our
    # DNA." is what put DNA on a rendered resume as a claimed tool.
    r"\bdiversity\s*(?:,\s*equity\s*)?(?:,|&|and)\s*inclusion\b",
    r"\bwe\s+(?:celebrate|embrace|value|champion)\s+diversity\b",
    # Accommodation notices.
    r"accommodat\w*\b[^.!?]{0,140}\b(?:request|selection\s+process|recruitment\s+process|application\s+process|disabilit)",
    r"\b(?:request|require|need)\w*\s+(?:an?\s+)?accommodation",
    # "Apply even if you do not tick every box" encouragement.
    r"\bdo\s*n[o’\']?t\s+meet\s+(?:all|every|100)",
    r"\b\d{2,3}\s?%\s+of\s+the\s+(?:criteria|qualifications|requirements)",
    r"\bstudies\s+have\s+shown\s+that\s+(?:many\s+)?(?:applicants|candidates|women|people)",
    r"\bencourage\s+you\s+to\s+apply\s+(?:even\s+)?if\b",
    # "Only those selected will be contacted" / thank-you closers.
    r"\bonly\s+those\s+(?:candidates\s+|applicants\s+)?(?:selected|shortlisted|chosen)\b",
    r"\bthank\s+all\s+(?:applicants|candidates)\s+for\b",
    # AI-screening disclosures (new family, spreading since mid-2026).
    r"\breplace\s+human\s+judg",
    r"\bhiring\s+decisions\s+(?:are|remain)\b[^.!?]{0,60}\bhumans?\b",
    r"\b(?:ai|artificial\s+intelligence)\b[^.!?]{0,80}\b(?:screen|assess|evaluat|review)\w*\s+(?:your\s+)?applicat",
))


# The negative lookbehind keeps a dotted acronym in one piece: without it
# "Protected individuals under 8 U.S.C. apply." split after "U.S.C.", and
# scrubbing the statute clause left a bare "apply." behind.
#
# A line break ends a sentence too. Bullet lists rarely carry full stops, so
# without it a whole list read as ONE sentence, and a single "paid time off"
# bullet deleted every requirement above it: Robinhood's "Swift ... UIKit ...
# Core Animation" list went whole. On 304 held-out postings this scrub was
# removing 6.5% of the content characters before any model saw them
# (scripts/posting_terms_e2e.py, 2026-10-07).
_SENTENCE_BREAK = re.compile(r"(?<![A-Z]\.[A-Z]\.)(?<=[.!?])\s+|[ \t]*\n\s*")
# Clause openers a boilerplate tail can hide behind inside a flattened run:
# "... Open source projects Applicants : Qualcomm is an equal opportunity
# employer."  Cutting from the colon keeps the requirements in front of it.
_CLAUSE_BREAKS = ".;:\u2022"


def _scrub_boilerplate_families(text: str) -> str:
    """Cut known boilerplate families out, keeping the posting's own text.

    Deletes a whole sentence when the cue is the sentence, and only the tail
    when the cue sits behind a clause boundary -- the case scrapers create by
    flattening a requirements list and its closing EEO line into one
    sentence. A sentence no cue matches is never touched, so a description
    carrying no boilerplate comes back byte-identical.
    """
    cuts: list[tuple[int, int]] = []
    position = 0
    breaks = [*_SENTENCE_BREAK.finditer(text), None]
    for separator in breaks:
        end = separator.start() if separator is not None else len(text)
        sentence = text[position:end]
        found = [
            match.start()
            for match in (cue.search(sentence) for cue in _BOILERPLATE_FAMILY_CUES)
            if match
        ]
        if found:
            first = min(found)
            boundary = max(sentence.rfind(character, 0, first) for character in _CLAUSE_BREAKS)
            if boundary < 0:
                cuts.append((position, end))
            else:
                # Take the opener with the tail. A colon or bullet only
                # introduced the boilerplate ("Applicants :"), so leaving it
                # behind hangs punctuation off the end of real text; a full
                # stop ends the clause in front and stays.
                cut_from = boundary + 1 if sentence[boundary] == "." else boundary
                while cut_from > 0 and sentence[cut_from - 1].isspace():
                    cut_from -= 1
                cuts.append((position + cut_from, end))
        if separator is None:
            break
        position = separator.end()
    if not cuts:
        return text
    kept: list[str] = []
    cursor = 0
    for cut_start, cut_end in cuts:
        kept.append(text[cursor:cut_start])
        cursor = cut_end
    kept.append(text[cursor:])
    # Only reached when something was removed: the separators on both sides
    # of a deleted sentence would otherwise leave a double space behind.
    return re.sub(r"[ \t]{2,}", " ", "".join(kept)).strip()

def strip_listing_plumbing(text: str, *, drop_company_context: bool = False) -> str:
    """Remove scrape artifacts, then let the posting head judge content."""
    from services.resumes import posting_terms

    scrubbed = _scrub_listing_plumbing(text)
    # With the term tagger deployed, a posting's encoder pass is the tagger's:
    # it leaves the pooled vectors the posting head reads below in the engine
    # cache, and the JD tool picks later in the build read its spans back. In
    # the other order a build encoded the posting three times (~2 s each on
    # the bot's CPU). Without a tagger this returns at once.
    posting_terms.posting_terms(scrubbed)
    return retain_resume_relevant_text(scrubbed, drop_company_context=drop_company_context)


def _scrub_listing_plumbing(text: str) -> str:
    """Scrape artifacts out (URLs, ATS and board footers, postcodes, boilerplate families); no model."""
    text = URL_IN_TEXT_PATTERN.sub(" ", "\n".join(
        line for line in text.splitlines()
        if not re.match(r"\s*(?:Source site|Posting URL|Apply URL)\s*:", line, re.I)
    ))
    text = _ATS_FOOTER.sub(" ", text)
    text = _BOARD_META_FOOTER.sub(" ", text)
    # Boilerplate removal used to live only in _extract_jd_tools, so it
    # protected the TOOL LIST and nothing else: the prompt the model reads to
    # write bullets still carried every EEO, perks and accommodation sentence.
    # Doing it here covers both callers.
    #
    # It does NOT buy the excerpt more requirement text, which is the obvious
    # thing to assume: measured over 200 postings, excerpts went 3457 -> 3405
    # chars and requirement segments 4.92 -> 4.91, with 7 postings gaining and
    # 7 losing. Most descriptions already fit under the excerpt budget, so
    # freeing space adds nothing. The benefit is less noise in the prompt, not
    # more signal (2026-09-16).
    # Boilerplate removal used to live only in _extract_jd_tools, so it
    # protected the TOOL LIST and nothing else: the prompt the model reads to
    # write bullets still carried every EEO, perks and accommodation sentence,
    # and those sentences also competed for the description excerpt's character
    # budget against the requirement text the tailoring actually needs. Doing it
    # here covers both callers.
    # Contact footers: "ON L5L 0B9" put "L5L" on a resume as a tool.
    text = re.sub(r"\b[A-Z]\d[A-Z] ?\d[A-Z]\d\b|\S+@\S+\.\w+", " ", text).strip()
    return _scrub_boilerplate_families(text)


def excerpt_job_description(
    description: str, limit: int = JOB_DESCRIPTION_EXCERPT_CHARS, *, drop_company_context: bool = False
) -> str:
    """Budgeted excerpt that keeps requirement text from beyond the head cut.

    Descriptions arrive whitespace-flattened and head-truncated upstream
    (compact_job_description caps at 7000 chars); a plain head slice at 4500
    then drops the tail — which is where postings usually put the
    requirements/qualifications lists the tailoring most needs. Under the
    same budget, spend ~55% on the head and the rest on requirement-shaped
    sentences salvaged from the truncated portion.
    """
    description = strip_listing_plumbing(description, drop_company_context=drop_company_context)
    if len(description) <= limit:
        return description

    head_budget = (limit * 11) // 20
    boundary = description.rfind(". ", 0, head_budget)
    cut = boundary + 1 if boundary > head_budget // 2 else head_budget
    head = description[:cut].rstrip()

    marker = " [...] "
    remaining = limit - len(head) - len(marker)
    tail_segments: list[str] = []
    used = 0
    if remaining > 80:
        for segment in re.split(r"(?<=[.!?])\s+", description[cut:]):
            segment = segment.strip()
            if not segment or not _REQUIREMENT_SEGMENT_PATTERN.search(segment):
                continue
            cost = len(segment) + 1
            if used + cost > remaining:
                continue
            tail_segments.append(segment)
            used += cost

    if not tail_segments:
        return description[:limit].rstrip()
    return head + marker + " ".join(tail_segments)


_KNOWN_TECH_TERMS = frozenset({
    "active directory", "jira", "servicenow", "zendesk", "salesforce",
    "windows server", "windows", "linux", "macos", "ios", "android",
    "aws", "azure", "gcp", "google cloud", "heroku", "digitalocean",
    "kubernetes", "k8s", "terraform", "ansible", "puppet", "chef",
    "jenkins", "circleci", "travis", "github actions", "gitlab ci",
    "ci/cd", "devops", "sre", "agile", "scrum", "kanban", "waterfall",
    "itil", "cobit", "prince2", "pmp", "six sigma", "lean",
    "powershell", "bash", "shell", "zsh",
    "tcp/ip", "dns", "dhcp", "vpn", "ssl", "tls", "ssh", "http",
    "ldap", "snmp", "smtp", "ftp", "sftp", "nfs", "samba",
    "cisco", "juniper", "fortinet", "palo alto",
    "vmware", "hyper-v", "virtualbox", "proxmox", "esxi",
    "splunk", "datadog", "grafana", "prometheus", "nagios", "elk",
    "mongodb", "redis", "mysql", "mariadb", "oracle", "cassandra",
    "dynamodb", "elasticsearch", "neo4j",
    "hadoop", "spark", "airflow", "databricks", "snowflake",
    "sap", "oracle erp", "netsuite", "workday",
    "figma", "sketch", "adobe xd", "invision",
    "photoshop", "illustrator", "after effects", "premiere",
    "unity", "unreal", "blender", "maya", "autocad", "solidworks",
    "matlab", "simulink", "labview", "spice", "ltspice",
    "jmeter", "selenium", "cypress", "playwright", "postman",
    "swagger", "openapi", "graphql", "grpc", "rest", "soap",
    "rabbitmq", "activemq", "celery", "sidekiq",
    "nginx", "apache", "iis", "caddy", "traefik",
    "spring", "spring boot", ".net", "asp.net", "django", "rails",
    "laravel", "express", "nest.js", "next.js", "nuxt",
    "vue", "angular", "svelte", "ember", "backbone",
    "flutter", "react native", "xamarin", "ionic", "cordova",
    "kotlin", "swift", "objective-c", "go", "golang", "rust", "scala",
    "r", "julia", "perl", "ruby", "php", "lua", "elixir", "erlang",
    "haskell", "clojure", "f#", "ocaml", "zig", "nim",
    "pytorch", "keras", "hugging face", "opencv", "nltk", "spacy",
    "tableau", "power bi", "looker", "qlik", "domo",
    "confluence", "notion", "asana", "trello", "monday.com",
    "slack", "microsoft teams", "zoom", "webex",
    "git", "svn", "mercurial", "perforce",
    "sccm", "intune", "jamf", "bigfix", "autopilot",
    "group policy", "gpo", "wsus", "wds",
    "exchange", "office 365", "microsoft 365", "sharepoint",
    "google workspace", "google suite", "gmail", "google docs",
    "comptia", "comptia a+", "ccna", "ccnp", "ccie",
    "okta", "auth0", "saml", "oauth", "sso",
    "bitbucket", "pagerduty", "opsgenie", "victorops",
    "new relic", "appdynamics", "dynatrace",
    "docker compose", "helm", "istio", "envoy",
    "supabase", "firebase", "amplify", "vercel", "netlify",
    "webpack", "vite", "rollup", "esbuild", "parcel",
    "jest", "mocha", "pytest", "junit", "nunit", "rspec",
    "storybook", "chromatic",
})


# The counterpart to _KNOWN_TECH_TERMS for every field that is not software.
# Same job, same matching rules, same reason it has to exist: a single
# capitalised word ("Epic", "Westlaw", "Creo", "Xero", "Cerner") carries no
# shape signal, so the extractor can only know it by name. Kept as a separate
# set rather than merged into _KNOWN_TECH_TERMS so the existing set keeps
# meaning "software/IT" for the emphasis paths that reference it, and so a
# test asserting on either one stays readable.
_KNOWN_DOMAIN_TERMS = frozenset({
    # healthcare / nursing / allied health
    "epic systems", "cerner", "meditech", "allscripts", "athenahealth",
    "nextgen healthcare", "pointclickcare", "emr", "ehr", "pacs", "his",
    "cpoe", "icd-10", "cpt", "snomed", "hl7", "fhir", "hipaa", "phipa",
    "acls", "bls", "pals", "nrp", "cpr", "phlebotomy",
    # accounting / finance / insurance
    "quickbooks", "xero", "sage", "freshbooks", "myob", "great plains",
    "yardi", "appfolio", "bloomberg terminal", "capital iq", "factset",
    "morningstar direct", "gaap", "ifrs", "asc 606", "sox", "us gaap",
    "cpa", "cfa", "cma", "cia", "series 7", "series 63", "frm",
    # legal / compliance / policy
    "westlaw", "lexisnexis", "relativity", "clio", "practicepanther", "ironclad", "docusign",
    "gdpr", "ccpa", "pipeda", "foia",
    # mechanical / civil / manufacturing / trades
    "creo", "catia", "nx", "inventor", "fusion 360", "onshape", "abaqus",
    "ansys", "comsol", "star-ccm+", "ls-dyna", "hypermesh", "nastran",
    "revit", "civil 3d", "staad", "sap2000", "etabs", "bluebeam",
    "primavera", "procore", "bim 360", "mastercam", "gd&t", "asme y14.5",
    "iso 9001", "as9100", "iatf 16949", "nfpa", "asme", "astm", "cwb",
    "gmp", "haccp", "osha", "whmis", "fmea", "spc",
    "cnc", "plc", "scada", "hmi", "allen-bradley", "siemens tia",
    # electrical / computer engineering
    #
    # The widest block on purpose: ECE is this profile's own field, and it is
    # the one where the shape pass helps least. Half of ECE tooling is a plain
    # capitalised word with no interior capital, no digit and no dot —
    # Altium, Vivado, Quartus, Keil, Xilinx, Arduino — so shape alone returns
    # nothing for a whole posting. Names that DO carry shape (STM32, KiCad,
    # LTspice, ModelSim, IPC-A-610, I2C, FPGA) are deliberately left out; the
    # shape pass already takes them and a duplicate entry earns nothing.
    #
    # "verilog" and "vhdl" also appear in _BOLDWORTHY_LOWERCASE_TOOLS. That is
    # intentional, not a duplicate to clean up: the two sets answer different
    # questions (may this be BOLDED vs may this be INJECTED), and the comment
    # on that set says it must only ever decide emphasis.
    "verilog", "vhdl", "systemverilog", "altium", "vivado", "quartus",
    "multisim", "proteus", "allegro", "easyeda", "orcad", "xilinx",
    "altera", "zynq", "synopsys", "questasim", "pspice", "hfss",
    "keil", "segger", "platformio", "mbed", "arduino", "beaglebone",
    "freertos", "zephyr", "threadx", "vxworks", "autosar", "yocto",
    "buildroot", "codesys", "rockwell", "profibus", "ethercat", "modbus",
    "zigbee", "lora", "etap", "pscad", "powerworld", "digsilent",
    "can bus", "misra c", "iec 61508", "iso 26262", "do-178c", "ul 508a",
    "ipc-a-610", "ipc-2221", "rohs", "fe exam",
    "cst", "iar", "jetson", "mipi", "nucleo", "virtuoso",
    # education / social services
    "powerschool", "blackboard", "d2l", "brightspace", "moodle", "schoology",
    "google classroom", "clever", "iep", "ipp",
    # marketing / sales / creative
    "hubspot", "marketo", "pardot", "mailchimp", "klaviyo", "hootsuite",
    "sprout social", "google analytics", "ga4", "google ads", "meta ads",
    "semrush", "ahrefs", "screaming frog", "shopify", "woocommerce",
    "magento", "contentful", "wordpress", "webflow", "indesign",
    "premiere pro", "final cut", "davinci resolve", "canva",
    # HR / recruiting / operations
    "greenhouse ats", "lever ats", "icims", "taleo", "successfactors",
    "bamboo hr", "ceridian", "dayforce", "adp", "ukg", "kronos",
    "shrm-cp", "shrm-scp", "cphr", "phr", "sphr", "cpp",
    # supply chain / logistics / retail / hospitality
    "wms", "tms", "erp", "mrp", "epicor", "infor", "jd edwards",
    "manhattan associates", "blue yonder", "coupa", "ariba",
    "opera pms", "micros", "toast pos", "square pos", "lightspeed",
    "incoterms", "cdl", "iso 28000",
    # science / lab / environmental
    "lims", "elisa", "pcr", "qpcr", "hplc", "gc-ms", "lc-ms", "sem",
    "xrd", "ftir", "glp", "iso 17025",
    "spss", "stata", "sas", "prism", "graphpad",
    # public sector / real estate / general credentials
    "wcag", "aoda", "ada compliance", "pmp", "capm", "prince2 practitioner",
    "p.eng", "eit", "leed", "rics", "mls", "cmhc",
})
_CURATED_LOWER = frozenset(t.lower() for t in _KNOWN_TECH_TERMS | _KNOWN_DOMAIN_TERMS)


# Entries above that are also ordinary English in posting prose, so a bare
# match is not evidence the listing names the product. Same failure the
# "Spring 2027" -> Spring-the-framework and "engineering backbone" ->
# Backbone.js injections came from.
#
# Applied ONLY to JD injection, deliberately NOT merged into _SKIP_JD_INJECT:
# that set is also consulted by `_named_in_jd`, which ranks the candidate's OWN
# skills against the posting, and the two ask different questions. Injection
# asks "may I claim this tool?" — ambiguity should block it. Skills ranking
# asks "the candidate HAS this; does the posting want it?" — the item is
# already known to be real, so ambiguity is far less dangerous. Merging the
# two silently demoted NX, Inventor, Canva and ERP out of the top skills tier
# for profiles that genuinely list them, which is a regression against HEAD
# for every mechanical, design and operations profile.
_CONCEPT_NOT_TOOL = frozenset({
    # Architecture concepts, not tools anyone "has". The original author had
    # already put "rest" in _SKIP_JD_INJECT for exactly this reason; these are
    # the same class and the shape pass reaches them because they are short
    # all-caps tokens.
    #
    # Measured cost of leaving them in: an Electrical Engineering listing that
    # names NO tools at all ("circuit design, firmware, audio capture, Wi-Fi
    # connectivity, integration with a live backend API") yielded exactly one
    # term — API — and injecting it pushed the Skills line to "API, FastAPI"
    # in place of the candidate's real Altium and KiCad. HEAD extracted
    # nothing there and was BETTER for it: on a listing with no tools, adding
    # none is the correct answer.
    "api", "apis", "sdk", "ide", "gui", "cli", "crud", "mvc", "oop",
    "saas", "paas", "iaas", "b2b", "b2c", "kpi", "kpis", "roi", "sla",
    "sop", "sops", "ux", "ui", "http", "https", "url",
})
# The word collisions, plus the concepts. The trained term tagger reads the
# sentence, so only the concepts gate its output (structured._tagged_jd_tools).
_DOMAIN_AMBIGUOUS = frozenset({
    "nx", "sem", "his", "sage", "prism", "clever", "inventor", "triage",
    "asme", "square pos", "canva", "erp", "cpt",
}) | _CONCEPT_NOT_TOOL
# The concepts the tagger's output is gated on. REST joins them here rather
# than in _CONCEPT_NOT_TOOL: it already sits in _SKIP_JD_INJECT, and
# _DOMAIN_AMBIGUOUS must stay disjoint from that table (it also ranks the
# candidate's own skills).
_TAGGED_CONCEPTS = _CONCEPT_NOT_TOOL | {"rest"}


_SKIP_JD_INJECT = frozenset({
    "lean", "six sigma", "waterfall",
    "itil", "cobit", "prince2", "pmp",
    "comptia", "comptia a+", "ccna", "ccnp", "ccie",
    "teams", "rest",
    # Common-English-word / tech-term collisions (2026-07-17, found live: a
    # "Fall 2026 and Spring 2027" hiring-season sentence got "Spring" injected
    # as the Java framework into unrelated financial/robotics bullets AND the
    # Skills section). Each of these is overwhelmingly plain English in
    # ordinary JD prose, not the tool — unlike "windows"/"shell"/"oracle"/
    # "sap", whose tech sense dominates real postings and are left matchable.
    "spring", "go", "workday", "spark", "express", "helm", "celery",
    "airflow", "chef", "vite", "postman",
    # 2026-08-20, found live via a real strong-aggressive trial: a Greenhouse
    # posting's "build the engineering backbone that scales AI-assisted
    # development" injected "Backbone.js" into the Skills section — the
    # framework is legacy/rare in real postings, so the plain-English sense
    # dominates ("the backbone of X").
    "backbone",
})


# Things a posting names that are shaped exactly like tools and are not skills
# at all. Kept SEPARATE from _SKIP_JD_INJECT, which lists specific word/tool
# collisions ("spring", "go"): these are whole CATEGORIES of posting furniture,
# so the test below is structural and keeps working on postings nobody has seen
# yet. Measured over 1,281 freshly harvested Discord listings (2026-09-16),
# today's extractor offers every one of these to the Skills injector and to the
# bullet bolder: "Nice-to-Have" from 30 postings, R&D 75, PhD 46, LinkedIn 39,
# YouTube 38, P&WC 30, BLDG 29.
#
# This gate is about whether a term NAMES A SKILL, not about whether the
# candidate has it — so it applies in every mode, strong-aggressive included.
# That mode may claim skills the candidate does not own; a section heading is
# not a claim it could ever have meant to make.
_NON_SKILL_TERMS = frozenset({
    # Where the job was posted, or how you apply — never a tool the role uses.
    # Blocking these costs a genuine ATS administrator nothing: this gate only
    # filters what the POSTING may offer for injection, never what a candidate
    # already lists, so an owned "Taleo" is untouched.
    "linkedin", "youtube", "facebook", "twitter", "instagram", "glassdoor",
    "indeed", "ziprecruiter", "monster", "jazzhr", "greenhouse", "lever",
    "workable", "icims", "taleo", "myworkdayjobs", "smartrecruiters",
    "candidateexperience", "tae",
    # Departments and org units, not technologies.
    "r&d", "hr", "hq", "bldg", "ehs", "csr",
})

# Job-description section labels. "Nice-to-Have" is the clearest case: it is a
# HEADING introducing a list of tools, and the extractor was reading the
# heading itself as one of them.
_JD_SECTION_LABEL = re.compile(
    # The whole MoSCoW vocabulary, not just the three forms seen in one sample:
    # "Should-Have" is the same heading doing the same job.
    r"^(?:nice|must|should|could|good|won'?t)[- ]to[- ]haves?$"
    r"|^(?:nice|must|should|could|won'?t)[- ]haves?$"
    r"|^(?:key |core |main )?(?:requirement|qualification|responsibilit|"
    r"duti|accountabilit|competenc|deliverable)\w*$"
    r"|^(?:preferred|required|desired|essential|additional|bonus|asset)s?$"
    r"|^what (?:you|we)\b|^about (?:us|the|you)\b|^who you are$|^the role$",
    re.IGNORECASE,
)

# Location metadata written inline rather than as a "Location:" field, which the
# extractor's header handling already suppresses. A Bayshore HealthCare posting
# ended "Primary Location ON-Markham" and "ON-Markham" was rendered on a resume
# as a technical tool, next to Docker (2026-09-16). The shape is a province or
# state code joined to a place name. The PREFIX is checked against real
# province/state codes rather than "any two capitals": a shape rule alone also
# blocked "PS-Vita", and the file's own CD-ROM/MS-DOS principle says a
# product must not be collateral damage.
_PROVINCE_STATE_CODES = frozenset("""
AB BC MB NB NL NS NT NU ON PE QC SK YT
AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO
MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC
""".split())
_LOCATION_TAG = re.compile(r"^([A-Z]{2})-([A-Z][a-z][A-Za-z.'-]*)$")


def _is_location_tag(core: str) -> bool:
    match = _LOCATION_TAG.match(core)
    return match is not None and match.group(1) in _PROVINCE_STATE_CODES


def names_a_skill(term: str) -> bool:
    """Whether `term` is the kind of thing that can sit on a Skills line.

    A truth test about the TERM, not about the candidate and not about the
    posting: ownership is decided separately (and differently per mode). Used
    to keep posting furniture out of both the Skills section and the bullet
    bolder in every mode.
    """
    core = term.strip().strip(".,;:()[]{}'\"/-").strip()
    if not core:
        return False
    # _JD_CREDENTIALS is the existing home for "real, but not a tool"; it was
    # only ever consulted on the curated pass, which is how "PhD" reached
    # Skills through the shape pass.
    if core.lower() in _NON_SKILL_TERMS or core.lower() in _JD_CREDENTIALS:
        return False
    if _JD_SECTION_LABEL.match(core):
        return False
    if _is_location_tag(core):
        return False
    return True


def _courses_from_tail(tail: str) -> list[str]:
    """Coursework items from the Skills section's courses line, if it has one.

    Reads the template rather than a new profile file: the course list already
    lives there as a labelled Skills line ("Relevant Courses: ..."), so a
    profile that lists its coursework gets this for free and one that does not
    simply returns nothing. Matched on the LABEL only — the items themselves
    are course names and must not be pattern-guessed.
    """
    in_skills = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
            continue
        if not in_skills:
            continue
        core = line.rstrip()
        core = core[:-2].rstrip() if core.endswith("\\\\") else core
        match = re.match(r"^\\textbf\{([^}]*)\}\s*(.+)$", core)
        if not match or "course" not in match.group(1).lower():
            continue
        return [item.strip() for item in match.group(2).split(",") if item.strip()]
    return []


# Tokens shaped like a product/standard/credential name rather than prose.
# Deliberately STRICTER than _word_names_a_tool, which ends on "any capitalised
# word": that is right when judging a phrase the model already chose to bold
# inside a bullet, and catastrophic when sweeping a whole job posting, where
# "Toronto", "Responsibilities" and "Bachelor" are all capitalised. Only the
# four shapes below survive, and each one is field-neutral by construction:
#   all-caps acronym  PACS, GAAP, ERP, CAD, IEP, ACLS, DFM
#   digits/&/+/#      ISO 9001, GD&T, Y14.5, AS9100, C++
#   interior dot      Node.js, .NET
#   interior capital  QuickBooks, LexisNexis, PowerSchool, LabVIEW, CATIA
_JD_NAME_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9.+&#/-]*")

# Latin abbreviations and academic degrees are dot-shaped, so the dotted-name
# branch below used to take them. Observed in a real build: "e.g" bolded into
# a sentence ("uncovering critical \textbf{e.g.} patterns") and both "e.g" and
# "Ph.D" listed in the Skills section as tools the candidate has.
_JD_ABBREVIATIONS = frozenset({
    "i.e", "e.g", "etc", "vs", "approx", "no.", "dept", "inc", "ltd", "llc", "llp", "ulc", "gmbh",
    "ph.d", "m.sc", "b.sc", "m.eng", "b.eng", "m.a", "b.a", "u.s", "u.k",
})

# Compensation and benefits acronyms. Every posting has a perks section, none
# of it is a skill, and the shape pass cannot tell "RRSP" from "PACS" — both
# are bare all-caps. Read off a rendered PDF: an IT listing's benefits block
# put "RRSP", "EFAP", "Work-Life" and "Well-Being" on the candidate's Skills
# line as tools they claim to have. Canadian-heavy because this bot's channels
# are, with the common US equivalents alongside.
_JD_BENEFITS_TERMS = frozenset({
    "rrsp", "tfsa", "dpsp", "resp", "efap", "eap", "espp", "pto", "ltd",
    "std", "rsp", "401k", "hsa", "fsa", "cpp", "ei", "wsib", "lti", "rsu",
    "pension", "benefits", "perks", "vacation", "wellness",
    "hoopp", "hmo", "ppo", "roth", "omers", "healthcare spending account",
    # Equal-opportunity and accommodation boilerplate. Every posting carries a
    # paragraph of it, none of it is a skill, and it is all bare all-caps.
    "eeo", "vevraa", "ofccp", "adaaa", "lgbtq", "bipoc",
    # Corporate/financial boilerplate that reads as an acronym but names no
    # capability: "reporting to the CEO", "USD 60,000", "3.5 GPA".
    "ceo", "cfo", "coo", "cto", "usd", "cad$", "gpa", "arr", "mrr", "ebitda",
})

# Credentials are never INJECTED, only ever recognised.
#
# A tool can be claimed plausibly — a deployment bullet naming Docker is
# unremarkable. A credential cannot: you either hold it or you do not, and
# writing one onto a resume that lacks it is a lie rather than a stretch. The
# recruiter review found RPN, IEN, CNO and EIT injected onto a computer
# engineering student's bullets from a nursing and an engineering posting,
# which is claiming a nursing licence and a professional designation.
#
# These stay in _KNOWN_DOMAIN_TERMS on purpose: recognising "CPA" in a listing
# still matters for ranking a candidate who genuinely HAS it. Only the
# injection path is blocked.
_JD_CREDENTIALS = frozenset({
    "rn", "rpn", "lpn", "ien", "cno", "npn", "bls", "acls", "pals", "nrp",
    "cpa", "cfa", "cma", "cia", "frm", "series 7", "series 63", "mba",
    "p.eng", "eit", "peo", "pmp", "capm", "prince2 practitioner", "itil",
    "shrm-cp", "shrm-scp", "cphr", "phr", "sphr", "cdl", "fe exam",
    "comptia", "ccna", "ccnp", "ccie", "leed", "rics", "six sigma",
    # Degrees. Real credentials, but they belong to Education — a Skills line
    # reading "PhD, Python" is a category error, and pass 2's shape rules read
    # "PhD" as a product name (46 of 1,281 harvested postings, 2026-09-16).
    "phd", "ph.d", "msc", "m.sc", "bsc", "b.sc", "beng", "b.eng", "masc",
    "bs", "ba", "ms", "meng", "m.eng",
})

# "NLP-based", "Detail-Oriented", "Purpose-Driven", "Performance-Based": the
# posting describing the work or the candidate, never naming a product. Any
# lowercase participle tail too ("AI-powered" was bolded six times as a tool).
_JD_ADJECTIVE_TAIL = re.compile(
    r"-(?:based|oriented|driven|focused|facing|related|level|scale|friendly|"
    r"ready|centric|minded|savvy|specific|wide|first|paced|solving|making|"
    r"class|grade|style|type|like|capable|enabled|agnostic|(?-i:[a-z]+(?:ed|ing)))$",
    re.IGNORECASE,
)

# Title-Case-Hyphenated prose compounds. A posting capitalises these because
# they sit in a heading or a bullet, not because they name a product:
# "End-User", "Work-Life", "Well-Being", "Multi-Factor", "Cross-Functional".
# Found by reading a rendered PDF, not by any metric — an IT listing's BENEFITS
# section put "Work-Life", "Well-Being", "RRSP" and "EFAP" on the candidate's
# Skills line as tools they claim to have, and the extra items pushed the
# resume onto a second page.
#
# Real hyphenated product names survive because pass 1 runs first and the
# curated lists hold them ("Allen-Bradley", "IPC-A-610", "GC-MS"); shape alone
# was never a safe way to tell "Allen-Bradley" from "Work-Life".
_JD_TITLECASE_COMPOUND = re.compile(r"^[A-Z][a-z]+(?:-[A-Z][a-z]+)+$")


def _jd_token_names_a_tool(token: str) -> str | None:
    """The cleaned token when its SHAPE names something, else None."""
    core = token.strip(".,;:()[]{}'\"/-")
    if len(core) < 2:
        return None
    lowered = core.lower()
    if (
        lowered in _LISTING_STOPWORDS
        or lowered in _LISTING_CALENDAR_WORDS
        or lowered in _GENERIC_BOLD_WORDS
    ):
        return None
    if (
        lowered in _JD_ABBREVIATIONS
        or lowered in _JD_BENEFITS_TERMS
        or lowered in _JD_CREDENTIALS
    ):
        return None
    if _JD_ADJECTIVE_TAIL.search(core):
        return None
    if _JD_TITLECASE_COMPOUND.match(core):
        return None
    # Posting plumbing: job-key hex ids, "Ref#" labels and bare domains. A
    # bare "#" also broke the PDF compile once it reached Skills (2026-09-15).
    if "#" in core or re.fullmatch(r"[0-9a-f]{8,}", lowered):
        return None
    if re.search(r"\.(?:com|ca|org|net|io|dev|ai)$", lowered):
        return None
    # Slash compounds are handled by the caller, which splits them and asks
    # about each half. Rejecting them here would lose both halves whenever a
    # posting only ever writes the pair — "EMC/EMI considerations" and
    # "SCADA/HMI" name four real things between them and mention none of them
    # alone. The compounds that are genuinely one term (CI/CD, GC-MS) are
    # curated list entries, so pass 1 has already taken them.
    if "/" in core:
        return None
    # Roman numerals are seniority tags, not acronyms: "Engineer III",
    # "Analyst IV" and "Level II" are all over real postings, and "IV" reaching
    # a nursing bullet as a claimed skill is the same class of error as
    # "Spring" reaching one as a framework.
    if re.fullmatch(r"[IVXLC]{1,5}", core):
        return None
    # Three letters minimum. Two-letter all-caps tokens in a posting are
    # overwhelmingly the field or the department rather than a tool — EE, CS,
    # IT, HR, PM, QA — and "EE Co-op" offering \textbf{EE} back as a claimable
    # skill is noise in the injection budget. Everything worth having is
    # three or more: PCB, RTL, FEA, EMC, PLC, HMI, CAD, SQL, API.
    #
    # This rejects rather than falling through, because the interior-capital
    # test below would otherwise take them anyway: "EE"[1:] is "E", which is
    # not equal to "e", so every two-letter all-caps token reads as a name
    # there. A length gate alone was silently doing nothing.
    if core.isalpha() and core.isupper():
        return core if 3 <= len(core) <= 6 else None
    if re.search(r"[0-9#+&]", core) and re.search(r"[A-Za-z]{2}", core):
        return core
    if re.search(r"\.[A-Za-z0-9]", core):
        return core
    if core[1:] != core[1:].lower():
        # An interior capital says "product name" only when the token also
        # STARTS with one: LexisNexis, PowerSchool, QuickBooks, KiCad, PyTorch,
        # LTspice, ModelSim. A lowercase-initial interior capital is almost
        # always two words fused by a scrape. Real example from a live posting:
        # "pursuing a long-term" + "Interest in testing" arrived as
        # "long‑terInterest", and "terInterest" was rendered into the Skills
        # line as a tool. The rare genuine lowercase-initial names (iOS, macOS,
        # eBay) are curated, so pass 1 still takes them.
        return core if core[0].isupper() else None
    return None


def _extract_jd_tools(description: str, skill_anchors: tuple[str, ...]) -> list[str]:
    """Named tools/systems/standards/methods this listing asks for, in ANY field.

    The trained term tagger (posting_terms) decides when it is deployed and
    the encoder runs; otherwise the curated-and-shape rules below. On 304
    postings from employers the tagger never saw, against Opus labels, the
    rules found 32% of the terms at 54% exact precision and the tagger 75% at
    63% (scripts/posting_terms_e2e.py, 2026-10-07).
    """
    from services.resumes import posting_terms

    tagged = posting_terms.posting_terms(_scrub_listing_plumbing(description))
    if tagged is not None:
        return _tagged_jd_tools(description, tagged, skill_anchors)
    return _rules_jd_tools(description, skill_anchors)


def _listing_metadata_words(description: str) -> tuple[set[str], set[str], str]:
    """(employer and location words, title words, body text lowercased) of a listing."""
    # The employer names itself in its EEO line ("LDC is an equal opportunity
    # employer") even when the scrape has no Company field.
    fixed = {word.lower() for match in _EEO_EMPLOYER.finditer(description) for word in match.group(1).split()}
    title: set[str] = set()
    body: list[str] = []
    for line, header in _listing_lines(description):
        field = header.group(1).lower() if header else ""
        if field in {"company", "location"}:
            fixed.update(re.findall(r"[A-Za-z][A-Za-z0-9.+#-]*", header.group(2).lower()))
        elif field == "title":
            title.update(re.findall(r"[A-Za-z][A-Za-z0-9.+#-]*", header.group(2).lower()))
        else:
            body.append(line.lower())
    return fixed, title, "\n".join(body)


def _tagged_jd_tools(
    description: str, tagged, skill_anchors: tuple[str, ...], drops: list[tuple[str, str]] | None = None,
) -> list[str]:
    """The tagger's terms through the gates that still mean something for it.

    Order is the tagger's (TOOL, STANDARD, METHOD; then most-repeated), and
    each term is a posting_terms.JDTerm carrying its type and confidence for
    the Skills gate. `drops`, when given, collects (term, reason) for what a
    gate removed. Measured on 304 held-out postings (scripts/posting_terms_e2e.py):

    - CREDENTIAL terms are left out, as the rules leave out _JD_CREDENTIALS:
      a licence is a fact about the candidate, not a tool to inject.
    - Employer and location words are dropped. Title words only when the body
      never uses the term: suppressing every title word, as the rules do,
      threw away "Java" for a "Java Developer" posting, and two thirds of what
      that gate dropped were real terms.
    - _SKIP_JD_INJECT and the word-collision half of _DOMAIN_AMBIGUOUS are NOT
      applied. They exist because a list match cannot tell "Spring 2027" from
      the framework; the tagger reads the sentence, and 96% of what those
      lists dropped from its output were real terms (Postman, Spring, Airflow,
      Go). The concept words (_TAGGED_CONCEPTS: API, REST, UI, KPI) still
      are: they name no tool anyone has.
    """
    from services.resumes.posting_terms import JDTerm

    anchor_lower = {a.lower() for a in skill_anchors}
    suppressed, title_words, body = _listing_metadata_words(description)
    seen: set[str] = set()
    tools: list[str] = []

    def drop(term: str, reason: str) -> None:
        if drops is not None:
            drops.append((term, reason))

    for term in tagged:
        text = term.text.strip().strip(".,;:()[]{}'\"/-").strip()
        low = " ".join(text.lower().split())
        if len(low) < 2 or low in seen:
            continue
        if term.kind == "CREDENTIAL":
            drop(text, "credential")
            continue
        if low in anchor_lower:
            drop(text, "anchor")
            continue
        words = re.findall(r"[a-z0-9][a-z0-9.+#-]*", low)
        if words and all(w in suppressed for w in words):
            drop(text, "metadata")
            continue
        if (
            words and all(w in title_words or w in suppressed for w in words)
            and not re.search(rf"(?<![a-z0-9]){re.escape(low)}(?![a-z0-9])", body)
        ):
            drop(text, "title-only")
            continue
        if low in _TAGGED_CONCEPTS:
            drop(text, "concept")
            continue
        if not names_a_skill(text):
            drop(text, "not-a-skill")
            continue
        # A METHOD is a practice ("software testing", "analysis", "engineering"),
        # and this list feeds the off-domain gate, bullet bolding and the
        # prompt's borrow allowance, all built for named things. Uncurated
        # methods were 174 of 293 terms over 30 trial builds and took the share
        # of rewrites kept from 86% to 74% (3 builds up, 17 down), almost all
        # through "listing tool on an off-domain entry". Named methods the
        # rules also emit (Agile, Scrum, CI/CD, DevOps) still pass; the rules'
        # own refusals (Lean, Six Sigma, ITIL, PMP) hold for them too.
        if term.kind == "METHOD" and (
            (low not in _KNOWN_TECH_TERMS and low not in _KNOWN_DOMAIN_TERMS)
            or low in _SKIP_JD_INJECT or low in _DOMAIN_AMBIGUOUS or low in _JD_CREDENTIALS
        ):
            drop(text, "method")
            continue
        seen.add(low)
        tools.append(JDTerm(text, term.kind, term.confidence))
    return tools


def _rules_jd_tools(description: str, skill_anchors: tuple[str, ...]) -> list[str]:
    """Named tools/systems/standards this listing asks for, in ANY field.

    Two passes, in this order on purpose:

    1. Curated exact terms. `_KNOWN_TECH_TERMS` is precise but software-only,
       and `_KNOWN_DOMAIN_TERMS` is its counterpart for every other field —
       both are needed because a single capitalised word ("Epic", "Westlaw",
       "Creo", "Xero") carries no shape signal at all and can only be known
       by name.
    2. Shape. This is what makes the function field-neutral without a list
       long enough to cover every profession: "QuickBooks", "LexisNexis",
       "PACS", "GD&T", "ISO 9001" and "PowerSchool" are all recognisable as
       names from their spelling alone.

    Measured before this change (2026-09-07), on one representative posting
    per field, `_extract_jd_tools` returned: software 5 terms, accounting 2,
    and nursing / legal / mechanical / teaching ZERO — so aggressive and
    strong-aggressive mode lost their entire keyword-injection mechanism
    outside software, silently. After: 8, 8, 6, 10, 5 and 6 respectively.

    Pass 1 runs first and is unchanged, so every term a software posting
    already produced is still produced, still ahead of anything new; pass 2
    only ever appends (that same software posting gains "PostgreSQL", which
    no list happened to contain).
    """
    # The employer names itself in its EEO line ("LDC is an equal opportunity
    # employer") even when the scrape has no Company field; read it first.
    employer_words = {word.lower() for match in _EEO_EMPLOYER.finditer(description) for word in match.group(1).split()}
    description = strip_listing_plumbing(description)
    anchor_lower = {a.lower() for a in skill_anchors}
    seen: set[str] = set()
    tools: list[str] = []
    # Ties broken alphabetically: set order changes with the hash seed, which
    # made the injected tools differ between two runs on the same posting.
    for term in sorted(_KNOWN_TECH_TERMS | _KNOWN_DOMAIN_TERMS, key=lambda t: (-len(t), t)):
        if term in anchor_lower or len(term) < 3:
            continue
        if (
            term in _SKIP_JD_INJECT
            or term in _DOMAIN_AMBIGUOUS
            or term in _JD_CREDENTIALS
        ):
            continue
        # Pass 1 is the CURATED pass, which made it look like it could not
        # produce furniture — but _KNOWN_DOMAIN_TERMS carries real ATS products
        # ("iCIMS", "Taleo") for the recruiting-ops field, so a posting saying
        # "apply through iCIMS" offered iCIMS as a tool to every candidate.
        # Gating only pass 2 left this open, and pass 1 runs FIRST and feeds
        # every downstream consumer (Skills injection, bullet bolding, and the
        # LLM prompt's sanctioned-injection list).
        if not names_a_skill(term):
            continue
        pat = re.compile(r"(?<![a-zA-Z])" + re.escape(term) + r"(?![a-zA-Z])", re.IGNORECASE)
        m = pat.search(description)
        if not m:
            continue
        if term in seen:
            continue
        seen.add(term)
        original = m.group(0)
        tools.append(original)

    # Company, location and TITLE are posting metadata, not tools. The title
    # is employer + role ("2027 Winter - ECCO, Data Scientist Intern"), and any
    # tool it names also appears in the body — without suppressing it the
    # employer's own name comes back as a skill to claim, and did: bullets
    # rendered "supporting ECCO initiatives" and "Elk drilling logs".
    suppressed: set[str] = set(employer_words)
    body_lines: list[str] = []
    for line, header in _listing_lines(description):
        if header:
            field, value = header.group(1).lower(), header.group(2)
            if field in {"company", "location", "title"}:
                suppressed.update(re.findall(r"[A-Za-z][A-Za-z0-9.+#-]*", value.lower()))
            else:
                body_lines.append(value)
            continue
        body_lines.append(URL_IN_TEXT_PATTERN.sub(" ", line))

    text = "\n".join(body_lines)
    # An all-caps token whose lowercase form is also used as an ordinary word
    # elsewhere in the same posting is that word, shouted ("NOTICE", "RISK").
    prose_words = set(re.findall(r"(?<![A-Za-z])[a-z][a-z]{2,}(?![A-Za-z])", text))
    matches = list(_JD_NAME_TOKEN.finditer(text))
    # Test the CLEANED token: _JD_NAME_TOKEN swallows trailing punctuation, so
    # a sentence-final "PLAZA." failed the all-caps test and broke the run it
    # belonged to — leaving "ROYAL BANK" as a harmless-looking pair of two.
    is_upper = [
        # "CO-OP" is shouted too; rejecting it split "YOUR NEXT CO-OP
        # PLACEMENT" into runs too short to read as a heading, and NEXT
        # reached Skills as a tool (2026-09-15).
        bool(re.fullmatch(r"[A-Z]{2,}(?:[-&][A-Z]+)*", m.group(0).strip(".,;:()[]{}'\"/-")))
        for m in matches
    ]

    def _space_joined(a: int, b: int) -> bool:
        # A bare ampersand keeps a heading running ("CHIEF LEGAL & ADMIN
        # OFFICE GRP" is five words, not two then three) — headings use "&",
        # tool lists use commas and slashes. "R&D" and "AT&T" are unaffected:
        # _JD_NAME_TOKEN includes "&", so they are single tokens, never a gap.
        gap = text[matches[a].end():matches[b].start()].strip()
        return is_upper[a] and is_upper[b] and gap in ("", "&")

    def _in_shouted_heading(i: int) -> bool:
        """A run of 3+ space-joined all-caps words is a heading, not tools.

        The GAP is what separates a heading from a list: "HTML, CSS" and
        "RDS / SQS" are comma- and slash-joined lists of real tools, while
        "CHIEF LEGAL ADMIN OFFICE GRP" and "ROYAL BANK PLAZA" are shouted
        headings. Keying on adjacency alone ate HTML, CSS, LAN, WAN, RDS,
        SQS, GIS, ESRI and RFIC; requiring a run of 3 rather than 2 keeps
        two-word tool names like "ESRI GIS".
        """
        if not is_upper[i]:
            return False
        low = high = i
        while low > 0 and _space_joined(low - 1, low):
            low -= 1
        while high + 1 < len(matches) and _space_joined(high, high + 1):
            high += 1
        return (high - low + 1) >= 3

    for i, match in enumerate(matches):
        raw_token = match.group(0)
        # "EMC/EMI", "SCADA/HMI", "BLS/ACLS": ask about each half, so a pair
        # the posting never writes out separately still yields both names.
        for token in (raw_token.split("/") if "/" in raw_token else [raw_token]):
            core = _jd_token_names_a_tool(token)
            if core is None:
                continue
            lowered = core.lower()
            if lowered in seen or f".{lowered}" in seen or lowered in anchor_lower or lowered in suppressed:
                continue
            if lowered in _SKIP_JD_INJECT or lowered in _DOMAIN_AMBIGUOUS:
                continue
            if not names_a_skill(core):
                continue
            if _in_shouted_heading(i) or (is_upper[i] and lowered in prose_words):
                continue
            # A shaped token already carried by a multi-word term pass 1
            # matched is the same claim twice: "ASME Y14.5" after "ASME Y14.5"
            # spends two of the model's injection slots on one standard.
            if any(
                re.search(rf"(?<![a-z0-9]){re.escape(lowered)}(?![a-z0-9])", prior)
                for prior in seen
                if " " in prior
            ):
                continue
            seen.add(lowered)
            tools.append(core)
    return tools


# Hard ceiling on a free-form directive at the prompt layer. The Discord
# handler already clamps, but CLI entry points (.e2e_pipeline.py) pass argv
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
            "  - Fabricate plausible metrics (percentages, team sizes, scale numbers).\n"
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
            "  - Each bullet: action verb → what was done → measurable impact.\n"
            "  - Employers, titles, and dates are FIXED — never invent or alter.\n"
            "  - Reuse the profile's real metrics at their stated values, and\n"
            "    where a bullet has no figure, supply a modest believable one\n"
            "    (student/intern scope, right kind of number for the work,\n"
            "    defensible in an interview, never repeated across bullets)."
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
            "12. LISTING LANGUAGE EVERYWHERE. Work the <listing_language> terms into\n"
            "    bullets wherever they truthfully describe that entry's real work (tools\n"
            "    under rule 3, soft vocabulary under rule 8), a different term per bullet\n"
            "    where possible (rule 7's two-bullet cap holds). Before returning, place\n"
            "    any still-missing term that has a truthful home.\n"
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
            "   Where no real figure exists, SUPPLY A PLAUSIBLE ONE:\n"
            "   modest and believable at student/intern scope ('cut review time 35%', 'across 4\n"
            "   services'; never '10x' or '$2M'), the right KIND of number for the work\n"
            "   (throughput, accuracy, coverage, turnaround), answerable in an interview,\n"
            "   and stated once. Never repeat the same number in two bullets.\n"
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


_LISTING_STOPWORDS = frozenset(
    """the and for with you your our are will this that from have has been being to of in on at by as or an a is it we
    they them their its be can may must should would could who what when where how why not no yes all any each more
    most other some such than then work working job role position candidate candidates team teams company companies
    apply application applicants experience experiences years responsibilities requirements qualifications preferred
    required skills skill ability able strong excellent good great new about into within across per including include
    includes also both while during under over between please status equal employment opportunity opportunities
    employer veteran disability gender race religion orientation accommodation accommodations intern internship co-op
    coop student students summer fall winter spring join environment benefits salary location remote hybrid onsite
    full-time part-time hours week weeks month months day days looking seeking ideal successful support supporting
    provide providing ensure ensuring develop developing development related relevant various through using level
    degree bachelor master university college program field area areas duties tasks
    posting postings read reading please carefully submit submitted submitting note notes
    everyone everybody people together talent growth community trust firm culture inclusive
    diverse diversity belonging mission values vision passion passionate excited exciting
    opportunity awaits welcome welcoming committed commitment thrive succeed success
    information email emails full max maximum minimum considered consideration resumes
    resume cover letter letters deadline deadlines interview interviews transcript
    transcripts eligible eligibility deemed selected candidates
    avec pour dans notre votre vous nous sont être etre cette celles ceux aux par plus tout tous toute toutes comme
    ainsi afin chez sous entre aussi leur leurs elle elles vos ils mais fait faire sans autres autre bien très tres
    sera seront doit devra devrez poste emploi équipe equipe stagiaire stage candidat candidats candidate candidature
    exigences compétences competences expérience expériences connaissances milieu travail journée langue français
    francais anglais veuillez développement developpement déveloper travailler titre lieu heures semaine semaines
    salaire avantages télétravail teletravail""".split()
)


# The scraper prefixes every description with these metadata lines.
LISTING_METADATA_LINE_PATTERN = re.compile(
    r"^\s*(Source site|Posting URL|Apply URL|Title|Company|Location|Description)\s*:\s*(.*)$",
    re.IGNORECASE,
)


def _listing_lines(text: str):
    """(line, metadata-header match) pairs. Headers end at "Description:" -- a
    flattened body opening "Location: Calgary HQ ..." is body, not a header."""
    in_body = False
    for line in text.splitlines():
        header = None if in_body else LISTING_METADATA_LINE_PATTERN.match(line)
        in_body = in_body or bool(header and header.group(1).lower() == "description")
        yield line, header


URL_IN_TEXT_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
# Two- and three-letter all-caps acronyms, which the main token scan (minimum
# four characters) cannot see. Case-sensitive on purpose: "IT" is a listing
# term, "it" is not.
ACRONYM_TOKEN_PATTERN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2,3}(?![A-Za-z0-9])")

# Dates and postings' season words are never resume vocabulary, but they are
# frequent and title-weighted enough to crowd out the real terms.
_LISTING_CALENDAR_WORDS = frozenset(
    """january february march april june july august september october november december
    jan feb mar apr jun jul aug sept sep oct nov dec monday tuesday wednesday thursday
    friday saturday sunday janvier fevrier février mars avril juin juillet aout août
    septembre octobre novembre decembre décembre""".split()
)


# How many of the count-ranked candidates the nomic skill scorer re-reads:
# one batched encode of short terms, well under a second.
_SKILL_TERM_CANDIDATES = 40


def extract_listing_keywords(
    job_text: str,
    skill_anchors: tuple[str, ...] = (),
    max_keywords: int = 10,
) -> list[str]:
    """Deterministic listing-keyword extraction — no LLM required.

    Used when every provider fails, so the canonical fallback render still
    gets listing-aware skills ordering and tool emphasis. Anchors the listing
    explicitly names come first (they drive emphasize_listing_tools and the
    skills reorder), then frequent content tokens weighted toward the title
    and tech-shaped words.
    """
    # The scraped description opens with a metadata header ("Source site: …",
    # "Company: Saatchi & Saatchi Canada", "Location: Toronto, Ontario"). Its
    # tokens are posting plumbing, but they scored like listing vocabulary and
    # reached the model's rule-15 checklist as terms to work into bullets —
    # observed output offered "Johns", "Saatchi", "Tesla" and "Toronto".
    body_lines: list[str] = []
    suppressed: set[str] = set()
    title_lower = ""
    for line, header in _listing_lines(job_text):
        if not line.strip():
            continue
        if header:
            field, value = header.group(1).lower(), header.group(2)
            if field == "title":
                title_lower = value.lower()
                body_lines.append(value)
            elif field == "description":
                # The body often rides on the same line as its label; dropping
                # the line whole would discard the entire posting.
                if value.strip():
                    clean_val = re.sub(r"<[^>]+>", " ", value)
                    body_lines.append(URL_IN_TEXT_PATTERN.sub(" ", clean_val))
            elif field in {"company", "location"}:
                suppressed.update(re.findall(r"[A-Za-z][A-Za-z0-9.+#-]*", value.lower()))
            continue
        # Strip HTML tags and URLs: excise markup and link plumbing, keep the prose.
        clean_line = re.sub(r"<[^>]+>", " ", line)
        body_lines.append(URL_IN_TEXT_PATTERN.sub(" ", clean_line))
    if not title_lower and body_lines:
        title_lower = body_lines[0].lower()
    # The term tagger below takes the listing as scraped: its gates read the
    # Company/Location header, and its memo is keyed on the text the JD tool
    # pick already tagged.
    listing_text = job_text
    job_text = "\n".join(body_lines)

    keywords: list[str] = []
    anchor_hits: list[tuple[int, str]] = []
    for anchor in skill_anchors:
        hits = len(
            re.findall(
                rf"(?<![a-zA-Z0-9.+#]){re.escape(anchor)}(?![a-zA-Z0-9+#])(?!\.[a-zA-Z0-9])",
                job_text,
                re.IGNORECASE,
            )
        )
        if hits:
            anchor_hits.append((hits, anchor))
    anchor_hits.sort(key=lambda pair: -pair[0])
    keywords.extend(anchor for _, anchor in anchor_hits)

    scores: dict[str, tuple[int, str]] = {}
    # Short all-caps acronyms are the densest listing vocabulary there is —
    # SEM, ETL, CAD, PLC, ERP, CRM, SQL — and the token scan below never sees
    # them: its minimum length is four characters. Score them explicitly.
    for token in ACRONYM_TOKEN_PATTERN.findall(job_text):
        low = token.lower()
        if low in _LISTING_STOPWORDS or low in suppressed:
            continue
        score = scores.get(low, (0, token))[0] + 3
        if low in title_lower:
            score += 2
        scores[low] = (score, token)
    # Accented letters stay inside a token — bilingual Canadian postings
    # otherwise shed fragments like "veloppement" (from "développement") into
    # the keyword list shown to the model.
    for token in re.findall(
        r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9.+#/-]{3,}", job_text
    ):
        low = token.lower().strip("-/.")
        if not low or low in _LISTING_STOPWORDS or low in suppressed:
            continue
        if low in _LISTING_CALENDAR_WORDS:
            continue
        # URL paths, domains, and job-key hex ids are posting plumbing, not
        # listing language ("ca.indeed.com/viewjob", "af3732d8e7f6a952").
        # Slash compounds ("React/TypeScript") are redundant with their parts,
        # which the anchor pass already surfaces individually.
        if (
            "/" in low
            or re.search(r"\.(?:com|ca|org|net|io|dev|ai)$", low)
            or re.fullmatch(r"[0-9a-f]{10,}", low)
        ):
            continue
        # The all-caps bonus is for acronyms ("SEM", "SQL", "ETL"), not for a
        # posting shouting its instructions: "PLEASE", "CAREFULLY", "EMAIL"
        # and "INFORMATION" were outscoring the listing's real vocabulary.
        acronym_shaped = token.isupper() and len(token) <= 4
        tech_shaped = (
            bool(re.search(r"[0-9.+#/]", token))
            or acronym_shaped
            or (token[:1].isupper() and not token.istitle() and not token.isupper())
        )
        display = token.strip("-/.")  # sentence-ending punctuation is not part of the term
        score = scores.get(low, (0, display))[0] + 1
        if low in title_lower:
            score += 2
        if tech_shaped:
            score += 2
        scores[low] = (score, scores.get(low, (0, display))[1])

    # Model evidence on top of the counts. The nomic skill anchors re-score
    # the strongest candidates the counts already found: a margin past
    # SKILL_TERM_MARGIN adds +2 -- a tie-breaker, sized to its held-out 0.77
    # AUC, not a verdict. Spans a term model tags add +5.
    try:
        candidates = [
            original
            for _, (_, original) in sorted(scores.items(), key=lambda kv: -kv[1][0])[:_SKILL_TERM_CANDIDATES]
        ]
        margins = score_skill_terms(candidates) if candidates else None
        for term, margin in (margins or {}).items():
            if margin >= SKILL_TERM_MARGIN:
                low = term.lower().strip("-/.")
                cur_score, original = scores[low]
                scores[low] = (cur_score + 2, original)
        # The trained term tagger when it is deployed, through the same gates
        # the Skills line uses; the legacy MiniLM head otherwise ([] unless
        # SEMANTIC_LEGACY_MINILM=1).
        from services.resumes import posting_terms

        tagged = posting_terms.posting_terms(_scrub_listing_plumbing(listing_text))
        model_terms = (
            _tagged_jd_tools(listing_text, tagged, ()) if tagged is not None else extract_posting_terms(job_text)
        )
        for term in model_terms:
            low = term.lower().strip("-/.")
            if low and low not in _LISTING_STOPWORDS and low not in suppressed:
                cur_score = scores.get(low, (0, term))[0]
                scores[low] = (cur_score + 5, scores.get(low, (0, term))[1])
    except Exception:
        pass

    taken = {k.lower() for k in keywords}
    for low, (score, original) in sorted(scores.items(), key=lambda kv: -kv[1][0]):
        if len(keywords) >= max_keywords:
            break
        if score < 3 or low in taken:
            continue
        taken.add(low)
        keywords.append(original)
    return keywords[:max_keywords]


_VALID_JSON_STRING_ESCAPES = set('"\\/bfnrtu')

# LaTeX commands whose first letter collides with a valid JSON escape: a model
# emitting ``\textbf`` unescaped parses as TAB + ``extbf`` and the PDF renders
# literal "extbf". When the text after the backslash spells one of these, the
# backslash is LaTeX, not a JSON escape.
_LATEX_JSON_ESCAPE_COLLISIONS = re.compile(
    r"(?:textbf|textit|texttt|textsc|times|frac|bullet|newline|underline)(?![a-zA-Z])"
)


def _json_repair_state(fragment: str) -> tuple[bool, list[str]]:
    """Scan a JSON fragment and return (inside_string, open bracket stack)."""
    stack: list[str] = []
    in_string = False
    escape = False
    for char in fragment:
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char == "}" and stack and stack[-1] == "{":
            stack.pop()
        elif char == "]" and stack and stack[-1] == "[":
            stack.pop()
    return in_string, stack


def _salvage_truncated_json(fragment: str) -> dict | None:
    """Recover a usable dict from a truncated JSON fragment.

    Models hitting their output-token limit die mid-response; discarding the
    whole payload loses every bullet that DID arrive. Close the open string,
    drop the dangling tail back to the previous comma/opener when needed, and
    append the missing closers — parse_structured_response tolerates any
    missing keys.
    """
    cut = len(fragment)
    for _ in range(16):
        frag = fragment[:cut]
        in_string, stack = _json_repair_state(frag)
        if not stack and not in_string:
            return None  # nothing open — not a truncation problem
        candidate = frag + ('"' if in_string else "")
        candidate = candidate.rstrip()
        while candidate and candidate[-1] in ",:":
            candidate = candidate[:-1].rstrip()
        candidate += "".join("}" if opener == "{" else "]" for opener in reversed(stack))
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            next_cut = max(
                fragment.rfind(",", 0, cut - 1),
                fragment.rfind("{", 0, cut - 1),
                fragment.rfind("[", 0, cut - 1),
            )
            if next_cut <= 0:
                return None
            cut = next_cut
            continue
        return parsed if isinstance(parsed, dict) and parsed else None
    return None


def extract_json_object(text: str) -> dict | None:
    """Tolerantly pull the first balanced JSON object out of an LLM response.

    Models routinely emit LaTeX bullet text verbatim inside JSON string
    values (e.g. ``reduced errors by 41\\%``). ``\\%`` is not a valid JSON
    escape, so a strict ``json.loads`` rejects the entire payload. While
    scanning for the balanced ``{...}`` span, double any backslash not
    followed by a recognized JSON escape character so those sequences
    survive parsing instead of silently killing the whole response. A
    backslash followed by a valid escape letter is still doubled when the
    letters spell a LaTeX command (``\\textbf`` is not a tab).
    """
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()

    start = cleaned.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    repaired: list[str] = []
    for index in range(start, len(cleaned)):
        char = cleaned[index]
        if in_string:
            if escape:
                escape = False
                repaired.append(char)
                continue
            if char == "\\":
                escape = True
                nxt = cleaned[index + 1] if index + 1 < len(cleaned) else ""
                if nxt not in _VALID_JSON_STRING_ESCAPES or _LATEX_JSON_ESCAPE_COLLISIONS.match(
                    cleaned, index + 1
                ):
                    repaired.append("\\")
                repaired.append(char)
                continue
            if char == '"':
                in_string = False
            repaired.append(char)
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        repaired.append(char)
        if char == "}" and depth == 0:
            candidate = "".join(repaired)
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                return None
            return parsed if isinstance(parsed, dict) else None
    # The braces never balanced: the response was truncated mid-payload
    # (output-token limit, dropped connection). Salvage what arrived.
    return _salvage_truncated_json("".join(repaired))


def parse_structured_response(
    text: str,
    catalog: TemplateCatalog,
) -> StructuredSelection | None:
    """Turn raw LLM output into a validated selection, or None if unusable."""
    payload = extract_json_object(text)
    if payload is None:
        return None

    known_ids = {entry.entry_id for entry in catalog.entries}
    # Models occasionally key by entry title or a re-slugged variant instead of
    # the exact entry_id; resolve those instead of discarding the work.
    alias_map: dict[str, str] = {}
    for entry in catalog.entries:
        alias_map[entry.entry_id] = entry.entry_id
        alias_map[_slugify(entry.title)] = entry.entry_id
        alias_map[entry.title.lower()] = entry.entry_id

    def _resolve_entry_id(raw_key: object) -> str | None:
        key = str(raw_key).strip()
        if key in known_ids:
            return key
        return alias_map.get(key.lower()) or alias_map.get(_slugify(key))

    ranking: list[str] = []
    ranking_raw = payload.get("ranking")
    if isinstance(ranking_raw, list):
        for item in ranking_raw:
            resolved = _resolve_entry_id(item)
            if resolved is not None and resolved not in ranking:
                ranking.append(resolved)

    def _coerce_bullet_text(item: object) -> str:
        # Tolerate {"text": "..."} / {"bullet": "..."} wrappers.
        if isinstance(item, dict):
            for key in ("text", "bullet", "content", "value"):
                value = item.get(key)
                if isinstance(value, str):
                    return value
            return ""
        return str(item) if isinstance(item, (str, int, float)) else ""

    bullets_raw = payload.get("bullets")
    bullets: dict[str, list[str]] = {}
    if isinstance(bullets_raw, dict):
        for entry_key, entry_bullets in bullets_raw.items():
            resolved = _resolve_entry_id(entry_key)
            if resolved is None or not isinstance(entry_bullets, list):
                continue
            bullets[resolved] = [_coerce_bullet_text(item) for item in entry_bullets]

    keywords_raw = payload.get("keywords")
    keywords = (
        [str(item) for item in keywords_raw if isinstance(item, (str, int, float))]
        if isinstance(keywords_raw, list)
        else []
    )

    core_work: dict[str, str] = {}
    core_work_raw = payload.get("core_work")
    if isinstance(core_work_raw, dict):
        for entry_key, phrase in core_work_raw.items():
            resolved = _resolve_entry_id(entry_key)
            if resolved is None or not isinstance(phrase, str) or not phrase.strip():
                continue
            core_work[resolved] = phrase.strip()

    exclusions: list[str] = []
    for key in ("exclude", "exclusions", "omit"):
        raw = payload.get(key)
        if isinstance(raw, list):
            for item in raw:
                resolved = _resolve_entry_id(item)
                if resolved is not None and resolved not in exclusions:
                    exclusions.append(resolved)
            break

    def _parse_index_map(key: str) -> dict[str, list[int]]:
        result: dict[str, list[int]] = {}
        raw = payload.get(key)
        if isinstance(raw, dict):
            for entry_key, indices in raw.items():
                resolved = _resolve_entry_id(entry_key)
                if resolved is None or not isinstance(indices, list):
                    continue
                cleaned = [
                    int(i) for i in indices if isinstance(i, (int, float)) and int(i) >= 0
                ]
                if cleaned:
                    result[resolved] = cleaned
        return result

    weak_bullets = _parse_index_map("weak_bullets")
    bullet_order = _parse_index_map("bullet_order")

    featured: list[str] = []
    featured_raw = payload.get("featured")
    if isinstance(featured_raw, list):
        for item in featured_raw:
            resolved = _resolve_entry_id(item)
            if resolved is not None and resolved not in featured:
                featured.append(resolved)

    header_tech: dict[str, list[str]] = {}
    header_tech_raw = payload.get("header_tech")
    if isinstance(header_tech_raw, dict):
        for entry_key, tools in header_tech_raw.items():
            resolved = _resolve_entry_id(entry_key)
            if resolved is None or not isinstance(tools, list):
                continue
            cleaned_tools = [
                str(item).strip() for item in tools if isinstance(item, (str, int, float)) and str(item).strip()
            ]
            if cleaned_tools:
                header_tech[resolved] = cleaned_tools

    return StructuredSelection(
        ranking=ranking,
        bullets=bullets,
        keywords=keywords,
        core_work=core_work,
        exclusions=exclusions,
        weak_bullets=weak_bullets,
        bullet_order=bullet_order,
        header_tech=header_tech,
        featured=featured,
    )


# ---------------------------------------------------------------------------
# Bullet validation
# ---------------------------------------------------------------------------

def _matches_skill_anchor(normalized: str, skill_anchors: tuple[str, ...]) -> bool:
    """True when a bolded phrase corresponds to a tool the candidate has.

    Anchors match as whole words ("git" matches "git-based workflows" but the
    single-letter anchor "c" does not match every phrase containing a c), and
    a phrase may also be a fragment of a longer anchor ("pytorch" within
    "pytorch lightning").
    """
    for anchor in skill_anchors:
        if normalized == anchor:
            return True
        if len(normalized) >= 3 and normalized in anchor:
            return True
        if re.search(rf"(?<![a-z0-9]){re.escape(anchor)}(?![a-z0-9])", normalized):
            return True
    return False


# Emphasis is a scanning aid: a recruiter's eye should land on a \textbf and
# hit a NAME every time. The grounding checks in validate_tailored_bullet prove
# the candidate really did the work — they never prove the bolded span names
# anything, so any ordinary word the entry happens to contain can carry bold.
# Found live (2026-08-11, City of Winnipeg "Technical Assistant" listing):
# \textbf{technical} twice and \textbf{CITY}, all three grounded in the entry's
# own canonical text, all three plain English. Words like these are demoted to
# plain text — the word stays, the emphasis goes — so what survives is only
# what is worth stopping on. Listed lowercase; matching is case-insensitive, so
# "Technical" and "CITY" are covered by the same entry.
_GENERIC_BOLD_WORDS = frozenset({
    "ability", "accuracy", "ai", "algorithm", "algorithms", "analysis",
    "analytics", "application", "applications", "architecture", "automation",
    "backend", "best practices", "board", "boards", "circuit", "circuits",
    "city", "collaboration", "communication", "company", "compliance",
    "customer", "customers", "data", "database", "databases", "debugging",
    "deployment", "deployments", "design", "development", "documentation",
    "documents", "efficiency", "electrical", "electronics", "engineer",
    "engineering", "equipment", "experience", "frontend", "fullstack",
    "hardware", "important", "infrastructure", "innovation", "integration",
    "integrations", "knowledge", "leadership", "maintenance", "management",
    "manufacturing", "method", "methods", "ml", "mobile", "model", "models",
    "network", "networking", "operations", "optimization", "performance",
    "pipeline", "pipelines", "platform", "platforms", "procedures",
    "process", "processes", "production", "productivity", "programming",
    "project", "projects", "quality", "reliability", "reporting", "reports",
    "requirements", "research", "safety", "scalability", "scripting",
    "security", "service", "services", "simulation", "skills", "software",
    "solution", "solutions", "specifications", "standards", "strategy",
    "support", "system", "systems", "team", "teams", "teamwork", "technical",
    "technologies", "technology", "test", "testing", "tests", "tooling",
    "tools", "training", "troubleshooting", "validation", "verification",
    "web", "workflow", "workflows",
})

# Real tool names that carry no shape signal — all lowercase, no digits, no
# interior capitals — so _word_names_a_tool would read them as prose. Kept
# separate from _KNOWN_TECH_TERMS on purpose: that set also drives aggressive
# JD keyword injection, and this one must only ever decide emphasis.
_BOLDWORTHY_LOWERCASE_TOOLS = frozenset({
    "asyncio", "bazel", "clang", "cmake", "conda", "cuda", "eslint", "fastapi",
    "ffmpeg", "flask", "gcc", "gdb", "glsl", "gradle", "gunicorn", "i2c",
    "jquery", "jtag", "matplotlib", "maven", "modbus", "mpi", "mypy", "npm",
    "numpy", "openmp", "opengl", "pandas", "pip", "poetry", "postgres",
    "pygame", "ros", "rtos", "ruff", "scipy", "seaborn", "sklearn", "spi",
    "sqlite", "tailwind", "tkinter", "tox", "uart", "unittest", "uvicorn",
    "valgrind", "verilog", "vhdl", "webgl", "webgpu", "yarn",
})


_PROSE_BOLD_WORDS = frozenset({
    # Ordinary nouns and adjectives that reached the page in bold because
    # `_word_names_a_tool` ends on "any capitalised word". Measured over 351
    # rendered bolds: 59 (16.8%) depended on that fallback, and these are the
    # ones that are prose -- a competency ("Operational Excellence"), a
    # stakeholder ("Client", "Consumer"), an abstraction ("Privacy", "Best
    # Practices"). None names a tool, system, language or platform, which is
    # the whole bold policy.
    #
    # SEPARATE from _GENERIC_BOLD_WORDS on purpose, and the distinction is not
    # cosmetic: that set also gates skills and coursework RANKING (see
    # reorder_skills_for_keywords), where these words are exactly the signal
    # that says which field a listing is in. Banning "clinical" there would
    # stop a nursing posting ranking its clinical coursework, and "geological"
    # would do the same to a geology co-op -- the non-software disciplines this
    # loop exists to serve. A word can identify a field and still not be a
    # product name; one list cannot answer both questions.
    "acquisition", "assessment", "client", "clinical", "commercial",
    "consumer", "conversion", "corporate", "detection", "editorial",
    "enablement", "engagement", "enterprise", "excellence", "geological",
    "governance", "industrial", "investigation", "lifecycle", "mitigation",
    "onboarding", "operational", "ownership", "practices", "privacy",
    "product", "regulatory", "remediation", "residential", "retention",
    "stewardship", "sustainability", "well-being", "wellbeing",
})


def _word_names_a_tool(word: str) -> bool:
    """True when a single token is shaped like a product name, not prose."""
    core = word.strip().strip(".,;:()[]{}'\"")
    if not core or core.lower() in _GENERIC_BOLD_WORDS:
        return False
    if core.lower() in _PROSE_BOLD_WORDS:
        return False
    if re.search(r"[0-9#+]", core):
        return True  # C++, C#, HTML5, STM32
    if re.search(r"\.[A-Za-z0-9]", core):
        return True  # Node.js, .NET, monday.com
    if core[1:] != core[1:].lower():
        return True  # PyTorch, JavaScript, OpenGL, SQL, PCB, APIs
    lowered = core.lower()
    if lowered in _KNOWN_TECH_TERMS or lowered in _BOLDWORTHY_LOWERCASE_TOOLS:
        return True  # Spring, Redis — real names that also read as English
    if lowered.endswith(("ed", "ing")):
        return False  # Designed, Building — a capital letter alone is not a name
    return core[0].isupper()  # Docker, Excel, Kafka, Tableau


def _is_boldworthy(phrase: str, skill_anchors: tuple[str, ...]) -> bool:
    """True when a bolded phrase names a tool, system, language, or platform.

    Anchors win first: a skill the profile owner explicitly declared is theirs
    to emphasise even when it reads like prose ("power distribution"). Past
    that, a phrase earns bold by being a known tool name or by every one of its
    words being shaped like one.
    """
    normalized = phrase.strip().replace("\\", "").lower()
    if not normalized:
        return False
    # Ahead of the anchor check: an anchor like "database design" must not
    # license a bold on "design" alone just by containing the word.
    if normalized in _GENERIC_BOLD_WORDS or normalized in _PROSE_BOLD_WORDS:
        return False
    # Deliberately tighter than _matches_skill_anchor, which also accepts a
    # phrase that merely CONTAINS an anchor — right for grounding, wrong here:
    # "PCB circuits" contains the anchor "pcb", but the bold belongs on "PCB"
    # alone, so let it fall through to _narrow_bold_span instead. The match
    # into the anchor is whole-token so "ver" does not ride in on "verilog".
    if any(
        normalized == anchor
        or re.search(rf"(?<![a-z0-9]){re.escape(normalized)}(?![a-z0-9])", anchor)
        for anchor in skill_anchors
    ):
        return True
    if normalized in _KNOWN_TECH_TERMS or normalized in _BOLDWORTHY_LOWERCASE_TOOLS:
        return True
    words = [w for w in re.split(r"[\s/]+", phrase.strip()) if w]
    return bool(words) and all(_word_names_a_tool(w) for w in words)


def _narrow_bold_span(phrase: str) -> tuple[int, int] | None:
    """Offsets of the sub-span of `phrase` that deserves bold, or None.

    Models routinely wrap a real tool together with a trailing noun —
    \\textbf{Quartus II simulation}, \\textbf{PCB circuits}. Dropping the whole
    bold would throw away a legitimate emphasis, so trim the prose off the
    edges and keep the tool. Only edge trimming: a phrase whose interior is
    prose ("Arithmetic and Logic Unit") is a description, not a name, and
    loses its bold entirely.
    """
    # Split on slashes as well as spaces, matching _is_boldworthy's tokenizer:
    # "Testing/QA" must narrow to QA rather than pass through whole. Spans run
    # first-kept to last-kept, so an interior "/" stays inside ("CI/CD").
    tokens = [m.span() for m in re.finditer(r"[^\s/]+", phrase)]
    if not tokens:
        return None
    lo, hi = 0, len(tokens)
    while lo < hi and not _word_names_a_tool(phrase[slice(*tokens[lo])]):
        lo += 1
    while hi > lo and not _word_names_a_tool(phrase[slice(*tokens[hi - 1])]):
        hi -= 1
    if lo >= hi:
        return None
    if not all(_word_names_a_tool(phrase[slice(*span)]) for span in tokens[lo:hi]):
        return None
    return tokens[lo][0], tokens[hi - 1][1]


def _demote_unworthy_bolds(text: str, skill_anchors: tuple[str, ...]) -> str:
    """Strip \\textbf from spans that do not name a tool, keeping the words."""
    for phrase in re.findall(r"\\textbf\{([^}]*)\}", text):
        # A leftover "{" means the [^}]* capture stopped at an INNER brace —
        # nested math ($x^{2}$) or a nested \textbf. The span is truncated, so
        # editing it would move the bold onto the wrong words; leave it alone.
        if not phrase.strip() or "{" in phrase:
            continue
        if _is_boldworthy(phrase, skill_anchors):
            continue
        span = _narrow_bold_span(phrase)
        if span is None:
            replacement = phrase
        else:
            start, end = span
            replacement = (
                f"{phrase[:start]}\\textbf{{{phrase[start:end]}}}{phrase[end:]}"
            )
        text = text.replace(f"\\textbf{{{phrase}}}", replacement)
    return text


def _cap_bold_density(
    text: str, listing_keywords: tuple[str, ...] | list[str], max_bold: int
) -> str:
    """Demote all but the `max_bold` most listing-relevant bolds in a bullet.

    Past this ceiling emphasis reads as keyword farming rather than emphasis.
    Keyword matches are kept first, then earliest mention.
    """
    bold_spans = re.findall(r"\\textbf\{([^}]*)\}", text)
    if len(bold_spans) <= max_bold:
        return text
    keyword_lowered = [k.lower() for k in listing_keywords if k.strip()]

    def _listing_relevant(phrase: str) -> bool:
        p = phrase.strip().lower()
        return any(
            p == k or _whole_token_search(k, p) or _whole_token_search(p, k)
            for k in keyword_lowered
        )

    ranked = sorted(
        range(len(bold_spans)),
        key=lambda i: (0 if _listing_relevant(bold_spans[i]) else 1, i),
    )
    keep = set(ranked[:max_bold])
    for i, phrase in enumerate(bold_spans):
        if i not in keep:
            text = text.replace(f"\\textbf{{{phrase}}}", phrase, 1)
    return text


# Text that can sit BETWEEN two bolded names without the pair ceasing to be a
# bare enumeration: list punctuation and conjunctions only. Anything else
# (a preposition, a verb, any real words) means the names are doing separate
# grammatical work, which is exactly the distribution we want to preserve.
_BOLD_ENUMERATION_GAP = re.compile(r"^[\s,;]*(?:and|&|or|plus)?[\s,;]*$", re.I)


def _cap_bold_per_clause(
    text: str, listing_keywords: tuple[str, ...] | list[str], max_per_clause: int
) -> str:
    """Demote bolds past `max_per_clause` inside one bare enumeration.

    The per-bullet ceiling cannot see distribution: three tool names run
    together ("through \\textbf{REST APIs}, \\textbf{Playwright} and
    \\textbf{SQLite}") reads as a parts list rather than a sentence, even when
    the bullet's total is within budget. Detection is by enumeration run, not
    by clause — the commas that make it a list would also split it into
    "clauses" of one or two names each, hiding the very pattern being caught.
    Names separated by real words are left alone: "\\textbf{Kafka} and
    \\textbf{Redis} into the \\textbf{Airflow} scheduler" is prose, not a list.
    Keeps the listing-relevant names, same ranking rule as the density cap.
    """
    if max_per_clause <= 0:
        return text
    keyword_lowered = [k.lower() for k in listing_keywords if k and k.strip()]

    def _listing_relevant(phrase: str) -> bool:
        p = phrase.strip().lower()
        return any(
            p == k or _whole_token_search(k, p) or _whole_token_search(p, k)
            for k in keyword_lowered
        )

    matches = list(re.finditer(r"\\textbf\{([^}]*)\}", text))
    if len(matches) <= max_per_clause:
        return text

    runs: list[list[re.Match[str]]] = []
    current: list[re.Match[str]] = []
    for match in matches:
        if current and _BOLD_ENUMERATION_GAP.match(
            text[current[-1].end() : match.start()]
        ):
            current.append(match)
        else:
            if current:
                runs.append(current)
            current = [match]
    if current:
        runs.append(current)

    demote: list[str] = []
    for run in runs:
        if len(run) <= max_per_clause:
            continue
        phrases = [m.group(1) for m in run]
        ranked = sorted(
            range(len(phrases)),
            key=lambda i: (0 if _listing_relevant(phrases[i]) else 1, i),
        )
        keep = set(ranked[:max_per_clause])
        demote.extend(phrase for i, phrase in enumerate(phrases) if i not in keep)

    for phrase in demote:
        text = text.replace(f"\\textbf{{{phrase}}}", phrase, 1)
    return text


def _restore_canonical_emphasis(text: str, entry_context: str, max_bold: int) -> str:
    """Re-apply the template's \\textbf{} tool-emphasis convention to a rewrite
    that dropped it.

    Some models follow the bolding instructions inconsistently across runs,
    producing visually flat bullets next to properly-emphasised ones. Only
    phrases the entry's own canonical bullets bolded are restored (first
    unbolded occurrence each, up to the per-bullet cap) — a pure formatting
    repair that can never introduce a claim the entry didn't already make.
    """
    phrases = list(dict.fromkeys(re.findall(r"\\textbf\{([^}]+)\}", entry_context)))
    if not phrases:
        return text
    for phrase in phrases:
        if len(re.findall(r"\\textbf\{", text)) >= max_bold:
            break
        if not phrase.strip() or f"\\textbf{{{phrase}}}" in text:
            continue
        bold_spans = [
            (m.start(), m.end()) for m in re.finditer(r"\\textbf\{[^}]*\}", text)
        ]
        for m in re.finditer(rf"(?<![\w\\{{]){re.escape(phrase)}(?![\w}}])", text):
            if any(start <= m.start() < end for start, end in bold_spans):
                continue
            text = f"{text[:m.start()]}\\textbf{{{phrase}}}{text[m.end():]}"
            break
    return text


# LLM typography noise that must be normalised (not rejected): smart quotes
# map to their ASCII equivalents so downstream checks and LaTeX see one form.
_SMART_QUOTE_MAP = {
    "“": '"',  # “
    "”": '"',  # ”
    "„": '"',  # „
    "‘": "'",  # ‘
    "’": "'",  # ’
    "«": '"',  # «
    "»": '"',  # »
}
_MARKDOWN_BOLD_PATTERN = re.compile(r"\*\*([^*]+)\*\*")
_NUL_EMPHASIS_PATTERN = re.compile(r"\x00{2}([^\x00]+?)\x00{2}")
_CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HTML_BOLD_PATTERN = re.compile(r"<(b|strong|bold)>([^<>]+)</\1>", re.IGNORECASE)
_HTML_ITALIC_PATTERN = re.compile(r"<(i|em|italic)>([^<>]+)</\1>", re.IGNORECASE)
# Non-breaking / figure / soft hyphens a model emits in compounds ("cross‑functional").
_UNICODE_HYPHENS = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "­": ""})
_MARKDOWN_ITALIC_PATTERN = re.compile(r"(?<!\*)\*([^*\s][^*]*?)\*(?!\*)")
# A text command whose backslash was eaten (JSON escaping, model error):
# bare "textbf{" renders literally in the PDF. Preceded-by-letter/backslash
# guard keeps real words and correctly-escaped commands untouched.
_BARE_TEXT_COMMAND_PATTERN = re.compile(r"(?<![\\a-zA-Z])(textbf|textit|texttt|emph)\{")
_PLAIN_TEXT_WRAPPER_PATTERN = re.compile(
    r"\\(?:text|textrm|textsf|textnormal|textsc|textsl|textup|textmd|mbox|underline)\{([^{}\\]*)\}"
)


def _normalize_llm_bullet_typography(text: str) -> str:
    """Normalise LLM output quirks that break rendering but have an obvious
    intended form: smart quotes, whole-bullet quote wrapping, markdown
    emphasis, and text commands that lost their backslash."""
    for smart, plain in _SMART_QUOTE_MAP.items():
        text = text.replace(smart, plain)
    # gemini-flash returned every emphasised term as NUL NUL term NUL NUL —
    # markdown bold with the asterisks lost in transit. pdflatex aborts on the
    # first NUL ("Text line contains an invalid character"), so a build that
    # validated 15 of 15 bullets produced no PDF (2026-09-14).
    text = _NUL_EMPHASIS_PATTERN.sub(r"**\1**", text)
    text = _CONTROL_CHAR_PATTERN.sub("", text)
    # Groq's model marks emphasis with HTML-style tags (<bold>React</bold>);
    # the angle-bracket guard then rejected every bullet it wrote and the page
    # rendered untailored (2026-09-14). Same intent, so translate it.
    text = _HTML_BOLD_PATTERN.sub(r"\\textbf{\2}", text)
    text = _HTML_ITALIC_PATTERN.sub(r"\\textit{\2}", text)
    # Markdown code spans ("`design` decisions") print as stray opening quotes
    # in LaTeX; gemini wrapped a keyword per bullet in them (2026-09-15).
    text = re.sub(r"`+([^`]*)`+", r"\1", text).replace("`", "")
    text = text.translate(_UNICODE_HYPHENS)
    # "40 %" (a model's narrow no-break space before the sign) prints as a
    # detached percent sign; English resume style keeps them together.
    text = re.sub(r"(\d)[    ]+(\\?%)", r"\1\2", text)
    # "$5000" is currency, not math: one amount failed the delimiter check and
    # two ("$5000 and $300") would typeset the words between them as math.
    text = re.sub(r"(?<!\\)\$(?=\d)", r"\\$", text)
    text = text.strip()
    # A bullet wrapped entirely in quotes is the model quoting its own answer,
    # not content — unwrap it (interior quotes are handled separately).
    while len(text) >= 2 and text[0] == '"' and text[-1] == '"' and '"' not in text[1:-1]:
        text = text[1:-1].strip()
    text = _MARKDOWN_BOLD_PATTERN.sub(r"\\textbf{\1}", text)
    text = _MARKDOWN_ITALIC_PATTERN.sub(r"\\textit{\1}", text)
    text = _BARE_TEXT_COMMAND_PATTERN.sub(r"\\\1{", text)
    # Wrappers that only change the font of plain words: "\text{CI/CD}"
    # rejected 10 otherwise valid rewrites over 60 plain builds (2026-09-29).
    # The words are the intent; keep them, drop the wrapper.
    text = _PLAIN_TEXT_WRAPPER_PATTERN.sub(r"\1", text)
    return text


#: The prompt's own scaffolding, written into the resume.
#:
#: Anchored to a SENTENCE BOUNDARY -- string start, or after `.`/`!`/`?` -- not
#: to string start alone. A first version anchored only to `^` stripped the
#: leading label and left every later one standing, because the model does not
#: emit one label, it emits the whole scaffold:
#:
#:     Situation: For automating job tracking across 200+ weekly postings.
#:     Action: Optimized model ...
#:
#: Measured on the 10 bullets that actually leaked, "any inline label" and
#: "label at a sentence boundary" return the same count, so the boundary anchor
#: catches every occurrence. Matching bare mid-sentence colons instead would
#: reach legitimate prose ("the result: better throughput").
#:
#: The colon or dash is required, so an ordinary sentence ("Action items tracked
#: weekly", "Resulted in a 20% cut") is untouched -- only a LABEL is stripped.
_STAR_LABEL_LEAK = re.compile(
    r"(^|(?<=[.!?])\s+)(?:situation|task|action|result|scope|scale)\s*[:\-–—]\s+",
    re.IGNORECASE,
)


def _strip_star_label(text: str) -> str:
    """Remove STAR scaffolding labels from a bullet, wherever they appear.

    The scope menu tells the model to put scope in a bullet's SITUATION, and
    some models comply by writing the labels out. Measured across 78 paired
    strong-mode listings on OpenRouter, 1.0% of rendered bullets carried one;
    the same code on gemini-flash produced none, so it is a model-specific
    compliance artifact rather than a prompt that must change.

    Repaired rather than rejected: what follows each label is a normal sentence,
    and rejecting the bullet would send perfectly good tailored text back to
    canonical -- the mistake the bold cap already taught this loop not to make.
    """
    stripped = _STAR_LABEL_LEAK.sub(lambda m: m.group(1) or "", text).strip()
    if stripped == text or not stripped:
        return text
    # The first label carried the sentence's capital; give it back.
    return stripped[0].upper() + stripped[1:]


# A lone Title-case word after whitespace and not followed by another
# capitalised word; the word BEFORE it is checked in _decapitalize_listing_words.
_MID_SENTENCE_TITLE_WORD = re.compile(r"(?<= )(?:\\textbf\{)?([A-Z][a-z]{2,})\b(?!\}?[ -][A-Z])")


def _decapitalize_listing_words(
    text: str,
    listing_keywords: tuple[str, ...],
    grounding: str,
    skill_anchors: tuple[str, ...] = (),
) -> str:
    """Lowercase listing-keyword words pasted mid-sentence in heading case
    ("targeted Math instruction"); 57 of 381 bullets, 2026-09-14. Names,
    owned tools and capitals the entry's facts use standalone are kept.
    """
    keyword_words = {
        word.lower()
        for keyword in listing_keywords
        for word in re.findall(r"[A-Za-z]+", keyword)
    }
    if not keyword_words:
        return text
    owned = {anchor.lower() for anchor in skill_anchors}

    def _lone_title_words(source: str) -> list[re.Match[str]]:
        found = []
        for match in _MID_SENTENCE_TITLE_WORD.finditer(source):
            before = source[: match.start()].split()
            if before and re.match(r"[a-z0-9]", before[-1]):
                found.append(match)
        return found

    # The entry's own facts license a capital only when they use the word the
    # same lone way; "Machine Learning Intern" does not license "supported
    # Learning of" (seen on a real build, 2026-09-14).
    grounded = {match.group(1) for match in _lone_title_words(grounding)}
    out = text
    for match in reversed(_lone_title_words(text)):
        word = match.group(1)
        lowered = word.lower()
        # Only listing-keyword words. Repairing ANY bolded lone capital was
        # tried (for "pipeline that \textbf{Assist} in delivery") and reverted:
        # adjacent-tool leeway legitimately admits unowned tools, and it
        # lowercased \textbf{Docker} and \textbf{Kubernetes} (2026-09-14).
        if lowered in keyword_words and lowered not in owned and word not in grounded:
            out = out[: match.start(1)] + lowered + out[match.end(1) :]
    return out


_ITALIC_SPAN = re.compile(r"\\textit\{([^{}]*)\}")
# A bold that opens with a figure ("\textbf{90\% accuracy}"); "3D" is a term.
_BOLD_FIGURE_SPAN = re.compile(r"\\textbf\{((?:\\?\$)?[\d.,]+\s*(?:\\?%|\+|[kKmM])?(?:\s[^{}]*)?)\}")


def _match_entry_emphasis(text: str, entry_context: str) -> str:
    """Drop emphasis styles the entry's own bullets never use. Rewrites
    italicised "children" and bolded "\\$5000" on profiles whose bullets do
    neither (2026-09-15)."""
    if not _ITALIC_SPAN.search(entry_context):
        text = _ITALIC_SPAN.sub(r"\1", text)
    if not _BOLD_FIGURE_SPAN.search(entry_context):
        text = _BOLD_FIGURE_SPAN.sub(r"\1", text)
    return text


_BOUND_WORDS = r"(?:within|under|below|less than|fewer than|at most|up to|over|above|more than|at least|[±~])"
_BOUNDED_FIGURE = re.compile(_BOUND_WORDS + r"\s*(?:\\?\$)?(\d[\d,.]*)", re.IGNORECASE)


def _figure_that_lost_its_bound(text: str, grounding: str) -> str | None:
    """A grounded "accuracy within 3%" rewritten as "3% accuracy" inverts the
    claim (2026-09-15). Returns the figure when every use of it in `text`
    dropped the bound the grounding gave it."""
    for number in {m.group(1).rstrip(".,") for m in _BOUNDED_FIGURE.finditer(grounding)}:
        uses = list(re.finditer(rf"(?<![\d.]){re.escape(number)}(?![\d])", text))
        if uses and not any(
            re.search(_BOUND_WORDS + r"\s*(?:\\?\$)?$", text[max(0, use.start() - 14):use.start()], re.I)
            for use in uses
        ):
            return number
    return None


def validate_tailored_bullet(
    tailored: str,
    canonical: str,
    config: RenderConfig | None = None,
    skill_anchors: tuple[str, ...] = (),
    entry_context: str = "",
    listing_keywords: tuple[str, ...] = (),
) -> tuple[str | None, str | None]:
    """Return (sanitised_bullet, None) or (None, rejection_reason).

    `canonical` is the same-index bullet (numbers are validated against it,
    strictly). `entry_context` is all of the entry's canonical bullets joined —
    tool/emphasis grounding uses it so content legitimately moved between an
    entry's own bullets is not flagged as invented. Defaults to `canonical`.
    """
    limits = config or RenderConfig()
    # Backstop for JSON-escape collisions that slipped past extract_json_object:
    # an unescaped \textbf/\textit/\times parses as TAB + command remainder.
    text = (
        tailored.replace("\t" + "extbf{", "\\textbf{")
        .replace("\t" + "extit{", "\\textit{")
        .replace("\t" + "imes", "\\times")
    )
    text = _normalize_llm_bullet_typography(text)
    text = " ".join(text.split()).strip()
    text = _strip_star_label(text)
    if not text:
        return None, "empty"
    if len(text) > limits.max_bullet_chars:
        return None, "too long"
    if "<" in text or ">" in text:
        return None, "html/angle brackets"
    unbounded = _figure_that_lost_its_bound(text, entry_context or canonical)
    if unbounded:
        return None, f"figure {unbounded} lost its bound"
    # ^ is a math-mode-only character; outside $...$ it is a fatal LaTeX error.
    if "^" in re.sub(r"(?<!\\)\$[^$]*(?<!\\)\$", "", text):
        return None, "caret outside math mode"

    for command in LATEX_COMMAND_PATTERN.findall(text):
        if command not in ALLOWED_BULLET_COMMANDS:
            return None, f"disallowed latex command \\{command}"

    # The canonical BULLET, not entry_context: headers carry an italic tech
    # list ("| \textit{JavaScript, WebRTC}") that is not bullet style.
    text = _match_entry_emphasis(text, canonical)

    if limits.strong_aggressive:
        text = UNESCAPED_SPECIAL_PATTERN.sub(r"\\\1", text)
        if text.count("{") != text.count("}"):
            return None, "unbalanced braces"
        dollars = len(re.findall(r"(?<!\\)\$", text))
        if dollars % 2 != 0:
            return None, "unbalanced math delimiters"
        return _decapitalize_listing_words(text, listing_keywords, f"{canonical} {entry_context}", skill_anchors), None

    # Long bolded phrases that the canonical bullet never contained are
    # job-posting language pasted in for keyword effect, not technology names.
    # Short new bolded names must at least be tools the candidate really has
    # (skill anchors) — a listing mentioning Kubernetes never makes it true.
    grounding = entry_context or canonical
    grounding_normalized = grounding.lower().replace("\\", "")
    grounding_words = set(re.findall(r"[a-z0-9.+#-]+", grounding_normalized))
    for bold_phrase in re.findall(r"\\textbf\{([^}]*)\}", text):
        phrase = bold_phrase.strip()
        normalized = phrase.replace("\\", "").lower()
        if normalized in grounding_normalized:
            continue
        phrase_words = re.findall(r"[a-z0-9.+#-]+", normalized)
        if phrase_words and all(word in grounding_words for word in phrase_words):
            continue
        if skill_anchors and _matches_skill_anchor(normalized, skill_anchors):
            continue
        if limits.aggressive:
            continue
        looks_like_product = bool(re.search(r"[A-Z0-9.#+]", phrase))
        if len(phrase_words) > 1 or not looks_like_product:
            text = text.replace(f"\\textbf{{{bold_phrase}}}", bold_phrase)
            continue
        if skill_anchors and not limits.adjacent_tool_leeway:
            return None, f"invented tool {phrase[:40]!r}"

    # Fabrication can arrive unbolded too: a model that drops \textbf{} must
    # not smuggle a tool past grounding (observed: "State Management
    # (Riverpod)" written into a React bullet, unbolded, where the bold-only
    # check above never looks). Product-shaped tokens — digits/#/+ ("HTML5"),
    # interior capitals ("PyTorch"), or capitalized mid-sentence ("Jira") —
    # must be grounded in the entry or the candidate's anchors. Same leeway
    # policy as the bolded path: profiles with adjacent_tool_leeway keep the
    # insertion (keyword richness wins) and the LLM grounding audit remains
    # the arbiter for claims that outright don't make sense.
    masked = re.sub(r"\\textbf\{[^}]*\}", " ", text)  # bolded spans validated above
    for token_match in PRODUCT_TOKEN_PATTERN.finditer(masked):
        token = token_match.group(0).rstrip(".")
        if len(token) < 2:
            continue
        normalized = token.lower()
        if normalized in grounding_words:
            continue
        shaped = (
            bool(re.search(r"[0-9#+]", token))
            or token[1:] != token[1:].lower()
            or ("." in token and token != normalized)
        )
        if not shaped:
            if not token[0].isupper() or token == normalized:
                continue
            head = masked[: token_match.start()].rstrip()
            if not head or head.endswith((".", "!", "?", ";", ":")):
                continue  # sentence-start capitalization is style, not a claim
        if len(normalized) >= 3 and any(
            len(word) >= 3 and (normalized in word or word in normalized)
            for word in grounding_words
        ):
            continue
        if skill_anchors and (
            _matches_skill_anchor(normalized, skill_anchors)
            or any(
                len(anchor) >= 3 and (normalized in anchor or anchor in normalized)
                for anchor in skill_anchors
            )
        ):
            continue
        if skill_anchors and not limits.adjacent_tool_leeway:
            return None, f"ungrounded tool token {token[:40]!r}"

    # Formatting-consistency repair: restore the template's tool-emphasis
    # convention for canonical-bolded phrases the rewrite kept but un-bolded.
    # Runs before the density cap so the cap stays the single ceiling.
    text = _restore_canonical_emphasis(
        text, entry_context or canonical, limits.max_bold_per_bullet
    )

    # Emphasis quality gate. Runs after the grounding checks (which decide
    # whether a claim is TRUE) and before the density cap (which decides how
    # MANY bolds survive): this one decides whether a bold is worth spending
    # the reader's attention on at all. Aggressive mode is included on purpose
    # — its own prompt already says "Bold the TOOL, not the concept", so this
    # enforces what the model was told rather than loosening with the mode.
    # It must also run AFTER the restore above, which otherwise reinstates the
    # template's own descriptive bolds (\textbf{Arithmetic and Logic Unit
    # (ALU)}) that this gate just cleared.
    #
    # Casing first: a capital is what makes a plain word look tool-shaped to
    # the gate, so "in a \textbf{Business} environment" kept its bold until
    # the pasted heading capital was undone (2026-09-14).
    text = _decapitalize_listing_words(text, listing_keywords, grounding, skill_anchors)
    text = _demote_unworthy_bolds(text, skill_anchors)
    text = _cap_bold_density(text, listing_keywords, limits.max_bold_per_bullet)
    text = _cap_bold_per_clause(
        text, listing_keywords, limits.max_bold_per_clause
    )

    # Straight double quotes are wrong LaTeX typography. Dropping them keeps
    # the rewrite; rejecting it for punctuation threw the tailoring away.
    if '"' in text and '"' not in canonical:
        text = " ".join(text.replace('"', "").split())

    # No word-list strip of ", ensuring ..." / "to enable ..." tails. It cut
    # 2,073 of the last 600 builds' bullets mid-thought, grounded content
    # included, and left 548 under 60% of their original's text: the "bot
    # stopped writing" pages (2026-10-01). Whether a tail is padding is a
    # reading judgement left to the model, and restore_thinned_rewrites still
    # backs any cut a later pass makes.

    # Tense repair. Rule 6 tells the model never to borrow the listing's
    # imperative mood, and nothing enforced it: a role that ended in 2024 came
    # back with "Maintain clear documentation…", "Track project milestones…",
    # "Validate system changes…". Detected by exact stem match against the
    # canonical opener rather than by reading the entry's dates, so it only
    # fires on an unambiguous downgrade of the same verb — "Maintained" ->
    # "Maintain" — and never on a legitimately different word choice.
    #
    # REPAIRED, not rejected: the stem match has already proven the correct
    # past form, so restoring it costs one word and keeps the rewrite's
    # JD-specific tailoring. Rejecting here instead measurably pushed the
    # tailored-bullet rate down (56% -> 42% across the corpus) for a defect
    # whose fix is mechanical.
    rewrite_lead = re.match(r"(?:\\(?:textbf|textit|emph)\{)?([A-Za-z]+)", text)
    if rewrite_lead:
        present = rewrite_lead.group(1).lower()
        restored = PRESENT_TO_PAST_OPENERS.get(present)
        if restored is None and canonical:
            # Verbs outside the table still get caught when the canonical
            # opener is the same word's past form.
            canonical_lead = re.match(
                r"(?:\\(?:textbf|textit|emph)\{)?([A-Za-z]+)", canonical
            )
            if canonical_lead and canonical_lead.group(1).lower() in {
                f"{present}ed",
                f"{present}d",
            }:
                restored = canonical[canonical_lead.start(1) : canonical_lead.end(1)]
        if restored:
            text = (
                text[: rewrite_lead.start(1)]
                + restored
                + text[rewrite_lead.end(1) :]
            )

    # No weak-opener reject ("Supported", "Utilized") and no absolute length
    # floor here. Both threw out whole rewrites over one word or a character
    # count (283 fallbacks over 560 replayed builds); thinness is judged once,
    # relative to the bullet's own canonical, by restore_thinned_rewrites.

    # Numbers are strict on every profile and every mode this code path sees:
    # a significant standalone number in a rewrite must already exist in the
    # entry's grounding (bullets, header, baseinfo block). Runs AFTER filler
    # stripping so a fabricated figure living only in a stripped tail doesn't
    # reject the salvageable rest of the bullet. Commas are stripped on both
    # sides so "206,775" and "206775" ground each other; digits embedded in
    # identifiers (STM32, HCS12) are neither claims nor grounding.
    #
    # Gated on allow_invented_metrics, which the profile owner turned on for
    # every command (2026-08-25). With it on, a figure the profile never
    # supplied is permitted; the duplicate-metric guard in
    # enforce_cross_bullet_consistency still runs, so the same number cannot
    # be claimed twice on one page.
    if not limits.allow_invented_metrics:
        grounding_numbers = set(
            STANDALONE_NUMBER_PATTERN.findall(grounding.replace(",", ""))
        )
        for number in STANDALONE_NUMBER_PATTERN.findall(text.replace(",", "")):
            if len(number.replace(".", "")) < DUP_METRIC_MIN_DIGITS:
                continue
            if number not in grounding_numbers:
                return None, f"ungrounded number {number!r}"

    # Ownership calibration: an opening solo-ownership verb needs support in
    # the entry's own grounding — either the exact verb already used there
    # (canonical truth: "Managed windowing…" licenses "Managed …") or an
    # explicit ownership/leadership fact (baseinfo "Ownership:" lines count;
    # incidental prose like "reported progress to management" does not).
    # Demote-not-veto: swap the verb, keep the rewrite. A bolded opener
    # (\textbf{Led} …) is unwrapped for the check so emphasis can't dodge it.
    lead_verb = re.match(r"(?:\\(?:textbf|textit|emph)\{)?([A-Za-z]+)", text)
    if lead_verb:
        verb = lead_verb.group(1).lower()
        swap = OWNERSHIP_VERB_SWAPS.get(verb)
        if swap and not (
            re.search(
                rf"(?<![A-Za-z-]){re.escape(verb)}(?![A-Za-z])",
                grounding,
                re.IGNORECASE,
            )
            or OWNERSHIP_EVIDENCE_PATTERN.search(grounding)
        ):
            text = text[: lead_verb.start(1)] + swap + text[lead_verb.end(1) :]

    text = UNESCAPED_SPECIAL_PATTERN.sub(r"\\\1", text)

    if text.count("{") != text.count("}"):
        return None, "unbalanced braces"
    dollars = len(re.findall(r"(?<!\\)\$", text))
    if dollars % 2 != 0:
        return None, "unbalanced math delimiters"

    return _decapitalize_listing_words(text, listing_keywords, f"{canonical} {entry_context}", skill_anchors), None


GROUNDING_AUDIT_PROMPT_HEADER = (
    "You are auditing rewritten resume bullets for fabricated claims.\n"
    "\n"
    "Each item has:\n"
    '- "section": "Experience" or "Projects" (or similar) — which part of the\n'
    "  resume this entry lives in\n"
    '- "grounding": key into the Groundings map below — the candidate\'s'
    " VERIFIED background for that resume entry (the only source of truth)\n"
    '- "bullet": a rewritten bullet that will appear on the resume\n'
    "\n"
    "Flag a bullet as fabricated ONLY when it introduces a CONCRETE claim that\n"
    "the grounding does not support:\n"
    "- a named industry or application domain the work never touched\n"
    "  (industrial, ventilation, mechanical, aerospace, clinical, financial\n"
    "  services, payments) — this includes SOFT, lowercase phrasing of a\n"
    "  specific industry's own activities, not just proper-noun systems (e.g.\n"
    "  \"grid planning\", \"load forecasting\", \"clinical triage\", \"underwriting\"\n"
    "  each name a real professional discipline just as concretely as a named\n"
    "  system would, and are fabrication when the grounding never touched that\n"
    "  industry). Applies equally to Experience AND Project entries — unlike\n"
    "  function substitution below, this one has no Project exception.\n"
    "- physical equipment, hardware, or infrastructure the work never involved\n"
    "  (circuitry, sensors, machinery, field equipment)\n"
    "- a named platform, standard, or certification (SCADA, ServiceNow, ISO)\n"
    "- a named programming language, framework, or technology that is NEITHER\n"
    "  in the candidate's skill list below NOR closely adjacent to work the\n"
    "  grounding really shows (claiming .NET, Rust, Kotlin, Swift, Go, an RTOS,\n"
    "  or device-driver work the grounding never mentions is exactly this —\n"
    "  there is no fixed list, judge each named technology on its own against\n"
    "  the skill list and grounding). A technology attributed to the WRONG\n"
    "  ecosystem is ALWAYS this kind of fabrication, even when the job listing\n"
    "  itself names it — e.g. a Flutter state-management library (Riverpod)\n"
    "  claimed in a React bullet, an iOS framework in an Android entry, a\n"
    "  Python ORM in a Node.js service. The claim must make technical sense,\n"
    "  not merely echo the listing's vocabulary.\n"
    "- a changed workplace context (claiming municipal work happened at a\n"
    "  startup or technology company)\n"
    "- an INVENTED AUDIENCE OR SETTING: people, places or programs the work is\n"
    "  said to serve that the grounding never mentions — students, classes,\n"
    "  courses, lessons, patients, a plant or production line, a client base\n"
    "  (e.g. a hobby circuit board \"for 20 grade 9-12 students\"). The work may\n"
    "  be real; who or where it served is the fabrication.\n"
    "- FUNCTION SUBSTITUTION on an EXPERIENCE (not Project) entry: the bullet's\n"
    "  real activity has been swapped for a different discipline the grounding\n"
    "  does not show, even using only soft vocabulary (e.g. a software/backend\n"
    "  internship rewritten as marketing content-creation, audience growth, or\n"
    "  brand work; a data pipeline rewritten with no trace of what it actually\n"
    "  processed or why). Reworded EMPHASIS of the same real activity is fine;\n"
    "  a DIFFERENT activity wearing the same job title is fabrication.\n"
    "- INCOHERENT PURPOSE: the bullet's stated goal or outcome does not\n"
    "  logically follow from the actual work in the grounding, even when every\n"
    "  individual word is separately true (e.g. a physics/graphics simulation\n"
    "  project described as existing \"to optimize AI workloads\" when the\n"
    "  grounding shows it never touched AI workloads at all). This is a\n"
    "  coherence check, not a vocabulary check — judge whether the sentence's\n"
    "  own logic holds, not just whether its individual nouns appear elsewhere.\n"
    "  A domain expert reading it must not wince at a claim that doesn't add up.\n"
    "  Watch especially for a soft business/compliance phrase (\"certification-\n"
    "  readiness\", \"regulatory alignment\", \"audit preparedness\") spliced into a\n"
    "  bullet next to a metric that has no real causal link to it — e.g. website\n"
    "  documentation \"and certification-readiness\" reducing website downtime:\n"
    "  the metric is real and tied to documentation, but certification-readiness\n"
    "  had nothing to do with that number. Flag the phrase even though each word\n"
    "  alone reads as generic business vocabulary.\n"
    "\n"
    "Do NOT flag — these are allowed reframings, not fabrication:\n"
    "- abstract functional/business vocabulary: operational efficiency, system\n"
    "  integration, system optimization, modernization, product lifecycle,\n"
    "  stakeholder needs, quality assurance, compliance, regulatory awareness,\n"
    "  monitoring, verification, precision, insights, reporting\n"
    "- soft descriptors of the same work: complex, scalable, enterprise,\n"
    "  high-availability, real-time\n"
    "- tools in the candidate's skill list below, even if absent from this\n"
    "  entry's grounding\n"
    "- software tools, libraries, or frameworks closely adjacent to work the\n"
    "  grounding really shows — same ecosystem, same kind of integration (an\n"
    "  entry with real vendor-API integration work may name a popular library\n"
    "  that wraps those same APIs). Flag only named systems that imply a\n"
    "  domain, industry, equipment, or workplace the grounding does not\n"
    "  support\n"
    "- LaTeX markup such as \\textbf{...} or \\textit{...} — ignore markup\n"
    "- anything already present in the grounding\n"
    "\n"
    "When unsure whether a phrase is a concrete domain claim or abstract\n"
    "functional vocabulary, do NOT flag it. Judge ONLY against the grounding\n"
    "text, not general plausibility.\n"
    "\n"
    'Return ONLY a JSON object: {"verdicts": [{"id": <int>,'
    ' "fabricated": true|false, "phrase": "<the unsupported phrase, or empty>"}]}\n'
    "One verdict per item, using the same ids as given.\n"
)


# Domain-fit audit: a general-purpose companion to the deterministic
# specialist_categories gate (which needs a hand-curated term list per
# category, currently only "electrical"). This judge needs no per-domain
# configuration — it works from the entry's own content and the listing's
# text, so it covers any narrow specialist domain (healthcare, construction,
# culinary, legal, ...) a profile owner never anticipated. Both gates feed
# the SAME excluded_ids/capacity-rollback path in render_structured_resume,
# so an LLM outage or a wrong verdict degrades exactly like a model exclude:
# rolled back automatically if the page can't be filled without the entry.
DOMAIN_FIT_AUDIT_PROMPT_HEADER = (
    "You are checking whether resume entries belong on this specific job listing.\n"
    "\n"
    "You will see the job listing once, then a list of the candidate's resume\n"
    "entries (projects and experience). For EACH entry, decide whether it is a\n"
    "clear DOMAIN MISMATCH: the entry's core subject matter belongs to a narrow\n"
    "specialist field that has essentially nothing to do with the listing's\n"
    "field. This applies to ANY domain, not just one industry — a domain\n"
    "mismatch could be an electrical/hardware/avionics entry on a marketing or\n"
    "generalist software listing, a clinical/nursing entry on a construction\n"
    "listing, a construction/trades entry on a legal listing, a culinary entry\n"
    "on a finance listing, or any other pairing where the entry's field and the\n"
    "listing's field simply do not overlap.\n"
    "\n"
    "Flag ONLY when the entry's core work — its equipment, procedures,\n"
    "licensure, or subject-matter discipline — genuinely does not belong in\n"
    "the listing's field. Do NOT flag because of:\n"
    "- generic shared process words (automation, testing, documentation, data\n"
    "  handling, process improvement, communication, teamwork, troubleshooting,\n"
    "  inspection, installation, maintenance, \"hands-on\", equipment) — these\n"
    "  appear in every technical/physical field and are NOT domain signal on\n"
    "  their own. \"Equipment troubleshooting\" in a mining listing does not\n"
    "  match \"hardware debugging\" in an avionics entry just because both\n"
    "  involve physical equipment — the equipment itself is unrelated\n"
    "- the entry being less impressive, less senior, or less directly relevant\n"
    "  than other entries — that is a ranking decision, not a domain mismatch\n"
    "- the listing not naming any specific field at all (a truly generic\n"
    "  listing with no named discipline accepts any entry) — but this is rare:\n"
    "  most listings DO name a specific field (AI, data science, mining\n"
    "  engineering, nursing, ...) even when their tone is casual or their\n"
    "  wording is broad (\"curious and technical\", \"eager to learn\", \"fast-\n"
    "  paced\"). Casual tone is NOT the same as an unnamed field — judge the\n"
    "  field the listing actually names, not how informally it's worded\n"
    "- the employer's stated industry or business (what the COMPANY does) —\n"
    "  judge by what the LISTING asks the person to actually DO day to day,\n"
    "  not the industry vertical the employer operates in. An AI/data role at\n"
    "  a power-equipment or electrical-manufacturing company is still an\n"
    "  AI/data role; it does not make an electrical/hardware entry relevant\n"
    "  just because the employer's business happens to touch electrical work\n"
    "- transferable skills (programming languages, project tools, soft skills)\n"
    "  that legitimately cross domains\n"
    "\n"
    "A broad shared category label is NOT enough on its own — the SPECIFIC\n"
    "sub-discipline must actually correspond, not just the umbrella term:\n"
    "\"engineering\", \"STEM\", \"technical\", and \"data-related\" are umbrella\n"
    "terms, not domain matches. A mining/civil/mechanical engineering listing\n"
    "and an electrical/avionics entry are both \"engineering\" but are\n"
    "different sub-disciplines — still a mismatch. An AI, automation, or data\n"
    "science listing and a hardware/PCB/embedded-firmware entry are both\n"
    "\"technical\" but are different sub-disciplines — still a mismatch, even\n"
    "if the entry mentions software tools (Python, scripting) in service of\n"
    "the hardware work.\n"
    "\n"
    "When unsure, do NOT flag — a false mismatch hides real, relevant\n"
    "experience from the resume. Only flag confident, obvious mismatches.\n"
    "\n"
    'Return ONLY a JSON object: {"verdicts": [{"id": <int>, "mismatch":\n'
    'true|false, "reason": "<short reason, or empty>"}]}\n'
    "One verdict per item, using the same ids as given.\n"
)


def _audit_text(text: str) -> str:
    """Judge-prompt text: LaTeX markup removed, whitespace collapsed. The
    headers already tell the judge to ignore markup; sending it costs tokens."""
    return " ".join(_LATEX_MARKUP_PATTERN.sub("", str(text)).split())


def _compact_json(payload: Any) -> str:
    """One-line, non-ASCII-escaped JSON. `indent=1, ensure_ascii=True` added
    whitespace to every line and turned every dash into a six-character escape."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def build_domain_fit_audit_items(catalog: TemplateCatalog) -> tuple[list[dict], dict[int, str]]:
    """Judge-call payload: one summary per catalog entry (canonical content,
    not tailored bullets — domain identity does not change with tailoring).
    """
    items: list[dict] = []
    id_map: dict[int, str] = {}
    for entry in catalog.entries:
        background = " ".join(catalog.baseinfo_blocks.get(tag, "") for tag in entry.categories)
        summary = " ".join(f"{entry.header} {' '.join(entry.bullets)} {background}".split()).strip()
        item_id = len(items)
        id_map[item_id] = entry.entry_id
        items.append({"id": item_id, "section": entry.section, "summary": summary})
    return items, id_map


def domain_fit_audit_prompt(job_title: str, job_description: str, items: list[dict]) -> str:
    listing_text = f"Title: {job_title}\n{job_description}".strip()
    entries = [{**item, "summary": _audit_text(item.get("summary", ""))} for item in items]
    return (
        DOMAIN_FIT_AUDIT_PROMPT_HEADER
        + "\nJob listing:\n"
        + listing_text
        + "\n\nResume entries:\n"
        + _compact_json(entries)
    )


def apply_domain_fit_verdicts(
    id_map: dict[int, str], verdicts: Any
) -> tuple[list[str], list[str]]:
    """Returns (gated_entry_ids, reasons). Malformed verdicts (bad ids,
    missing fields, wrong types) are ignored — the audit must never be able
    to break a build."""
    gated: list[str] = []
    reasons: list[str] = []
    if not isinstance(verdicts, list):
        return gated, reasons
    for verdict in verdicts:
        if not isinstance(verdict, dict) or not verdict.get("mismatch"):
            continue
        try:
            entry_id = id_map.get(int(verdict.get("id", "")))
        except (TypeError, ValueError):
            entry_id = None
        if entry_id is None or entry_id in gated:
            continue
        gated.append(entry_id)
        reason = " ".join(str(verdict.get("reason") or "").split())[:80]
        reasons.append(f"{entry_id}: {reason}" if reason else entry_id)
    return gated, reasons


def build_grounding_audit_items(
    catalog: TemplateCatalog, selection: StructuredSelection
) -> tuple[list[dict], dict[int, tuple[str, int]]]:
    """Judge-call payload for every genuinely rewritten bullet.

    Grounding per entry matches the render-time validation grounding (canonical
    bullets + header + baseinfo blocks). Bullets that are empty or identical to
    their canonical text are skipped — there is nothing to audit.
    """
    items: list[dict] = []
    id_map: dict[int, tuple[str, int]] = {}
    for entry in catalog.entries:
        provided = selection.bullets.get(entry.entry_id)
        if not provided:
            continue
        background = " ".join(
            catalog.baseinfo_blocks.get(tag, "") for tag in entry.categories
        )
        grounding = f"{' '.join(entry.bullets)} {entry.header} {background}".strip()
        for index, raw in enumerate(provided):
            if index >= len(entry.bullets):
                break
            text = " ".join(str(raw).split()).strip()
            if not text or text == " ".join(entry.bullets[index].split()).strip():
                continue
            item_id = len(items)
            id_map[item_id] = (entry.entry_id, index)
            items.append(
                {"id": item_id, "section": entry.section, "grounding": grounding, "bullet": text}
            )
    return items, id_map


def grounding_audit_prompt(items: list[dict], skill_anchors: tuple[str, ...] = ()) -> str:
    anchors_line = (
        "\nCandidate skill list (never flag these): " + ", ".join(skill_anchors) + "\n"
        if skill_anchors
        else ""
    )
    # Each entry's grounding goes in ONCE and items point at it. It used to
    # ride along with every bullet: measured 2026-09-14, 35 items repeated
    # ~1.6k characters of grounding each, making this audit (66.6k chars)
    # larger than the tailoring prompt it checks.
    keys: dict[str, str] = {}
    compact_items = []
    for item in items:
        grounding = _audit_text(item.get("grounding", ""))
        key = keys.setdefault(grounding, f"g{len(keys)}")
        compact_items.append({**item, "grounding": key, "bullet": _audit_text(item.get("bullet", ""))})
    groundings = {key: text for text, key in keys.items()}
    return (
        GROUNDING_AUDIT_PROMPT_HEADER
        + anchors_line
        + "\nGroundings:\n"
        + _compact_json(groundings)
        + "\n\nItems:\n"
        + _compact_json(compact_items)
    )


#: Claims that violate "mostly true" no matter how loose the mode is.
#:
#: AGGRESSIVE exists to fabricate LIGHTLY: inventing a tool or a process is the
#: point of the mode, and reverting those turns it off. Measured on a 64-listing
#: aggressive run, the judge flagged 3,054 claims — about 48 per build — and
#: reverting all of them took `tailored_pct` from 89.8% to 17.7%. The mode had
#: effectively stopped tailoring.
#:
#: Triaging every one of those flags showed the dangerous ones are a minority
#: and a SEPARABLE minority: 32.4% invented figures, 0.9% invented credentials,
#: and the rest ordinary rewriting. Only these two classes make a resume say
#: something a candidate can be caught out on in an interview — a designation
#: they do not hold, or a number they cannot defend. Both stay reverted; the
#: rest is the light fabrication the mode was asked for.
#:
#: Kept deliberately field-neutral: designations exist in every discipline
#: (P.Eng, CPA, RN, PMP, called to the bar), so this matches the SHAPE of a
#: credential claim rather than listing the ones one profile happens to need.
_CREDENTIAL_CLAIM = re.compile(
    r"\b(?:designation|certified|certificat\w*|credential\w*|licen[sc]\w*"
    r"|accredit\w*|chartered|registered|admitted|called to the bar"
    r"|board[- ]certified|diploma|fellowship"
    r"|[A-Z]{2,5}(?:-[A-Z]{2,5})?\s+(?:certified|designation|licen[sc]e))\b",
    re.IGNORECASE,
)
#: An OUTCOME figure, not any digit. A first attempt matched `\d` and reverted
#: "supporting operation frequencies up to 100 MHz" and "using Microsoft 365" —
#: a technical spec and a product name, neither of which is a claim anyone can
#: be caught out on. Replaying the run's real flags through it cleared only 45%
#: where the triage said two thirds should clear.
#:
#: What actually matters is a figure the candidate would have to defend: a
#: percentage, a money amount, or a count of things served or handled. Units of
#: measurement are excluded by shape, so this stays field-neutral — an
#: electrical bullet may say 100 MHz and a lab bullet 50 mL without either
#: being an achievement claim.
_MEASUREMENT_UNIT = (
    r"(?:[munkmgt]?(?:hz|hertz|b|bps|s|sec|secs|v|a|w|wh|j|n|pa|bar|m|l|g|"
    r"ohm|ohms|bit|bits|byte|bytes|px|dpi|fps|rpm|psi|k)|"
    r"mhz|ghz|khz|mb|gb|kb|tb|ms|us|ns|kv|ma|mm|cm|km|kg|lb|lbs|ml|mol|"
    r"deg|degrees|celsius|fahrenheit|inch|inches|ft|volts?|amps?|watts?)"
)
_INVENTED_FIGURE = re.compile(
    r"\d[\d,.]*\s*%"                       # a percentage
    r"|[$£€]\s*\d"                          # a money amount
    r"|\b\d[\d,.]*\+?\s+"                  # or a count of things, where the
    rf"(?!{_MEASUREMENT_UNIT}\b)"          # following word is not a unit
    r"(?:[a-z][a-z-]*\s+){0,2}"            # (allowing "50+ concurrent users")
    r"[a-z][a-z-]{3,}s\b",
    re.IGNORECASE,
)


#: A figure attached to a change verb is an outcome claim whatever its shape.
#: "decreasing post-synthesis bugs from 12 per week to 5" carries no percentage
#: and no plural after the number, so the figure rule alone missed it — but it
#: is exactly the kind of number a candidate has to defend.
_CHANGE_VERB = re.compile(
    r"\b(?:reduc\w*|cut\w*|decreas\w*|increas\w*|improv\w*|boost\w*|rais\w*|"
    r"lower\w*|sav\w*|shorten\w*|accelerat\w*|grew|grow\w*|doubl\w*)\b",
    re.IGNORECASE,
)
_ANY_DIGIT = re.compile(r"\d")


#: Who or where the work served: the judge's INVENTED AUDIENCE OR SETTING
#: category, which reads as a false story in an interview even when lowercase.
_AUDIENCE_CLAIM = re.compile(
    r"\b(?:students?|pupils?|learners?|class(?:es|rooms?)?|courses?|lessons?|patients?|"
    r"clinics?|hospitals?|clients?|customers?|plants?|factor(?:y|ies)|production lines?|"
    r"warehouses?|stores?|branch(?:es)?|schools?)\b",
    re.IGNORECASE,
)
#: A NAMED thing: an acronym or product-cased token (SCADA, ServiceNow, .NET,
#: Kotlin), i.e. a capital anywhere but the first letter of an ordinary word,
#: or a capitalised word the bullet does not open with.
_NAMED_TOKEN = re.compile(r"(?:\.[A-Za-z]+|[A-Za-z0-9+#]*[A-Z][A-Za-z0-9+#]*)")


def _names_something(phrase: str, bullet: str) -> bool:
    opener = (re.findall(r"[A-Za-z0-9+#.]+", _audit_text(bullet)) or [""])[0]
    for token in re.findall(r"[A-Za-z0-9+#.]+", phrase):
        if not _NAMED_TOKEN.fullmatch(token):
            continue
        if token[1:] != token[1:].lower() or token.startswith("."):
            return True  # SCADA, ServiceNow, .NET
        if token != opener:
            return True  # Kotlin, Azure, mid-sentence
    return False


def _claim_needs_reverting(phrase: str, revert_only_high_risk: bool,
                           revert_only_hard_claims: bool = False, bullet: str = "") -> bool:
    """Whether a flagged claim is serious enough to blank the bullet.

    Three policies, loosest first:
    - light (aggressive): only credentials and figures revert.
    - hard claims (normal mode): those, plus a NAMED system/tool/standard and an
      invented audience or setting. Soft lowercase domain wording ("mechanical
      systems", "calibration parameters") stays: reverting it cost normal mode
      ~2/3 of its canonical fallbacks (80 of 138 over 30 builds, 2026-09-22)
      for phrases an interviewer reads as emphasis, not as a false fact.
    - strict: every flagged claim reverts.
    """
    if not (revert_only_high_risk or revert_only_hard_claims):
        return True
    if not phrase:
        # No phrase means the judge could not say what it objected to. Keep the
        # cautious reading and revert: a claim nobody can inspect is not one to
        # wave through.
        return True
    if _CREDENTIAL_CLAIM.search(phrase) or _INVENTED_FIGURE.search(phrase):
        return True
    if _CHANGE_VERB.search(phrase) and _ANY_DIGIT.search(phrase):
        return True
    if revert_only_high_risk:
        return False
    return bool(_AUDIENCE_CLAIM.search(phrase) or _names_something(phrase, bullet))


def _phrase_in_bullet(phrase: str, bullet: str) -> bool:
    """Whether a judge-quoted phrase really occurs in the bullet, ignoring
    markup, case, spacing and surrounding punctuation or quotes."""
    def _norm(text: str) -> str:
        return " ".join(re.findall(r"[a-z0-9%+#]+", _audit_text(text).lower()))

    wanted = _norm(phrase)
    return not wanted or wanted in _norm(bullet)


def apply_grounding_verdicts(
    selection: StructuredSelection,
    id_map: dict[int, tuple[str, int]],
    verdicts: Any,
    revert_only_high_risk: bool = False,
    observed: list[str] | None = None,
    revert_only_hard_claims: bool = False,
) -> list[str]:
    """Blank out bullets the judge flagged so they render canonical.

    Returns "entry_id[index]: ungrounded domain claim '<phrase>'" reasons for
    the bullets actually reverted. Malformed verdicts (bad ids, missing fields,
    wrong types) are ignored — the audit must never be able to break a build.

    With `revert_only_high_risk`, claims outside the credential/figure classes
    are left standing and appended to `observed` instead;
    `revert_only_hard_claims` also reverts named things and invented
    audiences (see _claim_needs_reverting). They are recorded
    rather than dropped: a claim the pipeline decided to allow should still be
    inspectable, and counting it as a fallback would misreport a bullet that
    was never reverted.
    """
    flagged: list[str] = []
    if not isinstance(verdicts, list):
        return flagged
    for verdict in verdicts:
        if not isinstance(verdict, dict) or not verdict.get("fabricated"):
            continue
        try:
            key = id_map.get(int(verdict.get("id", "")))
        except (TypeError, ValueError):
            key = None
        if key is None:
            continue
        entry_id, index = key
        provided = selection.bullets.get(entry_id)
        if provided is None or index >= len(provided) or not str(provided[index]).strip():
            continue
        full_phrase = " ".join(str(verdict.get("phrase") or "").split())
        if full_phrase and not _phrase_in_bullet(full_phrase, str(provided[index])):
            # The judge quoted words this bullet does not contain: its verdict
            # belongs to another item (misnumbered ids). Measured 2026-09-14:
            # 9 of 125 flags over three repeat audits of the same five builds.
            continue
        phrase = full_phrase[:60]
        detail = f" {phrase!r}" if phrase else ""
        if not _claim_needs_reverting(phrase, revert_only_high_risk, revert_only_hard_claims,
                                      str(provided[index])):
            # Normal mode still drops a soft claim that is only a trailing
            # clause: the rest of the rewrite loses nothing by it.
            trimmed = (_cut_flagged_final_clause(str(provided[index]), full_phrase)
                       if revert_only_hard_claims else None)
            if trimmed is not None:
                provided[index] = trimmed
                if observed is not None:
                    observed.append(f"{entry_id}[{index}]: trimmed ungrounded clause{detail}")
                continue
            if observed is not None:
                observed.append(
                    f"{entry_id}[{index}]: allowed light fabrication{detail}"
                )
            continue
        trimmed = _cut_flagged_final_clause(str(provided[index]), full_phrase)
        if trimmed is not None:
            provided[index] = trimmed
            if observed is not None:
                observed.append(f"{entry_id}[{index}]: trimmed ungrounded clause{detail}")
            continue
        provided[index] = ""
        flagged.append(f"{entry_id}[{index}]: ungrounded domain claim{detail}")
    return flagged


_CLAUSE_CONNECTORS = {"to", "for", "by", "with", "across", "in", "within", "while", "and", "of", "on", "as", "at",
                      "the", "a", "an", "its", "their", "our"}


_CLAUSE_OPENING_PREPOSITIONS = frozenset({
    "to", "for", "by", "with", "across", "within", "while", "in", "on", "into",
    "at", "of", "through", "during", "via", "as"})


def _opens_clause(word: str, previous: str = ",") -> bool:
    """Whether `word` starts a trailing purpose/manner clause: a preposition, or
    a participle ("driving", "ensuring") that follows a comma or a joining
    word. A bare "-ing" word mid-phrase is usually a noun ("machine learning
    pipelines"), so it does not count there."""
    word = word.lower().strip(",;")
    if word in _CLAUSE_OPENING_PREPOSITIONS:
        return True
    joined = previous.endswith(",") or previous.lower() in {"and", "by", "while", "thereby"}
    return joined and word.endswith("ing")


def _cut_flagged_final_clause(bullet: str, phrase: str) -> str | None:
    """The bullet minus a flagged claim that sits in its final clause, else None.

    Reverting the whole bullet for "…, serving as a hands-on example for STEM
    learners" threw away 14 of 15 rewrites on an off-domain page, leaving 17
    one-line originals (2026-09-15). A claim mid-sentence still reverts.
    """
    tokens = re.findall(r"[A-Za-z0-9]+", phrase)
    if not tokens:
        return None
    gap = r"(?:[^A-Za-z0-9]|\\text(?:bf|it)\{)+"
    matches = list(re.finditer(gap.join(map(re.escape, tokens)), bullet, re.IGNORECASE))
    if not matches or re.search(r"[A-Za-z0-9]", bullet[matches[-1].end():]):
        return None
    start = matches[-1].start()
    comma = bullet.rfind(",", 0, start)
    # Back up to the comma only when it opens a clause ("…, cutting print time
    # by 25%"), never a list: "biosensor, SSD1306 display, and Arduino Nano
    # into…" lost its real last item that way.
    lead = bullet[comma + 1:start].split() if comma != -1 else []
    if lead and len(lead) <= 6 and _opens_clause(lead[0]):
        start = comma
    elif comma != -1 and not lead:
        start = comma
    elif not _opens_clause(bullet[start:].split()[0], (bullet[:start].split() or [""])[-1]):
        # No comma opens the clause: back up to the nearest opener just before
        # the claim, or its modifiers dangle. "services in Docker to support
        # reliable portfolio analysis" cut at the claim read "...to support
        # reliable." (v1var, 2026-10-01).
        window = list(re.finditer(r"\S+", bullet[max(comma, 0):start]))
        openers = [m for i, m in enumerate(window) if i >= len(window) - 6
                   and _opens_clause(m.group(), window[i - 1].group() if i else "")]
        if openers:
            start = max(comma, 0) + openers[-1].start()
    words = bullet[:start].rstrip(" ,;").split()
    while words and words[-1].lower() in _CLAUSE_CONNECTORS:
        words.pop()
    kept = " ".join(words).rstrip(" ,;")
    if len(words) < 8 or kept.count("{") != kept.count("}") or kept.count("(") != kept.count(")"):
        return None
    return kept + "."


# Skills rewrite: a real LLM pass over the Skills section (strong-aggressive
# only), replacing the deterministic reorder/inject path
# (_rewrite_skills_for_jd below) with judgement calls the regex-keyword
# matcher can't make — e.g. recognizing a skill is relevant to the listing
# even without literal keyword overlap, or that an owned tool fits a
# different category line than it currently sits in. The one rule that never
# bends: every returned item must come from the candidate's OWNED
# skill_anchors. apply_llm_skills_rewrite re-validates that against the
# model's output regardless of what the prompt asked for, so a model that
# ignores the instruction still can't fabricate a skill onto the resume.
# Strong-aggressive is the only mode that runs this rewrite, and per the
# profile owner (2026-08-28) its Skills section is fabricated from the listing
# exactly as its bullets already are. The ownership rule that used to be "the
# single hard rule" here is therefore gone — deliberately, not by oversight.
# Coursework is the one exception and is never sent to this call at all.
SKILLS_REWRITE_PROMPT_HEADER = (
    "You are rewriting the Skills section of a resume to match one specific\n"
    "job listing as closely as possible.\n"
    "\n"
    "You will see: the job listing, the skills the candidate already lists,\n"
    "the resume content those skills support, and the Skills section's\n"
    "current category labels.\n"
    "\n"
    "For EACH label shown, return an ordered list of items for that line:\n"
    "- Lead with the technologies, tools and platforms THIS LISTING names,\n"
    "  written the way the listing writes them, in whichever line's category\n"
    "  each one fits. These matter more than anything already on the line.\n"
    "- Then fill the line out with the candidate's existing items that suit\n"
    "  this listing, most relevant first.\n"
    "- Aim for roughly 6-9 items per line: enough to look like a real\n"
    "  engineer's toolkit, not so many that the relevant ones get buried.\n"
    "- Drop an existing item when it points at a different discipline than\n"
    "  this listing (hardware tools on a web role, and the reverse). A\n"
    "  shorter line beats a line that argues for the wrong job.\n"
    "- Only name a technology a working engineer in this role would plausibly\n"
    "  use. No invented product names, no tools that do not exist.\n"
    "- Never place the same item on two different lines.\n"
    "- Do not change the label text itself, only the items after it.\n"
    "\n"
    'Return ONLY a JSON object: {"skills": {"<label exactly as given>":\n'
    '["item1", "item2", ...]}}, with one key per label shown below, using the\n'
    "labels verbatim.\n"
)


def gather_rewritten_bullet_text(catalog: TemplateCatalog, selection: StructuredSelection) -> str:
    """Flat text of every entry's effective bullets — the model's tailored
    text where provided, canonical text otherwise. Cheap stand-in for 'what
    the resume will actually say' for prompts that need that context before
    the deterministic render has run (skills rewrite needs to see this to
    judge relevance; waiting for the full render would mean rendering twice).
    """
    parts: list[str] = []
    for entry in catalog.entries:
        provided = selection.bullets.get(entry.entry_id)
        bullets = entry.bullets
        if provided:
            bullets = tuple(
                provided[i] if i < len(provided) and str(provided[i]).strip() else entry.bullets[i]
                for i in range(len(entry.bullets))
            )
        text = " ".join(bullets).strip()
        if text:
            parts.append(f"{entry.header}: {text}")
    return "\n".join(parts)


def _skill_label_key(label_text: str) -> str:
    return label_text.strip().lower().rstrip(":").strip()


def build_skills_rewrite_prompt(
    catalog: TemplateCatalog,
    job_title: str,
    job_description: str,
    rendered_bullets: str,
    keywords: list[str],
    jd_inject_tools: tuple[str, ...] = (),
) -> str | None:
    """Prompt for the strong-aggressive skills rewrite. Returns None when
    there is nothing safe to rewrite — no owned skill_anchors to choose from,
    or no recognizable `\\textbf{Label:} a, b, c` lines in the tail — so the
    caller falls back to the deterministic reorder/inject path instead.

    `jd_inject_tools` (from _extract_jd_tools) is the SAME curated,
    JD-mentioned tool list the deterministic path (_rewrite_skills_for_jd)
    already injects in aggressive modes — a bounded "real tech term the
    listing names" allowance, not open invention. It has to be offered here
    too: without it, this rewrite's stricter "only owned skills" instruction
    would silently strip that already-sanctioned injection back out wherever
    it covers a label.
    """
    if not catalog.skill_anchors:
        return None

    labels: list[str] = []
    in_skills = False
    for line in catalog.tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
            continue
        if not in_skills:
            continue
        core = line.rstrip()
        core = core[:-2].rstrip() if core.endswith("\\\\") else core
        label_match = re.match(r"^\\textbf\{([^}]*)\}\s*(.+)$", core)
        if not label_match or "," not in label_match.group(2):
            continue
        # Coursework is the one line that stays the candidate's real record,
        # so it is never offered to this call.
        if "course" in label_match.group(1).lower():
            continue
        labels.append(label_match.group(1))
    if not labels:
        return None

    owned = ", ".join(catalog.skill_anchor_display.get(a, a) for a in catalog.skill_anchors)
    # Narrower budget than the main structured prompt (4500): this call only
    # picks/orders among a known skill list rather than rewriting bullets, so
    # it needs the requirements section, not the full posting — trimming
    # keeps a second per-build LLM call from doubling the JD token cost.
    listing_text = f"Title: {job_title}\n{excerpt_job_description(job_description, 2500)}".strip()
    keywords_line = (
        "\nListing hard-skill keywords (from an earlier pass): " + ", ".join(keywords) + "\n"
        if keywords
        else ""
    )
    bullets_block = (
        "\n\nResume content this Skills section supports (context only — do\n"
        "not copy sentences from here, only judge which owned skills matter\n"
        "most given what the candidate actually did):\n" + rendered_bullets[:4000]
        if rendered_bullets
        else ""
    )
    jd_tools_block = (
        "\n\nThe listing also specifically names these tools, which are NOT in\n"
        "the candidate's owned list above. You MAY additionally use one of\n"
        "these — and ONLY these — in whichever line's category it fits, on\n"
        "top of the owned skills; do not add any other item from outside\n"
        "either list:\n" + ", ".join(jd_inject_tools)
        if jd_inject_tools
        else ""
    )
    return (
        SKILLS_REWRITE_PROMPT_HEADER
        + "\nJob listing:\n"
        + listing_text
        + keywords_line
        + "\n\nCandidate's owned skills (the ONLY allowed output items):\n"
        + owned
        + "\n\nCurrent Skills section labels:\n"
        + json.dumps(labels, ensure_ascii=True)
        + bullets_block
        + jd_tools_block
    )


def normalize_skills_rewrite_payload(
    payload: Any,
    skill_anchors: tuple[str, ...],
    skill_anchor_display: dict[str, str],
    jd_inject_tools: tuple[str, ...] = (),
    allow_unowned: bool = False,
) -> dict[str, list[str]]:
    """Validate + clean a raw `{"skills": {...}}` payload down to only items
    the candidate actually owns PLUS the same curated jd_inject_tools list
    the deterministic path is already allowed to inject in aggressive modes
    (see _extract_jd_tools) — never anything outside that union, keyed by
    normalized label.

    This is the ONE place that decides whether a model's skills-rewrite
    response is usable at all: an empty result means every item it proposed
    was either malformed or outside both allowances (i.e. invented), so the
    caller should treat the response as a failure and try another provider —
    not silently accept a no-op rewrite as "ok". Shared by
    apply_llm_skills_rewrite (render time) and listing._llm_rewrite_skills
    (provider-acceptance time) so both judge the same response the same way.

    `allow_unowned` drops the ownership check entirely. Strong-aggressive sets
    it (profile owner, 2026-08-28: "let everything in skills be fabricated but
    courses"), which makes Skills JD-driven the same way that mode's bullets
    already are — the section stops being a record of what the candidate owns
    and becomes an answer to what the listing asked for. Off by default and off
    in every other mode, where the ownership union stays the real guard.

    Coursework is NOT covered by this: apply_llm_skills_rewrite refuses the
    model's items for any label containing "course" regardless of this flag, so
    the courses line stays the candidate's real classes.
    """
    if not isinstance(payload, dict):
        return {}
    anchor_set = {a.lower() for a in skill_anchors}
    jd_display = {t.lower(): t for t in jd_inject_tools}
    allowed = set() if allow_unowned else anchor_set | set(jd_display)

    normalized: dict[str, list[str]] = {}
    for label, items in payload.items():
        if not isinstance(label, str) or not isinstance(items, list):
            continue
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in items:
            if not isinstance(raw, str):
                continue
            item = raw.strip()
            if not item:
                continue
            lowered = item.lower()
            if allowed and lowered not in allowed:
                continue  # neither owned nor a sanctioned JD-tool injection — dropped, never rendered
            if (allow_unowned and re.fullmatch(r"[a-z][a-z ]*", item)
                    and lowered not in anchor_set and lowered not in jd_display):
                continue  # a plain word ("healthcare") is a domain, not a skill-line item
            if lowered in seen:
                continue
            seen.add(lowered)
            cleaned.append(skill_anchor_display.get(lowered) or jd_display.get(lowered) or item)
        if cleaned:
            normalized[_skill_label_key(label)] = cleaned
    return normalized


def apply_llm_skills_rewrite(
    tail: str,
    payload: Any,
    skill_anchors: tuple[str, ...],
    skill_anchor_display: dict[str, str],
    max_items_per_line: int = 0,
    jd_inject_tools: tuple[str, ...] = (),
    generosity: int = 100,
    min_items_per_line: int = 0,
    allow_unowned: bool = False,
) -> str:
    """Overlay the model's per-label item lists onto `tail`, keyed by
    normalized label text. Every item is re-validated against skill_anchors
    (plus the sanctioned jd_inject_tools allowance — see
    normalize_skills_rewrite_payload) here regardless of what the model
    returned — this is the actual invention guard, not the prompt wording. A
    label the model didn't cover, or covered with nothing but
    invented/duplicate items, is left untouched (the caller runs this over an
    already deterministically-reordered tail, so "untouched" still means
    "reordered", never "unrendered").

    `jd_inject_tools` gets a second, stronger guarantee beyond validation:
    _rewrite_skills_for_jd (which produces the `tail` this function receives)
    unconditionally injects every JD tool that matches a line's category, and
    that injection survives its own item cap — a hard guarantee elsewhere in
    this pipeline, not a suggestion. If the model's own response for that
    line omits a tool already sitting there from that injection, it is kept
    anyway; only the model's own choice of items is capped, so a guaranteed
    tool can never be pushed out by ordinary items either.
    """
    normalized = normalize_skills_rewrite_payload(
        payload, skill_anchors, skill_anchor_display, jd_inject_tools,
        allow_unowned=allow_unowned,
    )
    if not normalized:
        return tail
    jd_lower = {t.lower() for t in jd_inject_tools}

    out_lines: list[str] = []
    in_skills = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
            out_lines.append(line)
            continue
        stripped = line.rstrip()
        has_break = stripped.endswith("\\\\")
        core = stripped[:-2].rstrip() if has_break else stripped
        label_match = re.match(r"^(\\textbf\{([^}]*)\})\s*(.+)$", core) if in_skills else None
        items = normalized.get(_skill_label_key(label_match.group(2))) if label_match else None
        # A coursework line is a credential list, not a skills list: the items
        # are classes the candidate sat, and the model has no standing to
        # revise them. Found live 2026-08-28 on a strong-aggressive build,
        # E-Commerce Website Developer Intern (Vallari Decor): the model
        # answered the "Relevant Courses" label with the single item "RESTful
        # APIs" — not a course, and it replaced all twenty real ones. The
        # deterministic reorder still runs on this line, so JD-relevant
        # courses lead; only the model's substitution is refused.
        if label_match and "course" in label_match.group(2).lower():
            items = None
        if label_match and items:
            items = list(items)
            existing_lower = {i.lower() for i in items}
            baseline_items = _split_skill_items(label_match.group(3))
            guaranteed = [
                i for i in baseline_items
                if i.lower() in jd_lower and i.lower() not in existing_lower
            ]
            # Generosity is a percentage of the line the candidate actually
            # has, so it reads off the baseline items rather than the model's
            # proposed list — otherwise a short model response would shrink
            # its own cap and compound the trim.
            cap = skills_line_cap(len(baseline_items), max_items_per_line, generosity)
            if cap > 0 and len(items) + len(guaranteed) > cap:
                items = items[: max(0, cap - len(guaranteed))]
            items = items + guaranteed
            # Floor, applied after the cap: the model answers this call with
            # the items it judges JD-relevant, and on a narrow listing that is
            # one or two — so a 12-item Languages line renders as "Python" and
            # a 20-item courses line as a single course. Measured 2026-08-28
            # over 16 strong-aggressive builds: every build had at least one
            # line cut to a single item, Languages averaging 4.6 of 12.
            # Refill from the profile's own items, in the profile's order,
            # never past the cap — the model's choices keep their lead
            # position, they just stop being the whole line.
            if min_items_per_line > 0:
                floor = min(min_items_per_line, len(baseline_items))
                if cap > 0:
                    floor = min(floor, cap)
                if len(items) < floor:
                    have = {i.lower() for i in items}
                    for candidate in baseline_items:
                        if len(items) >= floor:
                            break
                        if candidate.lower() not in have:
                            items.append(candidate)
                            have.add(candidate.lower())
            rebuilt = f"{label_match.group(1)} {', '.join(items)}"
            out_lines.append(rebuilt + (" \\\\" if has_break else ""))
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def _whole_token_search(haystack: str, needle: str) -> re.Match[str] | None:
    """Case-insensitive whole-token occurrence of `needle` in `haystack`.

    A trailing dot only blocks the match when it continues into a token
    ("Node" must not match inside "Node.js", but "WebRTC." at sentence end
    is a legitimate whole-token occurrence).
    """
    return re.search(
        rf"(?<![a-zA-Z0-9.+#]){re.escape(needle)}(?![a-zA-Z0-9+#])(?!\.[a-zA-Z0-9])",
        haystack,
        re.IGNORECASE,
    )


HEADER_TECH_PATTERN = re.compile(r"\\textit\{([^}]*)\}")
MAX_HEADER_TECH_ITEMS = 5


def retarget_header_tech(
    header: str,
    tools: list[str],
    grounding: str,
    skill_anchors: tuple[str, ...] = (),
) -> tuple[str | None, str | None]:
    """Replace the header's \\textit{...} tech list with listing-aimed tools.

    Returns (new_header, None) or (None, rejection_reason). Grounding is
    strict: every tool must appear as a whole token in the entry's own
    canonical text (bullets + baseinfo block + current header), and the
    casing used is the grounding text's, not the model's. Any single
    ungrounded tool rejects the whole list — headers are too prominent for
    partial repair.
    """
    match = HEADER_TECH_PATTERN.search(header)
    if match is None:
        return None, "header has no \\textit tech list"
    if not tools:
        return None, "empty tool list"
    if len(tools) > MAX_HEADER_TECH_ITEMS:
        return None, f"too many tools ({len(tools)})"

    grounded: list[str] = []
    for tool in tools:
        cleaned = " ".join(str(tool).split()).strip(" ,;")
        if not cleaned or len(cleaned) > 30:
            return None, f"bad tool {str(tool)[:40]!r}"
        if re.search(r'[\\{}<>"$%&#_^~]', cleaned):
            return None, f"tool contains markup {cleaned[:40]!r}"
        found = _whole_token_search(grounding, cleaned)
        if found is None:
            return None, f"ungrounded tool {cleaned[:40]!r}"
        canonical_casing = found.group(0)
        # Grounded only as a plain lowercase word that is not a listed skill,
        # it names a practice, not a tool: "PCB Design" became "firmware,
        # hardware integration". pytest / oscilloscopes stay (listed skills).
        if re.fullmatch(r"[a-z][a-z -]*", canonical_casing) and not any(
            _matches_skill_anchor(form, skill_anchors)
            for form in (canonical_casing, canonical_casing.removesuffix("s"))
        ):
            return None, f"not a tool name {canonical_casing[:40]!r}"
        if canonical_casing not in grounded:
            grounded.append(canonical_casing)

    rebuilt = f"\\textit{{{', '.join(grounded)}}}"
    return header[: match.start()] + rebuilt + header[match.end() :], None


def emphasize_listing_tools(
    text: str,
    skill_anchors: tuple[str, ...],
    keywords: list[str],
    max_bold: int,
) -> str:
    """Bold unbolded anchor tools that the listing explicitly asks for.

    Deterministic and additive-only: wraps existing whole-token occurrences of
    (skill anchor ∩ listing keyword) tools in \\textbf, never past `max_bold`
    total bolds, never inside an existing \\textbf group or math span, and
    never a tool that is already bolded somewhere in the bullet. Grounding is
    inherent — only text already present gets wrapped.
    """
    if not skill_anchors or not keywords:
        return text

    keyword_lowered = [k.lower() for k in keywords if k.strip()]

    def _keyword_wants(anchor: str) -> bool:
        anchor_l = anchor.lower()
        for keyword in keyword_lowered:
            if anchor_l == keyword or _whole_token_search(keyword, anchor_l):
                return True
        return False

    bold_count = len(re.findall(r"\\textbf\{", text))
    if bold_count >= max_bold:
        return text

    # Protected spans: existing \textbf{...} groups, math, and \textit groups.
    def _protected(spans_text: str) -> list[tuple[int, int]]:
        spans = [m.span() for m in re.finditer(r"\\text(?:bf|it)\{[^}]*\}", spans_text)]
        spans += [m.span() for m in re.finditer(r"(?<!\\)\$[^$]*(?<!\\)\$", spans_text)]
        return spans

    already_bolded = {
        b.strip().lower() for b in re.findall(r"\\textbf\{([^}]*)\}", text)
    }

    for anchor in skill_anchors:
        if bold_count >= max_bold:
            break
        if len(anchor) < 2 and anchor.lower() != "c":
            continue
        if anchor.lower() in already_bolded or not _keyword_wants(anchor):
            continue
        match = _whole_token_search(text, anchor)
        if match is None:
            continue
        if any(start <= match.start() < end for start, end in _protected(text)):
            continue
        span_text = match.group(0)
        text = f"{text[: match.start()]}\\textbf{{{span_text}}}{text[match.end() :]}"
        already_bolded.add(span_text.lower())
        bold_count += 1

    return text


def _unbold_non_jd_terms(
    text: str,
    jd_tools: tuple[str, ...],
    keywords: list[str],
    jd_text: str = "",
    skill_anchors: tuple[str, ...] = (),
) -> str:
    """Strong-aggressive bolding policy: \\textbf belongs to JD-relevant terms
    and the profile's own declared skills.

    A bold survives when it matches a JD tool / listing keyword, or when the
    phrase appears verbatim (whole-token) in the listing text itself — the
    model reads the FULL description, so its bolds of real JD vocabulary
    (RCFA, Excel, compliance) must not be demoted just because the top-N
    keyword extraction missed them. A bold on a profile skill anchor survives
    too: a quality-technician or French listing names few tools, and demoting
    the candidate's real Python/GD&T left strong pages at ~0.6 bolds a bullet
    against ~1.0 in every other mode (r62st, 2026-10-02). Everything else is
    demoted to plain text: the words stay, the emphasis goes. Demotion also
    stops soft invented phrases ("process maps") leaking into the Skills
    reconcile pass.
    """
    wanted = {t.lower().strip() for t in jd_tools if t.strip()}
    wanted.update(k.lower().strip() for k in keywords if k.strip())
    anchors = [a.lower().strip() for a in skill_anchors if a.strip()]
    if not wanted and not jd_text and not anchors:
        return text
    jd_lower = jd_text.lower()

    def _keep(match: re.Match[str]) -> str:
        phrase = match.group(1)
        p = phrase.strip().lower()
        relevant = any(
            p == w or (len(w) >= 3 and w in p) or (len(p) >= 3 and p in w)
            for w in wanted
        )
        if not relevant and jd_lower and p:
            relevant = bool(_whole_token_search(jd_lower, p))
        if not relevant and p:
            relevant = any(
                p == a or _whole_token_search(a, p) or (len(a) >= 2 and _whole_token_search(p, a))
                for a in anchors
            )
        return match.group(0) if relevant else phrase

    return re.sub(r"\\textbf\{([^}]*)\}", _keep, text)


def _bold_jd_tools(text: str, jd_tools: tuple[str, ...], max_bold: int) -> str:
    """Bold JD-extracted tools that appear unbolded in the bullet text."""
    bold_count = len(re.findall(r"\\textbf\{", text))
    if bold_count >= max_bold:
        return text
    already_bolded = {
        b.strip().lower() for b in re.findall(r"\\textbf\{([^}]*)\}", text)
    }
    protected = [m.span() for m in re.finditer(r"\\text(?:bf|it)\{[^}]*\}", text)]
    protected += [m.span() for m in re.finditer(r"(?<!\\)\$[^$]*(?<!\\)\$", text)]
    for tool in jd_tools:
        if bold_count >= max_bold:
            break
        if tool.lower() in already_bolded:
            continue
        pat = re.compile(
            rf"(?<![a-zA-Z0-9.+#]){re.escape(tool)}(?![a-zA-Z0-9+#])(?!\.[a-zA-Z0-9])",
            re.IGNORECASE,
        )
        match = None
        for m in pat.finditer(text):
            if not any(start <= m.start() < end for start, end in protected):
                match = m
                break
        if match is None:
            continue
        span_text = match.group(0)
        text = f"{text[:match.start()]}\\textbf{{{span_text}}}{text[match.end():]}"
        already_bolded.add(span_text.lower())
        bold_count += 1
        protected = [m.span() for m in re.finditer(r"\\text(?:bf|it)\{[^}]*\}", text)]
        protected += [m.span() for m in re.finditer(r"(?<!\\)\$[^$]*(?<!\\)\$", text)]
    return text


#: An acronym carrying no case information — the shape a real tool (SCADA, PLC)
#: and a country (USA, NSW) share, which is why shape alone cannot separate them.
#: Digits and the punctuation real names use are allowed so CI/CD, TCP/IP, AD&D
#: and ISO9001 are all tested as single tokens.
_BARE_ACRONYM = re.compile(r"[A-Z][A-Z0-9./&+-]{1,7}")


# Skill-line category of a known term; anything unlisted is a generic tool.
_SKILL_CATEGORY_MAP = {
    "tools": {"servicenow", "jira", "zendesk", "salesforce", "splunk", "datadog",
              "grafana", "prometheus", "nagios", "sccm", "intune", "jamf", "autopilot",
              "exchange", "sharepoint", "active directory", "group policy", "wsus",
              "new relic", "pagerduty", "confluence", "notion", "asana", "trello",
              "figma", "sketch", "photoshop", "illustrator", "blender", "maya",
              "autocad", "solidworks", "matlab", "labview", "jmeter", "postman",
              "swagger", "storybook", "microsoft suite", "google suite", "google workspace",
              "office 365", "microsoft 365", "microsoft teams"},
    "frameworks": {"spring", "spring boot", ".net", "asp.net", "django", "rails",
                   "laravel", "express", "nest.js", "next.js", "nuxt", "vue", "angular",
                   "svelte", "flutter", "react native", "xamarin", "ionic",
                   "pytorch", "keras", "opencv", "nltk", "spacy"},
    "platforms": {"aws", "azure", "gcp", "google cloud", "heroku", "digitalocean",
                  "kubernetes", "docker compose", "vmware", "hyper-v", "proxmox",
                  "supabase", "firebase", "vercel", "netlify", "github", "gitlab",
                  "bitbucket"},
    "languages": {"kotlin", "swift", "go", "golang", "rust", "scala", "r", "julia",
                  "perl", "ruby", "php", "lua", "elixir", "haskell", "powershell",
                  "bash"},
}
_SKILL_CATEGORY_FOR = {term: cat for cat, terms in _SKILL_CATEGORY_MAP.items() for term in terms}


# Functional families, for deciding whether a skill the LISTING asks for is
# adjacent to something the CANDIDATE already has. Separate from
# _SKILL_CATEGORY_MAP above, which answers a different question (which Skills
# LINE an item belongs on, e.g. "Languages" vs "Tools").
#
# The rule this serves: aggressive mode may add a skill only when the candidate
# already owns something in the same family — PostgreSQL/SQLite owner offered
# MySQL is a defensible substitution; a candidate with no quality-audit or
# regulated-manufacturing history anywhere is not "adjacent" to IATF 16949.
# Measured 2026-09-16 on freshly harvested Discord listings: aggressive builds
# put "IATF 16949, ISO 9001, FMEA, SPC" and "GMP, GxP, CAPAs" on a computer
# engineering student's resume — three or four acronyms asserting an entire
# licensed discipline at once.
#
# Deliberately spans non-software fields: this bot tailors nursing, legal,
# mechanical and teaching resumes too, and a software-only taxonomy would fail
# closed on all of them and block every legitimate addition.
_SKILL_FAMILIES = {
    "languages": {
        "python", "java", "javascript", "typescript", "c", "c++", "c#", "go",
        "golang", "rust", "kotlin", "swift", "scala", "ruby", "php", "perl",
        "r", "julia", "matlab", "bash", "powershell", "sql", "vhdl",
        "verilog", "systemverilog", "assembly", "fortran", "cobol", "lua",
    },
    "databases": {
        "postgresql", "postgres", "mysql", "sqlite", "oracle", "sql server",
        "mssql", "mongodb", "redis", "cassandra", "dynamodb", "snowflake",
        "bigquery", "redshift", "mariadb", "neo4j", "elasticsearch", "supabase",
    },
    "cloud": {
        "aws", "azure", "gcp", "google cloud", "heroku", "digitalocean",
        "cloudformation", "terraform", "lambda", "ec2", "s3", "vnet",
    },
    "containers_ci": {
        "docker", "kubernetes", "jenkins", "ci/cd", "github actions", "gitlab ci",
        "circleci", "travis", "ansible", "puppet", "helm", "argo", "devops",
    },
    "testing": {
        "pytest", "playwright", "selenium", "cypress", "junit", "jest", "mocha",
        "testng", "jmeter", "loadrunner", "postman", "soapui", "cucumber",
        "unit testing", "integration testing", "test automation",
    },
    "ml": {
        "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn", "pandas",
        "numpy", "scipy", "opencv", "nltk", "spacy", "hugging face",
        "machine learning", "deep learning", "llm", "llms", "nlp",
    },
    "frontend": {
        "react", "angular", "vue", "svelte", "next.js", "nuxt", "html", "css",
        "sass", "tailwind", "bootstrap", "jquery", "webpack", "vite",
    },
    "backend_web": {
        "node.js", "express", "django", "flask", "fastapi", "spring",
        "spring boot", "rails", "laravel", ".net", "asp.net", "graphql",
        "rest", "restful", "restful apis", "grpc",
    },
    "cad": {
        "solidworks", "autocad", "fusion360", "onshape", "catia", "siemens nx",
        "creo", "inventor", "revit", "sketchup", "freecad", "cad",
    },
    "eda_hardware": {
        "altium", "kicad", "eagle", "quartus", "quartus ii", "vivado",
        "multisim", "ltspice", "cadence", "synopsys", "modelsim", "pspice",
        "fpga", "pcb", "stm32", "arduino", "raspberry pi", "mplab",
    },
    "lab_instruments": {
        "oscilloscope", "logic analyzer", "multimeter", "spectrum analyzer",
        "function generator", "power supply", "soldering", "labview",
        "thermal desktop", "abaqus", "ls-dyna", "star-ccm+", "ansys", "comsol",
        "simulink",
    },
    "manufacturing_quality": {
        "iso 9001", "iso9001", "iatf 16949", "iatf16949", "fmea", "spc",
        "apqp", "ppap", "msa", "six sigma", "lean manufacturing", "lean",
        "kaizen", "qms", "8d", "root cause analysis", "gd&t", "as9100",
        "quality management", "iso 13485",
    },
    "pharma_regulatory": {
        "gmp", "cgmp", "gxp", "glp", "gcp", "capa", "capas", "21 cfr part 11",
        "fda", "iso 14971", "validation protocols", "deviation management",
        "pharmacovigilance",
    },
    "clinical": {
        "epic", "cerner", "meditech", "pacs", "emr", "ehr", "phlebotomy",
        "bls", "acls", "patient care", "triage", "medication administration",
    },
    "accounting_finance": {
        "quickbooks", "xero", "sap", "netsuite", "oracle financials", "excel",
        "gaap", "ifrs", "sox", "accounts payable", "accounts receivable",
        "financial modelling", "financial modeling",
    },
    "legal": {
        "westlaw", "lexisnexis", "clio", "contract review", "due diligence",
        "litigation support", "legal research",
    },
    "education": {
        "lesson planning", "curriculum development", "classroom management",
        "differentiated instruction", "iep", "assessment design", "tutoring",
    },
    "office_collab": {
        "microsoft office", "ms office", "microsoft suite", "excel",
        "powerpoint", "word", "outlook", "google workspace", "sharepoint",
        "jira", "confluence", "asana", "trello", "notion", "slack",
        "microsoft teams", "power bi", "tableau", "looker",
    },
    "version_control": {
        "git", "github", "gitlab", "bitbucket", "svn", "mercurial",
    },
}

_SKILL_FAMILY_FOR = {
    term: family for family, terms in _SKILL_FAMILIES.items() for term in terms
}


def skill_family(term: str) -> str | None:
    """Functional family of a skill name, or None when it is not recognised."""
    core = re.sub(r"\(.*?\)", " ", str(term or "")).strip().strip(".,;:()[]{}'\"").lower()
    core = re.sub(r"\s+", " ", core)
    if not core:
        return None
    if core in _SKILL_FAMILY_FOR:
        return _SKILL_FAMILY_FOR[core]
    # "ISO 9001:2015", "Python 3", "C / C++": judge on the recognisable head.
    # The colon split runs FIRST — stripping trailing digits from
    # "iso 9001:2015" eats the 9001 too and leaves a bare "iso".
    for candidate in (
        core.split(":")[0].strip(),
        core.rstrip("0123456789.: ").strip(),
        core.split("/")[0].strip(),
    ):
        if candidate and candidate in _SKILL_FAMILY_FOR:
            return _SKILL_FAMILY_FOR[candidate]
    return None


def skill_is_adjacent(term: str, owned_terms) -> bool:
    """Whether `term` sits in a family the candidate already has something in.

    Fails CLOSED: a term whose family is unrecognised is NOT adjacent. A
    guardrail that waves through everything it does not recognise is not a
    guardrail, and the cost of failing closed is a missed keyword rather than
    a claim the candidate cannot defend in an interview.
    """
    family = skill_family(term)
    if family is None:
        return False
    return any(skill_family(owned) == family for owned in owned_terms)


MAX_INJECTED_SKILLS = 4
# A tagger term at or above this confidence passes the bare-acronym gate
# without being curated: 86% of such uncurated acronyms were real terms on 304
# held-out postings, against 77% at any confidence (scripts/posting_terms_e2e.py).
TAGGED_ACRONYM_CONFIDENCE = 0.8


def _skills_line_admits(term: str) -> bool:
    """Whether a JD term may be asserted flat on the Skills line (see _inject_jd_tools_into_skills).

    Tagger METHOD terms ("root cause analysis", "PCB design") stay in bullets:
    adding them to the Skills candidates took their precision from 85% to 76%.
    """
    kind = getattr(term, "kind", None)
    if kind == "METHOD":
        return False
    if not _BARE_ACRONYM.fullmatch(term) or term.lower() in _CURATED_LOWER:
        return True
    return kind is not None and getattr(term, "confidence", 0.0) >= TAGGED_ACRONYM_CONFIDENCE


def _latex_skill_term(term: str) -> str:
    """A JD term is posting plain text; on the Skills line it is LaTeX. The
    tagger reads names the curated list never held, and an unescaped "C#"
    failed the build on every engine (2026-10-14). Escaped ones stay as they are."""
    return re.sub(r"(?<!\\)([#%&$_])", r"\\\1", str(term))


def _label_takes_category(label_text: str, category: str) -> bool:
    """Whether a Skills line labelled `label_text` is the home for a category.
    "Design Tools" is a specialist line, not the generic tools bucket: school
    subjects and QA tools were filed under it (2026-09-15)."""
    return label_text.startswith(category) or label_text in category


def _is_generic_skill_line(line: str) -> bool:
    """Only a generic line takes uncategorised leftovers."""
    label = re.match(r"^\s*\\textbf\{([^}]*)\}", line)
    return label is not None and label.group(1).lower().startswith(("tools", "technolog", "other", "additional"))


def _inject_jd_tools_into_skills(
    tail: str, jd_tools: tuple[str, ...], skill_anchors: tuple[str, ...],
) -> str:
    """Add JD-extracted tools to the Skills section for ATS keyword coverage.

    Held to a STRICTER admission test than bullet injection, because the two
    ask different questions. A bullet says the candidate did something with a
    term, in a sentence a reader can weigh. A Skills line asserts the term flat,
    with no context, and it is the first thing an ATS parses — so a token that
    is not a tool reads as nonsense rather than as a stretch.

    `_extract_jd_tools` has two passes: curated names, then SHAPE. Pass 2 is
    what made the function field-neutral (nursing, legal, mechanical and
    teaching postings went from zero extracted terms to 5-10), and it is also
    what cannot tell SCADA from a country: a bare all-caps token has the same
    shape either way. Measured on a 74-listing aggressive run, 184 ungrounded
    acronyms reached the Skills lines against HEAD's 8 — **133 of them inserted
    here, not written by the model** — including `USA`, `LATAM`, `NSW`, `AUD`,
    `BAY` and `ET27` presented as tools.

    So bare ALL-CAPS acronyms are admitted here only when curated. Mixed-case
    shape names ("QuickBooks", "PowerSchool", "LexisNexis") still pass on shape,
    because their spelling genuinely is evidence. On that run the rule blocks
    164 of the 184 while keeping AWS, SOX, GDPR, CI/CD, TCP/IP, CNC, PLC, HFSS,
    CPR and PIPEDA.

    Pass 2 is untouched everywhere else: the prompt may still offer these terms
    for a bullet, where the model has to find them a plausible home.

    When the trained tagger produced the list, a bare acronym it is confident
    in passes too, since it read the sentence rather than the spelling; its
    METHOD terms stay out (_skills_line_admits).
    """
    if not jd_tools:
        return tail
    anchor_lower = {a.lower() for a in skill_anchors}
    tail_lower = tail.lower()
    listed = tuple(item.lower() for item in _collect_skills_items(tail))
    new_tools: list[str] = []
    for t in jd_tools:
        if (
            t.lower() not in anchor_lower
            and t.lower() not in tail_lower
            and not _skill_already_listed(t, listed + tuple(n.lower() for n in new_tools))
            and _skills_line_admits(t)
        ):
            new_tools.append(t)
    # Uncapped, one QA posting appended 16 terms to "Design Tools" (2026-09-15);
    # jd_tools lists its strongest terms first (the tagger: tools, then
    # standards, most-repeated first; the rules: curated names first), so the
    # cap keeps the strongest.
    new_tools = new_tools[:MAX_INJECTED_SKILLS]
    if not new_tools:
        return tail

    category_for = _SKILL_CATEGORY_FOR

    buckets: dict[str, list[str]] = {}
    for tool in new_tools:
        cat = category_for.get(tool.lower(), "tools")
        buckets.setdefault(cat, []).append(_latex_skill_term(tool))

    out_lines: list[str] = []
    in_skills = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
        if in_skills:
            label_match = re.match(r"^(\\textbf\{([^}]*)\})\s*(.+)$", line.rstrip().rstrip("\\").rstrip())
            if label_match:
                label_text = label_match.group(2).lower().rstrip(":")
                for cat, tools in list(buckets.items()):
                    if _label_takes_category(label_text, cat):
                        has_break = line.rstrip().endswith("\\\\")
                        core = line.rstrip()
                        if has_break:
                            core = core[:-2].rstrip()
                        core += ", " + ", ".join(tools)
                        if has_break:
                            core += " \\\\"
                        line = core
                        del buckets[cat]
                        break
        out_lines.append(line)

    if buckets:
        remaining = []
        for tools in buckets.values():
            remaining.extend(tools)
        in_skills_fb = False
        last_skills_idx = -1
        for i, ln in enumerate(out_lines):
            if ln.strip().startswith("\\section*"):
                in_skills_fb = "skills" in ln.lower()
            if in_skills_fb and ln.rstrip().endswith("\\\\") and _is_generic_skill_line(ln):
                last_skills_idx = i
        if last_skills_idx >= 0:
            stripped = out_lines[last_skills_idx].rstrip()
            core = stripped[:-2].rstrip()
            out_lines[last_skills_idx] = core + ", " + ", ".join(remaining) + " \\\\"

    return "\n".join(out_lines)


def skills_line_cap(item_count: int, max_items: int, generosity: int = 100) -> int:
    """Effective item cap for ONE Skills line, or 0 for "no cap".

    The single place the two skills limits are combined, shared by every path
    that trims a skills line (deterministic reorder, strong-aggressive
    rewrite, LLM-rewrite overlay) so they cannot drift apart and strip
    differently for the same profile.

    `max_items` is the absolute per-line cap (0 = unlimited, legacy default);
    `generosity` is the percentage of the line's OWN length to keep. Both are
    honoured when both are set and the stricter one wins. The percentage
    floors at one item so no line can be emptied outright, and 100 with no
    absolute cap reproduces the pre-existing reorder-only behaviour exactly.
    """
    caps = [cap for cap in (max_items,) if cap > 0]
    if generosity < 100 and item_count > 0:
        caps.append(max(1, (item_count * generosity) // 100))
    return min(caps) if caps else 0


# Ranking tiers 0-2 are the ones backed by real evidence: the listing names
# the course's subject, the course shares a resume entry with something the
# listing named, or the posting's own prose matches it. Tier 3 is the loose
# shared-significant-word tier the ranking comments already call "the last
# resort before canonical filler" — it is what put circuits coursework on
# backend postings via the word "systems", so it does not count as relevant
# for sizing even though it still orders the survivors.
_COURSE_RELEVANT_TIER = 2


def _course_line_length(
    items: list[str],
    rank: Callable[[str], tuple[int, int]],
    bounds: tuple[int, int],
) -> int:
    """How many courses to keep: as many as genuinely fit THIS listing.

    A coursework line is prose, not an ATS keyword surface, so a fixed count
    is the wrong instrument — it shows eight courses whether the posting has
    eight worth showing or two. This sizes the line off the ranking that
    already ordered it: every course at `_COURSE_RELEVANT_TIER` or better is
    kept, and the count therefore moves with the listing.

    `bounds` are a floor and ceiling, not a target. The floor keeps a
    near-miss posting from rendering a one-course line (the section still has
    to look like a resume); the ceiling stops a broad software listing, where
    most of a CE course list legitimately matches, from spending half the page
    on coursework. A line shorter than the floor is returned whole rather than
    padded with items it does not have.
    """
    low, high = bounds
    relevant = sum(1 for item in items if rank(item)[0] <= _COURSE_RELEVANT_TIER)
    return max(1, min(len(items), high, max(low, relevant)))


# Matryoshka dimension used to rank Skills-line items against the job
# description. Skill strings are short (1-3 tokens), so this is a coarse
# "is this even in the neighborhood" signal, not fine-grained retrieval --
# 128-d loses negligible ranking quality over 384-d for that use (checked
# empirically on the same nomic-embed-text-v1.5 model: pairwise orderings
# over a sample of owned-skill lists against several job descriptions were
# identical between 128-d and 384-d in every case tried) while embedding
# roughly 3x faster, and the whole pass has to stay cheap enough to run on
# every build in every mode, not just strong-aggressive.
_SKILLS_SEMANTIC_DIM = 128

# A skill's semantic score below this (cosine similarity, roughly [0,1] after
# the +1/2 shift -- see _semantic_skill_scores) is treated as "no signal",
# not "irrelevant": nomic-embed-text similarity for genuinely unrelated short
# strings rarely goes near 0, so treating low-but-nonzero scores as strong
# signal would rank noise. Items below this floor keep their lexical-only
# relevance instead of being promoted by a weak semantic score.
_SKILLS_SEMANTIC_FLOOR = 0.15

# Minimum coefficient of variation (stdev/mean) before the semantic tier is
# allowed to reorder anything. Measured on this host with nomic-embed-text-v1.5
# over real skill lists and JDs:
#
#   service-design JD, 3 items ........ 0.061   must not reorder
#   irrelevant JD, 8 items ............ 0.061   must not reorder
#   generic-admin JD, 8 items ......... 0.066   must not reorder
#   power-distribution JD, 3 items .... 0.087   must not reorder
#   web JD, 8 items ................... 0.154   must reorder
#   hardware JD, 8 items .............. 0.161   must reorder
#   web JD, 3 items ................... 0.196   must reorder
#
# The gap between 0.087 and 0.154 is the whole separation, so 0.12 sits in it.
# Item count does NOT drive this: eight items against an irrelevant posting
# score as flat (0.061) as three do.
_SKILLS_SEMANTIC_MIN_SPREAD = 0.12

# Default per-line keep fraction applied by render_structured_resume's own
# call into reorder_skills_for_keywords when a profile has not configured its
# own cap (max_skill_items_per_line=0, skills_generosity=100 -- the
# RenderConfig defaults). reorder_skills_for_keywords itself keeps its
# documented "cap 0 == no cap, reorder-only" contract for direct callers
# (tests rely on this); this constant only changes what the RENDER PIPELINE
# passes in when a profile hasn't opted into a cap of its own. Without some
# default cap here, a Skills line was reordered but never actually
# FILTERED -- everything still rendered, just reshuffled -- which is the root
# of the "Skills is byte-identical across every job" defect this exists to
# fix. 75 keeps three quarters of each line (drops at most a quarter by
# default); the floor inside reorder_skills_for_keywords (min 4 items / 60%
# of the line, whichever is smaller drop) still applies on top, so a short or
# generic JD can't collapse a category to 0-1 items.
_SKILLS_DEFAULT_FILTER_GENEROSITY = 75


def _semantic_relevance_threshold(scores: dict[str, float]) -> float:
    """Adaptive cutoff for "this owned skill is semantically relevant".

    A fixed absolute cosine cutoff does not work for short skill strings:
    measured over real profile skill lists against real job descriptions,
    nomic-embed-text similarity for two UNRELATED short tech terms (e.g.
    "React" against a hardware-only JD) still lands around 0.40-0.55, in the
    same range as genuinely related terms -- there is no single global score
    that cleanly separates them. What DOES separate them is each item's score
    relative to the rest of that candidate's own skill list against THIS job
    description, so the cutoff is computed per call: mean + 0.5 standard
    deviations of the scores actually produced, floored at
    _SKILLS_SEMANTIC_FLOOR so a near-uniform score distribution (e.g. a very
    short/generic JD) does not mark everything "relevant".
    """
    import statistics

    values = list(scores.values())
    if len(values) < 3:
        return _SKILLS_SEMANTIC_FLOOR
    mean = statistics.fmean(values)
    stdev = statistics.pstdev(values)
    if mean <= 0 or (stdev / mean) < _SKILLS_SEMANTIC_MIN_SPREAD:
        # No signal: the JD does not distinguish these items, so promoting
        # anything is noise. mean + 0.5*stdev is a RELATIVE cutoff and always
        # selects roughly the top third, however irrelevant the posting --
        # _SKILLS_SEMANTIC_FLOOR was meant to prevent that but at 0.15 never
        # binds, because unrelated short tech terms still score 0.40-0.55.
        # Refusing outright is the only thing that does.
        return max(values) + 1.0
    return max(_SKILLS_SEMANTIC_FLOOR, mean + 0.5 * stdev)


# Above this many candidate items, skip the semantic pass entirely (lexical
# tiers still run). Bounds the worst-case per-build cost: measured on this
# host, the engine's batch encode path runs ~800ms/item and never caches
# (see _semantic_skill_scores), so an unbounded item count could make a
# single build take tens of seconds. A Skills section this large is already
# past what any of the four category lines render meaningfully anyway.
_SKILLS_SEMANTIC_MAX_ITEMS = 40


def _semantic_skill_scores(items: list[str], jd_text: str) -> dict[str, float] | None:
    """Cosine-similarity score of each owned skill string against the JD text.

    Returns None (never raises) when the semantic engine, its weights, or
    numpy are unavailable, when jd_text is empty, or when there are more than
    _SKILLS_SEMANTIC_MAX_ITEMS candidates -- callers must fall back to pure
    lexical relevance in that case. This runs on hosts without the nomic
    model downloaded, and a resume build must never fail because this
    optional ranking pass could not run.

    Items are embedded ONE AT A TIME rather than as a single batch. Measured
    on this host (nomic-embed-text-v1.5 via the sentence-transformers
    fallback backend, no GPU): a batch call amortizes per-call overhead
    better on a COLD cache (~800ms/item vs ~2.4s/item sequential), but the
    engine's LRU only caches single-text calls, never batch ones. A
    candidate's owned skill strings are the same across every build for that
    profile, so encoding them one at a time means every build after the
    first (in this process's lifetime) hits the cache and pays ~0ms for
    those items -- only a never-before-seen item or the JD query itself
    (always a fresh single string, and also cached) costs real inference
    time. For a long-running bot process this wins heavily on steady-state
    latency at the cost of a slower first build per profile.
    """
    if not items or not jd_text.strip() or len(items) > _SKILLS_SEMANTIC_MAX_ITEMS:
        return None
    try:
        from services.semantic.engine import get_semantic_engine
        from services.semantic.prompts import TASK_SEARCH_DOC, TASK_SEARCH_QUERY

        engine = get_semantic_engine()
        query_vec = engine.encode(
            jd_text[:4000], dim=_SKILLS_SEMANTIC_DIM, task_type=TASK_SEARCH_QUERY
        )
        if query_vec is None:
            return None
        vecs = engine.encode(items, dim=_SKILLS_SEMANTIC_DIM, task_type=TASK_SEARCH_DOC)
        if vecs is None or len(vecs) != len(items):
            return None
        sims = vecs @ query_vec
        return {item: float(sim) for item, sim in zip(items, sims)}
    except Exception:
        # Missing weights, missing optional deps, OOM, whatever -- the
        # deterministic lexical path below still runs on its own.
        return None


def _rewrite_skills_for_jd(
    tail: str,
    jd_tools: tuple[str, ...],
    keywords: list[str],
    skill_anchors: tuple[str, ...],
    max_items: int = 0,
    generosity: int = 100,
    jd_text: str = "",
    min_item_fraction: float = 0.0,
    min_items_floor: int = 0,
) -> str:
    """Rewrite skills section to match JD keywords, reordering and (when a
    cap/generosity is set) filtering each line down to what is actually
    relevant to THIS listing.

    JD-relevant canonical items lead, JD tools are inserted into their
    categorical lines, and the remaining canonical items follow (previously
    they were silently dropped, leaving gutted lines like "Languages: C,
    SQL"). `max_items` caps each line with the normal-mode reorder's
    semantics: only unmatched trailing items are cut, matched/JD items always
    survive the cap. Relevance is lexical (whole-token matching, so a
    single-letter item like "C" can't ride substring noise) OR-ed with
    semantic similarity against `jd_text` when the local semantic engine is
    available (see _semantic_skill_scores) -- this is what lets an owned
    skill the JD never names verbatim (e.g. "Altium" against a posting that
    says "PCB layout") surface anyway. Every emitted item is still drawn only
    from what `tail` already lists (owned) plus the sanctioned jd_tools
    injection -- this function only reorders/filters, it never invents.

    `min_item_fraction`/`min_items_floor` set a stable minimum per line: at
    least `min_items_floor` items (or the whole line if it has fewer) are
    always kept, and at most `1 - min_item_fraction` of a line is ever
    dropped -- chosen so a short/generic JD can't collapse a category to 0-1
    items, which would read as a rendering bug rather than tailoring.
    """
    if not jd_tools and not keywords and not jd_text.strip():
        return tail

    semantic_scores = _semantic_skill_scores(_collect_skills_items(tail), jd_text)
    semantic_threshold = (
        _semantic_relevance_threshold(semantic_scores) if semantic_scores else _SKILLS_SEMANTIC_FLOOR
    )

    all_kw = {k.lower().strip() for k in keywords if k.strip()}
    all_kw.update(t.lower().strip() for t in jd_tools if t.strip())

    category_for = _SKILL_CATEGORY_FOR

    jd_by_cat: dict[str, list[str]] = {}
    for tool in jd_tools:
        cat = category_for.get(tool.lower(), "tools")
        jd_by_cat.setdefault(cat, []).append(_latex_skill_term(tool))

    # Seeded with every item the section ALREADY carries, on any line, so a JD
    # tool the profile lists under a different label is never injected a second
    # time. Per-line dedup alone could not see this: "pytest" is categorised
    # here as a tool but sits on the profile's Frameworks line, and a
    # strong-aggressive build rendered it in both places (found 2026-09-03).
    # Seeding `placed` also keeps such a tool out of the end-of-section
    # fallback append below, which is the other way a duplicate got in.
    placed: set[str] = {item.lower() for item in _collect_skills_items(tail)}
    # Listing tools added across the whole section; uncapped, strong mode put 15
    # of them in front of a "Design Tools" line (2026-09-15).
    placed_new: list[str] = []
    out_lines: list[str] = []
    in_skills = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
            out_lines.append(line)
            continue

        stripped = line.rstrip()
        has_break = stripped.endswith("\\\\")
        core = stripped[:-2].rstrip() if has_break else stripped
        label_match = re.match(r"^(\\textbf\{([^}]*)\})\s*(.+)$", core) if in_skills else None

        if label_match:
            label_full = label_match.group(1)
            label_text = label_match.group(2).lower().rstrip(":")
            items = _split_skill_items(label_match.group(3))

            line_cat = None
            for cat in _SKILL_CATEGORY_MAP:
                if _label_takes_category(label_text, cat):
                    line_cat = cat
                    break

            relevant: list[str] = []
            rest: list[str] = []
            seen_lower: set[str] = set()
            for item in items:
                il = item.lower()
                if il in seen_lower:
                    continue
                seen_lower.add(il)
                lexically_relevant = il in all_kw or any(
                    _whole_token_search(il, kw) or _whole_token_search(kw, il)
                    for kw in all_kw
                )
                semantic_score = semantic_scores.get(item) if semantic_scores else None
                if lexically_relevant or (
                    semantic_score is not None and semantic_score >= semantic_threshold
                ):
                    relevant.append(item)
                else:
                    rest.append(item)

            # Within each bucket, items with a stronger semantic score lead --
            # sort is stable, so items with no score (engine unavailable, or
            # this item scored below the floor) keep their original relative
            # order rather than being shuffled by a missing signal.
            if semantic_scores:
                relevant.sort(key=lambda i: -(semantic_scores.get(i) or 0.0))
                rest.sort(key=lambda i: -(semantic_scores.get(i) or 0.0))

            jd_added: list[str] = []
            if line_cat and line_cat in jd_by_cat:
                for tool in jd_by_cat[line_cat]:
                    tl = tool.lower()
                    if tl not in seen_lower and tl not in placed and len(placed_new) < MAX_INJECTED_SKILLS:
                        jd_added.append(tool)
                        placed_new.append(tool)
                        seen_lower.add(tl)
                    placed.add(tl)

            kept = relevant + jd_added
            # A coursework line has already been sized by relevance upstream
            # (`_course_line_length`, against the profile's own
            # `course_item_bounds`), so the generic item cap must not size it a
            # second time. Applying both trimmed a 3-course line the profile's
            # floor had just set to 2 -- the floor exists because a section
            # still has to look like a resume, and two courses under a
            # "Relevant Courses" heading does not.
            cap = 0 if "course" in label_text else skills_line_cap(
                len(items), max_items, generosity
            )
            if cap:
                # Opt-in stable minimum -- off by default (min_items_floor=0,
                # min_item_fraction=0.0), so a caller that asks for an exact
                # cap still gets exactly that. Floor is the larger of
                # min_items_floor and (1 - min_item_fraction) of the line,
                # capped at the line's own length -- a 3-item line is never
                # padded past what it actually has.
                if min_items_floor > 0 or min_item_fraction > 0:
                    floor = min(
                        len(items),
                        max(min_items_floor, round(len(items) * (1 - min_item_fraction))),
                    )
                    cap = max(cap, floor)
                kept += rest[: max(0, cap - len(kept))]
            else:
                kept += rest

            out_lines.append(f"{label_full} {', '.join(kept)}" + (" \\\\" if has_break else ""))
        else:
            out_lines.append(line)

    remaining = [
        t for cat_tools in jd_by_cat.values() for t in cat_tools
        if t.lower() not in placed
    ][: max(0, MAX_INJECTED_SKILLS - len(placed_new))]
    if remaining:
        in_skills_fb = False
        last_skills_idx = -1
        for i, ln in enumerate(out_lines):
            if ln.strip().startswith("\\section*"):
                in_skills_fb = "skills" in ln.lower()
            if in_skills_fb and ln.rstrip().endswith("\\\\") and _is_generic_skill_line(ln):
                last_skills_idx = i
        if last_skills_idx >= 0:
            s = out_lines[last_skills_idx].rstrip()
            out_lines[last_skills_idx] = s[:-2].rstrip() + ", " + ", ".join(remaining) + " \\\\"

    return "\n".join(out_lines)


def _filter_keywordless_bullets(
    ordered_keys: list[tuple[str, int]],
    resolved: dict[tuple[str, int], str],
    kept_indices: dict[str, list[int]],
    keywords: list[str],
    jd_tools: tuple[str, ...],
    tailored_flags: dict[tuple[str, int], bool] | None = None,
    min_visible: int = 0,
) -> list[str]:
    """Drop TAILORED bullets that contain zero JD keyword bolds.

    The "no keywords → scrapped" contract in the strong-aggressive prompt
    applies to the model's fabricated bullets only. Canonical fallbacks
    (validation rejects, audit blanks, missing slots) are exempt — truthful
    filler beats a bare page — and scrapping stops before the page would
    drop below `min_visible` bullets.

    Scrapping also stops at MIN_ENTRY_DEPTH per entry rather than at one. The
    page-level `min_visible` guard is not enough on its own: profiles set their
    own min_visible_bullets, and one that ships `min_visible_bullets: 1` gave
    this filter licence to strip every entry to a single bullet. That is how
    strong-aggressive bottomed out — 51% of its bullets carry no bold at all,
    so nearly every tailored bullet was scrappable, and builds landed at five
    entries with one bullet each (measured 2026-09-16: 19% of strong builds
    stubbed 2+ entries; plain and aggressive stubbed none). An entry below
    MIN_ENTRY_DEPTH reads as a stub whatever the contract says, so the same
    structural floor the page-fit trim honours applies here.
    """
    all_kw = {k.lower().strip() for k in keywords if k.strip()}
    all_kw.update(t.lower().strip() for t in jd_tools if t.strip())

    reasons: list[str] = []
    to_remove: list[tuple[str, int]] = []
    for key in ordered_keys:
        if tailored_flags is not None and not tailored_flags.get(key, False):
            continue
        bolds = re.findall(r"\\textbf\{([^}]+)\}", resolved[key])
        has_kw = any(
            b.lower().strip() in all_kw
            or any(kw in b.lower() or b.lower() in kw for kw in all_kw)
            for b in bolds
        )
        if not has_kw:
            to_remove.append(key)

    total = sum(len(v) for v in kept_indices.values())
    for entry_id, index in to_remove:
        if min_visible and total <= min_visible:
            break
        if (
            len(kept_indices.get(entry_id, [])) > MIN_ENTRY_DEPTH
            and index in kept_indices[entry_id]
        ):
            kept_indices[entry_id].remove(index)
            ordered_keys.remove((entry_id, index))
            if tailored_flags is not None:
                tailored_flags.pop((entry_id, index), None)
            reasons.append(f"{entry_id}[{index}]: no JD keywords bolded")
            total -= 1

    return reasons


def _skill_key(item: str) -> str:
    """Identity of a Skills item for equality comparisons.

    Punctuation and spacing are noise between two spellings of the SAME tool
    ("Node.js" / "node js" / "NodeJS"), so they are stripped, and a trailing
    "js" is dropped so the framework suffix cannot make one spelling look
    like a different skill. Deliberately does NOT collapse containment:
    "React" and "React Native" are different skills, and "Java" is not
    "JavaScript" — the containment cases that ARE legitimate go through
    _skill_item_backed instead.
    """
    key = re.sub(r"[^a-z0-9+#]", "", item.lower())
    if key.endswith("js") and len(key) > 4:
        key = key[:-2]
    return key


def _skill_item_backed(item: str, candidates: tuple[str, ...]) -> bool:
    """True when a Skills item is the same tool as one of `candidates`.

    Equality is on _skill_key, plus containment in EITHER direction at
    non-alphanumeric boundaries only — "PyTorch" backs the item "PyTorch
    Lightning" and vice versa, but "JavaScript" does not back "Java" and
    "SQL" does not back "MySQL". That boundary rule is the whole point of
    not reusing _matches_skill_anchor here: its bare `normalized in anchor`
    substring test both KEEPS unbacked items (a bullet bolding "JavaScript"
    silently justified a "Java" skills claim) and SUPPRESSES real additions
    (a bolded "JavaScript" counted as already present because the line said
    "Java").
    """
    item_key = _skill_key(item)
    if not item_key:
        return False
    item_l = item.strip().lower()
    for candidate in candidates:
        cand_l = candidate.strip().lower()
        if not cand_l:
            continue
        if _skill_key(candidate) == item_key:
            return True
        if len(item_l) >= 3 and _boundary_contains(cand_l, item_l):
            return True
        if len(cand_l) >= 3 and _boundary_contains(item_l, cand_l):
            return True
    return False


def _boundary_contains(haystack: str, needle: str) -> bool:
    """`needle` occurs in `haystack` delimited by non-alphanumerics.

    Unlike _whole_token_search, a "." counts as a boundary on both sides:
    "react" must be found inside "react.js" (same skill, two spellings)
    while staying out of "javascript" (different skill).
    """
    return bool(
        re.search(
            rf"(?<![a-z0-9+#]){re.escape(needle)}(?![a-z0-9+#])",
            haystack,
            re.IGNORECASE,
        )
    )


def _skill_already_listed(term: str, existing: tuple[str, ...]) -> bool:
    """True when a bolded bullet term is already covered by the Skills line.

    Deliberately one-directional where _skill_item_backed is symmetric: an
    existing "PyTorch Lightning" already covers a bolded "PyTorch", but an
    existing "React" does NOT cover a bolded "React Native" — that is a
    second, real skill, and suppressing it was the add direction's own
    version of the substring bug.
    """
    term_key = _skill_key(term)
    if not term_key:
        return False
    term_l = term.strip().lower()
    for item in existing:
        item_l = item.strip().lower()
        if not item_l:
            continue
        if _skill_key(item) == term_key:
            return True
        if len(term_l) >= 3 and _boundary_contains(item_l, term_l):
            return True
    return False


def _is_jd_relevant_skill(item: str, jd_terms: tuple[str, ...]) -> bool:
    """True when a Skills item is one the listing itself asked for.

    Same whole-token, both-directions test _rewrite_skills_for_jd uses to
    decide which owned items lead the line — reused here so the prune cannot
    delete the very item that pass just promoted.
    """
    il = item.strip().lower()
    if not il:
        return False
    return any(
        il == term
        or _whole_token_search(il, term) is not None
        or _whole_token_search(term, il) is not None
        for term in jd_terms
    )


def _reconcile_skills_and_bullets(
    tail: str,
    rendered_sections: str,
    jd_tools: tuple[str, ...],
    skill_anchors: tuple[str, ...] = (),
    keywords: list[str] | None = None,
    min_items_per_line: int = 0,
    allow_unowned: bool = False,
    own_skills: tuple[str, ...] = (),
) -> str:
    """Ensure bidirectional consistency between bolded bullet terms and skills:
    a term bolded in a bullet but missing from Skills gets added, AND a
    Skills item that is never bolded anywhere in the actual bullets gets
    dropped — an isolated skill claim the resume text never backs up is
    exactly the kind of thin, unsupported line-item this pass exists to
    prevent. A line whose PRE-reconciliation content was itself empty is
    removed entirely rather than left as a bare `\\textbf{Label:} \\\\`.

    Floor: if pruning would empty a line that DID have content going in, the
    line falls back to that pre-prune (already relevance-ranked) content
    instead of vanishing — found live: the skills-rewrite LLM and the
    bullet-bolding pass can pick slightly different terms on the same run,
    and losing an entire category to that mismatch is a coverage gap, not a
    fabrication.

    The ADD direction is gated to skill_anchors + jd_tools when either is
    given — same universe the LLM skills rewrite is validated against (see
    normalize_skills_rewrite_payload). Without this, a bullet could bold a
    phrase that only LOOKS tool-shaped (title-case words passing
    _is_boldworthy's style heuristic, e.g. a JD phrase like "Agentic
    Harness" sourced from the model's open-ended `keywords` field) and this
    pass would add it straight into Skills with no ownership check at all —
    found live via a real strong-aggressive trial (2026-08-20). PRUNE has no
    such gate: it only ever removes, so it can't introduce a new claim.

    Every comparison here (already-present, owned/jd-tool, bolded-backing)
    uses _matches_skill_anchor's whole-token/fragment matching, not byte
    equality — a bullet bolding "React.js" must be recognized as backing a
    "React" skills-line item (and vice versa), or a real skill silently
    falls out of Skills just because the bullet and the skills line phrased
    it differently.

    `keywords` (the listing's own hard-skill terms) exempts an item from the
    prune: an owned skill the LISTING explicitly asks for is the single most
    important thing the section can say, and dropping it because no bullet
    happened to bold it undoes the promotion _rewrite_skills_for_jd just
    made — the two passes were contradicting each other.

    Harvests \\textbf spans from BULLET lines only — entry headers also bold
    their titles (job titles, project names), and harvesting those used to
    dump "frontend development intern," into the Tools line. Original casing
    is preserved and trailing punctuation stripped.
    """
    item_text = "\n".join(
        m.group(0)
        for m in re.finditer(
            r"^\s*\\(?:item\b|resumeItem\b).*$", rendered_sections, re.MULTILINE
        )
    )
    original_for: dict[str, str] = {}
    for span in re.findall(r"\\textbf\{([^}]+)\}", item_text):
        cleaned = span.strip().strip(",;:. ")
        if not cleaned or len(cleaned) > 40:
            continue
        original_for.setdefault(cleaned.lower(), cleaned)
    if not original_for:
        return tail

    category_for = _SKILL_CATEGORY_FOR

    existing_tail_items: list[str] = []
    in_skills_scan = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills_scan = "skills" in line.lower()
            continue
        if not in_skills_scan:
            continue
        core = line.rstrip()
        core = core[:-2].rstrip() if core.endswith("\\\\") else core
        m = re.match(r"^\\textbf\{([^}]*)\}\s*(.+)$", core)
        if m:
            existing_tail_items.extend(i.lower() for i in _split_skill_items(m.group(2)))
    existing_tail_items_t = tuple(existing_tail_items)

    jd_terms = tuple(t.lower().strip() for t in jd_tools if t.strip()) + tuple(
        k.lower().strip() for k in (keywords or []) if k.strip()
    )

    add_allowed = tuple(a.lower() for a in skill_anchors) + tuple(t.lower() for t in jd_tools)
    if allow_unowned:
        # Strong-aggressive: the bullets are written from the listing, so a term
        # they bold is a listing term. Blocking it from Skills would leave the
        # page bolding vocabulary the Skills section never claims -- the exact
        # mismatch this pass exists to close.
        add_allowed = ()
    missing: dict[str, list[str]] = {}
    for term, original in original_for.items():
        already_present = _skill_already_listed(term, existing_tail_items_t)
        owned_or_jd = not add_allowed or _matches_skill_anchor(term, add_allowed)
        # A bolded plain word ("healthcare") is a domain, not a skill-line item.
        plain_word = (re.fullmatch(r"[a-z][a-z ]*", original) is not None
                      and not _matches_skill_anchor(term, skill_anchors)
                      and term not in {t.lower() for t in jd_tools})
        # Applies even under allow_unowned. That flag answers "may this
        # candidate claim a skill they do not own", which strong-aggressive
        # answers yes by design; it does NOT answer "is this string a skill at
        # all". Conflating the two let a bolded "iCIMS" become the Skills
        # section's only item — leeway over claims is not licence to list
        # posting furniture.
        if not names_a_skill(original):
            continue
        if not already_present and owned_or_jd and not plain_word:
            cat = category_for.get(term, "tools")
            missing.setdefault(cat, []).append(original)

    out_lines: list[str] = []
    in_skills = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
            out_lines.append(line)
            continue
        if not in_skills:
            out_lines.append(line)
            continue
        stripped = line.rstrip()
        has_break = stripped.endswith("\\\\")
        core = stripped[:-2].rstrip() if has_break else stripped
        label_match = re.match(r"^(\\textbf\{([^}]*)\})\s*(.+)$", core)
        if not label_match:
            out_lines.append(line)
            continue

        label_full = label_match.group(1)
        label_text = label_match.group(2).lower().rstrip(":")
        items = _split_skill_items(label_match.group(3))
        own_items = [i for i in items if _skill_already_listed(i, own_skills)] if own_skills else list(items)

        # Add: any bolded bullet term whose category matches this line and
        # isn't already present (fuzzy — two different bullets can bold
        # "React" and "React.js" as separate original_for entries; without
        # this they'd both get appended as near-duplicates of each other).
        for cat, terms in list(missing.items()):
            if _label_takes_category(label_text, cat):
                existing_lower: list[str] = [i.lower() for i in items]
                for term_original in terms:
                    if not _skill_already_listed(term_original, tuple(existing_lower)):
                        items.append(term_original)
                        existing_lower.append(term_original.lower())
                del missing[cat]
                break

        # Prune: a skill with nothing bolded for it anywhere in the actual
        # bullets is an isolated claim the resume text never backs up —
        # UNLESS the listing itself asked for it, in which case keeping it is
        # the entire job of this section. Matched against the bolded spans at
        # token boundaries (see _skill_item_backed) so a "React" skills item
        # survives a bullet that bolded "React.js", while a "Java" item is
        # not rescued by an unrelated "JavaScript" bold.
        pre_prune_items = items
        bolded_terms = tuple(original_for.keys())
        items = [
            i for i in items
            if _skill_item_backed(i, bolded_terms) or _is_jd_relevant_skill(i, jd_terms)
        ]
        if not items:
            # Floor: this line's bolding just didn't line up with this
            # particular bullet rewrite (common when the skills-rewrite LLM
            # and the bullet-bolding pass pick slightly different terms on a
            # given run) — that's a coverage gap, not a fabrication. Losing
            # the whole category is worse than keeping its already
            # relevance-ranked pre-reconciliation content, so fall back to
            # it instead of deleting the line outright.
            items = pre_prune_items
        elif min_items_per_line > 0 and (
            len(items) < min_items_per_line or sum(item in own_items for item in items) < min_items_per_line
        ):
            # Same floor, raised from "not empty" to a real minimum, and only
            # in strong-aggressive (the caller passes 0 everywhere else, so
            # normal and --aggressive keep the strict prune).
            #
            # Why the strict prune is wrong for THIS mode: a Skills section is
            # a summary of competencies, not an index of the bullets. Real
            # resumes list an owned skill whether or not a bullet happens to
            # bold it, and requiring bullet backing produced lines reading
            # "Tools: Git" — measured 2026-08-28 across two slices, build 006
            # (Power Platform Developer Intern) rendered Frameworks, Tools and
            # Platforms at one item each from a profile owning 14, 9 and 5.
            # Every item refilled here is the candidate's own, already
            # relevance-ranked by _rewrite_skills_for_jd, so this adds no
            # claim the profile did not already make.
            #
            # The prune still decides ORDER: backed and JD-relevant items were
            # filtered into `items` first and keep the lead position, which is
            # what a skimming recruiter and an ATS both read first. The cap
            # still decides the ceiling. This only stops the floor falling to
            # one.
            #
            # Counted in the line's OWN items: added listing terms meeting the
            # quota replaced "Design Tools: Fusion360, Multisim, Vivado" with
            # "biology, physics, chemistry" (2026-09-15).
            for candidate in own_items:
                if sum(item in own_items for item in items) >= min_items_per_line:
                    break
                if candidate not in items:
                    items.append(candidate)
            for candidate in pre_prune_items:
                if len(items) >= min_items_per_line:
                    break
                if candidate not in items:
                    items.append(candidate)
        if not items:
            continue  # pre-reconciliation content was itself empty — nothing to show

        out_lines.append(f"{label_full} {', '.join(items)}" + (" \\\\" if has_break else ""))

    if missing:
        remaining = [t for terms in missing.values() for t in terms]
        in_skills_fb = False
        candidates: list[int] = []
        for i, ln in enumerate(out_lines):
            if ln.strip().startswith("\\section*"):
                in_skills_fb = "skills" in ln.lower()
            if in_skills_fb and ln.rstrip().endswith("\\\\") and "\\textbf{" in ln:
                candidates.append(i)
        # Leftovers go to a generic line, or to the only line there is -- never
        # to one of several specialist lines ("Design Tools" took "biology").
        generic = [i for i in candidates if _is_generic_skill_line(out_lines[i])]
        target = generic or (candidates if len(candidates) == 1 else [])
        if target:
            s = out_lines[target[-1]].rstrip()
            out_lines[target[-1]] = s[:-2].rstrip() + ", " + ", ".join(remaining) + " \\\\"

    return "\n".join(out_lines)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Cross-bullet consistency guards
# ---------------------------------------------------------------------------
# validate_tailored_bullet sees one bullet at a time, so two failure modes pass
# it bullet-by-bullet while the rendered page reads wrong: (a) the model
# relocates a metric into one sibling bullet while another still states it —
# the same number printed twice in one entry; (b) the model leans on the same
# listing phrase ("functional specifications") or long word ("documenting")
# across many bullets, which reads as stuffing. Both observed in live builds.

# Ignore single-digit numbers ("3D", "2 weeks"): too noisy to police.
DUP_METRIC_MIN_DIGITS = 2
NEAR_DUPLICATE_JACCARD = 0.75
# Whole-bullet Jaccard similarity misses "same setup, different payoff" pairs
# (e.g. two bullets both opening "Integrated frontend features with Python
# ... backend services and ... RESTful APIs" but ending on unrelated clauses,
# or "Built production-ready web applications/interfaces using React and
# TypeScript" restating the same fact twice) — a human notices the shared
# opening immediately even though the full-sentence overlap stays well under
# NEAR_DUPLICATE_JACCARD (observed live, repeatedly, well under even the
# pre-loosening 0.6 threshold). Catch it directly by comparing just the
# opening span as a bag of words (order-independent, so word-order drift
# doesn't dodge it) rather than requiring an exact sequential prefix match.
# 0.5 = 4 shared of 6+6 opening words: calibrated against five live cases
# ("Built adaptive/reinforcement algorithms using TensorFlow ..." pairs sit
# at exactly 0.5; verb+object+tool collisions are what a reader notices),
# while genuinely different bullets that merely share topic words measure
# ~0.2 on their openings. Kept at 0.5 when the other guards were loosened
# (2026-10-01): of the 51 bullets it reverts over 560 replayed builds that 0.6
# would keep, nearly all restated an untailored sibling on the same page
# ("Deployed and tested ... Docker", "Implemented a raycasting system" twice).
OPENING_SPAN_WORDS = 6
OPENING_OVERLAP_JACCARD = 0.5
# A phrase (2-3 words) absent from a bullet's canonical text may appear in at
# most this many bullets; later occurrences revert to canonical. Each cap was
# raised by one on 2026-10-01: a listing's key term in four of 15 bullets is
# targeting, and every revert costs a whole rewrite, not just the repeat.
MAX_NONCANONICAL_PHRASE_BULLETS = 4
# Same idea for one long content word, stem-matched so inflections count
# together ("documenting" / "documentation").
MAX_NONCANONICAL_STEM_BULLETS = 5
# How many bullets may bold the SAME term. The two thresholds above cannot see
# tool names: `_MIN_STEM_WORD_LENGTH` is 10, and the tokens the prompt demands
# are short -- LeLamp is 6 characters, TestPrep 8, NSW and DNA 3. Measured over
# 32 strong-aggressive builds before this existed, the single most-repeated
# bolded term occupied 39.8% of bullets on average, >=50% in a quarter of
# builds and EVERY bullet in 6% ("lelamp" 13/14, "eit" 14/14). 4 was the
# stem cap's value at the time, and pricing each candidate over those builds put
# the median cost at 7.1% of bullets reverted -- the pathological pages pay,
# the healthy ones barely notice.
MAX_BOLD_TERM_BULLETS = 4
_STEM_LENGTH = 8
_MIN_STEM_WORD_LENGTH = 10
_MIN_PHRASE_WORD_LENGTH = 4


def _bullet_plain_words(text: str) -> list[str]:
    without_commands = LATEX_COMMAND_PATTERN.sub(" ", text)
    return [w for w in re.split(r"[^a-z0-9+#.-]+", without_commands.lower()) if w]


def _significant_numbers(text: str) -> set[str]:
    # "5,000" is one figure; split on the comma, every thousands amount shared
    # "000". Digits inside a name ("MAX30102", "STM32") are not figures.
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"[A-Za-z]+\d[\w-]*", " ", text)
    return {
        number
        for number in NUMBER_PATTERN.findall(text)
        if len(number.replace(".", "")) >= DUP_METRIC_MIN_DIGITS
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# Opening-verb synonym groups for the diversification pass. Every alternative
# is the same tense, register and claim strength as its siblings: the swap is
# pure style, so it must never change what the bullet asserts. Ownership verbs
# (Led/Owned/Managed…) are deliberately absent in BOTH directions — they are
# grounding-gated by OWNERSHIP_VERB_SWAPS and a style pass must not smuggle one
# in, nor rewrite one that the grounding check already approved.
OPENING_VERB_SYNONYMS: tuple[tuple[str, ...], ...] = (
    # The build family needs the most alternatives: six of the profile's 33
    # canonical bullets open with "Built", and a 15-bullet page exhausted a
    # six-word group by bullet nine (measured), falling back to a repeat.
    (
        "Built", "Developed", "Created", "Engineered", "Implemented",
        "Constructed", "Programmed", "Prototyped", "Authored", "Assembled",
    ),
    ("Deployed", "Shipped", "Released", "Rolled out", "Launched", "Published"),
    ("Integrated", "Connected", "Wired", "Linked", "Bridged"),
    ("Designed", "Architected", "Modelled", "Drafted", "Specified", "Mapped"),
    ("Automated", "Scripted", "Streamlined"),
    ("Tested", "Validated", "Verified", "Debugged"),
    ("Maintained", "Documented", "Sustained"),
    ("Analyzed", "Assessed", "Evaluated", "Investigated"),
    ("Optimized", "Tuned", "Refined", "Improved"),
    ("Tracked", "Monitored", "Logged", "Measured"),
    ("Taught", "Coached", "Mentored", "Trained"),
    ("Communicated", "Presented", "Explained", "Briefed"),
    ("Performed", "Conducted", "Ran", "Carried out"),
)
_OPENING_VERB_GROUP: dict[str, tuple[str, ...]] = {
    word.lower(): group for group in OPENING_VERB_SYNONYMS for word in group
}
# Matches the bullet's first word, seeing through a bolded opener.
_LEAD_VERB_PATTERN = re.compile(r"^(?:\\(?:textbf|textit|emph)\{)?([A-Za-z]+)")


def diversify_opening_verbs(
    ordered_keys: list[tuple[str, int]],
    resolved: dict[tuple[str, int], str],
) -> list[str]:
    """Swap repeated opening verbs for unused synonyms, in document order.

    Six of the profile's 33 canonical bullets open with "Built", so a rendered
    page reliably repeated an opener 25-36% of the time — which reads
    machine-generated however good each line is. Prompt instructions did not
    move this (measured: no change across seven builds), and the existing
    cross-bullet guard's remedy is revert-to-canonical, which cannot help when
    the canonical text is itself the source of the repetition.

    Only the leading verb token changes: no tool, number, or claim is touched,
    so nothing the validator established can be undone here. Returns a list of
    human-readable notes for the render report.
    """
    notes: list[str] = []
    used: set[str] = set()
    for key in ordered_keys:
        text = resolved.get(key, "")
        match = _LEAD_VERB_PATTERN.match(text)
        if not match:
            continue
        verb = match.group(1)
        low = verb.lower()
        if low not in used:
            used.add(low)
            continue
        group = _OPENING_VERB_GROUP.get(low)
        if not group:
            continue  # unknown verb (or an ownership verb): leave it alone
        replacement = next(
            (word for word in group if word.lower() not in used), None
        )
        if replacement is None:
            continue  # every synonym already spent; a repeat beats a wrong word
        used.add(replacement.lower())
        resolved[key] = (
            text[: match.start(1)] + replacement + text[match.end(1) :]
        )
        notes.append(f"{key[0]}[{key[1]}]: opening verb {verb} -> {replacement}")
    return notes


def _visible_chars(text: str) -> int:
    return len(" ".join(_LATEX_MARKUP_PATTERN.sub("", text).split()))


def _rewrite_too_thin(text: str, canonical: str) -> bool:
    """Whether `text` carries under MIN_REWRITE_CANONICAL_SHARE of `canonical`."""
    return _visible_chars(text) < MIN_REWRITE_CANONICAL_SHARE * _visible_chars(canonical)


def _dropped_content_moved(key, ordered_keys, canonicals, resolved, tailored) -> bool:
    """Whether sibling rewrites took on most of what `key`'s rewrite dropped.

    Only words a sibling gained count, not words its own canonical already
    had, so two bullets that share a theme do not read as a move.
    """
    dropped = _content_words(canonicals[key]) - _content_words(resolved[key])
    if not dropped:
        return False
    gained: set[str] = set()
    for other in ordered_keys:
        if other != key and other[0] == key[0] and tailored.get(other):
            gained |= _content_words(resolved[other]) - _content_words(canonicals[other])
    return len(dropped & gained) >= 0.5 * len(dropped)


def restore_thinned_rewrites(
    ordered_keys: list[tuple[str, int]],
    canonicals: dict[tuple[str, int], str],
    resolved: dict[tuple[str, int], str],
    tailored: dict[tuple[str, int], bool],
) -> list[str]:
    """Render canonical text for rewrites that lost most of their substance.

    One check at the point text is resolved, so it holds whichever pass did
    the thinning — a validator strip, an audit trim before render, or a model
    that wrote a stub — rather than one floor per cutter, each of which only
    knows its own cut. Revert-only, like enforce_cross_bullet_consistency.

    Text the model moved rather than lost is left alone: when a sibling
    rewrite in the same entry carries most of what this one dropped, the
    original would print that content twice (2fab1d2a: the LLM-fallback
    clause moved up into bullet 0, and restoring bullet 3 repeated it).
    """
    reasons: list[str] = []
    for key in ordered_keys:
        if not tailored.get(key) or not _rewrite_too_thin(resolved[key], canonicals[key]):
            continue
        if _dropped_content_moved(key, ordered_keys, canonicals, resolved, tailored):
            continue
        share = _visible_chars(resolved[key]) / max(_visible_chars(canonicals[key]), 1)
        resolved[key] = canonicals[key]
        tailored[key] = False
        reasons.append(f"{key[0]}[{key[1]}]: rewrite kept {share:.0%} of the original's text")
    return reasons


def _content_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z][a-z0-9+#]{3,}", _LATEX_MARKUP_PATTERN.sub("", text).lower()))


# A closing purpose clause: ", demonstrating ..." / " to support ...". Only
# verbs that announce padding; result verbs ("reducing", "logging") lead the
# clauses that carry a bullet's outcome and are never candidates.
_ECHO_TAIL = re.compile(
    r"(?:,\s+(?:and\s+)?(?:demonstrating|showcasing|highlighting|reflecting|ensuring|supporting"
    r"|enabling|bringing|aligning|contributing|driving|fostering|empowering|delivering"
    r"|reinforcing|strengthening|underscoring|emphasizing|following|adhering|meeting"
    r"|providing|helping|serving)"
    r"|,?\s+to\s+(?:ensure|support|enable|meet|deliver|drive|align|help|provide|foster"
    r"|showcase|demonstrate|strengthen|reinforce|bring|serve))\b(?P<rest>[^,;:]*)$",
    re.I,
)


# "supporting eight student programs" is a fact, not padding.
_TAIL_FIGURE = re.compile(
    r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty"
    r"|dozens?|hundreds?|thousands?|millions?)\b",
    re.I,
)


def strip_jd_echo_tail(text: str, jd_words: set[str], grounding_words: set[str]) -> str:
    """Cut a closing purpose clause that the listing wrote, not the entry.

    The writer pads a finished bullet with the posting's own phrasing
    ("..., demonstrating strong communication and organization skills",
    "... to support vendor qualification reviews"): words the employer used,
    attached to work that never involved them. Each costs a line of page
    capacity, and page fit then sheds whole bullets to make room (Ross
    Video C++, 2026-10-07).

    Narrow on purpose. A word-list strip of these tails was removed after it
    cut 2,073 bullets mid-thought (2026-10-01), so this fires only when most
    of the clause's words (past its verb) appear in the listing and NOT in
    the entry's own facts, never on a clause carrying a figure, and never
    when what is left would be a stub. restore_thinned_rewrites still backs
    any cut that leaves a rewrite thinner than its original.
    """
    body = text.rstrip()
    end = "." if body.endswith(".") else ""
    core = body.rstrip(". ")
    match = _ECHO_TAIL.search(core)
    if not match or _TAIL_FIGURE.search(match.group(0)):
        return text
    words = _content_words(match.group("rest"))
    if len(words) < 2:
        return text
    if len((words & jd_words) - grounding_words) < 0.5 * len(words):
        return text
    head = core[: match.start()].rstrip(" ,;")
    if len(_content_words(head)) < 4:
        return text
    return head + end


def drop_swapped_canonical_duplicates(
    ordered_keys: list[tuple[str, int]],
    canonicals: dict[tuple[str, int], str],
    resolved: dict[tuple[str, int], str],
    tailored: dict[tuple[str, int], bool],
    kept_indices: dict[str, list[int]],
) -> list[str]:
    """Drop a canonical fallback whose content a tailored sibling already carries.

    Swapped rewrites + one rejection rendered both versions of a bullet
    (ephlex, 2026-09-14). Fires only when the rewrite is closer to THIS slot's
    canonical than its own.

    Two ways out, because the obvious one runs into MIN_ENTRY_DEPTH. Dropping
    the fallback is right whenever the entry can spare the line. Below that it
    cannot: this pass runs after the budget trim loop, so a line it takes is
    never put back, and the entry renders as a job header with one line under
    it — the single-bullet complaint, arriving by a different road.

    Keeping the duplicate instead was the first answer and it was wrong. Three
    readers given the rendered pages picked out exactly the two entries where
    that happened (ephlex pcb-synth, both builds) as among the worst defects on
    the page, and ranked a visibly padded pair BELOW a short entry: a duplicate
    costs the reader's belief in every other bullet, where a short entry only
    costs layout.

    So at the floor the rewrite is reverted rather than the fallback dropped.
    It is the swap itself that is the defect — the model wrote this slot's
    content into its neighbour — and reverting undoes the swap at its source,
    leaving two distinct canonical bullets. It costs one bullet's tailoring,
    which is the cheapest of the three prices: no stub, no duplicate, no entry
    dropped off the page.
    """
    reasons: list[str] = []
    by_entry: dict[str, list[tuple[str, int]]] = {}
    for key in ordered_keys:
        by_entry.setdefault(key[0], []).append(key)
    for entry_id, keys in by_entry.items():
        for key in keys:
            if tailored.get(key):
                continue
            fallback_words = _content_words(canonicals[key])
            for other in keys:
                if other == key or not tailored.get(other):
                    continue
                rewrite_words = _content_words(resolved[other])
                to_this = _jaccard(rewrite_words, fallback_words)
                to_own = _jaccard(rewrite_words, _content_words(canonicals[other]))
                if to_this < 0.3 or to_this <= to_own:
                    continue
                if len(kept_indices.get(entry_id, [])) > MIN_ENTRY_DEPTH:
                    kept_indices[entry_id].remove(key[1])
                    reasons.append(
                        f"{entry_id}[{key[1]}]: dropped, its content is carried by rewritten bullet {other[1]}"
                    )
                else:
                    resolved[other] = canonicals[other]
                    tailored[other] = False
                    reasons.append(
                        f"{entry_id}[{other[1]}]: reverted, its rewrite carried bullet {key[1]}'s content"
                    )
                break
    return reasons


_OUTCOME_TAIL = re.compile(
    r",\s+(?:\w+ly\s+)?[a-z]+ing\b[^,]{0,90}?\bby (?:over |up to )?(\d+(?:\.\d+)?)\s*\\?%[^,]{0,40}?(\.?)\s*$"
)
_SCENE_OPENER = re.compile(r"(?:For|As part of|Within|During)\s+(?:the|a|an|our|this)\b[^,]{0,60},\s+(?=[a-z])")
MAX_OUTCOME_TAIL_SHARE = 1 / 3


def trim_formulaic_outcome_tails(
    ordered_keys: list[tuple[str, int]],
    resolved: dict[tuple[str, int], str],
    tailored: dict[tuple[str, int], bool],
    grounding: dict[str, str],
    max_share: float = MAX_OUTCOME_TAIL_SHARE,
    canonicals: dict[tuple[str, int], str] | None = None,
) -> list[str]:
    """Cut surplus ", reducing X by N%." endings and "For the X, ..." openers.

    One page ended 7 of 11 bullets that way, another opened 11 of 12 with
    "For the robotics team," (2026-09-15). Past `max_share` of the page, later
    bullets lose the clause; tails with grounded figures always stay. A cut
    that would leave the bullet under MIN_REWRITE_CANONICAL_SHARE of its
    canonical (given `canonicals`) renders the canonical instead: this runs
    after restore_thinned_rewrites, so it holds that floor itself.
    """
    allowed = int(len(ordered_keys) * max_share)
    reasons: list[str] = []
    openers = [key for key in ordered_keys if tailored.get(key) and _SCENE_OPENER.match(resolved[key])]
    for key in openers[allowed:]:
        opener = _SCENE_OPENER.match(resolved[key])
        if opener is None:
            continue
        rest = resolved[key][opener.end():].lstrip()
        resolved[key] = rest[:1].upper() + rest[1:]
        reasons.append(f"{key[0]}[{key[1]}]: dropped a repeated scene-setting opener")
    hits = [key for key in ordered_keys if tailored.get(key) and _OUTCOME_TAIL.search(resolved[key])]
    for key in hits[allowed:]:
        match = _OUTCOME_TAIL.search(resolved[key])
        if match is None or match.group(1) in NUMBER_PATTERN.findall(grounding.get(key[0], "")):
            continue
        cut = resolved[key][:match.start()].rstrip() + "."
        if canonicals is not None and key in canonicals and _rewrite_too_thin(cut, canonicals[key]):
            resolved[key] = canonicals[key]
            tailored[key] = False
            reasons.append(f"{key[0]}[{key[1]}]: reverted, cutting its invented outcome clause left a stub")
            continue
        resolved[key] = cut
        reasons.append(f"{key[0]}[{key[1]}]: dropped a repeated invented outcome clause")
    return reasons


def enforce_cross_bullet_consistency(
    ordered_keys: list[tuple[str, int]],
    canonicals: dict[tuple[str, int], str],
    resolved: dict[tuple[str, int], str],
    tailored: dict[tuple[str, int], bool],
    *,
    near_duplicate_jaccard: float = NEAR_DUPLICATE_JACCARD,
    opening_overlap_jaccard: float = OPENING_OVERLAP_JACCARD,
    max_phrase_bullets: int = MAX_NONCANONICAL_PHRASE_BULLETS,
    max_stem_bullets: int = MAX_NONCANONICAL_STEM_BULLETS,
    max_bold_bullets: int = MAX_BOLD_TERM_BULLETS,
) -> list[str]:
    """Revert tailored bullets that only read wrong next to their neighbours.

    `ordered_keys` is (entry_id, bullet_index) in final document order.
    Mutates `resolved`/`tailored` (revert-to-canonical only, so every change
    is safe) and returns fallback reasons in the render report's format.
    Duplications already present between canonical bullets are the profile's
    own truth and stay exempt. The four keyword thresholds are the repetition/
    variety guards only (never the metric-duplication check below, which stays
    fixed) — aggressive-mode callers pass loosened values.
    """
    fallback_reasons: list[str] = []

    def _revert(key: tuple[str, int], reason: str) -> None:
        resolved[key] = canonicals[key]
        tailored[key] = False
        fallback_reasons.append(f"{key[0]}[{key[1]}]: {reason}")

    changed = True
    while changed:
        changed = False

        # (a) Within an entry: duplicated metric or near-duplicate prose.
        for position, key_a in enumerate(ordered_keys):
            for key_b in ordered_keys[position + 1:]:
                if key_b[0] != key_a[0]:
                    continue
                if not (tailored[key_a] or tailored[key_b]):
                    continue
                victim = key_b if tailored[key_b] else key_a
                duplicated = (
                    _significant_numbers(resolved[key_a]) & _significant_numbers(resolved[key_b])
                ) - (
                    _significant_numbers(canonicals[key_a]) & _significant_numbers(canonicals[key_b])
                )
                if duplicated:
                    _revert(victim, f"metric {sorted(duplicated)[0]} stated twice in the same entry")
                    changed = True
                    continue
                canonical_overlap = _jaccard(
                    set(_bullet_plain_words(canonicals[key_a])),
                    set(_bullet_plain_words(canonicals[key_b])),
                )
                rendered_overlap = _jaccard(
                    set(_bullet_plain_words(resolved[key_a])),
                    set(_bullet_plain_words(resolved[key_b])),
                )
                if rendered_overlap >= near_duplicate_jaccard > canonical_overlap:
                    _revert(victim, "near-duplicate of a sibling bullet")
                    changed = True
                    continue
                opening_overlap = _jaccard(
                    set(_bullet_plain_words(resolved[key_a])[:OPENING_SPAN_WORDS]),
                    set(_bullet_plain_words(resolved[key_b])[:OPENING_SPAN_WORDS]),
                )
                canonical_opening_overlap = _jaccard(
                    set(_bullet_plain_words(canonicals[key_a])[:OPENING_SPAN_WORDS]),
                    set(_bullet_plain_words(canonicals[key_b])[:OPENING_SPAN_WORDS]),
                )
                if (
                    opening_overlap >= opening_overlap_jaccard
                    and opening_overlap > canonical_opening_overlap
                ):
                    _revert(victim, "shares its opening clause with a sibling bullet")
                    changed = True

        # (b) Across entries: the same non-canonical phrase or long word leaned
        # on in too many bullets.
        phrase_owners: dict[str, list[tuple[str, int]]] = {}
        stem_owners: dict[str, list[tuple[str, int]]] = {}
        for key in ordered_keys:
            if not tailored[key]:
                continue
            words = _bullet_plain_words(resolved[key])
            canonical_words = _bullet_plain_words(canonicals[key])
            canonical_text = " ".join(canonical_words)
            seen_phrases: set[str] = set()
            for size in (2, 3):
                for start in range(len(words) - size + 1):
                    gram_words = words[start:start + size]
                    if any(len(w) < _MIN_PHRASE_WORD_LENGTH or w[0].isdigit() for w in gram_words):
                        continue
                    gram = " ".join(gram_words)
                    if gram in seen_phrases or gram in canonical_text:
                        continue
                    seen_phrases.add(gram)
                    phrase_owners.setdefault(gram, []).append(key)
            canonical_stems = {
                w[:_STEM_LENGTH] for w in canonical_words if len(w) >= _STEM_LENGTH
            }
            seen_stems: set[str] = set()
            for word in words:
                if len(word) < _MIN_STEM_WORD_LENGTH:
                    continue
                stem = word[:_STEM_LENGTH]
                if stem in seen_stems or stem in canonical_stems:
                    continue
                seen_stems.add(stem)
                stem_owners.setdefault(stem, []).append(key)
        for gram, owners in phrase_owners.items():
            for key in owners[max_phrase_bullets:]:
                if tailored[key]:
                    _revert(key, f"phrase '{gram}' repeated across {len(owners)} bullets")
                    changed = True
        for stem, owners in stem_owners.items():
            for key in owners[max_stem_bullets:]:
                if tailored[key]:
                    _revert(key, f"word '{stem}...' repeated across {len(owners)} bullets")
                    changed = True

        # (c) Across entries: the same BOLDED term leaned on in too many
        # bullets. Neither check above reaches these. The phrase check needs
        # two adjacent words of 4+ characters, and a bare tool name is one
        # word; the stem check needs a word of 10+, and tool names are short.
        # So the tokens the prompt most insists on are precisely the ones
        # nothing was counting -- a page named the employer's own product in
        # 13 of 14 bullets, across three employers and two personal projects.
        # Even a REAL tool used everywhere reads as one template with a word
        # substituted in, which both modes are required to avoid.
        bold_owners: dict[str, list[tuple[str, int]]] = {}
        for key in ordered_keys:
            if not tailored[key]:
                continue
            for term in sorted(
                {
                    b.strip().lower()
                    for b in re.findall(r"\\textbf\{([^}]+)\}", resolved[key])
                }
            ):
                bold_owners.setdefault(term, []).append(key)
        for term, owners in bold_owners.items():
            for key in owners[max_bold_bullets:]:
                if not tailored[key]:
                    continue
                # UNBOLD the surplus occurrence; do not revert the bullet.
                #
                # Reverting was the first implementation and it cost far more
                # than the defect it fixed. Measured on 77 paired listings in
                # strong mode, this cap fired on 'agile' 10 times and 'python'
                # 8 times, and the arm's `tailored_pct` came in at 80.5 against
                # HEAD's 93.6 -- with "no JD keywords bolded" nearly tripling,
                # because a reverted bullet takes every OTHER keyword in it
                # back to canonical too.
                #
                # The defect is a term shouted down the page, and the fix for
                # that is to stop shouting it, not to delete the sentence. The
                # bullet keeps its tailored text and its other bolded terms;
                # only this term's emphasis goes.
                stripped = _unbold_term(resolved[key], term)
                if stripped == resolved[key]:
                    continue
                # Deliberately NOT recorded in `fallback_reasons`: the caller
                # counts those as canonical fallbacks, and this bullet did not
                # fall back to anything. Logging it there would inflate the
                # rule-4 veto metric with an event that improved the page.
                resolved[key] = stripped
                changed = True

    return fallback_reasons


def _unbold_term(bullet: str, term: str) -> str:
    r"""Drop `\textbf{}` from one term in a bullet, leaving the text intact.

    The cross-bullet bold cap needs to remove a term's EMPHASIS, not the
    sentence carrying it. Matching is on the same normalisation the cap counts
    with -- stripped and lowercased -- so "\textbf{Agile}" and "\textbf{ agile}"
    are the same term, and the rendered word keeps its original casing.

    Only `\textbf` groups are touched, and only ones whose whole content is this
    term: a bullet reading "\textbf{Agile ceremonies}" is left alone, because
    unbolding it would silently change what the cap was counting.
    """
    pattern = re.compile(r"\\textbf\{([^}]+)\}")

    def replace(match: re.Match[str]) -> str:
        inner = match.group(1)
        return inner if inner.strip().lower() == term else match.group(0)

    return pattern.sub(replace, bullet)


_MONTH_INDEX = {
    month: number
    for number, month in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun",
         "jul", "aug", "sep", "oct", "nov", "dec"),
        start=1,
    )
}
# A role that has not ended sorts ahead of every finished one.
_ENTRY_ONGOING = (9999, 12)
_ENTRY_DATE = re.compile(
    r"(?P<ongoing>present|current|ongoing)"
    r"|(?:(?P<month>[A-Za-z]{3,9})\.?\s+)?(?P<year>(?:19|20)\d{2})",
    re.IGNORECASE,
)
# Stripped before scanning: a repository URL is the one place in a header where
# a bare four-digit number regularly appears without being a date, and Projects
# headers are full of them.
_ENTRY_DATE_NOISE = re.compile(r"\\href\{[^}]*\}|https?://\S+|\\textit\{[^}]*\}")


def _entry_date_span(header: str) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """(end, start) as (year, month), or None when the header carries no date.

    Read from the region after the last `\\hfill`, which is where templates put
    the date; scanning the whole header would let a company name containing a
    year outrank the real one. None is the important return: it means "this
    section has no chronology", which is how Projects keep relevance ordering
    without naming any section explicitly.
    """
    region = header.rsplit("\\hfill", 1)[-1] if "\\hfill" in header else header
    region = _ENTRY_DATE_NOISE.sub(" ", region)
    found: list[tuple[int, int]] = []
    for match in _ENTRY_DATE.finditer(region):
        if match.group("ongoing"):
            found.append(_ENTRY_ONGOING)
            continue
        month = (match.group("month") or "").lower()[:3]
        # Default to mid-year so a bare "2024" sorts between January and
        # December of that year rather than ahead of both.
        found.append((int(match.group("year")), _MONTH_INDEX.get(month, 6)))
    if not found:
        return None
    return max(found), min(found)


def _rank_index(entry_id: str, ranking: list[str], template_order: list[str]) -> tuple[int, int]:
    try:
        return (0, ranking.index(entry_id))
    except ValueError:
        return (1, template_order.index(entry_id))


def _complete_ranking(catalog: TemplateCatalog, selection: StructuredSelection) -> list[str]:
    """The model's ranking, with every entry it left out appended after it.

    The prompt asks for every entry_id, but over 30 days (2026-09-01 to 10-01)
    452 of one profile's 479 rankings left at least one out. `_rank_index` sent
    those to template order, so when the page needed one of them, whichever the
    template listed first won the slot whatever the listing was about.

    The leftovers are ordered by what the model itself did with them, never by
    matching listing text: entries it wrote tailored bullets for first (so a
    page that has to reach past the ranking still renders rewritten text — all
    22 leftovers that reached a page in that window rendered canonical bullets),
    then entries it left alone, then entries it explicitly excluded. Template
    order only breaks ties, so a selection with no model output at all (the
    deterministic fallback) renders exactly as before.
    """
    ranked = list(dict.fromkeys(selection.ranking))
    seen = set(ranked)
    missing = [entry for entry in catalog.entries if entry.entry_id not in seen]
    if not missing:
        return ranked
    excluded = set(selection.exclusions)
    template_order = [entry.entry_id for entry in catalog.entries]

    def tier(entry: TemplateEntry) -> tuple[int, int]:
        rewritten = any(text.strip() for text in selection.bullets.get(entry.entry_id, ()))
        if entry.entry_id in excluded:
            rank = 2
        else:
            rank = 0 if rewritten else 1
        return rank, template_order.index(entry.entry_id)

    return ranked + [entry.entry_id for entry in sorted(missing, key=tier)]


_LINE_COMMENT_PATTERN = re.compile(r"(?<!\\)%[^\n]*")


def _strip_line_comments(text: str) -> str:
    """Drop LaTeX line comments, leaving escaped \\% alone."""
    return _LINE_COMMENT_PATTERN.sub("", text)


def lint_render_fidelity(
    catalog: TemplateCatalog,
    document: str,
    included: list[TemplateEntry],
    flexible_headers: dict[str, str] | None = None,
) -> list[str]:
    """Verify the rendered document follows the template's structure exactly.

    The renderer builds from verbatim template parts, so any finding here is a
    bug, not a style issue. Checked: preamble and name/contact block byte-for-
    byte, every included entry's header verbatim (or byte-for-byte equal to
    its validated header_tech substitution), balanced list environments, and
    exactly one document environment.
    """
    findings: list[str] = []
    if catalog.preamble not in document:
        findings.append("preamble does not match template verbatim")
    if catalog.header_block and catalog.header_block not in document:
        findings.append("name/contact block does not match template verbatim")
    for entry in included:
        expected = (flexible_headers or {}).get(entry.entry_id, entry.header)
        if expected not in document:
            findings.append(f"header altered for entry {entry.entry_id}")
    if document.count("\\begin{document}") != 1 or document.count("\\end{document}") != 1:
        findings.append("document environment not exactly one begin/end pair")
    for begin_marker, end_marker in {
        (e.list_begin, e.list_end) for e in included
    }:
        if document.count(begin_marker) != document.count(end_marker):
            findings.append(f"unbalanced list markers {begin_marker!r}")
    uncommented = _strip_line_comments(document)
    if "\\begin{comment}" in uncommented or "\\end{comment}" in uncommented:
        findings.append("comment environment leaked into output")
    return findings


# Course names and other prose-shaped Skills items ("Object Oriented Eng
# Analysis and Design") never match the tool vocabulary, and entry adjacency
# cannot see them because they do not appear in bullet text. Measuring the
# word overlap that actually exists (2026-08-24, over the real sample
# listings) showed why naive overlap ranking is a trap: EVERY hit was a
# generic word — "design" on a Shopify backend posting, "systems" on an AMD
# posting, "analysis" on an ML posting. Ranking on those would have promoted
# "Microprocessor Systems" onto a backend web listing purely because the JD
# said "systems". So a shared word only counts when it is not generic, reusing
# _GENERIC_BOLD_WORDS — the list already curated from live trials for exactly
# this "looks technical, is ordinary English" problem.
_COURSE_STOPWORDS = frozenset({
    "and", "the", "for", "with", "eng", "engineering", "introduction",
    "intro", "advanced", "principles", "fundamentals", "topics", "course",
    "courses", "study", "studies",
    # "Computer Science degree" is boilerplate in essentially every software
    # posting, so "computer" carries no signal about WHICH posting this is.
    # Measured 2026-08-24: it was the only word hitting on all four sample
    # listings, which floated Computer Networks and Computer Organization to
    # the front of every software render regardless of subject.
    "computer",
})


def _item_match_parts(item_lowered: str) -> list[str]:
    """The fragments of a Skills item that may stand in for the whole item.

    Splitting exists for tool spellings: the resume line says
    "JavaScript/Node.js" and the posting says "Node.js". Only "/" and ","
    split, because only they mean "the same skill, written another way".
    " and " does NOT split: it is prose conjunction, and treating it as a
    spelling variant is what let "Signals and Systems" match on the fragment
    "signals" and "Object Oriented Eng Analysis and Design" match on
    "design". Those fragments hit ordinary words in postings and in the
    candidate's own bullets, which promoted whole courses to the tool tiers —
    found live 2026-08-24, once the real TMU course list was loaded: the ML
    entry says "signals" in a bullet, so a Signals and Systems course joined
    that entry's tool adjacency set and led the Cohere render.

    A surviving fragment is additionally dropped when it is a generic word or
    a course stopword, so a comma- or slash-separated prose fragment cannot
    sneak back in. Returns [] when nothing survives, which correctly means
    "this item cannot be matched by fragment".

    Prose items are not stranded by this: they still rank through
    _prose_item_matches_jd, which scores distinctive WORDS and is guarded
    against exactly the generic vocabulary this splitter refuses to trust.
    """
    parts = [p.strip() for p in re.split(r"[/,]", item_lowered) if p.strip()]
    if len(parts) < 2:
        return [item_lowered] if item_lowered.strip() else []
    return [
        part
        for part in parts
        if part not in _GENERIC_BOLD_WORDS and part not in _COURSE_STOPWORDS
    ]


# Words that are domain signal in one phrase and marketing filler in another,
# mapped to the phrases that make them count. A flat entry in
# _GENERIC_BOLD_WORDS cannot express this: banning "digital" outright stops
# "Digital Systems" promoting on an electronics posting that says "debug
# digital logic", which is exactly the promotion that ranking exists for.
# Added 2026-08-28 after an aggressive-mode slice put "Digital Systems" and
# "Digital Systems Engineering" — VLSI coursework — at the FRONT of the
# courses line on a full-stack AI posting (prose use of the word) and an
# e-commerce web posting ("digital marketing").
_CONTEXT_DEPENDENT_JD_WORDS = {
    "digital": (
        "digital logic", "digital design", "digital circuit", "digital circuits",
        "digital system", "digital systems", "digital electronics",
        "digital signal", "digital hardware",
    ),
}


def _word_counts_as_subject(word: str, jd_lower: str) -> bool:
    """Does this word carry subject signal FOR THIS POSTING?

    Shared by the two tiers that rank on words, so they cannot disagree about
    what counts as subject matter -- they already did. The prose tier learned
    that "digital" only counts next to digital logic/circuits/electronics; the
    word-overlap tier kept promoting "Digital Systems" anyway, because it
    compares against the model's KEYWORDS and never consulted the rule.
    Measured 2026-08-28 across two aggressive slices: the keywords "Digital
    Forensics" (financial crimes), "digital PR" and "digital customer
    experience" (two marketing postings) each dragged semiconductor coursework
    to the front of the courses line.
    """
    if word in _COURSE_STOPWORDS or word in _GENERIC_BOLD_WORDS:
        return False
    phrases = _CONTEXT_DEPENDENT_JD_WORDS.get(word)
    return any(phrase in jd_lower for phrase in phrases) if phrases else True


def _prose_item_matches_jd(item_lowered: str, jd_lower: str) -> bool:
    """A multi-word, non-tool item shares a DISTINCTIVE word with the listing.

    Scoped to prose-shaped items on purpose: a known tool already matches by
    name at the top rank, and letting it match by word would promote "Power
    BI" on any listing that says "power".
    """
    if not jd_lower or item_lowered in _KNOWN_TECH_TERMS:
        return False
    words = [w for w in re.findall(r"[a-z][a-z0-9+#.]*", item_lowered) if len(w) >= 4]
    if len(words) < 2:
        return False
    return any(
        _whole_token_search(jd_lower, word) is not None
        and _word_counts_as_subject(word, jd_lower)
        for word in words
    )


def _collect_skills_items(tail: str) -> list[str]:
    """Every comma-separated item on the Skills section's labelled lines."""
    items: list[str] = []
    in_skills = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
            continue
        if not in_skills:
            continue
        core = line.rstrip()
        core = core[:-2].rstrip() if core.endswith("\\\\") else core
        match = re.match(r"^\\textbf\{[^}]*\}\s*(.+)$", core)
        if match:
            items.extend(_split_skill_items(match.group(1)))
    return items


# Category assignment for an owned skill_anchor that has no line of its own
# in the template (see _augment_skills_with_owned_anchors). Conservative by
# design: an anchor not covered here always falls back to "tools" rather
# than inventing a new Skills heading -- the template's four labelled lines
# (Languages / Frameworks-Libraries / Tools / Platforms) are fixed LaTeX,
# not something this pass may add to.
_OWNED_ANCHOR_CATEGORY_TERMS = {
    "tools": {"altium", "kicad", "pcb", "oscilloscope", "oscilloscopes",
              "logic analyzer", "logic analyzers", "power distribution",
              "multimeter", "soldering"},
    "platforms": {"stm32", "arduino", "raspberry pi", "fpga", "arm cortex"},
    "languages": {"vhdl", "verilog", "assembly"},
}


def _augment_skills_with_owned_anchors(
    tail: str,
    skill_anchors: tuple[str, ...],
    skill_anchor_display: dict[str, str],
    jd_text: str,
    keywords: list[str],
    max_per_category: int = 2,
) -> str:
    """Add owned skills the template's Skills lines never listed, when THIS
    listing actually asks for them.

    `catalog.skill_anchors` (parsed from baseinfo's SKILL ANCHORS section) is
    the candidate's full owned toolset; the template's Skills lines are a
    fixed, hand-picked SUBSET of it. A tool that only shows up in a later
    "From <project>:" line of that section (e.g. Altium/KiCad/STM32 from a
    hardware project) is real and owned, but was never a candidate for the
    reorder/filter pass above because that pass only ever touches items
    already sitting in a line. Without this, a hardware-focused posting can
    never surface Altium/KiCad no matter how the rest of Skills is tailored,
    because those tokens are not in the union of things being reordered.

    This only ever adds items from `skill_anchors` -- the candidate's own
    declared list -- so the no-fabrication guarantee is unchanged. Nothing is
    added unless the JD actually asks for it (lexical whole-token match
    against `jd_text`/`keywords`, OR-ed with semantic similarity via
    _semantic_skill_scores when the engine is available) -- otherwise every
    build would grow Skills by the candidate's entire anchor list regardless
    of relevance, which is not tailoring. Capped at `max_per_category` per
    line so a broad JD can't flood a line before the reorder/cap pass that
    runs after this one gets a chance to size it; that later pass is what
    actually enforces the profile's configured cap (max_skill_items_per_line
    / skills_generosity), so this function does not duplicate that trim --
    it only decides what NEW candidates are worth adding to the pool.
    Coursework is untouched: this only ever targets the four skill labels.
    """
    if not skill_anchors or (not jd_text.strip() and not keywords):
        return tail

    existing_items = _collect_skills_items(tail)
    existing_lower = {i.lower() for i in existing_items}

    def _already_present(anchor: str) -> bool:
        if anchor in existing_lower:
            return True
        return any(
            _whole_token_search(item, anchor) is not None for item in existing_lower
        )

    candidates = [a for a in dict.fromkeys(skill_anchors) if len(a) >= 3 and not _already_present(a)]
    if not candidates:
        return tail

    display = [skill_anchor_display.get(a, a) for a in candidates]
    semantic_scores = _semantic_skill_scores(display, jd_text)
    semantic_threshold = (
        _semantic_relevance_threshold(semantic_scores) if semantic_scores else _SKILLS_SEMANTIC_FLOOR
    )
    jd_lower = jd_text.lower()
    keyword_lower = {k.lower().strip() for k in keywords if k.strip()}

    def _relevance(anchor: str, shown: str) -> float | None:
        """None = not relevant at all; otherwise a score used only to order
        candidates within a category when more are relevant than fit the
        cap -- a lexical (exact JD/keyword) match always outranks a
        semantic-only one."""
        if anchor in keyword_lower:
            return 2.0
        if jd_lower and _whole_token_search(jd_lower, anchor) is not None:
            return 2.0
        score = semantic_scores.get(shown) if semantic_scores else None
        if score is not None and score >= semantic_threshold:
            return score
        return None

    category_for: dict[str, str] = {}
    for cat, terms in _OWNED_ANCHOR_CATEGORY_TERMS.items():
        for term in terms:
            category_for[term] = cat

    scored_candidates: dict[str, list[tuple[float, str]]] = {}
    for anchor, shown in zip(candidates, display):
        relevance = _relevance(anchor, shown)
        if relevance is None:
            continue
        cat = category_for.get(anchor, "tools")
        scored_candidates.setdefault(cat, []).append((relevance, shown))

    # Highest-relevance candidates win a slot, not first-in-baseinfo -- a
    # category with more relevant owned anchors than max_per_category (e.g.
    # both Altium and KiCad scoring above threshold) must keep the strongest
    # ones, never an arbitrary earlier entry from an unrelated project.
    buckets: dict[str, list[str]] = {}
    for cat, scored in scored_candidates.items():
        scored.sort(key=lambda pair: -pair[0])
        buckets[cat] = [shown for _, shown in scored[:max_per_category]]

    if not buckets:
        return tail

    _LABEL_FOR_CATEGORY = {
        "languages": "languages",
        "frameworks": "frameworks",
        "tools": "tools",
        "platforms": "platforms",
    }

    out_lines: list[str] = []
    in_skills = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
            out_lines.append(line)
            continue
        stripped = line.rstrip()
        has_break = stripped.endswith("\\\\")
        core = stripped[:-2].rstrip() if has_break else stripped
        label_match = re.match(r"^(\\textbf\{([^}]*)\})\s*(.+)$", core) if in_skills else None
        if label_match and "course" not in label_match.group(2).lower():
            label_text = label_match.group(2).lower().rstrip(":")
            matched_cat = None
            for cat in _LABEL_FOR_CATEGORY:
                if cat in label_text or label_text in cat:
                    matched_cat = cat
                    break
            # "frameworks" is spelled "Frameworks/Libraries" in the template,
            # so plain substring containment (checked above) already covers
            # it; "tools" also needs to catch a combined "Tools/Platforms"
            # label without double-adding to a separate platforms bucket.
            if matched_cat is None and "tool" in label_text:
                matched_cat = "tools"
            if matched_cat is None and "platform" in label_text:
                matched_cat = "platforms"
            added = buckets.pop(matched_cat, None) if matched_cat else None
            if added:
                out_lines.append(f"{label_match.group(1)} {label_match.group(3)}, {', '.join(added)}" + (" \\\\" if has_break else ""))
                continue
        out_lines.append(line)

    # Any bucket that never found a matching line (e.g. a template with no
    # "Platforms" label at all) is dropped rather than inventing a new
    # heading -- conservative by design, see the module comment above.
    return "\n".join(out_lines)


_SKILL_SEPARATORS = re.compile(r"[^0-9a-z+#]+")


def _skill_identity(item: str) -> str:
    """Fold the ways one skill ends up spelled two ways.

    Separators carry no meaning between forms of the same name -- Node.js and
    NodeJS, CI/CD and CI-CD, Multi-Factor and Multi Factor -- so they collapse.
    "+" and "#" are not separators here: they are the entire difference between
    C, C++ and C#. A trailing plural is dropped only where it cannot be an
    acronym's last letter, so APIs folds onto API while AWS, CMS and IPS keep
    their shape.
    """
    stripped = item.strip()
    folded = _SKILL_SEPARATORS.sub("", stripped.lower())
    if (
        folded.endswith("s")
        and len(folded) >= 4
        and not (stripped.isupper() and len(stripped) <= 4)
    ):
        folded = folded[:-1]
    return folded


def _skill_words(item: str) -> frozenset[str]:
    """The item's words, for asking whether one skill contains another.

    Backslashes go first: these items are LaTeX, where "C\\#" is the language
    C# and the backslash is an escape, not a boundary. Splitting on it made
    "C\\#" two words and so made bare "C" look like part of it -- the pass
    deleted C from a Languages line reading "Python, C, C++, C\\#".
    """
    unescaped = item.strip().lower().replace("\\", "")
    return frozenset(w for w in _SKILL_SEPARATORS.split(unescaped) if w)


def _dedupe_skills_items(tail: str) -> str:
    """Print each skill once.

    Three paths write this section and none of them can see the others' output:
    the deterministic reorder, the JD-tool injection, and the model's per-label
    rewrite. The last is the worst of the three because it is asked which items
    are relevant one label at a time -- a model that answers "Linux" for both
    Tools and Platforms gets Linux printed twice, and nothing downstream was
    looking. Measured over the 32 newest strong-aggressive builds: 24 cross-line
    exact repeats, and 88% of builds carrying at least one near-duplicate. Both
    PDF reviews reached it independently, from the recruiter's side ("the
    Tools/Platforms taxonomy is incoherent") and the interviewer's (naming
    TCP / TCP/IP, MFA / Multi-Factor, .NET / NET, API / APIs).

    Within a line, items also collapse when one contains the other -- "TCP,
    TCP/IP", "Adobe Illustrator, Illustrator", "APIs, RESTful APIs". The longer
    one is kept, and it still carries every word the shorter one offered a
    keyword scan, so nothing becomes unfindable.

    Coursework lines are exempt from that containment rule. "Digital Systems"
    and "Digital Systems Engineering" are two classes the candidate actually
    sat, and nesting is how course catalogues are written, not a redundancy --
    collapsing them would delete a real course from an ECE transcript. It is
    the same standing the model is already refused over these lines in
    apply_llm_skills_rewrite. Exact repeats are still removed there.

    A line whose every item folded away is removed outright, label and all. The
    first draft kept one item back so no label was left dangling, and that is
    exactly the wrong trade: it produced "Platforms: SaaS" under a Tools line
    already carrying SaaS -- a whole line whose only reason to exist was the
    duplicate it was there to hold. The last surviving line inherits the
    original last line's trailing break, so removing one cannot leave a "\\\\"
    hanging at the end of the section.
    """
    seen: set[str] = set()
    rendered: list[str | None] = []
    labelled: list[int] = []
    breaks: list[bool] = []
    in_skills = False

    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
            rendered.append(line)
            continue

        stripped = line.rstrip()
        has_break = stripped.endswith("\\\\")
        core = stripped[:-2].rstrip() if has_break else stripped
        match = re.match(r"^(\\textbf\{([^}]*)\})\s*(.+)$", core) if in_skills else None
        if not match:
            rendered.append(line)
            continue

        items = _split_skill_items(match.group(3))
        kept: list[str] = []
        for item in items:
            identity = _skill_identity(item)
            if identity and identity in seen:
                continue
            if identity:
                seen.add(identity)
            kept.append(item)

        if "course" not in match.group(2).lower() and len(kept) > 1:
            words = [_skill_words(item) for item in kept]
            kept = [
                item
                for index, item in enumerate(kept)
                # A one-character item is a language -- C, R, and the odd
                # single-letter tool. Any multi-word item starting with that
                # letter would otherwise swallow it, and "R" disappearing
                # because the line also says "R Shiny" costs the candidate the
                # keyword that matters.
                if len(item.strip()) < 2
                or not any(
                    words[index] and words[index] < other
                    for position, other in enumerate(words)
                    if position != index
                )
            ]

        if kept:
            labelled.append(len(rendered))
            breaks.append(has_break)
            rendered.append(f"{match.group(1)} {', '.join(kept)}")
        else:
            rendered.append(None)

    # The break the section ended on belongs to whichever line ends it now.
    if breaks:
        breaks[-1] = _skills_tail_ends_with_break(tail)
    for position, index in enumerate(labelled):
        if breaks[position]:
            rendered[index] = f"{rendered[index]} \\\\"

    return "\n".join(line for line in rendered if line is not None)


def _skills_tail_ends_with_break(tail: str) -> bool:
    """Did the section's last labelled line originally carry a break?"""
    last = False
    in_skills = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
            continue
        stripped = line.rstrip()
        core = stripped[:-2].rstrip() if stripped.endswith("\\\\") else stripped
        if in_skills and re.match(r"^\\textbf\{[^}]*\}\s*(.+)$", core):
            last = stripped.endswith("\\\\")
    return last


def _entries_adjacent_items(
    resume_text: str,
    skills_items: list[str],
    is_listing_matched: Callable[[str], bool],
) -> set[str]:
    """Skills items sharing a resume entry with a listing-matched item.

    The rendered document is split on the `% [category]` markers that head
    every entry, so each chunk is one project or job. An entry that already
    names something the listing asked for is evidence that THIS entry is the
    work the listing cares about — so the other tools named in it are the
    candidate's nearest relevant skills, ahead of canonical filler from an
    unrelated part of their background.

    Entries COMPETE rather than each clearing an absolute bar. Measured on
    this profile (2026-08-24): "Python" appears in 5 of 12 entries, so any
    fixed ubiquity threshold generous enough to keep real matches still let a
    lone Python hit heat the ML project on a FRONTEND listing — which handed
    that resume scikit-learn and PyTorch Lightning. Scoring each entry by how
    many listing-matched items it contains and heating only the strongest
    separates them cleanly: the frontend internship scores 5 (React,
    TypeScript, Flask, Docker, Python) and the ML entry scores 1, so only the
    frontend entry contributes. The floor of 2 matters just as much — when
    every entry scores 1, nothing is distinctive and no entry is hot, so
    adjacency stays silent instead of inventing a relevance signal out of one
    ubiquitous language.

    Returns lowercase items. Empty when there is no resume text (callers
    outside the render path), which restores the old two-tier behavior.
    """
    if not resume_text or not skills_items:
        return set()

    chunks = [c for c in re.split(r"^\s*%\s*\[", resume_text, flags=re.MULTILINE) if c.strip()]
    if not chunks:
        return set()

    def _present_in(chunk: str, item_lowered: str) -> bool:
        # Match the item's parts too: an entry writing "Node.js" should
        # count for the skills line's "JavaScript/Node.js". _item_match_parts
        # drops generic fragments, without which a bullet containing the word
        # "systems" made "Signals and Systems" look like part of that entry's
        # toolset (2026-08-24, seen on the Cohere and AMD renders).
        return any(
            len(part) >= 3 and _whole_token_search(chunk, part) is not None
            for part in _item_match_parts(item_lowered)
        )

    per_chunk: list[list[str]] = []
    for chunk in chunks:
        per_chunk.append([i.lower() for i in skills_items if _present_in(chunk, i.lower())])

    scores = [
        len({item for item in present if is_listing_matched(item)})
        for present in per_chunk
    ]
    top = max(scores, default=0)
    # max(2, ...) is the floor described above; top - 1 keeps a close second
    # entry in play, since a listing routinely matches two related projects.
    threshold = max(2, top - 1)

    adjacent: set[str] = set()
    for present, score in zip(per_chunk, scores):
        if score >= threshold:
            adjacent.update(present)
    return adjacent


def _split_skill_items(text: str) -> list[str]:
    """Comma-separated skill items, keeping "Python (NumPy, Matplotlib)" whole."""
    items, depth, start = [], 0, 0
    for index, char in enumerate(text):
        depth += (char in "([{") - (char in ")]}")
        if char == "," and depth <= 0:
            items.append(text[start:index])
            start = index + 1
    items.append(text[start:])
    return [item.strip() for item in items if item.strip()]


def reorder_skills_for_keywords(
    tail: str,
    keywords: list[str],
    max_items_per_line: int = 0,
    jd_text: str = "",
    resume_text: str = "",
    generosity: int = 100,
    course_bounds: tuple[int, int] | None = None,
    min_items_per_line: int = 0,
) -> str:
    """Reorder items within Skills-section lines so listing-relevant tools lead.

    Format-preserving: same labels, same line breaks — only the order of
    comma-separated items within each `\\textbf{Label:} a, b, c \\\\` line
    changes. Items matching a listing keyword move to the front, then
    everything else in canonical order. Nothing is ever added, so there is no
    invention risk. When `max_items_per_line` > 0, unmatched trailing items
    beyond that cap are cut (matched items always survive, even past the cap).

    `jd_text` is the listing's own body, and it is the difference between a
    Skills section that is tailored and one that only looks tailored. The
    `keywords` list is the selection pass's top 8-10 terms, so a tool the
    posting genuinely asks for but that placed 11th never moved at all —
    across six real trial renders (2026-08-24: ABB electronics, ZTR
    mechanical, CMiC software, a math tutor posting) the emitted Skills
    lines were nearly IDENTICAL, because most items tied at the bottom rank
    and the stable sort just kept canonical order. Matching against the full
    posting text breaks those ties with the listing's own vocabulary.

    `resume_text` is the rendered entries, and it supplies the ADJACENCY rank
    that sits between "the listing named this" and "canonical filler". Once
    the listing-matched items are placed, the cap used to fill its remaining
    slots in canonical order, which is how a real trial (2026-08-24, the
    Cohere ML listing) kept OpenGL, WebRTC, JavaFX and React on an
    ML-engineering resume while CUTTING the owned PyTorch Lightning and
    NumPy. Adjacency is read off the candidate's own entries rather than a
    hand-curated domain table: an entry that already contains a
    listing-matched tool is a "hot" entry, and the other tools appearing in
    that same entry are the ones whose work this listing actually cares
    about. That keeps the Skills line consistent with the bullets a
    recruiter is reading directly above it, and it needs no per-domain
    configuration to work on a profile nobody anticipated.

    Promotion from `jd_text` is deliberately narrower than the keyword match:
    an item earns it only by occurring as a whole token in the posting, and
    only when the item name cannot be ordinary English (`_SKIP_JD_INJECT`
    plus a length floor) — "Go" or "C" appearing in prose must not outrank a
    tool the listing actually named.
    """
    # Nothing to order by — but a trim is still owed when a cap is configured.
    # Ordering and trimming are independent: a profile that asks for a lean
    # Skills section must get one even on a posting that yielded no keywords,
    # otherwise the section silently renders at full length exactly when the
    # tailoring is weakest.
    if not keywords and not jd_text:
        if max_items_per_line <= 0 and generosity >= 100:
            return tail

    keyword_lowered = [k.lower().strip() for k in keywords if k.strip()]

    def _significant_words(text: str) -> set[str]:
        """Words that carry subject signal, for the loosest matching tier.

        The word-overlap tier is the last resort before canonical filler, and
        without this filter it fires on whatever generic noun two multi-word
        phrases happen to share. Measured 2026-08-24 with production-shaped
        keywords: "distributed systems" and "systems programming" overlap
        "Embedded Systems Design" and "Digital Systems" on the single word
        "systems", which promoted two circuits-adjacent courses onto a
        backend-web posting and a GPU-driver posting. Same generic-word
        table the stricter tiers already use, so all four tiers now agree on
        what counts as subject matter.
        """
        return {
            word
            for word in re.findall(r"[a-z0-9.+#]+", text)
            if word not in _GENERIC_BOLD_WORDS and word not in _COURSE_STOPWORDS
        }

    keyword_words = [_significant_words(k) for k in keyword_lowered]

    # Whole-token matching everywhere: substring matching would let the item
    # "C" float to the front for any keyword containing the letter c
    # ("react", "recruitment").
    def _contains_whole(haystack: str, needle: str) -> bool:
        return bool(
            re.search(rf"(?<![a-z0-9.+#]){re.escape(needle)}(?![a-z0-9.+#])", haystack)
        )

    jd_lower = jd_text.lower()

    def _named_in_jd(item_lowered: str) -> bool:
        """The posting itself names this exact tool.

        Guarded three ways because the JD is prose, not a tool list. Items
        whose plain-English sense dominates real postings are excluded by the
        same table the JD-injection path uses; a 2-character item ("C", "R",
        "Go") only counts when its own punctuation makes it unambiguous
        ("C++", "C#"); and a generic word never counts at this tier at all.

        That last guard exists because this function is also applied to the
        PARTS of a multi-word item, which is right for "JavaScript/Node.js"
        but was catastrophic for prose: splitting "Object Oriented Eng
        Analysis and Design" on " and " handed "design" to this function,
        and a posting saying "design" then ranked that course at the TOP
        tier — jumping the whole generic-word guard built for exactly this.
        Found live (2026-08-24) once the real TMU course list was loaded:
        "Signals and Systems" led the Cohere ML and AMD renders because its
        "systems" fragment matched ordinary JD prose.
        """
        if not jd_lower or item_lowered in _SKIP_JD_INJECT:
            return False
        if item_lowered in _GENERIC_BOLD_WORDS or item_lowered in _COURSE_STOPWORDS:
            return False
        if len(item_lowered) < 3 and item_lowered.isalnum():
            return False
        # _whole_token_search, not the local _contains_whole: the latter puts
        # "." inside the token character class (right for keyword matching,
        # where "node" must not match inside "node.js"), which also means a
        # posting's sentence-final "...written in Python." never matched the
        # item "Python" at all.
        return _whole_token_search(jd_lower, item_lowered) is not None

    def _listing_matched(item_lowered: str) -> bool:
        for keyword in keyword_lowered:
            if keyword == item_lowered:
                return True
            # The top tier was the one place that never consulted the generic
            # -word table the other three tiers share, so a bare extracted
            # keyword like "systems" or "data" matched every item containing
            # it. Measured 2026-09-03 over the lab's 98 real postings: an EHS
            # co-op ("systems" among its keywords) ranked NINE courses at this
            # tier -- Signals and Systems, Control Systems, Microprocessor
            # Systems and the rest -- and a warranty co-op eleven. A phrase
            # keyword is unaffected: "digital systems" is not itself a generic
            # word, only the bare noun is.
            if keyword in _GENERIC_BOLD_WORDS or keyword in _COURSE_STOPWORDS:
                continue
            if _contains_whole(item_lowered, keyword) or _contains_whole(keyword, item_lowered):
                return True
        # A multi-word item ("JavaScript/Node.js", "Microsoft Suite") is
        # named by the posting when any of its parts is: the listing says
        # "Node.js", the resume line says "JavaScript/Node.js".
        return any(_named_in_jd(part) for part in _item_match_parts(item_lowered))

    all_items = _collect_skills_items(tail)
    adjacent = _entries_adjacent_items(resume_text, all_items, _listing_matched)
    # Semantic tier: owned skills that never occur verbatim in the posting
    # (Altium vs. a JD that only says "PCB layout") but embed close to it.
    # None (never raises) when the local semantic engine/weights are missing
    # -- item_rank below skips this tier entirely in that case, falling back
    # to the four purely lexical tiers that already existed. Coursework is
    # excluded from the embedding set entirely -- _course_line_length uses
    # this same item_rank's tier to decide HOW MANY courses to show, and a
    # course must not gain semantic-only relevance, exactly like
    # apply_llm_skills_rewrite refuses the model's own proposed courses.
    _course_items = {c.lower() for c in _courses_from_tail(tail)}
    semantic_scores = _semantic_skill_scores(
        [item for item in all_items if item.lower() not in _course_items], jd_text
    )
    semantic_threshold = (
        _semantic_relevance_threshold(semantic_scores) if semantic_scores else _SKILLS_SEMANTIC_FLOOR
    )

    def item_rank(item: str) -> tuple[int, int]:
        item_lowered = item.lower()
        if _listing_matched(item_lowered):
            return (0, 0)
        if item_lowered in adjacent:
            return (1, 0)
        if _prose_item_matches_jd(item_lowered, jd_lower):
            return (2, 0)
        if semantic_scores is not None and item_lowered not in _KNOWN_TECH_TERMS:
            # Same scoping as _prose_item_matches_jd above, for the same
            # reason it gives: a known tool already matches BY NAME at rank 0,
            # so any fuzzy second chance can only produce false promotions.
            # Cosine does not respect word boundaries, so "power distribution
            # equipment" in a hardware listing scored "Power BI" over Git --
            # the precise failure that rule was written to prevent, re-entering
            # through the semantic tier.
            score = semantic_scores.get(item)
            if score is not None and score >= semantic_threshold:
                # Rank within the semantic tier by how strongly it scored,
                # not canonical order -- otherwise ties all read as (2, 1)
                # and the tightest match (Altium at 0.66) can render after a
                # weaker one (KiCad at 0.41) just because it came first in
                # the template.
                return (2, max(0, round((1.0 - score) * 1000)))
        # Context-dependent words are dropped here too: a keyword like
        # "digital PR" must not carry semiconductor coursework onto a marketing
        # posting just by sharing the word "digital".
        item_words = {
            word for word in _significant_words(item_lowered)
            if _word_counts_as_subject(word, jd_lower)
        }
        for words in keyword_words:
            if item_words & words:
                return (3, 0)
        return (4, 0)

    out_lines: list[str] = []
    in_skills = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
            out_lines.append(line)
            continue
        stripped = line.rstrip()
        has_break = stripped.endswith("\\\\")
        core = stripped[:-2].rstrip() if has_break else stripped
        label_match = re.match(r"^(\\textbf\{[^}]*\})\s*(.+)$", core) if in_skills else None
        if label_match and "," in label_match.group(2):
            items = _split_skill_items(label_match.group(2))
            items.sort(key=item_rank)  # stable: preserves canonical order within ranks
            is_course_line = "course" in label_match.group(1).lower()
            if course_bounds and is_course_line:
                items = items[: _course_line_length(items, item_rank, course_bounds)]
            else:
                cap = skills_line_cap(len(items), max_items_per_line, generosity)
                if cap > 0 and len(items) > cap:
                    matched = sum(1 for item in items if item_rank(item)[0] < 1)
                    keep = max(cap, matched)
                    # Opt-in stable minimum (off by default -- callers that
                    # explicitly ask for an aggressive generosity dial, e.g.
                    # the direct-call tests, keep getting exactly what they
                    # asked for). The render pipeline's own default-cap
                    # fallback passes this so a short/generic JD can't
                    # collapse a category to 0-1 items just because nothing
                    # scored as relevant.
                    if min_items_per_line > 0:
                        keep = max(keep, min(len(items), min_items_per_line))
                    items = items[:keep]
            rebuilt = f"{label_match.group(1)} {', '.join(items)}"
            out_lines.append(rebuilt + (" \\\\" if has_break else ""))
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def render_structured_resume(
    catalog: TemplateCatalog,
    selection: StructuredSelection,
    jd_inject_tools: tuple[str, ...] = (),
    jd_text: str = "",
    llm_domain_gated: frozenset[str] = frozenset(),
    llm_rewritten_skills: Any = None,
) -> tuple[str, RenderReport]:
    """Deterministically render the resume from template parts + selection.

    `llm_rewritten_skills` is the strong-aggressive LLM skills-rewrite
    payload ({label: [items]]}), or None when that pass was skipped/failed —
    see structured.build_skills_rewrite_prompt / listing._llm_rewrite_skills.
    It only ever overlays labels it covers with owned-skill items; the
    deterministic reorder/inject path underneath always runs first, so a
    partial or missing payload still yields a fully reordered tail.

    Every entry is eligible; the model's ranking decides what fills the page.
    No entry is unconditionally forced in or barred by category — the only
    guarantee is capacity-based: exclusions are honoured while the remaining
    entries can still meet the bullet minimum, and rolled back (in ranked
    order) when they cannot.
    """
    config = _effective_render_config(catalog.render_config)
    template_order = [entry.entry_id for entry in catalog.entries]
    known_ids = set(template_order)
    ranking = _complete_ranking(catalog, selection)

    # Featured entries lead the ranking (stable sort keeps their relative
    # order) so the budget loop places them before anything it could run out
    # of room for.
    featured_ids = {eid for eid in selection.featured if eid in known_ids}
    ranked_entries = sorted(
        catalog.entries,
        key=lambda e: (
            e.entry_id not in featured_ids,
            _rank_index(e.entry_id, ranking, template_order),
        ),
    )
    excluded_ids = {eid for eid in selection.exclusions if eid in known_ids} - featured_ids
    ignored_exclusions: list[str] = []

    # Domain-fit gate: a specialist-tagged entry only earns ranking-eligibility
    # when the JD text itself names its domain, not just a generic shared verb.
    # This runs BEFORE the budget loop and folds into excluded_ids so it gets
    # the exact same capacity-rollback safety net as a model-chosen exclusion.
    domain_gated_ids: set[str] = set()
    if jd_text:
        jd_lower = jd_text.lower()
        for entry in catalog.entries:
            if entry.entry_id in excluded_ids:
                continue
            terms = [
                term
                for category in entry.categories
                for term in config.specialist_categories.get(category, ())
            ]
            if terms and not any(_whole_token_search(jd_lower, term) for term in terms):
                domain_gated_ids.add(entry.entry_id)
    # General-purpose companion to the term-list gate above: entries the LLM
    # domain-fit audit flagged (see DOMAIN_FIT_AUDIT_PROMPT_HEADER), which
    # needs no curated category/term list and so covers domains the profile
    # owner never configured. Reported through the same domain_gated_entries
    # field — both sources get the identical capacity-rollback safety net.
    domain_gated_ids |= {eid for eid in llm_domain_gated if eid in known_ids}
    domain_gated_ids -= featured_ids
    excluded_ids |= domain_gated_ids

    # Bullet budget: entries by relevance until the minimum is reached (or all
    # are placed while still under the maximum).
    kept_indices: dict[str, list[int]] = {}
    included: list[TemplateEntry] = []
    total = 0

    def _try_add(entry: TemplateEntry) -> bool:
        nonlocal total
        shown = min(len(entry.bullets), MAX_ENTRY_DEPTH)
        if total >= config.min_visible_bullets and total + shown > config.max_visible_bullets:
            return False
        included.append(entry)
        # Every index stays a candidate until the front-load below has put the
        # model's preferred bullets first; the cap is applied after that.
        kept_indices[entry.entry_id] = list(range(len(entry.bullets)))
        total += shown
        return True

    for entry in ranked_entries:
        if entry.entry_id in excluded_ids:
            continue
        _try_add(entry)

    # Capacity rollback: if honouring the exclusions leaves the page
    # under-full, re-admit excluded entries in relevance order. Floored at
    # min_page_bullets (gating once left 3 bullets on a 70%-empty page).
    rollback_floor = max(
        config.min_visible_bullets,
        min(config.min_page_bullets, sum(min(len(e.bullets), MAX_ENTRY_DEPTH) for e in catalog.entries)),
    )
    if total < rollback_floor:
        for entry in ranked_entries:
            if entry.entry_id not in excluded_ids:
                continue
            if _try_add(entry):
                excluded_ids.discard(entry.entry_id)
                ignored_exclusions.append(entry.entry_id)
            if total >= rollback_floor:
                break

    excluded_entries = sorted(excluded_ids)

    # Front-load each entry: display bullets most-relevant-first when the
    # model provided an order ("place key qualifications where the reader
    # looks first"). Trimming below then cuts from the tail, i.e. the least
    # relevant bullets are sacrificed first.
    for entry in included:
        order = selection.bullet_order.get(entry.entry_id)
        if not order:
            continue
        kept = kept_indices[entry.entry_id]
        ordered = [index for index in order if index in kept]
        kept_indices[entry.entry_id] = ordered + [i for i in kept if i not in ordered]

    # Per-entry cap: shed the model's flagged weak bullets first, then the
    # least relevant tail.
    for entry in included:
        kept = kept_indices[entry.entry_id]
        for weak_index in selection.weak_bullets.get(entry.entry_id, []):
            if len(kept) <= MAX_ENTRY_DEPTH:
                break
            if weak_index in kept:
                kept.remove(weak_index)
        del kept[MAX_ENTRY_DEPTH:]

    # Over budget: trim from the least relevant entries first, never below one
    # bullet per included entry. Within an entry, trim the
    # model's flagged weakest bullet first, otherwise the last one. Budget is
    # both bullet COUNT and total bullet CHARACTERS: tailored bullets run
    # longer than canonical ones, and a 15-bullet render of long bullets
    # overflows to a second page even though the count fits.
    # The rewrite-scope dial: "selection" ignores model bullet text entirely;
    # "limited" applies it only to the first N bullets in document order (the
    # ones a skimming recruiter reads); "full" applies it everywhere.
    effective_bullets: dict[str, list[str]] = (
        {} if config.rewrite_scope == "selection" else selection.bullets
    )

    def _estimated_chars() -> int:
        chars = 0
        for entry in included:
            provided = effective_bullets.get(entry.entry_id, [])
            for index in kept_indices[entry.entry_id]:
                if index < len(provided) and provided[index].strip():
                    chars += min(len(provided[index]), config.max_bullet_chars)
                else:
                    chars += len(entry.bullets[index])
        if config.strong_aggressive:
            # Fabricated bullets run near max length AND entry headers eat
            # real page height the char model otherwise ignores — count each
            # included entry past a normal page's share as roughly one
            # bullet-line of overhead (observed live: 12 fabricated bullets
            # overflowed while a 14-bullet page with fewer entries fit).
            #
            # Charged only ABOVE the entry count a normal page already
            # carries: max_total_bullet_chars was calibrated on normal-mode
            # renders at ~5-6 entries, which pay for those headers implicitly;
            # billing all of them again held strong-aggressive to 9-10 bullets
            # (measured 2026-08-26 over the 14-JD corpus).
            entry_count = sum(1 for e in included if kept_indices[e.entry_id])
            chars += 110 * max(0, entry_count - STRONG_FREE_ENTRY_HEADERS)
        return chars

    def _trim_order() -> list[TemplateEntry]:
        return list(reversed(included))

    def _trim_one(entry: TemplateEntry) -> None:
        nonlocal total
        kept = kept_indices[entry.entry_id]
        for weak_index in selection.weak_bullets.get(entry.entry_id, []):
            if weak_index in kept and len(kept) > 1:
                kept.remove(weak_index)
                total -= 1
                return
        kept.pop()
        total -= 1

    def _drop(entry: TemplateEntry) -> None:
        nonlocal total
        total -= len(kept_indices[entry.entry_id])
        included.remove(entry)
        del kept_indices[entry.entry_id]

    def _trim_depth_first() -> bool:
        """One page-fit step, preferring depth over breadth.

        Costs are paid from the least relevant entry upward: it is thinned to
        MIN_ENTRY_DEPTH, then dropped whole, before any more relevant entry
        loses a bullet.

        A listing thinned below MIN_ENTRY_DEPTH is a stub — the header of a job
        with a single line under it — and a page of stubs reads as a broken
        render rather than a lean one. So dropping the least relevant entry
        outright always beats stubbing: three entries carrying two bullets each
        say more than five carrying one. Thinning to a single bullet is
        therefore reachable only when ONE entry is left to thin, which is the
        genuine floor of the page rather than a budget artefact.
        """
        nonlocal total
        order = _trim_order()
        for entry in order:
            # Least relevant first, and each entry is spent completely — thinned
            # to MIN_ENTRY_DEPTH, then dropped — before a more relevant entry is
            # touched at all. Sweeping the page thinning everything to the
            # minimum first would be breadth-first, which is what this exists to
            # avoid: it costs the best entry its depth to keep the worst alive.
            if len(kept_indices[entry.entry_id]) > MIN_ENTRY_DEPTH:
                _trim_one(entry)
                return True
            if sum(1 for other in included if other.section == entry.section) > 1:
                _drop(entry)
                return True
        # Every section is down to a single entry, so nothing can be given up
        # without emptying one. Only here is stubbing the lesser evil.
        for entry in order:
            if len(kept_indices[entry.entry_id]) > 1:
                _trim_one(entry)
                return True
        return False

    # Page fit beats the bullet minimum: character trimming may dip slightly
    # below min_visible_bullets, because a second page is the worse outcome.
    # Aggressive builds get more headroom here (live-trial evidence,
    # 2026-07-12: not stripping filler clauses and loosening the cross-bullet
    # repetition reverts both mean fewer bullets fall back to short canonical
    # text, so aggressive bullets run longer on average — a real Operations
    # Development listing still overflowed to 2 pages at the normal floor of
    # min_visible_bullets-2 even after max_bullet_chars stopped scaling).
    # How far below min_visible_bullets character pressure may push the count
    # before a second page becomes the worse outcome. Modes that write longer
    # bullets need more room (see the 2026-07-12 note above).
    char_trim_headroom = 6 if config.strong_aggressive else 5 if config.aggressive else 2

    # Deliberately NOT also floored at MIN_ENTRY_DEPTH per included entry. That
    # looks like the natural place to stop the page stubbing every listing, but
    # it deadlocks: once every entry sits at MIN_ENTRY_DEPTH the structural
    # floor equals `total`, this condition goes false, and the loop stops
    # trimming no matter how far over the character budget the page is — the
    # drop step that would have relieved the pressure lives INSIDE the loop it
    # just switched off. A 5-entry page of 2 long bullets each stayed 40x over
    # budget (2026-09-16). Stubbing is prevented in _trim_depth_first instead,
    # which spends entries whole rather than thinning them into stubs.
    char_trim_floor = max(config.min_visible_bullets - char_trim_headroom, 1)

    # No line budget here any more. A 95-chars-per-line estimate held strong
    # builds to 10-13 bullets (r62st, 2026-10-02) and, applied inside refit,
    # undid every growth step on an underfilled page. Page fit now measures
    # each bullet's wrapped lines in the real font (layout.py) and sheds
    # exactly what the page cannot hold, in this same depth-first order.
    while total > config.max_visible_bullets or (
        total > char_trim_floor and _estimated_chars() > config.max_total_bullet_chars
    ):
        if not _trim_depth_first():
            break

    # Order entries inside each section by relevance to this listing.
    def _entry_sort_key(entry: TemplateEntry) -> tuple[int, int]:
        return _rank_index(entry.entry_id, ranking, template_order)

    fallbacks: list[str] = []
    tailored_used = 0
    rendered_bullet_count = 0
    header_tech_applied: list[str] = []
    header_tech_rejected: list[str] = []
    flexible_headers: dict[str, str] = {}
    listing_keywords = tuple(selection.keywords)

    def _entry_grounding(entry: TemplateEntry) -> str:
        background = " ".join(
            catalog.baseinfo_blocks.get(tag, "") for tag in entry.categories
        )
        return f"{' '.join(entry.bullets)} {entry.header} {background}".strip()

    # Header tech lists: the model may re-aim each entry's \textit{...} tool
    # list at the listing, grounded strictly in that entry's own facts.
    for entry in included:
        tools = selection.header_tech.get(entry.entry_id)
        if not tools:
            continue
        # Grounded in the entry's own facts in EVERY mode. Strong-aggressive
        # used to append `tools` to the grounding text before validating
        # `tools` against it, which is self-certifying: every proposed item
        # passed because it had just been added to its own ground truth.
        #
        # That is how "eebot Mobile Robot System | TCP/IP, VPN, VMware" reached
        # a rendered PDF — the same project reads "Arduino, Raspberry Pi, C++"
        # on another listing. Strong-aggressive may fabricate BULLETS from the
        # JD, which is the mode's whole point, but a header tech list is
        # structural: it states what the project WAS, not how it is being
        # pitched, and a mobile robot running VMware is incoherent on its face.
        # Fabricating bullets is the licence; fabricating the entry's identity
        # is not.
        grounding = _entry_grounding(entry)
        listed_skills = catalog.skill_anchors + tuple(item.lower() for item in _collect_skills_items(catalog.tail))
        new_header, reason = retarget_header_tech(
            entry.header, tools, grounding, listed_skills,
        )
        if new_header is not None and new_header != entry.header:
            flexible_headers[entry.entry_id] = new_header
            header_tech_applied.append(entry.entry_id)
        elif reason is not None:
            header_tech_rejected.append(f"{entry.entry_id}: {reason}")

    # Section order follows the RANKING, not the template, so a candidate whose
    # strongest answer to this listing is a project is not forced to show two
    # weaker jobs first. A student's Projects section is often the most
    # relevant thing on the page and the template pinned it below Experience
    # unconditionally.
    #
    # Keyed on each section's BEST entry: whichever section owns the top-ranked
    # entry leads. The sort is stable, so sections whose best entries tie keep
    # template order, and a profile whose ranking puts an experience entry
    # first renders exactly as before. `_entry_sort_key` already falls back to
    # template order for entries the model did not rank, so an unranked or
    # failed response also renders exactly as before.
    section_order = sorted(
        catalog.entry_sections,
        key=lambda name: min(
            (_entry_sort_key(e) for e in included if e.section == name),
            default=(10**6, 10**6),
        ),
    )

    # Resolve every kept bullet's final text first (in document order), so the
    # cross-bullet guards can see the whole page before anything renders.
    def _section_entries(section_name: str) -> list[TemplateEntry]:
        """Entries for one section, in the order a reader expects them.

        Dated sections go newest first. Relevance decides which entries appear,
        which section leads and what every bullet says -- it should not also
        scramble the dates, because a page that runs July 2022 -> January 2026
        -> September 2025 reads as a mistake however well targeted it is.
        Measured over 28 builds of HEAD: 89% rendered Experience out of order,
        and both PDF reviews reached it independently.

        Undated sections keep the relevance ranking. Projects have no
        chronology to respect, so this is decided by whether the entries carry
        dates at all rather than by naming a section -- a template calling the
        section "Work History" or "Research" behaves the same way.

        All-or-nothing per section: if any entry's date is unreadable the whole
        section falls back to relevance, because a half-sorted section is worse
        than either order done consistently.
        """
        entries = [e for e in included if e.section == section_name]
        spans = {e.entry_id: _entry_date_span(e.header) for e in entries}
        if len(entries) > 1 and all(spans[e.entry_id] for e in entries):
            # Ends first, then starts, so two ongoing roles order by which
            # began more recently. Rank breaks a genuine tie so the result
            # stays deterministic.
            return sorted(
                entries,
                key=lambda e: (
                    tuple(-v for pair in spans[e.entry_id] or () for v in pair),
                    _entry_sort_key(e),
                ),
            )
        return sorted(entries, key=_entry_sort_key)

    ordered_entries: list[TemplateEntry] = []
    for section_name in section_order:
        ordered_entries.extend(_section_entries(section_name))

    ordered_keys: list[tuple[str, int]] = []
    canonical_texts: dict[tuple[str, int], str] = {}
    resolved: dict[tuple[str, int], str] = {}
    tailored_flags: dict[tuple[str, int], bool] = {}
    if config.strong_aggressive:
        # Depth over breadth: in strong-aggressive a SHORTER bullets list is an
        # intentional "fewer, heavier bullets" choice — drop the unwritten
        # trailing slots instead of padding them with canonical text (canonical
        # filler is off-message on a fabricated page).
        #
        # The discount is conditional on actually paying for it. Measured
        # 2026-08-25: strong-aggressive returned 9 bullets per page against
        # normal mode's 14, at the SAME average length (~130 chars) — it took
        # the shorter list without writing heavier bullets, leaving a third of
        # the page empty. So honour the short list only when what was written
        # is genuinely denser than the canonical text it replaced.
        #
        # A per-bullet MEAN-length ratio was the wrong meter for that, and is
        # why the page still came back short: dropping 5 slots for 3 bullets
        # clears a 1.15x mean while writing 30% less text than the slots it
        # replaced. The trade is measured in total characters instead — the
        # written bullets must carry at least as much text as the canonical
        # slots they stand in for (plus the ratio's margin), so a shorter list
        # can never shrink the page's text volume.
        #
        # Volume parity alone is still not enough: it holds entry by entry
        # while the PAGE ends up with too few bullets to look filled, because
        # nothing was looking at the total. Trims are therefore collected
        # first, then applied heaviest-first only while the page stays at or
        # above min_visible_bullets.
        candidate_trims: list[tuple[float, str, list[int]]] = []
        for entry in ordered_entries:
            provided = effective_bullets.get(entry.entry_id, [])
            if not provided:
                continue
            trimmed_kept = [
                i for i in kept_indices[entry.entry_id] if i < len(provided)
            ]
            # The trade shortens an entry to however many bullets the model
            # chose to write, so a model that writes one bullet for a two- or
            # four-slot entry renders that entry as a stub. The page total below
            # is the only other guard and it is a PAGE total: it happily lets one
            # entry collapse to a lone line while the rest stay full, which is
            # exactly the shape the complaint describes.
            #
            # Refused rather than topped back up to MIN_ENTRY_DEPTH. A top-up
            # shrinks the drop, which can carry a trim over the page-total guard
            # that would otherwise have been refused outright — this guard is
            # meant to remove renders, never to enable new ones.
            if len(trimmed_kept) < MIN_ENTRY_DEPTH:
                continue
            if not trimmed_kept or len(trimmed_kept) == len(kept_indices[entry.entry_id]):
                continue
            written_chars = sum(
                len(str(provided[i])) for i in trimmed_kept if str(provided[i]).strip()
            )
            canonical_chars = sum(
                len(entry.bullets[i]) for i in kept_indices[entry.entry_id]
            )
            if written_chars < canonical_chars * STRONG_DEPTH_LENGTH_RATIO:
                continue
            ratio = written_chars / canonical_chars if canonical_chars else 0.0
            candidate_trims.append((ratio, entry.entry_id, trimmed_kept))

        total_kept = sum(len(v) for v in kept_indices.values())
        for ratio, entry_id, trimmed_kept in sorted(
            candidate_trims, key=lambda item: item[0], reverse=True
        ):
            dropped = len(kept_indices[entry_id]) - len(trimmed_kept)
            if total_kept - dropped < config.min_visible_bullets:
                continue
            kept_indices[entry_id] = trimmed_kept
            total_kept -= dropped

    # Every mode, strong-aggressive included: its validator returns early,
    # and its rewrites are the ones that lean on the listing hardest.
    jd_words = _content_words(jd_text) if jd_text else set()
    for entry in ordered_entries:
        provided = effective_bullets.get(entry.entry_id, [])
        for index in kept_indices[entry.entry_id]:
            key = (entry.entry_id, index)
            canonical = entry.bullets[index]
            text = canonical
            tailored = False
            rewrite_allowed = (
                config.rewrite_scope != "limited"
                or rendered_bullet_count < config.limited_rewrite_bullets
            )
            rendered_bullet_count += 1
            # Empty slots mean "no rewrite for this index" (e.g. a bullet the
            # grounding audit stripped) — render canonical without a fallback
            # reason; the audit reports its own reasons.
            if rewrite_allowed and index < len(provided) and str(provided[index]).strip():
                sanitised, reason = validate_tailored_bullet(
                    provided[index],
                    canonical,
                    config,
                    catalog.skill_anchors,
                    entry_context=_entry_grounding(entry),
                    listing_keywords=listing_keywords,
                )
                if sanitised is not None and entry.entry_id in domain_gated_ids:
                    # Judged off-domain but kept for capacity: no listing tools
                    # the entry never used ("Perl script to audit financial logs").
                    grounding = _entry_grounding(entry)
                    borrowed = [tool for tool in jd_inject_tools
                                if _whole_token_search(sanitised, tool) and not _whole_token_search(grounding, tool)]
                    if borrowed:
                        sanitised, reason = None, f"listing tool {borrowed[0]!r} on an off-domain entry"
                if sanitised is not None and jd_words:
                    sanitised = strip_jd_echo_tail(
                        sanitised, jd_words, _content_words(_entry_grounding(entry))
                    )
                if sanitised is not None:
                    text = sanitised
                    tailored = True
                else:
                    fallbacks.append(f"{entry.entry_id}[{index}]: {reason}")
            ordered_keys.append(key)
            canonical_texts[key] = canonical
            resolved[key] = text
            tailored_flags[key] = tailored

    # Before every revert-aware pass below, so the duplicate and consistency
    # checks see the canonical text this restores.
    fallbacks += restore_thinned_rewrites(ordered_keys, canonical_texts, resolved, tailored_flags)

    if config.strong_aggressive:
        fallbacks += _filter_keywordless_bullets(
            ordered_keys, resolved, kept_indices, selection.keywords, jd_inject_tools,
            tailored_flags=tailored_flags,
            min_visible=config.min_visible_bullets,
        )
        total = sum(len(v) for v in kept_indices.values() if v)

    consistency_kwargs = (
        {
            "near_duplicate_jaccard": 0.95,
            "opening_overlap_jaccard": 0.85,
            # 10 let "Peer Tutor in Graphic Design" open 6 bullets across four
            # entries; 5 reverted 3 bullets in 36 recorded strong builds.
            "max_phrase_bullets": 5,
            "max_stem_bullets": 12,
            # NOT loosened with the rest. The others are relaxed because a mode
            # that writes bullets from the JD legitimately reuses the JD's
            # vocabulary; this one is the guard against that licence collapsing
            # into a single word repeated down the page, which is the failure
            # this mode actually produces.
            "max_bold_bullets": MAX_BOLD_TERM_BULLETS,
        }
        if config.strong_aggressive
        else {
            "near_duplicate_jaccard": 0.92,
            "opening_overlap_jaccard": 0.75,
            "max_phrase_bullets": 4,
            "max_stem_bullets": 5,
            "max_bold_bullets": MAX_BOLD_TERM_BULLETS,
        }
        if config.aggressive
        else {}
    )
    fallbacks += enforce_cross_bullet_consistency(
        ordered_keys, canonical_texts, resolved, tailored_flags, **consistency_kwargs
    )
    superseded = drop_swapped_canonical_duplicates(
        ordered_keys, canonical_texts, resolved, tailored_flags, kept_indices
    )
    if superseded:
        fallbacks += superseded
        total = sum(len(v) for v in kept_indices.values() if v)
    fallbacks += trim_formulaic_outcome_tails(
        [key for key in ordered_keys if key[1] in kept_indices.get(key[0], ())],
        resolved,
        tailored_flags,
        {
            entry.entry_id: " ".join([entry.header, *entry.bullets, *(
                catalog.baseinfo_blocks.get(tag, "") for tag in entry.categories)])
            for entry in catalog.entries
        },
        canonicals=canonical_texts,
    )

    # Runs AFTER the consistency pass: that pass reverts bullets to canonical
    # text, and the canonical text is where most of the opener repetition comes
    # from — diversifying earlier would be silently undone by every revert.
    diversify_opening_verbs(ordered_keys, resolved)

    # Canonical bullets never pass through validate_tailored_bullet, so without
    # this they render the template's raw emphasis — up to 6 bolds a bullet,
    # including descriptive spans like \textbf{PCB circuits} — right beside
    # tailored bullets just held to the tool-name policy. Two conventions on one
    # page is worse than either alone.
    #
    # This runs AFTER the consistency pass on purpose: that pass reverts
    # bullets to canonical text (`_revert` -> resolved[key] = canonicals[key]),
    # so normalising earlier gets silently undone. Found live (2026-08-11, CMiC
    # Software Engineer Co-op): a reverted bullet rendered with 5 bolds under a
    # cap of 3. Strong-aggressive is uncapped by design and keeps its own
    # JD-relevance pass in _render_entry.
    if not config.strong_aggressive:
        for key, is_tailored in tailored_flags.items():
            if is_tailored:
                continue
            text = _demote_unworthy_bolds(resolved[key], catalog.skill_anchors)
            text = _cap_bold_density(
                text, listing_keywords, config.max_bold_per_bullet
            )
            resolved[key] = _cap_bold_per_clause(
                text, listing_keywords, config.max_bold_per_clause
            )

    tailored_used = sum(1 for used in tailored_flags.values() if used)
    # Anchors are stored lowercase, so "python" fails the tool-shape test on
    # its own; a one-word declared skill is a name, while multi-word anchors
    # ("power distribution") must still look like one.
    profile_bold_tools = tuple(
        a for a in catalog.skill_anchors
        if _is_boldworthy(a, catalog.skill_anchors) and (" " not in a.strip() or _is_boldworthy(a, ()))
    )

    def _render_entry(entry: TemplateEntry) -> str:
        lines: list[str] = []
        if entry.smallskip:
            lines.append("\\smallskip")
        lines.append(f"% [{', '.join(entry.categories)}]")
        lines.append(flexible_headers.get(entry.entry_id, entry.header))
        lines.append(entry.list_begin)
        for index in kept_indices[entry.entry_id]:
            text = resolved[(entry.entry_id, index)]
            # Strong-aggressive reserves bold for JD-relevant terms: demote
            # everything else BEFORE the deterministic bolding passes so the
            # final emphasis is exactly the listing's vocabulary.
            if config.strong_aggressive:
                text = _unbold_non_jd_terms(
                    text, jd_inject_tools, selection.keywords, jd_text,
                    skill_anchors=catalog.skill_anchors,
                )
                # _unbold_non_jd_terms keeps any phrase that appears in the JD
                # text, and JDs are full of ordinary words — a live trial
                # (2026-08-11, CMiC Software Engineer Co-op) came back with
                # \textbf{enterprise} three times plus \textbf{debugging},
                # \textbf{refactoring}, \textbf{sprint ceremonies}. This mode
                # is uncapped in bold COUNT by design; that is not a licence to
                # bold prose, so the name test still applies here.
                text = _demote_unworthy_bolds(text, catalog.skill_anchors)
            text = emphasize_listing_tools(
                text,
                catalog.skill_anchors,
                selection.keywords,
                config.max_bold_per_bullet,
            )
            bold_terms = jd_inject_tools
            if config.strong_aggressive and selection.keywords:
                # Keywords are the model's verbatim JD hard skills — bolding
                # them too keeps every fabricated bullet visually anchored to
                # the listing (round-2 audit: 15 bullets rendered with zero
                # bolds because only extracted TOOLS were auto-bolded).
                bold_terms = tuple(
                    dict.fromkeys((*jd_inject_tools, *selection.keywords))
                )
            # selection.keywords is whatever the model called a "hard skill",
            # which in practice includes plain process language — a live ABB
            # trial bolded "maintenance plans", "continuous improvement", and
            # "production engineering" this way, re-introducing exactly what
            # the gate above had just removed. Emphasis is added here, so the
            # name test has to apply here too.
            bold_terms = tuple(
                term for term in bold_terms if _is_boldworthy(term, catalog.skill_anchors)
            )
            if bold_terms:
                text = _bold_jd_tools(text, bold_terms, config.max_bold_per_bullet)
            if config.strong_aggressive and "\\textbf{" not in text:
                # A listing that names few tools leaves rewritten bullets with
                # nothing to bold; the other modes keep the template's own
                # tool bolds. One tool-shaped profile skill already in the
                # text anchors the line the same way.
                text = _bold_jd_tools(text, profile_bold_tools, 1)
            if entry.item_style == "braced":
                lines.append(f"  {entry.item_command}{{{text}}}")
            else:
                lines.append(f"  {entry.item_command} {text}")
        lines.append(entry.list_end)
        return "\n".join(lines)

    section_chunks: list[str] = []
    for section_name in section_order:
        section_entries = [e for e in ordered_entries if e.section == section_name]
        if not section_entries:
            continue
        rendered_entries = "\n\n".join(_render_entry(entry) for entry in section_entries)
        section_command = catalog.section_headers.get(
            section_name, f"\\section*{{{section_name}}}"
        )
        prefix, suffix = catalog.section_chrome.get(section_name, ("", ""))
        chunk_parts = [section_command]
        if prefix:
            chunk_parts.append(prefix)
        chunk_parts.append("")
        chunk_parts.append(rendered_entries)
        if suffix:
            chunk_parts.append(suffix)
        section_chunks.append("\n".join(chunk_parts))

    tail = catalog.tail
    if catalog.tail:
        if config.strong_aggressive:
            augmented_tail = _augment_skills_with_owned_anchors(
                catalog.tail, catalog.skill_anchors, catalog.skill_anchor_display,
                jd_text, selection.keywords,
            )
            # The deterministic reorder runs FIRST in this mode too. Two
            # docstrings already state that it does -- apply_llm_skills_rewrite
            # says "the caller runs this over an already deterministically-
            # reordered tail", and its coursework branch says "the
            # deterministic reorder still runs on this line, so JD-relevant
            # courses lead; only the model's substitution is refused". Neither
            # was true here: `reorder_skills_for_keywords` had exactly one call
            # site, in the `else` arm below, so strong-aggressive never reached
            # the four-tier item ranking OR `course_item_bounds`.
            #
            # The visible cost was the coursework line, which the model is
            # forbidden to touch and nothing else was ordering: 89% of 28 builds
            # rendered the SAME eleven courses in the same order, led by
            # whichever course the template happens to list first, including on
            # an IT posting whose own keywords rank Operating Systems top. The
            # recruiter review called it "the same eleven-course dump in 5 of 6".
            #
            # Order-only: no absolute cap and generosity 100, which that
            # function documents as reproducing reorder-only behaviour exactly.
            # Trimming stays with the two passes below that already own it in
            # this mode -- `course_bounds` is applied on its own branch there,
            # independent of the item cap, so the coursework line still gets
            # sized to the listing.
            tail = reorder_skills_for_keywords(
                augmented_tail,
                selection.keywords,
                0,
                jd_text=jd_text,
                resume_text="\n\n".join(section_chunks),
                generosity=100,
                course_bounds=config.course_item_bounds,
            )
            tail = _rewrite_skills_for_jd(
                tail, jd_inject_tools, selection.keywords, catalog.skill_anchors,
                max_items=config.max_skill_items_per_line,
                generosity=config.skills_generosity,
                jd_text=jd_text,
            )
            if llm_rewritten_skills:
                tail = apply_llm_skills_rewrite(
                    tail,
                    llm_rewritten_skills,
                    catalog.skill_anchors,
                    catalog.skill_anchor_display,
                    max_items_per_line=config.max_skill_items_per_line,
                    jd_inject_tools=jd_inject_tools,
                    generosity=config.skills_generosity,
                    # Half the mode's own cap. Strong-aggressive requires every
                    # bolded keyword to also appear in Skills, so a section the
                    # model has pared to one item per line works against the
                    # rest of the mode.
                    min_items_per_line=max(4, config.max_skill_items_per_line // 2),
                    # Skills are fabricated from the listing in this mode, the
                    # same as its bullets. Courses stay real -- the label check
                    # inside this function refuses them regardless.
                    allow_unowned=True,
                )
            all_rendered = "\n\n".join(section_chunks)
            tail = _reconcile_skills_and_bullets(
                tail,
                all_rendered,
                jd_inject_tools,
                catalog.skill_anchors,
                keywords=selection.keywords,
                # Same floor the LLM overlay uses; without it the prune here
                # undoes that refill on the very next pass.
                min_items_per_line=max(4, config.max_skill_items_per_line // 2),
                allow_unowned=True,
                own_skills=tuple(item.lower() for item in _collect_skills_items(catalog.tail)),
            )
        else:
            # A profile that hasn't configured its own cap (the RenderConfig
            # defaults, 0 / 100) previously got reorder-only Skills: every
            # item always rendered, just reshuffled -- so an entirely
            # off-domain block (React/Flask/TensorFlow on a hardware
            # posting) never actually left the page. Falling back to a
            # modest default keep-fraction here (not inside
            # reorder_skills_for_keywords itself, which keeps its tested
            # "cap 0 == no-op" contract for direct callers) is what makes the
            # Skills section genuinely filtered by default in normal and
            # aggressive modes, not just reordered.
            effective_generosity = config.skills_generosity
            if config.max_skill_items_per_line <= 0 and config.skills_generosity >= 100:
                effective_generosity = _SKILLS_DEFAULT_FILTER_GENEROSITY
            # Coursework stays out of this pass, exactly like
            # apply_llm_skills_rewrite refuses model-proposed course items:
            # a course line only gets sized by _course_line_length's own
            # relevance-tier counting, never by the blanket per-line cap
            # above. When a profile hasn't configured course_item_bounds,
            # default to a bounds tuple here so the course line still routes
            # through that dedicated path instead of falling into the
            # generic cap now that the generic cap defaults to something
            # other than "keep everything".
            effective_course_bounds = config.course_item_bounds or (4, 10)
            # Owned skills the template's Skills lines never listed (e.g. a
            # hardware project's Altium/KiCad, present in baseinfo's SKILL
            # ANCHORS but not in any \textbf{...} line) get a chance to enter
            # the pool BEFORE the reorder/cap pass below, so they compete for
            # a slot on their own JD-relevance rather than being appended
            # afterward and bypassing that pass's cap.
            augmented_tail = _augment_skills_with_owned_anchors(
                catalog.tail, catalog.skill_anchors, catalog.skill_anchor_display,
                jd_text, selection.keywords,
            )
            tail = reorder_skills_for_keywords(
                augmented_tail,
                selection.keywords,
                config.max_skill_items_per_line,
                jd_text=jd_text,
                resume_text="\n\n".join(section_chunks),
                generosity=effective_generosity,
                course_bounds=effective_course_bounds,
                # Stable minimum, render-pipeline-only (see reorder_skills_
                # for_keywords docstring on min_items_per_line): a short or
                # generic JD must not collapse a Skills line to 0-1 items.
                min_items_per_line=4,
            )
            if jd_inject_tools:
                tail = _inject_jd_tools_into_skills(tail, jd_inject_tools, catalog.skill_anchors)
        # Last, after every path that can add an item: the three writers above
        # each dedupe against what they can see, and none of them can see the
        # others.
        tail = _dedupe_skills_items(tail)
    parts = [
        catalog.preamble,
        "",
        catalog.header_block,
        "",
        _arrange_sections(catalog, section_chunks, tail),
        "",
        "\\end{document}",
        "",
    ]
    document = "\n".join(parts)

    visible_ids = {entry.entry_id for entry in included}
    report = RenderReport(
        visible_entries=[entry.entry_id for entry in included],
        hidden_entries=[
            entry.entry_id for entry in catalog.entries if entry.entry_id not in visible_ids
        ],
        visible_bullet_count=total,
        tailored_bullets_used=tailored_used,
        canonical_fallbacks=fallbacks,
        excluded_entries=excluded_entries,
        ignored_exclusions=ignored_exclusions,
        domain_gated_entries=sorted(domain_gated_ids),
        fidelity_findings=lint_render_fidelity(
            catalog, document, included, flexible_headers=flexible_headers
        ),
        rewrite_scope=config.rewrite_scope,
        header_tech_applied=header_tech_applied,
        header_tech_rejected=header_tech_rejected,
        entry_depths={
            entry.entry_id: len(kept_indices[entry.entry_id]) for entry in included
        },
    )
    return document, report


def _strip_comment_blocks(text: str) -> str:
    """Remove \\begin{comment}...\\end{comment} blocks from template text."""
    return re.sub(
        r"\\begin\{comment\}.*?\\end\{comment\}",
        "",
        text,
        flags=re.DOTALL,
    )


def _blank_comment_blocks(text: str) -> str:
    """Blank out comment blocks, keeping every other character in place.

    Same effect as _strip_comment_blocks for pattern matching, but offsets and
    line numbers still address the original text, so a match can be mapped back
    to the line it came from.
    """
    return re.sub(
        r"\\begin\{comment\}.*?\\end\{comment\}",
        lambda m: re.sub(r"[^\n]", " ", m.group(0)),
        text,
        flags=re.DOTALL,
    )


# Matches an entry-shaped block: a header line followed (within a few lines) by
# a bullet list. Used to detect entries that the tag-aware parser missed because
# they lack a % [tag] line.
#
# Two header conventions, because real uploads use both. The plain one puts the
# title in \textbf{} on the header line. The Jake-style one calls a macro
# (\resumeSubheading, \resumeProjectHeading) whose braced arguments frequently
# start on the NEXT line — the most widely copied engineering template there is,
# and every entry in it was invisible here while this pattern was \textbf-only.
_ENTRY_HEADER_PATTERN = re.compile(
    r"^([ \t]*(?:\\textbf\{[^}]+\}|\\resume(?:Subheading|ProjectHeading)\b).*)$",
    re.MULTILINE,
)
# Characters of lookahead used to find a macro header's title when its braced
# arguments are not on the macro's own line.
_MACRO_TITLE_WINDOW = 400


def _infer_tag(title: str, existing_tags: set[str]) -> str:
    """Derive a short category slug from an entry title, avoiding collisions."""
    # Drop trailing punctuation and common suffixes
    cleaned = re.sub(r"\s*[-–—,|].*", "", title).strip()
    words = re.findall(r"[a-z]+", cleaned.lower())
    # Skip generic leading words
    skip = {"senior", "junior", "lead", "intern", "co", "op", "coop", "student"}
    candidate_words = [w for w in words if w not in skip]
    slug = candidate_words[0] if candidate_words else (words[0] if words else "entry")
    if slug not in existing_tags:
        return slug
    # Try two-word slug
    if len(candidate_words) >= 2:
        two_word = f"{candidate_words[0]}_{candidate_words[1]}"
        if two_word not in existing_tags:
            return two_word
    # Append numeric suffix
    n = 2
    while f"{slug}{n}" not in existing_tags:
        return f"{slug}{n}"
    while True:
        n += 1
        candidate = f"{slug}{n}"
        if candidate not in existing_tags:
            return candidate


def _extract_bold_tools(bullets_text: str) -> list[str]:
    """Extract \\textbf{...} tool names from bullet text."""
    tools: list[str] = []
    for match in re.finditer(r"\\textbf\{([^}]+)\}", bullets_text):
        tool = match.group(1).strip().rstrip(",")
        if tool and len(tool) < 40:
            tools.append(tool)
    return tools


def _infer_baseinfo_section(section_name: str) -> str:
    """Map a template \\section name to a baseinfo == SECTION == header."""
    name_lower = section_name.lower().strip()
    if "experience" in name_lower or "work" in name_lower:
        return "EXPERIENCE"
    if "project" in name_lower:
        return "PROJECTS"
    if "volunteer" in name_lower:
        return "VOLUNTEER"
    if "education" in name_lower:
        return "EDUCATION"
    return "EXPERIENCE"


def _detect_untagged_entries(
    template_text: str,
    parsed_entry_titles: set[str],
) -> list[tuple[str, str, str, int]]:
    """Find entry-shaped blocks in the template that the parser missed.

    Returns [(header_line, title, section_name, line_index), ...] for each
    untagged entry that is not inside a comment block and was not already
    parsed. `line_index` addresses the header's line in `template_text`, and
    the caller needs it: a Jake-style header line is the bare macro
    `\\resumeSubheading`, so several entries share the same header TEXT and
    only the position tells them apart.

    Comment blocks are blanked rather than cut so that every offset here is an
    offset into `template_text` itself.
    """
    uncommented = _blank_comment_blocks(template_text)
    begin_doc = uncommented.find("\\begin{document}")
    end_doc = uncommented.rfind("\\end{document}")
    if begin_doc == -1 or end_doc == -1:
        return []
    body = uncommented[begin_doc:end_doc]

    sections = list(SECTION_PATTERN.finditer(body))
    if not sections:
        return []

    # Build a map of line positions to section names
    section_ranges: list[tuple[int, int, str]] = []
    for i, sec_match in enumerate(sections):
        sec_end = sections[i + 1].start() if i + 1 < len(sections) else len(body)
        section_ranges.append((sec_match.start(), sec_end, sec_match.group(1).strip()))

    untagged: list[tuple[str, str, str, int]] = []
    # Normalise parsed titles for fuzzy matching
    parsed_normalised = {re.sub(r"[^a-z0-9]+", "", t.lower()) for t in parsed_entry_titles}

    for header_match in _ENTRY_HEADER_PATTERN.finditer(body):
        header_line = header_match.group(1).strip()
        # Check if this header is followed by a bullet list within 5 lines.
        # The list must belong to THIS header: a \section between the two means
        # the list opens the next section, not this line's entry. Without that
        # test the last line of a Skills section ("\textbf{Analysis:} Abaqus,
        # LS-DYNA") claimed the first itemize of the Experience section below
        # it, and every seed profile got a bogus [analysis] entry tag.
        after = body[header_match.end():header_match.end() + 500]
        has_bullets = False
        for list_begin_pat, _, _, _ in LIST_CONVENTIONS:
            list_match = re.search(list_begin_pat, after[:300])
            if list_match and not SECTION_PATTERN.search(after[: list_match.start()]):
                has_bullets = True
                break
        if not has_bullets:
            continue

        title = _extract_entry_title(header_line)
        if "\\" in title:
            # A macro header whose braced arguments begin on a later line, so
            # the title is not on the header line at all.
            title = _extract_entry_title(
                body[header_match.start() : header_match.end() + _MACRO_TITLE_WINDOW]
            )
        title_normalised = re.sub(r"[^a-z0-9]+", "", title.lower())
        if title_normalised in parsed_normalised:
            continue

        # Check the line before this header for a tag
        preceding = body[:header_match.start()].rstrip()
        last_line = preceding.rsplit("\n", 1)[-1].strip() if preceding else ""
        if CATEGORY_TAG_PATTERN.match(last_line):
            continue

        # Determine which section this belongs to
        section_name = "Experience"
        for sec_start, sec_end, sec_name in section_ranges:
            if sec_start <= header_match.start() < sec_end:
                section_name = sec_name
                break

        # Education is chrome in this pipeline: it is rendered verbatim and
        # never tailored. Tagging a degree line would hand the model a degree
        # to rank and rewrite, and on a Jake-style template the GPA subheading
        # is entry-shaped, so it is caught here rather than by luck.
        if _infer_baseinfo_section(section_name) == "EDUCATION":
            continue

        line_index = uncommented.count("\n", 0, begin_doc + header_match.start())
        untagged.append((header_line, title, section_name, line_index))

    return untagged


def _insert_tag_above(
    template_text: str,
    header_line: str,
    tag: str,
    line_index: int,
) -> str | None:
    """Put `% [tag]` on its own line above `line_index`.

    Addressed by position, not by a substring replace over the whole file,
    because a replace lands in the wrong place on exactly the templates this
    exists for. A Jake-style header line is the bare macro `\\resumeSubheading`,
    whose first occurrence in the file is its own `\\newcommand` definition in
    the preamble, and whose later occurrences are all identical — every tag
    landed one entry early and the last entry was tagged twice.

    Returns None when the line no longer holds that header or already carries a
    tag, so the caller can skip the entry rather than write a baseinfo stub for
    a tag no template line has.
    """
    lines = template_text.split("\n")
    if not 0 <= line_index < len(lines) or lines[line_index].strip() != header_line:
        return None
    previous = next(
        (lines[j].strip() for j in range(line_index - 1, -1, -1) if lines[j].strip()),
        "",
    )
    if CATEGORY_TAG_PATTERN.match(previous):
        return None
    # Column zero, whatever the header's own indentation: the tag pattern
    # anchors the % to the start of the line, so an indented tag is written
    # but never read back — the template looks migrated and parses as untagged.
    lines.insert(line_index, f"% [{tag}]")
    return "\n".join(lines)


def sync_template_baseinfo(
    template_path: Path,
    baseinfo_path: Path,
    template_text: str,
    baseinfo_text: str,
    parsed_entry_titles: set[str],
    dry_run: bool = False,
) -> tuple[str, str, list[str]]:
    """Detect and fix untagged template entries and missing baseinfo blocks.

    Writes fixes to disk and returns (new_template_text, new_baseinfo_text,
    log_messages).  Returns the original texts unchanged when nothing needs
    fixing.  With `dry_run`, the same texts are computed and returned but
    nothing is written — used to check that a proposed set of tags actually
    parses before any of it reaches the profile folder.
    """
    messages: list[str] = []
    untagged = _detect_untagged_entries(template_text, parsed_entry_titles)
    if not untagged:
        return template_text, baseinfo_text, messages

    existing_tags: set[str] = set()
    for m in CATEGORY_TAG_PATTERN.finditer(template_text):
        for part in m.group(1).split(","):
            existing_tags.add(part.strip())

    baseinfo_blocks_existing = set(parse_baseinfo_blocks(baseinfo_text)[0].keys())
    new_template = template_text
    new_baseinfo = baseinfo_text

    # Every tag inserted pushes the lines below it down by one, and the line
    # indices were measured on the original text.
    inserted = 0
    for header_line, title, section_name, line_index in untagged:
        tag = _infer_tag(title, existing_tags)

        # Insert % [tag] above the header line in template
        tagged_template = _insert_tag_above(
            new_template, header_line, tag, line_index + inserted,
        )
        if tagged_template is None:
            continue
        new_template = tagged_template
        inserted += 1
        existing_tags.add(tag)
        messages.append(f"Auto-tagged entry {title!r} as [{tag}]")

        # Add baseinfo block if missing
        if tag not in baseinfo_blocks_existing:
            baseinfo_section = _infer_baseinfo_section(section_name)
            # Find the section in baseinfo and append the block there
            section_pattern = re.compile(
                rf"^==\s*{re.escape(baseinfo_section)}\s*==\s*$",
                re.MULTILINE | re.IGNORECASE,
            )
            section_match = section_pattern.search(new_baseinfo)
            if section_match:
                # Find the next == section or end of text to insert before it
                next_section = re.search(
                    r"^==\s",
                    new_baseinfo[section_match.end():],
                    re.MULTILINE,
                )
                if next_section:
                    insert_pos = section_match.end() + next_section.start()
                    new_baseinfo = (
                        new_baseinfo[:insert_pos].rstrip()
                        + f"\n\n[{tag}] {title}\nNotes:\n\n"
                        + new_baseinfo[insert_pos:]
                    )
                else:
                    # Before the next top-level section (like SKILL ANCHORS)
                    remaining = new_baseinfo[section_match.end():]
                    next_top = re.search(r"^==\s", remaining, re.MULTILINE)
                    if next_top:
                        insert_pos = section_match.end() + next_top.start()
                        new_baseinfo = (
                            new_baseinfo[:insert_pos].rstrip()
                            + f"\n\n[{tag}] {title}\nNotes:\n\n"
                            + new_baseinfo[insert_pos:]
                        )
                    else:
                        new_baseinfo = (
                            new_baseinfo.rstrip()
                            + f"\n\n[{tag}] {title}\nNotes:\n"
                        )
            else:
                new_baseinfo = (
                    new_baseinfo.rstrip()
                    + f"\n\n== {baseinfo_section} ==\n\n[{tag}] {title}\nNotes:\n"
                )
            baseinfo_blocks_existing.add(tag)
            messages.append(f"Added baseinfo stub for [{tag}] {title}")

        # Extract bold tools from the entry's bullets and add to SKILL ANCHORS
        # Find the entry's bullets in the uncommented template
        uncommented = _strip_comment_blocks(template_text)
        entry_start = uncommented.find(header_line)
        if entry_start != -1:
            # Bound the window to THIS entry. A fixed 3000-character slice ran
            # past the entry's own bullets into the next entries and harvested
            # their \textbf{} headers, so adding one untagged project inserted
            # "Frontend Development Intern", "Electrical Team Member" and
            # "Machine Learning Intern" into SKILL ANCHORS as if they were
            # tools — anchors that then feed tool grounding and bolding.
            body_start = entry_start + len(header_line)
            end_match = re.search(
                r"\\end\{itemize\}|\\resumeItemListEnd|^%\s*\[",
                uncommented[body_start : body_start + 3000],
                re.MULTILINE,
            )
            entry_chunk = uncommented[
                body_start : body_start + (end_match.end() if end_match else 3000)
            ]
            tools = _extract_bold_tools(entry_chunk)
            if tools:
                existing_anchors = set(parse_skill_anchors(new_baseinfo))
                new_tools = [
                    t for t in tools
                    if t.lower() not in existing_anchors
                    and len(t) > 1
                ]
                if new_tools:
                    anchor_match = re.search(
                        r"==\s*SKILL ANCHORS\s*==",
                        new_baseinfo,
                        re.IGNORECASE,
                    )
                    if anchor_match:
                        tools_line = f"From {title.split(',')[0].strip()}: {', '.join(new_tools)}\n"
                        new_baseinfo = new_baseinfo.rstrip() + "\n" + tools_line
                        messages.append(
                            f"Added skill anchors from {title!r}: {', '.join(new_tools)}"
                        )

    if not dry_run:
        if new_template != template_text:
            template_path.write_text(new_template, encoding="utf-8")
        if new_baseinfo != baseinfo_text:
            baseinfo_path.write_text(new_baseinfo, encoding="utf-8")

    return new_template, new_baseinfo, messages


# \resumeItemListStart / \resumeItemListEnd and friends: the Start/End naming
# convention the Jake-style templates use for every list wrapper, including the
# section wrappers this module keeps as chrome rather than parsing.
_LIST_MACRO_PAIR_PATTERN = re.compile(r"\\([a-zA-Z]+?)(Start|End)\b")


def _unbalanced_environments(template_text: str) -> list[str]:
    """Names of environments or Start/End macro pairs the body leaves open.

    The structured pipeline renders from verbatim template parts, so its
    promise that the output always compiles is inherited from the template. A
    template that does not balance its own lists cannot keep that promise: one
    live profile opens four section wrappers and closes one, and neither it nor
    anything rendered from it produces a PDF. Such a template is better off on
    the legacy path, where the model rewrites the document wholesale and the
    repair pass can still land a compile.
    """
    begin_doc = template_text.find("\\begin{document}")
    end_doc = template_text.rfind("\\end{document}")
    if begin_doc == -1 or end_doc == -1:
        return ["document"]
    body = _strip_line_comments(
        _strip_comment_blocks(
            template_text[begin_doc + len("\\begin{document}") : end_doc]
        )
    )
    opened: dict[str, int] = {}
    closed: dict[str, int] = {}
    for name in re.findall(r"\\begin\{([a-zA-Z*]+)\}", body):
        opened[name] = opened.get(name, 0) + 1
    for name in re.findall(r"\\end\{([a-zA-Z*]+)\}", body):
        closed[name] = closed.get(name, 0) + 1
    for base, side in _LIST_MACRO_PAIR_PATTERN.findall(body):
        counter = opened if side == "Start" else closed
        counter[base] = counter.get(base, 0) + 1
    return sorted(
        name
        for name in set(opened) | set(closed)
        if opened.get(name, 0) != closed.get(name, 0)
    )


def _close_unclosed_list_macros(template_text: str) -> str:
    """Close `\\fooStart` wrappers a section leaves open, just before the next
    section (or \\end{document}). Hand-edited Jake-style templates often open
    `\\resumeSubHeadingListStart` per section and close it once (2026-09-14)."""
    begin = template_text.find("\\begin{document}")
    end = template_text.rfind("\\end{document}")
    if begin == -1 or end == -1:
        return template_text
    body = template_text[begin:end]
    cuts = [match.start() for match in _live_section_matches(body)] + [len(body)]
    pieces, previous = [], 0
    for cut in cuts:
        chunk = body[previous:cut]
        counts: dict[str, int] = {}
        for line in chunk.splitlines():
            code = re.split(r"(?<!\\)%", line, maxsplit=1)[0]
            for base, side in _LIST_MACRO_PAIR_PATTERN.findall(code):
                counts[base] = counts.get(base, 0) + (1 if side == "Start" else -1)
        missing = "".join(f"  \\{base}End\n" for base, open_count in counts.items() if open_count > 0 for _ in range(open_count))
        stripped = chunk.rstrip()
        pieces.append(stripped + ("\n" + missing if missing else "") + chunk[len(stripped):])
        previous = cut
    return template_text[:begin] + "".join(pieces) + template_text[end:]


def _seed_structured_tags(
    template_path: Path,
    baseinfo_path: Path,
    template_text: str,
    baseinfo_text: str,
) -> tuple[str, str, list[str]]:
    """Give a wholly untagged template its first `% [category]` tags.

    Same detection and same writer as the auto-sync — the only difference is
    that there is no catalog yet, so nothing is known to be parsed already.

    The proposed tags are computed WITHOUT touching the profile folder and are
    accepted only if the tagged template parses into at least one entry. A
    template that cannot be parsed, or that does not balance its own list
    environments, keeps the legacy path with its files exactly as they were,
    rather than being left half-tagged and structured-in-name.
    Returns the texts to use (unchanged when nothing was applied).
    """
    repaired = _close_unclosed_list_macros(template_text)
    if repaired != template_text and not _unbalanced_environments(repaired):
        messages_prefix = [
            f"{template_path.parent.name}: closed list macros the template left open before its next section"
        ]
        template_text = repaired
    else:
        messages_prefix = []
    unbalanced = _unbalanced_environments(template_text)
    if unbalanced:
        return template_text, baseinfo_text, [
            f"{template_path.parent.name}: kept on the legacy path - template.tex "
            f"leaves {', '.join(unbalanced)} unbalanced, so it does not compile "
            "as written"
        ]
    candidate_template, _, messages = sync_template_baseinfo(
        template_path,
        baseinfo_path,
        template_text,
        baseinfo_text,
        set(),
        dry_run=True,
    )
    if not messages:
        return template_text, baseinfo_text, messages_prefix
    candidate = parse_template_catalog(candidate_template)
    if candidate is None or not candidate.entries:
        return template_text, baseinfo_text, messages_prefix
    synced_template, synced_baseinfo, sync_messages = sync_template_baseinfo(
        template_path, baseinfo_path, template_text, baseinfo_text, set(),
    )
    return synced_template, synced_baseinfo, messages_prefix + sync_messages


# (template, baseinfo) paths -> (file-mtime stamp, parsed catalog). A single
# command resolves the same profile 2-3 times (structured-or-legacy check in
# handlers, then the rewrite, then cover/bootstrap), each of which used to
# re-read and re-parse from disk. Keyed by the mtimes of all four profile
# files, so any edit — including load's own on-disk auto-sync — invalidates.
_PROFILE_CATALOG_CACHE: dict[tuple[str, str], tuple[tuple, TemplateCatalog | None]] = {}


def _profile_cache_stamp(template_path: Path, baseinfo_path: Path) -> tuple:
    # mtime_ns + size, not float mtime: rapid successive writes (tests, the
    # auto-sync) can land inside float-mtime granularity and go stale.
    def _stat(path: Path) -> tuple[int, int]:
        try:
            st = path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return (-1, -1)

    return (
        _stat(template_path),
        _stat(baseinfo_path),
        _stat(template_path.parent / STRUCTURED_CONFIG_FILENAME),
        _stat(template_path.parent / STRUCTURED_GUIDANCE_FILENAME),
    )


def load_structured_profile(
    template_path: Path,
    baseinfo_path: Path,
) -> TemplateCatalog | None:
    """Load the catalog for a profile, or None if unsupported.

    A profile is structured when its template parses under the `% [category]`
    entry convention — nothing else gates it. Also picks up two optional
    per-profile files next to template.tex:
    - structured_config.json: rendering knobs (bullet budget, rewrite scope)
    - instructions.txt: free-text prompt guidance (voice, seniority). Legacy
      (non-structured) profiles also read this file, but for a full step-by-step
      LaTeX-authoring prompt instead — the two uses are mutually exclusive per
      profile since a profile is either structured or legacy, never both.

    Results are cached by file mtimes. Returns a DEEP COPY of the cached
    catalog: callers mutate render_config in place (the aggressive flags), and
    a shared instance would leak one build's mode into the next.
    """
    cache_key = (str(template_path), str(baseinfo_path))
    stamp = _profile_cache_stamp(template_path, baseinfo_path)
    cached = _PROFILE_CATALOG_CACHE.get(cache_key)
    if cached is not None and cached[0] == stamp:
        return copy.deepcopy(cached[1])

    catalog = _load_structured_profile_uncached(template_path, baseinfo_path)
    # Re-stamp after loading: the auto-sync inside may have rewritten files.
    _PROFILE_CATALOG_CACHE[cache_key] = (
        _profile_cache_stamp(template_path, baseinfo_path),
        catalog,
    )
    return copy.deepcopy(catalog)


def _load_structured_profile_uncached(
    template_path: Path,
    baseinfo_path: Path,
) -> TemplateCatalog | None:
    try:
        template_text = template_path.read_text(encoding="utf-8")
        baseinfo_text = baseinfo_path.read_text(encoding="utf-8")
    except OSError:
        return None
    catalog = parse_template_catalog(template_text)
    if catalog is None:
        # No tags at all. The auto-sync below only ever ran for a template that
        # already carried one, so a profile whose first tag was never added by
        # hand stayed on the legacy free-form path for good — which is where
        # every profile but one sat, none of them reached by any of the work
        # that has gone into this module. Seed the tags from the template's own
        # structure instead, and keep the legacy path for what genuinely cannot
        # be parsed.
        template_text, baseinfo_text, seed_messages = _seed_structured_tags(
            template_path, baseinfo_path, template_text, baseinfo_text,
        )
        for msg in seed_messages:
            print(f"[profile-sync] {msg}")
        catalog = parse_template_catalog(template_text)
        if catalog is None:
            return None

    # Auto-sync: detect entries the parser missed (no % [tag]) and fix on disk.
    parsed_titles = {entry.title for entry in catalog.entries}
    template_text, baseinfo_text, sync_messages = sync_template_baseinfo(
        template_path, baseinfo_path, template_text, baseinfo_text, parsed_titles,
    )
    if sync_messages:
        for msg in sync_messages:
            print(f"[profile-sync] {msg}")
        catalog = parse_template_catalog(template_text)
        if catalog is None:
            return None

    baseinfo_text, reconcile_messages = reconcile_baseinfo_blocks(baseinfo_path, catalog, baseinfo_text)
    for msg in reconcile_messages:
        print(f"[profile-sync] {msg}")

    catalog.skill_anchors = parse_skill_anchors(baseinfo_text)
    catalog.skill_anchor_display = parse_skill_anchor_display(baseinfo_text)
    catalog.baseinfo_blocks, catalog.baseinfo_profile = parse_baseinfo_blocks(baseinfo_text)
    for msg in drop_mismatched_baseinfo_blocks(catalog):
        print(f"[profile-sync] {msg}")

    config_path = template_path.parent / STRUCTURED_CONFIG_FILENAME
    if config_path.is_file():
        catalog.render_config = RenderConfig.from_file(config_path)

    guidance_path = template_path.parent / STRUCTURED_GUIDANCE_FILENAME
    if guidance_path.is_file():
        try:
            catalog.guidance = guidance_path.read_text(encoding="utf-8").strip()
        except OSError:
            catalog.guidance = ""

    return catalog


# ---------------------------------------------------------------------------
# Metric injection (2026-08-25)
#
# Quantified achievement is the strongest single signal in recruiter guidance,
# and the pipeline sat at ~38% of bullets carrying a figure. Permission alone
# did not move it: strong-aggressive has always allowed invented numbers and
# produced the FEWEST of them (11%), and enabling allow_invented_metrics plus
# rewriting three prompt rules shifted the corpus by ~4 points, inside sampling
# noise. Prompt text describes; a pass enforces.
#
# So this is a second batched call over exactly the bullets that came back
# without a figure — the same shape as the grounding and domain-fit audits.
# ---------------------------------------------------------------------------

#: A number needs at least this many digits to read as a claim rather than a
#: stray "3 services" that the model would have written anyway.
METRIC_INJECTION_MIN_DIGITS = 2

#: How much of the original bullet's distinctive wording must survive. The
#: failure mode for an "add a number" pass is the model quietly rewriting the
#: whole sentence and discarding the tailoring the first call produced.
METRIC_INJECTION_KEEP_RATIO = 0.7

METRIC_INJECTION_PROMPT_HEADER = (
    "You are adding one measurable outcome to each resume bullet below.\n"
    "\n"
    "Each item has:\n"
    "  id      — echo this back\n"
    "  entry   — the role or project the bullet belongs to\n"
    "  bullet  — a bullet that currently states no measurable result\n"
    "\n"
    "For each item, return the SAME bullet with a figure added.\n"
    "\n"
    "HARD RULES\n"
    "1. Keep the existing sentence. Add or adapt a short closing clause; do\n"
    "   not rewrite the bullet, do not drop its tools, and do not change what\n"
    "   the work was. A returned bullet that shares little wording with the\n"
    "   original is discarded.\n"
    "2. The figure must be modest and believable for a student or intern:\n"
    "   'cut review time 35%', 'across 4 services', 'for 200+ users',\n"
    "   'covering 60% of the code path'. NEVER '10x', never dollar amounts in\n"
    "   the millions, never a company-wide or industry-wide claim.\n"
    "3. Use the right KIND of number for the work: throughput or volume for a\n"
    "   pipeline, accuracy or error rate for a model, coverage or defect count\n"
    "   for testing, turnaround or frequency for a process, scale or headcount\n"
    "   for coordination work.\n"
    "4. It must be defensible in an interview — a number the person could\n"
    "   plausibly have observed themselves.\n"
    "5. Every figure must be DIFFERENT from every other figure you return.\n"
    "6. Keep the bullet under 260 characters and keep \\textbf{} emphasis\n"
    "   exactly as it is.\n"
    "7. Name the concrete thing the number measures. Abstraction nouns are\n"
    "   banned in the clause you add — no 'operations', 'initiatives',\n"
    "   'solutions', 'capabilities', 'efficiencies', 'business value'.\n"
    "   Wrong: 'supporting operations across 4 initiatives'.\n"
    "   Right:  'cutting deploy time from 20 minutes to 6'.\n"
    "\n"
    "Return ONLY JSON: {\"<id>\": \"<bullet with its figure>\", ...}\n"
    "\n"
    "ITEMS:\n"
)


def _has_significant_number(text: str) -> bool:
    for number in STANDALONE_NUMBER_PATTERN.findall(text.replace(",", "")):
        if len(number.replace(".", "")) >= METRIC_INJECTION_MIN_DIGITS:
            return True
    return False


def build_metric_injection_items(
    catalog: TemplateCatalog, selection: StructuredSelection
) -> tuple[list[dict], dict[int, tuple[str, int]]]:
    """Payload: at most ONE figure-less model-written bullet per entry, and
    none for an entry that already states a figure.

    Every figure-less bullet used to be sent, so this pass put an invented
    number on 696 of 1,653 bullets over 120 production builds (2026-09-14) and
    pages read as a column of "...by 25%" endings — including ones no reader
    believes ("reducing response latency by 25%" for email outreach). One
    figure per entry keeps each role quantified without that pattern. The
    bullet chosen is the model's front-loaded one, which the renderer shows
    first.
    """
    items: list[dict] = []
    id_map: dict[int, tuple[str, int]] = {}
    for entry in catalog.entries:
        provided = selection.bullets.get(entry.entry_id)
        if not provided:
            continue
        limit = min(len(provided), len(entry.bullets))
        texts = {index: " ".join(str(provided[index]).split()).strip() for index in range(limit)}
        if any(text and _has_significant_number(text) for text in texts.values()):
            continue
        preferred = [i for i in selection.bullet_order.get(entry.entry_id, []) if i in texts]
        for index in preferred + [i for i in range(limit) if i not in preferred]:
            if texts[index]:
                item_id = len(items)
                id_map[item_id] = (entry.entry_id, index)
                items.append({"id": item_id, "entry": entry.title, "bullet": texts[index]})
                break
    return items, id_map


def metric_injection_prompt(job_title: str, items: list[dict], user_directive: str = "") -> str:
    # The build's (...) directive reaches this pass too: without it, "no
    # made-up numbers" or "keep bullets short" was honoured by the main rewrite
    # and then undone here, one invented closing clause per entry.
    directive_section = _build_user_request_block(user_directive, "the JSON shape above")
    if directive_section:
        directive_section += (
            "Omit every item whose added figure would break <user_request>, and\n"
            "return {} if it rules out added figures altogether.\n"
        )
    return (
        METRIC_INJECTION_PROMPT_HEADER
        + f"Target role: {job_title}\n\n"
        + json.dumps(items, ensure_ascii=False, indent=1)
        + ("\n" + directive_section if directive_section else "")
    )


def _distinctive_tokens(text: str) -> set[str]:
    plain = re.sub(r"\\[a-zA-Z]+\{?|\}", " ", text).lower()
    return {
        token
        for token in re.findall(r"[a-z][a-z0-9+#.-]{2,}", plain)
        if token not in _LISTING_STOPWORDS
    }


def apply_metric_injection(
    selection: StructuredSelection,
    payload: dict,
    id_map: dict[int, tuple[str, int]],
    max_chars: int = MAX_BULLET_CHARS,
) -> list[str]:
    """Splice accepted rewrites into the selection. Returns per-item notes.

    Rejects anything that lost the original's wording, gained no figure, ran
    over length, or reused a figure already accepted in this pass — the guard
    against a pass that "helps" by rewriting everything.
    """
    notes: list[str] = []
    used_numbers: set[str] = set()
    for raw_id, raw_text in (payload or {}).items():
        try:
            item_id = int(raw_id)
        except (TypeError, ValueError):
            continue
        target = id_map.get(item_id)
        if target is None:
            continue
        entry_id, index = target
        bullets = selection.bullets.get(entry_id)
        if not bullets or index >= len(bullets):
            continue

        original = " ".join(str(bullets[index]).split()).strip()
        candidate = " ".join(str(raw_text or "").split()).strip()
        if not candidate or len(candidate) > max_chars:
            notes.append(f"{entry_id}[{index}]: rejected (length)")
            continue
        if not _has_significant_number(candidate):
            notes.append(f"{entry_id}[{index}]: rejected (no figure added)")
            continue

        original_tokens = _distinctive_tokens(original)
        if original_tokens:
            kept = len(original_tokens & _distinctive_tokens(candidate)) / len(
                original_tokens
            )
            if kept < METRIC_INJECTION_KEEP_RATIO:
                notes.append(f"{entry_id}[{index}]: rejected (rewrote the bullet)")
                continue

        new_numbers = {
            number
            for number in STANDALONE_NUMBER_PATTERN.findall(candidate.replace(",", ""))
            if len(number.replace(".", "")) >= METRIC_INJECTION_MIN_DIGITS
        }
        if new_numbers & used_numbers:
            notes.append(f"{entry_id}[{index}]: rejected (figure already used)")
            continue
        used_numbers |= new_numbers

        bullets[index] = candidate
        notes.append(f"{entry_id}[{index}]: metric added")
    return notes
