"""The structured resume's data model: render limits and patterns shared by
every stage, RenderConfig (and the effective config a mode resolves to), and
the catalog, selection and report dataclasses.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path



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
    # Missed on a tutor posting written in the present tense (ern6-1119):
    # "Expand automated test coverage", "Ship production features", "Deliver
    # instruction", "Architect a low-latency pipeline", "Host a live instance".
    "expand": "Expanded", "ship": "Shipped", "deliver": "Delivered",
    "architect": "Architected", "host": "Hosted", "release": "Released",
    "launch": "Launched", "publish": "Published", "establish": "Established",
    "streamline": "Streamlined", "scale": "Scaled", "improve": "Improved",
    "reduce": "Reduced", "increase": "Increased", "enhance": "Enhanced",
    "coach": "Coached", "mentor": "Mentored", "train": "Trained",
    "instruct": "Instructed", "facilitate": "Facilitated", "define": "Defined",
    "conduct": "Conducted", "perform": "Performed", "execute": "Executed",
    "ensure": "Ensured", "enable": "Enabled", "communicate": "Communicated",
    "evaluate": "Evaluated", "assess": "Assessed", "investigate": "Investigated",
    "plan": "Planned", "contribute": "Contributed",
    "assist": "Assisted", "provide": "Provided", "produce": "Produced",
    "generate": "Generated", "prepare": "Prepared", "resolve": "Resolved",
    "troubleshoot": "Troubleshot", "diagnose": "Diagnosed", "verify": "Verified",
    "audit": "Audited", "inspect": "Inspected", "measure": "Measured",
    "calibrate": "Calibrated", "assemble": "Assembled", "fabricate": "Fabricated",
    "connect": "Connected", "author": "Authored", "visualize": "Visualized",
    "refine": "Refined", "tune": "Tuned", "secure": "Secured",
    "containerize": "Containerized", "orchestrate": "Orchestrated",
    "accelerate": "Accelerated", "cut": "Cut", "set": "Set", "keep": "Kept",
    "win": "Won", "find": "Found", "elicit": "Elicited", "gather": "Gathered",
    "partner": "Partnered", "schedule": "Scheduled",
    "oversee": "Oversaw", "spearhead": "Spearheaded", "own": "Owned",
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
