"""The auditor's checks: the grounding and domain-fit prompts, the items
they are sent, and how verdicts are applied (a flagged claim is repaired
before its bullet is reverted; see apply_grounding_verdicts).
"""

from __future__ import annotations

import json
import re
from typing import Any

from .catalog import StructuredSelection, TemplateCatalog, _LATEX_MARKUP_PATTERN


_GROUNDING_INTRO = (
    "You are auditing rewritten resume bullets for fabricated claims.\n"
    "\n"
    "Each item has:\n"
    '- "section": "Experience" or "Projects" (or similar) — which part of the\n'
    "  resume this entry lives in\n"
    '- "grounding": key into the Groundings map below — the candidate\'s'
    " VERIFIED background for that resume entry (the only source of truth)\n"
    '- "bullet": a rewritten bullet that will appear on the resume\n'
    "\n"
)

#: What counts as fabrication; shared by this audit, the cover-letter audit
#: and the resume auditor (resume_auditor.py).
GROUNDING_RULES = (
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
    "  not merely echo the listing's vocabulary. A tool SIMILAR or ADJACENT to\n"
    "  one the candidate has is fine and is not fabrication: PyTorch beside\n"
    "  TensorFlow, PostgreSQL beside MySQL, GitLab beside GitHub, Azure beside\n"
    "  AWS.\n"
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
)

#: How a flagged claim is reported: what kind it is, and the text repaired
#: rather than thrown away. Shared with the resume and cover auditors.
REPAIR_RULES = (
    "For every flagged claim also give:\n"
    '- "kind": "credential" (a designation, licence, certification or degree,\n'
    "  or a company the work was done at or for that the grounding never names:\n"
    "  'for Qualcomm's ASIC team' on a student project),\n"
    '  "figure" (a number or measured outcome), "named" (a named platform, tool,\n'
    "  standard or product the work could plausibly have used; one it could\n"
    '  not is "nonsense"), "audience" (who or where the work served),\n'
    '  "nonsense" (words that do not make sense together, technically or in\n'
    "  plain English: 'making recommendations to tooling requirements',\n"
    "  'automating tooling requirements'; or a tool the work could not have\n"
    "  touched, technically: AWS cloud telemetry on an assembly-language\n"
    "  robot with no network; flag these\n"
    '  even when nothing in them is invented) or "soft" (any other wording).\n'
    '- "fix": the SAME text with only the unsupported claim taken out or made\n'
    "  true to the grounding. Keep every other word, tool and figure as written;\n"
    "  add nothing new. Repair, do not reject: an empty fix is a last resort for\n"
    "  a claim that is the whole point of the text.\n"
    "\n"
)

GROUNDING_AUDIT_PROMPT_HEADER = _GROUNDING_INTRO + GROUNDING_RULES + REPAIR_RULES + (
    'Return ONLY a JSON object: {"verdicts": [{"id": <int>,'
    ' "fabricated": true|false, "phrase": "<the unsupported phrase, or empty>",'
    ' "kind": "<kind>", "fix": "<repaired text>"}]}\n'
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
_DOMAIN_FIT_INTRO = (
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
)

#: When an entry is a domain mismatch; shared with the resume auditor.
DOMAIN_FIT_RULES = (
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
)

DOMAIN_FIT_AUDIT_PROMPT_HEADER = _DOMAIN_FIT_INTRO + DOMAIN_FIT_RULES + (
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


#: The claim kinds a light mode still takes out: a designation the candidate
#: does not hold, or a number they cannot defend, is what an interviewer
#: catches, and neither is wording that does not parse ("nonsense": the
#: writer bolting listing words on, live trial 2026-11-14). Everything else a
#: light mode flags is the light fabrication it was
#: asked for. Reverting every flag took a 64-listing aggressive run from 89.8%
#: tailored to 17.7%; of those flags 32.4% were invented figures and 0.9%
#: invented credentials (triaged 2026-10-01). The auditor names the kind; this
#: used to be a set of regexes guessing it from the quoted phrase.
REPAIRED_KINDS = frozenset({"credential", "figure", "nonsense"})
CLAIM_KINDS = REPAIRED_KINDS | {"named", "audience", "soft"}

#: Strong mode fabricates on purpose, so it takes out only what does not
#: make sense ("making recommendations to tooling requirements"); an invented
#: tool, figure or credential is the licence the mode was asked for.
STRONG_REPAIRED_KINDS = frozenset({"nonsense"})


def _claim_needs_repair(
    phrase: str, kind: str, revert_only_high_risk: bool, keep_figures: bool = False,
    repaired_kinds: frozenset[str] = REPAIRED_KINDS,
) -> bool:
    """Whether a flagged claim has to come out of the bullet.

    Strict policy (revert_only_high_risk False): every flag. Light policy: the
    REPAIRED_KINDS, and a figure only while invented metrics are not allowed
    (`keep_figures`; taking out the writer's figure only for the auditor to
    add another undid its own work). No phrase, or a kind outside
    CLAIM_KINDS, means the auditor could not say what it objected to: keep the
    cautious reading, since a claim nobody can inspect is not one to wave
    through.
    """
    if not revert_only_high_risk or not phrase or kind not in CLAIM_KINDS:
        return True
    if kind == "figure" and "figure" in repaired_kinds:
        return not keep_figures
    return kind in repaired_kinds


#: A repair may drop the claim and reword around it, not write a new bullet.
MIN_FIX_KEPT_SHARE = 0.6
MAX_FIX_NEW_WORDS = 3


def _fix_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9][a-z0-9+#.-]*", _audit_text(text).lower()))


def accept_fix(original: str, phrase: str, fix: Any, max_chars: int) -> str | None:
    """The auditor's repaired text, when it is a repair and not a rewrite.

    It must leave out the flagged phrase, keep MIN_FIX_KEPT_SHARE of the rest
    of the original's words, add at most MAX_FIX_NEW_WORDS words of its own,
    fit the length, and keep its markup balanced. These are checks on the
    edit, not on what the text means; the auditor already judged that.
    """
    text = " ".join(str(fix or "").split()).strip()
    if not text or len(text) > max_chars or text.count("{") != text.count("}"):
        return None
    if phrase and _phrase_in_bullet(phrase, text):
        return None
    rest = _fix_tokens(original) - _fix_tokens(phrase)
    fixed = _fix_tokens(text)
    if rest and len(rest & fixed) < MIN_FIX_KEPT_SHARE * len(rest):
        return None
    if len(fixed - _fix_tokens(original)) > MAX_FIX_NEW_WORDS:
        return None
    return text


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
    keep_figures: bool = False,
    max_chars: int = 0,
    repaired_kinds: frozenset[str] = REPAIRED_KINDS,
) -> list[str]:
    """Blank out bullets the judge flagged so they render canonical.

    Returns "entry_id[index]: ungrounded domain claim '<phrase>'" reasons for
    the bullets actually reverted. Malformed verdicts (bad ids, missing fields,
    wrong types) are ignored — the audit must never be able to break a build.

    A claim that has to come out (see _claim_needs_repair) is repaired before
    the bullet is reverted: the auditor's `fix` when it passes accept_fix,
    else the final clause holding the claim is cut, and only then does the
    bullet render its canonical. With `revert_only_high_risk`, claims outside
    the repaired kinds are left standing and appended to `observed` instead.
    They are recorded rather than dropped: a claim the pipeline decided to allow should still be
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

        def note(outcome: str, entry_id: str = entry_id, index: int = index, detail: str = detail) -> str:
            # Not str.format: the phrase carries LaTeX braces (\textbf{AutoCAD}).
            return f"{entry_id}[{index}]: {outcome}{detail}"
        kind = str(verdict.get("kind") or "").strip().lower()
        if not _claim_needs_repair(phrase, kind, revert_only_high_risk, keep_figures, repaired_kinds):
            if observed is not None:
                observed.append(note("allowed light fabrication"))
            continue
        bullet = str(provided[index])
        fixed = accept_fix(bullet, full_phrase, verdict.get("fix"), max_chars or 2 * len(bullet))
        if fixed is not None:
            provided[index] = fixed
            if observed is not None:
                observed.append(note("repaired ungrounded claim"))
            continue
        trimmed = _cut_flagged_final_clause(bullet, full_phrase)
        if trimmed is not None:
            provided[index] = trimmed
            if observed is not None:
                observed.append(note("trimmed ungrounded clause"))
            continue
        provided[index] = ""
        flagged.append(note("ungrounded domain claim"))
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
