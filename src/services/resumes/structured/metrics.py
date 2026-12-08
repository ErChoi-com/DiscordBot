"""Metric injection: the items and prompt for adding a figure to bullets
that lack one, and the guards an added figure must pass.
"""

from __future__ import annotations

import json
import re

from .catalog import MAX_BULLET_CHARS, STANDALONE_NUMBER_PATTERN, StructuredSelection, TemplateCatalog
from .jd_text import _LISTING_STOPWORDS
from .prompt import _build_user_request_block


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


_METRIC_INTRO = (
    "You are adding one measurable outcome to each resume bullet below.\n"
    "\n"
    "Each item has:\n"
    "  id      — echo this back\n"
    "  entry   — the role or project the bullet belongs to\n"
    "  bullet  — a bullet that currently states no measurable result\n"
    "\n"
    "For each item, return the SAME bullet with a figure added.\n"
    "\n"
)

#: What an added figure must be; shared with the resume auditor.
METRIC_RULES = (
    "HARD RULES\n"
    "1. Keep the existing sentence. Add or adapt a short closing clause; do\n"
    "   not rewrite the bullet, do not drop its tools, and do not change what\n"
    "   the work was. A returned bullet that shares little wording with the\n"
    "   original is discarded.\n"
    "2. The figure must be modest and believable for a student or intern:\n"
    "   prefer a count or a unit to a percentage, and measure something the\n"
    "   work really has (no 'users' for a board, a study project or an\n"
    "   internal tool). A page of '...by 25%', 'across N <things>' or\n"
    "   'for N+ users' endings reads as generated. NEVER '10x', never dollar amounts in\n"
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
)

METRIC_INJECTION_PROMPT_HEADER = _METRIC_INTRO + METRIC_RULES + (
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
    catalog: TemplateCatalog, selection: StructuredSelection, *, every_bullet: bool = False
) -> tuple[list[dict], dict[int, tuple[str, int]]]:
    """Payload: at most ONE figure-less model-written bullet per entry, and
    none for an entry that already states a figure. With `every_bullet` all
    of an eligible entry's bullets are offered and the auditor picks the one
    a figure suits; apply_metric_injection still accepts one per entry.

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
        # Any number already there is the entry's figure: '3 PCB revisions'
        # is too small to count as an added figure but enough not to need one.
        if any(text and STANDALONE_NUMBER_PATTERN.search(text) for text in texts.values()):
            continue
        preferred = [i for i in selection.bullet_order.get(entry.entry_id, []) if i in texts]
        for index in preferred + [i for i in range(limit) if i not in preferred]:
            if texts[index]:
                item_id = len(items)
                id_map[item_id] = (entry.entry_id, index)
                items.append({"id": item_id, "entry": entry.title, "bullet": texts[index]})
                if not every_bullet:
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
    over length, reused a figure already accepted in this pass, or would be a
    second figure in one entry — the guard against a pass that "helps" by
    rewriting everything.
    """
    notes: list[str] = []
    used_numbers: set[str] = set()
    figured_entries: set[str] = set()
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
        if entry_id in figured_entries:
            notes.append(f"{entry_id}[{index}]: rejected (entry already given a figure)")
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
        figured_entries.add(entry_id)

        bullets[index] = candidate
        notes.append(f"{entry_id}[{index}]: metric added")
    return notes
