"""The wording check: part of the auditor's reply, it returns a rewritten
bullet with the words that make it read badly fixed.

The filler check can only delete, and the validators only catch shapes
someone wrote down. What was left on the page in trial ern8-1119
(2026-11-19) needs a word changed, not removed: "Optimized Playwright test
coverage by 25%" (coverage is expanded, not optimized), "reserve testing
workers for interactive tasks" (the workers are not testing anything),
"to isolate failing sources and ensured consistent reliability" (two verb
forms in one list).

A reader judges what reads badly. Code keeps the fix from becoming a new
rewrite: it changes only a rewritten bullet, brings in no word the bullet
or the entry's own facts lack (bar grammar and a few plain verbs), keeps
every figure and bolded term and which way each figure moves, keeps most
of the words, and passes the same validator the writer's bullets do.
Anything else and the bullet stays as it was.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .filler_check import _BOLD, _NUMBER, _deleted_words, _escaped, _visible, _words
from .structured.bullet_text import validate_tailored_bullet

#: Share of the bullet's words the fix must keep, in order. A fix changes a
#: few words; past this it is a second rewrite, which is the writer's job.
MIN_KEPT_WORDS = 0.7

#: Visible-length bounds against the bullet the fix replaces.
MIN_LENGTH_SHARE = 0.6
MAX_LENGTH_SHARE = 1.15

#: Words a fix may bring in that neither the bullet nor the facts name: they
#: carry grammar, or are plain verbs that claim nothing on their own. No verb
#: here says which way a number moves (see _DIRECTION).
_GLUE = frozenset(
    "a an the and or but nor so to of in on at by for from with into onto via "
    "its their it this that these those which who whose while as than then "
    "each every both all per over under through across within between "
    "built build wrote write added add ran run kept keep used use made make "
    "wired wire tested test measured measure showed show shipped ship set".split()
)

#: Stems that say a figure went up or down. A fix may not bring one in on a
#: bullet with a figure unless its canonical says it: "increasing execution
#: by 40%" and "cutting execution time by 40%" are opposite claims with the
#: same numbers.
_DIRECTION = re.compile(
    r"^(?:accelerat|increas|boost|rais|grew|grow|expand|amplif|elevat|improv|doubl|tripl"
    r"|cut|cutt|reduc|lower|trim|decreas|shrank|shrunk|halv|drop|slash|faster|slower)")

#: What reads badly and how to fix it; the auditor's wording check.
WORDING_RULES = (
    "FIX a bullet only for one of these:\n"
    "1. A verb that does not fit its object.\n"
    "2. A modifier on the wrong noun.\n"
    "3. Verbs in mixed forms in one list.\n"
    "4. A word that is wrong for the work its grounding describes, where the\n"
    "   grounding has the right word.\n"
    "5. A thing said to do what it cannot: a language that 'backs' features,\n"
    "   a container that 'ships' them, a count in the wrong unit.\n"
    "6. A sentence that does not end: a trailing 'and.', 'while.' or a list\n"
    "   missing its last item.\n"
    "<examples>\n"
    "<example>'Released production React features backed by TypeScript and\n"
    "RESTful APIs' -> 'Released production React and TypeScript features backed\n"
    "by RESTful APIs' (rule 5)</example>\n"
    "<example>'Designed an LLM pipeline for deterministic LaTeX rendering,\n"
    "preventing malformed content in compiled PDFs and.' -> 'Designed an LLM\n"
    "pipeline for deterministic LaTeX rendering, preventing malformed content\n"
    "in compiled PDFs.' (rule 6)</example>\n"
    "<example>'Optimized Playwright test coverage by 25%' -> 'Expanded Playwright\n"
    "test coverage by 25%' (rule 1: coverage is expanded)</example>\n"
    "<example>'a priority scheduler to reserve testing workers for interactive\n"
    "tasks' -> 'a priority scheduler to reserve workers for interactive tasks'\n"
    "(rule 2: the workers test nothing)</example>\n"
    "<example>'Implemented circuit breakers to isolate failing sources and\n"
    "ensured stable operation' -> 'Implemented circuit breakers to isolate\n"
    "failing sources and ensure stable operation' (rule 3)</example>\n"
    "<example>'Engineered a bare-metal Rust kernel' where the grounding says\n"
    "'Wrote a bare-metal x86-64 kernel' -> 'Wrote a bare-metal Rust kernel'\n"
    "(rule 4)</example>\n"
    "</examples>\n"
    "HOW to fix:\n"
    "- Change the fewest words that fix it, and keep the rest in its order.\n"
    "- Take every word you add from the bullet itself or from its entry in\n"
    "  <groundings>. Add no tool, figure, claim or adjective of your own.\n"
    "- Keep every figure and every \\textbf{...} term exactly as written, and\n"
    "  never change whether a figure went up or down.\n"
    "- A bullet that needs more than a few words changed: leave it.\n"
    "Most bullets read fine and need nothing; restyling a clean bullet is a\n"
    "mistake. A bullet with one of the defects above is not clean: fix it.\n"
    "\n"
)


def _stems(words: list[str]) -> set[str]:
    return {word[:5] for word in words}


def _figures(text: str) -> Counter[str]:
    return Counter(_NUMBER.findall(_visible(text).replace(",", "")))


def _kept_share(original: list[str], fixed: list[str]) -> float:
    """Share of `original`'s words that `fixed` keeps in order (longest
    common subsequence over the word lists)."""
    if not original:
        return 0.0
    row = [0] * (len(fixed) + 1)
    for word in original:
        diagonal = 0
        for j, other in enumerate(fixed, start=1):
            above = row[j]
            row[j] = diagonal + 1 if word == other else max(row[j], row[j - 1])
            diagonal = above
    return row[-1] / len(original)


def wording_refusal(original: str, fixed: str, facts: str, canonical: str = "") -> str | None:
    """Why `fixed` cannot replace `original`, or None when it can. `facts`
    is the entry's own text (entry_facts), the source of new words;
    `canonical` the bullet's own original, which licenses a direction word."""
    if fixed.count("{") - fixed.count("\\{") != fixed.count("}") - fixed.count("\\}"):
        return "unbalanced braces"
    before, after = _words(original), _words(fixed)
    if before == after:
        return "nothing changed"
    if _figures(original) != _figures(fixed):
        return "changes a figure"
    # A bolded term the facts name is the candidate's keyword and stays. One
    # the writer brought in from the listing may go: "Automated the
    # traceability of 369,000+ job postings" (ern9-1119) relabels a scraper.
    kept, fact_words = set(after), set(_words(facts))
    for term in _BOLD.findall(original):
        words = set(_words(term))
        if words <= fact_words and not words <= kept:
            return f"drops {_visible(term)}"
    had = _stems(before)
    if _figures(original):
        licensed = had | _stems(_words(canonical))
        turned = [w for w in after if _DIRECTION.match(w) and w[:5] not in licensed]
        if turned:
            return f"changes which way a figure moves ('{turned[0]}')"
    known = had | _stems(_words(facts))
    new = [w for w in after if w not in _GLUE and w[:5] not in known and not w.isdigit()]
    if new:
        return f"brings in '{new[0]}'"
    if _kept_share(before, after) < MIN_KEPT_WORDS:
        return "rewords most of the bullet"
    share = len(_visible(fixed)) / max(1, len(_visible(original)))
    if not MIN_LENGTH_SHARE <= share <= MAX_LENGTH_SHARE:
        return "changes the bullet's length too much"
    return None


def _undoes_trim(shown: str, current: str, fixed: str) -> str | None:
    """When the filler check trimmed the bullet after the auditor saw it:
    None if `fixed` keeps those cuts, else why not. A bullet another check
    changed in some other way (a figure added) cannot take the fix."""
    if current == shown:
        return None
    deleted = _deleted_words(shown, current)
    if deleted is None:
        return "the bullet changed after the auditor saw it"
    still = set(_words(current))
    back = [w for w in deleted if w not in _GLUE and w not in still and w in set(_words(fixed))]
    return f"puts back the cut '{back[0]}'" if back else None


def apply_wording_fixes(
    selection: Any,
    fixes: dict[int, str],
    id_map: dict[int, tuple[str, int]],
    shown: dict[int, str],
    canonicals: dict[tuple[str, int], str],
    facts: dict[str, str],
) -> list[str]:
    """Replace each bullet with its fix, item id -> fixed text, where the fix
    passes the checks; `shown` is each item's text as the auditor saw it.
    One note per fix tried."""
    notes: list[str] = []
    for item_id, raw in fixes.items():
        key = id_map.get(item_id)
        if key is None or key not in canonicals or item_id not in shown:
            continue
        entry_id, index = key
        bullets = selection.bullets.get(entry_id)
        if not bullets or index >= len(bullets):
            continue
        current = " ".join(str(bullets[index]).split()).strip()
        fixed = _escaped(" ".join(str(raw).split()).strip())
        if not current or not fixed or fixed == current:
            continue
        label = f"{entry_id}[{index}]"
        entry_facts = facts.get(entry_id, "")
        refusal = _undoes_trim(shown[item_id], current, fixed) or wording_refusal(
            current, fixed, entry_facts, canonicals[key])
        if refusal == "nothing changed":
            continue
        if refusal is None:
            accepted, reason = validate_tailored_bullet(fixed, canonicals[key], entry_context=entry_facts)
            if accepted is None:
                refusal = f"rejected: {reason}"
            else:
                fixed = accepted
        if refusal:
            notes.append(f"{label}: wording kept ({refusal})")
            continue
        bullets[index] = fixed
        changed = " ".join(w for w in _words(fixed) if w not in set(_words(current)))
        notes.append(f"{label}: wording fixed ({changed[:50]!r})")
    return notes
