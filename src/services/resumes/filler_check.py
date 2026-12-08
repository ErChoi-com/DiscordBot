"""The filler check: part of the auditor's reply, it reads the writer's
finished bullets and returns each padded one with the padding deleted.

The writer bolts the listing's vocabulary onto real work ("to ensure DevOps
compliance" on a fall-detection device, "demonstrating critical thinking and
problem-solving"), and a regex only catches the shapes someone wrote down.
A reader catches the rest, and judging what is padding is left to it.

Code checks only what a reader cannot be trusted to keep, and nothing about
wording: the trimmed bullet is the original with words deleted (same words,
same order), it keeps every figure, its LaTeX stays valid (braces balance,
special characters escaped), and it keeps most of
the bullet. Anything else and the original stays.
"""

from __future__ import annotations

import re
from typing import Any

#: What a bullet must keep after its cuts, as a share of its visible
#: characters. Padding is a closing clause or two; a cut past this is the
#: reader disagreeing with the work itself, which is not its job.
MIN_KEPT_SHARE = 0.55

_MARKUP = re.compile(r"\\[a-zA-Z]+\{([^{}]*)\}")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_UNESCAPED = re.compile(r"(?<!\\)[&%$#_]")
_BOLD = re.compile(r"\\textbf\{([^{}]*)\}")

#: What is filler and what must stay; the resume auditor's filler check.
FILLER_RULES = (
    "CUT a clause when it is:\n"
    "1. Soft-skill padding: 'demonstrating critical thinking and\n"
    "   problem-solving', 'fostering collaboration', 'showcasing attention\n"
    "   to detail'.\n"
    "2. Job-ad vocabulary attached to work it has nothing to do with:\n"
    "   'to ensure DevOps compliance' on a medical device project,\n"
    "   'applying Agile principles to manage task execution' on a solo\n"
    "   scheduler, 'enhancing SDLC practices and DevOps methodologies'.\n"
    "3. Vague purpose with no content: 'for robust system operation',\n"
    "   'ensuring accurate implementation', 'to enhance decision support'.\n"
    "4. A claim that makes no sense for the entry: 'patient-facing frontend\n"
    "   applications' for a wearable sensor circuit.\n"
    "5. A closing purpose clause in the LISTING's words that the entry's facts\n"
    "   never mention: '..., demonstrating strong communication and\n"
    "   organization skills', '... to support vendor qualification reviews'.\n"
    "6. A formula repeated down the page: when more than a third of the\n"
    "   bullets end ', <verb>ing <thing> by N%', tack on 'across N <things>'\n"
    "   or 'for N+ users', or open 'For the <team>,', cut that ending, count\n"
    "   or opener from the weakest ones and leave the rest. Also cut a figure\n"
    "   that measures nothing the work has ('for 150+ users' on a circuit\n"
    "   board). An entry should keep one figure.\n"
    "7. A listing term wedged into a phrase where the work never used it.\n"
    "   Delete just the term or its short phrase: 'built DevOps automated test\n"
    "   scripts' on microcontroller bring-up -> 'built automated test\n"
    "   scripts'; 'applying object-oriented design principles to structure'\n"
    "   a VHDL CPU -> 'to structure'. A named tool is not this (see KEEP).\n"
    "8. The same listing term that is not a tool (a standard, methodology or\n"
    "   buzzword: AODA, Scrum, agile) in more than two bullets on the page:\n"
    "   cut it, with its short phrase, from all but the two that use it best.\n"
    "   A named tool the entry facts never mention, in more than three\n"
    "   bullets: cut its short phrase ('using Postman') from all but three.\n"
    "\n"
    "KEEP everything else. In particular keep:\n"
    "- every figure the facts state, and every other figure outside rule 6;\n"
    "- named tools, languages and hardware, including ones similar or adjacent\n"
    "  to what the facts show (PyTorch beside TensorFlow, GitLab beside GitHub);\n"
    "- clauses that say what the work did or produced, even if plain;\n"
    "- clauses that say what the work was FOR, WHERE it ran or WHAT KIND it\n"
    "  was when the facts say so: 'for rehabilitation applications' on a rehab\n"
    "  device, 'within the wearable device design', the filter types of an\n"
    "  equalizer, 'during the build phase'. Plain context is not filler.\n"
    "Padding is wording that would fit ANY bullet on ANY resume; detail is\n"
    "wording that only fits this entry. Most bullets need no cut. When\n"
    "unsure, keep.\n"
    "\n"
)

def entry_facts(catalog: Any) -> dict[str, str]:
    """Each entry's own facts: its canonical bullets, header and baseinfo block."""
    facts: dict[str, str] = {}
    for entry in catalog.entries:
        background = " ".join(catalog.baseinfo_blocks.get(tag, "") for tag in entry.categories)
        facts[entry.entry_id] = " ".join(f"{' '.join(entry.bullets)} {entry.header} {background}".split())
    return facts


def build_filler_check_items(catalog: Any, selection: Any) -> tuple[list[dict], dict[int, tuple[str, int]]]:
    """One item per non-empty bullet the selection will render from."""
    items: list[dict] = []
    id_map: dict[int, tuple[str, int]] = {}
    all_facts = entry_facts(catalog)
    for entry in catalog.entries:
        provided = selection.bullets.get(entry.entry_id)
        if not provided:
            continue
        facts = all_facts[entry.entry_id][:900]
        for index, raw in enumerate(provided[: len(entry.bullets)]):
            text = " ".join(str(raw).split()).strip()
            if not text:
                continue
            item_id = len(items)
            id_map[item_id] = (entry.entry_id, index)
            items.append({"id": item_id, "entry": entry.title, "facts": facts, "bullet": text})
    return items, id_map


def _visible(text: str) -> str:
    return " ".join(_MARKUP.sub(r"\1", text).split())


def _words(text: str) -> list[str]:
    """Lowercased words of the visible text, LaTeX escapes and punctuation dropped."""
    return re.findall(r"[a-z0-9+#]+(?:[.'-][a-z0-9+#]+)*", _visible(text).replace("\\", "").lower())


def _deleted_words(original: str, trimmed: str) -> list[str] | None:
    """The words `trimmed` dropped from `original`, or None when `trimmed`
    is not `original` with words deleted (a word added, changed or moved)."""
    kept = iter(_words(trimmed))
    want = next(kept, None)
    dropped: list[str] = []
    for word in _words(original):
        if word == want:
            want = next(kept, None)
        else:
            dropped.append(word)
    return dropped if want is None else None


def _has_figure(text: str) -> bool:
    return bool(_NUMBER.search(_visible(text).replace(",", "")))


def _only_figure_lost(bullets: list[str], index: int, original: str, trimmed: str) -> bool:
    """True when the trim takes the last figure off the entry."""
    if not _has_figure(original) or _has_figure(trimmed):
        return False
    return not any(_has_figure(str(b)) for i, b in enumerate(bullets) if i != index)


def _refusal(original: str, trimmed: str, facts: str | None) -> str | None:
    """Why `trimmed` cannot replace `original`, or None when it can. `facts`
    (the entry's own) limits the bolded-term check to terms they name."""
    if trimmed.count("{") - trimmed.count("\\{") != trimmed.count("}") - trimmed.count("\\}"):
        return "unbalanced braces"
    dropped = _deleted_words(original, trimmed)
    if dropped is None:
        return "reworded, not trimmed"
    if not dropped:
        return "nothing removed"
    lost = set(_NUMBER.findall(_visible(original).replace(",", ""))) - set(
        _NUMBER.findall(_visible(trimmed).replace(",", "")))
    if facts is not None:
        # Only the entry's real figures are kept back. An invented one may go
        # when it is the formula rule 6 names: wide_a5 build 22 put 'across N
        # <things>' on every bullet, and refusing those trims kept them all.
        lost &= set(_NUMBER.findall(_visible(facts).replace(",", "")))
    if lost:
        return f"drops the figure {sorted(lost)[0]}"
    # A bolded term from the entry's facts is the candidate's real keyword
    # ("in \textbf{Linux} environments" cut as padding, trial 2026-11-14): the
    # bold may go, the words stay. One the writer brought in from the listing
    # ("using \textbf{Excel} data sheets for component architecture") may go.
    kept = set(_words(trimmed))
    fact_words = set(_words(facts)) if facts is not None else None
    for term in _BOLD.findall(original):
        words = set(_words(term))
        if fact_words is not None and not words <= fact_words:
            continue
        if not words <= kept:
            return f"drops {_visible(term)}"
    if len(_visible(trimmed)) < MIN_KEPT_SHARE * len(_visible(original)):
        return "would cut most of the bullet"
    return None


def _escaped(text: str) -> str:
    """`text` with LaTeX's special characters escaped: the reader writes "35%"
    for "35\\%" (trial 2026-11-14), which would not compile."""
    return _UNESCAPED.sub(lambda match: "\\" + match.group(0), text)


def _carry_figure(base: str, figured: str, trimmed: str) -> str:
    """`trimmed` with the closing figure clause the same reply added to `base`.

    The reader trims the bullet it was shown, so a figure it added in the
    same reply (", supporting 4 core services.") is missing from its trim.
    Only a figure appended at the end is carried; anything else returns
    `trimmed` as it is and the checks judge it.
    """
    stem = base.rstrip(" .!")
    if base == figured or not figured.startswith(stem) or _deleted_words(base, trimmed) is None:
        return trimmed
    return trimmed.rstrip(" .!") + figured[len(stem):]


def apply_filler_trims(
    selection: Any,
    trims: dict[int, tuple[str, Any]],
    id_map: dict[int, tuple[str, int]],
    shown: dict[str, list[str]] | None = None,
    facts: dict[str, str] | None = None,
) -> list[str]:
    """Replace each bullet with its trimmed text, item id -> (trimmed, why),
    where the trim passes the checks; one note per trim that changes words.
    `shown` is the bullets as the reader saw them, before figures were added;
    `facts` (entry_facts) lets a bolded term the facts never name be cut,
    without it every bolded term stays."""
    notes: list[str] = []
    for item_id, (trimmed, why) in trims.items():
        key = id_map.get(item_id)
        if key is None:
            continue
        entry_id, index = key
        bullets = selection.bullets.get(entry_id)
        if not bullets or index >= len(bullets):
            continue
        original = " ".join(str(bullets[index]).split()).strip()
        trimmed = _escaped(" ".join(str(trimmed).split()).strip())
        label = f"{entry_id}[{index}]"
        if not trimmed or trimmed == original:
            continue
        before = (shown or {}).get(entry_id) or []
        if index < len(before):
            trimmed = _carry_figure(" ".join(str(before[index]).split()), original, trimmed)
        refusal = _refusal(original, trimmed, None if facts is None else facts.get(entry_id, ""))
        if refusal == "nothing removed":
            # An echo with a comma moved: the reader found no filler.
            continue
        if not refusal and _only_figure_lost(bullets, index, original, trimmed):
            # Rule 6 may thin a figure formula, not leave a role unquantified:
            # with invented figures cuttable, 13 of 117 aggressive entries
            # (wide_a7) ended with none, some cut as "unsubstantiated".
            refusal = "drops the entry's only figure"
        if refusal:
            notes.append(f"{label}: kept ({refusal})")
            continue
        removed = " ".join(_deleted_words(original, trimmed) or [])
        bullets[index] = trimmed
        why = " ".join(str(why or "").split())[:40]
        notes.append(f"{label}: cut {removed[:60]!r}" + (f" ({why})" if why else ""))
    return notes
