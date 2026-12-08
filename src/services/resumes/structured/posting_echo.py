"""Posting words echoed down the page.

The prompt asks for the listing's language wherever it truthfully fits, and
Gemini answers by appending the same posting word to bullet after bullet:
"for robust infrastructure communication", "within the core infrastructure",
"for reliable platform operation" on four of one page's twelve bullets
(gem-bold-1119, an infrastructure posting), "with high attention to detail"
four times on a tutor posting (wa_live). The cross-bullet guards in
consistency.py cannot see these: their phrases need two words of 4+ letters
and their stems a word of 10+.

The middle ground kept here: what a bullet says is never touched, however
much posting language it uses ("Executed end-to-end testing" on a QA posting
is the job). Only a tacked-on tail counts ("..., ensuring reliable platform
operation", "... with high attention to detail"): a posting word the
candidate's own bullets never use may ride in one such tail per page, two when
it is the posting's core (its title, or said three or more times). Past that
the tail is cut; the rewrite goes back to canonical only when the cut is
impossible and the word is two tails past the limit.

Tried first (2026-11-19, replays of gem-bold-1119, gem-flash-1118, wa_live):
counting every use reverted eight rewrites on one run, "testing" on a QA
posting among them; exempting core words outright left five platform /
infrastructure tails on one twelve-bullet page.
"""
from __future__ import annotations

import re

from .catalog import LATEX_COMMAND_PATTERN
from .jd_tools import _CURATED_LOWER
from .skills import skill_family

MAX_ECHO_BULLETS = 1
MAX_CORE_ECHO_BULLETS = 2
REVERT_PAST_LIMIT = 2

# Words every posting and every bullet share; an echo of one of these says
# nothing about the posting.
_COMMON = frozenset("""
about above across after again against along also among their there these those
through under using where which while within without would could should other
years year experience ability skills skill strong including include ensure ensuring
based support supporting provide providing work working team teams build built
project projects system systems design designed develop developed development
""".split())

# Where a tacked-on clause starts: "..., ensuring X", "... for Y", "... within Z".
_CLAUSE_START = re.compile(
    r",?\s(?:for|within|across|to ensure|ensuring|enabling|supporting|"
    r"crucial for|in support of|while|"
    r"with (?:high |great |strong |meticulous )?attention)\s"
)
_WORD = re.compile(r"[a-z][a-z-]{4,}")


def _words(text: str) -> list[str]:
    plain = LATEX_COMMAND_PATTERN.sub(" ", text or "").lower()
    return _WORD.findall(plain)


def _key(word: str) -> str:
    return word[:-1] if word.endswith("s") else word


def _in_tail(text: str, word: str) -> bool:
    """Whether `word` sits in a clause tacked onto the bullet's end ("...,
    ensuring reliable platform operation") rather than in what it says."""
    lowered = text.lower()
    found = list(re.finditer(rf"(?<![a-z]){re.escape(word)}", lowered))
    return bool(found) and any(_CLAUSE_START.finditer(lowered, 0, found[-1].start()))


_DANGLING_JOIN = re.compile(r"[\s,;]+(?:and|or|but|while|thus|thereby|as well as)$", re.IGNORECASE)


def _cut_clause(text: str, word: str) -> str | None:
    """`text` without the trailing clause that carries `word`, or None when
    the cut would take a figure or a bold, or leave too little of a bullet."""
    lowered = text.lower()
    found = list(re.finditer(rf"(?<![a-z]){re.escape(word)}", lowered))
    if not found:
        return None
    at = found[-1].start()
    starts = [m.start() for m in _CLAUSE_START.finditer(lowered, 0, at)]
    if not starts:
        return None
    head, tail = text[:starts[-1]].rstrip(" ,;"), text[starts[-1]:]
    # "... in compiled PDFs and ensuring quality." cut at "ensuring" left
    # "... in compiled PDFs and." (trial ern9-1119): the joining word goes too.
    head = _DANGLING_JOIN.sub("", head).rstrip(" ,;")
    if re.search(r"\d|\\textbf", tail) or len(head) < max(40, 0.55 * len(text)):
        return None
    return head + "."


_FOREIGN_WORD = re.compile(r"[^\W\d_]*[^\x00-\x7f\W][^\W\d_]*")
_PARENTHETICAL = re.compile(r"\s*\([^()]*\)")


def _drop_foreign_copy(text: str, canonical: str, own: set[str]) -> str | None:
    """An English bullet with the posting's French pasted in ("(Amélioration
    continue)", "Instructions Opérationnelles", gem-echo-1119): the
    parenthetical holding it goes; otherwise None, the rewrite cannot stay.
    Returns `text` when there is nothing foreign, or the bullet is not English."""
    if _FOREIGN_WORD.search(canonical):
        return text  # the candidate writes in that language; not a copy
    foreign = [w for w in _FOREIGN_WORD.findall(text) if w.lower() not in own]
    if not foreign:
        return text
    kept = _PARENTHETICAL.sub(
        lambda m: "" if _FOREIGN_WORD.search(m.group()) else m.group(), text)
    return None if _FOREIGN_WORD.search(kept) else kept


def _lower_posting_capitals(text: str, posting_lower: set[str], own: set[str]) -> str:
    """"an embedded Infrastructure Platform" (gem-echo-1119): posting words
    capitalised mid-sentence as if they named a product. A word the posting
    itself writes in lower case, and the candidate never uses, is lowered."""
    def lower(m: re.Match[str]) -> str:
        word = m.group()
        if word.lower() in posting_lower and _key(word.lower()) not in own:
            return word.lower()
        return word
    return re.sub(r"(?<=[a-z,;] )[A-Z][a-z]{3,}(?![a-zA-Z])", lower, text)


def trim_posting_echoes(
    ordered_keys: list[tuple[str, int]],
    canonicals: dict[tuple[str, int], str],
    resolved: dict[tuple[str, int], str],
    tailored: dict[tuple[str, int], bool],
    jd_text: str,
    *,
    max_bullets: int = MAX_ECHO_BULLETS,
) -> list[str]:
    """Cut, or revert, rewritten bullets past the limit that echo the same
    posting word. Mutates `resolved`/`tailored`; returns report reasons."""
    counts: dict[str, int] = {}
    for word in _words(jd_text):
        counts[_key(word)] = counts.get(_key(word), 0) + 1
    posting = set(counts) - _COMMON
    if not posting:
        return []
    title = re.search(r"Title:\s*([^\n]*)", jd_text or "")
    core = {_key(w) for w in _words(title.group(1) if title else "")}
    core |= {w for w, n in counts.items() if n >= 3}
    # The candidate's own vocabulary is not an echo, wherever it appears.
    own = {_key(w) for key in ordered_keys for w in _words(canonicals[key])}
    own_words = {w.lower() for key in ordered_keys for w in _FOREIGN_WORD.findall(canonicals[key])}
    posting_lower = set(re.findall(r"(?<![A-Za-z])[a-z]{4,}(?![A-Za-z])", jd_text or ""))
    # A title is Title Case: "Infrastructure Engineer" names no product. A tool
    # in the title ("Developer - Kafka") keeps its capital when the vocabulary
    # knows it, or the candidate's own bullets name it (`own`, checked below).
    posting_lower |= {w.lower() for w in re.findall(r"[A-Za-z]{4,}", title.group(1) if title else "")
                      if skill_family(w.lower()) is None and w.lower() not in _CURATED_LOWER}
    reasons: list[str] = []
    uses: dict[str, int] = {}
    for key in ordered_keys:
        if not tailored.get(key):
            continue
        kept = _drop_foreign_copy(resolved[key], canonicals[key], own_words)
        if kept is None:
            resolved[key] = canonicals[key]
            tailored[key] = False
            reasons.append(f"{key[0]}[{key[1]}]: reverted, it pasted the posting's own-language words")
            continue
        if kept != resolved[key]:
            reasons.append(f"{key[0]}[{key[1]}]: dropped a parenthetical copied from the posting")
        resolved[key] = _lower_posting_capitals(kept, posting_lower, own)
        echoed = [w for w in dict.fromkeys(_words(resolved[key]))
                  if _key(w) in posting and _key(w) not in own and _key(w) not in _COMMON
                  and _in_tail(resolved[key], w)]
        for word in echoed:
            uses[_key(word)] = uses.get(_key(word), 0) + 1
            limit = MAX_CORE_ECHO_BULLETS if _key(word) in core else max_bullets
            if uses[_key(word)] <= limit:
                continue
            cut = _cut_clause(resolved[key], word)
            if cut is not None:
                resolved[key] = cut
                reasons.append(f"{key[0]}[{key[1]}]: cut the clause echoing the posting's '{word}'")
            elif uses[_key(word)] > limit + REVERT_PAST_LIMIT:
                resolved[key] = canonicals[key]
                tailored[key] = False
                reasons.append(f"{key[0]}[{key[1]}]: reverted, bullet {uses[_key(word)]} "
                               f"to echo the posting's '{word}'")
                break
    return reasons
