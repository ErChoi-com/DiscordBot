"""Guards across bullets: duplicated figures, near-duplicate bullets,
repeated openings and phrases, JD echo tails, thinned rewrites, and the
fidelity lint over the rendered page.
"""

from __future__ import annotations

import re

from .catalog import LATEX_COMMAND_PATTERN, MIN_ENTRY_DEPTH, MIN_REWRITE_CANONICAL_SHARE, NUMBER_PATTERN, StructuredSelection, TemplateCatalog, TemplateEntry, _LATEX_MARKUP_PATTERN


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
    # "Modelled", "Drafted", "Specified" and "Mapped" were here: "Modelled an
    # LLM pipeline" and "Drafted" a shipped system weaken or garble the claim.
    ("Designed", "Architected"),
    ("Automated", "Scripted", "Streamlined"),
    # "Debugged" and "Documented" were here and changed the claim: "Documented
    # SQL queries" is not "Maintained SQL queries" (2026-11-19).
    ("Tested", "Validated", "Verified"),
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
        # A phrasal verb cannot take a pronoun object after it: "Deployed it
        # as a service" became "Rolled out it as a service" (ern3-1119).
        before_pronoun = re.match(r"\s+(?:it|them|this|these|those)\b", text[match.end(1):])
        replacement = next(
            (word for word in group if word.lower() not in used
             and not (before_pronoun and " " in word)), None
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


#: A figure distinctive enough to belong to one piece of work: a decimal,
#: three or more digits, or a ratio/scale suffix ("6.2M", "6.8x", "369,000").
_DISTINCT_FIGURE = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(x|×|M\b|million\b|k\b|K\b)?", re.IGNORECASE)


def _distinct_figures(text: str) -> set[str]:
    found: set[str] = set()
    for number, suffix in _DISTINCT_FIGURE.findall(text):
        number = number.replace(",", "").rstrip(".")
        unit = {"×": "x", "million": "m"}.get((suffix or "").lower(), (suffix or "").lower())
        if "." in number or len(number) >= 3 or unit:
            found.add(number + unit)
    return found


def revert_borrowed_figures(
    ordered_keys: list[tuple[str, int]],
    canonicals: dict[tuple[str, int], str],
    resolved: dict[tuple[str, int], str],
    tailored: dict[tuple[str, int], bool],
    entry_texts: dict[str, str],
) -> list[str]:
    """Render canonical text for rewrites that carry another entry's figure.

    "Developed a Kafka pipeline ..., increasing throughput to 6.2M messages
    per second" (trial ern11-1119): 6.2M is the allocator's throughput, not
    the pipeline's. An invented figure is a policy choice; a real one moved
    onto other work is a false claim an interviewer can check. `entry_texts`
    is every catalog entry's own text, entry id -> joined canonical bullets.
    """
    reasons: list[str] = []
    for key in ordered_keys:
        if not tailored.get(key):
            continue
        own = _distinct_figures(entry_texts.get(key[0], "") + " " + canonicals[key])
        new = _distinct_figures(resolved[key]) - own
        source = next(((figure, entry) for figure in sorted(new) for entry, text in entry_texts.items()
                       if entry != key[0] and figure in _distinct_figures(text)), None)
        if source is None:
            continue
        resolved[key] = canonicals[key]
        tailored[key] = False
        reasons.append(f"{key[0]}[{key[1]}]: carried figure {source[0]} from {source[1]}")
    return reasons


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


def _content_trigrams(text: str) -> set[tuple[str, ...]]:
    """Runs of three words of 4+ letters. "Managed asyncio workers to preempt
    background scraping" restated the tail of its sibling's "...interactive
    asyncio commands preempt background scraping" (ern3-1119); the whole-bullet
    and opening overlaps both measured under their limits, since the copy was
    short and at the end."""
    words = [w.strip(".") for w in _bullet_plain_words(text)]  # "scraping." ends a sentence
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)
            if all(len(w) >= 4 for w in words[i:i + 3])}


_SHARE_STOPWORDS = frozenset(
    "and the for with its our via into from that this all are was were has had".split())


def _stems(text: str) -> set[str]:
    # Three-letter names count: "ERP", "SQL" and ".NET" were most of what a
    # second ERP bullet shared with the first (ern7-1119 tutor page).
    return {w.strip(".")[:5] for w in _bullet_plain_words(text)
            if len(w.strip(".")) >= 3 and w.strip(".") not in _SHARE_STOPWORDS}


def _share_from(rewrite: str, source: str) -> float:
    """How much of `rewrite` is `source`'s, stem-matched. Jaccard against a long
    canonical stays low for a short rewrite that is nothing but its summary:
    "Developed a bare-metal Rust kernel on x86-64 to demonstrate low-latency
    performance in QEMU" beside the full kernel bullet measured 0.2, and three
    of twelve pages (ern5-1119) said one thing twice that way."""
    words = _stems(rewrite)
    return len(words & _stems(source)) / len(words) if words else 0.0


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
            # A "rewrite" the model returned word for word is the canonical.
            if tailored.get(key) and _bullet_plain_words(resolved[key]) != _bullet_plain_words(canonicals[key]):
                continue
            fallback_words = _content_words(canonicals[key])
            for other in keys:
                if other == key or not tailored.get(other):
                    continue
                rewrite_words = _content_words(resolved[other])
                to_this = _jaccard(rewrite_words, fallback_words)
                to_own = _jaccard(rewrite_words, _content_words(canonicals[other]))
                taken = _share_from(resolved[other], canonicals[key])
                # What the rewrite took from the sibling alone against what it
                # kept from its own bullet alone: a blend of its own ERP bullet
                # and the sibling's rules-files bullet took 7 to 4 (ern7-1119).
                rewrite_stems = _stems(resolved[other])
                sibling_only = len(rewrite_stems & (_stems(canonicals[key]) - _stems(canonicals[other])))
                own_only = len(rewrite_stems & (_stems(canonicals[other]) - _stems(canonicals[key])))
                swapped = to_this >= 0.3 and to_this > to_own
                if not swapped and (taken < 0.4 or sibling_only < max(3, 1.5 * own_only)):
                    continue
                # Dropping the fallback is right when the rewrite carries all of
                # it; a rewrite well short of it is a summary, and keeping the
                # summary threw away the full bullet's figures.
                summary = _visible_chars(resolved[other]) < 0.8 * _visible_chars(canonicals[key])
                if not swapped or summary:
                    # A summary of the sibling, not a swap: the sibling says it
                    # in full, so the summary goes back to its own bullet.
                    resolved[other] = canonicals[other]
                    tailored[other] = False
                    reasons.append(
                        f"{entry_id}[{other[1]}]: reverted, its rewrite restated bullet {key[1]}"
                    )
                elif len(kept_indices.get(entry_id, [])) > MIN_ENTRY_DEPTH:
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
                    continue
                shared = (_content_trigrams(resolved[key_a]) & _content_trigrams(resolved[key_b])) - (
                    _content_trigrams(canonicals[key_a]) & _content_trigrams(canonicals[key_b]))
                # Aggressive callers loosen the near-duplicate bar and accept
                # repetition; a shared phrase is a looser test than that bar.
                if shared and near_duplicate_jaccard <= NEAR_DUPLICATE_JACCARD:
                    _revert(victim, f"repeats a sibling's phrase '{' '.join(sorted(shared)[0])}'")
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
