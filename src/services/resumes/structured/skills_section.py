"""Skills and coursework items: matching items to the posting, owned-anchor
augmentation, de-duplication and reorder_skills_for_keywords.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from .jd_tools import _GENERIC_BOLD_WORDS, _KNOWN_TECH_TERMS, _SKIP_JD_INJECT, _courses_from_tail
from .bullet_text import _whole_token_search
from .skills import _SKILLS_SEMANTIC_FLOOR, _collect_skills_items, _course_line_length, _semantic_relevance_threshold, _semantic_skill_scores, _split_skill_items, skills_line_cap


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


def _dedupe_skills_items(tail: str, vetoed: frozenset[str] = frozenset(), max_items: int = 0) -> str:
    """Print each skill once, none of `vetoed` (lowercased items the auditor
    took out), and at most `max_items` per line, from the front (0: no cap).
    Coursework lines are touched by neither. The cap is the profile's own
    max_skill_items_per_line, which the passes that add bolded terms after the
    model's overlay never re-checked: a 17-item Tools line, strong trial
    wide_s5 build 24, 2026-11-14.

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
        if vetoed and "course" not in match.group(2).lower():
            items = [item for item in items if item.lower() not in vetoed]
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

        if max_items > 0 and "course" not in match.group(2).lower():
            kept = kept[:max_items]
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


def printed_skills(latex: str) -> dict[str, list[str]]:
    """{label: items} for each Skills line a rendered document prints,
    coursework left out. The auditor checks this, not the writer's draft:
    the render adds the listing's tools and refills short lines from the
    profile, after any model has seen the section."""
    lines: dict[str, list[str]] = {}
    in_skills = False
    for line in latex.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
            continue
        stripped = line.rstrip()
        core = stripped[:-2].rstrip() if stripped.endswith("\\\\") else stripped
        match = re.match(r"^\\textbf\{([^}]*)\}\s*(.+)$", core) if in_skills else None
        if match and "course" not in match.group(1).lower():
            lines[match.group(1)] = _split_skill_items(match.group(2))
    return lines
