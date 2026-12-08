"""Listing-driven emphasis: the header's tech line retargeted to the
posting, and bold placed on the posting's tools.
"""

from __future__ import annotations

import re

from .bullet_text import _matches_skill_anchor, _whole_token_search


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


_BOLD_SPAN = re.compile(r"\\textbf\{([^{}]+)\}")


def restore_name_casing(text: str, spelled: dict[str, str]) -> str:
    """A bolded name the writer lowercased ('oracle', 'selenium', 'scrum' in
    a strong trial, 2026-11-14) takes the spelling the listing or profile
    uses. `spelled` maps lowercase to that spelling; a term with any capital
    is left as written. Spaces inside the braces move outside them
    ('\\textbf{ .NET}', wide_a5 build 4)."""
    def fix(match: re.Match[str]) -> str:
        raw = match.group(1)
        inner = raw.strip()
        if not inner:
            return match.group(0)
        right = spelled.get(inner.lower())
        name = right if right and inner == inner.lower() else inner
        lead = " " if raw[0].isspace() else ""
        trail = " " if raw[-1].isspace() else ""
        return lead + "\\textbf{" + name + "}" + trail

    return _BOLD_SPAN.sub(fix, text)


# Under this many characters of description the scrape failed ("Title: Jobs",
# 112 chars, 2026-11-18): nothing there can judge what is relevant.
THIN_POSTING_CHARS = 300

_LATEX_ESCAPE = re.compile(r"\\([#&%$_+])")


def _bold_plain(span: str) -> str:
    """A bold span as words: `C\\#` -> `C#`, `--` -> `-`, `~` -> space."""
    return " ".join(_LATEX_ESCAPE.sub(r"\1", span).replace("--", "-").replace("~", " ").split())


_ACRONYM_FILLERS = frozenset({"the", "of", "and", "a", "an", "for", "to", "in"})


def _expansion_before(text: str, start: int, acronym: str) -> str | None:
    """The words an acronym abbreviates, when they sit right before it:
    'hardware-in-the-loop (\\textbf{HIL})' -> 'hardware-in-the-loop'.
    Filler words may or may not lend their letter (HIL, HITL)."""
    letters = "".join(ch for ch in acronym if ch.isalpha())
    if not 2 <= len(letters) <= 6 or not letters.isupper():
        return None
    head = _BOLD_SPAN.sub(r"\1", text[:start]).rstrip(" (")
    words = re.findall(r"[A-Za-z]+", head)

    def _spells(tail: list[str], want: str) -> bool:
        # The first word lends its letter; a filler word may or may not.
        if not tail:
            return not want
        first, rest = tail[0], tail[1:]
        if want and first[0].upper() == want[0] and _spells(rest, want[1:]):
            return True
        return first.lower() in _ACRONYM_FILLERS and _spells(rest, want)

    for size in range(len(letters), 2 * len(letters) + 1):
        tail = words[-size:]
        if len(tail) < size:
            break
        if tail[0].lower() not in _ACRONYM_FILLERS and _spells(tail, letters):
            found = list(re.finditer(r"[\s-]+".join(re.escape(w) for w in tail), head))
            return found[-1].group(0) if found else None
    return None


def posting_skill_terms(jd_text: str, keywords=()) -> set[str]:
    """Skill-family vocabulary the posting (or the model's listing keywords) names."""
    from .skills import _SKILL_FAMILY_FOR, posting_names_skill

    sources = [jd_text or "", *(str(k) for k in keywords or ())]
    return {term for term in _SKILL_FAMILY_FOR if any(posting_names_skill(s, term) for s in sources)}


def demote_off_listing_bolds(text: str, jd_text: str, keywords=()) -> str:
    """Bold only what this posting asks for: its own tools, and tools in the
    same family as one it names or implies by role.

    A bold stays when its words appear in the posting, when it contains a
    skill the posting names ("Artix-7 FPGA" on an FPGA posting), or when its
    skill family is one the posting names a skill in or asks for by role (a
    QA posting naming Java keeps a Python bold; a "data scientist" posting
    with no tools in its text keeps TensorFlow). Anything else loses the bold,
    not the words: Angular on a Thai-teacher posting, Verilog on a Java QA
    posting, and spans that are not skills at all ("32-bit", "16x", "FSM").
    An acronym is judged by the words it abbreviates when they come right
    before it, and the parentheses around a bold come out of the span.

    The gate stands aside when the posting cannot judge: under
    THIN_POSTING_CHARS of description, or no skill named and no role cue.
    Measured 2026-11-19 on three Gemini runs (resume_trials.py bolds): 9-17%
    of bullet bolds were posting tools or adjacent before this gate.
    """
    from .skills import (
        _SKILL_FAMILY_FOR,
        posting_cued_terms,
        posting_names_skill,
        posting_skill_families,
        skill_family,
    )

    description = jd_text.split("Description:", 1)[-1] if jd_text else ""
    if len(description.strip()) < THIN_POSTING_CHARS or "\\textbf{" not in text:
        return text
    named = posting_skill_terms(jd_text, keywords)
    families = posting_skill_families(jd_text, keywords)
    cued = posting_cued_terms(jd_text, _BOLD_SPAN.sub(r"\1", text))
    # A posting that names nothing and cues no role cannot judge a tool, so
    # tools keep their bold; spans that are no name at all still lose it.
    judge = bool(named or families or cued)
    sources = [jd_text, *(str(k) for k in keywords or () if str(k).strip())]

    def _relevant(words: str) -> bool:
        lowered = (words or "").lower()
        if lowered not in _SKILL_FAMILY_FOR and not re.search(r"[A-Za-z]{2}", lowered):
            return False  # "32-bit", "16x", "20-50"
        if not judge:
            return not re.match(r"\d", lowered)  # "32-bit", "115,200 bps"
        if lowered in _SKILL_FAMILY_FOR:
            if posting_names_skill(jd_text, lowered) or any(
                    posting_names_skill(s, lowered) for s in sources[1:]):
                return True
        elif any(_whole_token_search(s, words) for s in sources):
            return True
        if any(_whole_token_search(words, t) for t in named if len(t) > 1):
            return True
        if lowered in cued or any(_whole_token_search(words, t) for t in cued if len(t) > 1):
            return True
        if skill_family(words) in families:
            return True
        # A named part of a known family: "Artix-7 FPGA", "Arduino Nano".
        return any(family in families for term, family in _SKILL_FAMILY_FOR.items()
                   if len(term) > 2 and _whole_token_search(words, term))

    def _gate(match: re.Match[str]) -> str:
        open_p, span, close_p = match.groups()
        inner_parens = span.startswith("(") and span.endswith(")")
        core = span[1:-1] if inner_parens else span
        words = _bold_plain(core)
        expansion = _expansion_before(text, match.start(), words)
        keep = _relevant(words) or (expansion is not None and _relevant(expansion))
        wrapped = f"\\textbf{{{core}}}" if keep else core
        return f"{open_p}({wrapped}){close_p}" if inner_parens else f"{open_p}{wrapped}{close_p}"

    return re.sub(r"(\(?)\\textbf\{([^{}]*)\}(\)?)", _gate, text)


_LABEL_BOLD = re.compile(r"\\textbf\{[^{}]*:\}")


def decide_bullet_bolds(text: str, jd_text: str, keywords=(), posting_names=(),
                        max_bold: int = 3) -> str:
    """The bullet's bold, decided once and last: the template's bolds and the
    writer's are dropped, then what the posting names is bolded, then tools
    beside those (same family, or asked for by role), up to `max_bold`.

    Before this, bold came from the template, the writer, two adding passes
    and a removing pass after them; each new posting found a span one of them
    let through. `posting_names` are the posting's own tool names outside the
    vocabulary (extracted tools, and the model's keywords that are names and
    appear in the posting: Salesforce, Windchill), so a name the vocabulary
    lacks still gets its bold. Label bolds ("\\textbf{Coursework:}") stay.

    A failed scrape (under THIN_POSTING_CHARS of description) cannot judge,
    so the bullet keeps the bolds it was given. A posting that was read and
    asks for no tool (no skill named, no role cue, no name of its own) gets
    no tool bolds: the Aritzia digital-enablement posting kept the template's
    \\textbf{C} and \\textbf{OnShape} while a teacher posting kept none (wa_live).
    """
    description = jd_text.split("Description:", 1)[-1] if jd_text else ""
    if len(description.strip()) < THIN_POSTING_CHARS:
        return text
    names = tuple(n for n in dict.fromkeys(posting_names) if n and n.strip())
    labels = [m.group(0) for m in _LABEL_BOLD.finditer(text)]
    plain = _BOLD_SPAN.sub(lambda m: m.group(0) if m.group(0) in labels else m.group(1), text)
    return bold_listing_skills(plain, jd_text, keywords, max_bold, extra_names=names)


def cap_term_bolds(text: str, seen: dict[str, int], per_page: int = 2) -> str:
    """Unbold a term once it has been bolded `per_page` times on the page:
    a skim that meets Python in bold on five bullets learns nothing new on
    the third. `seen` is shared across the page's bullets, in page order."""
    def _cap(match: re.Match[str]) -> str:
        key = _bold_plain(match.group(1)).lower()
        if key.endswith(":"):
            return match.group(0)
        seen[key] = seen.get(key, 0) + 1
        return match.group(0) if seen[key] <= per_page else match.group(1)

    return _BOLD_SPAN.sub(_cap, text)


def bold_listing_skills(text: str, jd_text: str, keywords=(), max_bold: int = 3,
                        extra_names=()) -> str:
    """Bold skills already in the bullet that this posting names, then ones in
    a family it names or asks for by role, up to `max_bold` bolds in all.

    The other half of demote_off_listing_bolds: the writer bolds the profile's
    tools, not the posting's, so a Java QA posting's "pytest" or "Selenium" in
    a bullet went out plain. Word-like names count only written as the name
    ("REST", not "the rest of"). Same thin-posting rule as the gate.
    """
    from .skills import _SKILL_FAMILY_FOR, posting_cued_terms, posting_names_skill, posting_skill_families

    description = jd_text.split("Description:", 1)[-1] if jd_text else ""
    if len(description.strip()) < THIN_POSTING_CHARS:
        return text
    if len(re.findall(r"\\textbf\{", text)) >= max_bold:
        return text
    named = posting_skill_terms(jd_text, keywords)
    families = posting_skill_families(jd_text, keywords)
    plain = _BOLD_SPAN.sub(" ", text)
    cued = posting_cued_terms(jd_text, _BOLD_SPAN.sub(r"\1", text))
    # One-letter names (C, R) are left to the writer: matching them back into
    # the bullet case-insensitively would catch any stray letter.
    present = [t for t in _SKILL_FAMILY_FOR if len(t) > 1 and posting_names_skill(plain, t)]
    # Longest first, so "spring boot" wins over "spring" and "sql server" over "sql".
    wanted = sorted((t for t in present if t in named), key=len, reverse=True)
    # The posting's own names the vocabulary lacks, when the bullet has them.
    wanted = sorted((n for n in extra_names if n.lower() not in _SKILL_FAMILY_FOR
                     and _whole_token_search(plain, n)), key=len, reverse=True) + wanted
    wanted += sorted((t for t in present if t not in named
                      and (_SKILL_FAMILY_FOR[t] in families or t in cued)),
                     key=len, reverse=True)
    # _bold_jd_tools matches case-insensitively: the bullet's own spelling is
    # what gets wrapped, and a shorter term inside a bolded longer one is skipped.
    return _bold_jd_tools(text, tuple(wanted), max_bold) if wanted else text
