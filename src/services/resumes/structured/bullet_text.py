"""One bullet at a time: emphasis (which words may be bold), typography
normalisation of model output, and validate_tailored_bullet.
"""

from __future__ import annotations

import re

from .catalog import ALLOWED_BULLET_COMMANDS, LATEX_COMMAND_PATTERN, OWNERSHIP_EVIDENCE_PATTERN, OWNERSHIP_VERB_SWAPS, PRESENT_TO_PAST_OPENERS, PRODUCT_TOKEN_PATTERN, RenderConfig, STANDALONE_NUMBER_PATTERN, UNESCAPED_SPECIAL_PATTERN
from .jd_tools import _GENERIC_BOLD_WORDS, _KNOWN_TECH_TERMS
from .consistency import DUP_METRIC_MIN_DIGITS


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


_CLAUSE_VERBS = (
    "maintain", "ensure", "enable", "deliver", "expand", "integrate", "deploy",
    "implement", "develop", "optimize", "automate", "create", "validate",
    "configure", "establish", "streamline", "improve", "reduce", "increase",
    "enhance", "coordinate", "collaborate", "communicate", "facilitate",
    "provide", "generate", "prepare", "resolve", "mentor", "coach", "write",
    "drive", "manage", "analyze", "evaluate", "author", "host",
)


_LOWER_IS_BETTER =r"(?:latency|latencies|stalls?|delays?|downtime|error rates?|overhead|lag)"
_RISE_VERB = re.compile(
    r"\b(?:accelerat|increas|boost|rais|grew|grow|expand|amplif|elevat)\w*\b(?:\W+\w+){0,4}?\W+"
    + _LOWER_IS_BETTER + r"\b", re.IGNORECASE)
_FALL_VERB = re.compile(r"\b(?:cut|reduc|lower|trim|decreas|shrank|shrunk|halv|drop)\w*", re.IGNORECASE)


def _inverted_lower_is_better(text: str, grounding: str) -> bool:
    """"Accelerated 99th-percentile malloc latency 6.8x" for a bullet that cut
    it 6.8x (ern3-1119): a rising verb on a metric where lower is better,
    when the grounding said it fell."""
    return bool(_RISE_VERB.search(text)) and not _RISE_VERB.search(grounding) \
        and bool(_FALL_VERB.search(grounding))


def _figure_that_gained_a_bound(text: str, grounding: str) -> str | None:
    """"keeping stalls under 1.2 microseconds" from "keeping a 1.2 microsecond
    reclaim stall out of the 99th percentile" (ern3-1119): a bound the
    grounding never put on the figure changes what is claimed. "N+" in the
    grounding is a bound ("369,000+" grounds "over 369,000")."""
    for m in _BOUNDED_FIGURE.finditer(text):
        number = m.group(1).rstrip(".,")
        if len(number.replace(".", "").replace(",", "")) < 2:
            continue
        uses = list(re.finditer(rf"(?<![\d.,]){re.escape(number)}(?![\d])", grounding))
        if uses and not any(
            re.search(_BOUND_WORDS + r"\s*(?:\\?\$)?$", grounding[max(0, u.start() - 14):u.start()], re.I)
            or grounding[u.end():u.end() + 1] == "+"
            for u in uses
        ):
            return number
    return None


_BASELINED_FIGURE = re.compile(
    r"(\d[\d.,]*\s*(?:x|×|\\times|\\?%))\s+(?:[\w.]+\s+){0,5}?(?:versus|vs\.?|compared (?:to|with))\s+\w",
    re.IGNORECASE)


def _figure_that_lost_its_baseline(text: str, grounding: str) -> str | None:
    """"6.8x versus glibc" rewritten as a bare "6.8x" (ern3-1119): a ratio
    with nothing to compare against is a number a reviewer cannot check."""
    for m in _BASELINED_FIGURE.finditer(grounding):
        figure = re.escape(re.sub(r"[^\d.,].*$", "", m.group(1)))
        uses = list(re.finditer(rf"(?<![\d.]){figure}\s*(?:x|×|\\times|\\?%)", text, re.I))
        if uses and not any(
            re.match(r"\s+(?:[\w.]+\s+){0,5}?(?:versus|vs\.?|compared|over|than|from)\b", text[u.end():], re.I)
            for u in uses
        ):
            return m.group(1)
    return None


_ARTICLE = re.compile(r"\b([Aa]n?) ((?:\\textbf\{)?)([A-Za-z][A-Za-z0-9.+#-]*)")
#: Vowel-letter words that start with a consonant sound, and the reverse.
_YOU_SOUND = ("uni", "use", "usa", "usu", "uti", "ura", "uro", "eu", "one", "once", "ubiq")
_SILENT_H = ("hour", "honest", "honor", "honour", "heir")
#: Acronyms said as a word, so their article follows the sound: "a REST API".
_SPOKEN_ACRONYMS = frozenset("REST RAM ROM NASA NATO LAN WAN LIDAR RADAR HIPAA FIFO LIFO NAND NOR MIDI FAANG".split())


def _wants_an(word: str) -> bool | None:
    """Whether `word` takes "an"; None when it is not safe to say (an
    acronym on S reads either way: "a SQL"/"an SQL")."""
    letters = word.rstrip(".+#-")
    if letters.upper() in _SPOKEN_ACRONYMS:
        return letters[0] in "AEIOU"
    if len(letters) >= 2 and letters[1].isdigit():
        # A part name read letter by letter: "an x86-64 kernel", "an i7".
        letters = letters[0].upper() + letters[1:]
    if len(letters) >= 2 and letters.isupper():
        if letters[0] == "S":
            return None
        return letters[0] in "AEFHILMNORX"
    lowered = word.lower()
    if lowered.startswith(_SILENT_H):
        return True
    return lowered[0] in "aeiou" and not lowered.startswith(_YOU_SOUND)


def _fix_articles(text: str) -> str:
    """"an Scrum team" -> "a Scrum team", "a MCP server" -> "an MCP server"
    (trial ern11-1119): the writer's article, matched to the word after it."""
    def fix(match: re.Match[str]) -> str:
        article, bold, word = match.groups()
        wants = _wants_an(word)
        if wants is None or (article.lower() == "an") == wants:
            return match.group(0)
        fixed = ("an" if wants else "a")
        return (fixed.capitalize() if article[0] == "A" else fixed) + " " + bold + word
    return _ARTICLE.sub(fix, text)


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
    text = _fix_articles(_strip_star_label(text))
    if not text:
        return None, "empty"
    if len(text) > limits.max_bullet_chars:
        return None, "too long"
    if "<" in text or ">" in text:
        return None, "html/angle brackets"
    unbounded = _figure_that_lost_its_bound(text, entry_context or canonical)
    if unbounded:
        return None, f"figure {unbounded} lost its bound"
    # The bullet's own canonical, not the entry: another bullet's wording is
    # not what this one claimed.
    gained = _figure_that_gained_a_bound(text, canonical)
    if gained:
        return None, f"figure {gained} gained a bound"
    unbaselined = _figure_that_lost_its_baseline(text, canonical)
    if unbaselined:
        return None, f"figure {unbaselined} lost its baseline"
    if _inverted_lower_is_better(text, canonical):
        return None, "a lower-is-better figure is said to rise"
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
        # The second verb of a past-tense bullet follows it: "Deployed features
        # in Docker containers and maintain technical documentation" (ern6-1119).
        # Only verbs that are never the noun after "and" ("build and release
        # pipelines", "unit and test coverage" must stay).
        lead_now = re.match(r"(?:\\(?:textbf|textit|emph)\{)?([A-Za-z]+)", text)
        if lead_now and (lead_now.group(1).endswith("ed")
                         or lead_now.group(1) in PRESENT_TO_PAST_OPENERS.values()):
            text = re.sub(
                rf"(?<=\band )({'|'.join(_CLAUSE_VERBS)})\b",
                lambda m: PRESENT_TO_PAST_OPENERS[m.group(1)].lower(),
                text,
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
