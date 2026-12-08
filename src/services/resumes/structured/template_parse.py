"""Reading a profile: the template's tagged sections and entries, the
baseinfo blocks that back each entry, and the owned skill anchors.
"""

from __future__ import annotations

import re
from pathlib import Path

from .catalog import CATEGORY_TAG_PATTERN, LIST_CONVENTIONS, SECTION_PATTERN, TemplateCatalog, TemplateEntry


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "entry"


# Font-size and shape declarations carry no meaning in a title, but they sit
# INSIDE the braces on Jake-style headers ({\textbf{\normalsize Project Name}}),
# so they leaked into the entry title and its slugged entry_id — the model was
# shown "normalsize Accelerometer-Based Range of Motion Detector" and asked to
# rank it.
_TITLE_FONT_MACRO_PATTERN = re.compile(
    r"\\(?:tiny|scriptsize|footnotesize|small|normalsize|large|Large|LARGE|huge|Huge"
    r"|bfseries|itshape|slshape|scshape|upshape|mdseries|rmfamily|sffamily|ttfamily)"
    r"(?![a-zA-Z])"
)


def _clean_entry_title(title: str) -> str:
    return " ".join(_TITLE_FONT_MACRO_PATTERN.sub(" ", title).split()).strip().rstrip(",")


def _extract_entry_title(header: str) -> str:
    match = re.search(r"\\textbf\{([^}]*)\}", header)
    if match:
        title = _clean_entry_title(match.group(1))
        brace = re.search(r"\\textbf\{[^}]*\}\s*\{([^}]*)\}", header)
        if brace and brace.group(1).strip():
            title = f"{title} {_clean_entry_title(brace.group(1))}"
        return title.strip()
    # Macro-style headers (\resumeSubheading{Title}{...}{...}{...}): the first
    # braced argument is the title.
    macro = re.search(r"\\[a-zA-Z]+\s*\{([^{}]*)\}", header)
    if macro and macro.group(1).strip():
        return _clean_entry_title(macro.group(1))
    return _clean_entry_title(header)


_LINE_BROKEN_HYPHEN = re.compile(r"(?<=[A-Za-z])-[ \t]*\r?\n\s*(?=[a-z])")


def _join_line_broken_hyphens(text: str) -> str:
    """Rejoin "cross-<newline>functional"; LaTeX printed it as "cross- functional"."""
    return _LINE_BROKEN_HYPHEN.sub("-", text)


def _live_section_matches(body: str) -> list[re.Match[str]]:
    """Section commands not on a commented line. A commented heading used to
    split the body and render live (phantom "Projects" over "Education").
    """
    live = []
    for match in SECTION_PATTERN.finditer(body):
        line_start = body.rfind("\n", 0, match.start()) + 1
        if not re.search(r"(?<!\\)%", body[line_start : match.start()]):
            live.append(match)
    return live


def _split_live_sections(text: str) -> list[tuple[str, str]]:
    """Split verbatim section text into (section name, section text) chunks.

    Text before the first live \\section (or text with none) comes back as one
    chunk named "".
    """
    if not text.strip():
        return []
    matches = _live_section_matches(text)
    chunks: list[tuple[str, str]] = []
    lead = text[: matches[0].start()] if matches else text
    if lead.strip():
        chunks.append(("", lead.strip("\n")))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        chunks.append((match.group(1).strip(), text[match.start() : end].strip("\n")))
    return chunks


def _arrange_sections(catalog: "TemplateCatalog", entry_chunks: list[str], tail: str) -> str:
    """Join the rendered sections in template order.

    Entry sections fill the template's entry-section slots in the order the
    render chose, so Experience and Projects can trade places. Every other
    section (Education, Skills, Awards…) keeps the slot the template gave it.
    """
    head = _split_live_sections(catalog.head_sections)
    if not catalog.section_layout:
        return "\n\n".join(
            [text for _, text in head] + entry_chunks + ([tail] if tail else [])
        )
    pending_entries = iter(entry_chunks)
    pending_verbatim: dict[str, list[str]] = {}
    for name, text in head + _split_live_sections(tail):
        pending_verbatim.setdefault(name, []).append(text)
    placed: list[str] = []
    for name in catalog.section_layout:
        if name in catalog.entry_sections:
            chunk = next(pending_entries, None)
        else:
            queue = pending_verbatim.get(name)
            chunk = queue.pop(0) if queue else None
        if chunk:
            placed.append(chunk)
    # Anything the layout had no slot for still renders, at the end.
    placed += list(pending_entries)
    placed += [text for queue in pending_verbatim.values() for text in queue]
    return "\n\n".join(placed)


def parse_template_catalog(template_text: str) -> TemplateCatalog | None:
    """Parse a template that follows the `% [category]` entry convention.

    Returns None when the template does not use the convention, signalling the
    caller to keep the legacy free-form pipeline for this profile.
    """
    begin_doc = template_text.find("\\begin{document}")
    end_doc = template_text.rfind("\\end{document}")
    if begin_doc == -1 or end_doc == -1:
        return None
    if not CATEGORY_TAG_PATTERN.search(template_text):
        return None

    preamble = template_text[: begin_doc + len("\\begin{document}")]
    body = template_text[begin_doc + len("\\begin{document}") : end_doc]

    sections = _live_section_matches(body)
    if not sections:
        return None

    header_block = body[: sections[0].start()].strip("\n")

    entries: list[TemplateEntry] = []
    entry_sections: list[str] = []
    section_headers: dict[str, str] = {}
    section_chrome: dict[str, tuple[str, str]] = {}
    # Non-entry sections (Skills, Education, Awards…) are kept verbatim and
    # split by whether they precede the first tagged section. A single
    # contiguous "everything from here to \end{document}" tail was wrong twice
    # over on the common Jake-style layout, where Skills sits BETWEEN entry
    # sections: the tail swallowed every later entry section and rendered it a
    # second time, while any non-entry section before the first tagged one
    # (Education, on that layout) was dropped from the document entirely.
    head_section_texts: list[str] = []
    tail_section_texts: list[str] = []

    for index, section_match in enumerate(sections):
        section_name = section_match.group(1).strip()
        section_end = sections[index + 1].start() if index + 1 < len(sections) else len(body)
        section_text = body[section_match.start() : section_end]

        section_entries, prefix, suffix = _parse_section_entries(section_name, section_text)
        if section_entries:
            entries.extend(section_entries)
            entry_sections.append(section_name)
            section_headers[section_name] = section_match.group(0)
            section_chrome[section_name] = (prefix, suffix)
        elif entry_sections:
            tail_section_texts.append(section_text.strip("\n"))
        else:
            head_section_texts.append(section_text.strip("\n"))

    if not entries:
        return None

    # Kept as two strings because the Skills rewriters work on the tail as a
    # whole; the render splits them back into sections and puts each one at
    # its template position via section_layout.
    tail = "\n\n".join(text for text in tail_section_texts if text)
    head_sections = "\n\n".join(text for text in head_section_texts if text)

    seen: set[str] = set()
    for entry in entries:
        base = entry.entry_id
        suffix_n = 2
        while entry.entry_id in seen:
            entry.entry_id = f"{base}-{suffix_n}"
            suffix_n += 1
        seen.add(entry.entry_id)

    return TemplateCatalog(
        preamble=preamble,
        header_block=header_block,
        head_sections=head_sections,
        entry_sections=tuple(entry_sections),
        entries=entries,
        tail=tail,
        section_headers=section_headers,
        section_chrome=section_chrome,
        section_layout=tuple(match.group(1).strip() for match in sections),
    )


# Lines that are template plumbing rather than entry content. They must never
# survive into a parsed header: the renderer emits its own structure, so a
# leaked \begin{comment} or \smallskip would unbalance the output.
_HEADER_NOISE_PATTERN = re.compile(
    r"^\s*(\\begin\{comment\}|\\end\{comment\}|\\smallskip|\\medskip|\\bigskip)\s*$"
)


def _clean_header_lines(raw_header: str) -> tuple[str, bool]:
    """Strip structural noise from a captured header; returns (header, smallskip)."""
    kept: list[str] = []
    smallskip = False
    for line in raw_header.splitlines():
        if _HEADER_NOISE_PATTERN.match(line):
            if "skip" in line:
                smallskip = True
            continue
        if line.strip():
            kept.append(line.rstrip())
    return "\n".join(kept).strip(), smallskip


def _preceded_by_smallskip(section_text: str, match_start: int) -> bool:
    """True when the lines just before an entry's tag contain \\smallskip."""
    preceding = section_text[:match_start].splitlines()
    for line in reversed(preceding[-4:]):
        stripped = line.strip()
        if not stripped or stripped in ("\\begin{comment}", "\\end{comment}"):
            continue
        return stripped in ("\\smallskip", "\\medskip", "\\bigskip")
    return False


def _extract_braced_items(body: str, item_command_pattern: str) -> list[str]:
    """Extract brace-balanced arguments of item macros like \\resumeItem{...}."""
    items: list[str] = []
    for match in re.finditer(item_command_pattern + r"\s*\{", body):
        depth = 1
        index = match.end()
        start = index
        while index < len(body) and depth:
            char = body[index]
            if char == "{" and body[index - 1] != "\\":
                depth += 1
            elif char == "}" and body[index - 1] != "\\":
                depth -= 1
            index += 1
        if depth == 0:
            item = body[start : index - 1].strip()
            if item:
                items.append(item)
    return items


def _clean_chrome_lines(raw: str) -> str:
    """Keep section-level wrapper lines, dropping comment/skip plumbing."""
    kept = [
        line.rstrip()
        for line in raw.splitlines()
        if line.strip() and not _HEADER_NOISE_PATTERN.match(line)
    ]
    return "\n".join(kept)


def _parse_section_entries(
    section_name: str, section_text: str
) -> tuple[list[TemplateEntry], str, str]:
    """Parse a section's tagged entries; returns (entries, prefix, suffix).

    prefix/suffix are section-level wrapper lines around the entries (e.g.
    Jake-style \\resumeSubHeadingListStart / \\resumeSubHeadingListEnd) that
    must be re-emitted for the render to match the template's structure.
    """
    for list_begin_pat, list_end_pat, item_pat, item_style in LIST_CONVENTIONS:
        pattern = re.compile(
            r"^%\s*\[([a-z][a-z0-9_, ]*)\]\s*\n(.*?)"
            + list_begin_pat
            + r"(.*?)"
            + list_end_pat,
            re.MULTILINE | re.DOTALL,
        )
        matches = list(pattern.finditer(section_text))
        if not matches:
            continue

        entries: list[TemplateEntry] = []
        for match in matches:
            categories = tuple(
                part.strip() for part in match.group(1).split(",") if part.strip()
            )
            header, header_smallskip = _clean_header_lines(match.group(2))
            if not header:
                continue
            list_begin = list_begin_pat.replace("\\\\", "\\").replace("\\{", "{").replace("\\}", "}")
            if item_style == "env":
                # Text before the first \item is list preamble — e.g.
                # [leftmargin=0.15in, label={...}] — never a bullet; it rendered
                # as stray "in, label=" text (rickydisappoints, 2026-09-14).
                preamble, *items = re.split(item_pat, match.group(3))
                options = preamble.strip()
                if options.startswith("["):
                    list_begin += options
                bullets = tuple(
                    _join_line_broken_hyphens(bullet.strip()) for bullet in items if bullet.strip()
                )
            else:
                bullets = tuple(
                    _join_line_broken_hyphens(bullet)
                    for bullet in _extract_braced_items(match.group(3), item_pat)
                )
            if not bullets:
                continue
            title = _extract_entry_title(header)
            entries.append(
                TemplateEntry(
                    entry_id=_slugify(title),
                    section=section_name,
                    categories=categories,
                    header=header,
                    bullets=bullets,
                    title=title,
                    smallskip=header_smallskip
                    or _preceded_by_smallskip(section_text, match.start()),
                    list_begin=list_begin,
                    list_end=list_end_pat.replace("\\\\", "\\").replace("\\{", "{").replace("\\}", "}"),
                    item_command=item_pat.replace("\\\\", "\\").replace(r"\b", ""),
                    item_style=item_style,
                )
            )
        if not entries:
            continue

        section_command_end = SECTION_PATTERN.search(section_text)
        content_start = section_command_end.end() if section_command_end else 0
        prefix = _clean_chrome_lines(section_text[content_start : matches[0].start()])
        suffix = _clean_chrome_lines(section_text[matches[-1].end() :])
        return entries, prefix, suffix

    return [], "", ""


def parse_baseinfo_blocks(baseinfo_text: str) -> tuple[dict[str, str], str]:
    """Extract per-entry background facts and candidate-level profile facts.

    Baseinfo entries start with the same "[tag] Title..." labels the template
    uses, so each block maps to catalog entries by category tag. Returns
    ({tag: block_text}, profile_header_text). Machine-oriented sections like
    SKILL ANCHORS carry no [tag] blocks and are naturally skipped.
    """
    scope = baseinfo_text

    first_section = re.search(r"^==\s", scope, re.MULTILINE)
    profile = scope[: first_section.start()].strip() if first_section else scope.strip()

    blocks: dict[str, str] = {}
    block_pattern = re.compile(
        r"^\[([a-z][a-z0-9_, ]*)\]\s*(.+?)(?=^\[[a-z]|^==\s|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    for match in block_pattern.finditer(scope):
        text = match.group(2).strip()
        if not text:
            continue
        for tag in match.group(1).split(","):
            tag = tag.strip()
            if tag:
                blocks[tag] = f"{blocks[tag]}\n{text}" if tag in blocks else text
    return blocks, profile


#: Words that name a KIND of role or project rather than which one it is, so a
#: shared one proves nothing about two headings describing the same entry.
_GENERIC_HEADING_WORDS = frozenset(
    "intern internship co-op coop student developer development engineer engineering "
    "software hardware technical team member lead senior junior assistant analyst "
    "specialist manager instructor project projects system systems app application "
    "remote present and the for with of in at on to".split()
)


def _heading_identity(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9][a-z0-9+#-]{2,}", text.lower())
        if word not in _GENERIC_HEADING_WORDS
    }


_MONTH_WORDS = frozenset(
    "jan feb mar apr may jun jul aug sep sept oct nov dec january february march "
    "april june july august september october november december".split()
)


#: The first "[tag] heading" line of each baseinfo block; same shape
#: parse_baseinfo_blocks reads.
_BASEINFO_LABEL_PATTERN = re.compile(r"^\[([a-z][a-z0-9_, ]*)\][ \t]*(.*)$", re.MULTILINE)


def _heading_slug(heading: str, taken: set[str]) -> str:
    """A tag naming the role a heading describes: "City of Markham" -> city_markham.

    Dates and months are skipped so the tag names the role, not when it ran.
    """
    words = [
        word
        for word in re.findall(r"[a-z][a-z0-9]*", heading.lower().split("—")[0])
        if word not in _GENERIC_HEADING_WORDS and word not in _MONTH_WORDS
    ]
    base = "_".join(words[:2]) or "retired"
    slug, n = base, 2
    while slug in taken:
        slug, n = f"{base}{n}", n + 1
    return slug


def reconcile_baseinfo_blocks(
    baseinfo_path: Path,
    catalog: "TemplateCatalog",
    baseinfo_text: str,
    dry_run: bool = False,
) -> tuple[str, list[str]]:
    """Re-point baseinfo blocks the template has moved away from, on disk.

    A block whose heading names none of the entries carrying its tag is either
    tagged for a different entry (retag it to that entry) or describes a role
    the template no longer has (give it its own tag, so its facts stay in the
    file without attaching to the entry that replaced it). An entry left
    without any block gets an empty stub to fill in. Ambiguous cases — the
    heading names two entries equally — are left for drop_mismatched_baseinfo_blocks.
    """
    labels = list(_BASEINFO_LABEL_PATTERN.finditer(baseinfo_text))
    if not labels:
        return baseinfo_text, []

    def owners(tags: set[str]) -> list[TemplateEntry]:
        return [e for e in catalog.entries if tags & set(e.categories)]

    def describes(entry: TemplateEntry, heading_words: set[str]) -> bool:
        entry_words = _heading_identity(entry.title)
        return not entry_words or not heading_words or bool(entry_words & heading_words)

    parsed = []
    for match in labels:
        tags = {t.strip() for t in match.group(1).split(",") if t.strip()}
        parsed.append((match, tags, _heading_identity(match.group(2))))

    # Entries some block already describes correctly: never retag onto those.
    described = {
        entry.entry_id
        for _, tags, words in parsed
        for entry in owners(tags)
        if describes(entry, words)
    }
    taken = {t for _, tags, _ in parsed for t in tags} | {
        t for e in catalog.entries for t in e.categories
    }

    replacements: list[tuple[int, int, str]] = []
    messages: list[str] = []
    for match, tags, words in parsed:
        tag_owners = owners(tags)
        if not tag_owners or not words or any(describes(e, words) for e in tag_owners):
            continue
        scored = sorted(
            ((len(_heading_identity(e.title) & words), e) for e in catalog.entries),
            key=lambda pair: -pair[0],
        )
        best_score, best = scored[0] if scored else (0, None)
        tied = len(scored) > 1 and scored[1][0] == best_score
        heading = match.group(2).strip()[:60]
        if best is not None and best_score > 0:
            if tied or best.entry_id in described:
                continue
            new_label = ", ".join(best.categories)
            described.add(best.entry_id)
            messages.append(f"Retagged baseinfo [{match.group(1)}] {heading!r} as [{new_label}] to match the template")
        else:
            new_label = _heading_slug(heading, taken)
            messages.append(
                f"Baseinfo [{match.group(1)}] {heading!r} is no longer in the template; "
                f"kept its facts under [{new_label}]"
            )
        taken.add(new_label)
        replacements.append((match.start(1), match.end(1), new_label))

    if not replacements:
        return baseinfo_text, []

    new_text = baseinfo_text
    for start, end, label in sorted(replacements, reverse=True):
        new_text = new_text[:start] + label + new_text[end:]

    # Stub every entry left without a block at the end of its baseinfo section.
    covered = set(parse_baseinfo_blocks(new_text)[0])
    for entry in catalog.entries:
        if covered & set(entry.categories):
            continue
        label = ", ".join(entry.categories)
        stub = f"[{label}] {entry.title}\nNotes:\n\n"
        section = _infer_baseinfo_section(entry.section)
        header = re.search(rf"^==\s*{re.escape(section)}\s*==[ \t]*\n", new_text, re.MULTILINE | re.IGNORECASE)
        if header:
            nxt = re.search(r"^==\s", new_text[header.end():], re.MULTILINE)
            pos = header.end() + nxt.start() if nxt else len(new_text)
            new_text = new_text[:pos].rstrip() + "\n\n" + stub + new_text[pos:]
        else:
            new_text = new_text.rstrip() + f"\n\n== {section} ==\n\n" + stub
        covered.update(entry.categories)
        messages.append(f"Added baseinfo stub for [{label}] {entry.title}")

    if not dry_run:
        try:
            baseinfo_path.write_text(new_text, encoding="utf-8")
        except OSError as exc:
            messages.append(f"could not write {baseinfo_path.name}: {exc}")
    return new_text, messages


def drop_mismatched_baseinfo_blocks(catalog: "TemplateCatalog") -> list[str]:
    """Detach [tag] background blocks whose heading names a different entry.

    A replaced template entry otherwise inherits the old role's "verified" facts
    (2026-09-14: Markham metrics printed under Constellation). Kept when either
    side has no distinctive words to compare.
    """
    messages: list[str] = []
    for entry in catalog.entries:
        entry_words = _heading_identity(entry.title)
        for tag in entry.categories:
            block = catalog.baseinfo_blocks.get(tag)
            if not block or not entry_words:
                continue
            heading_words = _heading_identity(block.strip().splitlines()[0])
            if heading_words and not (entry_words & heading_words):
                del catalog.baseinfo_blocks[tag]
                messages.append(
                    f"{entry.entry_id}: ignoring baseinfo [{tag}] — it describes "
                    f"{block.strip().splitlines()[0][:60]!r}, not this entry"
                )
    return messages


def parse_skill_anchors(baseinfo_text: str) -> tuple[str, ...]:
    """Parse the candidate's real toolset from baseinfo's SKILL ANCHORS section.

    Lines look like "Languages: JavaScript/Node.js, Java, Python, ..." — every
    comma-separated token after a label is an anchor. Returns lowercase tokens;
    empty when the profile has no such section (check disabled).
    """
    match = re.search(
        r"==\s*SKILL ANCHORS\s*==(.*?)(?:\n==\s|\Z)",
        baseinfo_text,
        re.DOTALL | re.IGNORECASE,
    )
    if not match:
        return ()
    anchors: list[str] = []
    for line in match.group(1).splitlines():
        _, _, values = line.partition(":")
        for token in (values if values else line).split(","):
            cleaned = token.strip().lower()
            if cleaned and len(cleaned) < 60:
                anchors.append(cleaned)
                # "JavaScript/Node.js" should also anchor its parts.
                for part in cleaned.split("/"):
                    part = part.strip()
                    if part and part not in anchors:
                        anchors.append(part)
    return tuple(dict.fromkeys(anchors))


def parse_skill_anchor_display(baseinfo_text: str) -> dict[str, str]:
    """Map each lowercase skill anchor to its originally-cased form.

    Mirrors parse_skill_anchors' tokenizing exactly, but keeps the raw casing
    ("PostgreSQL") instead of lowercasing, so the prompt can show tools with
    correct capitalization instead of the lowercase form used for matching.
    First occurrence wins; empty when the profile has no SKILL ANCHORS section.
    """
    match = re.search(
        r"==\s*SKILL ANCHORS\s*==(.*?)(?:\n==\s|\Z)",
        baseinfo_text,
        re.DOTALL | re.IGNORECASE,
    )
    if not match:
        return {}
    display: dict[str, str] = {}
    for line in match.group(1).splitlines():
        _, _, values = line.partition(":")
        for token in (values if values else line).split(","):
            cleaned = token.strip()
            key = cleaned.lower()
            if cleaned and len(cleaned) < 60:
                display.setdefault(key, cleaned)
                for part in cleaned.split("/"):
                    part = part.strip()
                    part_key = part.lower()
                    if part:
                        display.setdefault(part_key, part)
    return display


def _infer_baseinfo_section(section_name: str) -> str:
    """Map a template \\section name to a baseinfo == SECTION == header."""
    name_lower = section_name.lower().strip()
    if "experience" in name_lower or "work" in name_lower:
        return "EXPERIENCE"
    if "project" in name_lower:
        return "PROJECTS"
    if "volunteer" in name_lower:
        return "VOLUNTEER"
    if "education" in name_lower:
        return "EDUCATION"
    return "EXPERIENCE"
