"""Keeping a profile's template and baseinfo in step: untagged entries are
detected and tagged on disk, and unbalanced list macros are closed.
"""

from __future__ import annotations

import re
from pathlib import Path

from .catalog import CATEGORY_TAG_PATTERN, LIST_CONVENTIONS, SECTION_PATTERN
from .template_parse import _extract_entry_title, _infer_baseinfo_section, _live_section_matches, parse_baseinfo_blocks, parse_skill_anchors, parse_template_catalog
from .consistency import _strip_line_comments


def _strip_comment_blocks(text: str) -> str:
    """Remove \\begin{comment}...\\end{comment} blocks from template text."""
    return re.sub(
        r"\\begin\{comment\}.*?\\end\{comment\}",
        "",
        text,
        flags=re.DOTALL,
    )


def _blank_comment_blocks(text: str) -> str:
    """Blank out comment blocks, keeping every other character in place.

    Same effect as _strip_comment_blocks for pattern matching, but offsets and
    line numbers still address the original text, so a match can be mapped back
    to the line it came from.
    """
    return re.sub(
        r"\\begin\{comment\}.*?\\end\{comment\}",
        lambda m: re.sub(r"[^\n]", " ", m.group(0)),
        text,
        flags=re.DOTALL,
    )


# Matches an entry-shaped block: a header line followed (within a few lines) by
# a bullet list. Used to detect entries that the tag-aware parser missed because
# they lack a % [tag] line.
#
# Two header conventions, because real uploads use both. The plain one puts the
# title in \textbf{} on the header line. The Jake-style one calls a macro
# (\resumeSubheading, \resumeProjectHeading) whose braced arguments frequently
# start on the NEXT line — the most widely copied engineering template there is,
# and every entry in it was invisible here while this pattern was \textbf-only.
_ENTRY_HEADER_PATTERN = re.compile(
    r"^([ \t]*(?:\\textbf\{[^}]+\}|\\resume(?:Subheading|ProjectHeading)\b).*)$",
    re.MULTILINE,
)


# Characters of lookahead used to find a macro header's title when its braced
# arguments are not on the macro's own line.
_MACRO_TITLE_WINDOW = 400


def _infer_tag(title: str, existing_tags: set[str]) -> str:
    """Derive a short category slug from an entry title, avoiding collisions."""
    # Drop trailing punctuation and common suffixes
    cleaned = re.sub(r"\s*[-–—,|].*", "", title).strip()
    words = re.findall(r"[a-z]+", cleaned.lower())
    # Skip generic leading words
    skip = {"senior", "junior", "lead", "intern", "co", "op", "coop", "student"}
    candidate_words = [w for w in words if w not in skip]
    slug = candidate_words[0] if candidate_words else (words[0] if words else "entry")
    if slug not in existing_tags:
        return slug
    # Try two-word slug
    if len(candidate_words) >= 2:
        two_word = f"{candidate_words[0]}_{candidate_words[1]}"
        if two_word not in existing_tags:
            return two_word
    # Append numeric suffix
    n = 2
    while f"{slug}{n}" not in existing_tags:
        return f"{slug}{n}"
    while True:
        n += 1
        candidate = f"{slug}{n}"
        if candidate not in existing_tags:
            return candidate


def _extract_bold_tools(bullets_text: str) -> list[str]:
    """Extract \\textbf{...} tool names from bullet text."""
    tools: list[str] = []
    for match in re.finditer(r"\\textbf\{([^}]+)\}", bullets_text):
        tool = match.group(1).strip().rstrip(",")
        if tool and len(tool) < 40:
            tools.append(tool)
    return tools


def _detect_untagged_entries(
    template_text: str,
    parsed_entry_titles: set[str],
) -> list[tuple[str, str, str, int]]:
    """Find entry-shaped blocks in the template that the parser missed.

    Returns [(header_line, title, section_name, line_index), ...] for each
    untagged entry that is not inside a comment block and was not already
    parsed. `line_index` addresses the header's line in `template_text`, and
    the caller needs it: a Jake-style header line is the bare macro
    `\\resumeSubheading`, so several entries share the same header TEXT and
    only the position tells them apart.

    Comment blocks are blanked rather than cut so that every offset here is an
    offset into `template_text` itself.
    """
    uncommented = _blank_comment_blocks(template_text)
    begin_doc = uncommented.find("\\begin{document}")
    end_doc = uncommented.rfind("\\end{document}")
    if begin_doc == -1 or end_doc == -1:
        return []
    body = uncommented[begin_doc:end_doc]

    sections = list(SECTION_PATTERN.finditer(body))
    if not sections:
        return []

    # Build a map of line positions to section names
    section_ranges: list[tuple[int, int, str]] = []
    for i, sec_match in enumerate(sections):
        sec_end = sections[i + 1].start() if i + 1 < len(sections) else len(body)
        section_ranges.append((sec_match.start(), sec_end, sec_match.group(1).strip()))

    untagged: list[tuple[str, str, str, int]] = []
    # Normalise parsed titles for fuzzy matching
    parsed_normalised = {re.sub(r"[^a-z0-9]+", "", t.lower()) for t in parsed_entry_titles}

    for header_match in _ENTRY_HEADER_PATTERN.finditer(body):
        header_line = header_match.group(1).strip()
        # Check if this header is followed by a bullet list within 5 lines.
        # The list must belong to THIS header: a \section between the two means
        # the list opens the next section, not this line's entry. Without that
        # test the last line of a Skills section ("\textbf{Analysis:} Abaqus,
        # LS-DYNA") claimed the first itemize of the Experience section below
        # it, and every seed profile got a bogus [analysis] entry tag.
        after = body[header_match.end():header_match.end() + 500]
        has_bullets = False
        for list_begin_pat, _, _, _ in LIST_CONVENTIONS:
            list_match = re.search(list_begin_pat, after[:300])
            if list_match and not SECTION_PATTERN.search(after[: list_match.start()]):
                has_bullets = True
                break
        if not has_bullets:
            continue

        title = _extract_entry_title(header_line)
        if "\\" in title:
            # A macro header whose braced arguments begin on a later line, so
            # the title is not on the header line at all.
            title = _extract_entry_title(
                body[header_match.start() : header_match.end() + _MACRO_TITLE_WINDOW]
            )
        title_normalised = re.sub(r"[^a-z0-9]+", "", title.lower())
        if title_normalised in parsed_normalised:
            continue

        # Check the line before this header for a tag
        preceding = body[:header_match.start()].rstrip()
        last_line = preceding.rsplit("\n", 1)[-1].strip() if preceding else ""
        if CATEGORY_TAG_PATTERN.match(last_line):
            continue

        # Determine which section this belongs to
        section_name = "Experience"
        for sec_start, sec_end, sec_name in section_ranges:
            if sec_start <= header_match.start() < sec_end:
                section_name = sec_name
                break

        # Education is chrome in this pipeline: it is rendered verbatim and
        # never tailored. Tagging a degree line would hand the model a degree
        # to rank and rewrite, and on a Jake-style template the GPA subheading
        # is entry-shaped, so it is caught here rather than by luck.
        if _infer_baseinfo_section(section_name) == "EDUCATION":
            continue

        line_index = uncommented.count("\n", 0, begin_doc + header_match.start())
        untagged.append((header_line, title, section_name, line_index))

    return untagged


def _insert_tag_above(
    template_text: str,
    header_line: str,
    tag: str,
    line_index: int,
) -> str | None:
    """Put `% [tag]` on its own line above `line_index`.

    Addressed by position, not by a substring replace over the whole file,
    because a replace lands in the wrong place on exactly the templates this
    exists for. A Jake-style header line is the bare macro `\\resumeSubheading`,
    whose first occurrence in the file is its own `\\newcommand` definition in
    the preamble, and whose later occurrences are all identical — every tag
    landed one entry early and the last entry was tagged twice.

    Returns None when the line no longer holds that header or already carries a
    tag, so the caller can skip the entry rather than write a baseinfo stub for
    a tag no template line has.
    """
    lines = template_text.split("\n")
    if not 0 <= line_index < len(lines) or lines[line_index].strip() != header_line:
        return None
    previous = next(
        (lines[j].strip() for j in range(line_index - 1, -1, -1) if lines[j].strip()),
        "",
    )
    if CATEGORY_TAG_PATTERN.match(previous):
        return None
    # Column zero, whatever the header's own indentation: the tag pattern
    # anchors the % to the start of the line, so an indented tag is written
    # but never read back — the template looks migrated and parses as untagged.
    lines.insert(line_index, f"% [{tag}]")
    return "\n".join(lines)


def sync_template_baseinfo(
    template_path: Path,
    baseinfo_path: Path,
    template_text: str,
    baseinfo_text: str,
    parsed_entry_titles: set[str],
    dry_run: bool = False,
) -> tuple[str, str, list[str]]:
    """Detect and fix untagged template entries and missing baseinfo blocks.

    Writes fixes to disk and returns (new_template_text, new_baseinfo_text,
    log_messages).  Returns the original texts unchanged when nothing needs
    fixing.  With `dry_run`, the same texts are computed and returned but
    nothing is written — used to check that a proposed set of tags actually
    parses before any of it reaches the profile folder.
    """
    messages: list[str] = []
    untagged = _detect_untagged_entries(template_text, parsed_entry_titles)
    if not untagged:
        return template_text, baseinfo_text, messages

    existing_tags: set[str] = set()
    for m in CATEGORY_TAG_PATTERN.finditer(template_text):
        for part in m.group(1).split(","):
            existing_tags.add(part.strip())

    baseinfo_blocks_existing = set(parse_baseinfo_blocks(baseinfo_text)[0].keys())
    new_template = template_text
    new_baseinfo = baseinfo_text

    # Every tag inserted pushes the lines below it down by one, and the line
    # indices were measured on the original text.
    inserted = 0
    for header_line, title, section_name, line_index in untagged:
        tag = _infer_tag(title, existing_tags)

        # Insert % [tag] above the header line in template
        tagged_template = _insert_tag_above(
            new_template, header_line, tag, line_index + inserted,
        )
        if tagged_template is None:
            continue
        new_template = tagged_template
        inserted += 1
        existing_tags.add(tag)
        messages.append(f"Auto-tagged entry {title!r} as [{tag}]")

        # Add baseinfo block if missing
        if tag not in baseinfo_blocks_existing:
            baseinfo_section = _infer_baseinfo_section(section_name)
            # Find the section in baseinfo and append the block there
            section_pattern = re.compile(
                rf"^==\s*{re.escape(baseinfo_section)}\s*==\s*$",
                re.MULTILINE | re.IGNORECASE,
            )
            section_match = section_pattern.search(new_baseinfo)
            if section_match:
                # Find the next == section or end of text to insert before it
                next_section = re.search(
                    r"^==\s",
                    new_baseinfo[section_match.end():],
                    re.MULTILINE,
                )
                if next_section:
                    insert_pos = section_match.end() + next_section.start()
                    new_baseinfo = (
                        new_baseinfo[:insert_pos].rstrip()
                        + f"\n\n[{tag}] {title}\nNotes:\n\n"
                        + new_baseinfo[insert_pos:]
                    )
                else:
                    # Before the next top-level section (like SKILL ANCHORS)
                    remaining = new_baseinfo[section_match.end():]
                    next_top = re.search(r"^==\s", remaining, re.MULTILINE)
                    if next_top:
                        insert_pos = section_match.end() + next_top.start()
                        new_baseinfo = (
                            new_baseinfo[:insert_pos].rstrip()
                            + f"\n\n[{tag}] {title}\nNotes:\n\n"
                            + new_baseinfo[insert_pos:]
                        )
                    else:
                        new_baseinfo = (
                            new_baseinfo.rstrip()
                            + f"\n\n[{tag}] {title}\nNotes:\n"
                        )
            else:
                new_baseinfo = (
                    new_baseinfo.rstrip()
                    + f"\n\n== {baseinfo_section} ==\n\n[{tag}] {title}\nNotes:\n"
                )
            baseinfo_blocks_existing.add(tag)
            messages.append(f"Added baseinfo stub for [{tag}] {title}")

        # Extract bold tools from the entry's bullets and add to SKILL ANCHORS
        # Find the entry's bullets in the uncommented template
        uncommented = _strip_comment_blocks(template_text)
        entry_start = uncommented.find(header_line)
        if entry_start != -1:
            # Bound the window to THIS entry. A fixed 3000-character slice ran
            # past the entry's own bullets into the next entries and harvested
            # their \textbf{} headers, so adding one untagged project inserted
            # "Frontend Development Intern", "Electrical Team Member" and
            # "Machine Learning Intern" into SKILL ANCHORS as if they were
            # tools — anchors that then feed tool grounding and bolding.
            body_start = entry_start + len(header_line)
            end_match = re.search(
                r"\\end\{itemize\}|\\resumeItemListEnd|^%\s*\[",
                uncommented[body_start : body_start + 3000],
                re.MULTILINE,
            )
            entry_chunk = uncommented[
                body_start : body_start + (end_match.end() if end_match else 3000)
            ]
            tools = _extract_bold_tools(entry_chunk)
            if tools:
                existing_anchors = set(parse_skill_anchors(new_baseinfo))
                new_tools = [
                    t for t in tools
                    if t.lower() not in existing_anchors
                    and len(t) > 1
                ]
                if new_tools:
                    anchor_match = re.search(
                        r"==\s*SKILL ANCHORS\s*==",
                        new_baseinfo,
                        re.IGNORECASE,
                    )
                    if anchor_match:
                        tools_line = f"From {title.split(',')[0].strip()}: {', '.join(new_tools)}\n"
                        new_baseinfo = new_baseinfo.rstrip() + "\n" + tools_line
                        messages.append(
                            f"Added skill anchors from {title!r}: {', '.join(new_tools)}"
                        )

    if not dry_run:
        if new_template != template_text:
            template_path.write_text(new_template, encoding="utf-8")
        if new_baseinfo != baseinfo_text:
            baseinfo_path.write_text(new_baseinfo, encoding="utf-8")

    return new_template, new_baseinfo, messages


# \resumeItemListStart / \resumeItemListEnd and friends: the Start/End naming
# convention the Jake-style templates use for every list wrapper, including the
# section wrappers this module keeps as chrome rather than parsing.
_LIST_MACRO_PAIR_PATTERN = re.compile(r"\\([a-zA-Z]+?)(Start|End)\b")


def _unbalanced_environments(template_text: str) -> list[str]:
    """Names of environments or Start/End macro pairs the body leaves open.

    The structured pipeline renders from verbatim template parts, so its
    promise that the output always compiles is inherited from the template. A
    template that does not balance its own lists cannot keep that promise: one
    live profile opens four section wrappers and closes one, and neither it nor
    anything rendered from it produces a PDF. Such a template is better off on
    the legacy path, where the model rewrites the document wholesale and the
    repair pass can still land a compile.
    """
    begin_doc = template_text.find("\\begin{document}")
    end_doc = template_text.rfind("\\end{document}")
    if begin_doc == -1 or end_doc == -1:
        return ["document"]
    body = _strip_line_comments(
        _strip_comment_blocks(
            template_text[begin_doc + len("\\begin{document}") : end_doc]
        )
    )
    opened: dict[str, int] = {}
    closed: dict[str, int] = {}
    for name in re.findall(r"\\begin\{([a-zA-Z*]+)\}", body):
        opened[name] = opened.get(name, 0) + 1
    for name in re.findall(r"\\end\{([a-zA-Z*]+)\}", body):
        closed[name] = closed.get(name, 0) + 1
    for base, side in _LIST_MACRO_PAIR_PATTERN.findall(body):
        counter = opened if side == "Start" else closed
        counter[base] = counter.get(base, 0) + 1
    return sorted(
        name
        for name in set(opened) | set(closed)
        if opened.get(name, 0) != closed.get(name, 0)
    )


def _close_unclosed_list_macros(template_text: str) -> str:
    """Close `\\fooStart` wrappers a section leaves open, just before the next
    section (or \\end{document}). Hand-edited Jake-style templates often open
    `\\resumeSubHeadingListStart` per section and close it once (2026-09-14)."""
    begin = template_text.find("\\begin{document}")
    end = template_text.rfind("\\end{document}")
    if begin == -1 or end == -1:
        return template_text
    body = template_text[begin:end]
    cuts = [match.start() for match in _live_section_matches(body)] + [len(body)]
    pieces, previous = [], 0
    for cut in cuts:
        chunk = body[previous:cut]
        counts: dict[str, int] = {}
        for line in chunk.splitlines():
            code = re.split(r"(?<!\\)%", line, maxsplit=1)[0]
            for base, side in _LIST_MACRO_PAIR_PATTERN.findall(code):
                counts[base] = counts.get(base, 0) + (1 if side == "Start" else -1)
        missing = "".join(f"  \\{base}End\n" for base, open_count in counts.items() if open_count > 0 for _ in range(open_count))
        stripped = chunk.rstrip()
        pieces.append(stripped + ("\n" + missing if missing else "") + chunk[len(stripped):])
        previous = cut
    return template_text[:begin] + "".join(pieces) + template_text[end:]


def _seed_structured_tags(
    template_path: Path,
    baseinfo_path: Path,
    template_text: str,
    baseinfo_text: str,
) -> tuple[str, str, list[str]]:
    """Give a wholly untagged template its first `% [category]` tags.

    Same detection and same writer as the auto-sync — the only difference is
    that there is no catalog yet, so nothing is known to be parsed already.

    The proposed tags are computed WITHOUT touching the profile folder and are
    accepted only if the tagged template parses into at least one entry. A
    template that cannot be parsed, or that does not balance its own list
    environments, keeps the legacy path with its files exactly as they were,
    rather than being left half-tagged and structured-in-name.
    Returns the texts to use (unchanged when nothing was applied).
    """
    repaired = _close_unclosed_list_macros(template_text)
    if repaired != template_text and not _unbalanced_environments(repaired):
        messages_prefix = [
            f"{template_path.parent.name}: closed list macros the template left open before its next section"
        ]
        template_text = repaired
    else:
        messages_prefix = []
    unbalanced = _unbalanced_environments(template_text)
    if unbalanced:
        return template_text, baseinfo_text, [
            f"{template_path.parent.name}: kept on the legacy path - template.tex "
            f"leaves {', '.join(unbalanced)} unbalanced, so it does not compile "
            "as written"
        ]
    candidate_template, _, messages = sync_template_baseinfo(
        template_path,
        baseinfo_path,
        template_text,
        baseinfo_text,
        set(),
        dry_run=True,
    )
    if not messages:
        return template_text, baseinfo_text, messages_prefix
    candidate = parse_template_catalog(candidate_template)
    if candidate is None or not candidate.entries:
        return template_text, baseinfo_text, messages_prefix
    synced_template, synced_baseinfo, sync_messages = sync_template_baseinfo(
        template_path, baseinfo_path, template_text, baseinfo_text, set(),
    )
    return synced_template, synced_baseinfo, messages_prefix + sync_messages
