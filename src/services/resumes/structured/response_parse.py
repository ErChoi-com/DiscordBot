"""Reading a model's reply: JSON extraction with repair for LaTeX escapes
and truncated output, and parse_structured_response.
"""

from __future__ import annotations

import json
import re

from .catalog import StructuredSelection, TemplateCatalog
from .template_parse import _slugify


_VALID_JSON_STRING_ESCAPES = set('"\\/bfnrtu')


# LaTeX commands whose first letter collides with a valid JSON escape: a model
# emitting ``\textbf`` unescaped parses as TAB + ``extbf`` and the PDF renders
# literal "extbf". When the text after the backslash spells one of these, the
# backslash is LaTeX, not a JSON escape.
_LATEX_JSON_ESCAPE_COLLISIONS = re.compile(
    r"(?:textbf|textit|texttt|textsc|times|frac|bullet|newline|underline)(?![a-zA-Z])"
)


def _json_repair_state(fragment: str) -> tuple[bool, list[str]]:
    """Scan a JSON fragment and return (inside_string, open bracket stack)."""
    stack: list[str] = []
    in_string = False
    escape = False
    for char in fragment:
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char == "}" and stack and stack[-1] == "{":
            stack.pop()
        elif char == "]" and stack and stack[-1] == "[":
            stack.pop()
    return in_string, stack


def _salvage_truncated_json(fragment: str) -> dict | None:
    """Recover a usable dict from a truncated JSON fragment.

    Models hitting their output-token limit die mid-response; discarding the
    whole payload loses every bullet that DID arrive. Close the open string,
    drop the dangling tail back to the previous comma/opener when needed, and
    append the missing closers — parse_structured_response tolerates any
    missing keys.
    """
    cut = len(fragment)
    for _ in range(16):
        frag = fragment[:cut]
        in_string, stack = _json_repair_state(frag)
        if not stack and not in_string:
            return None  # nothing open — not a truncation problem
        candidate = frag + ('"' if in_string else "")
        candidate = candidate.rstrip()
        while candidate and candidate[-1] in ",:":
            candidate = candidate[:-1].rstrip()
        candidate += "".join("}" if opener == "{" else "]" for opener in reversed(stack))
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            next_cut = max(
                fragment.rfind(",", 0, cut - 1),
                fragment.rfind("{", 0, cut - 1),
                fragment.rfind("[", 0, cut - 1),
            )
            if next_cut <= 0:
                return None
            cut = next_cut
            continue
        return parsed if isinstance(parsed, dict) and parsed else None
    return None


def extract_json_object(text: str) -> dict | None:
    """Tolerantly pull the first balanced JSON object out of an LLM response.

    Models routinely emit LaTeX bullet text verbatim inside JSON string
    values (e.g. ``reduced errors by 41\\%``). ``\\%`` is not a valid JSON
    escape, so a strict ``json.loads`` rejects the entire payload. While
    scanning for the balanced ``{...}`` span, double any backslash not
    followed by a recognized JSON escape character so those sequences
    survive parsing instead of silently killing the whole response. A
    backslash followed by a valid escape letter is still doubled when the
    letters spell a LaTeX command (``\\textbf`` is not a tab).
    """
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()

    start = cleaned.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    repaired: list[str] = []
    for index in range(start, len(cleaned)):
        char = cleaned[index]
        if in_string:
            if escape:
                escape = False
                repaired.append(char)
                continue
            if char == "\\":
                escape = True
                nxt = cleaned[index + 1] if index + 1 < len(cleaned) else ""
                if nxt not in _VALID_JSON_STRING_ESCAPES or _LATEX_JSON_ESCAPE_COLLISIONS.match(
                    cleaned, index + 1
                ):
                    repaired.append("\\")
                repaired.append(char)
                continue
            if char == '"':
                in_string = False
            repaired.append(char)
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        repaired.append(char)
        if char == "}" and depth == 0:
            candidate = "".join(repaired)
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                return None
            return parsed if isinstance(parsed, dict) else None
    # The braces never balanced: the response was truncated mid-payload
    # (output-token limit, dropped connection). Salvage what arrived.
    return _salvage_truncated_json("".join(repaired))


def parse_structured_response(
    text: str,
    catalog: TemplateCatalog,
) -> StructuredSelection | None:
    """Turn raw LLM output into a validated selection, or None if unusable."""
    payload = extract_json_object(text)
    if payload is None:
        return None

    known_ids = {entry.entry_id for entry in catalog.entries}
    # Models occasionally key by entry title or a re-slugged variant instead of
    # the exact entry_id; resolve those instead of discarding the work.
    alias_map: dict[str, str] = {}
    for entry in catalog.entries:
        alias_map[entry.entry_id] = entry.entry_id
        alias_map[_slugify(entry.title)] = entry.entry_id
        alias_map[entry.title.lower()] = entry.entry_id

    def _resolve_entry_id(raw_key: object) -> str | None:
        key = str(raw_key).strip()
        if key in known_ids:
            return key
        return alias_map.get(key.lower()) or alias_map.get(_slugify(key))

    ranking: list[str] = []
    ranking_raw = payload.get("ranking")
    if isinstance(ranking_raw, list):
        for item in ranking_raw:
            resolved = _resolve_entry_id(item)
            if resolved is not None and resolved not in ranking:
                ranking.append(resolved)

    def _coerce_bullet_text(item: object) -> str:
        # Tolerate {"text": "..."} / {"bullet": "..."} wrappers.
        if isinstance(item, dict):
            for key in ("text", "bullet", "content", "value"):
                value = item.get(key)
                if isinstance(value, str):
                    return value
            return ""
        return str(item) if isinstance(item, (str, int, float)) else ""

    bullets_raw = payload.get("bullets")
    bullets: dict[str, list[str]] = {}
    if isinstance(bullets_raw, dict):
        for entry_key, entry_bullets in bullets_raw.items():
            resolved = _resolve_entry_id(entry_key)
            if resolved is None or not isinstance(entry_bullets, list):
                continue
            bullets[resolved] = [_coerce_bullet_text(item) for item in entry_bullets]

    keywords_raw = payload.get("keywords")
    keywords = (
        [str(item) for item in keywords_raw if isinstance(item, (str, int, float))]
        if isinstance(keywords_raw, list)
        else []
    )

    core_work: dict[str, str] = {}
    core_work_raw = payload.get("core_work")
    if isinstance(core_work_raw, dict):
        for entry_key, phrase in core_work_raw.items():
            resolved = _resolve_entry_id(entry_key)
            if resolved is None or not isinstance(phrase, str) or not phrase.strip():
                continue
            core_work[resolved] = phrase.strip()

    exclusions: list[str] = []
    for key in ("exclude", "exclusions", "omit"):
        raw = payload.get(key)
        if isinstance(raw, list):
            for item in raw:
                resolved = _resolve_entry_id(item)
                if resolved is not None and resolved not in exclusions:
                    exclusions.append(resolved)
            break

    def _parse_index_map(key: str) -> dict[str, list[int]]:
        result: dict[str, list[int]] = {}
        raw = payload.get(key)
        if isinstance(raw, dict):
            for entry_key, indices in raw.items():
                resolved = _resolve_entry_id(entry_key)
                if resolved is None or not isinstance(indices, list):
                    continue
                cleaned = [
                    int(i) for i in indices if isinstance(i, (int, float)) and int(i) >= 0
                ]
                if cleaned:
                    result[resolved] = cleaned
        return result

    weak_bullets = _parse_index_map("weak_bullets")
    bullet_order = _parse_index_map("bullet_order")

    featured: list[str] = []
    featured_raw = payload.get("featured")
    if isinstance(featured_raw, list):
        for item in featured_raw:
            resolved = _resolve_entry_id(item)
            if resolved is not None and resolved not in featured:
                featured.append(resolved)

    header_tech: dict[str, list[str]] = {}
    header_tech_raw = payload.get("header_tech")
    if isinstance(header_tech_raw, dict):
        for entry_key, tools in header_tech_raw.items():
            resolved = _resolve_entry_id(entry_key)
            if resolved is None or not isinstance(tools, list):
                continue
            cleaned_tools = [
                str(item).strip() for item in tools if isinstance(item, (str, int, float)) and str(item).strip()
            ]
            if cleaned_tools:
                header_tech[resolved] = cleaned_tools

    return StructuredSelection(
        ranking=ranking,
        bullets=bullets,
        keywords=keywords,
        core_work=core_work,
        exclusions=exclusions,
        weak_bullets=weak_bullets,
        bullet_order=bullet_order,
        header_tech=header_tech,
        featured=featured,
    )
