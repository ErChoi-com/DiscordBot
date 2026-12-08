"""Revising a posted resume: replying to its PDF with `.resumebuild (...)`.

When the bot posts a structured resume it records that build here, keyed by
the Discord message that carries the PDF: the listing, the profile, the mode
and the writer's decisions as the auditor left them. A reply to that message
then hands the writer its own draft plus the reply's request ("reword it and
include more figures") as an edit, instead of starting over: what the person
asked to keep stays, and the auditor still checks the result.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Records kept; the oldest go first. A record is a few KB, and a reply to a
#: PDF older than this many builds starts a fresh build instead.
MAX_REVISIONS = 500

#: The StructuredSelection fields a draft carries, under the names the
#: writer's JSON format uses (response_parse reads "exclude" as exclusions).
_DRAFT_FIELDS = {
    "ranking": "ranking", "bullets": "bullets", "keywords": "keywords", "exclude": "exclusions",
    "bullet_order": "bullet_order", "header_tech": "header_tech", "weak_bullets": "weak_bullets",
    "core_work": "core_work", "featured": "featured",
}


@dataclass(slots=True)
class Revision:
    """One posted build, as a reply to its PDF needs it."""

    title: str
    posting_url: str
    apply_url: str | None
    source_message: str
    profile_key: str
    aggressive: bool
    strong_aggressive: bool
    user_directive: str
    draft: dict[str, Any] = field(default_factory=dict)


def selection_draft(selection: Any) -> dict[str, Any]:
    """`selection` in the writer's own JSON format, empty slots dropped."""
    draft: dict[str, Any] = {}
    for key, attr in _DRAFT_FIELDS.items():
        value = getattr(selection, attr, None)
        if value:
            draft[key] = value
    return draft


def _path(root: Path, message_id: int | str) -> Path:
    return root / f"{int(message_id)}.json"


def save_revision(root: Path, message_id: int | str, revision: Revision) -> None:
    """Record `revision` for the message that posted its PDF. Best effort: a
    failed write only means that PDF cannot be revised by reply."""
    try:
        root.mkdir(parents=True, exist_ok=True)
        _path(root, message_id).write_text(json.dumps(asdict(revision), ensure_ascii=False), encoding="utf-8")
        records = sorted(root.glob("*.json"), key=lambda p: p.stat().st_mtime)
        for stale in records[:-MAX_REVISIONS]:
            stale.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("Could not record resume revision %s: %s", message_id, exc)


def load_revision(root: Path, message_id: int | str | None) -> Revision | None:
    """The build posted as `message_id`, or None when there is no record."""
    if message_id is None:
        return None
    try:
        data = json.loads(_path(root, message_id).read_text(encoding="utf-8"))
        return Revision(**data)
    except (OSError, ValueError, TypeError):
        return None


def revision_prompt_block(draft: dict[str, Any], request: str) -> str:
    """The writer's brief for an edit: its previous draft and what to change."""
    return (
        "\n\nREVISION. The candidate already has a resume built from this listing\n"
        "(PREVIOUS DRAFT below, in the same JSON format you return) and replied to\n"
        "it asking for a change (EDIT REQUEST). Start from the previous draft and\n"
        "return the COMPLETE JSON again. Change what the request asks for, across\n"
        "every bullet it applies to; keep everything it does not mention as it is\n"
        "(entries, order, wording). Every rule above still applies to what you\n"
        "change.\n"
        f"EDIT REQUEST: {request}\n"
        "PREVIOUS DRAFT:\n" + json.dumps(draft, ensure_ascii=False) + "\n"
    )
