"""The auditor's skills check: it reads the Skills lines as they will print
and names the items that are not skills ("LLM" and "AODA" under Tools, from
a strong-mode trial, 2026-11-14).

The check only removes. Moving items between lines was tried first and
lost: the render's caps and refills undid half the moves and left one Tools
line 17 items long (wide_s3, 2026-11-14). It also took out real skills
(Python, Java) on postings they did not fit, so code refuses to remove
anything the profile itself lists; whether a posting-only item is junk is
the reader's call.
"""

from __future__ import annotations

from typing import Any

SKILLS_RULES = (
    "List the Skills items a hiring engineer would read as junk:\n"
    "- a concept or buzzword, not a tool ('LLM', 'AI', 'ERP')\n"
    "- a law, regulation or standard body (AODA)\n"
    "- a process or methodology word (Agile, Scrum)\n"
    "- a soft skill or a task ('Documentation', 'Research', 'Communication')\n"
    "- a company name, or an item that does not exist\n"
    "Never list a language, framework, library, database, platform,\n"
    "instrument or named software product: those stay even when the posting\n"
    "does not use them, and named software the posting asks for (LoadRunner,\n"
    "Ansys, Procore, Excel) stays too.\n"
    'Report "skills_remove": [items], or [] when nothing is junk.\n'
)


def apply_skills_removals(
    printed: dict[str, list[str]], reply: Any, owned: frozenset[str],
) -> tuple[frozenset[str], list[str]]:
    """(the lowercased items to drop, notes). An item counts only when it is
    on a printed line and the profile does not list it (`owned`, lowercased)."""
    if not isinstance(reply, list):
        return frozenset(), []
    shown = {item.strip().lower(): item for items in printed.values() for item in items}
    removed: list[str] = []
    kept_owned: list[str] = []
    for raw in reply:
        lowered = str(raw).strip().lower()
        if lowered not in shown or shown[lowered] in removed + kept_owned:
            continue
        (kept_owned if lowered in owned else removed).append(shown[lowered])
    notes = (["skills: removed " + ", ".join(removed)] if removed else []) + (
        ["skills: kept owned " + ", ".join(kept_owned)] if kept_owned else [])
    return frozenset(item.lower() for item in removed), notes
