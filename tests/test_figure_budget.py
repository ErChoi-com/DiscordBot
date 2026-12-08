"""The auditor's figure budget: one added figure per entry that has none,
never a second on an entry the writer already quantified, and a single digit
is not a figure (strong trial wide_s10, 2026-11-14: about 28 replies a run
were rejected for a figure like '3 phases' the prompt never said was too small).
"""
from __future__ import annotations

import pytest

from resume_profile_fixture import frozen_profile_dir
from services.resumes.structured import StructuredSelection, load_structured_profile
from services.resumes.structured.metrics import apply_metric_injection, build_metric_injection_items

PROFILE_DIR = frozen_profile_dir()
CATALOG = load_structured_profile(PROFILE_DIR / "template.tex", PROFILE_DIR / "baseinfo.txt")
pytestmark = pytest.mark.skipif(CATALOG is None, reason="frozen profile fixture not available")


def _two_entries() -> tuple[str, str]:
    entries = [e for e in CATALOG.entries if len(e.bullets) >= 2]
    return entries[0].entry_id, entries[1].entry_id


def test_an_entry_with_any_number_is_not_offered_another() -> None:
    bare, counted = _two_entries()
    selection = StructuredSelection(bullets={
        bare: ["Built a scheduler for background scrapes.", "Wrote the setup guide."],
        counted: ["Routed a board over 3 PCB revisions.", "Wrote the bring-up notes."],
    })
    items, id_map = build_metric_injection_items(CATALOG, selection, every_bullet=True)
    assert {entry for entry, _ in id_map.values()} == {bare}
    assert len(items) == 2


def test_one_figure_per_entry_and_a_single_digit_is_rejected() -> None:
    bare, other = _two_entries()
    selection = StructuredSelection(bullets={
        bare: ["Built a scheduler for background scrapes.", "Wrote the setup guide."],
        other: ["Routed a sensor board.", "Wrote the bring-up notes."],
    })
    _, id_map = build_metric_injection_items(CATALOG, selection, every_bullet=True)
    ids = {key: item for item, key in id_map.items()}
    notes = apply_metric_injection(selection, {
        str(ids[(bare, 0)]): "Built a scheduler for background scrapes across 40 workers.",
        str(ids[(bare, 1)]): "Wrote the setup guide for 25 contributors.",
        str(ids[(other, 0)]): "Routed a sensor board over 3 revisions.",
    }, id_map)
    assert selection.bullets[bare] == ["Built a scheduler for background scrapes across 40 workers.", "Wrote the setup guide."]
    assert selection.bullets[other][0] == "Routed a sensor board."
    assert sorted(n.split(": ", 1)[1] for n in notes) == [
        "metric added", "rejected (entry already given a figure)", "rejected (no figure added)"]
