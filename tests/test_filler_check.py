"""The checker pass (services.resumes.filler_check): it may only delete.

The guards run on real selections from a real profile catalog, and the last
test sends a checker reply through the resume auditor and renders the
page, so a cut that the guards accept is shown to leave the LaTeX.
"""
from __future__ import annotations

import json

import pytest

from resume_profile_fixture import frozen_profile_dir
from services.resumes import filler_check as fc
from services.resumes import providers, resume_auditor
from services.resumes.structured import StructuredSelection, load_structured_profile, render_structured_resume

PROFILE_DIR = frozen_profile_dir()
CATALOG = load_structured_profile(PROFILE_DIR / "template.tex", PROFILE_DIR / "baseinfo.txt")
pytestmark = pytest.mark.skipif(CATALOG is None, reason="frozen profile fixture not available")

PADDED = (
    "Built a \\textbf{Python} scheduler that preempts background scrapes for interactive "
    "commands, demonstrating critical thinking and problem-solving."
)


def _selection(text: str = PADDED) -> tuple[StructuredSelection, str]:
    entry = next(e for e in CATALOG.entries if len(e.bullets) >= 2)
    return StructuredSelection(bullets={entry.entry_id: [text] + list(entry.bullets[1:])}), entry.entry_id


FILLER_ONLY = resume_auditor.AuditPlan(fabrication=False, entry_fit=False, figures=False, filler=True)


def _check_filler(selection: StructuredSelection) -> tuple[str, list[str]]:
    audit = resume_auditor.run_resume_audit(None, CATALOG, selection, FILLER_ONLY, "Software Intern", "", None)
    return audit.status, audit.filler_notes


def _trim(selection, trimmed, why="padding"):
    _, id_map = fc.build_filler_check_items(CATALOG, selection)
    return fc.apply_filler_trims(selection, {0: (trimmed, why)}, id_map)


def test_a_trailing_padding_clause_is_cut() -> None:
    selection, entry_id = _selection()
    trimmed = "Built a \\textbf{Python} scheduler that preempts background scrapes for interactive commands."
    notes = _trim(selection, trimmed)
    assert selection.bullets[entry_id][0] == trimmed
    assert notes == [f"{entry_id}[0]: cut 'demonstrating critical thinking and problem-solving' (padding)"]


def test_an_escape_the_reader_dropped_is_put_back() -> None:
    # The reader writes "R&D" and "35%" for "R\&D" and "35\%".
    text = (
        "Led \\textbf{R\\&D} bring-up tests on a 12-bit ADC sensor board, cutting rework by 35\\%, "
        "fostering a culture of excellence."
    )
    selection, entry_id = _selection(text)
    notes = _trim(selection, "Led \\textbf{R&D} bring-up tests on a 12-bit ADC sensor board, cutting rework by 35%.")
    assert selection.bullets[entry_id][0] == (
        "Led \\textbf{R\\&D} bring-up tests on a 12-bit ADC sensor board, cutting rework by 35\\%."
    )
    assert "cut 'fostering a culture of excellence'" in notes[0]


def test_a_figure_added_in_the_same_reply_is_carried_into_the_trim() -> None:
    shown_text = PADDED
    figured = PADDED.rstrip(".") + ", cutting p95 latency by 40\\%."
    selection, entry_id = _selection(figured)
    _, id_map = fc.build_filler_check_items(CATALOG, selection)
    shown = {entry_id: [shown_text]}
    trimmed = "Built a \\textbf{Python} scheduler that preempts background scrapes for interactive commands."
    notes = fc.apply_filler_trims(selection, {0: (trimmed, "padding")}, id_map, shown)
    assert selection.bullets[entry_id][0] == trimmed.rstrip(".") + ", cutting p95 latency by 40\\%."
    assert "cut 'demonstrating critical thinking and problem-solving'" in notes[0]


def test_a_trim_that_rewords_is_refused() -> None:
    selection, entry_id = _selection()
    notes = _trim(selection, "Built a \\textbf{Python} scheduler that prioritizes interactive commands.")
    assert selection.bullets[entry_id][0] == PADDED
    assert notes == [f"{entry_id}[0]: kept (reworded, not trimmed)"]


def test_a_trim_that_reorders_is_refused() -> None:
    selection, entry_id = _selection()
    notes = _trim(selection, "For interactive commands, built a \\textbf{Python} scheduler that preempts background scrapes.")
    assert selection.bullets[entry_id][0] == PADDED
    assert "reworded" in notes[0]


def test_a_trim_that_drops_a_figure_is_refused() -> None:
    text = "Built a \\textbf{Python} scheduler for 40 workers, cutting stall time by 35\\%."
    selection, entry_id = _selection(text)
    notes = _trim(selection, "Built a \\textbf{Python} scheduler for 40 workers.")
    assert selection.bullets[entry_id][0] == text
    assert "drops the figure 35" in notes[0]


def test_an_invented_count_may_be_cut_but_a_real_figure_may_not() -> None:
    # wide_a5 build 22 tacked 'across N <things>' onto every bullet; those
    # numbers are not in the entry's facts, so rule 6 may cut them.
    text = "Built a \\textbf{Python} scheduler for 40 workers across 3 test cycles."
    facts = {}
    selection, entry_id = _selection(text)
    facts[entry_id] = "Built a Python scheduler for 40 workers."
    _, id_map = fc.build_filler_check_items(CATALOG, selection)
    notes = fc.apply_filler_trims(
        selection, {0: ("Built a \\textbf{Python} scheduler for 40 workers.", "formula")}, id_map, facts=facts)
    assert selection.bullets[entry_id][0] == "Built a \\textbf{Python} scheduler for 40 workers."
    assert "cut 'across 3 test cycles'" in notes[0]

    selection, entry_id = _selection(text)
    _, id_map = fc.build_filler_check_items(CATALOG, selection)
    notes = fc.apply_filler_trims(
        selection, {0: ("Built a \\textbf{Python} scheduler across 3 test cycles.", "formula")}, id_map, facts=facts)
    assert selection.bullets[entry_id][0] == text
    assert "drops the figure 40" in notes[0]


def test_an_entrys_only_figure_is_not_cut() -> None:
    # wide_a7: with invented figures cuttable, 13 of 117 entries ended with
    # none. The trim may thin a formula, not leave a role unquantified.
    entry = next(e for e in CATALOG.entries if len(e.bullets) >= 2)
    figured = "Built a \\textbf{Python} scheduler that preempts background scrapes across 3 test cycles."
    bare = "Built a \\textbf{Python} scheduler that preempts background scrapes."
    facts = {entry.entry_id: "Built a Python scheduler."}

    def trim(other: str) -> tuple[list[str], list[str]]:
        selection = StructuredSelection(bullets={entry.entry_id: [figured, other]})
        _, id_map = fc.build_filler_check_items(CATALOG, selection)
        notes = fc.apply_filler_trims(selection, {0: (bare, "formula")}, id_map, facts=facts)
        return selection.bullets[entry.entry_id], notes

    bullets, notes = trim("Wrote the setup guide for new contributors.")
    assert bullets[0] == figured and notes == [f"{entry.entry_id}[0]: kept (drops the entry's only figure)"]
    bullets, notes = trim("Wrote the setup guide for 12 new contributors.")
    assert bullets[0] == bare and "cut 'across 3 test cycles'" in notes[0]


def test_a_trim_may_drop_the_bold_but_not_the_bolded_term() -> None:
    text = (
        "Built a \\textbf{Python} scheduler that preempts background scrapes for interactive "
        "commands in \\textbf{Linux} environments, fostering collaboration."
    )
    selection, entry_id = _selection(text)
    notes = _trim(selection, "Built a \\textbf{Python} scheduler that preempts background scrapes for interactive commands.")
    assert selection.bullets[entry_id][0] == text
    assert notes == [f"{entry_id}[0]: kept (drops Linux)"]
    trimmed = "Built a Python scheduler that preempts background scrapes for interactive commands in Linux environments."
    notes = _trim(selection, trimmed)
    assert selection.bullets[entry_id][0] == trimmed


def test_a_bolded_term_the_facts_never_name_may_be_cut() -> None:
    text = (
        "Built a \\textbf{Python} scheduler that preempts background scrapes for interactive "
        "commands, using \\textbf{Excel} data sheets for component architecture."
    )
    trimmed = "Built a \\textbf{Python} scheduler that preempts background scrapes for interactive commands."
    selection, entry_id = _selection(text)
    _, id_map = fc.build_filler_check_items(CATALOG, selection)
    facts = {entry_id: "Built a Python scheduler that preempts background scrapes."}
    notes = fc.apply_filler_trims(selection, {0: (trimmed, "listing echo")}, id_map, None, facts)
    assert selection.bullets[entry_id][0] == trimmed
    assert "cut 'using excel data sheets for component architecture'" in notes[0]
    # Python is in the facts: it stays even with facts given.
    selection, entry_id = _selection(text)
    notes = fc.apply_filler_trims(selection, {0: ("Built a scheduler that preempts background scrapes for interactive commands.", "")}, id_map, None, facts)
    assert notes == [f"{entry_id}[0]: kept (drops Python)"]


def test_a_trim_with_unbalanced_braces_is_refused() -> None:
    selection, entry_id = _selection()
    notes = _trim(selection, "Built a \\textbf{Python scheduler that preempts background scrapes for interactive commands.")
    assert selection.bullets[entry_id][0] == PADDED
    assert "unbalanced braces" in notes[0]


def test_a_trim_that_guts_the_bullet_is_refused() -> None:
    selection, entry_id = _selection()
    notes = _trim(selection, "Built a \\textbf{Python} scheduler.")
    assert selection.bullets[entry_id][0] == PADDED
    assert "most of the bullet" in notes[0]


def test_an_empty_or_echoed_trim_and_bad_ids_change_nothing() -> None:
    selection, entry_id = _selection()
    _, id_map = fc.build_filler_check_items(CATALOG, selection)
    notes = fc.apply_filler_trims(selection, {0: ("", None), 1: (selection.bullets[entry_id][1], None), 99: ("x", None)}, id_map)
    assert notes == [] and selection.bullets[entry_id][0] == PADDED


def test_a_cut_reaches_the_rendered_page(monkeypatch) -> None:

    entry = next(e for e in CATALOG.entries if len(e.bullets) >= 2)
    core = entry.bullets[0].rstrip(".")
    padded = core + ", demonstrating critical thinking and problem-solving."

    def selection_with_padding() -> StructuredSelection:
        return StructuredSelection(bullets={entry.entry_id: [padded] + list(entry.bullets[1:])}, ranking=[entry.entry_id])

    # Control: without the checker the padding reaches the page.
    uncut, _ = render_structured_resume(CATALOG, selection_with_padding())
    assert "critical thinking" in uncut

    selection = selection_with_padding()
    sent: list[str] = []

    def fake_responses(settings, prompt, client_factory, **kwargs):
        sent.append(prompt)
        yield "stub", json.dumps({"bullets": [{"id": 0, "trimmed": core + ".", "why": "padding"}]})

    monkeypatch.setattr(providers, "_provider_switch_candidates", lambda settings: [])
    monkeypatch.setattr(providers, "_iter_provider_responses", fake_responses)
    status, notes = _check_filler(selection)
    assert status == "ok:stub (1 cut)"
    assert "Software Intern" in sent[0] and "critical thinking" in sent[0]
    latex, _ = render_structured_resume(CATALOG, selection)
    assert "critical thinking" not in latex
    assert selection.bullets[entry.entry_id][0] == core + "."


def test_an_unparseable_reply_leaves_the_bullets_alone(monkeypatch) -> None:

    selection, entry_id = _selection()
    monkeypatch.setattr(providers, "_provider_switch_candidates", lambda settings: [])
    monkeypatch.setattr(providers, "_iter_provider_responses", lambda *a, **k: iter([("stub", "not json")]))
    status, notes = _check_filler(selection)
    assert status.startswith("failed:") and notes == []
    assert selection.bullets[entry_id][0] == PADDED
