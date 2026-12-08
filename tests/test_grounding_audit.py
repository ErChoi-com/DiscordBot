"""Grounding-audit tests: the batched LLM-judge stage that demotes tailored
bullets claiming a domain/industry/equipment the entry's verified background
never mentions (found live: a Mechanical Designer listing produced
"ventilation simulation" / "industrial equipment control" bullets that passed
every regex validator)."""
from __future__ import annotations

import json

import pytest

from services.resumes import providers, resume_auditor
from services.resumes.configkey import GeminiSettings
from services.resumes.structured import (
    RenderConfig,
    StructuredSelection,
    apply_grounding_verdicts,
    build_grounding_audit_items,
    grounding_audit_prompt,
    parse_template_catalog,
    render_structured_resume,
)

ENTRY_BLOCK = (
    "% [one]\n"
    "\\textbf{Widget Tool} | \\textit{C++} \\\\\n"
    "\\begin{itemize}\n"
    "  \\item Built a widget renderer in C++ improving frame times by 12\\%.\n"
    "  \\item Documented the widget pipeline for team onboarding.\n"
    "\\end{itemize}"
)


def _mini_template(entry_block: str) -> str:
    return (
        "\\documentclass{article}\n\\begin{document}\n"
        "\\centerline{Name}\n\n"
        "\\section*{Projects}\n\n" + entry_block + "\n\n"
        "\\section*{Skills}\nstuff\n\n"
        "\\end{document}\n"
    )


@pytest.fixture()
def catalog():
    parsed = parse_template_catalog(_mini_template(ENTRY_BLOCK))
    assert parsed is not None
    return parsed


def _settings() -> GeminiSettings:
    return GeminiSettings(api_key="test-key", model="gemini-test")


REWRITTEN = "Documented the widget pipeline for industrial compliance audits."


def _selection(catalog, second_bullet: str = REWRITTEN) -> StructuredSelection:
    entry = catalog.entries[0]
    return StructuredSelection(
        bullets={entry.entry_id: ["", second_bullet]},
    )


# ── build_grounding_audit_items ──────────────────────────────────────────────


def test_build_items_skips_empty_and_canonical_bullets(catalog) -> None:
    entry = catalog.entries[0]
    selection = StructuredSelection(
        bullets={
            entry.entry_id: [
                "Built a widget renderer in C++ improving frame times by 12\\%.",
                REWRITTEN,
            ]
        },
    )
    items, id_map = build_grounding_audit_items(catalog, selection)
    assert len(items) == 1
    assert id_map == {0: (entry.entry_id, 1)}
    assert items[0]["bullet"] == REWRITTEN
    # Grounding is the entry's own verified text, not the listing.
    assert "widget renderer" in items[0]["grounding"]


def test_build_items_ignores_indices_past_canonical_bullets(catalog) -> None:
    entry = catalog.entries[0]
    selection = StructuredSelection(
        bullets={entry.entry_id: ["a", "b", "c", "d"]},
    )
    items, id_map = build_grounding_audit_items(catalog, selection)
    assert len(items) == 2  # entry only has two canonical bullets
    assert set(id_map.values()) == {(entry.entry_id, 0), (entry.entry_id, 1)}


def test_build_items_unknown_entry_ids_are_skipped(catalog) -> None:
    selection = StructuredSelection(bullets={"no-such-entry": ["text"]})
    items, id_map = build_grounding_audit_items(catalog, selection)
    assert items == [] and id_map == {}


def test_prompt_carries_items_and_json_contract(catalog) -> None:
    items = [{"id": 0, "grounding": "the truth", "bullet": "the claim"}]
    prompt = grounding_audit_prompt(items)
    assert '"verdicts"' in prompt
    assert '"the claim"' in prompt
    assert "fabricated" in prompt


# ── apply_grounding_verdicts ─────────────────────────────────────────────────


def test_apply_verdicts_blanks_bullet_and_reports_reason(catalog) -> None:
    entry = catalog.entries[0]
    selection = _selection(catalog)
    _, id_map = build_grounding_audit_items(catalog, selection)
    flagged = apply_grounding_verdicts(
        selection,
        id_map,
        [{"id": 0, "fabricated": True, "phrase": "industrial compliance"}],
    )
    assert flagged == [
        f"{entry.entry_id}[1]: ungrounded domain claim 'industrial compliance'"
    ]
    assert selection.bullets[entry.entry_id][1] == ""


def test_apply_verdicts_ignores_malformed_input(catalog) -> None:
    entry = catalog.entries[0]
    selection = _selection(catalog)
    _, id_map = build_grounding_audit_items(catalog, selection)
    malformed = [
        "not-a-dict",
        {"fabricated": True},  # missing id
        {"id": "abc", "fabricated": True},  # unparseable id
        {"id": 99, "fabricated": True},  # unknown id
        {"id": 0, "fabricated": False},  # explicit pass
    ]
    assert apply_grounding_verdicts(selection, id_map, malformed) == []
    assert selection.bullets[entry.entry_id][1] == REWRITTEN
    assert apply_grounding_verdicts(selection, id_map, "garbage") == []


def test_apply_verdicts_without_phrase_still_reports(catalog) -> None:
    entry = catalog.entries[0]
    selection = _selection(catalog)
    _, id_map = build_grounding_audit_items(catalog, selection)
    flagged = apply_grounding_verdicts(
        selection, id_map, [{"id": 0, "fabricated": True}]
    )
    assert flagged == [f"{entry.entry_id}[1]: ungrounded domain claim"]


# ── render: blank slots are silent canonical fallbacks ───────────────────────


def test_render_blank_slot_renders_canonical_without_fallback_noise(catalog) -> None:
    entry = catalog.entries[0]
    selection = StructuredSelection(bullets={entry.entry_id: ["", ""]})
    latex, report = render_structured_resume(catalog, selection)
    assert "Built a widget renderer" in latex
    assert "Documented the widget pipeline for team onboarding" in latex
    assert report.canonical_fallbacks == []
    assert report.tailored_bullets_used == 0


# ── RenderConfig flag ────────────────────────────────────────────────────────


def test_render_config_reads_grounding_audit_flag(tmp_path) -> None:
    path = tmp_path / "structured_config.json"
    path.write_text(json.dumps({"grounding_audit": False}), encoding="utf-8")
    assert RenderConfig.from_file(path).grounding_audit is False
    path.write_text(json.dumps({}), encoding="utf-8")
    assert RenderConfig.from_file(path).grounding_audit is True
    path.write_text(json.dumps({"grounding_audit": "no"}), encoding="utf-8")
    assert RenderConfig.from_file(path).grounding_audit is True  # non-bool ignored


# ── the auditor's fabrication check (provider loop) ──────────────────────────


FABRICATION_ONLY = resume_auditor.AuditPlan(fabrication=True, entry_fit=False, figures=False, filler=False)


def _audit(catalog, selection) -> tuple[str, list[str]]:
    audit = resume_auditor.run_resume_audit(_settings(), catalog, selection, FABRICATION_ONLY, "Engineer", "", None)
    return audit.status, audit.grounding_flagged


def _audit_with_verdict(catalog, monkeypatch, bullet: str, phrase: str, kind: str = "", fix: str = ""):
    selection = _selection(catalog, bullet)
    seen_prompts: list[str] = []

    def fake_gemini(settings, prompt, cache_name, client_factory, model_override=None, json_response=False, **_kwargs):
        seen_prompts.append(prompt)
        return json.dumps({"bullets": [{"id": 0, "fabricated": True, "phrase": phrase, "kind": kind, "fix": fix}]})

    monkeypatch.setattr(providers, "_generate_with_gemini", fake_gemini)
    status, flagged = _audit(catalog, selection)
    assert status.startswith("ok:gemini-flash")
    assert len(seen_prompts) == 1 and json.dumps(bullet)[1:-1] in seen_prompts[0]
    return selection, flagged


@pytest.mark.parametrize("kind", ["soft", "credential"])
def test_a_flagged_phrase_with_latex_braces_does_not_crash(catalog, monkeypatch, kind) -> None:
    """Live trial 2026-11-14: a phrase quoting \\textbf{AutoCAD} went through
    str.format and the whole build died with KeyError('AutoCAD')."""
    bullet = "Drafted plant layouts in \\textbf{AutoCAD} for the widget line."
    selection, flagged = _audit_with_verdict(catalog, monkeypatch, bullet, "in \\textbf{AutoCAD}", kind)
    assert all("AutoCAD" in note for note in flagged)
    """The check the owner kept (2026-10-01): an invented count still blanks
    the bullet so its canonical renders."""
    entry = catalog.entries[0]
    bullet = "Documented the widget pipeline across 12 plants for compliance audits."
    selection, flagged = _audit_with_verdict(catalog, monkeypatch, bullet, "across 12 plants", "figure")
    assert flagged == [f"{entry.entry_id}[1]: ungrounded domain claim 'across 12 plants'"]
    assert selection.bullets[entry.entry_id][1] == ""


def test_audit_keeps_a_soft_domain_claim_in_every_mode(catalog, monkeypatch) -> None:
    """Lowercase domain wording is emphasis, not a false fact an interviewer
    can catch; normal mode used to revert it (the "puritanical" checks)."""
    entry = catalog.entries[0]
    for kind in ("soft", "named", "audience"):
        selection, flagged = _audit_with_verdict(catalog, monkeypatch, REWRITTEN, "industrial compliance", kind)
        assert flagged == []
        assert selection.bullets[entry.entry_id][1] == REWRITTEN


def test_audit_repairs_a_credential_claim_instead_of_reverting(catalog, monkeypatch) -> None:
    """The auditor fixes rather than bans: its repaired bullet replaces the
    rewrite, and the rest of the tailoring survives."""
    entry = catalog.entries[0]
    bullet = "Documented the widget pipeline as a certified ISO 9001 auditor for team onboarding."
    fix = "Documented the widget pipeline for team onboarding."
    selection, flagged = _audit_with_verdict(catalog, monkeypatch, bullet, "as a certified ISO 9001 auditor", "credential", fix)
    assert flagged == []
    assert selection.bullets[entry.entry_id][1] == fix


def test_nonsense_wording_is_repaired_even_in_a_light_mode(catalog, monkeypatch) -> None:
    """Live trial 2026-11-14: "making recommendations to tooling requirements"
    invents nothing, so it passed as light fabrication; it does not parse."""
    entry = catalog.entries[0]
    bullet = ("Documented the widget pipeline for team onboarding, making recommendations to tooling "
              "requirements for fast interfaces.")
    fix = "Documented the widget pipeline for team onboarding."
    selection, flagged = _audit_with_verdict(
        catalog, monkeypatch, bullet, "making recommendations to tooling requirements for fast interfaces", "nonsense", fix,
    )
    assert flagged == []
    assert selection.bullets[entry.entry_id][1] == fix


@pytest.mark.parametrize(("kind", "repaired"), [("nonsense", True), ("credential", False), ("named", False), ("figure", False)])
def test_strong_mode_takes_out_only_nonsense(catalog, monkeypatch, kind, repaired) -> None:
    """Strong mode fabricates on purpose; the auditor still runs there and
    takes out only what does not make sense (owner, 2026-11-14)."""
    from dataclasses import replace

    strong = replace(catalog, render_config=replace(catalog.render_config, strong_aggressive=True))
    plan = resume_auditor.plan_for(strong, lambda _feature: True)
    assert plan.fabrication and plan.repaired_kinds == frozenset({"nonsense"})

    entry = catalog.entries[0]
    bullet = "Documented the widget pipeline as a certified ISO 9001 auditor, making recommendations to tooling requirements."
    phrase = "making recommendations to tooling requirements"
    fix = "Documented the widget pipeline as a certified ISO 9001 auditor."
    selection = _selection(catalog, bullet)

    def fake_gemini(settings, prompt, cache_name, client_factory, model_override=None, json_response=False, **_kwargs):
        return json.dumps({"bullets": [{"id": 0, "fabricated": True, "phrase": phrase, "kind": kind, "fix": fix}]})

    monkeypatch.setattr(providers, "_generate_with_gemini", fake_gemini)
    only_fabrication = replace(plan, entry_fit=False, figures=False, filler=False)
    resume_auditor.run_resume_audit(_settings(), catalog, selection, only_fabrication, "Engineer", "", None)
    assert selection.bullets[entry.entry_id][1] == (fix if repaired else bullet)


def test_a_fix_that_writes_a_new_bullet_is_refused(catalog, monkeypatch) -> None:
    """A repair keeps the bullet's words; a "fix" that is a different bullet
    is a second writer, so the claim reverts instead."""
    entry = catalog.entries[0]
    bullet = "Documented the widget pipeline as a certified ISO 9001 auditor for team onboarding."
    rewrite = "Led cross-functional quality reviews spanning procurement, vendors and manufacturing partners."
    selection, flagged = _audit_with_verdict(catalog, monkeypatch, bullet, "as a certified ISO 9001 auditor", "credential", rewrite)
    assert flagged == [f"{entry.entry_id}[1]: ungrounded domain claim 'as a certified ISO 9001 auditor'"]
    assert selection.bullets[entry.entry_id][1] == ""


def test_a_flag_with_no_kind_is_taken_out(catalog, monkeypatch) -> None:
    """A claim the auditor would not classify is not waved through."""
    entry = catalog.entries[0]
    selection, flagged = _audit_with_verdict(catalog, monkeypatch, REWRITTEN, "industrial compliance")
    assert selection.bullets[entry.entry_id][1] != REWRITTEN


def test_an_invented_figure_stays_when_invented_metrics_are_allowed(catalog, monkeypatch) -> None:
    from services.resumes.structured import apply_grounding_verdicts

    entry = catalog.entries[0]
    bullet = "Documented the widget pipeline across 12 plants for compliance audits."
    selection = _selection(catalog, bullet)
    _, id_map = build_grounding_audit_items(catalog, selection)
    verdicts = [{"id": 0, "fabricated": True, "phrase": "across 12 plants", "kind": "figure"}]
    assert apply_grounding_verdicts(selection, id_map, verdicts, revert_only_high_risk=True, keep_figures=True) == []
    assert selection.bullets[entry.entry_id][1] == bullet


def test_audit_fail_open_when_all_providers_fail(catalog, monkeypatch) -> None:
    entry = catalog.entries[0]
    selection = _selection(catalog)

    def broken_gemini(*args, **kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(providers, "_generate_with_gemini", broken_gemini)
    status, flagged = _audit(catalog, selection)
    assert status.startswith("failed:")
    assert flagged == []
    # Fail-open: the rewrite survives untouched.
    assert selection.bullets[entry.entry_id][1] == REWRITTEN


def test_audit_malformed_response_fails_open(catalog, monkeypatch) -> None:
    entry = catalog.entries[0]
    selection = _selection(catalog)
    monkeypatch.setattr(
        providers,
        "_generate_with_gemini",
        lambda *a, **k: json.dumps({"keywords": ["alpha"]}),  # no bullets key
    )
    status, flagged = _audit(catalog, selection)
    assert status.startswith("failed:")
    assert "no bullets" in status
    assert flagged == []
    assert selection.bullets[entry.entry_id][1] == REWRITTEN


def test_audit_skipped_when_nothing_tailored(catalog) -> None:
    selection = StructuredSelection()
    status, flagged = _audit(catalog, selection)
    assert status == "skipped"
    assert flagged == []


def test_prompt_sends_each_grounding_once_without_markup() -> None:
    """35 bullets from 6 entries used to repeat each entry's ~1.6k-character
    grounding per bullet; the audit outgrew the tailoring prompt (2026-09-14)."""
    shared = r"Built \textbf{Flask} services for a remote team. " * 20
    items = [
        {"id": i, "section": "Experience", "grounding": shared, "bullet": rf"claim {i} in \textbf{{Flask}}"}
        for i in range(5)
    ] + [{"id": 5, "section": "Projects", "grounding": "Other entry facts.", "bullet": "claim 5"}]

    prompt = grounding_audit_prompt(items)

    assert prompt.count("Built Flask services for a remote team.") == 20  # one copy of the text
    assert r"\textbf" not in prompt.split("\nGroundings:\n", 1)[1]
    assert '"grounding":"g0"' in prompt and '"grounding":"g1"' in prompt
    assert '"g1":"Other entry facts."' in prompt
    assert '"bullet":"claim 3 in Flask"' in prompt


def test_verdict_quoting_words_the_bullet_lacks_is_ignored(catalog) -> None:
    """A judge that misnumbers ids quotes another item's phrase; reverting the
    bullet it points at would discard a sound rewrite."""
    entry = catalog.entries[0]
    selection = _selection(catalog)
    _, id_map = build_grounding_audit_items(catalog, selection)
    rewritten = selection.bullets[entry.entry_id][1]

    flagged = apply_grounding_verdicts(
        selection, id_map, [{"id": 0, "fabricated": True, "phrase": "clinical triage for 40 patients"}]
    )

    assert flagged == []
    assert selection.bullets[entry.entry_id][1] == rewritten


def test_the_audit_names_an_invented_audience_as_fabrication() -> None:
    """Replayed on real plain-mode builds (2026-09-15), the judge passed "a
    hobby PCB for 20 grade 9-12 students" until this category existed; with it,
    22 invented audiences/settings were flagged against 7 flags on 3 clean pages."""
    from services.resumes.structured import GROUNDING_AUDIT_PROMPT_HEADER

    assert "INVENTED AUDIENCE OR SETTING" in GROUNDING_AUDIT_PROMPT_HEADER


def test_a_flagged_final_clause_is_cut_and_the_rewrite_kept() -> None:
    from services.resumes.structured import StructuredSelection, apply_grounding_verdicts

    selection = StructuredSelection(bullets={"pcb": [
        r"Designed a custom \textbf{PCB} integrating the \textbf{MAX30102} biosensor and display, serving as a hands-on example for STEM learners.",
        r"Led \textbf{MUFG}-aligned planning with executive leadership across the robotics program this year.",
    ]})
    observed: list[str] = []
    verdicts = [{"id": 1, "fabricated": True, "phrase": "serving as a hands-on example for STEM learners"},
                {"id": 2, "fabricated": True, "phrase": "MUFG-aligned"}]
    flagged = apply_grounding_verdicts(selection, {1: ("pcb", 0), 2: ("pcb", 1)}, verdicts, observed=observed)

    assert selection.bullets["pcb"][0] == r"Designed a custom \textbf{PCB} integrating the \textbf{MAX30102} biosensor and display."
    assert selection.bullets["pcb"][1] == ""  # mid-sentence claim still reverts
    assert flagged == ["pcb[1]: ungrounded domain claim 'MUFG-aligned'"]
    assert observed == ["pcb[0]: trimmed ungrounded clause 'serving as a hands-on example for STEM learners'"]


def test_a_trim_never_backs_up_over_a_list_or_leaves_an_article() -> None:
    from services.resumes.structured import _cut_flagged_final_clause

    listed = "Designed a custom PCB integrating the MAX30102 biosensor, SSD1306 OLED display, and Arduino Nano into a single system for STEM learners."
    assert _cut_flagged_final_clause(listed, "into a single system for STEM learners").endswith(", and Arduino Nano.")
    grid = "Collaborated to design an innovative device for energy conversion, addressing the need for sustainable power in the Canadian energy grid."
    assert _cut_flagged_final_clause(grid, "Canadian energy grid").endswith("sustainable power.")
    parens = "Maintained qualification dashboards and project reports using Python, Excel, and Microsoft 365 (Teams, OneDrive, SharePoint for 40 users)."
    assert _cut_flagged_final_clause(parens, "SharePoint for 40 users") is None


def test_a_trim_backs_up_to_the_clause_opener_so_no_modifier_dangles() -> None:
    """Flags quote the claim's noun phrase, not its clause; cutting at the
    quote left "...to support reliable." and "...and driving impactful."
    (v1var replay, 2026-10-01)."""
    from services.resumes.structured import _cut_flagged_final_clause as cut

    docker = r"Trained predictive financial models in \textbf{TensorFlow} and \textbf{scikit-learn} on streaming data to support management decision-making."
    assert cut(docker, "management decision-making").endswith(r"\textbf{scikit-learn} on streaming data.")
    driving = "Managed operations for the TM-24 electric powertrain integration across 3 sub-systems, ensuring alignment with safety standards and driving impactful learning results."
    assert cut(driving, "learning results").endswith("ensuring alignment with safety standards.")
    lab = "Designed a UART controller in Verilog with a 16x oversampling baud rate generator, achieving 115,200 bps data sampling accuracy in a simulated software lab environment."
    assert cut(lab, "simulated software lab environment").endswith("data sampling accuracy.")
    # A claim that already opens its clause is cut where it starts.
    banks = "Built and deployed machine learning pipelines for fraud scoring across 40 retail banks."
    assert cut(banks, "across 40 retail banks") == "Built and deployed machine learning pipelines for fraud scoring."
    # A noun "-ing" word mid-phrase is not an opener.
    noun = "Built and deployed real-time data pipelines in Python and SQL for the machine learning 12-hospital rollout."
    assert cut(noun, "12-hospital rollout") == "Built and deployed real-time data pipelines in Python and SQL."
