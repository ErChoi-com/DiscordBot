"""The wording check (services.resumes.wording_check): a few badly chosen
words in a rewritten bullet are fixed, and nothing else changes.

The bullets are Gemini's rewrites of the owner's own in trial ern8-1119
(2026-11-19). The last tests send a reply through the resume auditor, so
the guards are shown to hold on the path a build takes.
"""
from __future__ import annotations

import json

import pytest

from resume_profile_fixture import frozen_profile_dir
from services.resumes import providers, resume_auditor
from services.resumes.structured import StructuredSelection, load_structured_profile
from services.resumes.wording_check import wording_refusal

ERP_FACTS = ("Expanded unit, integration and end-to-end Playwright test coverage for the ERP platform and "
             "wired the suites into Azure DevOps CI/CD pipelines.")
SCHEDULER_FACTS = ("Isolated failing sources behind per-platform circuit breakers and conditional HTTP fetches, "
                   "with a priority scheduler that reserves workers so interactive asyncio commands preempt "
                   "background scraping.")


def test_a_verb_that_does_not_fit_its_object_is_fixed() -> None:
    bad = r"Optimized \textbf{Playwright} test coverage by 25\% within Azure DevOps CI/CD pipelines."
    good = r"Expanded \textbf{Playwright} test coverage by 25\% within Azure DevOps CI/CD pipelines."
    assert wording_refusal(bad, good, ERP_FACTS, ERP_FACTS) is None


def test_a_modifier_on_the_wrong_noun_may_be_dropped() -> None:
    bad = "Implemented a priority scheduler using asyncio to reserve testing workers for interactive tasks."
    good = "Implemented a priority scheduler using asyncio to reserve workers for interactive tasks."
    assert wording_refusal(bad, good, SCHEDULER_FACTS) is None


def test_mixed_verb_forms_are_made_one() -> None:
    bad = ("Implemented per-platform circuit breakers to isolate failing sources and ensured consistent "
           "operational reliability.")
    good = ("Implemented per-platform circuit breakers to isolate failing sources and ensure consistent "
            "operational reliability.")
    assert wording_refusal(bad, good, SCHEDULER_FACTS) is None


def test_a_fix_brings_in_no_word_the_facts_lack() -> None:
    bad = "Implemented a priority scheduler using asyncio to reserve testing workers for interactive tasks."
    puffed = "Implemented a robust priority scheduler using asyncio to reserve workers for interactive tasks."
    assert wording_refusal(bad, puffed, SCHEDULER_FACTS) == "brings in 'robust'"


def test_a_fix_never_turns_which_way_a_figure_moves() -> None:
    bad = r"Wired the suites into Azure DevOps pipelines, increasing test suite execution by 40\%."
    flipped = r"Wired the suites into Azure DevOps pipelines, reducing test suite execution time by 40\%."
    facts = ERP_FACTS + " Reduced build time."
    assert wording_refusal(bad, flipped, facts, ERP_FACTS) == "changes which way a figure moves ('reducing')"


def test_a_fix_keeps_every_figure_and_bolded_term() -> None:
    bad = r"Optimized \textbf{Playwright} test coverage by 25\% within Azure DevOps pipelines."
    assert wording_refusal(bad, r"Expanded \textbf{Playwright} test coverage by 30\% within Azure DevOps pipelines.",
                           ERP_FACTS, ERP_FACTS) == "changes a figure"
    assert wording_refusal(bad, r"Expanded test coverage by 25\% within Azure DevOps pipelines.",
                           ERP_FACTS, ERP_FACTS) == "drops Playwright"


def test_a_second_rewrite_is_refused() -> None:
    bad = "Implemented a priority scheduler using asyncio to reserve testing workers for interactive tasks."
    redone = "Isolated failing sources behind circuit breakers so interactive commands preempt background scraping."
    assert wording_refusal(bad, redone, SCHEDULER_FACTS) == "rewords most of the bullet"


PROFILE_DIR = frozen_profile_dir()
CATALOG = load_structured_profile(PROFILE_DIR / "template.tex", PROFILE_DIR / "baseinfo.txt")
needs_catalog = pytest.mark.skipif(CATALOG is None, reason="frozen profile fixture not available")
WORDING_AND_FILLER = resume_auditor.AuditPlan(fabrication=False, entry_fit=False, figures=False, filler=True,
                                              wording=True)


def _entry():
    assert CATALOG is not None
    return next(e for e in CATALOG.entries if len(e.bullets) >= 2 and len(e.bullets[0].split()) >= 8)


def _audit(monkeypatch, selection: StructuredSelection, records: list[dict]) -> tuple[resume_auditor.ResumeAudit,
                                                                                         list[str]]:
    sent: list[str] = []

    def fake_responses(settings, prompt, client_factory, **kwargs):
        sent.append(prompt)
        yield "stub", json.dumps({"bullets": records})

    monkeypatch.setattr(providers, "_provider_switch_candidates", lambda settings: [])
    monkeypatch.setattr(providers, "_iter_provider_responses", fake_responses)
    audit = resume_auditor.run_resume_audit(None, CATALOG, selection, WORDING_AND_FILLER, "Software Intern", "", None)
    return audit, sent


@needs_catalog
def test_a_fixed_verb_reaches_the_selection_and_the_candidates_own_text_is_never_touched(monkeypatch) -> None:
    entry = _entry()
    first, *rest = entry.bullets[0].split(" ", 1)
    awkward = "Optimized " + rest[0]
    selection = StructuredSelection(bullets={entry.entry_id: [awkward, *entry.bullets[1:]]})
    audit, sent = _audit(monkeypatch, selection, [
        {"id": 0, "reworded": first + " " + rest[0]},
        # Item 1 is the candidate's own bullet: a reword of it is ignored.
        {"id": 1, "reworded": "Optimized " + entry.bullets[1].split(" ", 1)[1]},
    ])
    assert selection.bullets[entry.entry_id][0] == entry.bullets[0]
    assert selection.bullets[entry.entry_id][1] == entry.bullets[1]
    assert audit.status == "ok:stub (1 fixed)"
    assert "<wording_check>" in sent[0] and "<examples>" in sent[0] and '"reworded": ""' in sent[0]


@needs_catalog
def test_a_fix_that_keeps_the_filler_cut_lands_and_one_that_puts_it_back_does_not(monkeypatch) -> None:
    entry = _entry()
    first, rest = entry.bullets[0].rstrip(".").split(" ", 1)
    padded = f"Optimized {rest}, demonstrating critical thinking and problem-solving."
    trimmed = f"Optimized {rest}."
    for reworded, lands in ((f"{first} {rest}.", True), (f"{first} {rest}, demonstrating critical thinking.", False)):
        selection = StructuredSelection(bullets={entry.entry_id: [padded, *entry.bullets[1:]]})
        audit, _ = _audit(monkeypatch, selection, [{"id": 0, "trimmed": trimmed, "why": "padding",
                                                    "reworded": reworded}])
        assert selection.bullets[entry.entry_id][0] == (f"{first} {rest}." if lands else trimmed)
        assert any("puts back the cut" in n for n in audit.wording_notes) is not lands


@needs_catalog
def test_the_check_names_only_the_tags_its_prompt_has() -> None:
    entry = _entry()
    selection = StructuredSelection(bullets={entry.entry_id: ["Rewrote: " + entry.bullets[0], *entry.bullets[1:]]})
    for filler in (True, False):
        plan = resume_auditor.AuditPlan(fabrication=True, entry_fit=False, figures=False, filler=filler, wording=True)
        request = resume_auditor._build_request(CATALOG, selection, plan)
        prompt = resume_auditor.auditor_prompt(CATALOG, request, plan, "Software Intern", "")
        assert prompt is not None
        wording = prompt.split("<wording_check>\n", 1)[1].split("\n</wording_check>", 1)[0]
        assert ("<filler_check>" in wording) is filler and ("<filler_check>" in prompt) is filler
        assert "<fabrication_check>" in wording


def test_wording_alone_never_makes_a_call() -> None:
    assert not resume_auditor.AuditPlan(fabrication=False, entry_fit=False, figures=False, filler=False,
                                        wording=True).any


def test_a_listing_term_the_writer_bolded_may_go_but_the_candidates_may_not() -> None:
    facts = "Archived 369,000+ unique job postings from 95,000 company career boards by polling 27 ATS REST APIs."
    bold = chr(92) + "textbf{"
    bad = "Automated the " + bold + "traceability} of 369,000+ job postings by polling 27 ATS " + bold + "REST} APIs."
    good = "Archived 369,000+ job postings by polling 27 ATS " + bold + "REST} APIs."
    assert wording_refusal(bad, good, facts) is None
    assert wording_refusal(bad, "Archived 369,000+ job postings by polling 27 ATS APIs.", facts) == "drops REST"
