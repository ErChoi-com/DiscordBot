"""The auditor's skills check (services.resumes.skills_audit): it names junk
on the printed Skills lines, code refuses to remove anything the profile
lists, and the renderer drops the rest after every pass that could put it
back. The integration test sends a reply through the resume auditor."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from services.resumes import providers, resume_auditor
from services.resumes.configkey import GeminiSettings
from services.resumes.skills_audit import apply_skills_removals
from services.resumes.structured import StructuredSelection, parse_template_catalog
from services.resumes.structured.skills import _reconcile_skills_and_bullets
from services.resumes.structured.skills_llm import apply_llm_skills_rewrite, build_skills_rewrite_prompt
from services.resumes.structured.skills_section import _dedupe_skills_items, printed_skills
from test_grounding_audit import ENTRY_BLOCK, _mini_template

# The strong-mode section from the 2026-11-14 trial that prompted the check.
PRINTED = {
    "Languages": ["Python", "JavaScript", "SQL", "TypeScript", "C++"],
    "Frameworks/Libraries": ["React", "Node.js", "pytest", "Playwright", "NumPy"],
    "Tools": ["Git", "Docker", "TensorFlow", "asyncio", "LLM", "SQLite", "AODA"],
    "Platforms": ["PostgreSQL", "GitHub"],
}
OWNED = frozenset({"python", "javascript", "sql", "sqlite", "git", "asyncio"})


def test_junk_the_profile_does_not_list_is_removed() -> None:
    removed, notes = apply_skills_removals(PRINTED, ["llm", "AODA"], OWNED)
    assert removed == frozenset({"llm", "aoda"})
    assert notes == ["skills: removed LLM, AODA"]


def test_an_owned_skill_is_never_removed() -> None:
    # wide_s3 build 22: the auditor took Python and Java off a DevOps resume.
    removed, notes = apply_skills_removals(PRINTED, ["Python", "SQLite", "LLM"], OWNED)
    assert removed == frozenset({"llm"})
    assert "skills: kept owned Python, SQLite" in notes


def test_items_not_on_the_page_are_ignored() -> None:
    removed, notes = apply_skills_removals(PRINTED, ["Rust", "", "LLM", "LLM"], OWNED)
    assert removed == frozenset({"llm"})
    assert notes == ["skills: removed LLM"]


@pytest.mark.parametrize("reply", [None, {}, "LLM", {"Tools": ["LLM"]}, []])
def test_a_reply_with_nothing_usable_removes_nothing(reply) -> None:
    assert apply_skills_removals(PRINTED, reply, OWNED) == (frozenset(), [])


def test_the_auditor_checks_the_printed_skills_lines(monkeypatch) -> None:
    catalog = parse_template_catalog(_mini_template(ENTRY_BLOCK))
    assert catalog is not None
    entry = catalog.entries[0]
    selection = StructuredSelection(bullets={entry.entry_id: ["", "Documented the widget pipeline in Python and Go."]})
    plan = resume_auditor.AuditPlan(fabrication=False, entry_fit=False, figures=False, filler=False, skills=PRINTED)
    sent: list[str] = []

    def fake_gemini(settings, prompt, cache_name, client_factory, model_override=None, json_response=False, **_kwargs):
        sent.append(prompt)
        return json.dumps({"bullets": [{"id": 0}], "skills_remove": ["LLM", "AODA", "Rust"]})

    monkeypatch.setattr(providers, "_generate_with_gemini", fake_gemini)
    audit = resume_auditor.run_resume_audit(
        GeminiSettings(api_key="k", model="gemini-test"), catalog, selection, plan, "Engineer", "", None,
    )
    assert "<skills_check>" in sent[0] and '"AODA"' in sent[0] and '"skills_remove"' in sent[0]
    assert audit.skills_removed == frozenset({"llm", "aoda"})
    assert resume_auditor.describe(audit)["skills_audit"].endswith("(2 removed)")


def test_a_skills_section_above_the_projects_is_owned_too(monkeypatch) -> None:
    # wide_a3 build 9: this layout keeps Skills in head_sections, and the
    # auditor's request to remove Git and Linux from it went through.
    template = (
        "\\documentclass{article}\n\\begin{document}\n\\centerline{Name}\n\n"
        "\\section*{Technical Skills}\n\\textbf{Tools:} Git, Linux, VS Code\n\n"
        "\\section*{Projects}\n\n" + ENTRY_BLOCK + "\n\n\\end{document}\n"
    )
    catalog = parse_template_catalog(template)
    assert catalog is not None and "Git, Linux" in catalog.head_sections
    selection = StructuredSelection(bullets={catalog.entries[0].entry_id: ["", "Documented the widget pipeline."]})
    printed = {"Tools:": ["Git", "Linux", "VS Code", "AODA"]}
    plan = resume_auditor.AuditPlan(fabrication=False, entry_fit=False, figures=False, filler=False, skills=printed)
    monkeypatch.setattr(providers, "_generate_with_gemini", lambda *a, **k: json.dumps(
        {"bullets": [{"id": 0}], "skills_remove": ["Git", "Linux", "AODA"]}))
    audit = resume_auditor.run_resume_audit(
        GeminiSettings(api_key="k", model="gemini-test"), catalog, selection, plan, "Engineer", "", None,
    )
    assert audit.skills_removed == frozenset({"aoda"})
    assert "skills: kept owned Git, Linux" in audit.skills_notes


def test_the_renderer_keeps_removed_items_out_after_every_other_pass() -> None:
    # The listing-tool injection and the short-line refill run before this
    # pass and can put a removed item back; build 24 of the 2026-11-14 strong
    # trial printed Procore and Excel after the auditor had taken them out.
    tail = "\n".join([
        r"\section*{Skills}",
        r"\textbf{Tools:} Excel, Procore, Docker, LLM, Git \\",
        r"\textbf{Platforms:} Procore \\",
        r"\textbf{Relevant Courses:} LLM, Control Systems",
    ])
    out = _dedupe_skills_items(tail, frozenset({"procore", "llm"}))
    assert r"\textbf{Tools:} Excel, Docker, Git \\" in out
    assert "Platforms" not in out  # emptied, so the line goes
    assert out.endswith(r"\textbf{Relevant Courses:} LLM, Control Systems")


def test_the_writers_placement_of_a_listing_tool_wins() -> None:
    # wide_s4 build 24: the writer put Teams under Tools, and the render put
    # it back under Platforms, where the deterministic pass had it.
    tail = "\n".join([
        r"\section*{Skills}",
        r"\textbf{Tools:} Git, Docker, Excel \\",
        r"\textbf{Platforms:} GitHub, Teams",
    ])
    payload = {"Tools:": ["Git", "Teams", "Excel"], "Platforms:": ["GitHub"]}
    out = apply_llm_skills_rewrite(tail, payload, ("git", "github", "docker"), {},
                                   jd_inject_tools=("Teams", "Excel", "Jira"), allow_unowned=True)
    assert r"\textbf{Tools:} Git, Teams, Excel \\" in out
    assert out.endswith(r"\textbf{Platforms:} GitHub")


def test_the_skills_writer_is_shown_the_bolded_terms() -> None:
    catalog = parse_template_catalog(_mini_template(ENTRY_BLOCK).replace(
        "\\section*{Skills}\nstuff", "\\section*{Skills}\n\\textbf{Tools:} Git, Docker \\\\"))
    assert catalog is not None
    catalog = replace(catalog, skill_anchors=("git", "docker"))
    prompt = build_skills_rewrite_prompt(
        catalog, "Engineer", "Uses TensorFlow.", r"Trained a model in \textbf{TensorFlow} with \textbf{asyncio}.", [])
    assert prompt is not None
    assert "<bolded_terms>\nTensorFlow, asyncio\n</bolded_terms>" in prompt


def test_a_bolded_term_goes_back_to_the_profiles_own_line() -> None:
    # wide_s5 build 16: Pandas and NumPy, bolded in a bullet and left out by
    # the writer, were added under Tools by the category table's default.
    tail = "\n".join([
        r"\section*{Skills}",
        r"\textbf{Frameworks/Libraries:} pytest, React \\",
        r"\textbf{Tools:} Git, Docker",
    ])
    bullets = r"  \item Streamed data into \textbf{Pandas} and \textbf{NumPy} with \textbf{pytest} and \textbf{Git} and \textbf{React} and \textbf{Docker}."
    out = _reconcile_skills_and_bullets(
        tail, bullets, (), (), allow_unowned=True,
        home_lines={"pandas": "frameworks/libraries", "numpy": "frameworks/libraries"},
    )
    assert r"\textbf{Frameworks/Libraries:} pytest, React, Pandas, NumPy \\" in out
    assert out.endswith(r"\textbf{Tools:} Git, Docker")


def test_every_line_is_held_to_the_profiles_cap_from_the_front() -> None:
    tail = "\n".join([
        r"\section*{Skills}",
        r"\textbf{Tools:} A1, B2, C3, D4, E5 \\",
        r"\textbf{Relevant Courses:} One, Two, Three, Four, Five",
    ])
    out = _dedupe_skills_items(tail, frozenset(), 3)
    assert r"\textbf{Tools:} A1, B2, C3 \\" in out
    assert out.endswith("One, Two, Three, Four, Five")


def test_the_auditor_reads_the_skills_lines_as_printed() -> None:
    latex = "\n".join([
        r"\section*{Projects}",
        r"\textbf{Widget} -- not a skills line \\",
        r"\section*{Skills}",
        r"\textbf{Languages:} Python, C++ \\",
        r"\textbf{Tools:} Python (NumPy, Matplotlib), Procore \\",
        r"\textbf{Relevant Courses:} Control Systems",
        r"\section*{Education}",
    ])
    assert printed_skills(latex) == {
        "Languages:": ["Python", "C++"],
        "Tools:": ["Python (NumPy, Matplotlib)", "Procore"],
    }
