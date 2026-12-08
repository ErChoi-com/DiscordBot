"""Bullet bold follows the posting: its own tools, and tools in a family it
names or asks for by role. The bullets are ones Gemini wrote in trial
gem-flash-1118 (2026-11-18); the postings are trimmed from the same runs."""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

from services.resumes.structured.emphasis import (
    THIN_POSTING_CHARS,
    bold_listing_skills,
    cap_term_bolds,
    decide_bullet_bolds,
    demote_off_listing_bolds,
)
from services.resumes.structured.skills import _SKILL_FAMILIES, posting_names_skill

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quality import properties as P  # noqa: E402


def _posting(title: str, body: str) -> str:
    filler = " The team values ownership, clear communication and steady delivery." * 6
    return f"Title: {title}\nCompany: Example\nDescription:\n{body}{filler}"


JAVA_QA = _posting(
    "QA Automation Engineer",
    "Build test automation in Java with Selenium and Playwright, run API tests in "
    "Postman, write SQL checks and keep CI/CD green. Compensation: 100000 - 120000 "
    "CAD Gross per year.",
)
FPGA_ROLE = _posting(
    "FPGA Design Engineer",
    "Design and verify FPGA logic for embedded firmware, from RTL to bring-up on the bench.",
)
DATA_SCIENTIST = _posting(
    "data scientist",
    "Bachelor's degree in Statistics or Physics. Health benefits, dental plan, pension plan, "
    "paid time off and a wellness program.",
)
THAI_TEACHER = _posting(
    "Thai Language teacher",
    "Deliver customised Thai language training to adult learners and evaluate their progress.",
)
CSHARP_ROLE = _posting(
    "Senior .NET Developer",
    "Ship C# services on .NET with Kafka, Kubernetes and a React front end. We go live "
    "quarterly and plan go to market together.",
)


def _bolds(text: str) -> list[str]:
    return re.findall(r"\\textbf\{([^{}]*)\}", text)


def test_a_java_qa_posting_keeps_python_and_drops_hardware() -> None:
    bullet = (r"Engineered a \textbf{Python}-based host interface validating signal timings "
              r"for an \textbf{Artix-7 FPGA}, with an \textbf{ESP32} running \textbf{Verilog}.")
    out = demote_off_listing_bolds(bullet, JAVA_QA)
    assert _bolds(out) == ["Python"]
    assert "Artix-7 FPGA" in out and "ESP32" in out  # the words stay, only the bold goes


def test_an_fpga_posting_keeps_the_board_and_the_hdl() -> None:
    bullet = r"Synthesised a \textbf{Verilog} UART on an \textbf{Artix-7 FPGA}."
    assert _bolds(demote_off_listing_bolds(bullet, FPGA_ROLE)) == ["Verilog", "Artix-7 FPGA"]


def test_spans_that_are_not_skills_lose_the_bold() -> None:
    bullet = (r"Built a \textbf{32-bit} CPU with \textbf{16x} oversampling at \textbf{20--50} ms "
              r"in \textbf{Java}.")
    assert _bolds(demote_off_listing_bolds(bullet, JAVA_QA)) == ["Java"]


def test_an_acronym_is_judged_by_the_words_before_it_and_loses_its_inner_parens() -> None:
    posting = _posting("Automated Test Developer", "Own hardware-in-the-loop rigs and test automation.")
    bullet = r"Ran real-time hardware-in-the-loop \textbf{(HIL)} testing and a Moore machine (\textbf{FSM})."
    out = demote_off_listing_bolds(bullet, posting)
    assert r"(\textbf{HIL})" in out
    assert "(FSM)" in out and "FSM}" not in out


def test_latex_escapes_are_read_as_the_name() -> None:
    bullet = r"Wrote \textbf{C\#} consumers for \textbf{Kafka} and a \textbf{SolidWorks} jig."
    assert _bolds(demote_off_listing_bolds(bullet, CSHARP_ROLE)) == [r"C\#", "Kafka"]
    # "go live" and "go to market" are not the Go language (Go is still kept
    # as a language beside the posting's C#, but not as one the posting names).
    assert not posting_names_skill(CSHARP_ROLE, "go")
    assert posting_names_skill("Services in Go and Rust.", "go")


def test_a_tool_less_posting_is_judged_by_its_role() -> None:
    bullet = (r"Trained a \textbf{TensorFlow} model in \textbf{Python}, served by \textbf{Flask} "
              r"behind \textbf{Docker}.")
    # Data science implies ML, data and languages, not web serving or containers.
    assert _bolds(demote_off_listing_bolds(bullet, DATA_SCIENTIST)) == ["TensorFlow", "Python"]
    assert _bolds(demote_off_listing_bolds(bullet, THAI_TEACHER)) == []


def test_a_failed_scrape_leaves_the_bullet_alone() -> None:
    thin = "Title: Jobs\nDescription:\nSoftware engineer intern."
    assert len(thin) < THIN_POSTING_CHARS
    bullet = r"Built a \textbf{React} dashboard."
    assert demote_off_listing_bolds(bullet, thin) == bullet
    assert bold_listing_skills("Built a React dashboard in Python.", thin) == "Built a React dashboard in Python."


def test_currency_cad_is_not_cad_software() -> None:
    assert not posting_names_skill(JAVA_QA, "cad")
    assert posting_names_skill("Model parts in CAD and SolidWorks.", "cad")
    bullet = r"Generated \textbf{CAD} models in \textbf{OnShape}."
    assert _bolds(demote_off_listing_bolds(bullet, JAVA_QA)) == []


def test_posting_tools_and_adjacent_tools_in_a_bullet_get_the_bold() -> None:
    bullet = "Automated regression suites with Selenium and pytest, exposing results over a REST API."
    out = bold_listing_skills(bullet, JAVA_QA, max_bold=3)
    # Selenium is named; pytest is a testing tool like the posting's; REST is not
    # named and the posting asks for no web backend.
    assert _bolds(out) == ["Selenium", "pytest"]
    assert bold_listing_skills(bullet, JAVA_QA, max_bold=1).count(r"\textbf{") == 1


def test_word_like_skills_count_only_written_as_names() -> None:
    assert not posting_names_skill("Read the rest of the brief.", "rest")
    assert posting_names_skill("Consume REST APIs.", "rest")
    assert not posting_names_skill("Excel at teamwork.", "excel")
    assert posting_names_skill("Build reports in Excel and Power BI.", "excel")
    out = bold_listing_skills("Kept the rest of the suite stable with Selenium.", JAVA_QA)
    assert _bolds(out) == ["Selenium"]


def test_a_mis_decoded_french_word_does_not_name_r() -> None:
    # GE Vernova, gem-bold-1119: "Résolution" arrived as "R\ufffdsolution".
    assert not posting_names_skill("R\ufffdsolution de probl\ufffdmes industriels", "r")
    assert not posting_names_skill("Résolution de problèmes, budget R&D", "r")
    assert posting_names_skill("Models in Python and R for the lab.", "r")


def test_a_posting_that_cannot_judge_tools_still_drops_spans_that_are_no_name() -> None:
    posting = _posting("Junior Analyst", "Join a friendly team in a growing company downtown.")
    bullet = r"Built a \textbf{32-bit} CPU in \textbf{VHDL}."
    assert _bolds(demote_off_listing_bolds(bullet, posting)) == ["VHDL"]


# ---------------------------------------------------------------- one decision
# decide_bullet_bolds is the only bold step render runs: the bullets below are
# from gem-bold-1119 and wa_live (2026-11-19), read against their postings.

GE_IMPROVEMENT = _posting(
    "Stagiaire Amélioration continue",
    "Participer à des chantiers d'amélioration continue : suivi et amélioration des "
    "indicateurs de performances de production, postes de travail (5S, analyses des "
    "flux, projets Kaizen, etc.).",
)
RENEWABLE = _posting(
    "Renewable Energy Engineer (Entry-Level)",
    "Prepare energy production estimates and analyze performance data from operating "
    "assets. Strong analytical ability and comfort working with data and spreadsheets.",
)
DOTNET_KAFKA = _posting("Senior .NET Developer - Kafka",
                        "Build C# services with Kafka and an Angular front end.")


def test_the_template_and_writer_bolds_are_redecided_from_the_posting() -> None:
    bullet = r"Built \textbf{Angular} views and \textbf{TypeScript} tooling with Python."
    assert _bolds(decide_bullet_bolds(bullet, THAI_TEACHER)) == []
    # A failed scrape cannot judge, so the bullet keeps what it was given.
    thin = "Title: Jobs\nDescription:\nSoftware engineer intern."
    assert decide_bullet_bolds(bullet, thin) == bullet


def test_a_continuous_improvement_posting_bolds_its_methods_and_kpi_tools() -> None:
    kaizen = r"Coached student teams through kaizen-style iterative design with \textbf{Arduino}."
    assert _bolds(decide_bullet_bolds(kaizen, GE_IMPROVEMENT)) == ["kaizen"]
    kpis = "Designed dashboards in Tableau and Power BI, giving leads visibility into process KPIs."
    assert _bolds(decide_bullet_bolds(kpis, GE_IMPROVEMENT)) == ["Tableau", "Power BI", "KPIs"]


def test_a_data_comfortable_role_bolds_python_only_on_data_work() -> None:
    data = "Created data ingestion routines in Python that parsed records for market analysis."
    web = "Integrated web interfaces with Python and Flask microservices over REST."
    assert _bolds(decide_bullet_bolds(data, RENEWABLE)) == ["Python"]
    assert _bolds(decide_bullet_bolds(web, RENEWABLE)) == []


def test_a_posting_named_testing_method_is_bolded() -> None:
    bullet = "Executed end-to-end testing and debugging for firmware integration."
    assert _bolds(decide_bullet_bolds(bullet, JAVA_QA + " Build end-to-end testing suites.")) == [
        "end-to-end testing"]


def test_an_adjective_is_not_the_framework_it_spells() -> None:
    bullet = "Measured real-time angular motion with an Arduino circuit."
    assert _bolds(decide_bullet_bolds(bullet, DOTNET_KAFKA)) == []
    assert posting_names_skill("React, Vue or Angular experience.", "react")
    assert not posting_names_skill("Teams react to incidents quickly.", "react")


def test_the_posting_own_names_outside_the_vocabulary_are_bolded() -> None:
    posting = _posting("Electronics Intern", "Plus: knowledge of SAP, Windchill and Guide IT.")
    bullet = "Logged board repairs in Windchill and SAP."
    assert _bolds(decide_bullet_bolds(bullet, posting, posting_names=("Windchill",))) == [
        "Windchill", "SAP"]


def test_a_label_bold_survives_the_redecision() -> None:
    bullet = r"\textbf{Coursework:} Digital Systems, \textbf{VHDL} labs."
    assert _bolds(decide_bullet_bolds(bullet, THAI_TEACHER)) == ["Coursework:"]


_TERMS = ["Python", "python", "PYTHON", "C++", "Docker", "Kafka", "Languages:", "Tools:"]


def _pages(rng: random.Random) -> tuple[list[list[tuple[str, bool]]], int]:
    """A page of bullets, each a list of (word, bolded), and the per-page cap."""
    page = [[(rng.choice(_TERMS + ["built", "it", "in", "with"]), rng.random() < 0.6)
             for _ in range(rng.randint(1, 6))] for _ in range(rng.randint(1, 6))]
    return page, rng.randint(1, 3)


def _render(bullet: list[tuple[str, bool]]) -> str:
    return " ".join(f"\\textbf{{{w}}}" if bold else w for w, bold in bullet) + "."


def _capped(case: tuple[list[list[tuple[str, bool]]], int]) -> list[list[str]]:
    page, per_page = case
    seen: dict[str, int] = {}
    return [_bolds(cap_term_bolds(_render(bullet), seen, per_page)) for bullet in page]


def _the_rule(case: tuple[list[list[tuple[str, bool]]], int]) -> list[list[str]]:
    """In page order, a term stays bold for its first per_page bolds, whatever its
    case; a label ("Languages:") is never a term and always stays bold."""
    page, per_page = case
    uses: dict[str, int] = {}
    kept = []
    for bullet in page:
        line = []
        for word, bold in bullet:
            if not bold:
                continue
            if not word.endswith(":"):
                uses[word.lower()] = uses.get(word.lower(), 0) + 1
                if uses[word.lower()] > per_page:
                    continue
            line.append(word)
        kept.append(line)
    return kept


def test_a_term_is_bolded_at_most_per_page_times_a_page() -> None:
    P.matches_reference(_capped, _the_rule, _pages)


def test_capping_only_unbolds_and_never_changes_the_words() -> None:
    def plain(text: str) -> str:
        return re.sub(r"\\textbf\{([^{}]*)\}", r"\1", text)

    def words_after(case: tuple[list[list[tuple[str, bool]]], int]) -> list[str]:
        page, per_page = case
        seen: dict[str, int] = {}
        return [plain(cap_term_bolds(_render(bullet), seen, per_page)) for bullet in page]

    P.matches_reference(words_after, lambda case: [plain(_render(b)) for b in case[0]], _pages)


def test_an_infrastructure_role_asks_for_cloud_tooling_and_languages() -> None:
    posting = _posting("Infrastructure Engineer, Junior / New Grad",
                       "An AI-powered fraud and risk SaaS platform.")
    bullet = r"Shipped \textbf{Docker} images with \textbf{Python} tooling for an \textbf{ESP32} rig."
    assert _bolds(demote_off_listing_bolds(bullet, posting)) == ["Docker", "Python"]


def test_no_skill_belongs_to_two_families() -> None:
    seen: dict[str, str] = {}
    for family, terms in _SKILL_FAMILIES.items():
        for term in terms:
            assert term not in seen, f"{term} in {seen[term]} and {family}"
            seen[term] = family
