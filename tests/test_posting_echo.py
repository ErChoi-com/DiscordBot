"""Posting words tacked onto bullet after bullet are trimmed; posting words
in what a bullet says are not. The bullets are Gemini's from replays of
gem-bold-1119 and wa_live (2026-11-19)."""
from __future__ import annotations

from services.resumes.structured.posting_echo import trim_posting_echoes

INFRA = (
    "Title: Infrastructure Engineer, Junior / New Grad\nDescription:\n"
    "Keep our platform reliable. You will own the tooling, the upgrades "
    "and the infrastructure behind them."
)
QA = (
    "Title: Senior QA Systems Testing Specialist\nDescription:\n"
    "Plan systems testing, run regression testing and report testing results."
)
TUTOR = "Title: Tutor\nDescription:\nWork with high attention to detail and patience."


def _page(bullets: list[str], canon: list[str] | None = None):
    keys = [("e", i) for i in range(len(bullets))]
    canonicals = dict(zip(keys, canon or ["Built a thing in Verilog."] * len(bullets)))
    return keys, canonicals, dict(zip(keys, bullets)), {k: True for k in keys}


def _run(bullets: list[str], posting: str, canon: list[str] | None = None):
    keys, canonicals, resolved, tailored = _page(bullets, canon)
    reasons = trim_posting_echoes(keys, canonicals, resolved, tailored, posting)
    return [resolved[k] for k in keys], [tailored[k] for k in keys], reasons


def test_a_word_tacked_onto_a_second_bullet_loses_that_tail() -> None:
    bullets = [
        "Programmed an HCS12 microcontroller to tune a 7-state control system for reliable platform operation.",
        "Mitigated metastability through a 2-flop synchronizer on asynchronous RX inputs, "
        "ensuring reliable clock domain crossing crucial for consistent platform performance.",
    ]
    out, tailored, reasons = _run(bullets, INFRA)
    assert out[0] == bullets[0]  # the first tail is the posting's language landing once
    assert out[1] == ("Mitigated metastability through a 2-flop synchronizer on asynchronous "
                      "RX inputs, ensuring reliable clock domain crossing.")
    assert tailored == [True, True] and "platform" in reasons[0]


def test_a_word_the_posting_keeps_saying_may_ride_in_two_tails() -> None:
    posting = INFRA + " Platform uptime, platform security."
    bullets = [f"Built a {n} rig in Verilog with a UART for smooth platform operation."
               for n in ("first", "second", "third")]
    out, _, _ = _run(bullets, posting)
    assert out[:2] == bullets[:2] and out[2] == "Built a third rig in Verilog with a UART."


def test_the_title_word_may_ride_in_two_tails() -> None:
    bullets = [
        "Designed a UART controller in Verilog with a 16x oversampling baud rate generator "
        "for robust infrastructure communication.",
        "Orchestrated synchronous data movement by developing a multi-cycle Moore FSM, "
        "ensuring predictable data flow within the core infrastructure.",
        "Built a pipelined five-stage RISC-V processor core in SystemVerilog with hazard "
        "forwarding to support shared infrastructure.",
    ]
    out, _, _ = _run(bullets, INFRA)
    assert out[:2] == bullets[:2]
    assert out[2] == ("Built a pipelined five-stage RISC-V processor core in SystemVerilog "
                      "with hazard forwarding to support shared infrastructure.")  # no cut start
    out, _, _ = _run(bullets[:2] + [bullets[0].replace("Designed", "Rebuilt")], INFRA)
    assert out[2].endswith("baud rate generator.")


def test_the_job_s_own_field_in_what_bullets_say_is_left_alone() -> None:
    bullets = [
        "Performed manual systems testing of PCB joint continuity with multimeters.",
        "Executed comprehensive systems testing to validate firmware and hardware integration.",
        "Isolated component failures during systems testing cycles using oscilloscopes.",
    ]
    out, tailored, reasons = _run(bullets, QA)
    assert out == bullets and all(tailored) and reasons == []


def test_a_cut_never_takes_a_figure_and_a_repeat_offender_reverts() -> None:
    canon = ["Tested PCB joints with a multimeter."] * 4
    bullets = [
        f"Tracked {n} hardware quality metrics across team boards with high attention to detail."
        for n in ("defect", "yield", "rework", "scrap")
    ]
    bullets[3] = "Tracked scrap at 2% across boards with attention to detail."
    out, tailored, _ = _run(bullets, TUTOR, canon)
    assert out[0] == bullets[0]
    assert out[1] == "Tracked yield hardware quality metrics across team boards."
    # The fourth cannot be cut short enough to stay a bullet, and is three past
    # the limit, so it goes back to what the candidate wrote.
    assert out[3] == canon[3] and tailored[3] is False


GE = ("Title: Stagiaire Amélioration continue\nDescription:\nRédiger les instructions "
      "opérationnelles et suivre les indicateurs de performance.")


def test_the_posting_s_french_is_not_pasted_into_an_english_bullet() -> None:
    bullets = [
        "Formulated recommendations for continuous process improvement (Amélioration continue) "
        "across engineering operations.",
        "Authored Instructions Opérationnelles and governance policies for developer tooling.",
    ]
    out, tailored, _ = _run(bullets, GE, ["Wrote developer tooling docs."] * 2)
    assert out[0] == ("Formulated recommendations for continuous process improvement "
                      "across engineering operations.")
    assert out[1] == "Wrote developer tooling docs." and tailored[1] is False
    # A candidate who writes in French keeps writing in French.
    french = ["Rédigé des procédures opérationnelles pour l'équipe."]
    out, tailored, _ = _run(["Rédigé des instructions opérationnelles."], GE, french)
    assert out == ["Rédigé des instructions opérationnelles."] and tailored == [True]


def test_posting_words_capitalised_as_a_product_are_lowered() -> None:
    posting = INFRA + " Our platform runs on shared infrastructure."
    bullet = "Programmed an ESP32 in C++ for an embedded Infrastructure Platform with 5 modules."
    out, _, _ = _run([bullet], posting)
    assert out == ["Programmed an ESP32 in C++ for an embedded infrastructure platform with 5 modules."]
    # The posting's own capitalised names are names, in its title too.
    out, _, _ = _run(["Shipped dashboards in Tableau for the team."], posting + " Tableau.")
    assert out == ["Shipped dashboards in Tableau for the team."]
    title_only = "Title: Infrastructure Engineer - Kafka\nDescription:\nRun our clusters."
    # Kafka is in no skill list; it keeps its capital because the candidate's
    # own bullets name it.
    out, _, _ = _run(["Wired an embedded Infrastructure rig to Kafka for logs."], title_only,
                     ["Streamed rig logs to Kafka."])
    assert out == ["Wired an embedded infrastructure rig to Kafka for logs."]


def test_the_candidate_s_own_words_are_never_an_echo() -> None:
    canon = ["Kept the platform build green."] * 3
    bullets = [f"Shipped release {n} for the platform team." for n in ("a", "b", "c")]
    out, _, reasons = _run(bullets, INFRA, canon)
    assert out == bullets and reasons == []


def test_a_cut_clause_takes_its_joining_word_with_it() -> None:
    from services.resumes.structured.posting_echo import _cut_clause

    text = ("Designed an LLM pipeline that returns structured JSON for deterministic rendering into LaTeX, "
            "preventing malformed content in compiled PDFs and ensuring consistent quality.")
    assert _cut_clause(text, "quality") == ("Designed an LLM pipeline that returns structured JSON for "
                                            "deterministic rendering into LaTeX, preventing malformed content "
                                            "in compiled PDFs.")
