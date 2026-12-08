"""restore_name_casing: bolded names the writer lowercased take the listing's
or profile's spelling (strong trial wide_s4 build 16, 2026-11-14: 'oracle',
'selenium', 'scrum' on a QA resume)."""
from __future__ import annotations

from services.resumes.structured.emphasis import restore_name_casing

SPELLED = {"oracle": "Oracle", "selenium": "Selenium", "scrum": "Scrum", "aws": "AWS"}


def test_lowercased_names_take_the_listings_spelling() -> None:
    text = r"Ran \textbf{selenium} suites against \textbf{oracle} and \textbf{aws} in \textbf{scrum} sprints."
    assert restore_name_casing(text, SPELLED) == (
        r"Ran \textbf{Selenium} suites against \textbf{Oracle} and \textbf{AWS} in \textbf{Scrum} sprints.")


def test_a_term_written_with_any_capital_is_left_alone() -> None:
    text = r"Queried \textbf{OrAcle} and \textbf{PostgreSQL}."
    assert restore_name_casing(text, SPELLED) == text


def test_spaces_inside_a_bold_move_outside_it() -> None:
    # wide_a5 build 4 printed '\textbf{ .NET}'.
    assert restore_name_casing(r"using \textbf{ .NET} and \textbf{oracle }.", SPELLED) == (
        r"using  \textbf{.NET} and \textbf{Oracle} .")


def test_unknown_terms_and_plain_text_are_untouched() -> None:
    text = r"Used \textbf{pytest} with oracle data."
    assert restore_name_casing(text, SPELLED) == text
