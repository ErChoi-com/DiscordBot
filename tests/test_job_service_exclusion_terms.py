"""Exclusion terms match whole terms only.

The titles are real postings from the job channels' history. Under the old
unanchored search, the #daniels-gay channel's "AI" and "ML" terms dropped
every one of the false-positive cases below.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from services import job_service


def _excluded(title: str, company: str, terms: list[str]) -> bool:
    return job_service.matches_exclusion_terms({"title": title, "company": company}, terms)


MIXSIG_TERMS = ["chemistry", "civil", "mechanical", "chemical", "ML", "AI", "environmental", "materials"]


def test_short_terms_do_not_match_inside_words():
    for title, company in [
        ("Maintenance Co-op Student - Winter 2027 (12 Month Term)", "Johnson Electric"),
        ("Electrical Component Engineering Intern (Fall 2026 or Winter 2027)", "Hitachi Rail"),
        ("2027 Early Careers: Summer Intern, Claims - Canada - Toronto, Ontario", "Aig"),
        ("Stagiaire développement matériel (hardware)", "Distech Controls"),
        ("Air Quality, Noise and Vibration Engineer Intern/Co-op", "Arcadis"),
        ("Frontend Developer Co-op (HTML/CSS)", "Shopify"),
    ]:
        assert not _excluded(title, company, MIXSIG_TERMS), title


def test_whole_terms_still_match():
    assert _excluded("AI Research Intern", "Cohere", MIXSIG_TERMS)
    assert _excluded("ML Platform Co-op", "Kinaxis", MIXSIG_TERMS)
    assert _excluded("Stagiaire en genie mecanique / Mechanical Engineering Intern", "Arup", MIXSIG_TERMS)
    # Case-insensitive, and punctuation is a term boundary.
    assert _excluded("Intern, Applied-AI Systems", "RBC", MIXSIG_TERMS)
    assert _excluded("Data Analyst (ai/ml)", "Bmo", MIXSIG_TERMS)


def test_company_name_is_searched_as_whole_terms():
    assert _excluded("Hardware Intern", "Cognizant", ["cognizant"])
    assert not _excluded("Hardware Intern", "Cognizant Technology", ["cogni"])


def test_the_ciena_posting_passes_the_mixsig_channel():
    assert not _excluded(
        "Hardware (PCBA) Design and Verification Intern (Winter 2027 - 4 months)",
        "Ciena",
        MIXSIG_TERMS,
    )


def test_plural_and_longer_forms_are_different_terms():
    # "intern" is its own term: it does not exclude "Internship".
    assert _excluded("QA Engineer Intern", "Ciena", ["intern"])
    assert not _excluded("QA Engineer Internship Program", "Ciena", ["intern"])


def test_regex_terms_keep_working_as_whole_terms():
    # The settings panel's own placeholder example.
    assert _excluded("QA Analyst, Part-Time", "Loblaw", ["part.?time"])
    assert _excluded("QA Analyst (parttime)", "Loblaw", ["part.?time"])
    assert not _excluded("QA Analyst, Counterpart Timelines", "Loblaw", ["part.?time"])
    # Alternation stays inside the boundary group.
    assert _excluded("Senior QA Engineer", "Ciena", ["senior|staff"])
    assert not _excluded("QA Engineer, Staffing Tools", "Ciena", ["senior|staff"])


def test_terms_with_non_word_edges_and_invalid_regex():
    # "c++" compiles as a possessive "c+" on Python 3.11+; "+" is taken literally.
    assert _excluded("C++ Developer Co-op", "Ross Video", ["c++"])
    assert not _excluded("C Developer Co-op", "Ross Video", ["c++"])
    assert _excluded("Tools Developer (Notepad++)", "Ross Video", ["notepad++"])
    assert not _excluded("Firmware Intern", "Ross Video", ["firmware[)"])  # invalid regex -> literal
    assert _excluded("Firmware[) Intern", "Ross Video", ["firmware[)"])
    assert _excluded("QA Engineer (contract)", "Ciena", ["(contract)"])  # regex group, still matches
    assert _excluded("Co-op, Estimator", "Aecon Group Inc.", ["co-op"])
    assert not _excluded("Coop Estimator", "Aecon", ["co-op"])


def test_empty_terms_exclude_nothing():
    assert not _excluded("AI Intern", "Cohere", [])
    assert not _excluded("AI Intern", "Cohere", ["", "  "])
