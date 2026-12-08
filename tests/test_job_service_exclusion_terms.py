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


# ── templates ────────────────────────────────────────────────────────────────
# The examples above are real postings and stay: each is an incident. These
# state the rules those incidents are instances of, over any title and term.

import random  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quality import properties as P  # noqa: E402

_WORDS = ["AI", "ML", "Intern", "Maintenance", "C++", "C#", ".NET", "Co-op", "coop", "Senior", "Staff",
          "Staffing", "part-time", "Part Time", "(contract)", "Notepad++", "5+ years", "Hitachi", "Rail",
          "Stagiaire", "matériel", "Engineer", "QA", "Ciena", "Air", "Sr.", "Développeur", "R&D", "Data"]
# What people type into the exclusion box: words, symbols, regex, and broken regex.
_TERMS = _WORDS + ["part.?time", "senior|staff", "firmware[)", "(", "\\", "[a-", "a{2,", "*", "+", "?",
                   "^qa", "x$", "", "  ", "é", "\\bAI\\b", "(?<=x)y", ".*"]
# Terms whose text is also what they match, so that writing one into a title must exclude it.
_PLAIN = [w for w in _WORDS if w.strip()]


def _postings(rng: random.Random):
    def name(k):
        return rng.choice([" ", ", ", " - ", " (", ") ", "/"]).join(rng.choice(_WORDS) for _ in range(k))
    return {"title": name(rng.randint(0, 6)), "company": name(rng.randint(0, 2))}


def _term_lists(rng):
    return [rng.choice(_TERMS) for _ in range(rng.randint(0, 4))]


def test_no_term_anyone_can_type_breaks_the_filter():
    P.never_crashes(lambda case: job_service.matches_exclusion_terms(*case),
                    lambda rng: (_postings(rng), _term_lists(rng)))


def test_another_term_can_only_exclude_more():
    def pairs(rng):
        job, terms = _postings(rng), _term_lists(rng)
        return (job, terms), (job, terms + _term_lists(rng))

    P.monotonic(lambda case: job_service.matches_exclusion_terms(*case), pairs)


def test_case_never_decides_an_exclusion():
    def shout(case):
        job, terms = case
        return {k: v.swapcase() for k, v in job.items()}, [t.swapcase() for t in terms]

    P.metamorphic(lambda case: job_service.matches_exclusion_terms(*case),
                  lambda rng: (_postings(rng), [rng.choice(_PLAIN) for _ in range(rng.randint(1, 3))]),
                  change=shout, expect=lambda before, after: before == after)


def test_a_term_written_whole_into_the_title_excludes_it():
    def cases(rng):
        job, term = _postings(rng), rng.choice(_PLAIN)
        return job, term

    def written_in(case):
        job, term = case
        sep = random.Random(len(job["title"])).choice([" ", ", ", " (", " / ", " - "])
        return {**job, "title": f"{job['title']}{sep}{term} Intern"}, term

    P.metamorphic(lambda case: job_service.matches_exclusion_terms(case[0], [case[1]]), cases,
                  change=written_in, expect=lambda before, after: after is True)


def test_a_term_with_an_inline_flag_does_not_break_the_filter():
    assert job_service.matches_exclusion_terms({"title": "AI Intern", "company": "x"}, ["(?i)ai"]) in (True, False)
