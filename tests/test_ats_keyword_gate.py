"""The keyword matcher the per-platform ATS scripts use, the level a channel's
keywords imply, and the watcher's cheap filters asking nothing about the field.

The watcher no longer gates on keywords: a literal check rejected
"Mechanical Intern" for "mechanical engineering" and "Chemist" for
"Chemistry", and boards got none at all. channel_semantic_filter judges the
field for every source. `_matches_keywords` stays for the standalone
per-platform scrapers. Two failures it has had:
- an OR over every keyword, so "intern" alone let "Pharmacy Student" and
  "Field Marketing Coordinator Intern" into an engineering feed;
- an AND of "any prefix term" with the last term, by substring, which kept
  P 0.97 at R 0.14 and passed 0 of 34 real candidates over two days.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import properties as P  # noqa: E402

from services.ats_service import _description_names_field, _matches_keywords
from services.job_service import channel_prefilter, effective_role_filters

COMPENG = '"computer engineering" software "electrical engineering" intern'
MECH = '"mechanical engineering" aerospace mechatronics intern'


@pytest.mark.parametrize("title", [
    "Software Developer Intern",
    "Electrical Engineer Co-op",             # "engineering" finds "Engineer" by stem
    "Computer Engineering Student - Winter 2027",
    "Embedded SOFTWARE intern",              # case
])
def test_a_field_word_in_the_title_passes(title):
    assert _matches_keywords(title, COMPENG)


@pytest.mark.parametrize("title", [
    "Pharmacy Student Part Time Day",
    "Field Marketing Coordinator Intern - Windsor",
    "Banking Advisor Intern",
    "Internal Audit Analyst",                # whole words: "intern" is not in "Internal"
])
def test_a_level_word_alone_is_not_field_evidence(title):
    assert not _matches_keywords(title, COMPENG)


def test_a_description_that_names_the_field_rescues_a_title_without_it():
    desc = ("We are looking for students pursuing a degree in Electrical or Computer Engineering "
            "to work on FPGA verification.")
    assert not _matches_keywords("FPGA Design Verification Intern", COMPENG)
    assert _matches_keywords("FPGA Design Verification Intern", COMPENG, desc)


def test_one_common_word_in_the_description_is_not_enough():
    # "software" is in nearly every posting's boilerplate.
    desc = "Our team uses modern software to serve customers in 40 branches."
    assert not _description_names_field(desc, COMPENG)
    assert not _matches_keywords("Banking Advisor Intern", COMPENG, desc)


def test_two_distinct_field_words_in_the_description_count():
    desc = "You will support aerospace programs and mechatronics test rigs."
    assert _description_names_field(desc, MECH)


def test_level_words_and_broad_nouns_still_count_when_nothing_else_is_given():
    assert _matches_keywords("Summer Intern 2027", "intern")
    assert _matches_keywords("QA Engineer II", "QA Engineer")          # "qa" is the field
    assert not _matches_keywords("Mechanical Engineer", "QA Engineer")  # "engineer" alone is not
    assert _matches_keywords("Senior Analyst", "analyst")


# Keywords written after the gate's word lists were frozen, to check they
# were not fitted to the benchmark's own queries.
@pytest.mark.parametrize("keywords,title,expected", [
    ("nurse RN", "Nursing Supervisor", True),             # family: nurse -> nursing
    ("accountant CPA", "Accounting Clerk", True),
    ('"staff accountant"', "Staff Accountant", True),     # a quoted phrase is never a level
    ('"data entry"', "Data Entry Clerk", True),
    ('"senior living"', "Senior Living Care Aide", True),
    ("UX designer", "Graphic Design Lead", False),        # "designer" must not reach "design"
    ("developer", "Business Development Rep", False),     # nor "developer" "development"
    ("AI", "Aircraft Mechanic", False),                   # unstemmed short word stays whole
    ("devops SRE", "Site Reliability Engineer (SRE)", True),
])
def test_held_out_keywords(keywords, title, expected):
    assert _matches_keywords(title, keywords) is expected


# -- rules every keyword set keeps, over generated titles ----------------

_KEYWORD_SETS = [COMPENG, MECH, "nurse RN", "UX designer", "devops SRE", "AI", "analyst", "QA Engineer",
                 '"data entry"', "intern", "developer"]
_TITLE_WORDS = ("Software Developer Intern Electrical Engineer Co-op Computer Engineering Student Pharmacy "
                "Field Marketing Internal Audit Analyst Nursing Supervisor Aircraft Mechanic Site Reliability "
                "(SRE) Graphic Design Lead Business Development Data Entry Clerk QA Mechanical aerospace "
                "mechatronics FPGA verification").split()


def _title(rng):
    return " ".join(rng.choice(_TITLE_WORDS) for _ in range(rng.randint(1, 5)))


def test_case_never_decides_a_match():
    """Boards shout ("EMBEDDED SOFTWARE INTERN") and people type keywords in
    any case; neither may change the answer."""
    def same_in_any_case(case):
        kw, title = case
        want = _matches_keywords(title, kw)
        return all(_matches_keywords(f(title), g(kw)) == want
                   for f in (str.upper, str.lower, str.title) for g in (str.upper, str.lower))
    P.for_all(lambda rng: (rng.choice(_KEYWORD_SETS), _title(rng)), same_in_any_case, seeds=range(600),
              template="case_blind")


def test_a_description_can_only_rescue_a_title_never_sink_one():
    """The description is extra evidence for the field: it may let a title
    in, but a title that matched on its own must still match beside any text."""
    def without_then_with(rng):
        words = _TITLE_WORDS + ["the", "and", "degree", "in", "students"]
        kw, title = rng.choice(_KEYWORD_SETS), _title(rng)
        desc = " ".join(rng.choice(words) for _ in range(rng.randint(0, 25)))
        return (kw, title, ""), (kw, title, desc)
    P.monotonic(lambda c: _matches_keywords(c[1], c[0], c[2]), without_then_with, seeds=range(600))


def test_no_keywords_matches_everything():
    P.for_all(lambda rng: (_title(rng), rng.choice(["", " ", "   ", "\t"])),
              lambda c: _matches_keywords(*c), seeds=range(200), template="no_keywords")


@pytest.mark.parametrize("keywords,set_filters,expected", [
    ("physics intern", [], ["internship"]),
    ("mechanical co-op", [], ["internship"]),
    ("software new grad", [], ["entry"]),
    ("physics intern", ["junior"], ["junior"]),           # the channel's own choice wins
    ("senior living", [], []),                            # "senior" is too ambiguous to imply a level
    ("data entry", [], []),
    ("team lead", [], []),
    ('"intern program manager"', [], []),                 # quoted: a field phrase, not a level
])
def test_implied_role_filters(keywords, set_filters, expected):
    assert effective_role_filters(keywords, set_filters) == expected


def test_the_cheap_filters_ask_nothing_about_the_field():
    """Off-field titles survive the prefilter -- for ATS rows and board
    results alike -- so the semantic filter is the one that judges them."""
    settings = {"keywords": '"mechanical engineering" intern', "location": "Toronto",
                "role_filters": [], "exclusion_terms": ["pharmacy"]}
    items = [
        {"title": "Mechanical Intern", "location": "Toronto, ON", "sites": ["greenhouse"]},
        {"title": "Registered Nurse Intern", "location": "Toronto, ON", "sites": ["linkedin"]},
        {"title": "Pharmacy Intern", "location": "Toronto, ON", "sites": ["indeed"]},
        {"title": "Mechanical Engineering Intern", "location": "Vancouver, BC", "sites": ["lever"]},
        {"title": "Mechanical Engineer", "location": "Toronto, ON", "sites": ["lever"]},  # no "intern" implied level
    ]
    kept, dropped = channel_prefilter(items, settings)
    assert [i["title"] for i in kept] == ["Mechanical Intern", "Registered Nurse Intern"]
    assert set(dropped) == {"role", "exclusion", "location"}
    assert dropped == {"role": 1, "exclusion": 1, "location": 1}