"""canonicalize_job_link: the identity a posting's link is known by.

Dedupe keys, archive search, the description cache and best-jobs all compare
links through it, so two sightings of one posting must come out the same and
two postings must not. Stated as rules over generated links rather than a
handful of examples, because the inputs are whatever boards and people paste.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import properties as P  # noqa: E402
from services.job_service import TRACKING_QUERY_KEYS, canonicalize_job_link  # noqa: E402


def _posting(rng: random.Random) -> str:
    """A posting link in one of the shapes the boards really use."""
    n = rng.randint(1, 10**9)
    slug = rng.choice(["acme", "globex", "initech"])
    return rng.choice([
        f"https://www.linkedin.com/jobs/view/{n}",
        f"https://boards.greenhouse.io/{slug}/jobs/{n}",
        f"https://jobs.lever.co/{slug}/{n:x}-{n % 977:x}",
        f"https://ca.indeed.com/viewjob?jk={n:x}",
        f"https://{slug}.wd5.myworkdayjobs.com/en-US/External/job/Toronto/Engineer_R{n}",
        f"https://jobs.ashbyhq.com/{slug}/{n:x}?department=eng",
    ])


def _tracker(rng: random.Random) -> tuple[str, str]:
    key = rng.choice(sorted(TRACKING_QUERY_KEYS) + ["utm_source", "utm_campaign", "UTM_Medium", "Ref"])
    return key, rng.choice(["x", "jobs_feed", "123", "a%20b"])


def _add_query(url: str, key: str, value: str) -> str:
    return f"{url}{'&' if '?' in url else '?'}{key}={value}"


_HOSTILE = list("abcXYZ019 .,-_&+%/?#=:()[]{}'\"\\\n\t") + [
    "é", "İ", "ß", "\U0001f680", "https://", "www.", "?utm_source=x", "#frag", "&amp;", "[::1]"]


def _hostile(rng: random.Random) -> str:
    return "".join(rng.choice(_HOSTILE) for _ in range(rng.randint(0, 16)))


def test_canonicalizing_twice_is_canonicalizing_once():
    """A stored canonical link is compared with a fresh one canonicalized
    again, so a second pass must change nothing -- it once left a trailing
    space that only the second pass stripped."""
    def spaced(rng):
        """What a link pasted from a sentence looks like: a space before a fragment."""
        return f"https://{rng.choice(['jobs.example.com', 'Acme.io'])}/{rng.randint(0, 99)}{' ' * rng.randint(1, 3)}#apply"
    P.idempotent(canonicalize_job_link, lambda rng: rng.choice([_posting(rng), _hostile(rng), spaced(rng)]),
                 seeds=range(2000))


def test_no_link_crashes_it():
    """A "[" in a host made urlparse raise "Invalid IPv6 URL", and one such
    link took down the whole dedupe or archive search it sat in."""
    P.never_crashes(canonicalize_job_link, _hostile, seeds=range(3000))
    assert canonicalize_job_link("https://[broken/job/1") == "https://[broken/job/1"


def test_tracking_never_makes_a_second_posting():
    """The same posting reached from a feed, an email or a search carries
    different tracking; all of them are one link."""
    def decorate(case):
        url, extras = case
        for key, value in extras:
            url = _add_query(url, key, value)
        return url

    P.metamorphic(lambda case: canonicalize_job_link(case[0]), lambda rng: (_posting(rng), [_tracker(rng) for _ in range(rng.randint(1, 3))]),
                  change=lambda case: (decorate(case), []), expect=lambda a, b: a == b, seeds=range(600))


def test_fragment_host_case_and_trailing_slash_never_make_a_second_posting():
    def variant(url: str, rng: random.Random) -> str:
        scheme, rest = url.split("://", 1)
        host, _, path = rest.partition("/")
        path, q, query = path.partition("?")
        path = path + ("/" if rng.random() < 0.5 else "")
        return f"{scheme}://{host.upper() if rng.random() < 0.5 else host}/{path}{q}{query}#{rng.choice(['top', 'apply', ''])}"

    P.for_all(lambda rng: (url := _posting(rng), variant(url, rng)),
              lambda pair: canonicalize_job_link(pair[0]) == canonicalize_job_link(pair[1]),
              seeds=range(600), template="same_posting")


def test_query_order_never_makes_a_second_posting():
    P.order_independent(
        lambda params: canonicalize_job_link("https://ca.indeed.com/viewjob?" + "&".join(params)),
        lambda rng: [f"{k}={v}" for k, v in {"jk": f"{rng.randint(0, 10**6):x}", "from": "serp",
                                             "vjs": str(rng.randint(0, 9)), "tk": "abc"}.items()
                     if k == "jk" or rng.random() < 0.6],
        seeds=range(300))


def test_two_postings_never_share_a_link():
    """What identifies the posting -- its path, its jk -- survives."""
    def two(rng):
        a, b = _posting(rng), _posting(rng)
        return (a, b) if a != b else P.SKIP
    P.for_all(two, lambda pair: canonicalize_job_link(pair[0]) != canonicalize_job_link(pair[1]),
              seeds=range(1000), template="distinct_postings")
