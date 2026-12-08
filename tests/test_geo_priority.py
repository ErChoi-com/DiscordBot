"""Asking Canada-yielding company boards first, learned from the archive.

The ATS fleet is collected globally -- neither harvester nor scraper has any
notion of country -- while a channel is usually scoped to one. Measured over a
3-day window, 1.9% of archived ATS rows were Canadian against roughly 29% US.

This module orders; it never filters. Every slug handed to rank() comes back,
so a cycle submits exactly the work it would have anyway. The order only
decides who is inside the part that ran when a cycle is cut off.

Hermetic: no archive, no network. The scan is exercised through `build`, which
takes rows directly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.jba import geo_priority as G  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quality import properties as P  # noqa: E402


# ── the CA ambiguity, which is the whole difficulty ──────────────────────────

@pytest.mark.parametrize("location", [
    "Toronto, ON, CA",
    "Montréal, Québec, ca",
    "Vancouver, British Columbia, Canada",
    "Ottawa, Ontario",
    "Calgary, AB, CA",
    "Canada",
])
def test_canadian_locations_are_recognised(location):
    assert G._is_canadian(location) is True


@pytest.mark.parametrize("location", [
    "San Francisco, CA",          # California, not Canada -- the trap
    "Los Angeles, CA, US",
    "Austin, TX, us",
    "Boston, MA, US",
    "Dubai, AE",
    "Berlin, DE",
    "Remote, CA",                 # bare tail, no province beside it
    "",
])
def test_non_canadian_locations_are_rejected(location):
    assert G._is_canadian(location) is False


def test_a_bare_ca_tail_needs_a_province_beside_it():
    """"Toronto, ON, CA" and "San Francisco, CA" end in the same two letters.
    A tail alone can never decide it; a province code is what separates them.
    """
    assert G._is_canadian("Somewhere, ON, CA") is True
    assert G._is_canadian("Somewhere, CA") is False


# ── building the set ─────────────────────────────────────────────────────────

def test_a_company_is_indexed_under_every_country_it_posts_in():
    """Keyed by country, not by a Canada flag: a board that posts in both is
    a first-choice for either channel, and collapsing that to one boolean is
    what would tie this to a single region.
    """
    rows = [("acme", "Austin, TX, us"), ("acme", "Toronto, ON, CA")]
    got = G.build(rows)
    assert got["CA"] == {"acme"}
    assert got["US"] == {"acme"}


def test_a_country_with_no_postings_is_simply_absent():
    assert "CA" not in G.build([("acme", "Austin, TX, us")])


def test_slugs_are_matched_case_insensitively():
    assert G.build([("ACME", "Toronto, ON, CA")])["CA"] == {"acme"}


def test_rows_without_a_company_are_skipped():
    assert G.build([("", "Toronto, ON, CA"), ("  ", "Ottawa, Ontario")]) == {}


def test_an_undecidable_location_is_indexed_nowhere():
    """"San Francisco, CA" could be either country. Indexing it under a guess
    would spend priority slots on the wrong region.
    """
    assert G.build([("acme", "San Francisco, CA")]) == {}


# ── workday's slug shape ─────────────────────────────────────────────────────

def test_a_workday_slug_matches_on_its_tenant():
    """The fleet stores `tenant|host|site`; the archive records only the tenant.
    Before this, workday reported 0 Canada-yielding companies out of 14,990 --
    an exact match found nothing at all.
    """
    assert "ahri" in G.match_keys("ahri|wd3|ahri1")
    assert G.rank(["ahri|wd3|ahri1", "other|wd1|x"], {"ahri"}) == ["ahri|wd3|ahri1", "other|wd1|x"]


def test_a_plain_slug_yields_only_itself():
    assert G.match_keys("acme") == ("acme",)


def test_match_keys_keeps_the_full_slug_too():
    """A platform that does record the full triple must still match."""
    assert "ahri|wd3|ahri1" in G.match_keys("ahri|wd3|ahri1")


# ── ranking: order only, never membership ────────────────────────────────────

def test_ranking_moves_preferred_slugs_to_the_front():
    got = G.rank(["a", "b", "c", "d"], {"c", "a"})
    assert got[:2] == ["a", "c"]



def test_ranking_an_empty_fleet_is_not_an_error():
    assert G.rank([], {"a"}) == []


# ── cache ────────────────────────────────────────────────────────────────────


def test_slugs_for_an_unseen_country_is_empty_not_an_error(tmp_path):
    p = tmp_path / "geo.json"
    G.save_cache({"by_country": {"CA": ["acme"]}, "sources": {}}, p)
    assert G.slugs_for("JP", p) == frozenset()


def test_a_country_code_is_looked_up_case_insensitively(tmp_path):
    p = tmp_path / "geo.json"
    G.save_cache({"by_country": {"CA": ["acme"]}, "sources": {}}, p)
    assert G.slugs_for("ca", p) == frozenset({"acme"})


def test_countries_reports_what_the_archive_has_seen(tmp_path):
    """So a channel scoped somewhere unusual can be told whether prioritising
    its region would do anything at all before it is wired in.
    """
    p = tmp_path / "geo.json"
    G.save_cache({"by_country": {"CA": ["a"], "US": ["a", "b", "c"]}, "sources": {}}, p)
    assert G.countries(p) == {"US": 3, "CA": 1}


def test_an_empty_cache_leaves_the_order_untouched(tmp_path):
    """A checkout with no archive yet must not reorder anything, rather than
    treating "nothing known" as "nothing preferred" and silently shuffling.
    """
    fleet = ["a", "b", "c"]
    assert G.rank(fleet, G.slugs_for("CA", tmp_path / "nope.json")) == fleet


# ── country generality: the module must not be Canada-shaped ────────────────

@pytest.mark.parametrize("location,expected", [
    ("Berlin, Germany", "DE"),
    ("Stockholm, Sweden", "SE"),
    ("Amsterdam, NL", "NL"),
    ("Sydney, AU", "AU"),
    ("Dubai, AE", "AE"),
    ("London, GB", "GB"),
    ("Austin, TX", "US"),
    ("Austin, TX, us", "US"),
])
def test_countries_other_than_canada_resolve(location, expected):
    assert G.country_of(location) == expected


@pytest.mark.parametrize("location", [
    "San Francisco, CA",   # California or Canada
    "Berlin, DE",          # Germany or Delaware
    "Dover, DE",           # Delaware or Germany
    "Something, IN",       # Indiana or India
    "Somewhere, GA",       # Georgia the state or the country
])
def test_a_code_that_is_both_a_us_state_and_a_country_stays_undecided(location):
    """Reading DE as Delaware labelled every German posting American in a first
    cut. Neither reading can be had from the code alone, and guessing spends the
    priority slots on the wrong country -- worse than not prioritising.
    """
    assert G.country_of(location) == ""


@pytest.mark.parametrize("location,expected", [
    ("Dover, DE, US", "US"),
    ("Toronto, ON, CA", "CA"),
    ("Berlin, Germany", "DE"),
])
def test_an_ambiguous_code_resolves_when_something_beside_it_decides(location, expected):
    assert G.country_of(location) == expected


def test_ranking_works_for_a_country_that_is_not_the_default():
    """The point of keying by country: a channel scoped to Germany gets the
    same treatment by passing a different code, not by editing this module.
    """
    rows = [("acme", "Berlin, Germany"), ("other", "Toronto, ON, CA")]
    idx = G.build(rows)
    assert G.rank(["other", "acme"], idx["DE"]) == ["acme", "other"]
    assert G.rank(["acme", "other"], idx["CA"]) == ["other", "acme"]


# ── the partition boundary, which the rotation needs ────────────────────────

def test_partition_returns_the_two_groups_rank_concatenates():
    front, back = G.partition(["a", "b", "c", "d"], {"c", "a"})
    assert front == ["a", "c"]
    assert back == ["b", "d"]



def test_nothing_preferred_means_an_empty_front_not_an_empty_back():
    """The caller rotates `back`. Collapsing "no opinion" into an empty back
    would hand the whole fleet to the head and rotate nothing at all, which is
    exactly the checkout that needs the rotation most.
    """
    front, back = G.partition(["a", "b", "c"], set())
    assert front == []
    assert back == ["a", "b", "c"]


def test_a_workday_tenant_lands_in_the_front():
    front, back = G.partition(["ahri|wd3|ahri1", "other|wd1|x"], {"ahri"})
    assert front == ["ahri|wd3|ahri1"]
    assert back == ["other|wd1|x"]


# ── templates ────────────────────────────────────────────────────────────────

def _fleets(rng):
    """A fleet (duplicates allowed, as a merged list can hold) and a preferred set:
    empty, all of it, or any part, plus slugs the fleet does not have."""
    pool = [f"c{i}" for i in range(rng.randint(0, 60))]
    fleet = [rng.choice(pool) for _ in range(rng.randint(0, 80))] if pool else []
    shape = rng.choice(["none", "all", "some"])
    preferred = set() if shape == "none" else set(fleet) if shape == "all" else set(rng.sample(pool, len(pool) // 3))
    return fleet, preferred | {"not-in-the-fleet"}


def test_ranking_is_the_fleet_rearranged():
    """A cycle submits exactly the work it would have anyway: never a filter."""
    P.nothing_lost(lambda case: G.rank(*case), _fleets, expected=lambda case: case[0])


def test_each_group_keeps_the_fleets_order_and_the_preferred_come_first():
    def groups(case):
        return G.partition(*case)

    def in_fleet_order(case):
        fleet, preferred = case
        return [s for s in fleet if s in preferred], [s for s in fleet if s not in preferred]

    P.matches_reference(groups, in_fleet_order, _fleets)


def test_partition_agrees_with_rank_on_every_input():
    """One definition of "preferred", not two."""
    P.matches_reference(lambda case: G.rank(*case), lambda case: sum(G.partition(*case), []), _fleets)


def _caches(rng):
    codes = ["CA", "US", "GB", "DE", "IN"]
    return {
        "by_country": {c: sorted(rng.sample([f"s{i}" for i in range(30)], rng.randint(0, 6)))
                       for c in rng.sample(codes, rng.randint(0, len(codes)))},
        "sources": {f"{i}.zip": [rng.randint(0, 10**9), rng.random() * 10**9] for i in range(rng.randint(0, 3))},
    }


def test_the_cache_round_trips_and_is_written_atomically(tmp_path):
    paths = iter(range(10**6))

    def save(cache):
        p = tmp_path / f"geo{next(paths)}.json"
        G.save_cache(cache, p)
        assert not list(tmp_path.glob("*.tmp")), "a temporary file was left behind"
        return p

    P.round_trip(save, G.load_cache, _caches, seeds=range(60))


def test_any_cache_file_reads_as_a_cache_and_never_raises(tmp_path):
    """Missing, corrupt, invalid UTF-8, any JSON value of the wrong shape: the cache
    is derived data, so a bad one reads as empty instead of stopping the scrape."""
    paths = iter(range(10**6))

    def junk(rng):
        kind = rng.choice(["missing", "bytes", "json", "half"])
        if kind == "missing":
            return None
        if kind == "bytes":
            return rng.randbytes(rng.randint(0, 64))
        value = rng.choice([[], ["a"], {}, {"by_country": []}, {"by_country": None}, "x", 3, None,
                            {"by_country": {"CA": ["a"]}}, {"sources": {}}])
        text = json.dumps(value).encode()
        return text[: rng.randint(0, len(text))] if kind == "half" else text

    def read(data):
        p = tmp_path / f"c{next(paths)}.json"
        if data is not None:
            p.write_bytes(data)
        cache = G.load_cache(p)
        assert isinstance(cache, dict) and isinstance(cache.get("by_country"), dict), cache

    P.never_crashes(read, junk)


def test_a_deeply_nested_cache_reads_as_empty(tmp_path):
    p = tmp_path / "geo.json"
    p.write_text("[" * 100_000 + "]" * 100_000, encoding="utf-8")
    assert G.load_cache(p)["by_country"] == {}
