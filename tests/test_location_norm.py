"""Listing locations: geo.db's names for the place the location gate reads.

These run against the real data/geo.db, the way the bot does. A listing's
location is whatever services.places reads out of the field, named the way
geo.db names it, so every expectation here is either geo.db's spelling
("Montréal") or the reader's rule (an unqualified name is its largest bearer,
a bare code is first a US state or Canadian province, one field is one
location unless a lowercase " or " separates them).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.ats_service import _place_index
from services.location_norm import normalize_location, repeats_location
from services.job_service import shape_job_item
from watchers.manager import WatcherManager

pytestmark = pytest.mark.skipif(_place_index() is None, reason="data/geo.db unavailable")


class TestCanadianLocationNormalization:
    @pytest.mark.parametrize("raw,expected", [
        ("Toronto, ON", "Toronto, Ontario, Canada"),
        ("Toronto, ON, CA", "Toronto, Ontario, Canada"),
        ("Toronto", "Toronto, Ontario, Canada"),
        ("Toronto, Ontario, Canada", "Toronto, Ontario, Canada"),
        ("Toronto, Canada", "Toronto, Ontario, Canada"),
        ("Waterloo, ON", "Waterloo, Ontario, Canada"),
        ("Mississauga, ON", "Mississauga, Ontario, Canada"),
        ("Vancouver, BC", "Vancouver, British Columbia, Canada"),
        # geo.db's spelling, whichever one the posting used.
        ("Montreal, QC", "Montréal, Quebec, Canada"),
        ("Montréal, QC", "Montréal, Quebec, Canada"),
        ("Calgary, AB", "Calgary, Alberta, Canada"),
        ("Ottawa, ON", "Ottawa, Ontario, Canada"),
        ("Markham, ON", "Markham, Ontario, Canada"),
        ("Hamilton, ON", "Hamilton, Ontario, Canada"),
        ("Whitby, ON", "Whitby, Ontario, Canada"),
    ])
    def test_canadian_cities_normalize_to_city_province_canada(self, raw, expected):
        assert normalize_location(raw) == expected


class TestWorkdayAndDashedFormats:
    @pytest.mark.parametrize("raw,expected", [
        ("CA - ON - Toronto", "Toronto, Ontario, Canada"),
        ("US - CA - San Francisco", "San Francisco, California, United States"),
        ("US - TX - Austin", "Austin, Texas, United States"),
        ("CA - Toronto", "Toronto, Ontario, Canada"),
        ("US - Remote", "United States - Remote"),
        # A lone CA is first California; "Canada - Remote" says otherwise.
        ("CA - Remote", "California, United States - Remote"),
    ])
    def test_workday_dashed_formats(self, raw, expected):
        assert normalize_location(raw) == expected


class TestStreetAddressesAndNoisyATSFormats:
    @pytest.mark.parametrize("raw,expected", [
        ("3401 Dufferin St., Toronto, ON", "Toronto, Ontario, Canada"),
        ("60 Bloor Street W, Toronto, ON", "Toronto, Ontario, Canada"),
        # A section of a city is listed as the city.
        ("7250 Mile End, Montreal, Quebec", "Montréal, Quebec, Canada"),
        ("665 Clyde Avenue, Mountain View, CA, USA", "Mountain View, California, United States"),
        ("AAH - San Diego, CA", "San Diego, California, United States"),
        ("ATASCADERO, CA, US", "Atascadero, California, United States"),
        ("Austin, TX - Data Center", "Austin, Texas, United States"),
        ("Boston Office", "Boston, Massachusetts, United States"),
        # SmartRecruiters writes the country as a lowercase ISO code.
        ("Pune, MH, in", "Pune, Maharashtra, India"),
        ("Recife, PE, br", "Recife, Pernambuco, Brazil"),
    ])
    def test_noisy_inputs_stripped_clean(self, raw, expected):
        assert normalize_location(raw) == expected

    @pytest.mark.parametrize("raw", ["0046-Chicago", "N/A", "Multiple Locations", "12 Locations", "Bay Area"])
    def test_a_field_naming_no_place_is_shown_as_written(self, raw):
        # The gate reads no place here either, so nothing is guessed for it.
        assert normalize_location(raw) == raw

    def test_a_first_part_geo_db_lacks_is_kept_above_the_place_read(self):
        # Gogama is below cities500's population floor; the listing keeps
        # the town the posting named instead of falling back to the province.
        assert normalize_location("Gogama, ON") == "Gogama, Ontario, Canada"


class TestRemoteAndHybridVariants:
    @pytest.mark.parametrize("raw,expected", [
        ("Remote - Canada", "Canada - Remote"),
        ("Canada - Remote", "Canada - Remote"),
        ("Remote (Canada)", "Canada - Remote"),
        ("Canada Remote", "Canada - Remote"),
        ("Toronto, ON (Remote)", "Toronto, Ontario, Canada - Remote"),
        ("Toronto, Remote", "Toronto, Ontario, Canada - Remote"),
        ("Vancouver, BC (Hybrid)", "Vancouver, British Columbia, Canada - Hybrid"),
        ("Remote", "Remote"),
    ])
    def test_remote_and_hybrid_variants(self, raw, expected):
        assert normalize_location(raw) == expected


class TestDisambiguationAndEdgeCases:
    def test_an_unqualified_name_is_its_largest_bearer(self):
        assert normalize_location("Ontario") == "Ontario, Canada"
        assert normalize_location("London") == "London, England, United Kingdom"

    def test_a_qualifier_picks_the_smaller_bearer(self):
        assert normalize_location("Ontario, Canada") == "Ontario, Canada"
        assert normalize_location("Ontario, CA") == "Ontario, California, United States"
        assert normalize_location("Ontario, CA, US") == "Ontario, California, United States"
        assert normalize_location("London, ON") == "London, Ontario, Canada"

    def test_california_vs_canada_disambiguation(self):
        assert normalize_location("Union City, CA") == "Union City, California, United States"
        # California holds no Toronto, so CA reads as the country that does.
        assert normalize_location("Toronto, CA") == "Toronto, Ontario, Canada"

    def test_or_separates_locations_and_nothing_else_does(self):
        assert normalize_location("Hybrid (Hamburg) or Remote (Germany)") == \
            "Hamburg, Germany - Hybrid or Germany - Remote"
        # Semicolons are parameters of one location, read left to right.
        assert normalize_location("Boston, MA; Mountain View, CA; Toronto, ON") == "Toronto, Ontario, Canada"

    def test_pure_country_names(self):
        assert normalize_location("Canada") == "Canada"
        assert normalize_location("United States") == "United States"
        assert normalize_location("USA") == "United States"

    @pytest.mark.parametrize("raw", [
        "Toronto, ON", "Montreal, QC", "Ontario", "Ontario, CA", "Flushing, NY",
        "Québec, QC", "Mexico City", "Remote (Hungary)", "Pune, MH, in",
        "Hybrid (Hamburg) or Remote (Germany)", "Gogama, ON", "Bay Area",
    ])
    def test_a_listed_location_reads_back_as_itself(self, raw):
        # The gate reads the shaped location, so the listing must not move
        # a posting to another place when it is read a second time.
        shown = normalize_location(raw)
        assert normalize_location(shown) == shown


class TestRepeatsLocation:
    @pytest.mark.parametrize("text,location", [
        ("Toronto, ON", "Toronto, ON"),
        ("Toronto", "Toronto, Ontario, Canada"),
        ("Remote", "Canada - Remote"),
        ("Remote - Canada", "Canada - Remote"),
    ])
    def test_the_location_said_again(self, text, location):
        assert repeats_location(text, location)

    @pytest.mark.parametrize("text,location", [
        ("Mobile", "Toronto, Ontario, Canada"),
        ("12 Months", "Toronto, Ontario, Canada"),
        ("Remote", "Toronto, Ontario, Canada"),
        ("Vancouver", "Toronto, Ontario, Canada"),
    ])
    def test_part_of_the_title(self, text, location):
        assert not repeats_location(text, location)


class TestPostingTitleIntegration:
    @staticmethod
    def _header(row: dict) -> str:
        item = shape_job_item(row, "test")
        return WatcherManager.format_job_watcher_message(item).split("\n")[0]

    def test_shape_job_item_standardizes_location(self):
        item = shape_job_item({
            "title": "Software Engineer Intern", "company": "Twilio",
            "location": "Toronto, ON", "job_url": "https://example.com/job1",
            "site": "greenhouse",
        }, "greenhouse")
        assert item["location"] == "Toronto, Ontario, Canada"
        assert item["title"].endswith("(Toronto, Ontario, Canada)")

    def test_a_trailing_parenthetical_that_is_the_location_is_not_kept(self):
        header = self._header({
            "title": "Software Engineer Intern (Toronto, ON)", "company": "Twilio",
            "location": "Toronto, ON", "job_url": "https://example.com/job2",
            "_source_site": "greenhouse",
        })
        assert header == "[Greenhouse/Twilio] Software Engineer Intern (Toronto, Ontario, Canada)"

    def test_workday_slug_company_and_dashed_location(self):
        header = self._header({
            "title": "Intern Engineer (CA - ON - Toronto)", "company": "generaldynamics",
            "location": "CA - ON - Toronto", "job_url": "https://example.com/job4",
            "_source_site": "workday",
            "description": "About General Dynamics: General Dynamics is a global aerospace company.",
        })
        assert header == "[Workday/General Dynamics] Intern Engineer (Toronto, Ontario, Canada)"

    def test_remote_listing_has_one_pair_of_parentheses(self):
        header = self._header({
            "title": "Data Analyst", "company": "Shopify", "location": "Remote (Canada)",
            "job_url": "https://ca.linkedin.com/jobs/view/1", "_source_site": "linkedin",
        })
        assert header == "[LinkedIn/Shopify] Data Analyst (Canada - Remote)"


# ── templates ────────────────────────────────────────────────────────────────

import random  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quality import properties as P  # noqa: E402

_LOCATION_BITS = ["Toronto", "ON", "Ontario", "Canada", "CA", "Montreal", "Montréal", "QC", "Waterloo",
                  "Remote", "Hybrid", "US", "United States", "New York", "NY", "London", "UK", "Springfield",
                  "Store - Ellicott City", "MD", "Bengaluru", "Karnataka", "India", "Vancouver", "BC",
                  "Anywhere", "Multiple Locations", "Mississauga", "Paris", "France", "Texas"]


def _raw_locations(rng: random.Random):
    def one():
        return rng.choice([", ", ", ", " - ", " / ", " "]).join(rng.choice(_LOCATION_BITS)
                                                             for _ in range(rng.randint(1, 3)))
    return rng.choice([" or ", "; ", " | "]).join(one() for _ in range(rng.randint(1, 2)))


def test_a_normalized_location_normalizes_to_itself():
    """Rows are normalized at scrape time and again when a listing is rendered
    or re-checked: the second pass must find the place the first one named."""
    P.idempotent(normalize_location, _raw_locations, seeds=range(150))
