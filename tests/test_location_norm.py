"""Unit tests for canonical location normalization across job postings."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.location_norm import (
    normalize_location,
    standardize_title_location,
    is_likely_location,
)
from services.job_service import shape_job_item
from watchers.manager import WatcherManager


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
        ("Montreal, QC", "Montreal, Quebec, Canada"),
        ("Montréal, QC", "Montreal, Quebec, Canada"),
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
        ("US - Remote", "Remote, United States"),
        ("CA - Remote", "Remote, Canada"),
    ])
    def test_workday_dashed_formats(self, raw, expected):
        assert normalize_location(raw) == expected


class TestStreetAddressesAndNoisyATSFormats:
    @pytest.mark.parametrize("raw,expected", [
        ("3401 Dufferin St., Toronto, ON", "Toronto, Ontario, Canada"),
        ("60 Bloor Street W, Toronto, ON", "Toronto, Ontario, Canada"),
        ("7250 Mile End, Montreal, Quebec", "Montreal, Quebec, Canada"),
        ("665 Clyde Avenue, Mountain View, CA, USA", "Mountain View, California, United States"),
        ("AAC -Flowery Branch, Remote", "Flowery Branch, Georgia, United States (Remote)"),
        ("AAH - San Diego, CA", "San Diego, California, United States"),
        ("ATASCADERO, CA, US", "Atascadero, California, United States"),
        ("0046-Chicago", "Chicago, Illinois, United States"),
        ("0138-Burlington", "Burlington, Ontario, Canada"),
        ("00007 - Diamonds Direct Mount Pleasant, SC", "Mount Pleasant, South Carolina, United States"),
        ("Austin, TX - Data Center", "Austin, Texas, United States"),
        ("Boston Office", "Boston, Massachusetts, United States"),
    ])
    def test_noisy_inputs_stripped_clean(self, raw, expected):
        assert normalize_location(raw) == expected


class TestRemoteAndHybridVariants:
    @pytest.mark.parametrize("raw,expected", [
        ("Remote - Canada", "Remote, Canada"),
        ("Canada - Remote", "Remote, Canada"),
        ("Remote (Canada)", "Remote, Canada"),
        ("Canada Remote", "Remote, Canada"),
        ("Toronto, ON (Remote)", "Toronto, Ontario, Canada (Remote)"),
        ("Toronto, Remote", "Toronto, Ontario, Canada (Remote)"),
        ("Vancouver, BC (Hybrid)", "Vancouver, British Columbia, Canada (Hybrid)"),
        ("Remote", "Remote"),
    ])
    def test_remote_and_hybrid_variants(self, raw, expected):
        assert normalize_location(raw) == expected


class TestDisambiguationAndEdgeCases:
    def test_ontario_canada_vs_ontario_california(self):
        assert normalize_location("Ontario, Canada") == "Ontario, Canada"
        assert normalize_location("Ontario, CA, US") == "Ontario, California, United States"

    def test_california_vs_canada_disambiguation(self):
        # Union City is in California
        assert normalize_location("Union City, CA") == "Union City, California, United States"
        # Toronto is in Canada
        assert normalize_location("Toronto, CA") == "Toronto, Ontario, Canada"

    def test_multi_location_semicolon(self):
        raw = "Boston, MA; Mountain View, CA; Toronto, ON"
        expected = "Boston, Massachusetts, United States; Mountain View, California, United States; Toronto, Ontario, Canada"
        assert normalize_location(raw) == expected

    def test_pure_country_names(self):
        assert normalize_location("Canada") == "Canada"
        assert normalize_location("United States") == "United States"

    def test_garbage_locations(self):
        assert normalize_location("N/A") == ""
        assert normalize_location("Unspecified") == ""
        assert normalize_location("Multiple Locations") == "Multiple Locations"
        assert normalize_location("12 Locations") == "Multiple Locations"


class TestPostingTitleIntegration:
    def test_shape_job_item_standardizes_location(self):
        row = {
            "title": "Software Engineer Intern",
            "company": "Twilio",
            "location": "Toronto, ON",
            "job_url": "https://example.com/job1",
            "site": "greenhouse",
        }
        item = shape_job_item(row, "greenhouse")
        assert item["location"] == "Toronto, Ontario, Canada"
        assert "Toronto, Ontario, Canada" in item["title"]

    def test_shape_job_item_prevents_duplicate_parenthetical(self):
        row = {
            "title": "Software Engineer Intern (Toronto, ON)",
            "company": "Twilio",
            "location": "Toronto, ON",
            "job_url": "https://example.com/job2",
            "site": "greenhouse",
        }
        item = shape_job_item(row, "greenhouse")
        # Should not produce "(Toronto, ON) (Toronto, Ontario, Canada)"
        assert "(Toronto, ON) (" not in item["title"]
        assert item["title"].endswith("(Toronto, Ontario, Canada)")

    def test_format_job_watcher_message_title_standardization(self):
        item = {
            "site_label": "Greenhouse/Twilio",
            "title": "Software Engineer Intern (Toronto, ON)",
            "location": "Toronto, ON",
            "link": "https://example.com/job3",
        }
        msg = WatcherManager.format_job_watcher_message(item)
        first_line = msg.split("\n")[0]
        assert "[Greenhouse/Twilio] Software Engineer Intern (Toronto, Ontario, Canada)" == first_line

    def test_format_job_watcher_message_workday_title(self):
        item = {
            "site_label": "Workday/General Dynamics",
            "title": "Intern Engineer (CA - ON - Toronto)",
            "location": "CA - ON - Toronto",
            "link": "https://example.com/job4",
        }
        msg = WatcherManager.format_job_watcher_message(item)
        first_line = msg.split("\n")[0]
        assert "[Workday/General Dynamics] Intern Engineer (Toronto, Ontario, Canada)" == first_line


class TestGeoLookupCoverage:
    @pytest.mark.parametrize("alias,expected", [
        ("GTA", "Toronto, Ontario, Canada"),
        ("Greater Toronto Area", "Toronto, Ontario, Canada"),
        ("Greater Vancouver", "Vancouver, British Columbia, Canada"),
        ("Greater Montreal Area", "Montreal, Quebec, Canada"),
        ("Kitchener-Waterloo", "Waterloo, Ontario, Canada"),
        ("SF Bay Area", "San Francisco, California, United States"),
        ("Bay Area", "San Francisco, California, United States"),
        ("Silicon Valley", "San Jose, California, United States"),
        ("NYC", "New York City, New York, United States"),
    ])
    def test_metro_aliases_resolved(self, alias, expected):
        assert normalize_location(alias) == expected

    @pytest.mark.parametrize("town,expected", [
        ("Kanata", "Kanata, Ontario, Canada"),
        ("Gravenhurst", "Gravenhurst, Ontario, Canada"),
        ("Wasaga Beach", "Wasaga Beach, Ontario, Canada"),
        ("Dorval", "Dorval, Quebec, Canada"),
    ])
    def test_smaller_towns_resolved_via_geo_db(self, town, expected):
        assert normalize_location(town) == expected
