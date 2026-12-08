"""The ATS rows a channel scrape reads back from the archive.

Every channel scrape loaded two whole archive days (~113k postings, ~1.6GB
parsed) to keep a handful, several scrapes at once, and the bot sat at 12GB
committed until Windows paged it out and the gateway went silent. The rows are
now filtered as they stream past; these pin that the answer did not change and
that the whole days are no longer held.
"""

from __future__ import annotations

import json
import tracemalloc
from datetime import datetime, timedelta, timezone

import pytest

from services import job_service
from services.ats_service import _matches_location
from services.jba import merge_data


@pytest.fixture
def archive(monkeypatch):
    # conftest points _DB_PATH at a temp file; the thread's cached connection
    # may still be the real one.
    monkeypatch.setattr(merge_data._local, "conn", None, raising=False)
    merge_data._DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = merge_data._get_conn()
    utc_today = datetime.now(timezone.utc).date()

    def add(day, rows):
        conn.executemany(
            "INSERT INTO jobs (date_key, dedup_key, scraped_at, data) VALUES (?, ?, ?, ?)",
            [(day.isoformat(), r["job_url"], f"{day.isoformat()}T00:00:{i % 60:02d}", json.dumps(r))
             for i, r in enumerate(rows)],
        )
        conn.commit()

    yield add, utc_today
    conn.close()


def _posting(n, day, *, site="greenhouse", title="Software Engineer", location="Toronto, ON", body=""):
    return {"job_url": f"https://x/{n}", "_source_site": site, "title": title,
            "location": location, "date_posted": day.isoformat(), "description": body}


def _load_then_filter(requested, location, hours_old, today):
    """What the scrape did before: build every day in full, then filter."""
    seen, cached = set(), []
    for delta in range(max(2, -(-int(hours_old) // 24) + 1)):
        for row in merge_data.load_daily_log((today - timedelta(days=delta)).isoformat()):
            key = row.get("job_url") or row.get("_dedup_key") or ""
            if key and key not in seen:
                seen.add(key)
                cached.append(row)
    return [r for r in cached
            if r.get("_source_site") in requested
            and _matches_location(str(r.get("location") or ""), location)
            and job_service._posting_age_ok(r, hours_old)]


def test_streaming_returns_exactly_what_loading_first_returned(archive):
    add, today = archive
    yesterday = today - timedelta(days=1)
    add(today, [
        _posting(1, today),
        _posting(2, today, site="workday"),                 # a site the channel did not ask for
        _posting(3, today, title="Registered Nurse"),       # off-field: kept, the semantic filter judges the field
        _posting(4, today, location="Vancouver, BC"),       # off-location
    ])
    add(yesterday, [
        _posting(1, yesterday),                             # same URL: the newer sighting wins
        # Scraped yesterday (UTC) but posted a few hours ago: still in a 24h window.
        {**_posting(5, yesterday),
         "date_posted": (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()},
        {**_posting(6, yesterday),                          # posted over 24h ago
         "date_posted": (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()},
        _posting(7, today - timedelta(days=3)),             # a bare date three days back
        # A bare date is the poster's whole day: "Posted Yesterday" is not
        # midnight UTC yesterday, and reading it so dropped half of workday.
        _posting(8, yesterday),
    ])

    rows, span, scanned = job_service.archived_ats_rows({"greenhouse"}, "Toronto", 24, today=today)

    assert rows == _load_then_filter({"greenhouse"}, "Toronto", 24, today)
    assert [r["job_url"] for r in rows] == ["https://x/1", "https://x/3", "https://x/5", "https://x/8"]
    assert rows[0]["date_posted"] == today.isoformat()
    assert (span, scanned) == (2, 8)


def test_the_window_starts_at_the_archives_utc_day(archive):
    """The archive files postings under the UTC date; reading the local date
    skipped the newest day every evening in North America."""
    add, utc_today = archive
    add(utc_today, [_posting(1, utc_today)])

    rows, _, _ = job_service.archived_ats_rows({"greenhouse"}, "Toronto", 24)

    assert [r["job_url"] for r in rows] == ["https://x/1"]


def test_a_scrape_no_longer_holds_the_whole_day(archive):
    add, today = archive
    body = "x" * 4000
    add(today, [_posting(n, today, site="workday", body=body) for n in range(3000)]
               + [_posting(99_999, today)])

    tracemalloc.start()
    loaded = merge_data.load_daily_log(today.isoformat())
    _, loading_peak = tracemalloc.get_traced_memory()
    del loaded
    tracemalloc.reset_peak()
    rows, _, _ = job_service.archived_ats_rows({"greenhouse"}, "Toronto", 24, today=today)
    _, streaming_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert [r["job_url"] for r in rows] == ["https://x/99999"]
    assert streaming_peak < loading_peak / 5


def test_an_abandoned_stream_leaves_the_connection_usable(archive):
    add, today = archive
    add(today, [_posting(n, today) for n in range(5)])

    stream = merge_data.iter_daily_log(today.isoformat())
    next(stream)
    stream.close()

    add(today, [_posting(10, today)])
    assert len(merge_data.load_daily_log(today.isoformat())) == 6


# ── one parse per day, shared by every channel ──────────────────────────────
# Seven channels each json-parsed the same ~120k archive rows every cycle. On
# 2026-11-12, with the ATS fleet busy, all seven sat 27 minutes on it. The
# slim day index parses a row once per process; these count the parses.

@pytest.fixture
def parses(monkeypatch):
    from services.jba import day_index

    counted: list[int] = []
    real = day_index._entry

    def _counting(row_id, blob):
        counted.append(row_id)
        return real(row_id, blob)

    monkeypatch.setattr(day_index, "_entry", _counting)
    return counted


def test_a_second_channel_parses_nothing_again(archive, parses):
    add, today = archive
    add(today, [_posting(n, today, location=loc) for n, loc in
                enumerate(["Toronto, ON", "Ottawa, ON", "Vancouver, BC", "Calgary, AB"])])

    toronto, _, _ = job_service.archived_ats_rows({"greenhouse"}, "Toronto", 24, today=today)
    first = len(parses)
    vancouver, _, _ = job_service.archived_ats_rows({"greenhouse"}, "Vancouver", 24, today=today)

    assert first == 4
    assert len(parses) == first, "the second channel re-parsed the day"
    assert [r["job_url"] for r in toronto] == ["https://x/0"]
    assert [r["job_url"] for r in vancouver] == ["https://x/2"]
    # Each channel still gets full rows, not index stubs.
    assert vancouver[0]["title"] == "Software Engineer"


def test_rows_logged_after_the_index_was_built_are_found_and_only_they_are_parsed(archive, parses):
    add, today = archive
    add(today, [_posting(1, today)])
    job_service.archived_ats_rows({"greenhouse"}, "Toronto", 24, today=today)

    add(today, [_posting(2, today), _posting(3, today, location="Vancouver, BC")])
    rows, _, scanned = job_service.archived_ats_rows({"greenhouse"}, "Toronto", 24, today=today)

    assert [r["job_url"] for r in rows] == ["https://x/1", "https://x/2"]
    assert scanned == 3
    assert len(parses) == 3, f"expected each row parsed once, saw ids {parses}"


def test_a_day_archived_away_after_indexing_is_not_served_from_stale_ids(archive):
    from services.jba import day_index

    add, today = archive
    add(today, [_posting(1, today)])
    assert day_index.day_entries(today.isoformat(), today) is not None

    # What the weekly rollover does once the day is in a zip.
    conn = merge_data._get_conn()
    conn.execute("DELETE FROM jobs WHERE date_key = ?", (today.isoformat(),))
    conn.commit()

    assert day_index.day_entries(today.isoformat(), today) is None


def test_channels_scanning_at_once_share_one_parse(archive, parses):
    import threading

    add, today = archive
    add(today, [_posting(n, today) for n in range(200)])
    start = threading.Barrier(5)
    results: list[int] = []

    def _channel():
        start.wait()
        try:
            rows, _, _ = job_service.archived_ats_rows({"greenhouse"}, "Toronto", 24, today=today)
            results.append(len(rows))
        finally:
            # merge_data keeps one connection per thread; this thread is done.
            conn = getattr(merge_data._local, "conn", None)
            if conn is not None:
                conn.close()
                merge_data._local.conn = None

    threads = [threading.Thread(target=_channel) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    assert results == [200] * 5
    assert sorted(parses) == sorted(set(parses)) and len(parses) == 200


# 01:00 UTC on the 13th is still the evening of the 12th across North America.
_NOW = datetime(2026, 10, 13, 1, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("posted, kept", [
    ("2026-10-13", True),               # today, even an hour into the UTC day
    ("2026-10-12", True),               # "Posted Yesterday" at 9pm in Toronto
    ("2026-10-11", True),               # a UTC-12 day the 11th ends 2026-10-12T12:00Z
    ("2026-10-10", False),
    ("2026-10-15", False),              # no timezone has reached the 15th yet
    ("2026-10-11 00:00:00", True),      # applicantpro's naive midnight is a bare date
    ("2026-10-10 00:00:00", False),
])
def test_a_bare_date_counts_as_the_posters_whole_day(posted, kept):
    assert job_service._posting_age_ok({"date_posted": posted}, 24, now=_NOW) is kept


@pytest.mark.parametrize("posted, kept", [
    ("2026-10-12T02:00:00+00:00", True),
    ("2026-10-12T00:59:00Z", False),    # a real timestamp keeps the exact hour
    ("2026-10-12T00:00:00Z", False),    # midnight with a zone is a timestamp, not a date
    ("2026-10-13T02:00:00+00:00", False),
])
def test_a_timestamp_keeps_the_exact_window(posted, kept):
    assert job_service._posting_age_ok({"date_posted": posted}, 24, now=_NOW) is kept
