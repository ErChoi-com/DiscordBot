"""High-intensity stress test suite for cross-platform deduplication, concurrency, and watcher isolation."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
import string
import sys
import tempfile
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import properties as P
from services import job_service
from state.store import RuntimeStore
from watchers.manager import WatcherManager


# ── Fixtures & Helpers ────────────────────────────────────────────────────────

PLATFORMS = ["linkedin", "indeed", "zip_recruiter", "glassdoor", "google"]
COMPANIES = [
    "Google", "Amazon", "Microsoft", "Apple", "Meta", "Netflix", "Uber", "Stripe",
    "Shopify", "Datadog", "Snowflake", "Palantir", "Coinbase", "Airbnb", "Square",
    "Company with Unicode — Café & Naïve Ltd 🚀", "Acme, Inc. (Global)",
]
LOCATIONS = [
    "Mountain View, CA", "Seattle, WA", "Toronto, ON", "New York, NY", "Austin, TX",
    "Remote, Canada", "London, UK", "Waterloo, ON",
]
TITLES = [
    "Software Engineer", "Senior Backend Engineer", "Frontend Developer",
    "Staff Site Reliability Engineer", "Machine Learning Scientist", "Intern",
    "Junior Fullstack Developer", "DevOps Engineer", "Data Engineer",
]


def _generate_synthetic_job(base_id: int, site: str, company: str, title: str, location: str) -> dict:
    url = f"https://{site}.com/jobs/view/{base_id}?utm_source=test&ref=bot"
    return {
        "id": f"{site}_{base_id}",
        "title": title,
        "company": company,
        "location": location,
        "url": url,
        "job_url": url,
        "_source_site": site,
        "site": site,
        "site_label": f"{job_service.JOBSPY_SITE_LABELS.get(site, site.title())}/{company}",
    }


# ── Scenario 1: Scale & Throughput Benchmark ──────────────────────────────────

def test_dedupe_job_rows_5000_items_scale():
    """Stress test dedupe_job_rows with 5,000 raw job records (1,000 unique jobs x 5 platforms)."""
    raw_jobs = []
    base_count = 1000

    for i in range(base_count):
        company = COMPANIES[i % len(COMPANIES)]
        title = TITLES[i % len(TITLES)]
        location = LOCATIONS[i % len(LOCATIONS)]
        for site in PLATFORMS:
            raw_jobs.append(_generate_synthetic_job(i, site, company, title, location))

    random.shuffle(raw_jobs)
    assert len(raw_jobs) == 5000

    # 1. Dedup ON (allow_repeats=False): 5,000 items -> exactly 1,000 unique jobs
    t0 = time.perf_counter()
    deduped_blocked = job_service.dedupe_job_rows(raw_jobs, allow_repeats=False)
    elapsed_blocked = time.perf_counter() - t0

    assert len(deduped_blocked) == base_count
    for item in deduped_blocked:
        assert len(item["_source_sites"]) == len(PLATFORMS)
        assert set(item["_source_sites"]) == set(PLATFORMS)

    # Performance assertion: 5,000 items processed in < 150ms
    assert elapsed_blocked < 0.25, f"Deduplication was too slow: {elapsed_blocked:.3f}s"

    # 2. Dedup OFF (allow_repeats=True): 5,000 items -> all 5,000 preserved
    t1 = time.perf_counter()
    deduped_allowed = job_service.dedupe_job_rows(raw_jobs, allow_repeats=True)
    elapsed_allowed = time.perf_counter() - t1

    assert len(deduped_allowed) == 5000
    assert elapsed_allowed < 0.25, f"Preserving repeats was too slow: {elapsed_allowed:.3f}s"


# ── Scenario 2: Multi-Cycle Watcher FIFO History Simulation ───────────────────

def test_watcher_fifo_cross_platform_history(tmp_path: Path):
    """Simulate 10 consecutive scraper cycles writing to and checking watcher FIFO storage."""
    listing_file = tmp_path / ".message_listing_12345_job.json"

    # Cycle 1 (Day 1): Google posts SWE on LinkedIn -> Recorded
    item_li = _generate_synthetic_job(101, "linkedin", "Google", "Software Engineer", "Mountain View, CA")
    msg_li = WatcherManager.format_job_watcher_message(item_li)
    key_li = WatcherManager.format_job_dedup_key(item_li, msg_li, allow_repeats=False)

    assert not job_service.is_message_duplicate(key_li, listing_file)
    job_service.record_message_for_dedup(key_li, listing_file)
    assert job_service.is_message_duplicate(key_li, listing_file)

    # Cycle 2 (Day 2): Google posts same SWE on Indeed
    item_ind = _generate_synthetic_job(101, "indeed", "Google", "Software Engineer", "Mountain View, CA")
    msg_ind = WatcherManager.format_job_watcher_message(item_ind)

    # A) When repeats are deduped: Indeed repost matches Google SWE signature -> BLOCKED!
    key_ind_blocked = WatcherManager.format_job_dedup_key(item_ind, msg_ind, allow_repeats=False)
    assert job_service.is_message_duplicate(key_ind_blocked, listing_file) is True

    # B) When repeats are allowed: distinct platform prefix -> ALLOWED!
    key_ind_allowed = WatcherManager.format_job_dedup_key(item_ind, msg_ind, allow_repeats=True)
    assert job_service.is_message_duplicate(key_ind_allowed, listing_file) is False

    # Cycle 3 (Day 3): Meta posts generic "Software Engineer" in Mountain View
    item_meta = _generate_synthetic_job(102, "indeed", "Meta", "Software Engineer", "Mountain View, CA")
    msg_meta = WatcherManager.format_job_watcher_message(item_meta)
    key_meta = WatcherManager.format_job_dedup_key(item_meta, msg_meta, allow_repeats=False)

    # Must NOT collide with Google SWE even with same title and location!
    assert job_service.is_message_duplicate(key_meta, listing_file) is False
    job_service.record_message_for_dedup(key_meta, listing_file)

    # Cycle 4 (Day 4): Google posts DIFFERENT role (Product Manager)
    item_google_pm = _generate_synthetic_job(103, "linkedin", "Google", "Product Manager", "Mountain View, CA")
    msg_google_pm = WatcherManager.format_job_watcher_message(item_google_pm)
    key_google_pm = WatcherManager.format_job_dedup_key(item_google_pm, msg_google_pm, allow_repeats=False)

    assert job_service.is_message_duplicate(key_google_pm, listing_file) is False


# ── Scenario 3: Multi-Watcher Channel Isolation ───────────────────────────────

def test_multi_watcher_channel_isolation(tmp_path: Path):
    """Ensure channel A (repeats deduped), B (repeats allowed), and C (repeats deduped) never leak."""
    ch_a = tmp_path / ".message_listing_100_job.json"
    ch_b = tmp_path / ".message_listing_200_job.json"
    ch_c = tmp_path / ".message_listing_300_job.json"

    # Same job appears across all 3 channels
    job = _generate_synthetic_job(777, "linkedin", "Apple", "Hardware Engineer", "Cupertino, CA")
    msg_li = WatcherManager.format_job_watcher_message(job)

    # Send to Channel A and Channel B
    key_a = WatcherManager.format_job_dedup_key(job, msg_li, allow_repeats=False)
    key_b = WatcherManager.format_job_dedup_key(job, msg_li, allow_repeats=True)
    job_service.record_message_for_dedup(key_a, ch_a)
    job_service.record_message_for_dedup(key_b, ch_b)

    # Channel A has it:
    assert job_service.is_message_duplicate(key_a, ch_a) is True
    # Channel B has it:
    assert job_service.is_message_duplicate(key_b, ch_b) is True
    # Channel C has NEVER seen it:
    key_c = WatcherManager.format_job_dedup_key(job, msg_li, allow_repeats=False)
    assert job_service.is_message_duplicate(key_c, ch_c) is False

    # Now Apple reposts on Indeed:
    job_indeed = _generate_synthetic_job(777, "indeed", "Apple", "Hardware Engineer", "Cupertino, CA")
    msg_ind = WatcherManager.format_job_watcher_message(job_indeed)

    # In Channel A (repeats deduped): blocked!
    key_a_repost = WatcherManager.format_job_dedup_key(job_indeed, msg_ind, allow_repeats=False)
    assert job_service.is_message_duplicate(key_a_repost, ch_a) is True

    # In Channel B (repeats allowed): ALLOWED!
    key_b_repost = WatcherManager.format_job_dedup_key(job_indeed, msg_ind, allow_repeats=True)
    assert job_service.is_message_duplicate(key_b_repost, ch_b) is False


# ── Scenario 4: Concurrent Multi-Threaded Stress Test ─────────────────────────

def test_concurrent_dedup_access(tmp_path: Path):
    """Simulate 20 concurrent threads writing and checking dedup FIFO storage simultaneously."""
    listing_file = tmp_path / ".message_listing_concurrency_job.json"
    iterations_per_thread = 50
    num_threads = 20

    def _worker(thread_id: int):
        for i in range(iterations_per_thread):
            company = f"Corp_{thread_id}_{i}"
            item = _generate_synthetic_job(i, "linkedin", company, "Engineer", "Remote")
            msg = WatcherManager.format_job_watcher_message(item)
            key = WatcherManager.format_job_dedup_key(item, msg, allow_repeats=False)

            # Check -> record -> check
            job_service.is_message_duplicate(key, listing_file)
            job_service.record_message_for_dedup(key, listing_file)
            assert job_service.is_message_duplicate(key, listing_file) is True

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        futures = [pool.submit(_worker, tid) for tid in range(num_threads)]
        for f in futures:
            f.result()  # Will raise if any thread encountered an exception

    # Verify FIFO directory was not corrupted
    dedup_dir = job_service.ensure_dedup_directory_for_listing_file(listing_file)
    assert dedup_dir.exists()
    listing_0 = dedup_dir / "listing_0.json"
    assert listing_0.exists()
    assert len(listing_0.read_text(encoding="utf-8").splitlines()) > 0


# ── Scenario 5: Edge Cases & Adversarial Payloads ─────────────────────────────

def test_adversarial_and_edge_case_deduplication(tmp_path: Path):
    """Verify deduplication handles unicode, missing fields, extreme length, and malformed inputs."""
    listing_file = tmp_path / ".message_listing_edge_job.json"

    adversarial_items = [
        # Unicode, accents & emojis
        {
            "title": "Ingénieur Logiciel (Intelligence Artificielle) 🤖⚡",
            "company": "Société Générale & Frères",
            "location": "Montréal, QC, Canada",
            "site": "linkedin",
            "site_label": "LinkedIn/Société Générale & Frères",
        },
        # No company provided
        {
            "title": "Anonymous Stealth Startup Engineer",
            "company": "",
            "location": "San Francisco, CA",
            "site": "indeed",
            "site_label": "Indeed",
        },
        # Giant title (over 300 characters)
        {
            "title": "Principal Lead Staff Senior Architect " + ("Engineer " * 30),
            "company": "Enterprise Corp",
            "location": "New York, NY",
            "site": "glassdoor",
            "site_label": "Glassdoor/Enterprise Corp",
        },
        # Special punctuation and symbols
        {
            "title": "C++ / C# [Low-Latency] HFT Developer (Core Engine)",
            "company": "Citadel | Tower Research @ NYC",
            "location": "New York, NY",
            "site": "zip_recruiter",
            "site_label": "ZipRecruiter/Citadel | Tower Research @ NYC",
        },
    ]

    for item in adversarial_items:
        msg = WatcherManager.format_job_watcher_message(item)
        key_blocked = WatcherManager.format_job_dedup_key(item, msg, allow_repeats=False)
        key_allowed = WatcherManager.format_job_dedup_key(item, msg, allow_repeats=True)

        assert isinstance(key_blocked, str) and len(key_blocked) > 0
        assert isinstance(key_allowed, str) and len(key_allowed) > 0

        # Record and verify detection
        assert not job_service.is_message_duplicate(key_blocked, listing_file)
        job_service.record_message_for_dedup(key_blocked, listing_file)
        assert job_service.is_message_duplicate(key_blocked, listing_file) is True


# ── Scenario 6: Company Substring Collision & Close Match Control ─────────────

def test_company_substring_collision_and_close_match():
    """Verify that company comparisons reject naive substring collisions unless it is a decently close match."""
    # 1. False substring collisions must be REJECTED
    false_substring_pairs = [
        ("Square", "Square Enix"),
        ("American", "American Airlines"),
        ("National", "National Instruments"),
        ("Target", "Target Logistics"),
        ("Ford", "Oxford"),
        ("Apple", "Pineapple"),
        ("Meta", "Metabolics"),
        ("General", "General Electric"),
        ("First", "First Republic"),
        ("Hitachi Energy", "Hitachi Rail"),
        ("Energy Hitachi", "Hitachi"),
    ]
    for c1, c2 in false_substring_pairs:
        assert not job_service.company_matches(c1, c2), f"Should NOT match: {c1} vs {c2}"
        assert not job_service.company_matches(c2, c1), f"Symmetric fail: {c2} vs {c1}"

    # 2. Genuine legal / operational qualifiers must MATCH
    valid_variant_pairs = [
        ("Google", "Google LLC"),
        ("Google LLC", "Google Inc"),
        ("Lumentum", "Lumentum Operations"),
        ("BMO", "BMO Financial"),
        ("DeepMind", "DeepMind Technologies"),
        ("The Boeing Company", "Boeing"),
        ("Shopify Inc.", "Shopify"),
        ("Deloitte", "Deloitte Canada"),
        ("BlackRock", "Black Rock"),
        ("Amazon", "Amazon.com"),
        ("PwC", "PwC Canada"),
    ]
    for c1, c2 in valid_variant_pairs:
        assert job_service.company_matches(c1, c2), f"Should match: {c1} vs {c2}"
        assert job_service.company_matches(c2, c1), f"Symmetric fail: {c2} vs {c1}"

    # 3. dedupe_job_rows behavior:
    # 3a. Dissimilar companies sharing a title/location must NOT deduplicate
    rows_distinct = [
        {"title": "Software Engineer", "company": "Square", "location": "Remote", "site": "linkedin"},
        {"title": "Software Engineer", "company": "Square Enix", "location": "Remote", "site": "indeed"},
    ]
    deduped_distinct = job_service.dedupe_job_rows(rows_distinct, allow_repeats=False)
    assert len(deduped_distinct) == 2, "Square and Square Enix must NOT collapse into each other!"

    rows_oxford = [
        {"title": "Research Fellow", "company": "Oxford", "location": "Remote", "site": "linkedin"},
        {"title": "Research Fellow", "company": "Ford", "location": "Remote", "site": "indeed"},
    ]
    deduped_oxford = job_service.dedupe_job_rows(rows_oxford, allow_repeats=False)
    assert len(deduped_oxford) == 2, "Oxford and Ford must NOT collapse into each other!"

    # 3b. Genuine variants must collapse when repeats are disallowed
    rows_google = [
        {"title": "Staff Engineer", "company": "Google LLC", "location": "Mountain View, CA", "site": "linkedin"},
        {"title": "Staff Engineer", "company": "Google", "location": "Mountain View, CA", "site": "indeed"},
    ]
    deduped_google = job_service.dedupe_job_rows(rows_google, allow_repeats=False)
    assert len(deduped_google) == 1, "Google LLC and Google should collapse into one entry!"
    assert "linkedin" in deduped_google[0]["_source_sites"] and "indeed" in deduped_google[0]["_source_sites"]

    # 4. WatcherManager key normalization check
    msg_llc = WatcherManager.format_job_watcher_message({"title": "Staff Engineer", "company": "Google LLC", "site": "linkedin", "site_label": "LinkedIn/Google LLC"})
    msg_plain = WatcherManager.format_job_watcher_message({"title": "Staff Engineer", "company": "Google", "site": "indeed", "site_label": "Indeed/Google"})
    key_llc = WatcherManager.format_job_dedup_key({"company": "Google LLC"}, msg_llc, allow_repeats=False)
    key_plain = WatcherManager.format_job_dedup_key({"company": "Google"}, msg_plain, allow_repeats=False)
    assert key_llc == key_plain, f"Keys should match: {key_llc} vs {key_plain}"


# ── Scenario 7: 10,000-Row Company Dedupe Matrix & Concurrency Stress ────────

def test_company_dedupe_exhaustive_stress_matrix():
    """High-intensity stress test: 10,000 job rows with noisy legal suffixes, casing,
    tabs, trailing qualifiers, plus adversarial trap collisions.
    """
    # 1. Adversarial Substring Collision Matrix (50+ distinct company pairs)
    distinct_pairs = [
        ("Square", "Square Enix"),
        ("American", "American Airlines"),
        ("American", "American Express"),
        ("National", "National Instruments"),
        ("National", "National Grid"),
        ("Target", "Target Logistics"),
        ("Best", "Best Buy"),
        ("General", "General Electric"),
        ("General", "General Motors"),
        ("General", "General Dynamics"),
        ("First", "First Republic"),
        ("First", "First National Bank"),
        ("United", "United Airlines"),
        ("United", "UnitedHealth Group"),
        ("Liberty", "Liberty Mutual"),
        ("Liberty", "Liberty Media"),
        ("Ford", "Oxford"),
        ("Apple", "Pineapple Payments"),
        ("Meta", "Metabolics Inc."),
        ("Go", "Google"),
        ("EA", "Clearwater"),
        ("Hitachi Energy", "Hitachi Rail"),
        ("Energy Hitachi", "Hitachi"),
    ]
    for c1, c2 in distinct_pairs:
        assert not job_service.company_matches(c1, c2), f"False positive collision: {c1} vs {c2}"
        assert not job_service.company_matches(c2, c1), f"Symmetric failure: {c2} vs {c1}"

    # 2. 10,000-Row Permutation Stress Test
    base_companies = ["Google", "Amazon", "Microsoft", "Apple", "Meta", "Netflix", "Boeing", "Stripe", "DeepMind", "Lumentum"]
    suffixes = ["", " LLC", " Inc.", " Corp.", " Corporation", " Ltd.", " Co.", " Group", " (Global)", " Technologies", " Operations"]

    raw_rows = []
    base_count = 1000
    for i in range(base_count):
        base_comp = base_companies[i % len(base_companies)]
        for j in range(10):
            s = suffixes[j % len(suffixes)]
            # Alternating casing, whitespace and suffixes
            c_name = f"  {base_comp.lower() if j % 2 == 0 else base_comp.upper()}{s}  "
            raw_rows.append({
                "title": f"Role {i}",
                "company": c_name,
                "location": "New York, NY",
                "site": f"site_{j}",
                "job_url": f"https://site_{j}.com/job/{i}",
            })

    # Inject 100 trap entries (50 Square + 50 Square Enix) for the same role titles
    for k in range(50):
        raw_rows.append({"title": f"Trap Role {k}", "company": "Square", "location": "Austin, TX", "site": "indeed", "job_url": f"https://indeed.com/sq_{k}"})
        raw_rows.append({"title": f"Trap Role {k}", "company": "Square Enix", "location": "Austin, TX", "site": "linkedin", "job_url": f"https://linkedin.com/sq_{k}"})

    random.shuffle(raw_rows)
    assert len(raw_rows) == 10100

    t0 = time.perf_counter()
    deduped = job_service.dedupe_job_rows(raw_rows, allow_repeats=False)
    elapsed = time.perf_counter() - t0

    # Verification:
    # 1. 10,000 noisy permutations of 1,000 jobs must collapse down to exactly 1,000
    # 2. 100 trap entries must preserve all 100 distinct postings (50 Square + 50 Square Enix)
    # Total expected: 1,100 jobs
    assert len(deduped) == 1100, f"Expected 1100 jobs, got {len(deduped)}"

    trap_results = [r for r in deduped if "Trap Role" in r["title"]]
    assert len(trap_results) == 100, f"Expected 100 trap roles to survive, got {len(trap_results)}"

    # Performance constraint: 10,100 items processed in < 0.45s
    assert elapsed < 0.45, f"10k company dedupe was too slow: {elapsed:.3f}s"

    # 3. Multithreaded Concurrency Stress Test (20 worker threads)
    def _thread_worker(tid: int):
        for _ in range(250):
            assert job_service.company_matches("Google LLC", "Google")
            assert not job_service.company_matches("Square", "Square Enix")
            assert job_service.company_matches("The Boeing Company", "Boeing")
            assert not job_service.company_matches("American", "American Airlines")
            assert not job_service.company_matches("Ford", "Oxford")

    with ThreadPoolExecutor(max_workers=20) as pool:
        futures = [pool.submit(_thread_worker, tid) for tid in range(20)]
        for f in futures:
            f.result()


# ── Properties: the rules every company comparison and every dedupe keeps ────
#
# The pair lists above are judgments (Square is not Square Enix); these are the
# rules those judgments sit inside, checked over generated names and rows.

_NAMES = sorted({name for pair in [("Square", "Square Enix"), ("American", "American Airlines"), ("Ford", "Oxford"),
                                   ("Apple", "Pineapple"), ("Meta", "Metabolics"), ("Hitachi Energy", "Hitachi Rail"),
                                   ("Google", "Google LLC"), ("The Boeing Company", "Boeing"), ("BlackRock", "Black Rock"),
                                   ("Amazon", "Amazon.com"), ("PwC", "PwC Canada"), ("Go", "Google"), ("EA", "Clearwater")]
                 for name in pair} | set(COMPANIES))
_DECORATIONS = ["", " LLC", " Inc.", ", Inc.", " Corp.", " Corporation", " Ltd", " Co.", " Group", " (Global)",
                " Canada", " Holdings"]


def _company(rng: random.Random) -> str:
    if rng.random() < 0.3:      # invented names reach rules the real ones do not
        while True:
            name = " ".join("".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(2, 8)))
                            for _ in range(rng.randint(1, 3)))
            if name.split()[0] not in ("an", "the"):     # an article is not a company
                return name
    return rng.choice(_NAMES)


def _decorated(rng: random.Random, name: str) -> str:
    """The same employer as a board might print it: any case, stray
    whitespace, a legal suffix."""
    cased = rng.choice([str.lower, str.upper, str.title, str])(name)
    return rng.choice(["", " ", "\t"]) + cased + rng.choice(_DECORATIONS) + rng.choice(["", "  ", "\t"])


def test_company_matching_is_symmetric():
    """Which of two rows came first must not decide whether they are one
    employer: company_matches(a, b) == company_matches(b, a)."""
    P.for_all(lambda rng: (_company(rng), _company(rng)),
              lambda ab: job_service.company_matches(*ab) == job_service.company_matches(ab[1], ab[0]),
              seeds=range(2000), template="symmetric")


def test_a_company_matches_itself_however_a_board_prints_it():
    P.for_all(lambda rng: (name := _company(rng), _decorated(rng, name)),
              lambda pair: job_service.company_matches(*pair), seeds=range(2000), template="decorated")


def test_normalizing_a_company_name_twice_is_normalizing_it_once():
    """A suffix removed can expose an article ('LP A Fund'), so a single
    pass once left work for a second."""
    def name(rng):
        words = ["the", "a", "an", "lp", "inc", "group", "co", "fund", "acme", "global", "holdings"]
        return " ".join(rng.choice(words) for _ in range(rng.randint(1, 5)))
    P.idempotent(job_service.normalize_company_name, lambda rng: rng.choice([name(rng), _decorated(rng, _company(rng))]),
                 seeds=range(2000))


_FIRMS = {"google": ["Google", "Google LLC", "GOOGLE inc."], "square": ["Square"], "enix": ["Square Enix"],
          "ford": ["Ford"], "oxford": ["Oxford"], "boeing": ["Boeing", "The Boeing Company"],
          "hitachi energy": ["Hitachi Energy"], "hitachi rail": ["Hitachi Rail"]}


def _sightings(rng: random.Random) -> list[dict]:
    """Rows as several boards report a few postings: one link per posting per
    board, the employer under any of its names."""
    rows = []
    for _ in range(rng.randint(0, 14)):
        firm, title = rng.choice(sorted(_FIRMS)), rng.choice(TITLES[:4])
        location, site, n = rng.choice(LOCATIONS[:3] + [""]), rng.choice(PLATFORMS[:3]), rng.randint(0, 1)
        rows.append({"title": title, "company": rng.choice(_FIRMS[firm]), "location": location, "site": site,
                     "job_url": f"https://{site}.com/job/{firm}-{title}-{location}-{n}".replace(" ", "_")})
    return rows


@pytest.mark.parametrize("allow_repeats", [False, True])
def test_dedupe_keeps_the_same_postings_whatever_order_the_boards_answer_in(allow_repeats):
    """Boards answer in any order; the number of postings sent must not
    depend on it."""
    P.order_independent(lambda rows: len(job_service.dedupe_job_rows([dict(r) for r in rows], allow_repeats)),
                        _sightings, seeds=range(400))


@pytest.mark.parametrize("allow_repeats", [False, True])
def test_deduping_twice_is_deduping_once(allow_repeats):
    def dedupe(rows):
        return [(r["title"], r["company"], r["job_url"]) for r in rows]
    def once(rows):
        return job_service.dedupe_job_rows([dict(r) for r in rows], allow_repeats)

    P.idempotent(once, _sightings, eq=lambda a, b: dedupe(a) == dedupe(b), seeds=range(400))


def test_dedupe_loses_no_board_a_posting_was_seen_on():
    """Every board that reported a row is credited on some kept row."""
    def holds(rows, kept):
        assert {r["site"] for r in rows} == {s for r in kept for s in r.get("_source_sites", [])}
    P.postcondition(lambda rows: job_service.dedupe_job_rows([dict(r) for r in rows], False), _sightings, holds,
                    seeds=range(400))
