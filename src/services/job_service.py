from __future__ import annotations

import difflib
import json
from array import array
import math
import os
import re
import shutil
import subprocess
import sys
import hashlib
import threading
import time
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, cast
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from bs4 import BeautifulSoup

from services import capacity, jobspy_vendor, platform_support, ziprecruiter_page
from services.net_util import parse_proxy_pool, pick_proxy, retry_backoff_delay

if TYPE_CHECKING:
    from curl_cffi.requests import BrowserTypeLiteral, ProxySpec

DEFAULT_JOBSPY_EXE = Path(sys.executable)
# The job boards come from vendor/JobSpy, a clone of upstream python-jobspy that
# scripts/sync_jobspy.py fast-forwards on every launch (services/jobspy_vendor.py says
# where it lives). It runs only in the JobSpy interpreter, never in the bot's own.
JOBSPY_REPO_DIR = jobspy_vendor.REPO_DIR
JOBSPY_MISSING = jobspy_vendor.MISSING
jobspy_import_prelude = jobspy_vendor.import_prelude


FALLBACK_JOBSPY_SITES = [
    "bayt",
    "bdjobs",
    "glassdoor",
    "google",
    "indeed",
    "linkedin",
    "naukri",
    "zip_recruiter",
]
CUSTOM_SCRAPER_SITES = {"zip_recruiter", "greenhouse", "lever", "ashby", "workday", "icims", "bamboohr"}


def custom_scraper_sites() -> set[str]:
    """Every site this module scrapes itself instead of handing to JobSpy.

    CUSTOM_SCRAPER_SITES is a hand-written literal and it fell behind: it named
    six ATS platforms long after ats_service had grown to eighteen. The twelve
    it omitted were then dropped by normalize_requested_sites, so a channel that
    asked for "all" received FEWER sources than one that named none at all --
    Oracle, Paylocity, SmartRecruiters, Teamtailor, Recruitee, Workable and the
    rest were unreachable however a channel was configured. Worse, had they
    survived that filter they would have been routed to JobSpy, which has no
    scraper for them.

    Derived from ATS_PLATFORMS rather than restated, so adding a platform
    cannot silently make it unreachable again. Imported locally to match the
    rest of this module, which never imports ats_service at module scope.
    """
    from services.ats_service import ATS_PLATFORMS

    return set(CUSTOM_SCRAPER_SITES) | set(ATS_PLATFORMS)

# Boards that list a single country or region. Asking one of them for a
# location it does not serve costs a subprocess and its 90s timeout per keyword
# variant and has never returned a row; measured in the archive, naukri, bdjobs
# and bayt account for 0 of 4,046 rows and 10 of 29 timeouts in one run.
# Sites absent from this map are treated as global. Only consulted when a
# channel asked for "all" -- a site someone named explicitly is always asked.
JOBSPY_SITE_COUNTRIES: dict[str, frozenset[str]] = {
    "naukri": frozenset({"IN"}),
    "bdjobs": frozenset({"BD"}),
    "bayt": frozenset({"AE", "SA", "QA", "KW", "BH", "OM", "JO", "LB", "EG", "IQ", "MA", "TN", "DZ", "PK"}),
}


def sites_serving(sites: list[str], country: str | None) -> list[str]:
    """`sites` minus the single-region boards that do not list `country`.

    Order kept. A None/empty country (undecidable location) keeps every site
    -- no evidence is not evidence of absence.
    """
    if not country:
        return list(sites)
    return [
        site for site in sites
        if site not in JOBSPY_SITE_COUNTRIES or country in JOBSPY_SITE_COUNTRIES[site]
    ]


JOBSPY_SITE_LABELS = {
    "all": "All supported sites",
    "bayt": "Bayt",
    "bdjobs": "BDJobs",
    "glassdoor": "Glassdoor",
    "google": "Google Jobs",
    "indeed": "Indeed",
    "linkedin": "LinkedIn",
    "naukri": "Naukri",
    "zip_recruiter": "ZipRecruiter",
    "greenhouse": "Greenhouse",
    "lever": "Lever",
    "ashby": "Ashby",
    "workday": "Workday",
    "icims": "iCIMS",
    # The rest of the ATS fleet. Without an entry a key falls through to
    # .title(), and "[Smartrecruiters/...]" or "[Bamboohr/...]" sat next to
    # "[LinkedIn/...]" in the same channel.
    "bamboohr": "BambooHR",
    "workable": "Workable",
    "breezy": "Breezy HR",
    "smartrecruiters": "SmartRecruiters",
    "recruitee": "Recruitee",
    "teamtailor": "Teamtailor",
    "rippling": "Rippling",
    "jazzhr": "JazzHR",
    "jobvite": "Jobvite",
    "applicantpro": "ApplicantPro",
    "paylocity": "Paylocity",
    "oracle": "Oracle",
    "personio": "Personio",
    "ukg": "UKG",
    "adp": "ADP",
    "eightfold": "Eightfold",
    "amazon": "Amazon Jobs",
    "gem": "Gem",
    "manatal": "Manatal",
    "pinpoint": "Pinpoint",
    "taleo": "Taleo",
    "avature": "Avature",
}
DISTANCE_UNSUPPORTED_SITES = {"bayt"}
JOB_BOARD_HOST_PATTERNS = {
    "bayt": ("bayt.",),
    "bdjobs": ("bdjobs.",),
    "glassdoor": ("glassdoor.",),
    "indeed": ("indeed.",),
    "linkedin": ("linkedin.",),
    "naukri": ("naukri.",),
    "zip_recruiter": ("ziprecruiter.",),
    "greenhouse": ("greenhouse.io", "boards.greenhouse.io"),
    "lever": ("lever.co", "jobs.lever.co"),
    "ashby": ("ashbyhq.com", "jobs.ashbyhq.com"),
    "workday": ("myworkdayjobs.com",),
    "icims": ("icims.com",),
}
TRACKING_QUERY_PREFIXES = ("utm_",)
TRACKING_QUERY_KEYS = {
    "fbclid",
    "gclid",
    "gh_src",
    "mc_cid",
    "mc_eid",
    "ref",
    "refid",
    "trk",
    "trkinfo",
}
SPACE_PATTERN = re.compile(r"\s+")
NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9]+")
# ── Semantic plugin (overridden at startup from settings.toml via configure_job_service) ──
SEMANTIC_PLUGIN_ENABLED: bool = True
SEMANTIC_PLUGIN_MODEL_NAME: str = "nomic-ai/nomic-embed-text-v1.5"
SEMANTIC_PLUGIN_THRESHOLD: float = 0.55
SEMANTIC_MATCH_TARGET: str = "description"
SEMANTIC_DESCRIPTION_CHAR_LIMIT: int = 2200
#: Item key holding a description already reduced to its duty and requirement
#: pieces (board_descriptions.attach_content sets it); the gate judges it
#: instead of the description. The gate cuts neither.
SEMANTIC_CONTENT_KEY = "semantic_content"
#: Item key holding a kept posting's vector, normalize(title + content), set
#: by semantic_filter_items; the watcher records it with the sent post and
#: removes it before the item is archived.
SEMANTIC_VECTOR_KEY = "_semantic_vector"
# Process-default Matryoshka width for engine callers that name none
# (settings: semantic.dimension / SEMANTIC_DIMENSION).
SEMANTIC_DEFAULT_DIMENSION: int = 384
# The watcher filter's width. Fixed rather than configurable because the
# per-channel thresholds are calibrated at it: the same pair of texts scores
# differently at 384 than at 768, so changing this silently moves every
# channel's bar. Width costs nothing at encode time -- the encoder always
# runs at 768 and a Matryoshka slice only shortens the dot product.
SEMANTIC_WATCHER_DIM: int = 768
# Texts per model call. Thirty candidates is a typical channel; the cap only
# matters for the odd channel that asks for hundreds.
SEMANTIC_ENCODE_BATCH: int = 32
# How many CPU threads inference may use. torch defaults to every core and
# the HF tokenizers to a pool of the same size, so one channel's filter
# claimed all twelve and two channels' filters fought each other for them
# alongside five hundred scrape threads: measured at 2,800s per channel for
# about thirty short texts. With the bound, nomic takes ~0.3s per 2,200-char
# description on this box -- ten to twenty-five seconds for a channel's
# cycle, all of it off the event loop.
SEMANTIC_INFERENCE_THREADS_MAX: int = 4
# One inference at a time. The model already parallelises inside a call;
# two channels calling it at once only thrash the same cores.
_SEMANTIC_INFERENCE_LOCK = threading.Lock()


def semantic_inference_threads() -> int:
    """Threads for model inference: a third of the host, capped, never zero."""
    return max(1, min(SEMANTIC_INFERENCE_THREADS_MAX, int(capacity.cpu_limit()) // 3))


def semantic_encode_batch() -> int:
    """Texts per encode call: memory-proportional, not just CPU-proportional.

    Thirty-odd short strings through MiniLM is nothing on the 16 GB box this
    was tuned on, but on a 1 GB VPS -- where the scrape pools are already
    competing for that memory -- the same batch is a real allocation. This is
    local torch work, not a politeness ceiling, so it is one of the pools
    allowed to scale up on bigger hardware too.
    """
    return capacity.workers(SEMANTIC_ENCODE_BATCH, minimum=4, maximum=128)

# ── Dedup FIFO constants (overridden at startup) ──────────────────────────────
DEDUP_MAX_FIFO_FILES: int = 6
# Measured: busiest real channel runs 146.1 postings/day mean, 246/day peak.
# The FIFO evicts by row count, so too small a cap silently shortens the
# window. A Repeats: Blocked channel writes two rows per send (platform line
# and company line); 45 days at the 246/day peak is 2 x 45 x 246 = 22,140
# rows, and 6 x 4,000 = 24,000 covers it. ~30 bytes/row -> ~720KB/channel.
DEDUP_MAX_ENTRIES_PER_FILE: int = 4000
DEDUP_MONTHS_THRESHOLD: int = 1  # Reddit watchers; job watchers use the day windows below.
# Job watchers: how long a "[Platform/Company] Title (Location)" line already
# sent keeps the same posting out of the channel (about 1.5 months).
DEDUP_JOB_WINDOW_DAYS: int = 45
# Job watchers with Repeats: Blocked: how long a "[Company] Title (Location)"
# line keeps the same employer's posting from being re-sent off another
# platform. Follows the job window, so a posting is held the same length of
# time whether it comes back on the same platform or a different one.
DEDUP_CROSS_PLATFORM_WINDOW_DAYS: int = DEDUP_JOB_WINDOW_DAYS
DEDUP_SEEN_LINKS_CAP: int = 80_000

# ── Network timeouts (overridden at startup) ──────────────────────────────────
HTTP_REQUEST_TIMEOUT: int = 20
SUBPROCESS_SCRAPE_TIMEOUT: int = 90
MAX_KEYWORD_VARIANTS: int = 8

# ── Per-site concurrency limiting (overridden at startup) ────────────────────
SITE_CONCURRENCY_LIMIT: int = 2
SITE_SEMAPHORE_TIMEOUT: int = 120

_site_semaphores: dict[str, threading.Semaphore] = {}
_site_semaphores_lock = threading.Lock()


def _get_site_semaphore(site: str) -> threading.Semaphore:
    sem = _site_semaphores.get(site)
    if sem is not None:
        return sem
    with _site_semaphores_lock:
        sem = _site_semaphores.get(site)
        if sem is None:
            sem = threading.Semaphore(SITE_CONCURRENCY_LIMIT)
            _site_semaphores[site] = sem
        return sem


@contextmanager
def _site_scrape_slot(site: str, timeout: int | None = None):
    effective_timeout = timeout if timeout is not None else SITE_SEMAPHORE_TIMEOUT
    sem = _get_site_semaphore(site)
    acquired = sem.acquire(timeout=effective_timeout)
    try:
        yield acquired
    finally:
        if acquired:
            sem.release()


def _split_alnum_words(message: str) -> list[str]:
    """Split message into runs of alphanumeric characters (words)."""
    words = []
    current_word = []

    for char in message:
        if char.isalnum():  # Include letters AND numbers
            current_word.append(char)
        elif current_word:
            words.append(''.join(current_word))
            current_word = []

    if current_word:
        words.append(''.join(current_word))

    return words


def message_to_ascii_signature(message: str) -> str:
    """Convert message to space-separated POSITION-WEIGHTED ASCII sums by word.

    Extracts alphanumeric characters from each word and sums
    sum((i+1) * ord(char)) over the word's characters (1-indexed position).
    Returns space-separated sums for each word.

    This replaces the old plain per-word ASCII sum, which was anagram-blind
    and digit-permutation-blind. Measured over 167,312 distinct real
    "<title> at <company>" messages from data/jba/jobs/jobs.db: the plain sum
    produced 464 harmful collisions (~1 per 360 postings) -- e.g. "Intern
    Architect" vs "Senior Architect", "... (Summer 2027)" vs "... (Winter
    2027)", "Office Manager at scu" vs "at usc", "Store 1294" vs "Store 1735"
    -- while still folding 953 benign punctuation/whitespace variants of the
    SAME job (which we want to keep folding). Positional weighting cuts
    harmful collisions to 103 (~1 per 1,624) while still keeping 960 benign
    folds.

    Examples (computed, not guessed):
    - "Hello World"
      → "Hello": (1*72)+(2*101)+(3*108)+(4*108)+(5*111) = 72+202+324+432+555 = 1585
      → "World": (1*87)+(2*111)+(3*114)+(4*108)+(5*100) = 87+222+342+432+500 = 1583
      → Result: "1585 1583"

    - "Senior Python Developer"
      → "Senior": (1*83)+(2*101)+(3*110)+(4*105)+(5*111)+(6*114) = 83+202+330+420+555+684 = 2274
      → "Python": (1*80)+(2*121)+(3*116)+(4*104)+(5*111)+(6*110) = 80+242+348+416+555+660 = 2301
      → "Developer": (1*68)+(2*101)+(3*118)+(4*101)+(5*108)+(6*111)+(7*112)+(8*101)+(9*114)
                    = 68+202+354+404+540+666+784+808+1026 = 4852
      → Result: "2274 2301 4852"
    """
    words = _split_alnum_words(message)

    # Calculate position-weighted ASCII sum for each word.
    word_sums = []
    for word in words:
        word_sum = sum((i + 1) * ord(char) for i, char in enumerate(word))
        word_sums.append(str(word_sum))

    return " ".join(word_sums)


def message_to_legacy_ascii_signature(message: str) -> str:
    """Convert message to space-separated PLAIN ASCII sums by word (old scheme).

    This is the pre-positional-weighting scheme: sum(ord(char)) per word, with
    no positional weight. Kept only so `is_message_duplicate` can still match
    signatures written by the old scheme while they age out of the FIFO
    (rows are written under `message_to_ascii_signature` going forward; this
    is read-only). See `message_to_ascii_signature` for the measured harmful
    collisions this scheme produces.

    Examples:
    - "Hello World"
      → "Hello": H(72) + e(101) + l(108) + l(108) + o(111) = 500
      → "World": W(87) + o(111) + r(114) + l(108) + d(100) = 520
      → Result: "500 520"

    - "Senior Python Developer"
      → "Senior": S(83) + e(101) + n(110) + i(105) + o(111) + r(114) = 624
      → "Python": P(80) + y(121) + t(116) + h(104) + o(111) + n(110) = 642
      → "Developer": D(68) + e(101) + v(118) + e(101) + l(108) + o(111) + p(112) + e(101) + r(114) = 914
      → Result: "624 642 914"
    """
    words = _split_alnum_words(message)

    word_sums = []
    for word in words:
        word_sum = sum(ord(char) for char in word)
        word_sums.append(str(word_sum))

    return " ".join(word_sums)


def compress_timestamp() -> int:
    """Get current timestamp as Unix epoch integer."""
    return int(datetime.now().timestamp())


def extract_title_from_message(message_content: str) -> str:
    """Extract job title (first line before URL) from a formatted Discord message."""
    lines = message_content.strip().split('\n')
    if not lines:
        return ""
    # First line is typically [Site] Title (Company, Location)
    # We want to use that as the title
    title_line = lines[0]
    # Remove the [Site] prefix if present
    if title_line.startswith('['):
        title_line = title_line[title_line.find(']')+1:].strip()
    return title_line


def dedup_line_from_message(message_content: str) -> str:
    """The line a dedup signature is built from: the whole first line.

    The "[Platform/Company]" prefix stays in. Without it, two companies
    posting the same generic title in the same city ("Intern (Columbus,
    Ohio, United States)": EY and two others in one 30-day window) shared a
    key, and whichever came second never reached the channel.
    """
    lines = message_content.strip().split('\n')
    return lines[0].strip() if lines else ""


def dedup_namespace_from_listing_file(listing_file: Path) -> str:
    """Build a safe, collision-resistant dedup namespace key.

    Canonical watcher files preserve their historical namespace shape so existing
    channel-specific dedup folders continue to work:
    - .message_listing_<channel_id>_job.json -> message_listing_<channel_id>_job
    - .message_listing_<channel_id>_reddit.json -> message_listing_<channel_id>_reddit

    Non-canonical names get a deterministic hash suffix so different paths cannot
    collapse into the same dedup directory via sanitization.
    """
    stem = listing_file.stem
    canonical = re.search(r"message_listing_(\d+)_(job|reddit)$", stem)
    if canonical:
        return f"message_listing_{canonical.group(1)}_{canonical.group(2)}"

    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    # Include parent path to prevent collisions across different directories.
    fingerprint = hashlib.sha1(str(listing_file.resolve()).encode("utf-8", errors="ignore")).hexdigest()[:10]
    if safe:
        return f"{safe}_{fingerprint}"
    return f"listing_{fingerprint}"


def dedup_namespace_token_for_listing_file(listing_file: Path) -> str:
    """Return a stable numeric token for watcher-scoped dedup signatures.

    Uses the channel id in canonical listing names like:
    - .message_listing_<channel_id>_job.json
    - .message_listing_<channel_id>_reddit.json

    Falls back to a deterministic numeric checksum for non-canonical names.
    """
    stem = dedup_namespace_from_listing_file(listing_file)
    match = re.search(r"message_listing_(\d+)_(job|reddit)$", stem)
    if match:
        return match.group(1)

    checksum = sum(ord(ch) for ch in stem)
    return str(checksum if checksum > 0 else 1)


def dedup_directory_for_listing_file(listing_file: Path) -> Path:
    """Return the watcher-scoped dedup directory derived from listing_file."""
    return listing_file.parent / "dedup_listings" / dedup_namespace_from_listing_file(listing_file)


def ensure_dedup_directory_for_listing_file(listing_file: Path) -> Path:
    """Ensure watcher-scoped dedup directory exists and return its path."""
    listings_dir = dedup_directory_for_listing_file(listing_file)
    listings_dir.mkdir(parents=True, exist_ok=True)
    return listings_dir


def _iter_listing_files_by_index(listings_dir: Path, include_extra: bool = True) -> list[tuple[int, Path]]:
    pairs: list[tuple[int, Path]] = []
    for file_path in listings_dir.glob("listing_*.json"):
        try:
            stem = file_path.stem
            if not stem.startswith("listing_"):
                continue
            idx = int(stem.split("_", 1)[1])
        except Exception:
            continue
        if include_extra or idx < DEDUP_MAX_FIFO_FILES:
            pairs.append((idx, file_path))
    pairs.sort(key=lambda p: p[0])
    return pairs


def _read_fifo_rows(listings_dir: Path, include_extra: bool = True) -> list[str]:
    """Read FIFO rows in logical order (newest -> oldest)."""
    rows: list[str] = []
    for _, file_path in _iter_listing_files_by_index(listings_dir, include_extra=include_extra):
        try:
            file_rows = [line.strip() for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        except Exception:
            continue
        rows.extend(file_rows)
    return rows


def _write_fifo_rows(listings_dir: Path, rows: list[str]) -> bool:
    """Write logical FIFO rows back into split listing_i files.

    Rows are expected in newest -> oldest order.
    """
    changed = False

    # Remove out-of-range files first.
    for idx, extra_path in _iter_listing_files_by_index(listings_dir, include_extra=True):
        if idx >= DEDUP_MAX_FIFO_FILES:
            try:
                extra_path.unlink(missing_ok=True)
                changed = True
            except Exception:
                continue

    max_total_rows = DEDUP_MAX_FIFO_FILES * DEDUP_MAX_ENTRIES_PER_FILE
    trimmed_rows = rows[:max_total_rows]

    for file_idx in range(DEDUP_MAX_FIFO_FILES):
        start = file_idx * DEDUP_MAX_ENTRIES_PER_FILE
        end = start + DEDUP_MAX_ENTRIES_PER_FILE
        chunk = trimmed_rows[start:end]
        file_path = listings_dir / f"listing_{file_idx}.json"

        if chunk:
            new_text = "\n".join(chunk) + "\n"
            current_text = ""
            if file_path.exists():
                try:
                    current_text = file_path.read_text(encoding="utf-8")
                except Exception:
                    current_text = ""
            if new_text != current_text:
                try:
                    file_path.write_text(new_text, encoding="utf-8")
                    changed = True
                except Exception:
                    continue
        elif file_path.exists():
            try:
                file_path.unlink(missing_ok=True)
                changed = True
            except Exception:
                continue

    return changed


def _row_timestamp(row: str) -> int:
    parts = row.strip().split()
    try:
        return int(parts[-1])
    except (IndexError, ValueError):
        return 0


_dedup_global_lock = threading.Lock()
_dedup_namespace_locks: dict[str, threading.RLock] = {}  # quality: allow QD004 (bounded: one per listing namespace)

def _get_dedup_lock(listing_file: Path) -> threading.RLock:
    namespace = dedup_namespace_from_listing_file(listing_file)
    with _dedup_global_lock:
        lock = _dedup_namespace_locks.get(namespace)
        if lock is None:
            lock = threading.RLock()
            _dedup_namespace_locks[namespace] = lock
        return lock


def enforce_dedup_fifo_structure_for_listing_file(listing_file: Path) -> bool:
    """Enforce FIFO structure limits for watcher-scoped dedup storage.

    Guarantees:
    - Only listing_0 .. listing_(DEDUP_MAX_FIFO_FILES-1) are kept.
    - Each listing_i file has at most DEDUP_MAX_ENTRIES_PER_FILE non-empty rows.
    - Rows are sorted newest-first (descending timestamp) so the cascade
      insert's rows.pop() always evicts the oldest entry.
    """
    with _get_dedup_lock(listing_file):
        try:
            listings_dir = ensure_dedup_directory_for_listing_file(listing_file)
        except Exception:
            return False

        rows = _read_fifo_rows(listings_dir, include_extra=True)
        rows.sort(key=_row_timestamp, reverse=True)
        return _write_fifo_rows(listings_dir, rows)


def dedup_signature_for_message(message_content: str, listing_file: Path) -> str | None:
    """Return watcher-scoped numeric signature (ascii sums + namespace token)."""
    title = dedup_line_from_message(message_content)
    if not title:
        return None
    title_sig = message_to_ascii_signature(title)
    if not title_sig:
        return None
    namespace_token = dedup_namespace_token_for_listing_file(listing_file)
    return f"{title_sig} {namespace_token}"


def dedup_legacy_scheme_signature_for_message(message_content: str, listing_file: Path) -> str | None:
    """Return watcher-scoped signature under the OLD plain-sum ASCII scheme.

    Mirrors `dedup_signature_for_message`, but uses
    `message_to_legacy_ascii_signature` instead of the current positional
    scheme. Used only to MATCH rows written by the old scheme before it was
    replaced; new rows are never written with this signature.
    """
    title = dedup_line_from_message(message_content)
    if not title:
        return None
    title_sig = message_to_legacy_ascii_signature(title)
    if not title_sig:
        return None
    namespace_token = dedup_namespace_token_for_listing_file(listing_file)
    return f"{title_sig} {namespace_token}"


def dedup_legacy_signature_from_scoped(scoped_signature: str, listing_file: Path) -> str:
    """Return legacy signature form without namespace token.

    Legacy rows are stored as: <ascii sums> <timestamp>
    Scoped rows are stored as: <ascii sums> <namespace_token> <timestamp>
    """
    token = dedup_namespace_token_for_listing_file(listing_file)
    parts = [p for p in scoped_signature.split() if p]
    if parts and parts[-1] == token:
        parts = parts[:-1]
    return " ".join(parts)


def normalize_dedup_storage_for_listing_file(listing_file: Path) -> bool:
    """Normalize dedup rows to plain 'numeric_signature timestamp' format.

    Also converts legacy namespace/version rows like:
    - v2:message_listing_123_job:500 520 1700000000
    into:
    - 500 520 <namespace_token> 1700000000
    """
    try:
        listings_dir = ensure_dedup_directory_for_listing_file(listing_file)
    except Exception:
        return False

    changed = False
    namespace_token = dedup_namespace_token_for_listing_file(listing_file)

    for file_idx in range(DEDUP_MAX_FIFO_FILES):
        file_path = listings_dir / f"listing_{file_idx}.json"
        if not file_path.exists():
            continue
        try:
            lines = file_path.read_text(encoding="utf-8").splitlines()
        except Exception:
            continue

        normalized_lines: list[str] = []
        for raw_line in lines:
            line = raw_line.lstrip("\ufeff").strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            sig = " ".join(parts[:-1])
            ts_raw = parts[-1]
            try:
                int(ts_raw)
            except ValueError:
                continue
            clean_sig = sig
            if ":" in clean_sig and clean_sig.startswith("v"):
                # Convert namespaced/versioned signatures back to plain ascii signature.
                clean_sig = clean_sig.rsplit(":", 1)[-1].strip()
            if not clean_sig:
                continue
            sig_parts = [part for part in clean_sig.split() if part]
            if not sig_parts:
                continue
            if sig_parts[-1] != namespace_token:
                sig_parts.append(namespace_token)
            clean_sig = " ".join(sig_parts)
            normalized_lines.append(f"{clean_sig} {ts_raw}")

        if normalized_lines != [line.lstrip("\ufeff").strip() for line in lines if line.lstrip("\ufeff").strip()]:
            changed = True
            if normalized_lines:
                try:
                    file_path.write_text("\n".join(normalized_lines) + "\n", encoding="utf-8")
                except Exception:
                    continue
            else:
                try:
                    file_path.unlink(missing_ok=True)
                except Exception:
                    continue

    # After row normalization, enforce hard FIFO structure limits.
    if enforce_dedup_fifo_structure_for_listing_file(listing_file):
        changed = True

    return changed


def is_message_duplicate(
    message_content: str,
    listing_file: Path,
    months_threshold: int = 1,
    days_threshold: int | None = None,
) -> bool:
    """Check whether message title exists inside threshold in watcher-scoped dedup storage.

    days_threshold, when given, replaces the months window (job watchers pass
    DEDUP_JOB_WINDOW_DAYS or DEDUP_CROSS_PLATFORM_WINDOW_DAYS).
    """
    ascii_sig = dedup_signature_for_message(message_content, listing_file)
    if not ascii_sig:
        return False
    legacy_sig = dedup_legacy_signature_from_scoped(ascii_sig, listing_file)

    # Also match against the OLD plain-sum ASCII scheme (pre-positional-
    # weighting), scoped and unscoped, so the ~30 days of already-stored
    # old-scheme signatures keep matching while they age out of the FIFO.
    # We only ever WRITE the new (positional) scheme; this is read-only.
    old_scheme_sig = dedup_legacy_scheme_signature_for_message(message_content, listing_file)
    old_scheme_legacy_sig = (
        dedup_legacy_signature_from_scoped(old_scheme_sig, listing_file) if old_scheme_sig else None
    )

    current_time = compress_timestamp()
    if days_threshold is not None:
        threshold_seconds = int(days_threshold) * 24 * 3600
    else:
        threshold_seconds = months_threshold * 30 * 24 * 3600

    try:
        listings_dir = ensure_dedup_directory_for_listing_file(listing_file)
    except Exception:
        return False

    expired_cutoff = current_time - threshold_seconds

    with _get_dedup_lock(listing_file):
        for file_idx in range(DEDUP_MAX_FIFO_FILES):
            file_path = listings_dir / f"listing_{file_idx}.json"
            if not file_path.exists():
                continue
            try:
                file_exhausted = False
                for line in file_path.read_text(encoding="utf-8").splitlines():
                    line = line.lstrip("\ufeff").strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) <= 1:
                        continue
                    try:
                        timestamp = int(parts[-1])
                    except ValueError:
                        continue
                    if timestamp < expired_cutoff:
                        file_exhausted = True
                        break
                    sig = " ".join(parts[:-1])
                    if sig == ascii_sig or sig == legacy_sig or sig == old_scheme_sig or sig == old_scheme_legacy_sig:
                        return True
                if file_exhausted:
                    break
            except Exception:
                continue

    return False


def is_job_message_duplicate(dedup_key: str, cross_platform_key: str | None, listing_file: Path) -> bool:
    """The job watcher's FIFO verdict, for read-only callers (diagnostics).

    Mirrors WatcherManager.send_watcher_message: the platform line within the
    job window, then (Repeats: Blocked only) the company line within the
    cross-platform window.
    """
    if is_message_duplicate(dedup_key, listing_file, days_threshold=DEDUP_JOB_WINDOW_DAYS):
        return True
    return bool(cross_platform_key) and is_message_duplicate(
        cross_platform_key or "", listing_file, days_threshold=DEDUP_CROSS_PLATFORM_WINDOW_DAYS
    )


def record_message_for_dedup(message_content: str, listing_file: Path) -> bool:
    """Record message title signature in watcher-scoped split FIFO files.

    True cascading insert: new entry goes to front of listing_0. If that file
    exceeds DEDUP_MAX_ENTRIES_PER_FILE, its last row overflows to the front of
    listing_1, and so on through each file. Overflow past the final file is
    permanently deleted.
    """
    ascii_sig = dedup_signature_for_message(message_content, listing_file)
    if not ascii_sig:
        return False

    current_time = compress_timestamp()
    new_entry = f"{ascii_sig} {current_time}"

    with _get_dedup_lock(listing_file):
        try:
            listings_dir = ensure_dedup_directory_for_listing_file(listing_file)
            enforce_dedup_fifo_structure_for_listing_file(listing_file)
        except Exception:
            return False

        overflow: str | None = new_entry
        for file_idx in range(DEDUP_MAX_FIFO_FILES):
            if overflow is None:
                break

            file_path = listings_dir / f"listing_{file_idx}.json"
            rows: list[str] = []
            if file_path.exists():
                try:
                    rows = [line.strip() for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                except Exception:
                    rows = []

            rows.insert(0, overflow)

            if len(rows) > DEDUP_MAX_ENTRIES_PER_FILE:
                overflow = rows.pop()
            else:
                overflow = None

            try:
                file_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            except Exception:
                return False

    return True


# orphan-ok: deliberately unwired, and DO NOT wire it into the send path.
# Recording is a separate step there on purpose -- manager._send_watcher_message
# checks first, sends, and records only once the send succeeded. Folding the two
# together means a job whose send raises is still marked seen, so it is silently
# never posted. The two halves it composes (is_message_duplicate,
# record_message_for_dedup) are what callers use.
def check_and_record_message(message_content: str, listing_file: Path, months_threshold: int = 1) -> bool:
    """Check if job title is a duplicate and record it in FIFO rotating files.
    
    Args:
        message_content: The Discord message to check
        listing_file: Base path used to derive watcher-specific dedup namespace
        months_threshold: Number of months to look back for duplicates
        
    Returns:
        True if title is a duplicate (should be filtered), False if new
        
    Uses split FIFO files in dedup_listings/<namespace>/ folder:
    - Max DEDUP_MAX_FIFO_FILES JSON files
    - Max DEDUP_MAX_ENTRIES_PER_FILE entries per file (both overridable via config)
    - listing_0 stores newest segment of the queue
    - New rows are inserted at top of listing_0 and overflow cascades downward
    - Rows beyond the last segment are dropped (oldest removed)
    """
    if is_message_duplicate(message_content, listing_file, months_threshold=months_threshold):
        return True

    # Preserve legacy behavior: treat storage failures as "not duplicate".
    record_message_for_dedup(message_content, listing_file)
    return False


@lru_cache(maxsize=8)
def jobspy_runtime_metadata(configured_exe: str | None = None) -> dict[str, tuple[str, ...]]:
    python_executable = jobspy_python_executable(configured_exe)
    if python_executable is None:
        return {"sites": tuple(FALLBACK_JOBSPY_SITES), "params": tuple()}

    code = jobspy_import_prelude() + (
        "import inspect, json\n"
        "payload={'sites': [], 'params': []}\n"
        "try:\n"
        "    from jobspy import Site, scrape_jobs\n"
        "    members=getattr(Site, '__members__', {})\n"
        "    payload['sites']=sorted(str(name).lower() for name in members.keys())\n"
        "    payload['params']=sorted(str(name) for name in inspect.signature(scrape_jobs).parameters.keys())\n"
        "except Exception:\n"
        "    pass\n"
        "print(json.dumps(payload, ensure_ascii=True))\n"
    )
    try:
        proc = subprocess.run(
            [str(python_executable), "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            **platform_support.no_window_kwargs(),
        )
    except Exception:
        proc = None

    if proc and proc.returncode == 0:
        lines = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
        if lines:
            try:
                payload = json.loads(lines[-1])
                sites = tuple(str(site).strip().lower() for site in payload.get("sites", []) if str(site).strip())
                params = tuple(str(param).strip() for param in payload.get("params", []) if str(param).strip())
                if sites:
                    return {"sites": sites, "params": params}
            except Exception:
                pass
    # No in-process fallback: the bot's own interpreter could only import a
    # pip copy, which is exactly the stale JobSpy the prelude refuses.
    return {"sites": tuple(FALLBACK_JOBSPY_SITES), "params": tuple()}


def supported_jobspy_sites(configured_exe: str | None = None) -> list[str]:
    sites = list(jobspy_runtime_metadata(configured_exe).get("sites", ()))
    if not sites:
        return list(FALLBACK_JOBSPY_SITES)
    return sites


def jobspy_site_options() -> list[tuple[str, str]]:
    site_values = ["all", *supported_jobspy_sites()]
    seen: set[str] = set()
    options: list[tuple[str, str]] = []
    for site in site_values:
        if site in seen:
            continue
        seen.add(site)
        options.append((JOBSPY_SITE_LABELS.get(site, site.replace("_", " ").title()), site))
    return options


def normalize_indeed_country(country_indeed: str | None, location: str) -> str:
    requested = str(country_indeed or "").strip().upper()
    if requested and requested != "AUTO":
        return requested

    from services.ats_service import _infer_country
    return _JOBSPY_COUNTRIES.get(_infer_country(location) or "", "USA")


#: Countries the location can name for JobSpy's country_indeed, as JobSpy spells
#: them: Canada, and every market Seek serves. Seek reads country_indeed too and
#: skips any country it does not list, so a Sydney search sent as "USA" returned
#: nothing on every run until 2026-12-14. Anywhere else stays USA, as before.
_JOBSPY_COUNTRIES = {
    "CA": "CANADA", "AU": "AUSTRALIA", "NZ": "NEW ZEALAND", "HK": "HONG KONG", "SG": "SINGAPORE",
    "MY": "MALAYSIA", "PH": "PHILIPPINES", "TH": "THAILAND", "ID": "INDONESIA",
}


def infer_job_region(row: dict[str, Any]) -> str:
    from services.ats_service import _infer_country
    location_text = str(row.get("location") or "").strip()
    cc = _infer_country(location_text)
    if cc == "CA":
        return "canada"
    if cc == "US":
        return "us"
    if cc is not None:
        return "other"

    raw_url = str(row.get("job_url") or row.get("url") or row.get("job_url_direct") or "").strip()
    if not raw_url:
        return "unknown"

    parsed = urlparse(raw_url)
    host = (parsed.netloc or "").lower()
    path = (parsed.path or "").lower()
    if host.endswith(".ca") or host.startswith("ca."):
        return "canada"
    if "/canada/" in path or "/jobs/ca/" in path:
        return "canada"
    if any(token in path for token in ("/united-states/", "/usa/", "/us/")):
        return "us"
    return "unknown"


# A date with no time of day, or a naive midnight standing in for one
# (applicantpro sends "2026-10-12 00:00:00" on every posting).
_DATE_ONLY_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T ]00:00(?::00(?:\.0+)?)?)?$")


def _posting_age_ok(row: dict[str, Any], hours_old: int, now: datetime | None = None) -> bool:
    """Return True if the job's date_posted is within hours_old of now.
    Rows with no date_posted (bamboohr, ashby) always pass.

    A bare date is a whole day in the poster's timezone, not midnight UTC.
    Read as midnight UTC, a Workday "Posted Yesterday" was already past a 24h
    window when first scraped: 24-48% of new Canadian workday/oracle/bamboohr/
    jazzhr postings never reached a channel, and the only ones that did were
    reposts whose date had just been reset. The day D spans UTC D-14h (UTC+14)
    to D+36h (UTC-12); the row passes if any of that overlaps the window.
    """
    return _date_posted_ok(str(row.get("date_posted") or "").strip(), hours_old, now)


def _date_posted_ok(posted: str, hours_old: int, now: datetime | None = None) -> bool:
    """_posting_age_ok on the date_posted string alone."""
    if not posted:
        return True
    now = now or datetime.now(timezone.utc)
    try:
        day = _DATE_ONLY_RE.match(posted)
        if day:
            midnight = datetime.fromisoformat(day.group(1)).replace(tzinfo=timezone.utc)
            return (
                midnight - timedelta(hours=14) <= now
                and midnight + timedelta(hours=36) >= now - timedelta(hours=hours_old)
            )
        posted_dt = datetime.fromisoformat(posted.replace("Z", "+00:00"))
        if posted_dt.tzinfo is None:
            posted_dt = posted_dt.replace(tzinfo=timezone.utc)
        age_hours = (now - posted_dt).total_seconds() / 3600
        return 0 <= age_hours <= hours_old
    except (ValueError, TypeError):
        return True


def filter_rows_by_region(
    rows: list[dict[str, Any]],
    location: str = "",
    radius_miles: float = 0,
) -> list[dict[str, Any]]:
    """Filter rows based on what was typed in as the target location.

    Removes hardcoded regional gates (Canada / Canada+US) so any location
    typed by the user (provinces, US states, UK, Europe, etc.) is respected directly.
    """
    if not rows:
        return []
    clean_loc = str(location or "").strip()
    if clean_loc:
        return [
            row for row in rows
            if matches_channel_location(str(row.get("location") or ""), clean_loc, radius_miles)
        ]
    return rows


def matches_channel_location(
    item_location: str, target_location: str, radius_miles: float = 0
) -> bool:
    """Check if a job posting's location satisfies the channel's target location.

    Respects whatever target location is set (e.g. Ontario, Canada, US, UK).
    """
    clean_target = str(target_location or "").strip()
    clean_item = str(item_location or "").strip()
    if not clean_target:
        return True
    if not clean_item:
        return False

    from services.ats_service import _matches_location
    return _matches_location(clean_item, clean_target, radius_miles)



def _python_has_jobspy(executable: Path) -> bool:
    """Whether `executable` can import vendor/JobSpy: the import is the test,
    so a missing pandas or curl_cffi rules an interpreter out the same way the
    scrape itself would fail. Importing pandas takes about a second."""
    try:
        proc = subprocess.run(
            [str(executable), "-c", jobspy_import_prelude()],
            capture_output=True,
            timeout=30,
            check=False,
            **platform_support.no_window_kwargs(),
        )
        return proc.returncode == 0
    except Exception:
        return False


@lru_cache(maxsize=8)
def jobspy_python_executable(configured_exe: str | None = None) -> Path | None:
    """Which interpreter can run JobSpy. Cached, because finding out is not free.

    Discovery costs up to twelve child processes: four `py -3.x` probes on
    Windows plus a jobspy import check per candidate. That ran on EVERY
    scrape -- once per channel per refresh -- and every one of those children
    opened a console window. Six channels refreshing on their own timers meant
    a steady drizzle of probe processes all day, re-deriving an answer that
    cannot change while the bot runs.

    Cached exactly like jobspy_runtime_metadata directly above, which already
    made this same trade and calls this function. An interpreter installed or
    removed mid-run is not picked up until restart, which is the same bargain
    that one struck.
    """
    candidates: list[Path] = []

    if configured_exe:
        candidates.append(Path(configured_exe).expanduser())
    env_override = os.getenv("JOBSPY_PYTHON_EXE")
    if env_override:
        candidates.append(Path(env_override).expanduser())
    # The venv scripts/sync_jobspy.py builds from requirements-jobspy.txt, ahead of
    # every interpreter that merely happens to import it.
    candidates.append(jobspy_vendor.venv_python())
    candidates.append(DEFAULT_JOBSPY_EXE)
    candidates.append(Path(sys.executable))
    # `py` is the Windows Python launcher. On Linux this spawned four doomed
    # processes per call, and worse: an unrelated `py` binary (the
    # python-launcher package) would be handed a -3.x flag it does not
    # understand and could return the wrong interpreter.
    if platform_support.is_windows():
        for minor in ("3.11", "3.12", "3.13", "3.14"):
            try:
                proc = subprocess.run(
                    ["py", f"-{minor}", "-c", "import sys; print(sys.executable)"],
                    capture_output=True, text=True, timeout=10, check=False,
                    **platform_support.no_window_kwargs(),
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    candidates.append(Path(proc.stdout.strip()))
            except Exception:
                pass
    else:
        for name in ("python3.14", "python3.13", "python3.12", "python3.11", "python3"):
            resolved = shutil.which(name)
            if resolved:
                candidates.append(Path(resolved))

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.exists() and _python_has_jobspy(candidate):
            return candidate
    return None


def job_site_from_url(url: str) -> str | None:
    host = urlparse(url).netloc.lower()
    for site_name, patterns in JOB_BOARD_HOST_PATTERNS.items():
        if any(pattern in host for pattern in patterns):
            return site_name
    if "google." in host and "jobs" in url.lower():
        return "google"
    return None


def normalize_job_text(value: Any) -> str:
    compact = SPACE_PATTERN.sub(" ", str(value or "").strip().lower())
    return NON_ALNUM_PATTERN.sub(" ", compact).strip()


_COMPANY_SUFFIX_RE = re.compile(
    r"\b(incorporated|inc|llc|ltd|limited|corp|corporation|company|co|plc|gmbh"
    r"|pty|llp|lp|group|holdings?|canada|usa|us|uk|international|global)\b",
    re.IGNORECASE,
)

_COMPANY_QUALIFIERS = {
    "inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation",
    "co", "company", "plc", "gmbh", "pty", "llp", "lp", "sa", "sarl", "bv",
    "group", "holdings", "holding", "operations", "financial", "services",
    "solutions", "technologies", "technology", "systems", "labs", "software",
    "canada", "usa", "us", "uk", "international", "global", "north america",
    "america", "com", "org", "net", "the", "of", "and",
}


_COMPANY_PREFIX_RE = re.compile(r"^(the|a|an)\s+", re.IGNORECASE)


@lru_cache(maxsize=8192)
def normalize_company_name(name: Any) -> str:
    """Identity form of a company name, ignoring board-specific decoration and legal suffixes."""
    base = normalize_job_text(name)
    # Strip leading articles ('The Boeing Company' -> 'Boeing Company')
    base = _COMPANY_PREFIX_RE.sub("", base).strip()
    current, previous = base, None
    while previous != current:
        previous = current
        current = re.sub(r"\s+", " ", _COMPANY_SUFFIX_RE.sub(" ", current)).strip()
        # Inside the loop: removing a suffix can expose an article ('LP A Fund'),
        # and stripping it only once made the result change on a second pass.
        current = _COMPANY_PREFIX_RE.sub("", current).strip()
    return current or base


@lru_cache(maxsize=8192)
def company_matches(left: str, right: str, min_ratio: float = 0.82) -> bool:
    """Check whether two company names match, permitting substring/prefix collisions
    ONLY IF they are a decently close match.
    
    Prevents false positive collisions like 'Square' vs 'Square Enix', 'American'
    vs 'American Airlines', 'Target' vs 'Target Logistics', and 'Ford' in 'Oxford'.
    """
    norm1 = normalize_company_name(left)
    norm2 = normalize_company_name(right)
    if not norm1 or not norm2:
        return False
    if norm1 == norm2:
        return True

    ratio = difflib.SequenceMatcher(None, norm1, norm2).ratio()
    if ratio >= min_ratio:
        return True

    tokens1 = norm1.split()
    tokens2 = norm2.split()

    if len(tokens1) > len(tokens2):
        short_tokens, long_tokens = tokens2, tokens1
        short_str, long_str = norm2, norm1
    elif len(tokens1) < len(tokens2):
        short_tokens, long_tokens = tokens1, tokens2
        short_str, long_str = norm1, norm2
    else:
        return False

    # Check if short_tokens appear as a contiguous subsegment in long_tokens (on word boundaries)
    k = len(short_tokens)
    found_idx = -1
    for i in range(len(long_tokens) - k + 1):
        if long_tokens[i : i + k] == short_tokens:
            found_idx = i
            break

    if found_idx == -1:
        return False

    # Extract all remaining tokens outside the matched subsegment
    remaining_tokens = long_tokens[:found_idx] + long_tokens[found_idx + k :]

    # If all remaining tokens are known qualifiers or stop words
    if remaining_tokens and all(tok in _COMPANY_QUALIFIERS for tok in remaining_tokens):
        return True

    # Otherwise, require a decently close match (high ratio and length coverage >= 75%)
    len_coverage = len(short_str) / len(long_str)
    return ratio >= 0.80 and len_coverage >= 0.75


is_decently_close_company_match = company_matches


def canonicalize_job_link(url: str) -> str:
    raw_url = str(url or "").strip()
    if not raw_url:
        return ""

    try:
        parsed = urlparse(raw_url)
    except ValueError:
        # "Invalid IPv6 URL" for a stray "[" in the host. One such link must
        # not take down the dedupe or archive search it sits in; unparseable,
        # it is its own identity.
        return raw_url
    if not parsed.scheme and not parsed.netloc:
        return raw_url

    filtered_query: list[tuple[str, str]] = []
    for key, values in parse_qs(parsed.query, keep_blank_values=False).items():
        lowered = key.lower()
        if lowered in TRACKING_QUERY_KEYS or any(lowered.startswith(prefix) for prefix in TRACKING_QUERY_PREFIXES):
            continue
        for value in values:
            filtered_query.append((key, value))

    path = parsed.path.rstrip("/") or parsed.path
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            path,
            "",
            urlencode(sorted(filtered_query), doseq=True),
            "",
        )
    ).strip()  # dropping a fragment can leave a space that a second pass would strip


def fix_text_encoding(value: Any) -> str:
    """Attempt to repair common mojibake/encoding issues in scraped text.

    Tries a couple of common encode/decode fallbacks when replacement
    characters or typical mojibake markers are present. Returns the
    original string when no repair is possible.
    """
    import unicodedata

    s = str(value or "")
    if not s:
        return s
    # Quick heuristics: replacement char or common mojibake lead bytes
    # Normalize Unicode and replace common smart punctuation with ASCII
    try:
        s = unicodedata.normalize('NFKC', s)
    except Exception:
        pass
    s = s.replace('\u2018', "'").replace('\u2019', "'")
    s = s.replace('\u201c', '"').replace('\u201d', '"')
    s = s.replace('\u2013', '-').replace('\u2014', '-')

    # Try ftfy if available (best-effort repair of mojibake and garbled text)
    if "\ufffd" in s or "Ã" in s or "Â" in s:
        try:
            import ftfy

            try:
                fixed = ftfy.fix_text(s)
                if fixed:
                    return fixed
            except Exception:
                pass
        except Exception:
            pass

        try:
            return s.encode("latin1").decode("utf-8")
        except Exception:
            try:
                return s.encode("utf-8").decode("latin1")
            except Exception:
                # Final fallback: replace replacement character with apostrophe
                return s.replace("\ufffd", "'")

    return s


def repeats_allowed(settings: dict[str, Any]) -> bool:
    """Whether a job channel's "Repeats" toggle is set to Allowed.

    allow_repeats is the key the panel button writes, so it wins. The
    cross_platform_repeats alias is only a fallback: reading it first meant a
    channel the MCP tool had once set to Allowed ignored the button forever.
    """
    if "allow_repeats" in settings:
        return bool(settings.get("allow_repeats"))
    return bool(settings.get("cross_platform_repeats", False))


def job_row_dedupe_keys(row: dict[str, Any], allow_cross_platform_repeats: bool = False) -> list[str]:
    keys: list[str] = []
    link = canonicalize_job_link(str(row.get("job_url") or row.get("url") or row.get("job_url_direct") or ""))
    if link:
        keys.append(f"link:{link}")

    title = normalize_job_text(row.get("title"))
    company = normalize_company_name(row.get("company"))
    location = normalize_job_text(row.get("location"))

    site_prefix = ""
    if allow_cross_platform_repeats:
        site = str(row.get("_source_site") or row.get("site") or "").lower().strip()
        if site:
            site_prefix = f"site:{site}|"

    if title and company:
        keys.append(f"role:{site_prefix}{title}|{company}|{location}")
    elif title and location:
        keys.append(f"role:{site_prefix}{title}|{location}")
    elif title:
        keys.append(f"role:{site_prefix}{title}")
    return keys


def collect_job_sites(row: dict[str, Any]) -> list[str]:
    raw_sites = row.get("_source_sites") or row.get("sites") or row.get("site") or row.get("_source_site")
    if isinstance(raw_sites, (list, tuple, set)):
        values = [str(site).strip().lower() for site in raw_sites]
    else:
        values = [str(raw_sites).strip().lower()] if raw_sites else []

    sites: list[str] = []
    for site in values:
        if site and site not in sites:
            sites.append(site)
    return sites


def site_labels_for_sites(site_names: list[str]) -> str:
    labels = [JOBSPY_SITE_LABELS.get(site, site.replace("_", " ").title()) for site in site_names if site]
    return ", ".join(labels)


def dedupe_job_rows(rows: list[dict[str, Any]], allow_repeats: bool = False) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen_rows_by_key: dict[str, dict[str, Any]] = {}
    seen_by_title_loc_tok: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        keys = job_row_dedupe_keys(row, allow_cross_platform_repeats=allow_repeats)
        existing = next((seen_rows_by_key[key] for key in keys if key in seen_rows_by_key), None)

        if existing is None and not allow_repeats:
            norm_title = normalize_job_text(row.get("title"))
            norm_loc = normalize_job_text(row.get("location"))
            norm_comp = normalize_company_name(row.get("company"))
            first_tok = (norm_comp.split() or [""])[0]
            if norm_title and first_tok:
                candidates = seen_by_title_loc_tok.get((norm_title, norm_loc, first_tok), [])
                row_comp = str(row.get("company") or "")
                for cand in candidates:
                    cand_comp = str(cand.get("company") or "")
                    if company_matches(cand_comp, row_comp):
                        existing = cand
                        break

        if existing is not None:
            merged_sites = collect_job_sites(existing)
            for site in collect_job_sites(row):
                if site not in merged_sites:
                    merged_sites.append(site)
            if merged_sites:
                existing["_source_sites"] = merged_sites
            continue

        normalized = dict(row)
        source_sites = collect_job_sites(normalized)
        if source_sites:
            normalized["_source_sites"] = source_sites
        deduped.append(normalized)
        for key in keys:
            seen_rows_by_key[key] = normalized
        if not allow_repeats:
            norm_title = normalize_job_text(row.get("title"))
            norm_loc = normalize_job_text(row.get("location"))
            norm_comp = normalize_company_name(row.get("company"))
            first_tok = (norm_comp.split() or [""])[0]
            if norm_title and first_tok:
                seen_by_title_loc_tok.setdefault((norm_title, norm_loc, first_tok), []).append(normalized)
    return deduped


def build_google_search_term(keywords: str, location: str, hours_old: int) -> str:
    base = str(keywords or "jobs").strip() or "jobs"
    if location:
        base = f"{base} jobs in {location}"
    else:
        base = f"{base} jobs"

    if hours_old <= 24:
        return f"{base} since yesterday"
    if hours_old <= 72:
        return f"{base} past 3 days"
    return base


def build_keyword_variants(keywords: str) -> list[str]:
    import re
    normalized = SPACE_PATTERN.sub(" ", str(keywords or "").strip())
    if not normalized:
        return ["jobs"]

    # Regex to match quoted phrases or single words
    token_pattern = re.compile(r'"([^"]+)"|(\S+)')
    tokens = []
    for match in token_pattern.finditer(normalized):
        if match.group(1):
            tokens.append(match.group(1))  # Quoted phrase
        elif match.group(2):
            tokens.append(match.group(2))  # Unquoted word

    if len(tokens) <= 1:
        return [normalized]

    last_term = tokens[-1]
    variants: list[str] = []

    def add_variant(value: str) -> None:
        cleaned = SPACE_PATTERN.sub(" ", str(value or "").strip())
        if cleaned and cleaned not in variants:
            variants.append(cleaned)

    # First pass should always use the user's full keyword phrase.
    add_variant(normalized)

    # Then add bounded fallback variants that preserve the final role token.
    # This is intentionally capped so keyword expansion stays finite and predictable.
    for token in tokens[:-1]:
        if len(variants) >= MAX_KEYWORD_VARIANTS:
            break
        add_variant(f"{token} {last_term}")

    return variants


def first_query_value(query: dict[str, list[str]], *keys: str, default: str = "") -> str:
    for key in keys:
        values = query.get(key)
        if not values:
            continue
        value = str(values[0]).strip()
        if value:
            return value
    return default


def normalize_requested_sites(site_names: list[str], configured_python_exe: str | None = None) -> list[str]:
    normalized_sites: list[str] = []
    for site in site_names:
        candidate = str(site).strip().lower()
        if candidate and candidate not in normalized_sites:
            normalized_sites.append(candidate)

    if "all" in normalized_sites:
        normalized_sites = all_supported_job_sites(configured_python_exe)

    custom_sites = custom_scraper_sites()
    runtime_sites = set(jobspy_runtime_metadata(configured_python_exe).get("sites", ()))
    if runtime_sites:
        normalized_sites = [site for site in normalized_sites if site in runtime_sites or site in custom_sites]
    return normalized_sites


def all_supported_job_sites(configured_python_exe: str | None = None) -> list[str]:
    """Return every scraper site this runtime can query, ensuring Indeed is present."""
    ordered: list[str] = ["glassdoor", "zip_recruiter"]
    for site in supported_jobspy_sites(configured_python_exe):
        candidate = str(site).strip().lower()
        if candidate and candidate not in ordered:
            ordered.append(candidate)

    if "indeed" not in ordered:
        ordered.append("indeed")

    from services.ats_service import ATS_PLATFORMS
    for ats_site in ATS_PLATFORMS:
        if ats_site not in ordered:
            ordered.append(ats_site)

    return ordered


def normalize_description_text(raw_value: Any, max_chars: int = SEMANTIC_DESCRIPTION_CHAR_LIMIT) -> str:
    """Plain text of a description, capped at *max_chars*: markup and spacing only.

    No model runs here, and none should. This sits on every scrape's path, for
    every archived ATS row, every cycle, so its cost grows with the archive
    rather than with new postings. A model-based boilerplate cut here (tried
    2026-11-08) cost ~96 ms a description, left seven watchers computing for
    40+ minutes without posting, and did not move the semantic gate's AUC
    (0.811 with and without). It also rewrote the stored text, which no later
    cleaner could undo. Callers that want boilerplate gone ask for it where
    they use the text: the resume path calls retain_resume_relevant_text
    itself (resumes/structured/), with its own options.
    """
    text = str(raw_value or "").strip()
    if not text:
        return ""

    # Convert html-ish text into plain text so embeddings compare semantics, not markup noise.
    if "<" in text and ">" in text:
        try:
            text = BeautifulSoup(text, "html.parser").get_text(" ", strip=True)
        except Exception:
            pass

    text = SPACE_PATTERN.sub(" ", text).strip()
    if not text:
        return ""

    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars].rstrip()}..."


def compact_job_description(
    posting_url: str,
    title: str,
    company: str | None = None,
    location: str | None = None,
    *,
    site: str | None = None,
    row: dict[str, Any] | None = None,
    detail_text: str | None = None,
    max_chars: int = 7000,
) -> str:
    """Build a compact plain-text job description payload for downstream consumers.

    Works for both direct page scraping (`detail_text`) and structured row results
    from board scrapers (`row`) so callers can use one consistent pathway.
    """
    safe_limit = max(512, int(max_chars))
    row = row or {}

    resolved_site = str(site or row.get("site") or row.get("_source_site") or "").strip()
    resolved_title = str(title or row.get("title") or "Job Posting").strip() or "Job Posting"
    resolved_company = str(company or row.get("company") or "").strip()
    resolved_location = str(location or row.get("location") or "").strip()

    apply_link = str(row.get("apply_link") or "").strip()
    contact_emails = [str(value).strip() for value in row.get("contact_emails", []) if str(value).strip()]
    contact_phones = [str(value).strip() for value in row.get("contact_phones", []) if str(value).strip()]

    detail_candidates = [
        row.get("description"),
        row.get("job_description"),
        row.get("summary"),
        row.get("snippet"),
        detail_text,
    ]
    description_body = ""
    for candidate in detail_candidates:
        normalized = normalize_description_text(candidate, max_chars=safe_limit)
        if normalized:
            description_body = normalized
            break

    lines = [f"Posting URL: {posting_url}", f"Title: {resolved_title}"]
    if resolved_site:
        lines.insert(0, f"Source site: {resolved_site}")
    if resolved_company:
        lines.append(f"Company: {resolved_company}")
    if resolved_location:
        from services.location_norm import normalize_location
        lines.append(f"Location: {normalize_location(resolved_location)}")
    if apply_link:
        lines.append(f"Apply link: {apply_link}")
    if contact_emails:
        lines.append(f"Contact emails: {', '.join(contact_emails[:3])}")
    if contact_phones:
        lines.append(f"Contact phones: {', '.join(contact_phones[:3])}")
    if description_body:
        lines.append("Description:")
        lines.append(description_body)

    compact = "\n".join(line for line in lines if str(line).strip())
    if len(compact) <= safe_limit:
        return compact
    return compact[:safe_limit].rstrip()


# LinkedIn and Indeed hand back a search in relevance order (JobSpy sends no
# date sort; LinkedIn's guest API ignores sortBy anyway), and results_wanted
# cuts that list off. A channel asking for 10 saw only the 10 most relevant
# postings of the last day: measured 2026-10-13, "mechanical engineering
# intern" in Canada had 50 postings in the 24h window, and a posting made two
# minutes earlier sat at position 46. Nothing below the cut was ever posted
# until older postings aged out of the window or a repost pushed it up, which
# is why jobs showed up "only when reposted". Reading the whole window costs
# a few more pages, since JobSpy stops when a page comes back empty, and the
# watcher already drops every link it has sent.
RELEVANCE_ORDERED_SITES = frozenset({"linkedin", "indeed"})
RELEVANCE_ORDERED_MIN_DEPTH = 100


def site_scrape_depth(site: str, results_wanted: int) -> int:
    """How many results to ask a site for, given the channel's results_wanted."""
    depth = max(1, int(results_wanted))
    if site in RELEVANCE_ORDERED_SITES:
        return max(depth, RELEVANCE_ORDERED_MIN_DEPTH)
    return depth


# stderr lines from a scrape that exited 0 but read less than it should have.
# JobSpy records every early end of a search (429, other statuses, timeouts) in
# the result's attrs["errors"] before returning what it has, and the generated
# program prints each one behind this marker.
SCRAPE_ERROR_MARKER = "jobspy error: "
SCRAPE_STDERR_WARNINGS = (SCRAPE_ERROR_MARKER,)


def build_site_scrape_code(
    site: str,
    keywords: str,
    location: str,
    results_wanted: int,
    hours_old: int,
    radius_miles: int,
    resolved_country_indeed: str,
    google_search_term: str,
    selected_proxy: str | None,
) -> str:
    return (
        jobspy_import_prelude()
        + "import json\n"
        "import inspect\n"
        "from jobspy import scrape_jobs\n"
        f"site_name={site!r}\n"
        "supported_sites=set()\n"
        "try:\n"
        "    from jobspy import Site as _JobSpySite\n"
        "    members=getattr(_JobSpySite, '__members__', {})\n"
        "    supported_sites={str(name).lower() for name in members.keys()}\n"
        "except Exception:\n"
        "    supported_sites=set()\n"
        "\nif supported_sites and site_name not in supported_sites:\n"
        "    print('[]')\n"
        "    raise SystemExit(0)\n"
        "params=set(inspect.signature(scrape_jobs).parameters)\n"
        f"kwargs=dict(site_name=[site_name], search_term={keywords!r}, location={location!r}, results_wanted={max(1, results_wanted)})\n"
        f"if 'hours_old' in params: kwargs['hours_old']={max(1, hours_old)}\n"
        f"if 'distance' in params and site_name not in {DISTANCE_UNSUPPORTED_SITES!r}: kwargs['distance']={max(1, radius_miles)}\n"
        f"if 'country_indeed' in params and site_name in {{'indeed', 'glassdoor', 'seek'}}: kwargs['country_indeed']={resolved_country_indeed!r}\n"
        f"if 'google_search_term' in params and site_name == 'google': kwargs['google_search_term']={google_search_term!r}\n"
        f"selected_proxy={selected_proxy!r}\n"
        "if selected_proxy:\n"
        "    if 'proxies' in params: kwargs['proxies']=[selected_proxy]\n"
        "    elif 'proxy' in params: kwargs['proxy']=selected_proxy\n"
        "\njobs=scrape_jobs(**kwargs)\n"
        "for _board, _error in ((getattr(jobs, 'attrs', None) or {}).get('errors') or {}).items():\n"
        f"    print({SCRAPE_ERROR_MARKER!r} + str(_board) + ': ' + str(_error), file=_sys.stderr)\n"
        "rows=[] if jobs is None else jobs.to_dict('records')\n"
        "print(json.dumps(rows, ensure_ascii=True, default=str))\n"
    )


def run_site_scrape_subprocess(python_executable: Path, site: str, code: str) -> list[dict[str, Any]]:
    rows, note = site_scrape_subprocess(python_executable, site, code)
    if note:
        print(note)
    return rows


def site_scrape_subprocess(python_executable: Path, site: str, code: str) -> tuple[list[dict[str, Any]], str]:
    """The rows, and what went wrong if anything did (timeout, crash, or the
    stderr line of a search cut short), for a caller that must tell a refused
    request from an empty search (scripts/platform_canary.py)."""
    # Below normal priority: up to twelve of these run at once, each a fresh
    # interpreter importing pandas, and they were contending on equal terms
    # with the event loop and with interactive commands.
    cmd, extra = platform_support.low_priority_popen_args([str(python_executable), "-c", code])
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_SCRAPE_TIMEOUT,
            check=False,
            **extra,
        )
    except subprocess.TimeoutExpired:
        return [], f"Job site '{site}' timed out after {SUBPROCESS_SCRAPE_TIMEOUT}s; skipping variant"
    if proc.returncode != 0:
        stderr_lines = [line.strip() for line in (proc.stderr or "").splitlines() if line.strip()]
        return [], f"Job site '{site}' failed: {stderr_lines[-1]}" if stderr_lines else ""
    # A throttled JobSpy search ends early and still exits 0, so a 429 on page
    # three is indistinguishable from a three-page window unless it is said.
    warning = next(
        (line.strip() for line in (proc.stderr or "").splitlines() if any(m in line for m in SCRAPE_STDERR_WARNINGS)),
        None,
    )
    note = f"Job site '{site}' cut short: {warning[:300]}" if warning else ""

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return [], note

    try:
        rows = json.loads(lines[-1])
    except Exception:
        return [], note
    if not isinstance(rows, list):
        return [], note
    return [row for row in rows if isinstance(row, dict)], note


#: A word as postings write company names: "EQ Bank", "AT&T", "McKesson",
#: "Super.com", "Procter & Gamble" ("&" is its own word, and squashes to nothing).
_NAME_WORD = re.compile(r"[A-Za-z0-9]+(?:[.'’&-][A-Za-z0-9]+)*|&")
_SLUG_NAMES: dict[str, str] = {}
_SLUG_NAMES_LOCK = threading.Lock()
_SLUG_NAMES_CAP = 50_000


def _name_in_text(key: str, texts: tuple[str, ...]) -> str:
    """The way the posting itself writes the name *key* squashes to, or "".

    "capitalone" is "Capital One" in Capital One's own postings, "eqbank" is
    "EQ Bank", "mckesson" "McKesson". A run of up to six words whose letters
    and digits alone spell the key is the name; a run with no capital is a URL
    or an e-mail address ("careers@capitalone.com"), not how anyone writes it.
    The spelling seen most often wins, and an ALL-CAPS heading loses a tie.
    """
    seen: dict[str, int] = {}
    for text in texts:
        if not text:
            continue
        words = list(_NAME_WORD.finditer(text[:6000]))
        squashed = [re.sub(r"[^a-z0-9]", "", w.group().lower()) for w in words]
        for start, first in enumerate(squashed):
            if not first or not key.startswith(first):
                continue
            spelled = first
            for end in range(start, min(start + 6, len(words))):
                if end > start:
                    spelled += squashed[end]
                    if not key.startswith(spelled):
                        break
                if spelled == key:
                    name = text[words[start].start():words[end].end()]
                    if any(ch.isupper() for ch in name) and "\n" not in name:
                        name = " ".join(name.split())
                        seen[name] = seen.get(name, 0) + 1
                    break
    if not seen:
        return ""
    return max(seen, key=lambda name: (seen[name], not name.isupper(), -len(name)))


def _ats_employer(platform: str, company: str, name: Any = "") -> str:
    """The employer an ATS tenant is known by, or "".

    In order: the name the scrape found on the row (*name*), the name recorded
    for the tenant (services.company_names), and -- for a board that put its
    careers-page title in `company` itself, as Paylocity's ModuleTitle does --
    that title cleaned ("Carelink Career Page" -> "Carelink"). Not an ATS
    platform, or nothing known: "".
    """
    from services.ats_service import ATS_PLATFORMS

    company = str(company or "").strip()
    if platform not in ATS_PLATFORMS or not company:
        return ""
    from services.company_names import company_names

    names = company_names()
    found = names.cleaner.clean(name) if name else ""
    found = found or names.lookup(platform, company)
    # Spaces only: a camel-case slug ("BoschGroup") is still a slug, and the
    # text search below spells it better than the slug itself.
    if not found and any(ch.isspace() for ch in company):
        found = names.cleaner.clean(company)
    return found


def _readable_company(company: str, *texts: str, platform: str = "", name: Any = "") -> str:
    """Company name for the "Site/Company" label.

    ATS boards give the tenant slug ("capitalone", "trench-group"), where
    LinkedIn and Indeed give the name ("Capital One"). The slug is looked for
    in the posting's own text (*texts*: description, title), which spells the
    employer the way the employer does; a name found once is remembered for
    the same slug's postings that carry no description. Otherwise the slug's
    hyphens are opened up and it is titlecased.

    A name that already reads as one must be left exactly alone: blanket
    .replace("-", " ").title() turned "CaptiveAire - Region 114 Western PA"
    into "Captiveaire   Region 114 Western Pa" -- three spaces where the dash
    was, and the casing of both "CaptiveAire" and "PA" destroyed. A slug has
    no whitespace and no capitals of its own, so that is the only shape that
    gets rewritten. An Oracle tenant's "slug" is its host
    ("eodr.fa.us2.oraclecloud.com"), which names no employer at all: "" --
    unless *platform* says it is an ATS row and its employer is known, which is
    asked first (_ats_employer).
    """
    company = company.strip()
    employer = _ats_employer(platform, company, name) if platform else ""
    if employer:
        return employer
    if not company or any(ch.isspace() for ch in company) or not company.islower():
        return company
    if re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+){2,}", company):
        return ""
    key = re.sub(r"[^a-z0-9]", "", company)
    with _SLUG_NAMES_LOCK:
        known = _SLUG_NAMES.get(key)
    if known:
        return known
    name = _name_in_text(key, texts) if key else ""
    if name:
        with _SLUG_NAMES_LOCK:
            if len(_SLUG_NAMES) >= _SLUG_NAMES_CAP:
                _SLUG_NAMES.clear()
            _SLUG_NAMES[key] = name
        return name
    return company.replace("-", " ").replace("_", " ").title()


def shape_job_item(row: dict[str, Any], source: str) -> dict[str, Any]:
    title = fix_text_encoding(row.get("title") or "(job)")
    company = fix_text_encoding(row.get("company") or "").strip()
    raw_location = fix_text_encoding(row.get("location") or "").strip()
    from services.location_norm import normalize_location, repeats_location
    from services.places import fold as places_fold
    location_text = normalize_location(raw_location)
    source_sites = collect_job_sites(row)
    source_label = site_labels_for_sites(source_sites)
    _company_lower = company.lower().replace("-", " ").replace("_", " ").strip()
    # A placeholder company is one naming the board this row actually came from
    # ("LinkedIn" on a LinkedIn posting). Testing against every known board
    # instead treats real employers as placeholders -- Google, Lever, Greenhouse,
    # Ashby and Workday are all job boards AND companies that post their own
    # jobs, and a Google internship listed on LinkedIn lost its name entirely.
    _own_sites = {s.lower().replace("_", " ") for s in source_sites}
    _own_sites |= {JOBSPY_SITE_LABELS.get(s, "").lower() for s in source_sites}
    _is_job_board_name = bool(_company_lower) and _company_lower in _own_sites
    # Every source -- ATS boards and JobSpy sites alike -- labels as "Site/Company"
    # so listings read the same regardless of where they came from.
    # The name as the employer writes it, not the ATS tenant slug; "" for a
    # tenant whose slug names no employer (an Oracle host), which then shows
    # nowhere rather than as "eodr.fa.us2.oraclecloud.com" in the title.
    platform = str(row.get("_source_site") or (source_sites[0] if source_sites else "")).lower()
    employer = (
        _ats_employer(platform, company, row.get("company_name"))
        if company and not _is_job_board_name else ""
    )
    shown_company = employer or (
        _readable_company(company, str(row.get("description") or ""), title)
        if company and not _is_job_board_name else ""
    )
    _company_in_label = bool(shown_company and source_sites)
    if _company_in_label:
        source_label = f"{source_label}/{shown_company}"
    # The parenthetical is the location; the company belongs in the label. It
    # stays here only when the label could not carry it, and a "company" that is
    # just the board's own name is dropped rather than repeated next to the city.
    _keep_company = bool(shown_company) and not _company_in_label

    # A trailing parenthetical that is the location or the company again would
    # print twice once the location is appended. Anything else is the title's.
    m_trailing = re.search(r"\s*\(([^)]+)\)\s*$", title)
    if m_trailing:
        inside = m_trailing.group(1).strip()
        if repeats_location(inside, raw_location) or (
            company and places_fold(inside) in {places_fold(company), places_fold(shown_company)}
        ):
            title = title[:m_trailing.start()].strip()

    _suffix_parts = [shown_company, location_text] if _keep_company else [location_text]
    suffix = ", ".join(part for part in _suffix_parts if part)
    if suffix:
        title = f"{title} ({suffix})"

    title = SPACE_PATTERN.sub(' ', title).strip()
    # "Engineer , Platform" -> "Engineer, Platform". Not "." -- ".NET" is a word.
    title = re.sub(r"\s+([,;:])", r"\1", title)

    link = canonicalize_job_link(str(row.get("job_url") or row.get("url") or row.get("job_url_direct") or source)) or source
    item = {
        "title": title[:300],
        "link": link,
        "source_url": source,
        "type": "job",
        "site": source_sites[0] if source_sites else None,
        "sites": source_sites,
        "site_label": source_label,
    }
    # Real fields, not only folded into the title: the archive stores this dict
    # verbatim, and job_match._display_fields had to recover them by splitting
    # the title at the first comma only because they were missing.
    # Not _is_job_board_name: "LinkedIn" as the company would reach the archive
    # and let job_match._job_identity collapse unrelated postings that share it.
    if company and not _is_job_board_name:
        item["company"] = company
    # The employer beside the slug, so the archived item keeps it and later
    # readers (job_match, the MCP tools) need not look it up again.
    if employer:
        item["company_name"] = employer
    if location_text:
        item["location"] = location_text
    # Carry the posting date the scraper extracted. Without this the watcher
    # path stamps today's date on archive (manager.py: `if not
    # _item.get("date_posted")`), so a listing Lever says was created in March
    # is archived as posted today. The background ATS loop archives raw rows and
    # keeps the real date, so the archive ends up holding two populations with
    # different date semantics -- and merge_data._collides keys repost detection
    # on exactly this field, so a genuine repost and a first sighting become
    # indistinguishable.
    posted = str(row.get("date_posted") or "").strip()
    if posted:
        item["date_posted"] = posted
    raw_description = str(row.get("description") or row.get("snippet") or row.get("summary") or row.get("job_description") or "")
    # Whole: the gate judges the posting's content pieces (SEMANTIC_CONTENT_KEY),
    # and a 2200-character head of a posting is mostly its company intro.
    description = normalize_description_text(raw_description, max_chars=len(raw_description))
    if description:
        item["description"] = description
    contact_emails = [str(value).strip() for value in row.get("contact_emails", []) if str(value).strip()]
    contact_phones = [str(value).strip() for value in row.get("contact_phones", []) if str(value).strip()]
    if contact_emails:
        item["contact_emails"] = contact_emails
    if contact_phones:
        item["contact_phones"] = contact_phones
    apply_link = str(row.get("apply_link") or "").strip()
    if apply_link:
        item["apply_link"] = apply_link
    return item


# ZipRecruiter sits behind a Cloudflare WAF that fingerprints the TLS/JA3
# handshake, not just headers or JS behaviour. Playwright-driven Chromium was
# refused with a 403 "Just a moment..." interstitial on EVERY configuration
# tried -- headless and headful, with and without webdriver/UA stealth patches
# -- so the browser implementation that used to live here could not return a
# row under any circumstance. curl_cffi replays a real browser's TLS
# fingerprint and clears the WAF without launching a browser at all, which
# also takes this scraper back out of browser_service's dispatch gate.
ZIPRECRUITER_HOME_URL = "https://www.ziprecruiter.com/"
ZIPRECRUITER_SEARCH_URL = "https://www.ziprecruiter.com/jobs-search"
# Verified against the live WAF, 3 consecutive requests each. Note that the
# bare "chrome" alias tracks curl_cffi's NEWEST fingerprint and that is exactly
# the one Cloudflare refuses (0/3 success, vs 3/3 for each target below).
# Do not "modernize" these to the bare alias. Rotating across three engines
# also absorbs the occasional single-fingerprint block.
ZIPRECRUITER_IMPERSONATIONS = ("chrome124", "firefox133", "safari")

# Which of the above last cleared the WAF, so the next fetch starts there.
#
# The order above is a fixed preference, and the WAF's is not: measured
# 2026-09-06, chrome124 now draws a 403 on every attempt while safari clears
# 3/3 -- the reverse of what the comment above recorded when it was written.
# Nothing was broken by that, because the rotation still reached a working
# fingerprint, but every page of every search paid a doomed request plus a
# backoff sleep first, and each page repeats it.
#
# Remembering the winner keeps the rotation exactly as it is -- still three
# engines, still in the same order once the remembered one is tried -- while
# making the common case one request instead of two. It also means the next
# time the WAF's preference moves, this follows it without an edit, which a
# reordered tuple would not.
_ziprecruiter_last_good: str | None = None
_ziprecruiter_last_good_lock = threading.Lock()


def _ziprecruiter_impersonation_order() -> tuple[str, ...]:
    """Configured order, with the last fingerprint that worked moved first."""
    with _ziprecruiter_last_good_lock:
        good = _ziprecruiter_last_good
    if not good or good not in ZIPRECRUITER_IMPERSONATIONS:
        return ZIPRECRUITER_IMPERSONATIONS
    return (good, *(i for i in ZIPRECRUITER_IMPERSONATIONS if i != good))


def _note_ziprecruiter_impersonation(impersonate: str) -> None:
    global _ziprecruiter_last_good
    with _ziprecruiter_last_good_lock:
        _ziprecruiter_last_good = impersonate
ZIPRECRUITER_RESULTS_PER_PAGE = 20
ZIPRECRUITER_MAX_PAGES = 5


def parse_ziprecruiter_search_html(html: str, fallback_location: str = "") -> list[dict[str, Any]]:
    """Turn one ZipRecruiter search page into job rows."""
    items = ziprecruiter_page.ld_json_items(html)
    if not items:
        return []
    metadata = ziprecruiter_page.job_metadata(html, [item["job_url"] for item in items])
    details = ziprecruiter_page.card_details(html)
    # Card enrichment is positional, so it is only trustworthy when every
    # ItemList entry has exactly one card. A mismatch (sponsored slots, partial
    # render) would silently attach the wrong company to a job, which is worse
    # than shipping the row without one. The redesigned page renders no cards
    # this reads at all; the jid-keyed metadata above is what carries it.
    aligned = details if len(details) == len(items) else []

    rows: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        detail = aligned[index] if index < len(aligned) else {}
        jid = ziprecruiter_page.JID_RE.search(item["job_url"])
        meta = metadata.get(jid.group(1), {}) if jid else {}
        company = (
            meta.get("company") or detail.get("company")
            or ziprecruiter_page.slug_company(item["job_url"])
        )
        location = meta.get("location") or detail.get("location") or ""
        row = {
            "title": fix_text_encoding(item["title"]),
            "company": fix_text_encoding(company or ""),
            "location": fix_text_encoding(location) or fallback_location,
            "job_url": item["job_url"],
            "_source_site": "zip_recruiter",
            "_source_sites": ["zip_recruiter"],
        }
        if meta.get("date_posted"):
            row["date_posted"] = meta["date_posted"]
        rows.append(row)
    return rows


def _ziprecruiter_fetch_page(
    params: dict[str, Any],
    proxy_pool: list[str],
    cursor: int,
) -> str | None:
    """Fetch one search page, rotating TLS fingerprints until one clears."""
    from curl_cffi import requests as curl_requests

    order = _ziprecruiter_impersonation_order()
    last_attempt = len(order) - 1
    for attempt, impersonate in enumerate(order):
        proxy = pick_proxy(proxy_pool, cursor + attempt)
        proxies: ProxySpec | None = {"http": proxy, "https": proxy} if proxy else None
        try:
            # Names come from a configured list; curl_cffi rejects an unknown one at runtime.
            session = curl_requests.Session(impersonate=cast("BrowserTypeLiteral", impersonate))
            # The homepage hands out the __cf_bm clearance cookie that the
            # search route expects; without it the first search request is
            # noticeably more likely to draw a challenge.
            try:
                session.get(ZIPRECRUITER_HOME_URL, timeout=20, proxies=proxies)
            except Exception:
                pass
            response = session.get(
                ZIPRECRUITER_SEARCH_URL, params=params, timeout=30, proxies=proxies
            )
            if response.status_code == 200:
                _note_ziprecruiter_impersonation(impersonate)
                return response.content.decode("utf-8", "replace")
            print(f"[ziprecruiter] {impersonate} -> HTTP {response.status_code}")
        except Exception as exc:
            print(f"[ziprecruiter] {impersonate} request failed: {exc}")
        if attempt < last_attempt:
            time.sleep(retry_backoff_delay(attempt))
    return None


def scrape_ziprecruiter_postings(
    keywords: str,
    location: str,
    results_wanted: int = 20,
    hours_old: int = 168,
    radius_miles: int = 25,
) -> list[dict[str, Any]]:
    """Scrape ZipRecruiter search results over its Cloudflare-fronted HTML.

    Returns [] when curl_cffi is unavailable or every fingerprint is refused.
    """
    try:
        import curl_cffi  # noqa: F401
    except Exception:
        print("[ziprecruiter] curl_cffi is not installed; skipping")
        return []

    proxy_pool = parse_proxy_pool(os.getenv("JOBSPY_PROXIES"))
    target = max(1, int(results_wanted or 1))
    max_pages = min(
        ZIPRECRUITER_MAX_PAGES,
        -(-target // ZIPRECRUITER_RESULTS_PER_PAGE),
    )

    base_params: dict[str, Any] = {"search": keywords, "location": location}
    if radius_miles:
        base_params["radius"] = max(1, int(radius_miles))
    if hours_old:
        # ZipRecruiter's filter is day-granular, so hours are converted UP to
        # whole days: a 30h window must ask for 2 days or the 24-30h postings
        # never arrive. The requested window is then narrowed back to the exact
        # hour below, against each posting's real timestamp.
        base_params["days"] = max(1, min(30, -(-int(hours_old) // 24)))

    rows: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for page in range(1, max_pages + 1):
        params = dict(base_params)
        if page > 1:
            params["page"] = page
        html = _ziprecruiter_fetch_page(params, proxy_pool, page)
        if not html:
            break
        page_rows = parse_ziprecruiter_search_html(html, location)
        if not page_rows:
            break
        for row in page_rows:
            if row["job_url"] in seen_urls:
                continue
            seen_urls.add(row["job_url"])
            # Exact-hour trim of the day-granular window. Rows whose timestamp
            # could not be recovered carry no date_posted and are kept, matching
            # _posting_age_ok's treatment of dateless rows elsewhere.
            if hours_old and not _posting_age_ok(row, int(hours_old)):
                continue
            rows.append(row)
            if len(rows) >= target:
                return rows
    return rows


# Cross-channel scrape dedup: two channels watching the SAME criteria used to
# run the identical external scrape independently every cycle (per-channel
# watcher tasks have no coordination). Results are cached by the full scrape
# criteria — deliberately EXCLUDING source_url, which is per-channel labeling
# applied after the cache — for just under the 60s minimum refresh interval.
# A per-key in-flight lock makes a simultaneous second caller wait for the
# first scrape's result instead of duplicating it.
# Stretched with the scrape budget above: if a scrape takes longer than this
# TTL the cache can never hit, and every channel re-runs the identical scrape --
# exactly the duplication this cache exists to prevent. On slow hardware a
# fixed 55s is the cliff that triggers it.
JOB_SCRAPE_CACHE_TTL_SECONDS = capacity.timeout(55.0)
_scrape_cache: dict[tuple, tuple[float, list[dict[str, Any]]]] = {}
_scrape_cache_lock = threading.Lock()
_scrape_key_locks: dict[tuple, threading.Lock] = {}


# orphan-ok: test-isolation reset for module-global state, like
# ats_service.clear_dead_slugs. Production has a TTL for this
# (JOB_SCRAPE_CACHE_TTL_SECONDS) and never needs to drop the cache wholesale.
def clear_job_scrape_cache() -> None:
    with _scrape_cache_lock:
        _scrape_cache.clear()
        _scrape_key_locks.clear()


def archived_ats_rows(
    requested_ats: set[str],
    location: str,
    hours_old: int | None,
    today: date | None = None,
    radius_miles: float = 0,
) -> tuple[list[dict[str, Any]], int, int]:
    """ATS postings the fleet already archived that suit one channel's search.

    Returns ``(rows, days_read, postings_scanned)``.

    Rows are filtered as they stream past rather than after loading: a day is
    50-60k postings, ~800MB once parsed, and this keeps a handful of them.
    Loading first held two whole days (~1.6GB) per channel scrape, several
    scrapes at once, and left the bot committed at 12GB.

    Only age and location are checked here. The field is the semantic
    filter's job (channel_semantic_filter): a title-word gate kept
    "Marketing Intern" out of a civil feed but also "Mechanical Intern" out
    of a mechanical one and "Analytical Chemist" out of chemistry. After the
    role filter a channel has tens of rows per cycle (measured 2026-11-09:
    0-65), so the model can afford to judge them all.
    """
    from services.ats_service import _matches_location
    from services.jba import day_index
    from services.jba.merge_data import iter_daily_log, load_rows_by_id

    # The archive files a posting under its UTC date (merge_data's
    # _today_str). The local date skipped the newest UTC day every evening
    # and read a day older than the window needed instead.
    today = today or datetime.now(timezone.utc).date()
    # Read enough archive days to cover the channel's own freshness window.
    # A hardcoded (0, 1) capped every channel at 48h no matter what it asked
    # for -- hours_old=72 silently became 48, and the rows were dropped before
    # _posting_age_ok ever saw them, so the setting looked honoured while two
    # thirds of its range was unreachable. The extra day covers the lag
    # between a job being posted and the cycle that scrapes it writing that
    # day's log.
    span = max(2, -(-int(hours_old or 0) // 24) + 1)
    now = datetime.now(timezone.utc)
    seen_keys: set[int] = set()
    rows: list[dict[str, Any]] = []
    location_ok: dict[str, bool] = {}

    def _keep(key: int | None, site: Any, row_location: str, posted: str) -> bool:
        if key is None or key in seen_keys:
            return False
        seen_keys.add(key)
        if site not in requested_ats:
            return False
        # Cheapest first: age is a date compare; location costs ~120us a
        # row, so each distinct location string is resolved once.
        # No window (None) keeps every age, as _posting_age_ok always did.
        if hours_old is not None and not _date_posted_ok(posted, hours_old, now):
            return False
        if row_location not in location_ok:
            location_ok[row_location] = _matches_location(row_location, location, radius_miles)
        return location_ok[row_location]

    for delta in range(span):
        day = (today - timedelta(days=delta)).strftime("%Y-%m-%d")
        # The live week: filter the shared slim index, then parse only the
        # rows this channel keeps (see services.jba.day_index for why).
        entries = day_index.day_entries(day, today)
        if entries is not None:
            wanted = [
                row_id for row_id, key, site, row_location, posted in entries
                if _keep(key, site, row_location, posted)
            ]
            # Back into the day's scraped_at order, the order the stream gave
            # and the one dedupe_job_rows downstream was written against.
            kept = load_rows_by_id(wanted)
            kept.sort(key=lambda row: str(row.get("scraped_at") or ""))
            rows.extend(kept)
            continue
        # A zipped day: stream it as before.
        for row in iter_daily_log(day):
            if _keep(
                day_index.row_key(row),
                row.get("_source_site"),
                str(row.get("location") or ""),
                str(row.get("date_posted") or "").strip(),
            ):
                rows.append(row)
    return rows, span, len(seen_keys)


def scrape_job_postings(
    site_names: list[str],
    keywords: str,
    location: str,
    configured_python_exe: str | None = None,
    hours_old: int = 168,
    results_wanted: int = 20,
    radius_miles: int = 25,
    country_indeed: str = "USA",
    source_url: str | None = None,
    allow_repeats: bool = False,
) -> list[dict[str, Any]]:
    if site_names:
        normalized_sites = normalize_requested_sites(site_names, configured_python_exe)
    else:
        normalized_sites = all_supported_job_sites(configured_python_exe)

    if not normalized_sites:
        return []

    asked_for_all = not site_names or any(str(s).strip().lower() == "all" for s in site_names)
    if asked_for_all:
        from services.jba import geo_priority

        country = geo_priority.country_of(location)
        kept = sites_serving(normalized_sites, country)
        if len(kept) != len(normalized_sites):
            dropped = [site for site in normalized_sites if site not in kept]
            print(
                f"[jobs] {location!r} is in {country}; not asking "
                f"{', '.join(dropped)} (single-region boards)"
            )
            normalized_sites = kept

    cache_key = (
        tuple(normalized_sites),
        keywords,
        location,
        hours_old,
        results_wanted,
        radius_miles,
        country_indeed,
        allow_repeats,
    )
    with _scrape_cache_lock:
        key_lock = _scrape_key_locks.setdefault(cache_key, threading.Lock())
    with key_lock:
        now = time.monotonic()
        with _scrape_cache_lock:
            hit = _scrape_cache.get(cache_key)
        if hit is not None and now - hit[0] <= JOB_SCRAPE_CACHE_TTL_SECONDS:
            filtered_rows = [dict(row) for row in hit[1]]
        else:
            filtered_rows = _scrape_filtered_rows_uncached(
                normalized_sites,
                keywords,
                location,
                configured_python_exe,
                hours_old,
                results_wanted,
                radius_miles,
                country_indeed,
                allow_repeats=allow_repeats,
            )
            with _scrape_cache_lock:
                _scrape_cache[cache_key] = (time.monotonic(), [dict(row) for row in filtered_rows])
                # Opportunistic purge keeps the dict bounded to live criteria.
                # The per-key locks stay: an expired key is exactly the one a
                # thread may be re-scraping under its lock right now, and a
                # popped lock lets the next caller start a second scrape beside
                # it. There is one lock per distinct criteria, so they stay few.
                expired = [
                    k for k, (ts, _) in _scrape_cache.items()
                    if time.monotonic() - ts > JOB_SCRAPE_CACHE_TTL_SECONDS
                ]
                for k in expired:
                    _scrape_cache.pop(k, None)

    if not filtered_rows:
        return []
    from services.ats_service import ATS_PLATFORMS as _ats_platforms

    _ats_names = set(_ats_platforms)
    source = source_url or f"jobspy:{','.join(normalized_sites)}"
    ats_rows = [r for r in filtered_rows if r.get("_source_site") in _ats_names]
    non_ats_rows = [r for r in filtered_rows if r.get("_source_site") not in _ats_names]
    return [shape_job_item(row, source) for row in non_ats_rows + ats_rows]


def _scrape_filtered_rows_uncached(
    normalized_sites: list[str],
    keywords: str,
    location: str,
    configured_python_exe: str | None,
    hours_old: int,
    results_wanted: int,
    radius_miles: int,
    country_indeed: str,
    allow_repeats: bool = False,
) -> list[dict[str, Any]]:

    raw: list[dict[str, Any]] = []
    target_count = max(1, results_wanted)

    from concurrent.futures import ThreadPoolExecutor, as_completed as _as_completed

    scrape_tasks: list[Any] = []

    if "zip_recruiter" in normalized_sites:
        def _ziprec_task():
            with _site_scrape_slot("zip_recruiter") as acquired:
                if not acquired:
                    print("Skipping zip_recruiter: concurrency limit reached")
                    return []
                return scrape_ziprecruiter_postings(
                    keywords, location, target_count,
                    hours_old=hours_old, radius_miles=radius_miles,
                )
        scrape_tasks.append(_ziprec_task)

    from services.ats_service import ATS_PLATFORMS as _ATS_PLATFORMS
    requested_ats = {s for s in normalized_sites if s in _ATS_PLATFORMS}
    if requested_ats:
        try:
            cached_rows, span, scanned = archived_ats_rows(
                requested_ats, location, hours_old, radius_miles=radius_miles)
            if cached_rows:
                raw.extend(cached_rows)
                print(f"[jba-log] {len(cached_rows)} ATS jobs from {span}-day window ({scanned} total)")
        except Exception as exc:
            print(f"[jba-log] Failed to read daily log: {exc}")

    from services.ats_service import ATS_PLATFORMS as _ATS_PLATS_SET
    _ats_names = set(_ATS_PLATS_SET)

    jobspy_sites = [site for site in normalized_sites if site not in custom_scraper_sites()]
    python_executable = jobspy_python_executable(configured_python_exe)
    if jobspy_sites and python_executable is not None:
        resolved_country_indeed = normalize_indeed_country(country_indeed, location)
        proxy_pool = parse_proxy_pool(os.getenv("JOBSPY_PROXIES"))
        keyword_variants = build_keyword_variants(keywords)
        for site_idx, site in enumerate(jobspy_sites):
            for variant_index, keyword_variant in enumerate(keyword_variants):
                def _make_jobspy_task(si=site_idx, s=site, vi=variant_index, kv=keyword_variant):
                    def _task():
                        with _site_scrape_slot(s) as acquired:
                            if not acquired:
                                print(f"Skipping {s}: concurrency limit reached")
                                return []
                            proxy = pick_proxy(proxy_pool, si)
                            code = build_site_scrape_code(
                                site=s, keywords=kv, location=location,
                                results_wanted=site_scrape_depth(s, results_wanted), hours_old=hours_old,
                                radius_miles=radius_miles,
                                resolved_country_indeed=resolved_country_indeed,
                                google_search_term=build_google_search_term(kv, location, hours_old),
                                selected_proxy=proxy,
                            )
                            rows = run_site_scrape_subprocess(python_executable, s, code)
                            for row in rows:
                                row.setdefault("_source_site", s)
                                row.setdefault("_source_sites", [s])
                                row.setdefault("_search_variant", kv)
                                row.setdefault("_search_variant_index", vi)
                            return rows
                    return _task
                scrape_tasks.append(_make_jobspy_task())

    if scrape_tasks:
        # Capped, not len(scrape_tasks): sites x keyword-variants used to size
        # this pool unbounded (dozens of threads, each possibly a JobSpy
        # subprocess). This nested pool is invisible to PriorityWorkScheduler's
        # worker accounting (the caller occupies ONE scheduler slot), so the
        # cap is what keeps the hidden concurrency honest.
        # Each task is a DIFFERENT site, so widening this adds parallel sites
        # rather than more requests per site -- a local resource cost, hence an
        # explicit `maximum` that lets it grow on bigger hardware.
        pool_size = min(capacity.workers(6, minimum=2, maximum=12), len(scrape_tasks))
        with ThreadPoolExecutor(max_workers=pool_size) as executor:
            futures = [executor.submit(t) for t in scrape_tasks]
            for future in _as_completed(futures):
                try:
                    raw.extend(future.result())
                except Exception as exc:
                    print(f"Scrape task error: {exc}")

    if not raw:
        return []

    deduped_rows = dedupe_job_rows(raw, allow_repeats=allow_repeats)
    return filter_rows_by_region(deduped_rows, location=location, radius_miles=radius_miles)


def scrape_job_descriptions_from_all_sites(
    keywords: str,
    location: str,
    site_names: list[str] | None = None,
    configured_python_exe: str | None = None,
    hours_old: int = 168,
    results_per_site: int = 5,
    max_descriptions: int = 60,
    radius_miles: int = 25,
    country_indeed: str = "AUTO",
) -> list[dict[str, Any]]:
    """Scrape job descriptions across all supported sites, including Indeed.

    Returns one normalized record per posting with source metadata and a compact
    description payload suitable for downstream summarization/resume tailoring.
    """
    if site_names:
        sites = normalize_requested_sites(site_names, configured_python_exe)
    else:
        sites = all_supported_job_sites(configured_python_exe)
    target_per_site = max(1, int(results_per_site))
    max_total = max(1, int(max_descriptions))

    descriptions: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for site in sites:
        if len(descriptions) >= max_total:
            break

        site_items = scrape_job_postings(
            site_names=[site],
            keywords=keywords,
            location=location,
            configured_python_exe=configured_python_exe,
            hours_old=hours_old,
            results_wanted=target_per_site,
            radius_miles=radius_miles,
            country_indeed=country_indeed,
        )

        for item in site_items:
            posting_url = canonicalize_job_link(str(item.get("link") or item.get("source_url") or ""))
            title = fix_text_encoding(item.get("title") or "Job Posting")
            dedupe_key = posting_url or f"{site}|{normalize_job_text(title)}"
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)

            description_raw = compact_job_description(
                posting_url=posting_url or str(item.get("link") or ""),
                title=title,
                site=site,
                row=item,
                detail_text=item.get("description"),
            )

            entry: dict[str, Any] = {
                "site": site,
                "site_label": JOBSPY_SITE_LABELS.get(site, site.replace("_", " ").title()),
                "title": title,
                "link": posting_url or str(item.get("link") or ""),
                "description": description_raw,
            }

            source_sites = collect_job_sites(item)
            if source_sites:
                entry["sites"] = source_sites
            apply_link = str(item.get("apply_link") or "").strip()
            if apply_link:
                entry["apply_link"] = apply_link

            descriptions.append(entry)
            if len(descriptions) >= max_total:
                break

    return descriptions


def scrape_jobs_from_board_url(url: str, configured_python_exe: str | None = None, max_items: int = 20) -> list[dict[str, Any]]:
    site = job_site_from_url(url)
    if not site:
        return []

    query = parse_qs(urlparse(url).query)
    term = first_query_value(query, "q", "keywords", default="python developer")
    location = first_query_value(query, "l", "location", default="United States")
    radius_raw = (query.get("radius") or query.get("distance") or query.get("rd") or ["25"])[0]
    try:
        radius_miles = max(1, int(str(radius_raw).strip()))
    except ValueError:
        radius_miles = 25
    return scrape_job_postings(
        site_names=[site],
        keywords=term,
        location=location,
        configured_python_exe=configured_python_exe,
        results_wanted=max_items,
        radius_miles=radius_miles,
        source_url=url,
    )


_IMPLIED_INTERN_TERMS = frozenset({"intern", "interns", "internship", "internships", "co-op", "co-ops", "coop", "coops"})
_IMPLIED_NEW_GRAD = re.compile(r"\bnew\s+grad(?:uate)?s?\b")


def effective_role_filters(keywords: str, role_filters: list[str]) -> list[str]:
    """The channel's role filters, or the level its keywords name when it set none.

    "physics intern" with no role filter means internships: the title gate
    treats level words as no evidence of the field, so the level has to be
    held somewhere. Only unambiguous words count -- "senior" (senior living),
    "lead" (lead generation), "entry" (data entry), "junior" (Junior
    Kindergarten), "staff" (Staff Accountant) would all misfire. A quoted
    phrase is a field term, never a level.
    """
    if role_filters:
        return list(role_filters)
    text = str(keywords or "").lower()
    unquoted = re.sub(r'"[^"]*"', " ", text)
    implied: list[str] = []
    if any(tok in _IMPLIED_INTERN_TERMS for tok in unquoted.split()):
        implied.append("internship")
    if _IMPLIED_NEW_GRAD.search(unquoted):
        implied.append("entry")
    return implied


def matches_role_filters(
    title: str, role_filters: list[str], description: str = "", employment_type: str = ""
) -> bool:
    """Does this posting satisfy the channel's role filter?

    Two passes, unioned with safety guards. The level pass asks job_level.classify,
    which reads the term ("Winter 2027"), student placement markers, and the platform's
    own employment_type. If job_level classified the posting as STAFF/SENIOR or as a
    program-role override, a naive keyword match (e.g. "intern" in "Senior Intern Program Manager")
    is blocked from leaking into the student feed.
    """
    if not role_filters:
        return True

    verdict = None
    try:
        from services import job_level

        if job_level.matches_role_filter(title, role_filters, description, employment_type):
            return True
        verdict = job_level.classify(title, description=description, employment_type=employment_type)
    except Exception:
        pass

    # Safety guard: if job_level explicitly classified as STAFF/SENIOR or has conflict/program-role,
    # do NOT allow substring keyword "intern" to match.
    if verdict is not None:
        wanted_early = any(r in ("internship", "entry") for r in role_filters)
        try:
            from services import job_level as _jl
            if wanted_early and (verdict.level in (_jl.SENIOR, _jl.STAFF) or verdict.conflict):
                return False
        except Exception:
            pass

    import re as _re
    normalized = title.lower()
    keyword_map = {
        "internship": ["intern", "internship", "co-op", "coop", "student"],
        "entry": ["entry", "entry-level", "new grad", "graduate", "fresher"],
        "junior": ["junior", "jr"],
        "mid": ["mid", "intermediate"],
        "senior": ["senior", "sr", "lead", "staff", "principal"],
    }
    for role in role_filters:
        for keyword in keyword_map.get(role, []):
            if _re.search(r'\b' + _re.escape(keyword) + r'\b', normalized):
                if role == "internship" and _re.search(r'\b(?:program\s+manager|recruiter|director|lead|affairs)\b', normalized):
                    continue
                if role == "senior" and "lead generation" in normalized:
                    continue
                return True
    return False


def matches_exclusion_terms(job_data: dict[str, Any], exclusion_terms: list[str]) -> bool:
    """Check if job matches any exclusion terms (regex-based filter).

    Returns True if job should be EXCLUDED (matches exclusion terms).
    Searches in title and company name.

    A term matches only as a whole term: "AI" excludes "AI Intern" but not
    "Maintenance", "Stagiaire" or "Hitachi Rail", which an unanchored search
    silently dropped. A term that is not a valid regex is matched literally,
    under the same rule. An unescaped "+" is always literal: in a job term it
    means "C++" or "5+ years", and since Python 3.11 "c++" compiles as a
    possessive "c+" that matches a bare "C".
    """
    if not exclusion_terms:
        return False

    title = str(job_data.get("title") or "").lower()
    company = str(job_data.get("company") or "").lower()
    searchable = f"{title} {company}"

    for term in exclusion_terms:
        term = str(term).strip()
        if not term:
            continue

        body = re.sub(r"(?<!\\)\+", r"\\+", term)
        # Lookarounds, not \b: \b needs a word character at the term's edge,
        # so "c++" or "(contract)" could never match under it. The validity
        # check is on the wrapped pattern: a term can compile alone and not
        # inside the wrapper ("(?i)ai", whose global flag is no longer first).
        try:
            pattern = re.compile(rf"(?<!\w)(?:{body})(?!\w)", re.IGNORECASE)
        except re.error:
            pattern = re.compile(rf"(?<!\w)(?:{re.escape(term)})(?!\w)", re.IGNORECASE)
        if pattern.search(searchable):
            return True

    return False


def configure_job_service(config: Any) -> None:
    """Push settings.toml values (via AppConfig) into this module's globals.
    Call once from app.py after load_config().
    """
    global SEMANTIC_PLUGIN_ENABLED, SEMANTIC_PLUGIN_MODEL_NAME, SEMANTIC_PLUGIN_THRESHOLD, SEMANTIC_MATCH_TARGET
    global SEMANTIC_DESCRIPTION_CHAR_LIMIT, SEMANTIC_DEFAULT_DIMENSION
    global DEDUP_MAX_FIFO_FILES, DEDUP_MAX_ENTRIES_PER_FILE, DEDUP_MONTHS_THRESHOLD, DEDUP_JOB_WINDOW_DAYS
    global DEDUP_CROSS_PLATFORM_WINDOW_DAYS, DEDUP_SEEN_LINKS_CAP
    global HTTP_REQUEST_TIMEOUT, SUBPROCESS_SCRAPE_TIMEOUT
    global SITE_CONCURRENCY_LIMIT, SITE_SEMAPHORE_TIMEOUT

    SEMANTIC_PLUGIN_ENABLED = bool(getattr(config, "semantic_enabled", SEMANTIC_PLUGIN_ENABLED))
    SEMANTIC_PLUGIN_MODEL_NAME = str(getattr(config, "semantic_model", SEMANTIC_PLUGIN_MODEL_NAME))
    SEMANTIC_PLUGIN_THRESHOLD = float(getattr(config, "semantic_threshold", SEMANTIC_PLUGIN_THRESHOLD))
    SEMANTIC_MATCH_TARGET = str(getattr(config, "semantic_match_target", SEMANTIC_MATCH_TARGET)).strip().lower()
    SEMANTIC_DESCRIPTION_CHAR_LIMIT = int(getattr(config, "semantic_description_char_limit", SEMANTIC_DESCRIPTION_CHAR_LIMIT))
    SEMANTIC_DEFAULT_DIMENSION = int(getattr(config, "semantic_dimension", SEMANTIC_DEFAULT_DIMENSION))
    DEDUP_MAX_FIFO_FILES = int(getattr(config, "dedup_max_fifo_files", DEDUP_MAX_FIFO_FILES))
    DEDUP_MAX_ENTRIES_PER_FILE = int(getattr(config, "dedup_max_entries_per_file", DEDUP_MAX_ENTRIES_PER_FILE))
    DEDUP_MONTHS_THRESHOLD = int(getattr(config, "dedup_months_threshold", DEDUP_MONTHS_THRESHOLD))
    DEDUP_JOB_WINDOW_DAYS = int(getattr(config, "dedup_job_window_days", DEDUP_JOB_WINDOW_DAYS))
    DEDUP_CROSS_PLATFORM_WINDOW_DAYS = int(
        getattr(config, "dedup_cross_platform_window_days", DEDUP_CROSS_PLATFORM_WINDOW_DAYS)
    )
    # Scaled down on small hosts: this set is held per watched channel, and the
    # send path builds a second canonicalized copy each cycle, so the configured
    # value is really "memory per channel". Down-only -- a bigger box gains
    # nothing user-visible from remembering more links.
    DEDUP_SEEN_LINKS_CAP = capacity.scaled_cap(
        int(getattr(config, "dedup_seen_links_cap", DEDUP_SEEN_LINKS_CAP)), minimum=5_000
    )
    HTTP_REQUEST_TIMEOUT = int(getattr(config, "http_timeout_seconds", HTTP_REQUEST_TIMEOUT))
    # Stretched on slow hardware: this kills a JobSpy subprocess mid-flight, so
    # a budget that is generous on the reference box loses ALL results from a
    # site on a Pi rather than merely some.
    SUBPROCESS_SCRAPE_TIMEOUT = int(capacity.timeout(
        int(getattr(config, "subprocess_scrape_timeout_seconds", SUBPROCESS_SCRAPE_TIMEOUT))
    ))
    SITE_CONCURRENCY_LIMIT = int(getattr(config, "site_concurrency_limit", SITE_CONCURRENCY_LIMIT))
    SITE_SEMAPHORE_TIMEOUT = int(getattr(config, "site_semaphore_timeout_seconds", SITE_SEMAPHORE_TIMEOUT))
    with _site_semaphores_lock:
        _site_semaphores.clear()
    # Clear cached model so it re-loads with updated settings if needed
    load_semantic_plugin_model.cache_clear()
    semantic_plugin_available.cache_clear()


# nomic-embed-text-v1.5 is ~550 MB of weights and the torch runtime around it
# more. On a 1 GB VPS that is the difference between the bot running and the
# OOM killer taking it, so below this the semantic path stays off and
# matching falls back to keywords.
SEMANTIC_MIN_MEMORY_GB: float = 2.0


def _semantic_uses_nomic() -> bool:
    """The engine serves every configured model except an explicit legacy one."""
    from services.semantic.legacy import legacy_minilm_enabled

    return "nomic" in SEMANTIC_PLUGIN_MODEL_NAME.lower() or not legacy_minilm_enabled()


@lru_cache(maxsize=1)
def semantic_plugin_available() -> bool:
    """Whether this interpreter could run the model -- checked without importing it.

    find_spec, not import: importing torch here costs seconds and hundreds of
    MB on hosts that then decide not to use it. The verdict is printed once
    (the cache) so a bot on an interpreter without torch says so at startup
    instead of silently watching with the filter off.
    """
    if not SEMANTIC_PLUGIN_ENABLED:
        return False
    if not capacity.can_afford(SEMANTIC_MIN_MEMORY_GB):
        print(
            f"Semantic matching disabled: needs ~{SEMANTIC_MIN_MEMORY_GB:g}GB, "
            f"host has {capacity.describe()}. Falling back to keyword matching."
        )
        return False
    import importlib.util

    def _present(name: str) -> bool:
        # Already imported counts; find_spec raises on a module with no spec.
        if name in sys.modules:
            return True
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            return False

    missing = [name for name in ("torch", "sentence_transformers") if not _present(name)]
    if missing:
        print(
            f"Semantic matching disabled: {', '.join(missing)} not installed for "
            f"{sys.executable}. Install requirements-semantic.txt for this interpreter."
        )
        return False
    return True


@lru_cache(maxsize=1)
def load_semantic_plugin_model() -> Any | None:
    if not semantic_plugin_available():
        return None
    # Before the import: the tokenizers' thread pool is sized at import time.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if _semantic_uses_nomic():
        if "nomic" not in SEMANTIC_PLUGIN_MODEL_NAME.lower():
            print(
                f"Semantic model {SEMANTIC_PLUGIN_MODEL_NAME!r} ignored: nomic-embed-text-v1.5 is the "
                "only supported model (set SEMANTIC_LEGACY_MINILM=1 to load another)."
            )
        try:
            from services.semantic.engine import get_semantic_engine

            engine = get_semantic_engine()
            engine.set_inference_threads(semantic_inference_threads())
            try:
                engine.set_global_default_dimension(SEMANTIC_DEFAULT_DIMENSION)
            except ValueError as exc:
                print(f"semantic.dimension ignored: {exc}")
            if engine.available():
                return engine
            print(f"Semantic plugin disabled: {engine.unavailable_reason()}")
        except Exception as exc:
            print(f"Semantic plugin disabled (engine failed): {exc}")
        return None
    # Legacy: a plain SentenceTransformer by name, only under the explicit flag.
    _bound_inference_threads()
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(SEMANTIC_PLUGIN_MODEL_NAME)
    except Exception as exc:
        print(f"Semantic plugin disabled (model load failed): {exc}")
        return None


def _bound_inference_threads() -> None:
    """Cap torch's intra-op pool; a missing or odd torch must not cost the model."""
    try:
        import torch

        torch.set_num_threads(semantic_inference_threads())
    except Exception:
        pass


def _is_engine(model: Any) -> bool:
    return hasattr(model, "score_resume_fit")


def _encode_query_and_docs(model: Any, query: str, docs: list[str], batch_size: int = 32) -> list[Any] | None:
    """[query_vec, *doc_vecs], unit length, from whichever model is loaded.

    The engine gets nomic's asymmetric retrieval prefixes and the watcher
    width; a legacy SentenceTransformer gets the old symmetric encode.
    """
    if _is_engine(model):
        q = model.encode(query, dim=SEMANTIC_WATCHER_DIM, task_type="search_query")
        d = model.encode(docs, dim=SEMANTIC_WATCHER_DIM, task_type="search_document", batch_size=batch_size)
        if q is None or d is None:
            return None
        return [q, *d]
    return list(model.encode([query, *docs], normalize_embeddings=True, batch_size=batch_size))


def semantic_title_text(job_data: dict[str, Any]) -> str:
    """The posting's own title, without the " (Company, Location)" shape_job_item appends.

    The suffix is the same for every job at one employer or in one city, so it
    pulls unrelated postings together and says nothing about the field."""
    title = str(job_data.get("title") or "").strip()
    location = str(job_data.get("location") or "").strip()
    m = re.search(r"\s*\(([^()]*)\)\s*$", title)
    if m and location and m.group(1).strip().endswith(location):
        title = title[:m.start()].strip()
    return title


def semantic_query_text(keywords: str) -> str:
    """What the semantic filter compares postings against: the channel's field, nothing else.

    The old query was "keywords | location | role", e.g. '"civil engineer"
    intern | Canada | internship'. Three of its four parts are the same for
    every posting the channel sees -- the location and level filters already
    passed them -- so they dominated the embedding: "UX Designer Intern"
    scored 0.72 against it and "Engineering Co-op - Water" 0.63. Without them
    (and without level words in the keywords) the same channel's good and
    junk posts separate (hand-judged posts, 2026-11-09: AUC 0.37 -> 1.00).
    Level words are kept only when the keywords are nothing else.
    """
    from services.ats_service import _KEYWORD_LEVEL_WORDS

    tokens = [(q or u).strip() for q, u in re.findall(r'"([^"]+)"|(\S+)', str(keywords or ""))]
    tokens = [t for t in tokens if t]
    field = [t for t in tokens if t.lower() not in _KEYWORD_LEVEL_WORDS]
    return ", ".join(dict.fromkeys(field or tokens))



def semantic_similarity_score(text_a: str, text_b: str) -> float:
    """Cosine of text_a (as the query) against text_b (as the document); 1.0 when no model."""
    return semantic_similarity_score_max([text_b], text_a)


def semantic_similarity_score_max(texts: list[str], search_text: str) -> float:
    """Best cosine of any of `texts` against the search text, in one encode."""
    if not texts:
        return 0.0
    model = load_semantic_plugin_model()
    if model is None:
        return 1.0
    try:
        with _SEMANTIC_INFERENCE_LOCK:
            vecs = _encode_query_and_docs(model, search_text, list(texts))
        if vecs is None:
            return 1.0
        query = vecs[0]
        return max(float(sum(x * y for x, y in zip(row, query))) for row in vecs[1:])
    except Exception as exc:
        print(f"Semantic plugin scoring failed: {exc}")
        return 1.0


def _semantic_candidate_texts(job_data: dict[str, Any]) -> list[str] | None:
    """The texts an item is judged on, the best one counting; None when it carries nothing to judge.

    The title, without the company and location, and the description.
    Splitting the title on " - " into extra candidates helped the old
    composite query; against the field alone it scored slightly worse
    (benchmark 2026-11-09, mean per-query AUC 0.918 -> 0.919 without it)
    for twice the encodes. "title | description" as a third text gained
    nothing either.
    """
    title = semantic_title_text(job_data)
    texts = [title] if title else []
    if SEMANTIC_MATCH_TARGET != "title":
        # The duty/requirement pieces when a caller reduced the posting to them
        # (the watcher does, board_descriptions.attach_content); else the
        # posting as it came. Whole either way: no character cap.
        text = str(
            job_data.get(SEMANTIC_CONTENT_KEY)
            or job_data.get("description") or job_data.get("snippet") or job_data.get("summary") or job_data.get("job_description")
            or ""
        )
        description = normalize_description_text(text, max_chars=len(text))
        if description:
            texts.append(description)
    return texts or None


def matches_search_parameters_semantic(
    job_data: dict[str, Any],
    keywords: str,
    threshold: float | None = None,
) -> bool:
    """One item's verdict. The watcher judges a whole batch at once through
    semantic_filter_items; this remains for callers with a single item."""
    return bool(semantic_filter_items([job_data], keywords, threshold=threshold))


def semantic_filter_items(
    items: list[dict[str, Any]],
    keywords: str,
    *,
    threshold: float | Callable[[dict[str, Any]], float] | None = None,
) -> list[dict[str, Any]]:
    """The items whose best candidate text scores at least their threshold
    against the channel's field (semantic_query_text) -- judged in one model
    call for the whole batch. Location and level are not part of the query:
    the cheap filters already settled them.

    Per item, the old path encoded the search text again and the item's
    texts with it: for thirty candidates, thirty model calls, thirty
    re-encodings of the same query, and thirty chances to queue behind the
    other channel doing the same. Now the query is encoded once, every
    candidate's texts go in the same batch, and cosine is a dot product over
    normalised embeddings. Items with nothing to judge are kept, as before:
    no evidence is not evidence against.

    `threshold` may be a number or a callable of the item, so a caller can
    hold different sources to different bars without a second pass. Each
    kept item gets its score under "semantic_score" for anyone ranking later.
    """
    items = list(items)
    search_text = semantic_query_text(keywords)
    if not items or not search_text:
        return items

    texts: list[str] = [search_text]
    spans: list[tuple[int, int] | None] = []
    for item in items:
        candidates = _semantic_candidate_texts(item)
        if not candidates:
            spans.append(None)
            continue
        start = len(texts)
        texts.extend(candidates)
        spans.append((start, len(texts)))
    if len(texts) == 1:
        return items

    model = load_semantic_plugin_model()
    if model is None:
        return items
    try:
        # Sized before the lock is taken: it reads the host's memory, which is
        # no business of the one call at a time this lock exists to enforce.
        batch = semantic_encode_batch()
        with _SEMANTIC_INFERENCE_LOCK:
            embeddings = _encode_query_and_docs(model, texts[0], texts[1:], batch_size=batch)
        if embeddings is None:
            return items
        # Normalised, so cosine is the dot product. Spelled out rather than
        # through numpy: it is thirty rows of 768 floats, and numpy is a
        # dependency of the optional model rather than of this module.
        query = list(embeddings[0])
        scores = [float(sum(x * y for x, y in zip(row, query))) for row in embeddings[1:]]
    except Exception as exc:
        print(f"Semantic plugin scoring failed: {exc}")
        return items

    kept: list[dict[str, Any]] = []
    for item, span in zip(items, spans):
        if span is None:
            kept.append(item)
            continue
        best = max(scores[span[0] - 1: span[1] - 1])
        if callable(threshold):
            bar = float(threshold(item))
        else:
            bar = SEMANTIC_PLUGIN_THRESHOLD if threshold is None else float(threshold)
        item["semantic_score"] = round(best, 4)
        if best >= bar:
            item[SEMANTIC_VECTOR_KEY] = _posting_vector(embeddings[span[0]:span[1]])
            kept.append(item)
    return kept


def _posting_vector(rows: Any) -> array:
    """normalize(title + content): the one vector a kept posting is remembered
    by (services.feedback compares it with the posts people reacted to)."""
    total = [0.0] * len(rows[0])
    for row in rows:
        for i, x in enumerate(row):
            total[i] += float(x)
    norm = math.sqrt(sum(x * x for x in total)) or 1.0
    return array("f", (x / norm for x in total))


def semantic_vector_space(model: Any) -> str:
    """The space SEMANTIC_VECTOR_KEY vectors live in: vectors of two spaces never mix."""
    return f"{'nomic-embed-text-v1.5' if _is_engine(model) else 'legacy-minilm'}@{SEMANTIC_WATCHER_DIM}"


# ---------------------------------------------------------------------------
# A job channel's filter chain
# ---------------------------------------------------------------------------
# The job watcher runs these on every scrape, and anything that wants to say
# what a channel would post (the MCP server's pipeline dry run) runs the same
# functions, so the two cannot drift apart.

def _finite_float(value: Any, default: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def channel_prefilter(
    items: list[dict[str, Any]], settings: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """A channel's cheap filters in the watcher's order: role filters,
    exclusion terms, then location. Returns the survivors and how many
    each stage dropped, keyed "role", "exclusion" and "location".

    None of them asks about the field; channel_semantic_filter does, for
    ATS rows and board results alike."""
    keywords = str(settings.get("keywords") or "")
    role_filters = effective_role_filters(keywords, list(settings.get("role_filters") or []))
    exclusion_terms = list(settings.get("exclusion_terms") or [])
    target_loc = str(settings.get("location") or "")
    radius_miles = int(settings.get("radius_miles") or 0)
    dropped: dict[str, int] = {}

    kept = [
        item for item in items
        if matches_role_filters(
            str(item.get("title", "")),
            role_filters,
            description=str(item.get("description", "")),
            employment_type=str(item.get("employment_type", "")),
        )
    ]
    dropped["role"] = len(items) - len(kept)

    before = len(kept)
    kept = [item for item in kept if not matches_exclusion_terms(item, exclusion_terms)]
    dropped["exclusion"] = before - len(kept)

    before = len(kept)
    if target_loc:
        kept = [
            item for item in kept
            if matches_channel_location(str(item.get("location") or ""), target_loc, radius_miles)
        ]
    dropped["location"] = before - len(kept)
    return kept, dropped


def channel_misfit(job: dict[str, Any], settings: dict[str, Any], now: datetime | None = None) -> str:
    """Why a job the channel already posted no longer fits it under its
    current settings, "" while it still does: past the posting-age window
    (hours_old, read as the watcher reads it), or outside the role, exclusion
    or location filters (channel_prefilter). The semantic gate is not asked
    again: it costs a model call, and the posting it passed has not changed."""
    hours_old = int(settings.get("hours_old") or 72)
    if not _posting_age_ok(job, hours_old, now):
        return f"older than the watcher's {hours_old}h window"
    _, dropped = channel_prefilter([job], settings)
    for stage, label in (("role", "role filters"), ("exclusion", "exclusion terms"), ("location", "location")):
        if dropped.get(stage):
            return f"outside the watcher's {label}"
    return ""


def channel_semantic_thresholds(settings: dict[str, Any]) -> tuple[float, float]:
    """(board threshold, ATS threshold). The ATS one falls back to the board one."""
    from services.semantic.thresholds import DEFAULT_SEMANTIC_THRESHOLD

    board = _finite_float(settings.get("semantic_threshold"), DEFAULT_SEMANTIC_THRESHOLD)
    return board, _finite_float(settings.get("ats_semantic_threshold"), board)


def channel_semantic_filter(items: list[dict[str, Any]], settings: dict[str, Any]) -> list[dict[str, Any]]:
    """The semantic gate, holding ATS postings to the channel's ATS threshold.

    Blocking (one model call) -- run it off the event loop."""
    from services.ats_service import ATS_PLATFORMS

    board, ats = channel_semantic_thresholds(settings)
    ats_set = set(ATS_PLATFORMS)
    return semantic_filter_items(
        items,
        str(settings.get("keywords") or ""),
        threshold=lambda item: ats if ats_set.intersection(item.get("sites") or []) else board,
    )


def seen_link_keys(links: Any) -> set[str]:
    """A channel's sent links as the keys item_link_key compares against."""
    return {canonicalize_job_link(str(link)) or str(link) for link in links if str(link).strip()}


def item_link_key(item: dict[str, Any]) -> str:
    """The key an item's link is deduplicated under; '' when it has none."""
    raw_link = str(item.get("link") or "").strip()
    return canonicalize_job_link(raw_link) or raw_link
