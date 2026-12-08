from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

# Hide the GPU before anything imports torch, so the model tests run on CPU.
# A CUDA context costs about 1 GB of committed memory that the process never
# gives back, and it takes VRAM from the live bot. Set CUDA_VISIBLE_DEVICES
# yourself to test on the GPU.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(autouse=True)
def _clear_jobspy_discovery_cache():
    """jobspy_python_executable is lru_cached in production; tests must not be.

    Caching it stopped every scrape re-probing `py -3.x` for an answer that
    cannot change while the process lives. The cost lands on tests: any test
    that asserts on the probe only sees it if it runs before the cache is warm,
    so test_port_wiring's Linux case warmed it and the Windows case beside it
    then asserted against a spawn list that stayed empty.

    Cleared here rather than in that one file, for the reason the fixture below
    gives: the protection must not depend on which file the next test lands in.
    """
    from services import job_service

    job_service.jobspy_python_executable.cache_clear()
    job_service.jobspy_runtime_metadata.cache_clear()
    yield
    job_service.jobspy_python_executable.cache_clear()
    job_service.jobspy_runtime_metadata.cache_clear()


@pytest.fixture(autouse=True)
def _isolate_resume_telemetry(tmp_path, monkeypatch):
    """Keep listing/cover telemetry and caches out of the real .resume_cache/.

    These are module-level absolute paths, and every writer swallows OSError, so
    a test that reaches one pollutes real state silently. That has already
    happened twice in this repo -- synthetic postings in the job archive
    (see _isolate_job_archive in test_watcher_dedup_resilience) and 7,442
    synthetic records in .interaction_events.log -- and .resume_cache/
    scrape_events.jsonl still carries 4 example.invalid lines from some earlier
    run. test_cover_letter.py isolates these, but a module-scoped fixture only
    protects that module; anything else reaching listing.py writes for real.

    Isolated here so the protection does not depend on which file the next test
    lands in. test_cover_letter.py's own fixture still applies on top -- it also
    stubs provider keys, which this deliberately does not touch.
    """
    try:
        import services.resumes.cover as cover_module
        import services.resumes.listing as listing_module
        import services.resumes.posting_scrape as posting_scrape
        import services.resumes.resume_writer as resume_writer
    except ImportError:
        yield
        return
    monkeypatch.setattr(resume_writer, "STRUCTURED_CACHE_ROOT", tmp_path / "resume_cache", raising=False)
    monkeypatch.setattr(resume_writer, "STRUCTURED_SELECTION_CACHE_DIR", tmp_path / "sel_cache", raising=False)
    monkeypatch.setattr(resume_writer, "STRUCTURED_TELEMETRY_PATH", tmp_path / "telemetry.jsonl", raising=False)
    monkeypatch.setattr(listing_module, "SCRAPE_TELEMETRY_PATH", tmp_path / "scrape.jsonl", raising=False)
    monkeypatch.setattr(posting_scrape, "SCRAPE_TELEMETRY_PATH", tmp_path / "scrape.jsonl", raising=False)
    monkeypatch.setattr(cover_module, "COVER_TELEMETRY_PATH", tmp_path / "cover.jsonl", raising=False)
    yield


@pytest.fixture(autouse=True)
def _isolate_archive_index(tmp_path, monkeypatch):
    """Keep the ATS archive index out of the real data/jba/jobs/.

    Every ATS scraper now consults archive_index before enriching a posting
    (ats_service._needs_enrichment), so any test that drives a scraper reaches
    the module-level index path -- the same archive_index.db the live bot
    builds and writes. Pointed at a tmp dir here, the index is empty, every
    synthetic posting reads as new, and nothing touches production state.
    test_archive_index.py's own fixtures still apply on top.
    """
    try:
        from services.jba import archive_index
    except ImportError:
        yield
        return
    jobs_dir = tmp_path / "jba_jobs"
    monkeypatch.setattr(archive_index, "_JOBS_DIR", jobs_dir, raising=False)
    monkeypatch.setattr(archive_index, "_INDEX_PATH", jobs_dir / "archive_index.db", raising=False)
    # The current week's sightings come from the live jobs.db, and a fixture
    # built from a real board (applicantpro job 4194127) is in it: the
    # prefilter dropped the fixture as "already archived" and a scraper test
    # returned nothing. The same path is what log_jobs writes, which is how
    # synthetic postings reached the real archive before.
    try:
        from services.jba import merge_data
        monkeypatch.setattr(merge_data, "_DB_PATH", jobs_dir / "jobs.db", raising=False)
    except ImportError:
        pass
    else:
        # Importing scripts/mcp_server (which collection does for the MCP
        # tests) swaps merge_data's connector for a read-only one for the
        # whole process, and a tmp jobs.db cannot be created through that:
        # every archive-writing test failed with "unable to open database
        # file" once an MCP test module was collected. Give them the real one.
        writable = getattr(sys.modules.get("mcp_server"), "_ARCHIVE_WRITABLE_GET_CONN", None)
        if writable is not None:
            monkeypatch.setattr(merge_data, "_get_conn", writable)
            if getattr(merge_data._local, "ro_path", None) is not None:
                merge_data._local.conn = merge_data._local.ro_path = None
    yield


@pytest.fixture(autouse=True)
def _isolate_description_cache(tmp_path, monkeypatch):
    """Keep fetched posting descriptions out of the real jobs.db.

    description_cache keeps its table in data/jba/jobs/jobs.db -- the live
    bot's archive, which nothing outside the bot may write -- and opens a
    writable connection there on first use. The job watcher reaches it for
    every board posting without a description (board_descriptions), as does
    job_match.enrich_descriptions, so it is pointed at a tmp file for every
    test, and the thread-local connection is dropped on both sides so no
    test inherits another's (or the real) handle.
    """
    try:
        from services.jba import description_cache
    except ImportError:
        yield
        return

    def _drop_conn() -> None:
        conn = getattr(description_cache._local, "conn", None)
        if conn is not None:
            conn.close()
        description_cache._local.conn = None

    _drop_conn()
    monkeypatch.setattr(description_cache, "_DB_PATH", tmp_path / "description_cache" / "jobs.db")
    yield
    _drop_conn()


@pytest.fixture(autouse=True)
def _no_board_description_fetches(monkeypatch):
    """No test fetches a real LinkedIn or Glassdoor posting.

    The job watcher asks board_descriptions for every board posting it is
    about to judge, and the live fetcher is a request to that board. Here it
    answers "nothing found", so watcher tests judge on titles as before; a
    test of the fetching passes its own fetcher.
    """
    try:
        from services import board_descriptions
    except ImportError:
        yield
        return
    monkeypatch.setattr(board_descriptions, "_default_fetcher", lambda: (lambda *args, **kwargs: None))
    # The piece filter loads the posting head; a test that wants it patches
    # _content_of back to _content_cached.
    monkeypatch.setattr(board_descriptions, "_content_of", lambda body: body)
    yield


@pytest.fixture(autouse=True)
def _isolate_feedback_store(tmp_path, monkeypatch):
    """Keep sent posts and reactions out of the real data/feedback/reactions.db:
    every job watcher send records one. The store opens a connection per call,
    so moving the path is all it takes."""
    try:
        from services import feedback_store
    except ImportError:
        yield
        return
    monkeypatch.setattr(feedback_store, "_DB_PATH", tmp_path / "feedback" / "reactions.db")
    yield


@pytest.fixture(autouse=True)
def _isolate_memory_soak(tmp_path, monkeypatch):
    """Keep the watchdog's memory samples out of the real logs/memory_soak.jsonl:
    a test's pid there would read as the latest bot run."""
    try:
        from services import memory_soak
    except ImportError:
        yield
        return
    monkeypatch.setattr(memory_soak, "SAMPLE_LOG", tmp_path / "logs" / "memory_soak.jsonl")
    yield


@pytest.fixture(autouse=True)
def _isolate_company_names(tmp_path):
    """Keep employer names out of the real data/company_names.json.

    Every ATS fan-out records names and flushes them, and the display reads
    them, so any scraper or shape_job_item test reaches the shared store. A
    fresh one per test also keeps a name one test recorded from labelling
    another test's rows.
    """
    try:
        from services import company_names as names_module
    except ImportError:
        yield
        return
    previous = names_module.use_company_names(
        names_module.CompanyNames(tmp_path / "company_names.json"))
    yield
    names_module.use_company_names(previous)


@pytest.fixture(autouse=True)
def _restore_company_list_cache():
    """Put back whatever company-list cache the test started with.

    load_company_lists caches its first answer for the life of the process. A
    test that points _JBA_DIR at a tmp fleet and loads it leaves that fake
    fleet cached after monkeypatch restores the path, and every later reader
    sees it: test_ats_fanout_deadline's real-fleet check failed whenever the
    shuffle ran it after test_company_list_cache. Restoring rather than
    clearing keeps the real fleet warm, so the tests that use it parse it once.
    """
    try:
        from services import ats_service
    except ImportError:
        yield
        return
    saved = ats_service._company_cache
    yield
    ats_service._company_cache = saved


@pytest.fixture(autouse=True)
def _isolate_interaction_event_log(tmp_path, monkeypatch):
    """Keep interaction telemetry out of the real .interaction_events.log.

    views.log_interaction_event appends to a path at the repo root -- the same
    file the live bot writes. The modal tests call it heavily, so before this
    fixture existed 7,442 of the file's 8,016 lines were synthetic
    ``channel_id=123`` records: 93% test noise buried the real interactions it
    exists to record.

    Autouse and in conftest rather than in one test module, because the writer
    is reachable from any test that builds a view or a modal, and the failure is
    silent -- log_interaction_event swallows every exception.
    """
    try:
        from ui import views
    except ImportError:
        yield
        return
    monkeypatch.setattr(views, "INTERACTION_EVENTS_PATH", tmp_path / "interaction_events.log")
    yield


@pytest.fixture(autouse=True)
def _no_real_chrome(monkeypatch):
    """No test starts the real Chrome.

    Starting it first kills every Chrome on chrome_profile_runtime, which is the
    live bot's browser, then rewrites that profile and launches over it. Suite
    runs did exactly that through the resume-listing fallback: the bot's
    browser was killed, the test's Chrome died with the test process, and the
    bot's fetches failed with "browser has been closed" until it restarted.
    Refusing here reads as "Chrome unavailable", which every caller handles. A
    test that needs a started browser patches _do_start or ensure_ready itself.
    """
    try:
        from services import browser_service
    except ImportError:
        yield
        return
    monkeypatch.setattr(browser_service, "_do_start", lambda *args, **kwargs: False)
    yield


@pytest.fixture(autouse=True)
def _reset_browser_and_reddit_globals():
    """Save/restore browser_service and reddit_service module globals so tests
    can freely monkeypatch executor/context/semaphore/breaker state without
    leaking it into other tests."""
    try:
        from services import browser_service
    except ImportError:
        browser_service = None
    try:
        from services import reddit_service
    except ImportError:
        reddit_service = None

    browser_names = (
        "_pw",
        "_context",
        "_executor",
        "_session_valid",
        "_last_session_check",
        "_last_resync_attempt",
        "_last_start_attempt",
        "_last_profile_path",
        "_primary_profile",
        "_runtime_profile",
        "_launched_profile",
        "_health_hook",
    )
    reddit_names = (
        "_playwright_consecutive_failures",
        "_playwright_breaker_open_until",
        "_ratelimit_until",
    )

    saved_browser = (
        {n: getattr(browser_service, n) for n in browser_names if hasattr(browser_service, n)}
        if browser_service
        else {}
    )
    saved_reddit = (
        {n: getattr(reddit_service, n) for n in reddit_names if hasattr(reddit_service, n)}
        if reddit_service
        else {}
    )

    yield

    for name, value in saved_browser.items():
        setattr(browser_service, name, value)
    if browser_service:
        browser_service._fetch_dispatch_semaphore = browser_service._PriorityDispatchGate()
    for name, value in saved_reddit.items():
        setattr(reddit_service, name, value)
    if reddit_service:
        reddit_service._playwright_call_gate = threading.BoundedSemaphore(
            value=reddit_service._PLAYWRIGHT_GATE_LIMIT
        )


@pytest.fixture(autouse=True)
def _shutdown_priority_work_schedulers(monkeypatch):
    """WatcherManager/CommandRouter fall back to constructing their own
    PriorityWorkScheduler when a test doesn't pass one explicitly, and every
    PriorityWorkScheduler() spins up max(4, cpu_count)+1 live daemon threads
    with no automatic cleanup. Left unchecked, a full test run leaks
    hundreds of never-joined threads. Track every instance created during
    the test and shut them down at teardown, waiting for the threads to
    actually exit. It does not change sizing, so tests that assert the real
    default worker count (e.g. test_uses_all_available_cpu_cores_by_default)
    are unaffected."""
    from services import priority_scheduler as _ps

    created: list[_ps.PriorityWorkScheduler] = []
    original_init = _ps.PriorityWorkScheduler.__init__

    def _tracked_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        created.append(self)

    monkeypatch.setattr(_ps.PriorityWorkScheduler, "__init__", _tracked_init)
    yield
    for scheduler in created:
        # wait=True, which this could not previously afford. The aging thread
        # used to sleep out its sweep interval before noticing shutdown, so a
        # join cost about a second per scheduler; it now waits on a stop event
        # and joins in under two milliseconds.
        #
        # Waiting matters: with wait=False a worker thread from one test is
        # still draining while the next test runs, and three separate files
        # (test_watcher_dedup_resilience, test_jobsettings_modal,
        # test_ats_scrape_scheduling) were failing intermittently under random
        # ordering on exactly the assertions a stray worker would disturb.
        scheduler.shutdown(wait=True)


@pytest.fixture(autouse=True)
def _no_dotenv_provider_keys(monkeypatch):
    """GeminiSettings(api_key=None) is NOT keyless: the provider chain falls
    back to real .env openrouter/groq keys, so any test that exhausts the
    fake gemini path would silently make live LLM calls. Tests that want the
    openrouter/groq path must set keys explicitly on their settings object.

    The DeepSeek key is paid (it heads the chain), so a leak here spends money."""
    try:
        from services.resumes import providers
    except ImportError:
        yield
        return
    monkeypatch.setattr(providers, "_openrouter_api_key", lambda: None)
    monkeypatch.setattr(providers, "_groq_api_key", lambda: None)
    monkeypatch.setattr(providers, "_nvidia_api_key", lambda: None)
    monkeypatch.setattr(providers, "_deepseek_api_key", lambda: None)
    yield


@pytest.fixture(autouse=True)
def _no_deployed_term_tagger(request, monkeypatch):
    """The JD-tool picker switches to the term tagger whenever
    posting_term_tagger.pt sits in models/posting_encoder, so every rules test
    would pass or fail on what is deployed. Outside test_posting_terms (which
    deploys its own copy into tmp_path) the rules picker is what is tested."""
    if request.module.__name__.endswith("test_posting_terms"):
        yield
        return
    try:
        from services.resumes import posting_terms
    except ImportError:
        yield
        return
    monkeypatch.setattr(posting_terms, "deployed_term_tagger", lambda: None)
    yield


@pytest.fixture(autouse=True)
def _clear_profile_catalog_cache():
    """load_structured_profile memoizes by file mtimes; tests that rewrite
    profile files in tmp_path must never see another test's parse."""
    try:
        from services.resumes import structured
    except ImportError:
        yield
        return
    structured._PROFILE_CATALOG_CACHE.clear()
    yield
    structured._PROFILE_CATALOG_CACHE.clear()


@pytest.fixture(autouse=True)
def _isolate_process_env():
    """load_config pushes every .env value into the real process environment
    (config.py's `os.environ.setdefault(k, v)`), and os.getenv is consulted
    before the parsed .env -- so one test's tmp_path .env silently wins for
    every test that runs after it. test_load_config_reads_groq_api_key read
    the *sibling* test's key whenever the shuffle put that sibling first.
    Snapshot and restore so config tests cannot contaminate each other.
    """
    import os as _os

    saved = dict(_os.environ)
    yield
    _os.environ.clear()
    _os.environ.update(saved)


# Skip reasons the semantic tests give when the nomic checkpoint or a trained
# head is missing. Locally that is a legitimate skip; on the CI job that
# installs the model it means the job silently tested nothing.
_MODEL_SKIP_MARKERS = ("unavailable", "not present in models/")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    import os

    if not report.skipped or not os.environ.get("REQUIRE_SEMANTIC_MODEL"):
        return
    reason = str(report.longrepr[-1]) if isinstance(report.longrepr, tuple) else str(report.longrepr)
    if any(marker in reason for marker in _MODEL_SKIP_MARKERS):
        report.outcome = "failed"
        report.longrepr = f"REQUIRE_SEMANTIC_MODEL is set, but the test skipped: {reason}"
