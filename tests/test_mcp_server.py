from __future__ import annotations

import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mcp_server


@pytest.fixture(autouse=True)
def _sandbox():
    # The state-changing tools write a throwaway copy, never the live bot's files.
    with mcp_server.sandboxed_runtime() as root:
        yield root


@pytest.fixture
def live_job_id():
    """A job id in the live jobs.db now. A fixed one stops existing once its
    week is archived out of the table."""
    job_id = mcp_server._newest_job_id(default=0)
    if not job_id:
        pytest.skip("live jobs.db has no rows")
    return job_id


@pytest.fixture
def archive_today():
    """Today's archive, seeded with the live archive's newest real postings.

    conftest points merge_data at an empty tmp jobs.db so no test touches the
    live one; the .bestjobs tools read through merge_data, so they need rows
    there. The live file is only ever opened read-only.
    """
    import sqlite3
    from services import job_match
    from services.jba import merge_data

    live = sqlite3.connect(f"file:{mcp_server.JOBS_DB_PATH}?mode=ro", uri=True)
    rows = live.execute("SELECT dedup_key, scraped_at, data FROM jobs ORDER BY id DESC LIMIT 600").fetchall()
    live.close()
    day = job_match.window_dates(1)[0]
    path = Path(merge_data._DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    merge_data._init_tables(conn)
    conn.executemany(
        "INSERT INTO jobs (date_key, dedup_key, scraped_at, data) VALUES (?, ?, ?, ?)",
        [(day, *row) for row in rows],
    )
    conn.commit()
    conn.close()
    return len(rows)


def test_mcp_server_metadata():
    assert mcp_server.mcp.name == "jobbot"
    assert mcp_server.READ_ONLY.read_only_hint is True
    assert mcp_server.READ_ONLY.destructive_hint is False


_SEARCH_CID = 222333444555666777


@pytest.fixture
def search_db(monkeypatch, _sandbox):
    """A sandbox jobs.db of raw archive rows dated today, ids in posting order,
    and a channel whose settings search_jobs can run."""
    import json
    import sqlite3
    from datetime import date

    mcp_server.BOT_STATE_PATH.write_text(json.dumps({"channel_job_settings": {str(_SEARCH_CID): {
        "enabled": True, "keywords": "firmware intern", "location": "Toronto",
        "role_filters": [], "exclusion_terms": ["embedded"],
    }}}), encoding="utf-8")
    rows = [  # (title, company, location, url, description)
        ("Firmware Intern", "Acme", "Toronto, ON, Canada", "https://boards.greenhouse.io/acme/jobs/1", ""),
        # "intern" inside "internal", and "firmware" once in the description:
        # a LIKE search over the JSON returned this for "firmware intern".
        ("Internal Audit Manager", "Acme", "Toronto, ON, Canada", "https://boards.greenhouse.io/acme/jobs/2",
         "Audits the firmware release process."),
        ("Senior Firmware Engineer", "Acme", "Toronto, ON, Canada", "https://boards.greenhouse.io/acme/jobs/3", ""),
        ("Firmware Intern", "Acme", "London, England", "https://boards.greenhouse.io/acme/jobs/4", ""),
        # Row 1 again from another board: one posting, two URLs.
        ("Firmware Intern", "Acme", "Toronto, ON, Canada", "https://jobs.lever.co/acme/5", ""),
        ("Embedded Firmware Intern", "Beta Corp", "Toronto, ON, Canada", "https://jobs.lever.co/beta/6", ""),
    ]
    db = _sandbox / "jobs.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE jobs (id INTEGER PRIMARY KEY, date_key TEXT, dedup_key TEXT, scraped_at TEXT, data TEXT)")
    today = date.today().isoformat()
    for i, (title, company, location, url, description) in enumerate(rows, 1):
        site = "greenhouse" if "greenhouse" in url else "lever"
        conn.execute("INSERT INTO jobs VALUES (?, ?, ?, ?, ?)", (i, today, url, f"{today}T00:00:00", json.dumps({
            "title": title, "company": company, "location": location, "job_url": url,
            "description": description, "_source_site": site, "_source_sites": [site],
        })))
    conn.commit()
    conn.close()
    monkeypatch.setattr(mcp_server, "JOBS_DB_PATH", db)
    return db


def test_search_jobs_runs_the_bots_filters_not_a_text_search(search_db):
    res = mcp_server.search_jobs(query="firmware intern", location="Toronto", days=1, semantic=False, format="json")
    assert res["scanned"] == 6
    # Each drop is the bot's own call: the scrapers' word match, then the
    # watcher's role filter ("intern" implies internship) and location, then dedupe.
    assert res["dropped"] == {"words": 1, "role": 1, "location": 1, "duplicate": 1}
    assert [job["id"] for job in res["jobs"]] == [6, 5]  # the newer copy of the duplicate stays
    assert all(job["score"] is None for job in res["jobs"])  # semantic=False scores nothing

    text = mcp_server.search_jobs(query="firmware intern", location="Toronto", days=1, semantic=False)
    headline = text.splitlines()[0]
    assert headline.endswith("-> 2 passed")
    assert all(f"-1 {stage}" in headline for stage in ("words", "role", "location", "duplicate"))
    assert "Internal Audit Manager" not in text
    # A list of terms coerces to one query.
    listed = mcp_server.search_jobs(query=["firmware", "intern"], location="Toronto", days="1", semantic=False)
    assert "-> 2 passed" in listed


def test_search_jobs_takes_a_channels_settings(search_db):
    res = mcp_server.search_jobs(channel_id=str(_SEARCH_CID), days=1, semantic=False, format="json")
    assert (res["keywords"], res["location"]) == ("firmware intern", "Toronto")
    # No typed query, so no word stage: the watcher judges the field by the model alone.
    # The channel's exclusion term drops the embedded posting.
    assert res["dropped"] == {"role": 2, "location": 1, "exclusion": 1, "duplicate": 1}
    assert [job["id"] for job in res["jobs"]] == [5]
    assert "error" in mcp_server.search_jobs(channel_id="999999999999999999", format="json")


def test_search_jobs_ranks_by_the_watchers_semantic_gate(search_db):
    from services import job_service

    res = mcp_server.search_jobs(query="firmware intern", location="Toronto", days=1, format="json")
    if res["dropped"].get("semantic") is None or all(job["score"] is None for job in res["jobs"]):
        pytest.skip("semantic model unavailable")
    board_threshold, _ = job_service.channel_semantic_thresholds({})
    scores = [job["score"] for job in res["jobs"]]
    assert res["passed"] + res["dropped"]["semantic"] == 2
    assert scores == sorted(scores, reverse=True)
    assert all(score >= board_threshold for score in scores)


def _ids(jobs):
    return [job["id"] for job in jobs]


def test_find_specific_job_uses_the_bots_matchers(search_db):
    # search_archives=False keeps the scan on the sandbox jobs.db, off the live zips.
    res = mcp_server.find_specific_job(query="firmware intern", location="Toronto",
                                       search_archives=False, limit=10, format="json")
    # Word match drops "Internal Audit", the internship role filter the senior
    # role, location the London one, dedupe the lever copy of row 1.
    assert _ids(res["jobs"]) == [1, 6]
    assert res["jobs"][0]["found_in"] == "jobs.db (id:1)"

    words = mcp_server.find_specific_job(query="intern", search_archives=False, limit=10, format="json")
    assert 2 not in _ids(words["jobs"])  # "intern" is not a word of "Internal"
    assert {1, 6} <= set(_ids(words["jobs"]))

    beta = mcp_server.find_specific_job(company="Beta", search_archives=False, limit=10, format="json")
    assert _ids(beta["jobs"]) == [6]


def test_find_specific_job_matches_a_link_as_the_bot_canonicalizes_it(search_db):
    res = mcp_server.find_specific_job(url="https://boards.greenhouse.io/acme/jobs/1?utm_source=linkedin",
                                       search_archives=False, format="json")
    assert _ids(res["jobs"]) == [1]
    miss = mcp_server.find_specific_job(url="https://boards.greenhouse.io/acme/jobs/99",
                                        search_archives=False, format="json")
    assert miss["matched_count"] == 0


def test_review_job_archives_inspects_jobs_db_days(search_db):
    from datetime import date

    res = mcp_server.review_job_archives(action="inspect", date_str=date.today().isoformat(),
                                         query="firmware intern", limit=10, format="json")
    assert res["days_in_range"] == 1
    ids = _ids(res["records"])
    assert 2 not in ids and 5 not in ids  # no word-fragment hit, no duplicate copy
    assert {1, 6} <= set(ids)
    assert all("description" not in record for record in res["records"])


def test_get_channel_health_shows_the_settings_the_bot_runs_on(search_db):
    from state.store import JOB_DEFAULTS

    res = mcp_server.get_channel_health(channel_id=str(_SEARCH_CID), format="json")
    settings = res["job_settings"]
    assert settings["keywords"] == "firmware intern"
    assert settings["exclusion_terms"] == ["embedded"]
    # Keys the channel never set come from the bot's defaults.
    unset = next(key for key in JOB_DEFAULTS if key not in ("keywords", "location", "enabled",
                                                            "role_filters", "exclusion_terms"))
    assert settings[unset] == JOB_DEFAULTS[unset]

    listing = mcp_server.get_channel_health(format="json")
    assert [row["channel_id"] for row in listing["channels"]] == [str(_SEARCH_CID)]


def test_get_reddit_config_reads_state_and_seen_files_as_the_watcher_does():
    import json

    cid = "999999999999999998"
    mcp_server.BOT_STATE_PATH.write_text(json.dumps({"channel_reddit_settings": {cid: {
        "enabled": True, "subreddit": "r/pics",
    }}}), encoding="utf-8")
    files = {f".reddit_seen_{cid}_pics.json": ["a", "b", "c"], f".reddit_seen_{cid}_aww.json": ["d"]}
    for name, ids in files.items():
        (mcp_server.RUNTIME_DIR / name).write_text(
            json.dumps({"seen_ids": ids, "seen_urls": []}), encoding="utf-8")

    res = mcp_server.get_reddit_config(channel_id=cid, format="json")
    assert res["configured"] is True
    assert res["settings"]["subreddits"] == ["pics"]  # the legacy key, migrated as the bot does
    assert "subreddit" not in res["settings"]
    assert res["seen_files"] == {name: len(ids) for name, ids in files.items()}
    assert res["seen_postings_count"] == 4


def test_get_job_details(live_job_id):
    res = mcp_server.get_job_details(job_id=live_job_id, max_chars=300, format="json")
    assert isinstance(res, dict)
    assert res.get("id") == live_job_id
    assert "description" in res


def test_archive_stats_counts_postings_as_the_watcher_dedupes_them(search_db):
    res = mcp_server.archive_stats(days=1, top=5, format="json")
    assert res["rows"] == 6
    # Row 5 is row 1 again from lever: one posting, which dedupe_job_rows merges
    # (a raw row count, or a count of distinct URLs, says 6).
    assert (res["total_jobs"], res["duplicates"]) == (5, 1)
    assert res["top_companies"] == {"Acme": 4, "Beta Corp": 1}
    assert res["by_source"] == {"greenhouse": 4, "lever": 1}
    assert res["rows_per_day"] == {res["dates_scanned"][0]: 6}
    assert res["with_description"] == 1


def test_score_job_finds_a_link_as_the_bot_canonicalizes_it(search_db):
    tracked = mcp_server.score_job(job_id="https://boards.greenhouse.io/acme/jobs/1?utm_source=linkedin",
                                   profile_key="example", format="json")
    assert tracked.get("job_id") == 1, tracked  # the tracking parameter is not part of the link
    assert mcp_server.score_job(job_id=3, profile_key="example", format="json")["title"] == "Senior Firmware Engineer"
    # A prefix of every row's URL: a substring search returned the first row.
    prefix = mcp_server.score_job(job_id="https://boards.greenhouse.io/acme/jobs/",
                                  profile_key="example", format="json")
    assert "not found" in prefix["error"]


def test_next_ats_rotation_batch_reads_the_cursor_file_as_the_scrape_loop_does():
    import json
    from watchers.manager import _ATS_ROTATION_STATE

    assert mcp_server.ATS_ROTATION_STATE == _ATS_ROTATION_STATE
    path = mcp_server.RUNTIME_DIR / _ATS_ROTATION_STATE
    path.write_text(json.dumps({"platforms": {
        "lever": {"cycle_wraps": 2, "updated_at": 200, "fanout": {"completed": 5, "submitted": 9}},
        "ashby": {"cycle_wraps": 1, "updated_at": 100},
    }}), encoding="utf-8")
    res = mcp_server.next_ats_rotation_batch(format="json")
    assert res["next_in_rotation"] == "ashby"
    assert [p["platform"] for p in res["platforms"]] == ["ashby", "lever"]
    assert mcp_server.next_ats_rotation_batch(platform="lever", format="json")["status"]["cycle_wraps"] == 2

    # ats_traversal.load_state reads a malformed file as empty, as the loop resumes from it.
    path.write_text(json.dumps({"platforms": ["lever"]}), encoding="utf-8")
    assert mcp_server.next_ats_rotation_batch(format="json")["total_platforms"] == 0


def test_get_bot_status_asks_the_launcher_whether_the_bot_is_up(tmp_path, monkeypatch):
    import json
    import os
    from services import platform_support
    from state.store import RuntimeStore

    run = mcp_server._launcher()
    lock = tmp_path / ".bot.lock"
    lock.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    monkeypatch.setattr(run, "OWNERSHIP_FILES", (lock, tmp_path / ".bot.pid"))
    monkeypatch.setattr(run, "LAST_START_FILE", tmp_path / ".last_start.txt")
    mcp_server.BOT_STATE_PATH.write_text(json.dumps({
        "channel_job_settings": {"1": {"enabled": True}, "2": {"enabled": False}, "3": {}},
        "channel_reddit_settings": {"4": {"enabled": True, "subreddit": "r/pics"}},
    }), encoding="utf-8")
    asked: list[int] = []
    real = RuntimeStore.get_job_settings
    monkeypatch.setattr(RuntimeStore, "get_job_settings", lambda self, cid: asked.append(cid) or real(self, cid))

    monkeypatch.setattr(platform_support, "process_cmdline", lambda pid, system=None: "python src/app.py")
    up = mcp_server.get_bot_status(format="json")
    assert (up["status"], up["pid"]) == ("running", os.getpid())
    assert (up["active_job_channels"], up["active_reddit_channels"]) == (1, 1)
    assert sorted(asked) == [1, 2, 3]  # counted through the store, defaults merged in

    # A live pid that is not app.py is a recycled pid: the launcher says no bot.
    monkeypatch.setattr(platform_support, "process_cmdline", lambda pid, system=None: "python -m pytest")
    assert mcp_server.get_bot_status(format="json")["status"] == "stopped"


def test_archive_stats_and_days():
    stats = mcp_server.archive_stats(days=1, top=5, format="json")
    assert isinstance(stats, dict)
    assert "total_jobs" in stats
    assert "by_source" in stats

    days = mcp_server.archive_days(count_recent=3, format="json")
    assert isinstance(days, dict)
    assert "total_days" in days
    assert "dates" in days


def test_bot_status():
    status = mcp_server.get_bot_status(format="json")
    assert isinstance(status, dict)
    assert "status" in status
    assert "active_job_channels" in status


def test_channel_config():
    summary = mcp_server.get_channel_config(kind="jobs", format="json")
    assert isinstance(summary, dict)
    assert "channels" in summary
    assert summary["total_channels"] > 0


def test_ats_coverage_and_lookup():
    cov = mcp_server.ats_coverage(format="json")
    assert isinstance(cov, dict)
    assert "platforms" in cov

    lookup = mcp_server.lookup_ats_company(query="spotify", limit=3, format="json")
    assert isinstance(lookup, dict)
    assert "matches" in lookup


def test_resume_profiles_and_matching():
    profiles = mcp_server.list_resume_profiles(format="json")
    assert isinstance(profiles, dict)
    assert "profiles" in profiles
    assert profiles["total_profiles"] > 0

    p_data = mcp_server.get_resume_profile("example", section="baseinfo", max_chars=200, format="json")
    assert isinstance(p_data, dict)
    assert "baseinfo" in p_data

    match_res = mcp_server.match_jobs_for_profile("example", window="day", limit=2, format="compact")
    assert isinstance(match_res, str)
    assert "matches for profile" in match_res


def test_match_jobs_for_profile_returns_what_bestjobs_prefilter_returns(archive_today):
    from services import job_match

    tool = mcp_server.match_jobs_for_profile("example", window="day", limit=5, format="json")
    bot = job_match.best_jobs(
        "example", window="day", limit=5, settings=None,
        cache_root=mcp_server.RESUMES_CACHE_PATH, enrich=False, use_neural_judge=False,
    )
    assert tool["scanned"] == bot.scanned > 0
    assert [(m["title"], m["url"]) for m in tool["matches"]] == [(m.job.title, m.job.link) for m in bot.matches]
    # The hand-built records this replaced read 'url'/'link' and lost every archive link.
    assert all(m["url"] for m in tool["matches"])


def test_discord_portal_and_messages():
    ch_list = mcp_server.list_discord_channels(format="json")
    assert isinstance(ch_list, dict)
    assert "channels" in ch_list

    msgs = mcp_server.get_channel_messages(channel_id="1482891850439458857", limit=2, format="compact")
    assert isinstance(msgs, str)
    assert "messages from channel" in msgs or "Error" not in msgs

    pins = mcp_server.get_channel_pins(channel_id="1482891850439458857", limit=2, format="compact")
    assert isinstance(pins, str)
    assert "pinned messages" in pins or "Error" not in pins


def test_argument_flexibility_coercion(live_job_id):
    # Prefix in job_id (search_jobs' coercion is in its own test)
    res2 = mcp_server.get_job_details(job_id=f"id:{live_job_id}", max_chars="400", format="json")
    assert isinstance(res2, dict)
    assert res2.get("id") == live_job_id

    # Channel name resolution instead of raw ID
    cfg = mcp_server.get_channel_config(channel_id="#ece-job-goon", format="json")
    assert isinstance(cfg, dict)
    # As text: past 2**53 a JavaScript client would round the number.
    assert cfg.get("channel_id") == "1482891850439458857"

    # Discord mention syntax in profile key
    p_data = mcp_server.get_resume_profile(profile_key="<@example>", section="info", format="json")
    assert isinstance(p_data, dict)
    assert "baseinfo" in p_data


def test_supported_sites_and_ats_tools():
    sites = mcp_server.all_supported_job_sites(format="json")
    assert isinstance(sites, dict)
    assert sites["total"] > 15
    assert "linkedin" in sites["sites"]

    refusal = mcp_server.refusal_report(format="json")
    assert isinstance(refusal, dict)
    assert "status" in refusal

    rot = mcp_server.next_ats_rotation_batch(format="json")
    assert isinstance(rot, dict)
    assert "total_platforms" in rot

    co_list = mcp_server.load_company_lists(platform="greenhouse", limit=5, format="json")
    assert isinstance(co_list, dict)
    assert len(co_list["companies"]) == 5


def test_score_job_and_pdf_audit(live_job_id):
    score = mcp_server.score_job(job_id=live_job_id, profile_key="example", format="compact")
    assert isinstance(score, str)
    assert "scored" in score

    score_dict = mcp_server.score_job(job_id=live_job_id, profile_key="example", format="json")
    assert isinstance(score_dict, dict)
    assert "total_score" in score_dict
    assert "components" in score_dict

    missing = mcp_server.score_job(job_id=1, profile_key="example", format="json")
    assert "not found" in missing["error"]

    pdf_res = mcp_server.audit_pdf_ats(profile_key="example", format="json")
    assert isinstance(pdf_res, dict)
    assert "status" in pdf_res
    assert pdf_res["status"] in ("ok", "flagged")


_READY = "2026-11-11T00:30:20 [browser] Chrome ready -- Reddit session valid (profile: C:\\bot\\chrome_profile_runtime)"
_CLOSED = ("2026-11-10T23:29:04 [browser] fetch_html failed: Page.goto: Target page, context or browser "
           "has been closed")


@pytest.mark.parametrize(("lines", "expected"), [
    # The bot's browser came up: what tonight's restart wrote.
    ([_CLOSED, _READY], (True, True, "2026-11-11T00:30:20")),
    # The test suite killed it after it was ready: what 2026-11-10 23:29 looked like.
    ([_READY, _CLOSED], (False, True, "2026-11-10T23:29:04")),
    (["2026-11-11T01:00:00 [browser] Chrome ready -- no Reddit session (profile: x)"],
     (True, False, "2026-11-11T01:00:00")),
    ([_READY, "2026-11-11T02:00:00 [browser] session probe: Reddit does not recognize the session -- session invalid"],
     (True, False, "2026-11-11T00:30:20")),
    # "Chrome not ready" must not read as "Chrome ready".
    ([_READY, "2026-11-11T03:00:00 [browser] Chrome not ready -- attempting (re)start"],
     (False, True, "2026-11-11T03:00:00")),
    (["2026-11-11T00:29:48 [browser] sync: IndexedDB/ -> OK"], (None, None, "")),
])
def test_browser_health_reads_the_bots_log_not_this_process(tmp_path, monkeypatch, lines, expected):
    """The browser runs in the bot; this server has none, so is_ready() here was always False."""
    (tmp_path / ".browser_service.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(mcp_server, "ROOT", tmp_path)

    health = mcp_server.get_browser_health(recent_lines=3, format="json")

    assert (health["is_ready"], health["session_valid"], health["state_since"]) == expected


def test_runtime_health_and_state_mutations():
    b_health = mcp_server.get_browser_health(recent_lines=3, format="json")
    assert isinstance(b_health, dict)
    assert "is_ready" in b_health

    c_health = mcp_server.get_channel_health(channel_id="ece-job-goon", format="compact")
    assert isinstance(c_health, str)
    assert "Channel Health" in c_health

    r_cfg = mcp_server.get_reddit_config(channel_id="1482888064706674779", format="json")
    assert isinstance(r_cfg, dict)
    assert "settings" in r_cfg

    # Safe mutations
    up_job = mcp_server.update_job_setting(channel_id="1482891850439458857", key="radius_miles", value="100", format="json")
    assert up_job.get("status") == "success"

    up_red = mcp_server.update_reddit_setting(channel_id="1482888064706674779", key="limit", value="10", format="json")
    assert up_red.get("status") == "success"

    # A key no watcher reads is refused rather than saved as a stray setting.
    bad_job = mcp_server.update_job_setting(channel_id="1482891850439458857", key="radius_mils", value="5", format="json")
    assert "Unknown job setting" in bad_job.get("error", "")
    bad_red = mcp_server.update_reddit_setting(channel_id="1482888064706674779", key="min_score", value="0", format="json")
    assert "Unknown Reddit setting" in bad_red.get("error", "")

    clr = mcp_server.clear_seen_jobs(channel_id="999999999999999999", format="json")
    assert clr.get("status") == "success"

    # Scheduler balance diagnostics
    sched = mcp_server.get_scheduler_diagnostics(format="compact")
    assert isinstance(sched, str)
    assert "Scheduler Balance" in sched

    sched_dict = mcp_server.get_scheduler_diagnostics(format="json")
    assert isinstance(sched_dict, dict)
    assert "workers_total" in sched_dict
    assert "queue_total" in sched_dict


def test_semantic_heads_tools():
    # 1. list_semantic_heads
    heads_txt = mcp_server.list_semantic_heads(format="compact")
    assert isinstance(heads_txt, str)
    assert "Nomic Semantic Heads" in heads_txt
    assert "posting" in heads_txt
    assert "seniority" in heads_txt

    heads_json = mcp_server.list_semantic_heads(format="json")
    assert isinstance(heads_json, dict)
    assert "total_heads" in heads_json
    assert heads_json["total_heads"] >= 2

    # 2. get_head_details
    details_txt = mcp_server.get_head_details("seniority", format="compact")
    assert isinstance(details_txt, str)
    assert "Semantic Head Details: [seniority]" in details_txt

    details_json = mcp_server.get_head_details("seniority", format="json")
    assert isinstance(details_json, dict)
    assert details_json.get("head_name") == "seniority"
    assert "metadata" in details_json

    # 3. ingest_head_data
    ingest_res = mcp_server.ingest_head_data(
        head_name="test_head",
        examples=[
            {"text": "Python backend microservices engineer", "label": "backend"},
            {"text": "React TypeScript UI developer", "label": "frontend"},
        ],
        labels=["backend", "frontend"],
        auto_embed=False,
        format="compact",
    )
    assert isinstance(ingest_res, str)
    assert "Ingestion for [test_head]" in ingest_res

    # 4. classify_with_head (using built-in seniority head)
    pred_compact = mcp_server.classify_with_head(
        head_name="seniority",
        text="Lead Distributed Systems Architect",
        dim=384,
        format="compact",
    )
    assert isinstance(pred_compact, (str, dict))
    if isinstance(pred_compact, str):
        assert "Prediction for [seniority]" in pred_compact

    pred_json = mcp_server.classify_with_head(
        head_name="seniority",
        text="Lead Distributed Systems Architect",
        dim=384,
        format="json",
    )
    assert isinstance(pred_json, dict)
    if "error" not in pred_json:
        assert "prediction" in pred_json
        assert "confidence" in pred_json
        assert "probabilities" in pred_json
        assert pred_json.get("head_name") == "seniority"


def test_review_job_archives():
    txt = mcp_server.review_job_archives(format="compact")
    assert isinstance(txt, str)
    assert "Job Archives Overview" in txt

    data = mcp_server.review_job_archives(format="json")
    assert isinstance(data, dict)
    assert "live_database" in data
    assert "archived_months" in data


def test_resolve_geo_location_gives_the_bots_location_verdict():
    from services.job_service import matches_channel_location

    # A qualified name is the place it names; a bare one is its largest bearer.
    ontario = mcp_server.resolve_geo_location("London, ON", target_location="Ontario, Canada", format="json")
    assert ontario["accepted"] is True
    assert any("London (city, CA" in p for p in ontario["reads_as"])

    england = mcp_server.resolve_geo_location("London", target_location="Ontario, Canada", format="json")
    assert england["accepted"] is False
    assert any("London (city, GB" in p for p in england["reads_as"])

    # A typed city search has no radius: no neighbouring city, however close.
    waterloo = mcp_server.resolve_geo_location("Waterloo, ON", target_location="Toronto, ON", format="json")
    assert waterloo["accepted"] is False
    for res in (ontario, england, waterloo):
        assert res["accepted"] == matches_channel_location(res["location"], res["target"])

    text = mcp_server.resolve_geo_location("Waterloo, ON", target_location="Ontario, Canada")
    assert "Bot location filter: ACCEPTED" in text


def test_resolve_geo_location_reads_the_channels_location_setting():
    cid = 1482891850439458857
    setting = mcp_server._open_store().get_job_settings(cid)
    res = mcp_server.resolve_geo_location("Waterloo, ON", channel_id=str(cid), format="json")
    assert res["target"] == setting["location"]
    assert res["radius_miles"] == setting["radius_miles"]


def test_clear_seen_reddit():
    res = mcp_server.clear_seen_reddit(channel_id=999999999999999999, format="json")
    assert isinstance(res, dict)
    assert res.get("status") == "success"
    assert "cleared_reddit_posts_count" in res


def test_test_job_pipeline_drops_what_the_watcher_drops(monkeypatch, _sandbox):
    import json
    import sqlite3

    cid, seen_url = 111222333444555666, "https://boards.greenhouse.io/acme/jobs/5"
    state = mcp_server.BOT_STATE_PATH
    state.write_text(json.dumps({
        "channel_job_settings": {str(cid): {
            "enabled": True, "keywords": "electrical engineering intern", "location": "Ontario, Canada",
            "role_filters": ["internship"], "exclusion_terms": ["clearance"],
        }},
        "channel_job_seen": {str(cid): [seen_url]},
    }), encoding="utf-8")

    db = _sandbox / "jobs.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE jobs (id INTEGER PRIMARY KEY, date_key TEXT, dedup_key TEXT, scraped_at TEXT, data TEXT)")
    rows = [  # raw archive rows, as the ATS scrapers write them
        ("Electrical Engineering Intern", "Toronto, ON, Canada", "https://boards.greenhouse.io/acme/jobs/1"),
        ("Hardware Intern (Secret Clearance)", "Ottawa, ON, Canada", "https://boards.greenhouse.io/acme/jobs/2"),
        ("Marketing Manager", "Toronto, ON, Canada", "https://boards.greenhouse.io/acme/jobs/3"),
        ("Electrical Engineering Intern", "London, England", "https://boards.greenhouse.io/acme/jobs/4"),
        ("Firmware Intern", "Waterloo, ON, Canada", seen_url),
    ]
    for i, (title, location, url) in enumerate(rows, 1):
        conn.execute(
            "INSERT INTO jobs VALUES (?, '2026-09-29', ?, '2026-09-29T00:00:00', ?)",
            (i, url, json.dumps({"title": title, "company": "Acme", "location": location, "job_url": url,
                                 "_source_site": "greenhouse", "_source_sites": ["greenhouse"]})),
        )
    conn.commit()
    conn.close()
    monkeypatch.setattr(mcp_server, "JOBS_DB_PATH", db)

    res = mcp_server.test_job_pipeline(channel_id=str(cid), limit=10, semantic=False, format="json")
    assert res["evaluated"] == 5
    assert res["dropped"] == {"role": 1, "exclusion": 1, "location": 1, "already_sent": 1}
    assert res["passed"] == 1
    assert res["passing_preview"][0]["link"] == "https://boards.greenhouse.io/acme/jobs/1"

    text = mcp_server.test_job_pipeline(channel_id=str(cid), limit=10, semantic=False)
    assert "Evaluated 5 -> -1 role -> -1 exclusion -> -1 location -> -1 already_sent -> 1 passed" in text

    assert "error" in mcp_server.test_job_pipeline(channel_id="999999999999999999", format="json")


def test_preview_resume_compile():
    res = mcp_server.preview_resume_compile(profile_key="example", format="compact")
    assert isinstance(res, str)
    assert "Resume Compile Preview" in res or "No profile found" in res


def test_rank_best_jobs_neural_runs_the_bestjobs_judge(archive_today):
    res = mcp_server.rank_best_jobs_neural(profile_key="example", window="day", top_n=2, format="json")
    assert res["ranker"].startswith("ok:"), res["ranker"]
    assert res["scanned"] > 0
    assert 0 < len(res["matches"]) <= 2
    assert all(m["url"] and m["judge_reason"] for m in res["matches"])
    assert "error" in mcp_server.rank_best_jobs_neural(profile_key="no-such-profile", format="json")


def test_find_specific_job():
    res_txt = mcp_server.find_specific_job(query="engineer", limit=2, format="compact")
    assert isinstance(res_txt, str)
    assert "Found" in res_txt or "No matching" in res_txt

    res_json = mcp_server.find_specific_job(query="engineer", limit=2, format="json")
    assert isinstance(res_json, dict)
    assert "matched_count" in res_json
    assert "jobs" in res_json


def test_code_intelligence_find_symbol():
    res_txt = mcp_server.find_symbol(name="matches_channel_location", format="compact")
    assert isinstance(res_txt, str)
    assert "matches_channel_location" in res_txt

    res_json = mcp_server.find_symbol(name="matches_channel_location", format="json")
    assert isinstance(res_json, dict)
    assert res_json.get("count", 0) >= 1
    assert any(s["name"] == "matches_channel_location" for s in res_json.get("symbols", []))


def test_code_intelligence_get_function_source():
    res_txt = mcp_server.get_function_source(name="matches_channel_location", format="compact")
    assert isinstance(res_txt, str)
    assert "def matches_channel_location" in res_txt

    res_json = mcp_server.get_function_source(name="matches_channel_location", format="json")
    assert isinstance(res_json, dict)
    assert res_json.get("name") == "matches_channel_location"
    assert "source" in res_json


def test_code_intelligence_grep_codebase():
    res_txt = mcp_server.grep_codebase(pattern="matches_channel_location", limit=3, format="compact")
    assert isinstance(res_txt, str)
    assert "matches_channel_location" in res_txt

    res_json = mcp_server.grep_codebase(pattern="matches_channel_location", limit=3, format="json")
    assert isinstance(res_json, dict)
    assert res_json.get("count", 0) >= 1
    assert "matches" in res_json


def test_find_symbol_keeps_to_the_limit_and_ranks_the_exact_name_first():
    res = mcp_server.find_symbol(name="save", limit=3, format="json")
    assert res["shown"] == 3 < res["count"]
    assert res["symbols"][0]["qualname"] == "RuntimeStore.save"
    assert res["symbols"][0]["kind"] == "method"
    assert "(showing 3;" in mcp_server.find_symbol(name="save", limit=3)


def test_find_symbol_lists_a_class_by_its_qualified_prefix():
    res = mcp_server.find_symbol(name="RuntimeStore.", path="src/state", limit=100, format="json")
    names = {s["qualname"] for s in res["symbols"]}
    assert {"RuntimeStore.save", "RuntimeStore.refresh_if_changed"} <= names


def test_code_tools_refuse_paths_outside_the_project():
    for result in (
        mcp_server.find_symbol(name="x", path=".."),
        mcp_server.get_function_source(name="main", file_path="../.."),
        mcp_server.grep_codebase(pattern="x", path=".."),
    ):
        assert "outside the project" in result


def test_get_function_source_takes_a_qualified_name_and_keeps_decorators():
    res = mcp_server.get_function_source(name="RuntimeStore.save", format="json")
    assert res["file"] == "src/state/store.py"
    assert res["source"].lstrip().startswith("def save(")

    decorated = mcp_server.get_function_source(name="find_symbol", file_path="scripts/mcp_server.py", format="json")
    assert decorated["source"].startswith("@mcp.tool(")


def test_get_function_source_names_the_other_definitions_of_an_ambiguous_name():
    res = mcp_server.get_function_source(name="__init__", max_lines=5)
    assert "Also defined at:" in res

    missing = mcp_server.get_function_source(name="refresh_if_chang")
    assert "RuntimeStore.refresh_if_changed" in missing


def test_grep_searches_an_invalid_regex_literally_and_shows_context():
    literal = mcp_server.grep_codebase(pattern="def save(", path="src/state", format="json")
    assert literal["count"] == 1
    assert any("literally" in n for n in literal["notes"])

    ctx = mcp_server.grep_codebase(pattern=r"def refresh_if_changed\(", path="src/state", context=1)
    assert "325>" in ctx or ">     def refresh_if_changed" in ctx


def test_grep_takes_an_extension_list_and_reports_a_cut_off():
    res = mcp_server.grep_codebase(pattern="selftest", file_extension="cjs, md", limit=1, format="json")
    assert res["count"] == 1 and res["more"] is True
    assert res["matches"][0]["file"].endswith((".cjs", ".md"))


def test_dict_tools_answer_in_compact_text_unless_json_is_asked_for():
    text = mcp_server.get_channel_config(kind="jobs")
    assert isinstance(text, str)
    assert "total_channels:" in text
    assert "1482891850439458857" in text

    data = mcp_server.get_channel_config(kind="jobs", format="json")
    assert isinstance(data, dict)


def test_every_tool_offers_the_format_switch():
    import asyncio

    tools = asyncio.run(mcp_server.mcp.list_tools())
    missing = [t.name for t in tools if "format" not in t.input_schema.get("properties", {})]
    assert missing == []


def test_json_output_keeps_discord_ids_exact():
    safe = mcp_server._json_safe({"id": 1482891850439458857, "n": 5, "flag": True, "rows": [{"id": 2**60}]})
    assert safe == {"id": "1482891850439458857", "n": 5, "flag": True, "rows": [{"id": str(2**60)}]}


def test_update_job_setting_writes_typed_values_through_the_store():
    import json

    cid = "1482891850439458857"
    assert mcp_server.update_job_setting(cid, "radius", "40 miles", format="json")["new_value"] == 40
    assert mcp_server.update_job_setting(cid, "semantic_threshold", "0.42", format="json")["new_value"] == 0.42
    assert mcp_server.update_job_setting(cid, "repeats", "allowed", format="json")["new_value"] is True

    saved = json.loads(mcp_server.BOT_STATE_PATH.read_text(encoding="utf-8"))["channel_job_settings"][cid]
    assert saved["radius_miles"] == 40
    assert saved["semantic_threshold"] == 0.42
    # Both names, as the Repeats button writes them.
    assert saved["allow_repeats"] is True and saved["cross_platform_repeats"] is True


def test_update_job_setting_refuses_a_channel_it_cannot_resolve():
    res = mcp_server.update_job_setting("#no-such-channel-anywhere", "radius", "40", format="json")
    assert "error" in res


def test_clear_seen_reddit_empties_every_subreddit_file_for_the_channel():
    import json

    cid = "999999999999999999"
    for name in (f".reddit_seen_{cid}.json", f".reddit_seen_{cid}_pics.json"):
        (mcp_server.RUNTIME_DIR / name).write_text(
            json.dumps({"seen_ids": ["a", "b"], "seen_urls": ["https://x/1"]}), encoding="utf-8"
        )
    res = mcp_server.clear_seen_reddit(channel_id=cid, format="json")
    assert res["cleared_reddit_posts_count"] == 4
    for name in (f".reddit_seen_{cid}.json", f".reddit_seen_{cid}_pics.json"):
        data = json.loads((mcp_server.RUNTIME_DIR / name).read_text(encoding="utf-8"))
        assert data == {"seen_ids": [], "seen_urls": []}


def test_the_sandbox_keeps_writes_off_the_live_state():
    assert mcp_server.BOT_STATE_PATH != mcp_server.ROOT / ".bot_state.json"
    assert mcp_server.RUNTIME_DIR != mcp_server.ROOT


def test_call_apply_endpoint_drives_a_real_local_queue_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The tool against the queue's own aiohttp server on a free port: it
    fills in the key, reads JSON and pages, writes a status back, saves PDFs,
    and refuses an off watcher."""
    import asyncio
    import socket
    import threading

    from services.apply_queue import Registry, start_server

    monkeypatch.setattr(mcp_server, "ROOT", tmp_path)
    registry = Registry(tmp_path / ".netautomate" / "queue", tmp_path / "about.md")
    store = registry.store(1482891850439458857)
    store.set_enabled(True, "someone")
    job = store.add_posting({"link": "https://x.test/1", "title": "Firmware Intern", "description": "Write C."})
    assert job is not None
    store.resume_path(job["id"]).parent.mkdir(parents=True)
    store.resume_path(job["id"]).write_bytes(b"%PDF-1.7 r")
    registry.store(111222333444555666).set_enabled(False)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setenv("APPLY_QUEUE_PORT", str(port))

    loop = asyncio.new_event_loop()
    runner = loop.run_until_complete(start_server(registry, port))
    serving = threading.Thread(target=loop.run_forever, daemon=True)
    serving.start()
    try:
        listed = mcp_server.call_apply_endpoint(path="jobs.json", format="json")  # the one enabled watcher
        assert listed["status"] == 200 and listed["json"][0]["title"] == "Firmware Intern"
        page = mcp_server.call_apply_endpoint(path=f"job/{job['id']}.json", format="json")
        assert page["json"]["title"] == "Firmware Intern"
        tree = mcp_server.call_apply_endpoint(path="", format="json")
        assert tree["text"].startswith(f"jobs.json\njob/\n  {job['id']}.json\n")  # plain text, lines kept
        refused = mcp_server.call_apply_endpoint(path=f"status/{job['id']}", method="POST",
                                                 body="status=applied&note=sent", format="json")
        assert refused["status"] == 404 and store.get(job["id"])["status"] == "pending"  # the agent keeps statuses
        pdf = mcp_server.call_apply_endpoint(path=f"resume/{job['id']}.pdf", format="json")
        assert Path(pdf["saved"]).read_bytes() == b"%PDF-1.7 r"
        assert mcp_server.call_apply_endpoint(path="job/nope", format="json")["status"] == 404
        assert "off" in mcp_server.call_apply_endpoint(channel_id="111222333444555666", format="json")["error"]
        assert "'..'" in mcp_server.call_apply_endpoint(path="../key", format="json")["error"]
    finally:
        loop.call_soon_threadsafe(loop.stop)
        serving.join(5)
        loop.run_until_complete(runner.cleanup())
        loop.close()


def test_get_apply_endpoint_reports_each_watchers_addresses_and_queue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from services.apply_queue import Registry

    monkeypatch.setattr(mcp_server, "ROOT", tmp_path)
    queue = tmp_path / ".netautomate" / "queue"
    registry = Registry(queue, tmp_path / "about.md")
    on, off = registry.store(1482891850439458857), registry.store(111222333444555666)
    on.set_enabled(True, "someone")
    key = on.key()
    (on.root / "url.txt").write_text(f"https://a-b.trycloudflare.com/q/{key}/\n", encoding="utf-8")
    on.add_posting({"link": "https://x.test/1", "title": "Firmware Intern"})
    applied = on.add_posting({"link": "https://x.test/2", "title": "Embedded Intern"})
    assert applied is not None
    on.set_status(applied["id"], "applied")
    off.set_enabled(False)
    (queue / "redirect.json").write_text('{"gist": "g", "page": "https://site.test/apply/"}', encoding="utf-8")

    out = mcp_server.get_apply_endpoint(channel_id="1482891850439458857", format="json")
    (watcher,) = out["watchers"]
    assert watcher["enabled"] and watcher["profile"] == "someone"
    assert watcher["address"] == f"https://a-b.trycloudflare.com/q/{key}/"
    assert watcher["permanent"] == f"https://site.test/apply/#{key}"
    assert watcher["queue"] == {"pending": 1, "applied": 1}
    both = mcp_server.get_apply_endpoint(format="json")["watchers"]
    assert [w["enabled"] for w in both] == [False, True]  # sorted by channel id; the off one has no addresses
    assert both[0]["permanent"] == "" and both[0]["address"] == ""
    assert "1482891850439458857" in mcp_server.get_apply_endpoint()
