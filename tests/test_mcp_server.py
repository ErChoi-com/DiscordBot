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


def test_search_jobs_compact():
    res = mcp_server.search_jobs(query="engineer", days=3, limit=3, format="compact")
    assert isinstance(res, str)
    assert "Found" in res or "jobs" in res


def test_search_jobs_json():
    res = mcp_server.search_jobs(query="engineer", days=3, limit=3, format="json")
    assert isinstance(res, dict)
    assert "jobs" in res
    assert "total_matches" in res


def test_get_job_details(live_job_id):
    res = mcp_server.get_job_details(job_id=live_job_id, max_chars=300, format="json")
    assert isinstance(res, dict)
    assert res.get("id") == live_job_id
    assert "description" in res


def test_archive_stats_and_days():
    stats = mcp_server.archive_stats(days=3, top=5, format="json")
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
    # String numbers, lists of terms, aliases
    res1 = mcp_server.search_jobs(query=["software", "engineer"], days="3", limit="2", format="text")
    assert isinstance(res1, str)

    # Prefix in job_id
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

    # A city search does not take a neighbouring city, however close.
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
    assert res["board_radius_miles"] == setting["radius_miles"]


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
