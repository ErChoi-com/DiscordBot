# JobBot Agent & Developer Guide (`AGENTS.md`)

This document defines architecture patterns, development guardrails, verification procedures, and operational runbooks for agents and contributors working in this repository.

---

## 1. Subsystem Architecture

```
discordbot/
├── rebuilt_app/
│   ├── src/
│   │   ├── app.py                     # Bot entrypoint & event loop
│   │   ├── commands/handlers.py       # Discord prefix (.) and slash command router
│   │   ├── services/
│   │   │   ├── priority_scheduler.py  # Thread pool (Interactive vs Promoted vs Background)
│   │   │   ├── ats_service.py         # 27-platform ATS scraper fleet & refusal breakers
│   │   │   ├── job_service.py         # External job board scrapers & deduplication
│   │   │   ├── job_match.py           # Lexical & deterministic resume-to-job matching
│   │   │   ├── health.py              # Telemetry tracking & Discord embed builders
│   │   │   ├── browser_service.py     # Playwright headless browser session manager
│   │   │   └── resumes/               # LaTeX compilation, page fitting & ATS PDF audit
│   │   └── state/store.py             # RuntimeStore (.bot_state.json)
│   ├── scripts/
│   │   ├── mcp_server.py              # 50-tool Python MCP server
│   │   └── mcp_server.cjs             # Standalone Node.js JSON-RPC runner & bridge
│   ├── tests/                         # Pytest suite (~177 files, ~3.5k tests)
│   │   └── test_mcp_server.py         # MCP server tests (what `npm test` runs)
│   ├── data/
│   │   ├── jba/jobs/jobs.db           # SQLite, WAL mode: the current archive week
│   │   ├── semantic_heads/            # Dynamic Nomic classification heads & datasets
│   │   └── dead_slugs/                # Per-platform 404 tracking with 90d TTL
│   ├── .agent/skills/
│   │   └── scheduler-balance/SKILL.md # Request/worker balancing operational runbook
│   └── package.json                   # Node scripts: test, selftest, start
├── package.json                       # Workspace-level Node runner scripts
└── AGENTS.md                          # Repository instructions & guardrails
```

---

## 2. Hard Invariants & Guardrails

1. **SQLite Read-Only Concurrency**:
   - The live bot holds `jobs.db` in SQLite WAL mode.
   - Any external script, tool, or agent **must connect in read-only mode** using `sqlite3.connect("file:path?mode=ro", uri=True)`. Never open without `mode=ro` to avoid database locking.
2. **MCP Decorator Signatures**:
   - In `mcp.server.mcpserver`, **never add `**kwargs: Any`** to `@mcp.tool()` functions. Pydantic generates a required schema property named `"kwargs"`, which breaks MCP clients.
   - Always declare explicit parameters with default values and internal type coercion (`_coerce_int`, `_coerce_float`, `_coerce_format`, `_resolve_channel_id`).
3. **Zero-Overhead Log Tailing**:
   - Runtime logs (`logs/bot_console.log`, `.browser_service.log`, `.interaction_errors.log`) can grow to 5–10MB+.
   - Never use `read_text()` to read tail entries. Always use `_tail_lines(path, max_bytes=65536)` with file seek from end.
4. **ATS Scraper Thread Safety & Rate Limits**:
   - Shared platform state dictionaries in `ats_service.py` are accessed across 30–50 concurrent worker threads and must stay guarded by `_dead_slug_lock` or `_breaker_lock`.
   - Never delete `data/ats_companies`—it is gitignored upstream data; deleting it will cause all scrapers to find 0 companies.
5. **Token Optimization Rule**:
   - All MCP tools must default to compact single-line text formatting (`format="compact"`). Structured JSON is only emitted on explicit request (`format="json"`).

---

## 3. Verification & Testing Standards

Whenever modifying MCP tools, scheduler routines, or bot services, run these verification steps:

```bash
# 1. MCP server tests (~40 cases, seconds); the full suite is `pytest tests`
npm test
# or: pytest tests/test_mcp_server.py

# 2. Run automated selftest across all 50 MCP tools (~30 seconds)
npm run selftest
# or: node scripts/mcp_server.cjs --selftest

# 3. Check live scheduler balance
node scripts/mcp_server.cjs call get_scheduler_diagnostics

# 4. Code-quality ratchet, mypy included (~12 seconds; mypy's first run with no
#    cache ~2 min): no (file, rule) count may rise
npm run quality
# or: python scripts/code_quality.py   (--no-types skips mypy)

# 5. Before handing a change back: ratchet + the tests the change touches +
#    changed lines no test ran, in one command (exit 1 = not ready)
npm run handoff
# or: python scripts/code_quality.py handoff   (--no-types skips mypy)
```

The rules and the baseline policy are in `docs/CODING_STANDARDS.md`. Never edit or raise
`quality_baseline.json` without the user's go-ahead; `--update` (which only lowers counts) is also
the user's call. Skills: `.claude/skills/code-quality`, `structure-review`, `dead-code-triage`.

---

## 4. Priority Scheduler Cheat Sheet

The `PriorityWorkScheduler` governs all concurrent work:
- **`INTERACTIVE` (Tier 0)**: User commands (`.resume`, `.resumebuild`, `.bestjobs`).
- **`PROMOTED` (Tier 1)**: Starved background tasks aged up after 20 seconds.
- **`BACKGROUND` (Tier 2)**: Channel scrapes, ATS company fanouts, Reddit crawls.
- **Dedicated Workers**: 2 workers are permanently reserved for `INTERACTIVE` work.
- **Diagnose**: Run `node scripts/mcp_server.cjs call get_scheduler_diagnostics` to check active vs idle threads and identify in-flight blockers.

---

## 5. Use the `jobbot` MCP Server First

For anything about bot state, jobs, the archive, ATS companies, channels, scheduler health or resume profiles, call the `mcp__jobbot__*` tools before shell commands or direct `jobs.db` queries:
- **Bot & health**: `get_bot_status`, `get_scheduler_diagnostics`, `get_channel_health`, `get_browser_health`, `get_perf_report` (event-loop stalls per run and the `BOT_PERF_*` flags each run started with)
- **Jobs & archive**: `search_jobs`, `get_job_details`, `find_specific_job`, `archive_stats`, `review_job_archives`
- **ATS**: `lookup_ats_company`, `ats_coverage`, `refusal_report`
- **Channels & config**: `list_discord_channels`, `get_channel_config`, `get_channel_messages`, `get_reddit_config`
- **Resumes & matching**: `list_resume_profiles`, `get_resume_profile`, `match_jobs_for_profile`, `score_job`
- **Code navigation**: `find_symbol`, `get_function_source`, `grep_codebase`
- **Code quality**: `check_code_quality` (checks vs `quality_baseline.json`), `code_structure_report` (design, complexity, rules), `test_coverage` and `mutation_test` (advisory)

Fall back to shell or SQLite only when no tool covers the question. The state-changing tools (`update_job_setting`, `update_reddit_setting`, `clear_seen_*`, `train_semantic_head`, `ingest_head_data`) still ask for confirmation.
