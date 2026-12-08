# ats_fleet: the ATS scraper fleet in Go

This module replaces the per-platform fan-out of `src/services/ats_service.py`,
one platform at a time. It is a separate process with one fixed boundary. The
bot, the scheduler, the archive and the MCP server stay in Python.

```
Python (scrape_ats_platform)                 Go (atsfleet scrape)
  slugs, budget, capacity numbers  --stdin-->   fetch boards, shape rows,
                                                archive prefilter, dead slugs,
  name tenants, archive dedup,     <-stdout--   refusal breaker, validators
  levels, log_jobs, commit                      {"type":"rows"} ... {"type":"summary"}
```

## Build

```powershell
$env:PATH = "$env:LOCALAPPDATA\Programs\go\bin;$env:PATH"
cd ats_fleet; go build -o bin\atsfleet.exe ./cmd/atsfleet
```

`bin/` is gitignored. The SQLite driver is pure Go (`modernc.org/sqlite`), so
no C toolchain is needed.

## Turning it on

The bot sends a platform to Go only when all four hold:

1. `ATS_FLEET_GO` lists it, e.g. `ATS_FLEET_GO=greenhouse,lever,ashby`.
2. The binary exists: `ATS_FLEET_BIN`, else `ats_fleet/bin/atsfleet.exe`.
3. The fan-out is unfiltered: no keywords and no location. Levels are fine,
   because Python stamps them afterwards.
4. The binary has a scraper for it (`atsfleet platforms`).

If the binary fails before it hands over a row, that fan-out runs on the
Python path. Unset `ATS_FLEET_GO` to go back to Python entirely. The setting is
read at each fan-out, but the bot only loads this code after a restart.

## Protocol (version 1)

**Request** (one JSON object on stdin), see `fleet/fanout.go`:

| field | meaning |
|---|---|
| `platform`, `slugs` | what to scrape |
| `budget_s` | the fan-out deadline. No slug starts after it, and Go returns at it. |
| `workers` | the pool width: `fanout_workers(platform, n)` |
| `enrich_gate`, `enrich_width` | enrichment concurrency per vendor and per board |
| `timeout_multiplier` | `capacity.timeout(1.0)` |
| `max_per_company`, `chunk_rows` | the row cap per board, and rows per stdout chunk |
| `data_dir`, `run_id` | where Go's state lives, and this run's id |
| `no_etags`, `no_archive_dedup` | mirror `ats_etags.ENABLED` and `ATS_ARCHIVE_DEDUP_ENABLED` |
| `dry_run` | writes no state at all (for parity and validation runs) |

**Output**: stdout carries `{"type":"rows","rows":[...]}` lines of up to
`chunk_rows` rows, then one `{"type":"summary",...}` line with:
- `submitted`, `completed` and `rows`
- `unchanged` (304s) and `refusals` (the open breaker's streak, or 0)
- `pending_etags`, `prefilter_dropped`, `dead_marked`, `dead_cleared`
- `timed_out_pending`, `seconds`, and `error` when one occurred

stderr carries `[ats] ...` log lines, which Python prints. Row keys are those
the Python scraper produced. Adding a key is compatible; renaming one needs a
protocol bump.

**Commit**: `atsfleet commit -data-dir D -platform P -run-id R` runs only after
Python has logged the run's rows (`ats_etags.commit`, called by the watcher
manager). Until then the validators sit in `pending_etags`, and the next scrape
of that platform discards them, as in `services/ats_etags.py`.

## State Go owns

| file | format |
|---|---|
| `data/dead_slugs/<platform>.json` | same as Python: `{slug: "YYYY-MM-DD"}`, 90-day TTL, staggered recheck |
| `data/ats_fleet/etags.db` | its own validator store; Python's `ats_etags.db` is left alone |

Both writers save dead slugs read-merge-write. Each re-reads the file and
applies only its own marks and clears (`_DeadSlugDeltas` on the Python side),
so neither undoes the other. A file that exists but cannot be read is never
saved over; the changes wait for the next save. Go also skips the save while
`scripts/harvest_ats.py` holds `.harvest.lock`. After a Go run, Python drops
its cached copy for that platform (`_hand_dead_slugs_to_file`), so its next
lookup sees Go's marks. The archive (`archive_index.db`, `jobs.db`) is opened
read-only.

A failed run commits no validators and records no coverage. A board counts as
reached only once its rows were written to stdout. If stdout breaks because the
parent died, Go stops fetching at its next chunk.

MCP tools need no changes. `ats_coverage` reads the dead-slug files, fan-out
coverage reaches the rotation state through `LAST_FANOUT`, and the breaker
report is filled in by `_scrape_via_go`.

## Ported platforms

A platform is added to `fleet/registry.go` only after both parity checks pass:

```powershell
.venv\Scripts\python.exe scripts\ats_fleet_parity.py vectors   # then: go test ./...
.venv\Scripts\python.exe scripts\ats_fleet_parity.py boards greenhouse --sample 200
```

| platform | boards | rows compared | result (2026-11-30) |
|---|---|---|---|
| greenhouse | 200 + 200 raw | 1,975 + 4,651 | identical: every field, every description |
| lever | 200 + 100 raw | 6,269 + 9,750 | identical |
| ashby | 200 + 200 raw | 1,372 + 4,768 | identical. One earlier run differed by one posting that was taken down between the two fetches; the re-run matched. |

Full-size dry runs (`scripts\ats_fleet_parity.py fleet <platform>`, 2026-11-30),
the bot's own request, nothing written:

| platform | boards reached | time (budget) | rows after prefilter | peak private memory |
|---|---|---|---|---|
| greenhouse | 14,372 / 14,372 | 314 s (14,504 s) | 75,475 | 393 MB |
| lever | 7,919 / 7,919 | 59 s (7,991 s) | 38,584 | 347 MB |
| ashby | 5,907 / 5,907 | 21 s (8,956 s) | 28,889 | 203 MB |

No refusals on any. The validator round trip (`... cache greenhouse --sample 100`:
scrape, `ats_etags.commit`, scrape again) got 304s from 99 of 99 cached boards.

## Keeping the two sides in step

- `atsfleet constants` prints the settings copied from Python (user agents,
  revalidated platforms, timeouts, TTLs, the refusal trip), and
  `tests/test_ats_fleet_go.py` fails when one differs from its Python source.
  The same file fails when `bin/atsfleet.exe` is older than any `.go` file.
- A behaviour change to a ported Python scraper needs the same change here,
  then `parity vectors` + `go test ./...` and a `parity boards` run. The Python
  scrapers stay: they are the fallback and the parity reference.
- Run `gofmt -l .` and `go vet ./...` before committing Go changes.

Golden vectors (`fleet/testdata/vectors.json`, 6,894 cases) cover
`_html_to_text`, `_normalise_posted`, `merge_data._identity`,
`_recheck_days_for` and `_lever_posted`.

Still on Python: workable, breezy, recruitee, teamtailor, rippling,
smartrecruiters, jazzhr, jobvite, applicantpro, paylocity, oracle, personio,
workday, icims, bamboohr, and the `ats_vendors.py` platforms.

## Known differences from Python

- On the wire Go sends what the Python Session sends: `Accept-Encoding: gzip,
  deflate, zstd` with the same decoding (`fleet/wire.go`), `Connection:
  keep-alive`, and cookies back to the site that set them. The TLS ClientHello
  and the header order are Go's own.
- Proxies come from the environment only, with NO_PROXY applied. Python's
  `getproxies()` also reads the Windows registry and ignores NO_PROXY. Neither
  is set on this machine.
- Python's cookie jar forgets all but each thread's last six domains, to save
  GIL time. Go's jar keeps a run's cookies until the run ends.
- At the deadline Go returns at once and abandons in-flight fetches. Python
  waits for its threads to notice the cooperative deadline.
- The first Go run of each platform has no validators, because Go does not
  import Python's `ats_etags.db`, so it fetches every board in full.
- Lever timestamps past year 9999 raise in Python, failing that board. Go
  formats them.
