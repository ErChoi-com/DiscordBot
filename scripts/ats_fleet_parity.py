#!/usr/bin/env python3
"""Check the Go ATS fleet (ats_fleet/) against the Python scrapers it replaces.

A platform joins fleet.Ported only after it passes both modes here:

    vectors   Run the Python helpers the Go code ports (_html_to_text,
              _normalise_posted, merge_data._identity, _recheck_days_for,
              _lever_posted) over archived values plus edge cases and fuzz.
              The outputs go to ats_fleet/fleet/testdata/vectors.json, which
              `go test ./...` replays against the Go functions.

    boards    Scrape the same sample of live boards with both implementations
              at once and diff the rows: which postings came back, every field,
              and the descriptions. Neither side writes state. The Python side
              has its dead-slug writers and validators switched off
              (neutralise_state_writes, ats_etags.ENABLED). The Go side runs with
              dry_run. Both read the archive read-only.

Usage:
    python scripts/ats_fleet_parity.py vectors
    python scripts/ats_fleet_parity.py boards greenhouse --sample 200

    fleet     One full dry-run fan-out of a platform through Go, with the
              request the bot would send (python ... fleet greenhouse). Rows are
              counted only; the report goes to .ats_validation/ats_fleet_full_<platform>.json.

    cache     Scrape a sample twice in a scratch data dir, committing the
              validators between runs through ats_etags.commit, and count the
              304s on the second run (python ... cache greenhouse --sample 100).

The boards report goes to .ats_validation/ats_fleet_parity_<platform>.json.
Exit status is 1 when the boards diff finds a mismatch.
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

DATA_DIR = REPO_ROOT / "data"
JOBS_DB = DATA_DIR / "jba" / "jobs" / "jobs.db"
VECTORS_PATH = REPO_ROOT / "ats_fleet" / "fleet" / "testdata" / "vectors.json"
REPORT_DIR = REPO_ROOT / ".ats_validation"
GO_BIN = REPO_ROOT / "ats_fleet" / "bin" / "atsfleet.exe"

# Fields every ported scraper sets; a row missing one on both sides is equal.
COMPARED_FIELDS = ("title", "company", "location", "date_posted", "company_name",
                   "employment_type", "apply_link", "_source_site", "_source_sites")


# ---- vectors ---------------------------------------------------------------

def _archive_rows(limit: int) -> list[dict[str, Any]]:
    """Recent archived rows, read-only. The live bot holds jobs.db in WAL."""
    conn = sqlite3.connect(f"file:{JOBS_DB.as_posix()}?mode=ro", uri=True, timeout=5)
    try:
        cur = conn.execute("SELECT data FROM jobs ORDER BY id DESC LIMIT ?", (limit,))
        rows = []
        for (blob,) in cur:
            try:
                rows.append(json.loads(blob))
            except ValueError:
                continue
        return rows
    finally:
        conn.close()


_HTML_EDGES = [
    "", "plain text", "  lots \t of\n\nspace  ", "a&amp;b", "&lt;p&gt;Hello&lt;/p&gt;",
    "<p>One</p><p>Two</p>", "&#0;&#1;&#x80;&#x81;&#x9f;&#xd800;&#x110000;&#65;&#x41",
    "&#128512;&#xFFFE;&#x1FFFF;&#9;&#13;", "&amp&lt&gt&quot", "&notit; &notin; &not",
    "&AMP; &LT &ThickSpace; &nbsp;x", "guide\u00adlines", "a\u200bb\ufeffc\u2060d",
    "zero\u200dwidth joiner", "x\u001cy\u001dz\u001e\u001fw", "\u0085next\u00a0nb\u2028ls",
    "<a href='x>y'>t</a>", "<<b>>", "unclosed <b", "&#;&#x;&#xg;", "&#00000065;",
    "caf\u00e9 &eacute; &Eacute;", "\u3000ideographic\u3000space", "<br/>line<br>line",
]

_HTML_ALPHABET = list("ab <>/&;#x0123456789ltgampquotnbsp") + [
    "\u00ad", "\u200b", "\ufeff", "\u2060", "\u00a0", "\u0085", "\u2028", "\u001c",
    "\t", "\n", "\u00e9", "&amp;", "&#x80;", "&#150;", "<p>", "</p>", "&nbsp;"]


def _fuzz_strings(seed: int, count: int, alphabet: list[str], max_len: int) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, max_len)))
            for _ in range(count)]


_POSTED_EDGES: list[Any] = [
    "", "   ", None, 0, 1, 20260101, 1.5, True, "2026-08-19", "2026-08-19T13:16:05Z",
    "2026-08-19T13:16:05.123Z", "2026-08-19 13:16:05 UTC", "2026-08-19 13:16:05 GMT",
    "2026-08-19T13:16:05+05:30", "2026-08-19T13:16:05.1234567", "2026-W34-2", "2026W342",
    "20260819", "2026-08-19T25:00:00", "2026-02-30", "2024-02-29", "2023-02-29",
    "Sep 01, 2026", "September 1, 2026", "08/19/2026", "19 Aug 2026", "19 August 2026",
    "Sept 01, 2026", "13/19/2026", "yesterday", "2026-08-19T13", "2026-08-19T1316",
    "2026-08-19T13:16:05.5+00:00", "2026-08-19T13:16:05-0800", "2026-08-19 13:16",
    "2026-08-19T13:16:05Zjunk", "  2026-08-19  ", "2026-08", "2026", "Z",
]

_URL_EDGES = [
    "", "https://boards.greenhouse.io/acme/jobs/4012345", "https://acme.com/careers?gh_jid=123",
    "https://acme.com/careers?gh_jid=12a", "https://job-boards.greenhouse.io/acme/jobs/77",
    "https://jobs.lever.co/acme/0f1e2d3c-4b5a-6978-8091-a2b3c4d5e6f7",
    "https://jobs.lever.co/acme/0F1E2D3C-4B5A-6978-8091-A2B3C4D5E6F7/apply",
    "https://jobs.ashbyhq.com/acme/0f1e2d3c-4b5a-6978-8091-a2b3c4d5e6f7",
    "https://careers-acme.icims.com/jobs/4801/engineer/job",
    "https://acme.bamboohr.com/careers/123", "https://acme.wd5.myworkdayjobs.com/en-US/x/job/Toronto/Eng_R-12345",
    "https://acme.taleo.net/careersection/2/jobdetail.ftl?job=1234",
    "https://acme.avature.net/careers/JobDetail/Engineer/5678",
    "not a url", "http://[::1", "https://x.com/jobs/12?gh_jid=", "//boards.greenhouse.io/a/jobs/1",
]


def _identity_cases(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    cases = []
    for row in rows:
        cases.append({"job_url": str(row.get("job_url") or ""),
                      "company": str(row.get("company") or ""),
                      "_source_site": str(row.get("_source_site") or ""),
                      "date_posted": str(row.get("date_posted") or "")})
    for url in _URL_EDGES:
        for site, posted in (("greenhouse", ""), ("workday", "2026-08-19"), ("lever", "migrated")):
            cases.append({"job_url": url, "company": "acme", "_source_site": site,
                          "date_posted": posted})
    cases.append({"job_url": "https://acme.com/jobs/4321", "company": "acme",
                  "_source_site": "workday", "date_posted": " 2026-08-19 "})
    return cases


def build_vectors(archive_limit: int) -> dict[str, Any]:
    from services import ats_dead_slugs, ats_service
    from services.jba import merge_data

    rows = _archive_rows(archive_limit)
    html_inputs = _HTML_EDGES + _fuzz_strings(1, 400, _HTML_ALPHABET, 40)
    posted_inputs = _POSTED_EDGES + sorted({str(r.get("date_posted") or "") for r in rows})
    lever_inputs: list[Any] = [None, 0, -5, 1, True, False, 1.5, 1700000000000,
                               1700000000123, 1700000000123.4567, 1767225599999,
                               "1700000000000"]
    dead_slugs: set[str] = set()
    for path in (DATA_DIR / "dead_slugs").glob("*.json"):
        try:
            dead_slugs.update(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            continue
    slugs = sorted(dead_slugs)[:2000] + ["", "caf\u00e9", "a b", "\U0001f600"]

    return {
        "html_to_text": [[s, ats_service._html_to_text(s)] for s in html_inputs],
        "normalise_posted": [[v, ats_service._normalise_posted(v)] for v in posted_inputs],
        "identity": [[c, list(merge_data._identity(c))] for c in _identity_cases(rows)],
        "recheck_days": [[s, ats_dead_slugs.recheck_days_for(s)] for s in slugs],
        "lever_posted": [[v, ats_service._lever_posted({"createdAt": v})] for v in lever_inputs],
    }


def cmd_vectors(args: argparse.Namespace) -> int:
    vectors = build_vectors(args.archive_limit)
    VECTORS_PATH.parent.mkdir(parents=True, exist_ok=True)
    VECTORS_PATH.write_text(json.dumps(vectors, ensure_ascii=True, indent=1) + "\n",
                            encoding="utf-8", newline="\n")
    counts = ", ".join(f"{k}={len(v)}" for k, v in vectors.items())
    print(f"wrote {VECTORS_PATH.relative_to(REPO_ROOT)}: {counts}")
    return 0


# ---- boards ----------------------------------------------------------------

def _prepare_python(prefilter: bool) -> Any:
    """ats_service with every state write off; returns the module."""
    from monitor_ats_scrapability import neutralise_state_writes
    from services import ats_etags, ats_service
    from services.jba import archive_index

    patched = neutralise_state_writes(ats_service)
    if set(patched) != {"_mark_dead", "_mark_alive", "flush_dead_slugs"}:
        raise SystemExit(f"refusing to run: only {patched} were neutralised")
    ats_etags.ENABLED = False
    ats_service.ATS_ARCHIVE_DEDUP_ENABLED = prefilter
    # The index rebuild writes archive_index.db; the bot owns that. The
    # lookups themselves open it read-only.
    archive_index.ensure_index = lambda force=False: 0
    return ats_service


def _sample_slugs(ats_service: Any, platform: str, size: int, seed: int) -> list[str]:
    fleet = ats_service.load_company_lists().get(platform, [])
    live = [s for s in fleet if not ats_service._is_dead(platform, s)]
    rng = random.Random(seed)
    return sorted(rng.sample(live, min(size, len(live))))


def _run_python(ats_service: Any, platform: str, slugs: list[str],
                workers: int) -> dict[str, list[dict[str, Any]]]:
    scraper = ats_service._SCRAPERS[platform]
    ats_service.reset_refusal_breaker(platform)

    def one(slug: str) -> tuple[str, list[dict[str, Any]]]:
        try:
            return slug, scraper(slug, "", "", 10_000)
        except Exception as exc:  # a raising board is a failed future, as in the fan-out
            print(f"[python] {slug} raised {exc!r}", file=sys.stderr)
            return slug, []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(one, slugs))


def _run_go(platform: str, slugs: list[str], workers: int, prefilter: bool,
            budget: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    request = {"platform": platform, "slugs": slugs, "budget_s": budget, "workers": workers,
               "enrich_gate": 5, "enrich_width": 5, "timeout_multiplier": 1.0,
               "max_per_company": 10_000, "chunk_rows": 2000,
               "data_dir": str(DATA_DIR), "run_id": f"parity-{int(time.time())}",
               "dry_run": True, "no_archive_dedup": not prefilter}
    proc = subprocess.run([str(GO_BIN), "scrape"], input=json.dumps(request).encode(),
                          capture_output=True, timeout=budget + 120, check=False)
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for line in proc.stdout.decode("utf-8").splitlines():
        msg = json.loads(line)
        if msg.get("type") == "rows":
            rows.extend(msg["rows"])
        elif msg.get("type") == "summary":
            summary = msg
    if proc.returncode != 0:
        summary.setdefault("error", f"exit {proc.returncode}")
    return rows, summary


def _norm_ws(text: Any) -> str:
    return " ".join(str(text or "").split())


def _field_diffs(py_row: dict[str, Any], go_row: dict[str, Any]) -> dict[str, list[Any]]:
    diffs = {}
    for field in COMPARED_FIELDS:
        if py_row.get(field) != go_row.get(field):
            diffs[field] = [py_row.get(field), go_row.get(field)]
    extra = set(py_row) ^ set(go_row)
    if extra:
        diffs["_keys"] = sorted(extra)
    return diffs


def diff_rows(py_rows: list[dict[str, Any]], go_rows: list[dict[str, Any]]) -> dict[str, Any]:
    py_by_url = {r["job_url"]: r for r in py_rows}
    go_by_url = {r["job_url"]: r for r in go_rows}
    only_py = sorted(set(py_by_url) - set(go_by_url))
    only_go = sorted(set(go_by_url) - set(py_by_url))
    common = sorted(set(py_by_url) & set(go_by_url))
    field_mismatches = []
    desc_exact = desc_ws = 0
    for url in common:
        py_row, go_row = py_by_url[url], go_by_url[url]
        diffs = _field_diffs(py_row, go_row)
        if diffs:
            field_mismatches.append({"job_url": url, **diffs})
        if py_row.get("description") == go_row.get("description"):
            desc_exact += 1
        elif _norm_ws(py_row.get("description")) == _norm_ws(go_row.get("description")):
            desc_ws += 1
        else:
            field_mismatches.append({"job_url": url, "description": [
                str(py_row.get("description"))[:300], str(go_row.get("description"))[:300]]})
    return {"python_rows": len(py_rows), "go_rows": len(go_rows), "common": len(common),
            "only_python": only_py, "only_go": only_go,
            "description_exact": desc_exact, "description_whitespace_only": desc_ws,
            "mismatches": field_mismatches}


def cmd_boards(args: argparse.Namespace) -> int:
    if not GO_BIN.exists():
        raise SystemExit(f"build the binary first: {GO_BIN}")
    ats_service = _prepare_python(prefilter=not args.no_prefilter)
    slugs = _sample_slugs(ats_service, args.platform, args.sample, args.seed)
    print(f"{args.platform}: {len(slugs)} boards, prefilter={'off' if args.no_prefilter else 'on'}")

    # Both at once, so a board that changes mid-run changes for both.
    go_result: dict[str, Any] = {}

    def go_side() -> None:
        go_result["rows"], go_result["summary"] = _run_go(
            args.platform, slugs, args.workers, not args.no_prefilter, args.budget)

    started = time.monotonic()
    thread = threading.Thread(target=go_side)
    thread.start()
    py_per_slug = _run_python(ats_service, args.platform, slugs, args.workers)
    thread.join()
    py_rows = [row for rows in py_per_slug.values() for row in rows]

    report = diff_rows(py_rows, go_result["rows"])
    report.update(platform=args.platform, boards=len(slugs), seconds=round(time.monotonic() - started, 1),
                  go_summary=go_result["summary"], prefilter=not args.no_prefilter)
    REPORT_DIR.mkdir(exist_ok=True)
    out = REPORT_DIR / f"ats_fleet_parity_{args.platform}.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    failed = bool(report["only_python"] or report["only_go"] or report["mismatches"])
    print(f"python={report['python_rows']} go={report['go_rows']} common={report['common']} "
          f"only_python={len(report['only_python'])} only_go={len(report['only_go'])} "
          f"mismatches={len(report['mismatches'])} desc_exact={report['description_exact']} "
          f"desc_ws={report['description_whitespace_only']} go_summary={report['go_summary']}")
    print(f"{'FAIL' if failed else 'PASS'}: report at {out.relative_to(REPO_ROOT)}")
    return 1 if failed else 0


# ---- fleet -----------------------------------------------------------------

def cmd_fleet(args: argparse.Namespace) -> int:
    """One full fan-out through Go, with the bot's own request, writing nothing.

    Rows are counted, not kept. This checks the run at real size: whether it
    finishes inside the budget, how much of the fleet it reaches, and that the
    kill timer never fires.
    """
    from services import ats_fleet_go, ats_service

    if ats_fleet_go.binary() is None:
        raise SystemExit(f"build the binary first: {GO_BIN}")
    slugs = ats_service.load_company_lists().get(args.platform, [])
    workers = ats_service.fanout_workers(args.platform, len(slugs))
    request = ats_service.go_fleet_request(args.platform, slugs, 10_000, workers, None)
    request["dry_run"] = True
    print(f"{args.platform}: {len(slugs)} boards, workers={workers}, budget={request['budget_s']:.0f}s, "
          f"kill at {request['budget_s'] + ats_fleet_go.KILL_GRACE_S:.0f}s")
    counts = {"rows": 0, "chunks": 0}

    def count(rows: list[dict[str, Any]]) -> None:
        counts["rows"] += len(rows)
        counts["chunks"] += 1

    started = time.monotonic()
    summary = ats_fleet_go.run_scrape(request, count)
    seconds = round(time.monotonic() - started, 1)
    report = {"platform": args.platform, "boards": len(slugs), "workers": workers,
              "budget_s": request["budget_s"], "wall_s": seconds, **counts, "summary": summary}
    REPORT_DIR.mkdir(exist_ok=True)
    out = REPORT_DIR / f"ats_fleet_full_{args.platform}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))
    return 1 if summary.get("error") else 0


# ---- cache -----------------------------------------------------------------

def cmd_cache(args: argparse.Namespace) -> int:
    """Two scrapes of one sample with the commit between them, in a scratch data dir.

    The first run stages validators; ats_etags.commit (the bot's own seam, which
    hands off to `atsfleet commit`) persists them; the second run should then
    get 304s for every board that did not change in between. Nothing under
    data/ is written: the dead-slug file is copied into the scratch dir.
    """
    import shutil
    import tempfile

    from services import ats_etags, ats_fleet_go, ats_service

    slugs = _sample_slugs(ats_service, args.platform, args.sample, args.seed)
    scratch = Path(tempfile.mkdtemp(prefix="atsfleet-cache-"))
    try:
        (scratch / "dead_slugs").mkdir()
        dead = DATA_DIR / "dead_slugs" / f"{args.platform}.json"
        if dead.exists():
            shutil.copy2(dead, scratch / "dead_slugs" / dead.name)
        runs = []
        for attempt in (1, 2):
            request = ats_service.go_fleet_request(args.platform, slugs, 10_000, args.workers, 900)
            request.update(data_dir=str(scratch), no_archive_dedup=True, no_etags=False)
            counted = {"rows": 0}
            summary = ats_fleet_go.run_scrape(request, lambda rows: counted.update(rows=counted["rows"] + len(rows)))
            ats_etags.adopt_external(args.platform, int(summary.get("unchanged") or 0),
                                     lambda r=request: ats_fleet_go.commit(args.platform, r["run_id"], scratch))
            committed = ats_etags.commit(args.platform)
            runs.append({"run": attempt, "rows": counted["rows"], "committed": committed,
                         **{k: summary.get(k) for k in ("completed", "unchanged", "pending_etags",
                                                        "seconds", "error")}})
            print(runs[-1])
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    first, second = runs
    # Every board the first run cached must come back as 304 or with rows;
    # a large share of 304s is the point of the cache.
    ok = (not first["error"] and not second["error"] and first["committed"] > 0
          and second["unchanged"] > 0 and second["rows"] < first["rows"])
    print(f"{'PASS' if ok else 'FAIL'}: {second['unchanged']} of {first['committed']} cached boards "
          f"answered 304; rows {first['rows']} -> {second['rows']}")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    vec = sub.add_parser("vectors", help="dump golden outputs of the Python helpers")
    vec.add_argument("--archive-limit", type=int, default=3000)
    boards = sub.add_parser("boards", help="diff live scrapes of one platform")
    boards.add_argument("platform")
    boards.add_argument("--sample", type=int, default=200)
    boards.add_argument("--seed", type=int, default=7)
    boards.add_argument("--workers", type=int, default=8)
    boards.add_argument("--budget", type=float, default=900.0)
    boards.add_argument("--no-prefilter", action="store_true",
                        help="compare raw scrapes, without the archive prefilter")
    fleet = sub.add_parser("fleet", help="one full dry-run fan-out through Go, at real size")
    fleet.add_argument("platform")
    cache = sub.add_parser("cache", help="scrape a sample twice, committing between, and count the 304s")
    cache.add_argument("platform")
    cache.add_argument("--sample", type=int, default=100)
    cache.add_argument("--seed", type=int, default=7)
    cache.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    return {"vectors": cmd_vectors, "boards": cmd_boards, "fleet": cmd_fleet,
            "cache": cmd_cache}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
