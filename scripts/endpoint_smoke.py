"""Check a running apply queue end to end over real HTTP: the guard, every read
route, the kit, and the lint route's refusals.

    python scripts/endpoint_smoke.py <queue_url>
    APPLY_QUEUE_URL=<queue_url> python scripts/endpoint_smoke.py

<queue_url> is a watcher's whole address, key included (https://host/q/<key>).
Against the live tunnel this is the one check that the bot, cloudflared and
the named route are all up and answering together, which no in-process test
can see.

It changes nothing on the server: every request is a read, and the one POST is
refused before anything is compiled or written. It sends exactly one wrong key
per run, so a run costs one of the 8 strikes the lockout allows an address in
10 minutes. Response bodies are never printed (the kit carries the applicant's
resume template); only route, status and what was wrong.

Standard library only, so a runner needs no install to run it. Exit 1 when any
check fails.
"""
from __future__ import annotations

import json
import os
import secrets
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlsplit

#: Headers the guard puts on every answer, the 404 for a wrong key included.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "X-Robots-Tag": "noindex, nofollow",
    "Cache-Control": "no-store",
}
#: Exactly the fields of apply_queue.IndexEntry.
INDEX_FIELDS = {"id", "title", "company", "location", "updated", "page"}
#: Bot bookkeeping job/<id>.json must leave out (apply_queue._PRIVATE_FIELDS).
PRIVATE_FIELDS = {"sites", "discord_url", "status", "note"}
#: The briefs an applying agent is told to read first.
REQUIRED_DOCS = ("README.md", "rules.md", "apply-queue.md")
BODY_LIMIT = 64 * 1024
TIMEOUT = 30


@dataclass
class Answer:
    status: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> object:
        return json.loads(self.body.decode("utf-8"))


@dataclass
class Result:
    name: str
    ok: bool
    detail: str = ""


def fetch(url: str, method: str = "GET", data: bytes | None = None, content_type: str = "") -> Answer:
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("User-Agent", "jobbot-endpoint-smoke/1")
    request.add_header("Accept", "text/plain, application/json")
    if content_type:
        request.add_header("Content-Type", content_type)
    # Header names are case-insensitive and Cloudflare lowercases them, so they
    # are kept lowercased and looked up that way.
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:  # noqa: S310 (the URL is the operator's)
            return Answer(response.status, {k.lower(): v for k, v in response.headers.items()}, response.read())
    except urllib.error.HTTPError as exc:
        with exc:
            return Answer(exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read())


def _missing_security(answer: Answer) -> str:
    wrong = [k for k, v in SECURITY_HEADERS.items() if answer.headers.get(k.lower()) != v]
    if "default-src 'none'" not in answer.headers.get("content-security-policy", ""):
        wrong.append("Content-Security-Policy")
    return ", ".join(wrong)


def _expect(name: str, answer: Answer, status: int, content_type: str = "") -> Result:
    if answer.status != status:
        return Result(name, False, f"status {answer.status}, wanted {status}")
    if content_type and not answer.headers.get("content-type", "").startswith(content_type):
        return Result(name, False, f"Content-Type {answer.headers.get('content-type')!r}, wanted {content_type}")
    missing = _missing_security(answer)
    return Result(name, not missing, f"security headers wrong: {missing}" if missing else "")


def _split(queue_url: str) -> tuple[str, str]:
    """(origin, key) of https://host/q/<key>."""
    parts = urlsplit(queue_url.rstrip("/"))
    segments = parts.path.strip("/").split("/")
    if len(segments) != 2 or segments[0] != "q" or not segments[1]:
        raise ValueError("the queue URL must look like https://host/q/<key>")
    return f"{parts.scheme}://{parts.netloc}", segments[1]


def check(queue_url: str) -> list[Result]:
    origin, key = _split(queue_url)
    q = f"{origin}/q/{key}"
    results: list[Result] = []

    wrong = fetch(f"{origin}/q/{secrets.token_urlsafe(24)}/jobs.json")
    result = _expect("wrong key is refused", wrong, 404)
    if result.ok and b"<" in wrong.body:
        result = Result(result.name, False, "the refusal is HTML")
    results.append(result)

    results.append(_expect("queue folder", fetch(f"{q}/"), 200))

    index = fetch(f"{q}/jobs.json")
    result = _expect("jobs.json", index, 200, "application/json")
    entries: list[dict[str, object]] = []
    if result.ok:
        data = index.json()
        if not isinstance(data, list):
            result = Result(result.name, False, "not a JSON list")
        else:
            entries = [e for e in data if isinstance(e, dict)]
            bad = [e.get("id") for e in entries if set(e) != INDEX_FIELDS
                   or not str(e.get("page", "")).startswith(f"/q/{key}/job/")]
            if bad or len(entries) != len(data):
                result = Result(result.name, False, f"{len(bad) or len(data) - len(entries)} entries off the index shape")
            else:
                result.detail = f"{len(entries)} postings"
    results.append(result)

    job_id = str(entries[0]["id"]) if entries else ""
    if entries:
        job = fetch(f"{origin}{entries[0]['page']}")
        result = _expect("first posting opens in full", job, 200, "application/json")
        if result.ok:
            full = job.json()
            leaked = PRIVATE_FIELDS & set(full) if isinstance(full, dict) else set()
            if not isinstance(full, dict) or full.get("id") != job_id or "lint" not in full:
                result = Result(result.name, False, "not the posting it was listed as, or no lint link")
            elif leaked:
                result = Result(result.name, False, f"private fields served: {sorted(leaked)}")
        results.append(result)
    results.append(_expect("unknown posting is 404", fetch(f"{q}/job/{secrets.token_hex(4)}.json"), 404))

    listing = fetch(f"{q}/muse/")
    result = _expect("briefs folder", listing, 200)
    names = listing.body.decode("utf-8", "replace").split()
    absent = [d for d in REQUIRED_DOCS if d not in names]
    if result.ok and absent:
        result = Result(result.name, False, f"missing {absent}")
    results.append(result)
    for name in (d for d in REQUIRED_DOCS if d in names):
        doc = fetch(f"{q}/muse/{name}")
        result = _expect(f"brief {name}", doc, 200, "text/markdown")
        if result.ok and key.encode() in doc.body:
            result = Result(result.name, False, "the brief contains this queue's key")
        results.append(result)
    results.append(_expect("briefs serve nothing outside the folder", fetch(f"{q}/muse/..%2Fabout_me.md"), 404))

    kit = fetch(f"{q}/kit")
    result = _expect("kit", kit, kit.status if kit.status in (200, 409) else 200)
    if result.ok and kit.status == 200:
        payload = kit.json()
        if not isinstance(payload, dict) or "how" not in payload:
            result = Result(result.name, False, "no 'how' in the kit")
    elif result.ok:
        result.detail = "409: this watcher has no resume profile"
    results.append(result)

    if job_id:
        no_doc = fetch(f"{q}/lint/{job_id}", "POST", b"\\section{not a document}", "text/plain; charset=utf-8")
        results.append(_expect("lint refuses a fragment", no_doc, 400))
        too_big = fetch(f"{q}/lint/{job_id}", "POST", b"%" * BODY_LIMIT, "text/plain; charset=utf-8")
        results.append(_expect("lint refuses 64 KiB", too_big, 413))
    results.append(_expect("lint of an unknown posting is 404",
                           fetch(f"{q}/lint/{secrets.token_hex(4)}", "POST", b"\\begin{document}", "text/plain"), 404))
    return results


def main(argv: list[str]) -> int:
    url = argv[1] if len(argv) > 1 else os.environ.get("APPLY_QUEUE_URL", "")
    if not url:
        print("usage: endpoint_smoke.py <queue_url>  (or set APPLY_QUEUE_URL)", file=sys.stderr)
        return 2
    try:
        results = check(url)
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        print(f"FAIL  reach the queue: {exc}")
        return 1
    for r in results:
        print(f"{'ok  ' if r.ok else 'FAIL'}  {r.name}{f'  ({r.detail})' if r.detail else ''}")
    failed = sum(not r.ok for r in results)
    print(f"{len(results) - failed}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
