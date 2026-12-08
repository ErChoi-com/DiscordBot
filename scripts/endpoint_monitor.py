"""Black-box check of a watcher's apply endpoint, from the outside in.

    python scripts/endpoint_monitor.py                 the public host (named_tunnel.json)
    python scripts/endpoint_monitor.py --local         the bot's own 127.0.0.1 server
    python scripts/endpoint_monitor.py --channel 123   one watcher (default: every enabled one)

Asks the endpoint what an agent would, and checks the answers against each
other and against the rules the endpoint promises:
  - the folder, jobs.json, job/, every job/<id>.json the index links to (up to
    --max-jobs), muse/ and every brief, kit: all 200, each with the security
    headers (noindex, no-store, nosniff, a CSP on the guarded answers);
  - the index, the job/ folder and the pages agree: the same ids, each page
    the posting its entry names;
  - nothing served carries the applicant's personal details: no email or
    phone number from .netautomate's personal files, and no distinctive line
    of them, anywhere in any answer;
  - a wrong key is a bare 404 (one probe: eight wrong paths in ten minutes
    lock an address out for half an hour).

Never fetches resume/<id>.pdf: asking for one starts a build that spends LLM
quota. Never prints the key; a finding names the route and the kind of leak,
never the leaked text. Exits 1 on any failure.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urljoin
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PERSONAL_FILES = ("about_me.md", "applicant-profile.md")
SLOW_SECONDS = 10.0
#: Served on purpose: kit's template_tex is the canonical resume, whose header
#: carries the applicant's email and phone (as every resume PDF does). Noted,
#: not failed. Remove an entry here to make it a failure.
EXPECTED = {("kit", "email"), ("kit", "phone number")}
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")


@dataclass
class Answer:
    status: int
    headers: dict[str, str]
    body: bytes
    seconds: float

    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")


@dataclass
class Monitor:
    base: str                       # .../q/<key>
    key: str
    secrets_: list[tuple[str, str]]  # (kind, exact text) that must never be served
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    checked: int = 0

    def _say(self, route: str, what: str) -> None:
        self.problems.append(f"{route}: {what}")

    def get(self, url: str) -> Answer:
        request = urllib.request.Request(url, headers={"User-Agent": "jobbot-endpoint-monitor/1"})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                return Answer(reply.status, dict(reply.headers), reply.read(), time.monotonic() - t0)
        except urllib.error.HTTPError as exc:
            with exc:
                return Answer(exc.code, dict(exc.headers), exc.read(), time.monotonic() - t0)

    def route(self, url: str) -> str:
        return url.replace(self.key, "<key>").split("/q/", 1)[-1]

    def fetch(self, url: str, kind: str, guarded: bool = True) -> Answer | None:
        """GET, then check status, headers, speed and leaks; None if not 200."""
        url = urljoin(self.base + "/", url)        # the index links root-relative
        name = self.route(url)
        try:
            got = self.get(url)
        except (OSError, ValueError) as exc:
            self._say(name, f"no answer ({type(exc).__name__})")
            return None
        self.checked += 1
        if got.status != 200:
            self._say(name, f"status {got.status}")
            return None
        lower = {k.lower(): v for k, v in got.headers.items()}
        wanted = {"x-robots-tag": "noindex", "cache-control": "no-store"}
        if guarded:
            wanted |= {"x-content-type-options": "nosniff", "content-security-policy": "default-src 'none'"}
        for header, has in wanted.items():
            if has not in lower.get(header, ""):
                self._say(name, f"header {header} lacks {has!r}")
        if kind not in lower.get("content-type", ""):
            self._say(name, f"content-type {lower.get('content-type', '')!r}, expected {kind}")
        if got.seconds > SLOW_SECONDS:
            self._say(name, f"slow: {got.seconds:.1f}s")
        self.leaks(name, got.text())
        return got

    def leaks(self, name: str, text: str) -> None:
        folded = " ".join(text.lower().split())
        for kind in sorted({k for k, s in self.secrets_ if s in folded}):
            if (name.split("/", 1)[-1], kind) in EXPECTED:
                self.notes.append(f"{name}: serves the applicant's {kind} (expected: the resume's header)")
            else:
                self._say(name, f"serves the applicant's {kind}")

    def run(self, max_jobs: int, wrong_key: bool = True) -> None:
        folder = self.fetch(f"{self.base}/", "text/plain")
        listed = set(folder.text().split()) if folder else set()
        index = self.fetch(f"{self.base}/jobs.json", "application/json")
        entries = json.loads(index.body) if index else []
        if index and not isinstance(entries, list):
            self._say("jobs.json", f"is a {type(entries).__name__}, not a list")
            entries = []
        ids = [str(e.get("id", "")) for e in entries if isinstance(e, dict)]
        if len(set(ids)) != len(ids):
            self._say("jobs.json", "repeats an id")
        jobs = self.fetch(f"{self.base}/job/", "text/plain")
        if jobs is not None:
            served = {line.strip().removesuffix(".json") for line in jobs.text().split() if line.strip()}
            if served != set(ids):
                self._say("job/", f"{len(served ^ set(ids))} id(s) differ from jobs.json")
        for entry in entries[:max_jobs]:
            page = self.fetch(str(entry.get("page", "")), "application/json")
            if page is None:
                continue
            posting = json.loads(page.body)
            for name in ("id", "title", "company"):
                if str(posting.get(name, "")) != str(entry.get(name, "")):
                    self._say(self.route(str(entry.get("page"))), f"{name} differs from its jobs.json entry")
        muse = self.fetch(f"{self.base}/muse/", "text/plain")
        for name in (muse.text().split() if muse else []):
            self.fetch(f"{self.base}/muse/{name.removeprefix('muse/')}", "text/markdown")
        if "kit" in listed:
            self.fetch(f"{self.base}/kit", "")
        if not wrong_key:
            return
        wrong = self.get(f"{self.base.rsplit('/', 1)[0]}/{secrets.token_urlsafe(24)}/")
        self.checked += 1
        if wrong.status != 404 or wrong.text().strip() != "Not found":
            self._say("<wrong key>/", f"status {wrong.status}, expected a bare 404")


def personal_secrets(folder: Path) -> list[tuple[str, str]]:
    """What must never be served: every email and phone number in the personal
    files, and each of their lines long and distinctive enough to be theirs."""
    found: list[tuple[str, str]] = []
    for name in PERSONAL_FILES:
        path = folder / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        found += [("email", m.lower()) for m in _EMAIL.findall(text)]
        found += [("phone number", m) for m in _PHONE.findall(text)]
        for line in text.splitlines():
            line = " ".join(line.strip(" -*#>|`").split()).lower()
            if len(line) >= 40 and not line.endswith(":"):
                found.append(("profile text", line))
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local", action="store_true", help="the bot's 127.0.0.1 server, not the public host")
    parser.add_argument("--channel", default="", help="watcher channel id (default: the one enabled)")
    parser.add_argument("--max-jobs", type=int, default=20, help="job pages to open (default 20)")
    args = parser.parse_args(argv)

    from services.apply_queue import Registry

    folder = ROOT / ".netautomate"
    registry = Registry(folder / "queue", folder / "about_me.md")
    enabled = [str(c) for c in registry.enabled_channels()]
    channels = [args.channel] if args.channel else enabled
    if not channels or any(c not in enabled for c in channels):
        print(f"endpoint monitor: no such enabled watcher; enabled: {', '.join(enabled) or 'none'}")
        return 2
    if args.local:
        host = f"http://127.0.0.1:{int(os.getenv('APPLY_QUEUE_PORT', '8765'))}"
    else:
        tunnel = folder / "queue" / "named_tunnel.json"
        host = json.loads(tunnel.read_text(encoding="utf-8")).get("host", "") if tunnel.is_file() else ""
        if not host:
            print("endpoint monitor: no public host in named_tunnel.json; use --local")
            return 2
    where = "local" if args.local else host
    failed = False
    for i, channel in enumerate(channels):
        key = registry.store(channel).key()
        monitor = Monitor(f"{host.rstrip('/')}/q/{key}", key, personal_secrets(folder))
        try:
            monitor.run(args.max_jobs, wrong_key=i == 0)
        except Exception as exc:                    # never let a traceback print the key
            monitor.problems.append(f"monitor stopped: {type(exc).__name__}: {str(exc).replace(key, '<key>')}")
        if monitor.problems:
            failed = True
            print(f"watcher {channel}: {len(monitor.problems)} problem(s) in {monitor.checked} answers from {where}")
            for problem in monitor.problems:
                print(f"  {problem}")
        else:
            print(f"watcher {channel}: ok, {monitor.checked} answers from {where}, "
                  f"{len(monitor.secrets_)} personal strings checked")
        for note in monitor.notes:
            print(f"  note: {note}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
