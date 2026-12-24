"""Fill and read the apply queues the bot serves to an outside applying agent.

Every job watcher has its own queue and address; --channel picks the watcher
(its Discord channel id; `channels` lists the queues that exist).

    python scripts/apply_queue.py add URL --channel ID [--title T] [--company C] [--apply-url U]
                                  [--notes N] [--profile KEY] [--no-resume] [--mode normal|aggressive|strong]
    python scripts/apply_queue.py list --channel ID [--status pending]
    python scripts/apply_queue.py status ID STATUS [NOTE] --channel ID
    python scripts/apply_queue.py remove ID --channel ID
    python scripts/apply_queue.py url --channel ID
    python scripts/apply_queue.py channels

`add` takes the posting's title, company, location, date and text from the
archive (jobs.db, read-only) when it holds the link, else from the posting page
the resume build scrapes, then builds a resume for it (build_resume_pdf.build).
A URL already in the queue is not added twice. The server is
services/apply_queue.py, started by the bot.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from services.apply_queue import STATUSES, QueueStore, Registry  # noqa: E402

REGISTRY = Registry(ROOT / ".netautomate" / "queue", ROOT / ".netautomate" / "about_me.md")
JOBS_DB = ROOT / "data" / "jba" / "jobs" / "jobs.db"


def archived(url: str) -> dict[str, Any]:
    """The posting's fields from jobs.db, or {} when it isn't archived."""
    from services.archive_search import find_by_link

    if not JOBS_DB.exists():
        return {}
    conn = sqlite3.connect(f"file:{JOBS_DB.as_posix()}?mode=ro", uri=True)
    try:
        found = find_by_link(conn, url)
    finally:
        conn.close()
    if found is None:
        return {}
    record, shaped = found.record, found.shaped
    title = re.sub(r"\s*\([^)]*\)\s*$", "", str(record.get("title") or "")).strip() if record.get("type") == "job" \
        else str(record.get("title") or "")
    return {
        "title": title, "company": shaped.get("company_name") or shaped.get("company") or "",
        "location": shaped.get("location") or "", "posted": str(shaped.get("date_posted") or ""),
        "description": shaped.get("description") or "",
        "apply_url": str(record.get("job_url_direct") or shaped.get("apply_link") or ""),
    }


def add(queue: QueueStore, args: argparse.Namespace) -> dict[str, Any]:
    if existing := queue.find_url(args.url):
        return {"status": "exists", "id": existing["id"], "queue_status": existing.get("status")}
    fields = archived(args.url)
    built: dict[str, Any] = {}
    if not args.no_resume:
        from build_resume_pdf import _slug, build

        out = ROOT / ".netautomate" / "resumes" / _slug(re.sub(r"^https?://", "", args.url))
        built = build(args.url, args.profile, args.mode, out, "Ernest_Choi_Resume.pdf",
                      args.title or fields.get("title", ""))
        if built.get("status") != "ok":
            return {"status": "error", "message": built.get("message")}
    entry = queue.add({
        "posting_url": args.url,
        "apply_url": args.apply_url or fields.get("apply_url") or args.url,
        "title": args.title or fields.get("title") or built.get("title") or args.url,
        "company": args.company or fields.get("company") or built.get("company") or "",
        "location": fields.get("location") or built.get("location") or "",
        "posted": fields.get("posted", ""),
        "description": fields.get("description") or built.get("description") or "",
        "notes": args.notes, "resume_name": "Ernest_Choi_Resume.pdf",
    })
    if built.get("pdf"):
        queue.resume_path(entry["id"]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(built["pdf"], queue.resume_path(entry["id"]))
    return {"status": "added", "id": entry["id"], "title": entry["title"], "company": entry["company"],
            "text_chars": len(entry["description"]), "resume": bool(built.get("pdf"))}


def change(queue: QueueStore, args: argparse.Namespace) -> dict[str, Any]:
    if args.cmd == "add":
        return add(queue, args)
    if args.cmd == "remove":
        return {"removed": queue.remove(args.id)}
    return queue.set_status(args.id, args.status, args.note) or {"status": "error", "message": "no such id"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("url")
    a.add_argument("--title", default="")
    a.add_argument("--company", default="")
    a.add_argument("--apply-url", default="")
    a.add_argument("--notes", default="")
    a.add_argument("--no-resume", action="store_true")
    a.add_argument("--mode", choices=("normal", "aggressive", "strong"), default="normal")
    a.add_argument("--profile", default="xboxsignout._", help="resume profile (resumes_cache folder)")
    ls = sub.add_parser("list")
    ls.add_argument("--status", default="")
    st = sub.add_parser("status")
    st.add_argument("id")
    st.add_argument("status", choices=STATUSES)
    st.add_argument("note", nargs="?", default="")
    rm = sub.add_parser("remove")
    rm.add_argument("id")
    url = sub.add_parser("url")
    for command in (a, ls, st, rm, url):
        command.add_argument("--channel", type=int, required=True, help="the job watcher's Discord channel id")
    sub.add_parser("channels")
    args = parser.parse_args()

    if args.cmd == "channels":
        for channel in REGISTRY.channels():
            store = REGISTRY.store(channel)
            items = store.load()
            pending = sum(1 for i in items if i.get("status") == "pending")
            print(f"{channel} | {'on' if store.enabled() else 'off'} | {len(items)} postings, {pending} pending")
        return 0
    queue = REGISTRY.store(args.channel)

    if args.cmd in ("add", "status", "remove"):
        try:
            result = change(queue, args)
        except Exception as exc:  # one JSON line either way, for whoever reads it
            result = {"status": "error", "message": f"{type(exc).__name__}: {exc}"[:500]}
    elif args.cmd == "list":
        for item in queue.load():
            if not args.status or item.get("status") == args.status:
                print(f"{item['id']} | {item.get('status')} | {item.get('company')} | {item.get('title')} | "
                      f"{item.get('note') or ''}")
        return 0
    else:
        url_file = queue.root / "url.txt"
        print(url_file.read_text(encoding="utf-8").strip() if url_file.exists() else "(bot has not started the queue)")
        return 0
    print(json.dumps(result))
    return 0 if result.get("status") != "error" else 1


if __name__ == "__main__":
    sys.exit(main())
