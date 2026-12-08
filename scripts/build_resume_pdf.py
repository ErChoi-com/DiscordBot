"""Build a resume PDF tailored to one posting, outside Discord.

The same steps the .resumebuild handler runs (handlers.handle_resume):
rewrite -> compile -> LLM compile repair -> structured page fit -> condense.

    python scripts/build_resume_pdf.py URL [--profile xboxsignout._] [--mode normal|aggressive|strong]
        [--out DIR] [--name Ernest_Choi_Resume.pdf] [--title "Job title"]

Prints one JSON line: {"status", "pdf", "pages", "provider", "message"}.
Normal mode by default: these go out on real applications, so nothing invented.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from services.resumes.standalone_build import build  # noqa: E402


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "job"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url")
    parser.add_argument("--profile", default="xboxsignout._")
    parser.add_argument("--mode", choices=("normal", "aggressive", "strong"), default="normal")
    parser.add_argument("--out", type=Path, default=None, help="default: .netautomate/resumes/<slug of url>")
    parser.add_argument("--name", default="Ernest_Choi_Resume.pdf")
    parser.add_argument("--title", default="")
    args = parser.parse_args()
    out = args.out or ROOT / ".netautomate" / "resumes" / _slug(re.sub(r"^https?://", "", args.url))
    try:
        record = build(args.url, args.profile, args.mode, out, args.name, args.title)
    except Exception as exc:  # one JSON line either way, for the agent reading it
        record = {"status": "error", "message": f"{type(exc).__name__}: {exc}"[:500]}
    record.pop("description", None)  # scripts/apply_queue.py reads it; on the console it's noise
    print(json.dumps(record))
    return 0 if record["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
