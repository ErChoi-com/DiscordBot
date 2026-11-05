"""Stand-in for the `gh` CLI covering the release subcommands db_release uses.

State lives in the JSON file named by FAKE_GH_STATE: {"releases": {tag: {...}},
"calls": [argv, ...]}. `release create` copies the asset into the state dir,
so a test can open exactly what would have been uploaded. FAKE_GH_FAIL=create
makes that subcommand exit 1 the way gh does on an auth or network error.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    state_path = Path(os.environ["FAKE_GH_STATE"])
    state = json.loads(state_path.read_text()) if state_path.exists() else {"releases": {}, "calls": []}
    state["calls"].append(argv)
    try:
        if argv[:1] != ["release"]:
            print(f"fake gh: unsupported {argv}", file=sys.stderr)
            return 2
        sub, rest = argv[1], argv[2:]
        if os.environ.get("FAKE_GH_FAIL") == sub:
            print("HTTP 401: Bad credentials", file=sys.stderr)
            return 1
        if sub == "list":
            print(json.dumps([{"tagName": t} for t in state["releases"]]))
            return 0
        if sub == "create":
            tag, asset = rest[0], Path(rest[1])
            if tag in state["releases"]:
                print(f"a release with the same tag name already exists: {tag}", file=sys.stderr)
                return 1
            notes = Path(rest[rest.index("--notes-file") + 1]).read_text(encoding="utf-8")
            kept = state_path.parent / asset.name
            shutil.copyfile(asset, kept)
            state["releases"][tag] = {"asset": str(kept), "notes": notes,
                                      "repo": rest[rest.index("--repo") + 1]}
            return 0
        if sub == "delete":
            if rest[0] not in state["releases"]:
                print("release not found", file=sys.stderr)
                return 1
            del state["releases"][rest[0]]
            return 0
        print(f"fake gh: unsupported release {sub}", file=sys.stderr)
        return 2
    finally:
        state_path.write_text(json.dumps(state))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
