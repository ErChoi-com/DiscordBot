"""Read the employer name of every harvested ATS company, one after another.

    python scripts/harvest_company_names.py --platform bamboohr --dir data/ats_harvest
        [--max-minutes 300] [--limit 0]

Runs in .github/workflows/ats-harvest.yml, one job per platform. Reads the
platform's slug list (<platform>.json) and what the last run read
(_names_<platform>.json) from --dir, reads every slug's name page in turn, and
writes _names_<platform>.json back: {slug: {"raw": ..., "checked": date}}.

A name read this run replaces the one stored, so a renamed employer is picked
up the next week. A read that fails, or a page that names nobody, leaves what
was stored: nothing here erases a name. Nothing is marked dead either -- a
runner's failed read says nothing about whether a board exists (see the
workflow's note on validation).

Raw, not cleaned. The bot cleans with the template it learns from all of a
platform's names (services/company_names), so cleaning stays in one place and
a better rule there reaches these names too.

Slugs go stalest first -- never read, then oldest read -- so a run cut short
by --max-minutes carries on where the last one stopped instead of reading the
head of the list again.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# company_names by itself, not through services/: services/__init__ imports the
# job scrapers and their dependencies, which a runner reading names has no use
# for. The package is stdlib-only.
sys.path.insert(0, str(ROOT / "src" / "services"))

from company_names.resolvers import SLUG_RESOLVERS, NameResolver, same_board  # noqa: E402

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")
TIMEOUT = 10
# Lever's board page is ~800KB and Ashby's name sits deep in its body.
MAX_BYTES = 2_000_000
SAVE_EVERY = 500

Names = dict[str, dict[str, str]]


def names_path(directory: Path, platform: str) -> Path:
    return directory / f"_names_{platform}.json"


def fetch_text(url: str) -> str | None:
    """A page body, or None when it could not be read (not 200, refused,
    timed out) or the board redirected away from itself."""
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT, "Accept": "text/html,application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            if resp.status != 200 or not same_board(url, resp.geturl()):
                return None
            return resp.read(MAX_BYTES).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        exc.close()  # a refusal still holds its response open until closed
        return None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def load_names(path: Path) -> Names:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(slug): {"raw": str(e["raw"]), "checked": str(e.get("checked") or "")}
            for slug, e in data.items()
            if isinstance(e, dict) and isinstance(e.get("raw"), str) and e["raw"].strip()}


def save_names(path: Path, names: Names) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".json.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(names, indent=0, sort_keys=True, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def name_companies(slugs: list[str], names: Names, resolver: NameResolver,
                   fetch: Callable[[str], str | None], *, today: str,
                   deadline: float = float("inf"), limit: int = 0,
                   clock: Callable[[], float] = time.monotonic,
                   save: Callable[[Names], None] | None = None) -> Counter[str]:
    """Read each slug's name in turn, into *names*. Returns what happened, by outcome.

    Only slugs still on the list are kept, so a slug the harvester pruned
    takes its name with it.
    """
    listed = set(slugs)
    for slug in [s for s in names if s not in listed]:
        del names[slug]
    order = sorted(listed, key=lambda s: (names.get(s, {}).get("checked", ""), s))
    if limit > 0:
        order = order[:limit]
    tally: Counter[str] = Counter()
    for slug in order:
        if clock() >= deadline:
            tally["unread"] = len(order) - tally.total()
            break
        url = resolver.url_for(slug, "")
        body = fetch(url) if url else None
        raw = " ".join(resolver.extract(body).split()) if body is not None else ""
        if body is None:
            tally["failed"] += 1
        elif not raw:
            tally["unnamed"] += 1
        else:
            old = names.get(slug, {}).get("raw")
            tally["added" if old is None else "updated" if old != raw else "same"] += 1
            names[slug] = {"raw": raw, "checked": today}
        if save and tally.total() % SAVE_EVERY == 0:
            save(names)
    return tally


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--platform", required=True, choices=sorted(SLUG_RESOLVERS))
    ap.add_argument("--dir", type=Path, default=ROOT / "data" / "ats_harvest")
    ap.add_argument("--max-minutes", type=float, default=0,
                    help="stop reading after this long and save (0: no limit)")
    ap.add_argument("--limit", type=int, default=0, help="read at most this many (0: all)")
    args = ap.parse_args(argv)

    slug_file = args.dir / f"{args.platform}.json"
    try:
        slugs = [s for s in json.loads(slug_file.read_text(encoding="utf-8")) if isinstance(s, str)]
    except (OSError, ValueError) as exc:
        print(f"no slug list at {slug_file}: {exc}", file=sys.stderr)
        return 1
    out = names_path(args.dir, args.platform)
    names = load_names(out)
    start = time.monotonic()
    deadline = start + args.max_minutes * 60 if args.max_minutes > 0 else float("inf")
    tally = name_companies(slugs, names, SLUG_RESOLVERS[args.platform], fetch_text,
                           today=date.today().isoformat(), deadline=deadline,
                           limit=args.limit, save=lambda n: save_names(out, n))
    save_names(out, names)
    print(json.dumps({"platform": args.platform, "slugs": len(slugs), "named": len(names),
                      "seconds": round(time.monotonic() - start), **tally}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
