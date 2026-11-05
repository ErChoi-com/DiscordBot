"""Measure frequency-learned name affixes against real tenants.

    python scripts/company_name_affixes.py collect --out names.json [--per-platform 80]
    python scripts/company_name_affixes.py sweep names.json
    python scripts/company_name_affixes.py review names.json [--share 0.15]

collect reads raw employer names the way the bot does -- each platform's
resolver page, board title or name API -- for a sample of tenants seen in the
archive (read-only), plus every Paylocity ModuleTitle already archived.
sweep learns affixes at a range of min_share thresholds, per platform and
pooled across platforms, and compares each cut with the hand-written cleaner,
printing what each threshold removes that the cleaner does not (damage
candidates) and what the cleaner removes that it misses.
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from services.company_names import DEFAULT_RESOLVERS, CompanyNameCleaner  # noqa: E402
from services.company_names.affixes import AffixLearner  # noqa: E402
from services.company_names.resolvers import SLUG_RESOLVERS  # noqa: E402

DB = ROOT / "data" / "jba" / "jobs" / "jobs.db"


def _tenants(platform: str, limit: int, rng: random.Random) -> list[tuple[str, str]]:
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "select json_extract(data,'$.company'), min(json_extract(data,'$.job_url')) "
            "from jobs where json_extract(data,'$._source_site') = ? group by 1",
            (platform,)).fetchall()
    finally:
        con.close()
    rows = [(str(c), str(u or "")) for c, u in rows if c]
    rng.shuffle(rows)
    return rows if limit <= 0 else rows[:limit]


def _workday_detail(job_url: str) -> str:
    # https://<c>.wdN.myworkdayjobs.com/<site>/job/... -> the cxs detail API.
    parsed = urlparse(job_url)
    company = parsed.netloc.split(".")[0]
    return f"{parsed.scheme}://{parsed.netloc}/wday/cxs/{company}{parsed.path}"


def _raw_name(platform: str, company: str, job_url: str) -> str | None:
    from services import ats_service as A

    if platform == "paylocity":
        return company
    if platform == "workday":
        detail = A._fetch_workday_detail(_workday_detail(job_url),
                                         A._make_headers({"Accept": "application/json"}))
        return detail.get("company_name") or None
    # The bot's resolver where there is one (it uses the posting, e.g. Lever's
    # EU host), else the harvest workflow's slug-only source.
    resolver = DEFAULT_RESOLVERS.get(platform) or SLUG_RESOLVERS[platform]
    url = resolver.url_for(company, job_url)
    body = A._fetch_name_page(url) if url else None
    return resolver.extract(body) if body else None


def collect(out: Path, per_platform: int, seed: int) -> None:
    rng = random.Random(seed)
    platforms = sorted({*DEFAULT_RESOLVERS, *SLUG_RESOLVERS, "workday", "paylocity"})
    jobs = []
    for platform in platforms:
        limit = 0 if platform == "paylocity" else per_platform
        jobs += [(platform, c, u) for c, u in _tenants(platform, limit, rng)]
    print(f"reading {len(jobs)} tenants across {len(platforms)} platforms")

    def one(job):
        try:
            return job, _raw_name(*job)
        except Exception:
            return job, None

    result: dict[str, list[dict[str, str]]] = {}
    with ThreadPoolExecutor(16) as pool:
        for (platform, company, _u), raw in pool.map(one, jobs):
            if raw and raw.strip():
                result.setdefault(platform, []).append({"company": company, "raw": raw.strip()})
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print({p: len(v) for p, v in sorted(result.items())})


# What the hand-written cleaner leaves, minus the legal suffixes the user is
# content to lose: the reference a learned cut is compared against.
LEGAL = {"llc", "inc", "ltd", "corp", "co", "gmbh", "pc", "llp", "lp", "plc",
         "corporation", "incorporated", "limited", "ag", "sa", "bv", "pllc", "pa"}


def _legal_strip(text: str) -> str:
    words = text.replace(",", " ").split()
    while len(words) > 1 and words[-1].lower().strip(".") in LEGAL:
        words.pop()
    return " ".join(words)


def _verdict(cut: str, ref: str) -> str:
    a, b = cut.lower().split(), ref.lower().split()
    if a == b:
        return "agree"
    if len(a) < len(b) and " ".join(a) in " ".join(b):
        return "over"     # cut words the reference keeps
    if len(a) > len(b) and " ".join(b) in " ".join(a):
        return "under"    # kept words the reference cuts
    return "differ"


def sweep(path: Path, shares: list[float], show: int) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    cleaner = CompanyNameCleaner()
    tidy = CompanyNameCleaner(max_length=10_000, vendor_names=())
    print("tenants:", {p: len(v) for p, v in sorted(data.items())})
    rows = [(p, r["raw"]) for p, v in data.items() for r in v]
    pooled_names = [raw for _p, raw in rows]
    for share in shares:
        learner = AffixLearner(min_share=share)
        per = {p: learner.learn([r["raw"] for r in v]) for p, v in data.items()}
        pooled = learner.learn(pooled_names)
        tally = Counter()
        both = Counter()
        over = []
        mixed = []
        for platform, raw in rows:
            ref = _legal_strip(cleaner.clean(raw) or raw)
            cut = pooled.strip(per[platform].strip(" ".join(raw.split())))
            verdict = _verdict(cut, ref)
            tally[verdict] += 1
            if verdict == "over":
                over.append((platform, raw, cut))
            combined = _legal_strip(cleaner.clean(cut) or cut)
            joint = _verdict(combined, ref)
            both[joint] += 1
            if joint != "agree":
                mixed.append((joint, platform, raw, combined, ref))
        learned = {p: [" ".join(a) for a in (*a.prefixes, *a.suffixes)] for p, a in per.items() if a}
        print(f"\n=== min_share {share:.0%}: frequency alone {dict(tally)} | with the list {dict(both)}")
        print("  pooled:", [" ".join(a) for a in (*pooled.prefixes, *pooled.suffixes)])
        for p, affixes in sorted(learned.items()):
            print(f"  {p}: {affixes}")
        for platform, raw, cut in over[:show]:
            print(f"    OVER {platform}: {raw!r} -> {cut!r}")
        for joint, platform, raw, combined, ref in mixed[:show]:
            print(f"    WITH-LIST {joint.upper()} {platform}: {raw!r} -> {combined!r} (list alone: {ref!r})")


def review(path: Path, share: float) -> None:
    """Every name the learned affixes change, under the production pipeline.

    The production learner (AffixLearner defaults, min_share overridable) per
    platform, then cleaner.clean(raw, affixes) against cleaner.clean(raw):
    each line is a label the learning changes, to be read by eye.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    cleaner = CompanyNameCleaner()
    learner = AffixLearner(min_share=share, ignore=cleaner.fixed_words)
    changed = 0
    for platform, rows in sorted(data.items()):
        affixes = learner.learn([r["raw"] for r in rows])
        print(f"\n{platform} ({len(rows)}): {[' '.join(a) for a in (*affixes.prefixes, *affixes.suffixes)]}")
        for r in rows:
            alone, learned = cleaner.clean(r["raw"]), cleaner.clean(r["raw"], affixes)
            if alone != learned:
                changed += 1
                print(f"    {r['raw']!r}: {alone!r} -> {learned!r}")
    print(f"\n{changed} of {sum(map(len, data.values()))} names changed by learning")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--per-platform", type=int, default=80)
    c.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("sweep")
    s.add_argument("path", type=Path)
    s.add_argument("--shares", default="0.02,0.05,0.1,0.2,0.3,0.5,0.7")
    s.add_argument("--show", type=int, default=8)
    r = sub.add_parser("review")
    r.add_argument("path", type=Path)
    r.add_argument("--share", type=float, default=AffixLearner().min_share)
    args = ap.parse_args()
    if args.cmd == "collect":
        collect(args.out, args.per_platform, args.seed)
    elif args.cmd == "review":
        review(args.path, args.share)
    else:
        sweep(args.path, [float(x) for x in args.shares.split(",")], args.show)


if __name__ == "__main__":
    main()
