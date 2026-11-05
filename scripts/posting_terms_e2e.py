"""Score the JD term picker end to end: old rules vs the tagger, as a resume build runs them.

posting_term_tagger.py scores the tagger on Opus-labelled content pieces
alone. A build does more: the scrape scrub, the boilerplate head, then the
gates in structured._tagged_jd_tools (credentials, employer/title words,
skip lists, names_a_skill) and, for the Skills line, the bare-acronym gate
and a cap of MAX_INJECTED_SKILLS. This runs both pickers through all of it on
the held-out employers' postings (split_rows seed 7, rebuilt from every piece
of each posting, junk included) and reports:

  - posting-level precision/recall against Opus terms (CREDENTIAL left out
    of gold, as both pickers leave it out)
  - what each gate dropped, and how often the dropped term was a gold term
  - rule terms the tagger missed: curated vs spelling-shape, and their precision
  - bare ALL-CAPS terms the tagger offers that the curated list does not know
  - the first MAX_INJECTED_SKILLS Skills candidates per posting, and their precision
  - the share of content and other characters the scrape scrub removes before any model
  - nomic passes per posting on the tagger path (should be one)

    .venv/Scripts/python.exe scripts/posting_terms_e2e.py [--artifact PATH] [--limit N]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from posting_head_context import _company, split_rows  # noqa: E402
from posting_term_tagger import CONTENT, LAB, PIECES, SAVE_DIR, lenient_match, load_rows, norm_term, score_sets  # noqa: E402

REPORT = LAB / "posting_terms_e2e_report.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifact", type=Path, default=SAVE_DIR / "posting_term_tagger.pt")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import services.resumes.posting_terms as pt
    import services.resumes.structured as st
    from services.semantic.engine import get_semantic_engine

    head = pt.load_term_tagger(args.artifact)
    pt.deployed_term_tagger = lambda: head

    rows = load_rows(PIECES)
    companies = sorted({_company(r) for r in rows})
    test_companies = {_company(rows[i]) for i in split_rows(rows, 7, 0.2, 0.1, companies)["test"]}
    postings: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        if _company(r) in test_companies:
            postings[r["pid"]].append(r)
    pids = sorted(p for p, prs in postings.items() if any(r["label"] in CONTENT for r in prs))
    if args.limit:
        pids = pids[:args.limit]

    engine = get_semantic_engine()
    calls = collections.Counter()
    real_backend = engine._backend_encode
    real_with_tokens = engine.encode_with_tokens

    def counted_backend(*a, **k):
        calls["backend"] += 1
        return real_backend(*a, **k)

    def counted_with_tokens(*a, **k):
        calls["with_tokens"] += 1
        return real_with_tokens(*a, **k)

    engine._backend_encode = counted_backend
    engine.encode_with_tokens = counted_with_tokens

    curated = {t.lower() for t in st._KNOWN_TECH_TERMS | st._KNOWN_DOMAIN_TERMS}
    old_pairs, new_pairs = [], []
    drops: list[tuple[str, str, bool]] = []
    rule_only_curated, rule_only_shape, acronyms = [], [], []
    skills_old, skills_new = [], []
    empty_skills = collections.Counter()
    passes, t_new = [], 0.0
    scrub_chars, scrub_lost, scrub_examples = collections.Counter(), collections.Counter(), []
    for n, pid in enumerate(pids, 1):
        prs = sorted(postings[pid], key=lambda r: int(r.get("idx") or 0))
        description = "\n".join(r["text"] for r in prs)
        gold = {norm_term(t["text"]) for r in prs if r["label"] in CONTENT
                for t in r["opus_terms"] if t["type"] != "CREDENTIAL"}

        scrubbed = st._scrub_listing_plumbing(description)
        flat = " ".join(scrubbed.split())
        for r in prs:
            kind = "content" if r["label"] in CONTENT else "other"
            scrub_chars[kind] += len(r["text"])
            if " ".join(r["text"].split()) not in flat:
                scrub_lost[kind] += len(r["text"])
                if kind == "content" and len(scrub_examples) < 8:
                    scrub_examples.append(r["text"][:120])

        before = sum(calls.values())
        t0 = time.time()
        tagged = pt.posting_terms(scrubbed)
        dropped: list[tuple[str, str]] = []
        new = st._tagged_jd_tools(description, tagged, (), dropped)
        t_new += time.time() - t0
        passes.append(sum(calls.values()) - before)
        old = st._rules_jd_tools(description, ())

        old_pairs.append(({norm_term(t) for t in old}, gold))
        new_pairs.append(({norm_term(t) for t in new}, gold))
        drops.extend((term, why, any(lenient_match(norm_term(term), g) for g in gold)) for term, why in dropped)
        new_norm = {norm_term(t) for t in new}
        for t in old:
            if not any(lenient_match(norm_term(t), x) for x in new_norm):
                (rule_only_curated if t.lower() in curated else rule_only_shape).append((t, gold))
        for t in new:
            if st._BARE_ACRONYM.fullmatch(t) and t.lower() not in curated and t.kind in ("TOOL", "STANDARD"):
                acronyms.append((t, t.kind, round(t.confidence, 3), norm_term(t) in gold))

        # structured._skills_line_admits is the live Skills gate; rules terms are
        # plain str, so it applies the curated-acronym rule to them as before.
        skills_old.append(([t for t in old if st._skills_line_admits(t)][:st.MAX_INJECTED_SKILLS], gold))
        skills_new.append(([t for t in new if st._skills_line_admits(t)][:st.MAX_INJECTED_SKILLS], gold))
        empty_skills["old"] += not skills_old[-1][0]
        empty_skills["new"] += not skills_new[-1][0]
        if n % 25 == 0:
            print(f"{n}/{len(pids)}", flush=True)

    def pooled(pairs):
        return {
            "per_posting": round(sum(len(t) for t, _ in pairs) / len(pairs), 2),
            "exact": round(sum(norm_term(t) in g for ts, g in pairs for t in ts) / max(1, sum(len(t) for t, _ in pairs)), 4),
            "lenient": round(sum(any(lenient_match(norm_term(t), x) for x in g) for ts, g in pairs for t in ts)
                             / max(1, sum(len(t) for t, _ in pairs)), 4),
        }

    by_reason: dict[str, list[bool]] = collections.defaultdict(list)
    examples: dict[str, list[str]] = collections.defaultdict(list)
    for term, why, hit in drops:
        by_reason[why].append(hit)
        if len(examples[why]) < 12:
            examples[why].append(f"{term}{' *' if hit else ''}")
    report = {
        "postings": len(pids),
        "old_rules": score_sets(old_pairs),
        "new_tagger": score_sets(new_pairs),
        "terms_per_posting": {"old": round(sum(len(p) for p, _ in old_pairs) / len(pids), 2),
                              "new": round(sum(len(p) for p, _ in new_pairs) / len(pids), 2)},
        "gate_drops": {why: {"n": len(h), "were_gold_lenient": round(sum(h) / len(h), 4), "examples": examples[why]}
                       for why, h in sorted(by_reason.items())},
        "rule_terms_tagger_missed": {
            "curated": {"n": len(rule_only_curated),
                        "exact": round(sum(norm_term(t) in g for t, g in rule_only_curated) / max(1, len(rule_only_curated)), 4),
                        "lenient": round(sum(any(lenient_match(norm_term(t), x) for x in g) for t, g in rule_only_curated)
                                         / max(1, len(rule_only_curated)), 4),
                        "examples": [t for t, _ in rule_only_curated[:25]]},
            "shape": {"n": len(rule_only_shape),
                      "lenient": round(sum(any(lenient_match(norm_term(t), x) for x in g) for t, g in rule_only_shape)
                                       / max(1, len(rule_only_shape)), 4),
                      "examples": [t for t, _ in rule_only_shape[:25]]},
        },
        "uncurated_bare_acronyms": {
            "n": len(acronyms),
            "exact_gold": round(sum(a[3] for a in acronyms) / max(1, len(acronyms)), 4),
            "by_confidence": {f">={c}": {"n": sum(a[2] >= c for a in acronyms),
                                         "exact_gold": round(sum(a[3] for a in acronyms if a[2] >= c)
                                                             / max(1, sum(a[2] >= c for a in acronyms)), 4)}
                              for c in (0.5, 0.7, 0.8, 0.9)},
            "not_gold": [f"{a[0]} ({a[1]} {a[2]})" for a in acronyms if not a[3]][:40],
        },
        "skills_candidates": {"old": pooled(skills_old), "new": pooled(skills_new),
                              "postings_with_none": dict(empty_skills)},
        "scrub_removed": {**{k: round(scrub_lost[k] / max(1, scrub_chars[k]), 4) for k in ("content", "other")},
                          "content_examples": scrub_examples},
        "nomic_passes_per_posting_tagger_path": dict(collections.Counter(passes)),
        "tagger_path_seconds_per_posting": round(t_new / len(pids), 3),
    }
    print(json.dumps(report, indent=1))
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
