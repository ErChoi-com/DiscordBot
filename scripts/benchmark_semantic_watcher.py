"""Benchmark the watcher's relevance filter (nomic, against the channel's field) on labelled pairs.

Since 2026-11-09 the watcher has no keyword gate: after the role, exclusion
and location filters, the semantic filter alone judges the field. The
keyword-gate pipelines are still scored, for comparison. "The bot's bars" are
the thresholds it applies today, read from .bot_state.json on the current
scale (a value retired by the scale migration means the default).

    py -3 scripts/benchmark_semantic_watcher.py sample
        For every query in data/semantic_bench/queries.json, the pool is the
        archived ATS postings that pass its location, role-filter and
        exclusion gates. It is split by the title-keyword gate: stratum A
        passes, stratum B fails. Each stratum is sampled uniformly (seeded)
        and every pair carries weight = stratum pool / stratum sample, so the
        weighted metrics estimate the whole pool. B is about 99% of that
        weight, carried by a few hundred pairs, so semantic-only precision
        rests on few pairs. Also samples a background set of random postings
        for score centring.

    py -3 scripts/benchmark_semantic_watcher.py export OUT_DIR --per-batch 110
        Writes labelling batches: the query's intent plus each posting's
        title, company and an excerpt. Labels come back as {"id", "label"}
        rows in labels.jsonl (1 = someone who set up this query would want
        the posting; field and level, location is gated separately).

    .venv/Scripts/python.exe scripts/benchmark_semantic_watcher.py score
        Scores every labelled pair and reports ranking quality per text
        variant, then the whole pipeline at thresholds chosen leave-one-
        query-out. The venv has CUDA torch; py -3 is CPU-only.

    ... score --agreement
        Compares labels.jsonl-style labels for the hand-labelled reference
        set (hand_pairs.jsonl / hand_labels.jsonl vs agreement_labels.jsonl).

    .venv/Scripts/python.exe scripts/benchmark_semantic_watcher.py live
        The live channels, each with its current keywords, filters and bars,
        on the 2026-10 set (pairs_2026-10.jsonl, labels_2026-10.jsonl, rubric
        in rubric_2026-10.txt). Its labels judge field and level apart, so
        the semantic filter is ranked on field and the whole filter chain on
        both. Strata: S = posts the bot sent (any site), A = archived ATS
        postings, KF / KN = ATS postings the keyword gate rejected with / without
        a field-word hit.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import random
import re
import sqlite3
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from services import ats_service, job_service  # noqa: E402

ARCHIVE = ROOT / "data" / "jba" / "jobs" / "jobs.db"
# Weekly zips of daily JSON arrays; the month-level zips repeat them.
ARCHIVE_ZIPS = ROOT / "data" / "jba" / "jobs"
BENCH = ROOT / "data" / "semantic_bench"
QUERIES = BENCH / "queries.json"
PAIRS = BENCH / "pairs.jsonl"
LABELS = BENCH / "labels.jsonl"
BACKGROUND = BENCH / "background.jsonl"
HAND_PAIRS = BENCH / "hand_pairs.jsonl"
HAND_LABELS = BENCH / "hand_labels.jsonl"
AGREEMENT_LABELS = BENCH / "agreement_labels.jsonl"
LIVE_PAIRS = BENCH / "pairs_2026-10.jsonl"
LIVE_LABELS = BENCH / "labels_2026-10.jsonl"
STATE = ROOT / ".bot_state.json"
DESC_KEEP = 12000
# The live channels the hand-labelled reference set was drawn for.
CHANNEL_QID = {
    "1482891850439458857": "ch_compeng", "1508610365959704626": "ch_biomed",
    "1513654492539785406": "ch_ee", "1514344239314763896": "ch_mech",
    "1546948580265168987": "ch_qa", "1547785474616074372": "ch_pcb",
}
QID_CHANNEL = {qid: cid for cid, qid in CHANNEL_QID.items()}


# ---------------------------------------------------------------------------
# sample
# ---------------------------------------------------------------------------
def _archive_rows() -> Iterator[dict[str, Any]]:
    """Every archived ATS row once: the live jobs.db, then the weekly zips back to June."""
    seen: set[str] = set()

    def rows() -> Iterator[dict[str, Any]]:
        con = sqlite3.connect(f"file:{ARCHIVE.as_posix()}?mode=ro", uri=True)
        try:
            for (blob,) in con.execute("SELECT data FROM jobs"):
                yield json.loads(blob)
        finally:
            con.close()
        for zp in sorted(ARCHIVE_ZIPS.glob("*/*-w*.zip")):
            with zipfile.ZipFile(zp) as z:
                for name in z.namelist():
                    if name.endswith(".json"):
                        yield from json.loads(z.read(name))

    for row in rows():
        if not row.get("_source_site"):
            continue  # watcher-send rows were already judged by the gate
        key = f"{row.get('title')}|{row.get('company')}".lower()
        if key not in seen:
            seen.add(key)
            yield row


class _Reservoir:
    def __init__(self, k: int, rng: random.Random) -> None:
        self.k, self.rng, self.n, self.items = k, rng, 0, []

    def add(self, item: Any) -> None:
        self.n += 1
        if len(self.items) < self.k:
            self.items.append(item)
        else:
            j = self.rng.randrange(self.n)
            if j < self.k:
                self.items[j] = item


def _slim(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": row.get("title") or "",
        "company": row.get("company") or "",
        "location_job": row.get("location") or "",
        "employment_type": row.get("employment_type") or "",
        "description": str(row.get("description") or "")[:DESC_KEEP],
    }


def cmd_sample(args: argparse.Namespace) -> None:
    queries = json.loads(QUERIES.read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    res = {(q["qid"], s): _Reservoir(n, rng) for q in queries for s, n in (("A", args.a), ("B", args.b))}
    background = _Reservoir(args.background, rng)
    loc_cache: dict[tuple[str, str], bool] = {}

    for row in _archive_rows():
        title = str(row.get("title") or "")
        if str(row.get("description") or "").strip():
            background.add(row)
        for q in queries:
            if job_service.matches_exclusion_terms(row, q["exclusion_terms"]):
                continue
            if not job_service.matches_role_filters(title, q["role_filters"]):
                continue
            key = (str(row.get("location") or ""), q["location"])
            if key not in loc_cache:
                loc_cache[key] = ats_service._matches_location(*key)
            if not loc_cache[key]:
                continue
            stratum = "A" if ats_service._matches_keywords(title, q["keywords"]) else "B"
            res[(q["qid"], stratum)].add(row)

    out: list[dict[str, Any]] = []
    for q in queries:
        for s in ("A", "B"):
            r = res[(q["qid"], s)]
            print(f"{q['qid']:12} {s}  pool={r.n:6}  sampled={len(r.items)}")
            for row in r.items:
                out.append({
                    "id": f"{q['qid']}:{s}:{len(out)}",
                    "qid": q["qid"], "stratum": s, "weight": r.n / len(r.items),
                    "keywords": q["keywords"], "location": q["location"], "role_filters": q["role_filters"],
                    **_slim(row),
                })
    BENCH.mkdir(parents=True, exist_ok=True)
    _write_jsonl(PAIRS, out)
    _write_jsonl(BACKGROUND, [_slim(r) for r in background.items])
    print(f"wrote {len(out)} pairs and {len(background.items)} background postings")


def _plain(text: str, limit: int) -> str:
    return job_service.normalize_description_text(text, max_chars=limit)


def cmd_export(args: argparse.Namespace) -> None:
    queries = {q["qid"]: q for q in json.loads(QUERIES.read_text(encoding="utf-8"))}
    pairs = _read_jsonl(Path(args.pairs) if args.pairs else PAIRS)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{
        "id": p["id"],
        "wanted": queries[p.get("qid") or CHANNEL_QID[p["channel"]]]["intent"],
        "title": p["title"], "company": p["company"], "employment_type": p.get("employment_type", ""),
        "excerpt": _plain(p["description"], 700),
    } for p in pairs]
    for i in range(0, len(rows), args.per_batch):
        _write_jsonl(out_dir / f"batch_{i // args.per_batch:02d}.jsonl", rows[i:i + args.per_batch])
    print(f"{len(rows)} rows in {-(-len(rows) // args.per_batch)} batches under {out_dir}")


# ---------------------------------------------------------------------------
# texts the semantic gate could embed
# ---------------------------------------------------------------------------
def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _job(p: dict[str, Any]) -> dict[str, Any]:
    return {"title": p["title"], "company": p["company"], "location": p["location_job"], "description": p["description"]}


def _live_texts(p: dict[str, Any]) -> list[str]:
    return job_service._semantic_candidate_texts(_job(p)) or [p["title"]]


def _title_plus_desc(p: dict[str, Any]) -> list[str]:
    desc = job_service.normalize_description_text(p["description"])
    return [f"{p['title']}. {desc}" if desc else p["title"]]


CONTENT_CACHE = BENCH / "content_cache.json"
_CONTENT_CACHE: dict[str, str] | None = None


def _content_pieces(desc: str) -> str:
    """The description reduced to the pieces the posting head labels SKILL_DUTY or ROLE_FACTS.

    Cached on disk by content hash: the head is the slow part of a run.
    """
    global _CONTENT_CACHE
    import hashlib

    if _CONTENT_CACHE is None:
        _CONTENT_CACHE = json.loads(CONTENT_CACHE.read_text(encoding="utf-8")) if CONTENT_CACHE.exists() else {}
    key = hashlib.sha1(desc.encode("utf-8")).hexdigest()
    if key not in _CONTENT_CACHE:
        from services.resumes.posting_segments import split_description
        from services.semantic.engine import get_semantic_engine

        pieces = split_description(desc) if desc.strip() else []
        preds = get_semantic_engine().predict_task(pieces, "posting", dim=768) if pieces else []
        _CONTENT_CACHE[key] = " ".join(
            pc for pc, (lab, _) in zip(pieces, preds or []) if lab in ("SKILL_DUTY", "ROLE_FACTS")
        )
        if len(_CONTENT_CACHE) % 200 == 0:
            _save_content_cache()
    return _CONTENT_CACHE[key]


def _save_content_cache() -> None:
    if _CONTENT_CACHE is not None:
        CONTENT_CACHE.write_text(json.dumps(_CONTENT_CACHE), encoding="utf-8")


def _title_plus_content(p: dict[str, Any]) -> list[str]:
    desc = job_service.normalize_description_text(_content_pieces(p["description"]))
    return [f"{p['title']}. {desc}" if desc else p["title"]]


def _title_only(p: dict[str, Any]) -> list[str]:
    return [p["title"]]


def _query_old(q: dict[str, Any]) -> str:
    """The watcher's query before 2026-11-09: "keywords | location | role"."""
    role_text = " ".join(str(v).strip() for v in q["role_filters"] if str(v).strip())
    return " | ".join(part for part in [str(q["keywords"]).strip(), str(q["location"]).strip(), role_text] if part)


def _query_live(q: dict[str, Any]) -> str:
    """The watcher's query: the channel's field alone (semantic_query_text)."""
    return job_service.semantic_query_text(q["keywords"])


def _query_no_location(q: dict[str, Any]) -> str:
    """The old query without its location part (kept for the earlier comparisons)."""
    role_text = " ".join(str(v).strip() for v in q["role_filters"] if str(v).strip())
    return " | ".join(part for part in [str(q["keywords"]).strip(), role_text] if part)


# ---------------------------------------------------------------------------
# keyword gate variants
# ---------------------------------------------------------------------------
def _gate_live(p: dict[str, Any]) -> bool:
    return ats_service._matches_keywords(p["title"], p["keywords"])


_LEVEL_WORDS = {"intern", "interns", "internship", "internships", "co-op", "coop", "co-ops", "student", "students",
                "junior", "senior", "entry", "graduate", "grad", "new", "trainee", "apprentice", "summer", "fall",
                "winter", "part-time", "full-time", "contract", "temporary", "lead", "principal", "staff", "associate"}
# Nouns that name a kind of job in every field; each says nothing about which field.
_BROAD_NOUNS = {"engineer", "engineering", "analyst", "manager", "specialist", "technician", "consultant",
                "administrator", "coordinator", "officer", "assistant", "representative"}
# Also field-leaning ones, for the strictest variant.
_ROLE_NOUNS = _BROAD_NOUNS | {"developer", "development", "designer", "scientist", "architect", "software", "hardware"}


def _gate_demoting(demoted: set[str]) -> Callable[[dict[str, Any]], bool]:
    """A title-keyword gate where the `demoted` words (and level words) only count when nothing else was given."""
    def gate(p: dict[str, Any]) -> bool:
        kw = p["keywords"]
        if not kw or not kw.strip():
            return True
        tokens = [t for t in (q or u for q, u in re.findall(r'"([^"]+)"|(\S+)', kw.lower())) if t]
        specific = [t for t in tokens if t not in _LEVEL_WORDS and t not in demoted]
        usable = specific or [t for t in tokens if t not in _LEVEL_WORDS] or tokens
        title = p["title"].lower()
        return any(re.search(r"\b" + re.escape(t) + r"\b", title) for t in usable)
    return gate


def _stem(word: str) -> str:
    # A field is named "X engineering" and its jobs "X engineer"; plurals likewise. Nothing
    # broader: "accounting" -> "account" would find "Account Executive".
    for suffix, repl in (("eering", "eer"), ("ers", "er"), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4 and not word.endswith("ss"):
            return word[: len(word) - len(suffix)] + repl
    return word


def _phrase_pattern(token: str) -> re.Pattern[str]:
    """Each word of the phrase by its stem, so "electrical engineering" also finds "Electrical Engineer"."""
    words = token.split()
    # Only a word that was actually stemmed gets its endings back; "AI" must not find "Aircraft".
    parts = [re.escape(_stem(w)) + (r"\w*" if _stem(w) != w else "") for w in words]
    return re.compile(r"\b" + r"\W+".join(parts) + r"\b", re.IGNORECASE)


def _gate_stemmed(p: dict[str, Any]) -> bool:
    """Level words and broad nouns count only when nothing else was given; phrases match by stem."""
    kw = p["keywords"]
    if not kw or not kw.strip():
        return True
    tokens = [t for t in (q or u for q, u in re.findall(r'"([^"]+)"|(\S+)', kw.lower())) if t]
    specific = [t for t in tokens if t not in _LEVEL_WORDS and t not in _BROAD_NOUNS]
    usable = specific or [t for t in tokens if t not in _LEVEL_WORDS] or tokens
    return any(_phrase_pattern(t).search(p["title"]) for t in usable)


_gate_level = _gate_demoting(set())
_gate_broad = _gate_demoting(_BROAD_NOUNS)
_gate_qualified = _gate_demoting(_ROLE_NOUNS)


def _gate_title_or_desc(p: dict[str, Any]) -> bool:
    """ats_service._matches_keywords given a description: the title, or the description naming the field.

    The watcher's gate until 2026-11-09; only per-platform script searches use it now."""
    return ats_service._matches_keywords(p["title"], p["keywords"], p.get("description") or "")


# ---------------------------------------------------------------------------
# metrics (weighted: each pair stands for `weight` postings of its stratum)
# ---------------------------------------------------------------------------
def w_auc(s: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return float("nan")
    sp, wp, sn, wn = s[pos], w[pos], s[neg], w[neg]
    order = np.argsort(sn)
    sn, wn = sn[order], wn[order]
    cum = np.concatenate([[0.0], np.cumsum(wn)])
    lo = np.searchsorted(sn, sp, side="left")
    hi = np.searchsorted(sn, sp, side="right")
    wins = cum[lo] + 0.5 * (cum[hi] - cum[lo])
    return float((wp * wins).sum() / (wp.sum() * wn.sum()))


def w_prf(keep: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float, float]:
    tp = float((w * keep * y).sum())
    kept = float((w * keep).sum())
    pos = float((w * y).sum())
    p = tp / kept if kept else float("nan")
    r = tp / pos if pos else float("nan")
    f = 2 * p * r / (p + r) if kept and pos and p + r else 0.0
    return p, r, f


def _best_bar(s: np.ndarray, y: np.ndarray, w: np.ndarray, gate: np.ndarray, beta: float) -> float:
    """The bar maximising F-beta of the pipeline (gate AND score >= bar)."""
    best, best_f = float(s.min()) - 1e-6, -1.0
    b2 = beta * beta
    for bar in np.unique(np.round(s, 3)):
        p, r, _ = w_prf(gate & (s >= bar), y, w)
        if math.isnan(p) or math.isnan(r) or p + r == 0:
            continue
        f = (1 + b2) * p * r / (b2 * p + r)
        if f > best_f:
            best, best_f = float(bar), f
    return best


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------
_DOC_CACHE: dict[tuple[int, int], tuple[np.ndarray, list[tuple[int, int]]]] = {}


def _doc_vectors(rows: list[dict[str, Any]], texts_for: Callable) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Document embeddings of every row's candidate texts, once per (row set, text variant)."""
    key = (id(rows), id(texts_for))
    if key not in _DOC_CACHE:
        from services.semantic.engine import get_semantic_engine

        flat, spans = [], []
        for r in rows:
            t = texts_for(r)
            spans.append((len(flat), len(flat) + len(t)))
            flat.extend(t)
        dv = get_semantic_engine().encode(flat, dim=768, task_type="search_document", batch_size=32)
        _DOC_CACHE[key] = (np.asarray(dv), spans)
        _save_content_cache()
    return _DOC_CACHE[key]


def _encode_scores(pairs: list[dict[str, Any]], queries: dict[str, dict[str, Any]],
                   texts_for: Callable[[dict[str, Any]], list[str]],
                   query_for: Callable[[dict[str, Any]], str],
                   background: list[dict[str, Any]] | None = None) -> np.ndarray:
    """Best cosine of each pair's texts against its query; minus the query's background mean if given."""
    from services.semantic.engine import get_semantic_engine

    eng = get_semantic_engine()
    qtext = {qid: query_for(q) for qid, q in queries.items()}
    qids = sorted(qtext)
    qv = dict(zip(qids, eng.encode([qtext[i] for i in qids], dim=768, task_type="search_query")))
    dv, spans = _doc_vectors(pairs, texts_for)
    scores = np.array([float(np.max(dv[a:b] @ qv[p["qid"]])) for p, (a, b) in zip(pairs, spans)])
    if background:
        bv, _ = _doc_vectors(background, texts_for)
        centre = {qid: float(np.mean(bv @ qv[qid])) for qid in qids}
        scores = scores - np.array([centre[p["qid"]] for p in pairs])
    return scores


def cmd_score(args: argparse.Namespace) -> None:
    if args.agreement:
        return cmd_agreement()
    queries = {q["qid"]: q for q in json.loads(QUERIES.read_text(encoding="utf-8"))}
    labels = {r["id"]: int(r["label"]) for r in _read_jsonl(LABELS)}
    pairs = [p for p in _read_jsonl(PAIRS) if p["id"] in labels]
    if not pairs:
        sys.exit(f"no labelled pairs: write {LABELS.relative_to(ROOT)} first")
    background = _read_jsonl(BACKGROUND)
    y = np.array([labels[p["id"]] for p in pairs])
    w = np.array([p["weight"] for p in pairs])
    qid = np.array([p["qid"] for p in pairs])
    in_a = np.array([p["stratum"] == "A" for p in pairs])
    print(f"{len(pairs)} labelled pairs over {len(queries)} queries; "
          f"{int(y.sum())} relevant ({int(y[in_a].sum())} in stratum A, {int(y[~in_a].sum())} in B)")
    print(f"weighted relevant share of the pool: {float((w * y).sum() / w.sum()):.3f}; "
          f"of stratum A (what the keyword gate passes): {float((w * y)[in_a].sum() / w[in_a].sum()):.3f}\n")

    text_variants: dict[str, Callable] = {
        "live": _live_texts,
        "title only": _title_only,
        "title+desc": _title_plus_desc,
        "title+content pieces": _title_plus_content,
    }
    query_variants: dict[str, Callable] = {
        "live query": _query_live, "old query": _query_old, "no location": _query_no_location,
    }

    def mean_per_query_auc(s: np.ndarray, m: np.ndarray) -> float:
        per = [w_auc(s[m & (qid == q)], y[m & (qid == q)], w[m & (qid == q)]) for q in queries]
        per = [v for v in per if not math.isnan(v)]
        return sum(per) / len(per)

    # The watcher's semantic filter sees every pair now (no keyword gate), so the
    # whole pool is the headline; stratum A alone is kept for the old comparisons.
    every = np.ones(len(pairs), bool)
    scored: dict[str, np.ndarray] = {}
    print(f"{'text':22} {'query':14} {'centred':8} {'pooled AUC':>10} {'mean per-query AUC':>19} | "
          f"{'A pooled':>8} {'A per-query':>11}")
    for tn, tf in text_variants.items():
        for qn, qf in query_variants.items():
            for centred in (False, True):
                s = _encode_scores(pairs, queries, tf, qf, background if centred else None)
                name = f"{tn} | {qn} | {'centred' if centred else 'raw'}"
                scored[name] = s
                print(f"{tn:22} {qn:14} {str(centred):8} {w_auc(s, y, w):10.3f} {mean_per_query_auc(s, every):19.3f} | "
                      f"{w_auc(s[in_a], y[in_a], w[in_a]):8.3f} {mean_per_query_auc(s, in_a):11.3f}")

    gates = {"live gate": np.array([_gate_live(p) for p in pairs]),
             "qualified gate": np.array([_gate_broad(p) for p in pairs]),
             "no keyword gate": every}
    if args.desc_gate:
        gates["title-or-desc gate"] = np.array([_gate_title_or_desc(p) for p in pairs])

    shipped = scored["live | live query | raw"]
    live_bar = np.array([_live_bar(p) for p in pairs])
    print("\nWhole pipeline. Bars chosen leave-one-query-out (fit on the other queries, applied to this one).")
    print(f"{'gate':16} {'semantic':44} {'beta':>4} {'prec':>5} {'rec':>5} {'F':>5} {'keep':>6}")
    for gn, g in gates.items():
        p, r, f = w_prf(g, y, w)
        print(f"{gn:16} {'(none)':44} {'':>4} {p:5.2f} {r:5.2f} {f:5.2f} {float((w * g).sum() / w.sum()):6.3f}")
    kept = shipped >= live_bar
    p, r, f = w_prf(kept, y, w)
    print(f"{'no keyword gate':16} {'live @ the bot bars (SHIPPED)':44} {'':>4} {p:5.2f} {r:5.2f} {f:5.2f} "
          f"{float((w * kept).sum() / w.sum()):6.3f}")

    names = [n for n in scored if n.endswith("raw") or "centred" in n]
    for gn, g in gates.items():
        for name in names:
            s = scored[name]
            for beta in (1.0, 2.0):
                keep = np.zeros(len(pairs), bool)
                for q in queries:
                    m = qid == q
                    bar = _best_bar(s[~m], y[~m], w[~m], g[~m], beta)
                    keep[m] = g[m] & (s[m] >= bar)
                p, r, f = w_prf(keep, y, w)
                print(f"{gn:16} {name:44} {beta:4.0f} {p:5.2f} {r:5.2f} {f:5.2f} {float((w * keep).sum() / w.sum()):6.3f}")

    if args.bars:
        print("\nSingle global bar fit on all queries (for the default threshold):")
        for name in args.bars:
            s = scored[name]
            for gn, g in gates.items():
                for beta in (1.0, 2.0):
                    bar = _best_bar(s, y, w, g, beta)
                    p, r, f = w_prf(g & (s >= bar), y, w)
                    print(f"{gn:16} {name:44} beta={beta:.0f} bar={bar:.3f} prec={p:.2f} rec={r:.2f} F={f:.2f}")

    if args.per_query:
        name = args.per_query
        s = scored[name]
        if args.per_query_gate not in gates:
            sys.exit(f"--per-query-gate must be one of: {', '.join(gates)}")
        g = gates[args.per_query_gate]
        print(f"\nPer query, {name} behind '{args.per_query_gate}'. AUC is the score alone; "
              "LOO = leave-one-out beta=1 bar; bot = the bot's bar for that channel.")
        for q in queries:
            m = qid == q
            bar = _best_bar(s[~m], y[~m], w[~m], g[~m], 1.0)
            p, r, f = w_prf(g[m] & (s[m] >= bar), y[m], w[m])
            bp, br, bf = w_prf(g[m] & (s[m] >= live_bar[m]), y[m], w[m])
            print(f"{q:12} n={int(m.sum()):3} rel={int(y[m].sum()):3} AUC={w_auc(s[m], y[m], w[m]):.3f} "
                  f"LOO bar {bar:.3f} P {p:.2f} R {r:.2f} F {f:.2f} | bot bar {float(live_bar[m][0]):.3f} "
                  f"P {bp:.2f} R {br:.2f} F {bf:.2f}")


@functools.cache
def _live_store() -> Any:
    """The bot's state, loaded once. Read-only: the scale migration happens
    in memory and is not written back."""
    from state.store import RuntimeStore

    store = RuntimeStore(STATE)
    store.load(persist_migration=False)
    return store


def _live_settings(channel_id: str) -> dict[str, Any]:
    """The channel's settings as the bot reads them, thresholds on the current scale."""
    return _live_store().get_job_settings(int(channel_id))


def _live_bar(p: dict[str, Any]) -> float:
    """The ATS bar the bot applies to the query's channel today; the default for synthetic queries."""
    from services.semantic import thresholds

    cid = QID_CHANNEL.get(p["qid"])
    if cid is None:
        return thresholds.DEFAULT_ATS_SEMANTIC_THRESHOLD
    return job_service.channel_semantic_thresholds(_live_settings(cid))[1]


def cmd_agreement() -> None:
    hand = {r["id"]: int(r["label"]) for r in _read_jsonl(HAND_LABELS)}
    other = {r["id"]: int(r["label"]) for r in _read_jsonl(AGREEMENT_LABELS)}
    ids = sorted(set(hand) & set(other))
    if not ids:
        sys.exit(f"no overlap between {HAND_LABELS.name} and {AGREEMENT_LABELS.name}")
    a = np.array([hand[i] for i in ids])
    b = np.array([other[i] for i in ids])
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    print(f"{len(ids)} pairs; agreement {po:.3f}; Cohen's kappa {kappa:.3f}")
    print(f"hand positives {int(a.sum())}, labeller positives {int(b.sum())}, both {int((a & b).sum())}")
    for i in ids:
        if hand[i] != other[i]:
            print(f"  disagree {i}: hand={hand[i]} labeller={other[i]}")


def cmd_analyse(args: argparse.Namespace) -> None:
    """Gate variants per query, the positives each drops, and a semantic rescue path for what the gate misses."""
    queries = {q["qid"]: q for q in json.loads(QUERIES.read_text(encoding="utf-8"))}
    labels = {r["id"]: int(r["label"]) for r in _read_jsonl(LABELS)}
    pairs = [p for p in _read_jsonl(PAIRS) if p["id"] in labels]
    background = _read_jsonl(BACKGROUND)
    y = np.array([labels[p["id"]] for p in pairs])
    w = np.array([p["weight"] for p in pairs])
    qid = np.array([p["qid"] for p in pairs])
    gates = {name: np.array([fn(p) for p in pairs]) for name, fn in (
        ("live", _gate_live), ("level words demoted", _gate_level),
        ("level + broad nouns", _gate_broad), ("stemmed", _gate_stemmed),
        ("title-or-desc", _gate_title_or_desc))}
    print(f"{'gate':24} {'prec':>5} {'rec':>5} {'F':>5}")
    for gn, g in gates.items():
        pr, rc, f = w_prf(g, y, w)
        print(f"{gn:24} {pr:5.2f} {rc:5.2f} {f:5.2f}")
    print("\nper query (prec/rec):")
    print(f"{'query':12} " + " ".join(f"{gn[:14]:>14}" for gn in gates))
    for q in queries:
        m = qid == q
        cells = []
        for g in gates.values():
            pr, rc, _ = w_prf(g[m], y[m], w[m])
            cells.append(f"{pr:6.2f}/{rc:4.2f}   ")
        print(f"{q:12} " + " ".join(f"{c:>14}" for c in cells))
    ref = gates[args.gate]
    print(f"\npositives the '{args.gate}' gate drops:")
    for i in np.where((y == 1) & ~ref)[0]:
        print(f"  {pairs[i]['qid']:12} {pairs[i]['stratum']} w={w[i]:8.1f}  {pairs[i]['title']}")
    print(f"\nnegatives the '{args.gate}' gate keeps (first 40):")
    for i in np.where((y == 0) & ref)[0][:40]:
        print(f"  {pairs[i]['qid']:12} {pairs[i]['title']}")

    s = _encode_scores(pairs, queries, _title_plus_content, _query_no_location, background)
    print("\nsemantic = title+content pieces, query without location, background-centred")
    print(f"{'pipeline':44} {'prec':>5} {'rec':>5} {'F':>5}")
    for gn in ("live", args.gate):
        g = gates[gn]
        for mode in ("AND", "OR-rescue"):
            keep = np.zeros(len(pairs), bool)
            for q in queries:
                m = qid == q
                best, best_f = None, -1.0
                for bar in np.unique(np.round(s[~m], 3)):
                    k = (g[~m] & (s[~m] >= bar)) if mode == "AND" else (g[~m] | (s[~m] >= bar))
                    f = w_prf(k, y[~m], w[~m])[2]
                    if f > best_f:
                        best, best_f = bar, f
                keep[m] = (g[m] & (s[m] >= best)) if mode == "AND" else (g[m] | (s[m] >= best))
            pr, rc, f = w_prf(keep, y, w)
            print(f"{gn + ' ' + mode + ' semantic (LOQO bar)':44} {pr:5.2f} {rc:5.2f} {f:5.2f}")
    g = gates[args.gate]
    print(f"\n'{args.gate}' AND semantic at one global bar (the trade a channel threshold buys):")
    for bar in np.arange(-0.10, 0.16, 0.02):
        pr, rc, f = w_prf(g & (s >= bar), y, w)
        print(f"  bar {bar:+.2f}  prec {pr:.2f}  rec {rc:.2f}  F {f:.2f}  kept share of gate {float((w * (g & (s >= bar))).sum() / max(1e-9, (w * g).sum())):.2f}")
    print("\ncentred score distribution: positives vs negatives inside the gate")
    for lab in (1, 0):
        v = s[g & (y == lab)]
        print(f"  label {lab}: n={len(v)} p10={np.percentile(v, 10):+.3f} p50={np.percentile(v, 50):+.3f} p90={np.percentile(v, 90):+.3f}")


def _macro(keep: np.ndarray, y: np.ndarray, w: np.ndarray, qid: np.ndarray, qs) -> tuple[float, float, float]:
    """Mean over queries of precision, recall and F1 (a query with no relevant postings adds only precision)."""
    ps, rs, fs = [], [], []
    for q in qs:
        m = qid == q
        p, r, f = w_prf(keep[m], y[m], w[m])
        if not math.isnan(p):
            ps.append(p)
        elif (y[m] == 1).any():
            ps.append(0.0)
        if not math.isnan(r):
            rs.append(r)
            fs.append(f)
    return float(np.mean(ps)), float(np.mean(rs)), float(np.mean(fs))


def cmd_configs(args: argparse.Namespace) -> None:
    """Whole-pipeline configurations, judged per query and averaged, bars chosen leave-one-query-out."""
    queries = {q["qid"]: q for q in json.loads(QUERIES.read_text(encoding="utf-8"))}
    labels = {r["id"]: int(r["label"]) for r in _read_jsonl(LABELS)}
    pairs = [p for p in _read_jsonl(PAIRS) if p["id"] in labels]
    background = _read_jsonl(BACKGROUND)
    y = np.array([labels[p["id"]] for p in pairs])
    w = np.array([p["weight"] for p in pairs])
    qid = np.array([p["qid"] for p in pairs])
    qs = list(queries)
    loose = np.array([_gate_live(p) for p in pairs])
    strict = np.array([_gate_stemmed(p) for p in pairs])
    title_or_desc = np.array([_gate_title_or_desc(p) for p in pairs])
    live_s = _encode_scores(pairs, queries, _live_texts, _query_live)
    live_bar = np.array([_live_bar(p) for p in pairs])
    # "old query" variants embed "keywords | role" (the query before 2026-11-09 without its location).
    variants = {
        "title+content, old query, centred": _encode_scores(pairs, queries, _title_plus_content, _query_no_location,
                                                            background),
        "title+desc, old query, centred": _encode_scores(pairs, queries, _title_plus_desc, _query_no_location, background),
        "title only, old query, centred": _encode_scores(pairs, queries, _title_only, _query_no_location, background),
        "title+desc, old query, raw": _encode_scores(pairs, queries, _title_plus_desc, _query_no_location),
        "title+desc, field query, raw": _encode_scores(pairs, queries, _title_plus_desc, _query_live),
    }
    if args.only:
        variants = {k: v for k, v in variants.items() if any(o in k for o in args.only)}
    # What the bot embeds, raw as it scores it, and centred per query (a per-channel offset).
    variants["SHIPPED texts, field query, raw"] = live_s
    variants["SHIPPED texts, field query, centred"] = _encode_scores(pairs, queries, _live_texts, _query_live,
                                                                     background)

    def loqo(build: Callable[[np.ndarray, float], np.ndarray], s: np.ndarray) -> np.ndarray:
        bars = np.unique(np.round(np.quantile(s, np.linspace(0, 1, 81)), 3))
        keep = np.zeros(len(pairs), bool)
        for q in qs:
            m = qid == q
            others = [o for o in qs if o != q]
            best = max(bars, key=lambda b: _macro(build(s, b)[~m], y[~m], w[~m], qid[~m], others)[2])
            keep[m] = build(s, best)[m]
            chosen.append(float(best))
        overall = max(bars, key=lambda b: _macro(build(s, b), y, w, qid, qs)[2])
        bar_notes.append(f"LOQO bars {min(chosen):+.3f}..{max(chosen):+.3f}, all-data bar {overall:+.3f}")
        chosen.clear()
        return keep

    chosen: list[float] = []
    bar_notes: list[str] = []

    shipped = live_s >= live_bar
    rows = [("no semantic, live gate", loose), ("no semantic, stemmed gate", strict),
            ("SHIPPED: semantic only @ the bot's bars", shipped),
            ("live gate AND shipped semantic @ the bot's bars", loose & shipped)]
    for name, s in variants.items():
        rows.append((f"semantic only, {name}", loqo(lambda s, b: s >= b, s)))
        rows.append((f"live gate AND {name}", loqo(lambda s, b: loose & (s >= b), s)))
        rows.append((f"stemmed gate AND {name}", loqo(lambda s, b: strict & (s >= b), s)))
        rows.append((f"stemmed OR (live gate AND {name})", loqo(lambda s, b: strict | (loose & (s >= b)), s)))
    if args.desc_gate:
        s = variants["SHIPPED texts, field query, centred"]
        rows.append(("title-or-desc gate OR (live gate AND shipped centred)",
                     loqo(lambda s, b: title_or_desc | (loose & (s >= b)), s)))
    print(f"{'pipeline':62} {'macro P':>7} {'macro R':>7} {'macro F':>7} | {'pooled P':>8} {'pooled R':>8}")
    notes = iter([""] * 4 + bar_notes)
    for name, keep in rows:
        mp, mr, mf = _macro(keep, y, w, qid, qs)
        pp, pr, _ = w_prf(keep, y, w)
        print(f"{name:62} {mp:7.2f} {mr:7.2f} {mf:7.2f} | {pp:8.2f} {pr:8.2f}  {next(notes, '')}")
    for name in args.detail or []:
        keep = dict(rows)[name]
        print(f"\nper query: {name}")
        for q in qs:
            m = qid == q
            p, r, f = w_prf(keep[m], y[m], w[m])
            p0, r0, _ = w_prf(shipped[m], y[m], w[m])
            print(f"  {q:12} rel={int(y[m].sum()):3}  P {p:.2f} R {r:.2f}   (shipped P {p0:.2f} R {r0:.2f})")


def _gate_or(p: dict[str, Any]) -> bool:
    """The pre-2026-11 gate: any keyword term anywhere in the title, whole word."""
    kw = p["keywords"]
    if not kw or not kw.strip():
        return True
    tokens = [t for t in (q or u for q, u in re.findall(r'"([^"]+)"|(\S+)', kw.lower())) if t]
    title = p["title"].lower()
    return any(re.search(r"\b" + re.escape(t) + r"\b", title) for t in tokens)


def _field_terms(kw: str) -> list[str]:
    tokens = [t for t in (q or u for q, u in re.findall(r'"([^"]+)"|(\S+)', (kw or "").lower())) if t]
    return [t for t in tokens if t not in _LEVEL_WORDS and t not in _BROAD_NOUNS]


def _desc_evidence(p: dict[str, Any]) -> bool:
    """The description names the field: a multi-word field phrase, or two distinct field terms."""
    desc = p.get("description") or ""
    terms = _field_terms(p["keywords"])
    if not desc or not terms:
        return False
    found = [t for t in terms if _phrase_pattern(t).search(desc)]
    return any(" " in t for t in found) or len(set(found)) >= 2


def _has_roles(p: dict[str, Any]) -> bool:
    roles = list(p.get("role_filters") or [])
    implied = getattr(job_service, "effective_role_filters", None)
    return bool(implied(p["keywords"], roles) if implied else roles)


def _role_ok(p: dict[str, Any]) -> bool:
    """The channel's role filter as the watcher applies it, including any implied by the keywords."""
    roles = list(p.get("role_filters") or [])
    implied = getattr(job_service, "effective_role_filters", None)
    if implied:
        roles = implied(p["keywords"], roles)
    return job_service.matches_role_filters(p["title"], roles, description=p.get("description") or "",
                                            employment_type=p.get("employment_type") or "")


def _loqo_keep(build: Callable[[Any], np.ndarray], params: list[Any], y: np.ndarray, w: np.ndarray,
               qid: np.ndarray, qs: list[str]) -> tuple[np.ndarray, Any]:
    """Each query kept by the parameters that maximise macro F on the other queries; plus the all-data choice."""
    masks = [build(prm) for prm in params]
    keep = np.zeros(len(y), bool)
    for q in qs:
        m = qid == q
        others = [o for o in qs if o != q]
        best = max(range(len(params)), key=lambda i: _macro(masks[i][~m], y[~m], w[~m], qid[~m], others)[2])
        keep[m] = masks[best][m]
    overall = max(range(len(params)), key=lambda i: _macro(masks[i], y, w, qid, qs)[2])
    return keep, params[overall]


def cmd_pipeline(args: argparse.Namespace) -> None:
    """The watcher's ATS path, role filter then semantic bar, against keyword-gate variants and semantic rescue.

    The shipped watcher is the "none" gate: no keyword gate at all."""
    queries = {q["qid"]: q for q in json.loads(QUERIES.read_text(encoding="utf-8"))}
    labels = {r["id"]: int(r["label"]) for r in _read_jsonl(LABELS)}
    pairs = [p for p in _read_jsonl(PAIRS) if p["id"] in labels]
    background = _read_jsonl(BACKGROUND)
    y = np.array([labels[p["id"]] for p in pairs])
    w = np.array([p["weight"] for p in pairs])
    qid = np.array([p["qid"] for p in pairs])
    qs = list(queries)
    role = np.array([_role_ok(p) for p in pairs])
    gates = {"OR (pre-Gemini)": np.array([_gate_or(p) for p in pairs]),
             "title-or-desc": np.array([_gate_title_or_desc(p) for p in pairs]),
             "qualified": np.array([_gate_broad(p) for p in pairs]),
             "stemmed": np.array([_gate_stemmed(p) for p in pairs]),
             "none": np.ones(len(pairs), bool)}
    desc_ev = np.array([_desc_evidence(p) for p in pairs])
    has_roles = np.array([_has_roles(p) for p in pairs])
    gates["qualified | desc evidence"] = gates["qualified"] | desc_ev
    gates["stemmed | desc evidence"] = gates["stemmed"] | desc_ev
    gates["adaptive (none if role-filtered, else stemmed|desc)"] = has_roles | gates["stemmed"] | desc_ev
    if args.gates_only:
        print(f"{'gate + role filter, no semantic':58} {'macro P':>7} {'macro R':>7} {'macro F':>7} | "
              f"{'pooled P':>8} {'pooled R':>8}  keep share")
        for gn, g in gates.items():
            k = g & role
            mp, mr, mf = _macro(k, y, w, qid, qs)
            pp, pr, _ = w_prf(k, y, w)
            print(f"{gn:58} {mp:7.2f} {mr:7.2f} {mf:7.2f} | {pp:8.2f} {pr:8.2f}  {float((w * k).sum() / w.sum()):.3f}")
        if args.detail:
            g = gates[args.detail]
            print(f"\nrelevant postings '{args.detail}' + role filter drop:")
            for i in np.where((y == 1) & ~(g & role))[0]:
                print(f"  {pairs[i]['qid']:12} {'role' if not role[i] else 'gate':4} w={w[i]:7.1f}  {pairs[i]['title'][:80]}")
        return
    sems = {"live": _encode_scores(pairs, queries, _live_texts, _query_live)}
    if not args.live_only:
        sems["title+content centred"] = _encode_scores(pairs, queries, _title_plus_content, _query_no_location,
                                                       background)
    live_bar = np.array([_live_bar(p) for p in pairs])
    print(f"{len(pairs)} pairs, {int(y.sum())} relevant; role filter keeps {int(role.sum())} pairs, "
          f"{int((role & (y == 1)).sum())} relevant\n")
    hdr = f"{'pipeline':58} {'macro P':>7} {'macro R':>7} {'macro F':>7} | {'pooled P':>8} {'pooled R':>8}  params"
    print(hdr)

    def show(name: str, keep: np.ndarray, note: str = "") -> None:
        mp, mr, mf = _macro(keep, y, w, qid, qs)
        pp, pr, _ = w_prf(keep, y, w)
        print(f"{name:58} {mp:7.2f} {mr:7.2f} {mf:7.2f} | {pp:8.2f} {pr:8.2f}  {note}")

    for gn, g in gates.items():
        show(f"{gn} gate + role, no semantic", g & role)
    show("SHIPPED: role + live semantic @ the bot's bars", role & (sems["live"] >= live_bar))
    show("title-or-desc gate + role + live @ the bot's bars",
         gates["title-or-desc"] & role & (sems["live"] >= live_bar))
    margins = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 1e9]
    for sn, s in sems.items():
        bars = list(np.unique(np.round(np.quantile(s, np.linspace(0, 0.95, 40)), 3)))
        print(f"\nsemantic = {sn}")
        for gn, g in gates.items():
            keep, prm = _loqo_keep(lambda b, g=g, s=s: g & role & (s >= b), bars, y, w, qid, qs)
            show(f"{gn} AND semantic", keep, f"bar {prm:+.3f}")
            if gn == "none":
                continue
            grid = [(b, mg) for b in bars for mg in margins]
            keep, prm = _loqo_keep(lambda bm, g=g, s=s: role & (s >= bm[0]) & (g | (s >= bm[0] + bm[1])),
                                   grid, y, w, qid, qs)
            show(f"{gn} AND semantic, rescue misses at bar+margin", keep,
                 f"bar {prm[0]:+.3f} margin {prm[1]:.2f}")
    if args.detail:
        g = gates[args.detail]
        s = sems["live"]
        print(f"\nrelevant postings the '{args.detail}' gate + role filter drop:")
        for i in np.where((y == 1) & ~(g & role))[0]:
            why = "role" if not role[i] else "gate"
            print(f"  {pairs[i]['qid']:12} {why:4} live={s[i]:.3f} w={w[i]:7.1f}  {pairs[i]['title'][:80]}")


def _live_item(p: dict[str, Any]) -> dict[str, Any]:
    sites = p.get("sites") or []
    return {"title": p["title"], "company": p.get("company") or "", "location": p.get("location") or "",
            "description": p.get("description") or "", "employment_type": p.get("employment_type") or "",
            "sites": [sites] if isinstance(sites, str) else list(sites)}


def cmd_live(args: argparse.Namespace) -> None:
    """Each live channel's filter chain, run by the watcher's own functions, on the 2026-10 labels.

    Location is not applied: the labels never judged it. The semantic score is
    ranked on the field label; the chain (role and exclusion filters, then
    the bar) on field AND level. Pairs with no text to judge are kept, as the
    watcher keeps them. Weighted by the sample's weights; the best bar is fit
    on the channel's own pairs, so it flatters."""
    from config import load_config
    from services.ats_service import ATS_PLATFORMS

    # As app.py does at startup: settings.toml sets the match target and description cap.
    job_service.configure_job_service(load_config())
    pairs_path = Path(args.pairs) if getattr(args, "pairs", None) else LIVE_PAIRS
    labels_path = Path(args.labels) if getattr(args, "labels", None) else LIVE_LABELS
    labels = {r["id"]: r for r in _read_jsonl(labels_path)}
    pairs = [p for p in _read_jsonl(pairs_path) if p["id"] in labels]
    if not pairs:
        sys.exit(f"no labelled pairs: {pairs_path.name} / {labels_path.name}")
    ats_sites = set(ATS_PLATFORMS)
    by_channel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pairs:
        by_channel[p["channel"]].append(p)

    print(f"{len(pairs)} labelled pairs over {len(by_channel)} live channels\n")
    print(f"{'channel':9} {'n':>3} {'field':>5} {'want':>4} | {'AUC field':>9} {'unweighted':>10} | "
          f"{'bot bar':>7} {'P':>5} {'R':>5} {'F':>5} {'sent':>4} | {'best bar':>8} {'P':>5} {'R':>5} {'F':>5}")
    for cid, rows in by_channel.items():
        settings = _live_settings(cid)
        board_bar, ats_bar = job_service.channel_semantic_thresholds(settings)
        items = [_live_item(p) for p in rows]
        passed_ids = {id(it) for it in job_service.channel_prefilter(items, dict(settings, location=""))[0]}
        passed = np.array([id(it) in passed_ids for it in items])
        job_service.semantic_filter_items(items, str(settings.get("keywords") or ""), threshold=float("-inf"))
        s = np.array([float(it.get("semantic_score", math.inf)) for it in items])
        if not np.isfinite(s).any():
            sys.exit(f"{cid}: nothing was scored (the model failed to load, or the query is empty)")
        bars = np.array([ats_bar if ats_sites.intersection(it["sites"]) else board_bar for it in items])
        w = np.array([float(p["weight"]) for p in rows])
        field = np.array([int(labels[p["id"]]["field"]) for p in rows])
        want = np.array([int(labels[p["id"]]["label"]) for p in rows])

        judged = np.isfinite(s)
        auc_w = w_auc(s[judged], field[judged], w[judged])
        auc_u = w_auc(s[judged], field[judged], np.ones(int(judged.sum())))
        sent = passed & (s >= bars)
        p_, r_, f_ = w_prf(sent, want, w)
        best = _best_bar(np.where(judged, s, 1e9), want, w, passed, 1.0)
        bp, br, bf = w_prf(passed & (s >= best), want, w)
        name = rows[0].get("qid") or cid
        print(f"{name:9} {len(rows):3} {int(field.sum()):5} {int(want.sum()):4} | {auc_w:9.3f} {auc_u:10.3f} | "
              f"{ats_bar:7.3f} {p_:5.2f} {r_:5.2f} {f_:5.2f} {int(sent.sum()):4} | "
              f"{best:8.3f} {bp:5.2f} {br:5.2f} {bf:5.2f}")
        if args.verbose:
            print(f"  query: {job_service.semantic_query_text(str(settings.get('keywords') or ''))!r}; "
                  f"board bar {board_bar:.3f}; role filter drops {int((~passed).sum())}")
            order = np.argsort(-np.where(judged, s, 9.0))
            for i in order:
                mark = "+" if want[i] else ("f" if field[i] else " ")
                kept = "SENT" if sent[i] else ("role" if not passed[i] else "")
                print(f"    {mark} {s[i]:6.3f} {kept:4} {rows[i]['stratum']:2} {rows[i]['title'][:80]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--a", type=int, default=70, help="pairs per query from the keyword-gate-pass stratum")
    s.add_argument("--b", type=int, default=30, help="pairs per query from the keyword-gate-fail stratum")
    s.add_argument("--background", type=int, default=300)
    s.add_argument("--seed", type=int, default=20260922)
    s.set_defaults(fn=cmd_sample)
    e = sub.add_parser("export")
    e.add_argument("out_dir")
    e.add_argument("--per-batch", type=int, default=110)
    e.add_argument("--pairs", help="pairs file to export instead of pairs.jsonl")
    e.set_defaults(fn=cmd_export)
    sc = sub.add_parser("score")
    sc.add_argument("--agreement", action="store_true")
    sc.add_argument("--desc-gate", action="store_true", help="also evaluate the title-or-description keyword gate")
    sc.add_argument("--bars", nargs="*", help="variant names to fit a single global bar for")
    sc.add_argument("--per-query", help="variant name to break down per query")
    sc.add_argument("--per-query-gate", default="no keyword gate",
                    help="gate in front of --per-query (default: none, as the watcher runs)")
    sc.set_defaults(fn=cmd_score)
    an = sub.add_parser("analyse")
    an.add_argument("--gate", default="level + broad nouns")
    an.set_defaults(fn=cmd_analyse)
    cf = sub.add_parser("configs")
    cf.add_argument("--detail", nargs="*", help="pipeline names to break down per query")
    cf.add_argument("--desc-gate", action="store_true", help="also the title-or-description gate with semantic rescue")
    cf.add_argument("--only", nargs="*", help="substrings of the semantic variants to evaluate")
    cf.set_defaults(fn=cmd_configs)
    pl = sub.add_parser("pipeline")
    pl.add_argument("--live-only", action="store_true", help="score only the semantic text the bot uses today")
    pl.add_argument("--detail", help="gate name whose dropped relevant postings to list")
    pl.add_argument("--gates-only", action="store_true", help="gate and role filter only; no model")
    pl.set_defaults(fn=cmd_pipeline)
    lv = sub.add_parser("live")
    lv.add_argument("--verbose", action="store_true", help="list each channel's pairs by score")
    lv.add_argument("--pairs", help="pairs file instead of the October set, e.g. pairs_reactions.jsonl")
    lv.add_argument("--labels", help="labels file to go with --pairs, e.g. labels_reactions.jsonl")
    lv.set_defaults(fn=cmd_live)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
