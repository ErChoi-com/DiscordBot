"""Reusable trial harness for .resumebuild output quality.

Three stages, each resumable and independent:

  harvest   Pull real job listings from every job channel the bot posts to
            (Discord API, paginated), scrape each posting ONCE and freeze it into
            a corpus file. Freezing matters: channels post new jobs constantly, so
            two live runs would tailor against different listings and could not be
            compared.
  run       Build resumes for a seeded sample of (listing, profile) pairs through
            the real generate_resume_rewrite path, with the frozen scrape injected.
            The same --seed/--n always yields the same pairs, so a before/after
            comparison is a rerun under a new tag.
  rerender  Replay a run's recorded render inputs (catalog + LLM selection)
            through the current render code: a noise-free before/after for any
            render/validator change, with no LLM calls.
  report    Compile every build, measure what a reader actually sees (text pulled
            from the PDF, so it is template-agnostic) and render PNGs to look at.

Usage:
  python scripts/resume_trials.py harvest [--per-channel 300] [--workers 8]
  python scripts/resume_trials.py run <tag> [--n 14] [--seed 1] [--profiles a,b|all]
                                         [--mode plain|aggressive|strong] [--workers 2]
                                         [--url <posting> ...]
  python scripts/resume_trials.py rerender <source_tag> <new_tag>
  python scripts/resume_trials.py report <tag> [--png] [--compare <other_tag>]
  python scripts/resume_trials.py argcheck <tag> [--workers 3] [--score-only]
  python scripts/resume_trials.py layout <tag> [--fill] [--limit N] [--profile p]
"""
from __future__ import annotations

import argparse
import builtins
import functools
import hashlib
import copy
import json
import math
import os
import random
import re
import statistics
import pickle
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

print = functools.partial(builtins.print, flush=True)  # noqa: A001

ROOT = Path(__file__).resolve().parent.parent
# RESUME_TRIALS_SRC points the pipeline at another checkout's src (e.g. a
# worktree of the commit before a change) so an old-code arm can be run at
# any sample size while outputs, corpus and sandboxes stay in this tree.
sys.path.insert(0, os.environ.get("RESUME_TRIALS_SRC") or str(ROOT / "src"))

TRIALS = ROOT / ".resume_lab" / "trials"
CORPUS = TRIALS / "corpus.json"
OPUS_PIECES = ROOT / ".resume_lab" / "boilerplate" / "pieces_opus.jsonl"

#: Bucket edges on scraped description length. A "thin" listing is the case
#: where tailoring has little to work with, and it has to be sampled on purpose
#: or it drowns in the rich ATS postings.
DEPTH_EDGES = (1200, 3500)


# ---------------------------------------------------------------- harvest

def _message_text(msg: dict) -> str:
    parts = [msg.get("content") or ""]
    for emb in msg.get("embeds") or []:
        for key in ("title", "description", "url"):
            if emb.get(key):
                parts.append(str(emb[key]))
        for fld in emb.get("fields") or []:
            parts.append(f"{fld.get('name', '')}: {fld.get('value', '')}")
    return "\n".join(p for p in parts if p)


def _job_channels(config) -> list[str]:
    state = json.loads(Path(config.state_path).read_text(encoding="utf-8"))
    return list(state.get("channel_job_settings") or {})


def _fetch_channel(token: str, channel_id: str, limit: int) -> list[dict]:
    import requests

    headers = {"Authorization": "Bot " + token}
    out: list[dict] = []
    before = None
    while len(out) < limit:
        url = f"https://discord.com/api/v10/channels/{channel_id}/messages?limit=100"
        if before:
            url += f"&before={before}"
        r = requests.get(url, headers=headers, timeout=30)
        if r.status_code == 429:
            time.sleep(float(r.json().get("retry_after", 1)))
            continue
        if r.status_code != 200:
            break
        page = r.json()
        if not page:
            break
        out.extend(page)
        before = page[-1]["id"]
    return out[:limit]


def _job_from_record(rec: dict):
    from services.resumes.listing import JobContext

    return JobContext(title=rec["title"], posting_url=rec["posting_url"], apply_url=rec["posting_url"],
                      source_message=rec.get("source_message") or rec["title"])


def cmd_harvest(args) -> int:
    from config import load_config
    from services.resumes.listing import extract_job_context_from_message, scrape_job_posting

    config = load_config()
    corpus = json.loads(CORPUS.read_text(encoding="utf-8")) if CORPUS.exists() else []
    known = {item["posting_url"] for item in corpus}

    fresh: dict[str, tuple[str, object]] = {}
    for cid in _job_channels(config):
        messages = _fetch_channel(config.discord_token, cid, args.per_channel)
        kept = 0
        for msg in messages:
            job = extract_job_context_from_message(_message_text(msg))
            if job is None or job.posting_url in known or job.posting_url in fresh:
                continue
            fresh[job.posting_url] = (cid, job)
            kept += 1
        print(f"channel {cid}: {len(messages)} messages, {kept} new listings")

    def scrape(item):
        cid, job = item
        try:
            s = scrape_job_posting(job.posting_url, allow_browser=False)
        except Exception as exc:  # thin/failed scrapes are data too
            return {"posting_url": job.posting_url, "channel": cid, "title": job.title,
                    "source_message": job.source_message, "scrape_error": repr(exc)[:200]}
        return {"posting_url": job.posting_url, "channel": cid, "title": job.title,
                "source_message": job.source_message, "scraped_title": s.title,
                "company": s.company, "location": s.location,
                "description": s.description, "highlights": s.highlights}

    todo = list(fresh.values())
    if args.rescrape:
        # Retry what earlier harvests could not get: failures and header-only
        # descriptions (a scraper improvement should reach the frozen corpus).
        stale = [c for c in corpus if len(c.get("description") or "") < DEPTH_EDGES[0]]
        corpus = [c for c in corpus if c not in stale]
        todo += [(c["channel"], _job_from_record(c)) for c in stale]
    print(f"scraping {len(todo)} postings")
    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for rec in pool.map(scrape, todo):
            corpus.append(rec)
            done += 1
            if done % 25 == 0:
                _write_json(CORPUS, corpus)
                print(f"  {done}/{len(todo)}")
    _write_json(CORPUS, corpus)
    usable = [c for c in corpus if c.get("description")]
    print(f"corpus: {len(corpus)} listings, {len(usable)} with descriptions -> {CORPUS}")
    return 0


# ---------------------------------------------------------------- run

def _depth_bucket(item: dict) -> str:
    n = len(item.get("description") or "")
    return "thin" if n < DEPTH_EDGES[0] else "mid" if n < DEPTH_EDGES[1] else "rich"


def distinct_profiles() -> list[str]:
    """Every profile with a usable template, deduped by content so copies of
    the default template count as one resume, not several."""
    from services.resumes.listing import _template_placeholders
    from services.resumes.resume import RESUMES_CACHE_ROOT
    from services.resumes.structured import load_structured_profile

    seen: dict[str, str] = {}
    for d in sorted(RESUMES_CACHE_ROOT.iterdir()):
        tpl = d / "template.tex"
        text = tpl.read_text(encoding="utf-8", errors="ignore") if tpl.is_file() else ""
        if "\\documentclass" not in text or len(_template_placeholders(text)) >= 3:
            continue  # production stops these before any LLM call
        # Byte hashes miss copies that differ only in whitespace or a URL, so
        # structured profiles are keyed by the entries a build would actually use.
        sandbox = sandbox_profile(d.name)
        catalog = load_structured_profile(sandbox / "template.tex", sandbox / "baseinfo.txt")
        basis = (repr([(e.section, e.bullets) for e in catalog.entries]).encode("utf-8")
                 if catalog is not None else tpl.read_bytes())
        seen.setdefault(hashlib.sha1(basis).hexdigest(), d.name)
    return sorted(seen.values())


def sample_pairs(corpus: list[dict], profiles: list[str], n: int, seed: int) -> list[tuple[dict, str]]:
    """Deterministic, depth-stratified, one channel per slot where possible."""
    rng = random.Random(seed)
    usable = [c for c in corpus if (c.get("description") or "").strip()]
    buckets: dict[str, list[dict]] = {"thin": [], "mid": [], "rich": []}
    for item in sorted(usable, key=lambda c: c["posting_url"]):
        buckets[_depth_bucket(item)].append(item)
    for items in buckets.values():
        rng.shuffle(items)
    order = ["thin", "mid", "rich"]
    picked: list[dict] = []
    seen_company: set[str] = set()
    i = 0
    while len(picked) < n and any(buckets.values()):
        items = buckets[order[i % 3]]
        i += 1
        while items:
            cand = items.pop()
            key = (cand.get("company") or cand["title"]).lower()
            if key not in seen_company:
                seen_company.add(key)
                picked.append(cand)
                break
    prof = list(profiles)
    rng.shuffle(prof)
    return [(item, prof[k % len(prof)]) for k, item in enumerate(picked)]


_SANDBOX_LOCK = threading.Lock()


def sandbox_profile(profile: str) -> Path:
    """A copy of the profile folder to build from. Loading a profile can rewrite
    its files (auto-tagging, repairs), and trials must never edit a real user's
    resume. Re-copied whenever the real profile changed since the last copy:
    a copy kept from 2026-09-11 had trials judging a resume two months out of
    date (2026-11-19). Locked, since parallel builds share one copy."""
    import shutil

    from services.resumes.resume import RESUMES_CACHE_ROOT

    src = RESUMES_CACHE_ROOT / profile
    dest = TRIALS / "sandbox" / profile
    stamp = dest / ".copied_from_mtime"
    newest = str(max(p.stat().st_mtime_ns for p in src.iterdir() if p.is_file()))
    with _SANDBOX_LOCK:
        if not stamp.exists() or stamp.read_text(encoding="utf-8") != newest:
            shutil.rmtree(dest, ignore_errors=True)
            shutil.copytree(src, dest)
            stamp.write_text(newest, encoding="utf-8")
    return dest


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50] or "job"


def _freeze_urls(corpus: list[dict], urls: list[str]) -> list[dict]:
    """Scrape and freeze each URL the corpus lacks, as harvest would."""
    from services.resumes.listing import scrape_job_posting

    known = {item["posting_url"] for item in corpus}
    added = False
    for url in urls:
        if url in known:
            continue
        s = scrape_job_posting(url, allow_browser=False)
        if not (s.description or "").strip():
            raise SystemExit(f"no description scraped from {url}")
        corpus.append({"posting_url": url, "channel": "manual", "title": s.title or url,
                       "source_message": s.title or url, "scraped_title": s.title,
                       "company": s.company, "location": s.location,
                       "description": s.description, "highlights": s.highlights})
        known.add(url)
        added = True
        print(f"froze {url}: {len(s.description)} description chars")
    if added:
        _write_json(CORPUS, corpus)
    return corpus


def cmd_run(args) -> int:
    from config import load_config
    from services.resumes.configkey import load_gemini_settings
    import services.resumes.listing as listing
    import services.resumes.providers as providers
    from services.resumes.listing import JobContext, ScrapedJobPosting, generate_resume_rewrite

    # Record the exact render inputs (catalog, LLM selection, JD tools) of each
    # build so `rerender` can replay them through changed render code with no
    # new LLM call -- the only comparison free of provider/sampling noise.
    # Recorded at structured_refit, the one render entry point listing calls:
    # patching listing.render_structured_resume recorded nothing once listing
    # stopped calling it directly, and every run since lost rerender and page fit.
    captured = threading.local()
    real_refit = listing.structured_refit

    def recording_refit(*r_args, **r_kwargs):
        captured.inputs = (r_args, r_kwargs)
        return real_refit(*r_args, **r_kwargs)

    listing.structured_refit = recording_refit

    # Context cost: every LLM call a build makes, and its prompt size.
    real_iter = providers._iter_provider_responses

    def recording_iter(settings_, prompt, *i_args, **i_kwargs):
        if not captured.prompts:  # the first call is the main rewrite prompt
            captured.main_sections = prompt_sections(prompt)
        captured.prompts.append(len(prompt))
        return real_iter(settings_, prompt, *i_args, **i_kwargs)

    providers._iter_provider_responses = recording_iter

    # The selection as the writer returned it, before the auditor reverts,
    # cuts or adds figures -- so an audit change can be replayed without a new
    # build.
    import services.resumes.resume_auditor as resume_auditor

    real_audit = resume_auditor.run_resume_audit

    def recording_audit(settings_, catalog_, selection_, *a_args, **a_kwargs):
        captured.pre_audit = copy.deepcopy(selection_)
        return real_audit(settings_, catalog_, selection_, *a_args, **a_kwargs)

    resume_auditor.run_resume_audit = recording_audit

    # What the nomic engine decided on each build: posting pieces the
    # boilerplate head cut, JD keyword margins, owned-skill cosines. Without
    # this a run shows only the final page, not whether the model fed it sense.
    import services.resumes.posting_classifier as posting_classifier
    import services.resumes.structured as structured

    def _trace(key: str, value) -> None:
        trace = getattr(captured, "semantic", None)
        if trace is not None:
            trace.setdefault(key, []).append(value)

    real_mask = posting_classifier._nomic_boilerplate_mask

    def recording_mask(pieces, threshold, company_context_threshold=None):
        mask = real_mask(pieces, threshold, company_context_threshold)
        # The bullet prompt's excerpt also drops company copy; trace it apart
        # from the boilerplate cut every other caller makes.
        key = "boilerplate" if company_context_threshold is None else "prompt_excerpt"
        _trace(key, {"kept": None if mask is None else sum(mask), "pieces": len(pieces),
                     "dropped": [p for p, k in zip(pieces, mask or []) if not k]})
        return mask

    posting_classifier._nomic_boilerplate_mask = recording_mask
    # Patched where each is looked up: the structured package's submodules.
    real_terms = structured.listing_keywords.score_skill_terms

    def recording_terms(terms):
        margins = real_terms(terms)
        _trace("skill_terms", margins and {t: round(m, 3) for t, m in margins.items()})
        return margins

    structured.listing_keywords.score_skill_terms = recording_terms
    real_skill_scores = structured.skills._semantic_skill_scores

    def recording_skill_scores(items, jd_text):
        scores = real_skill_scores(items, jd_text)
        _trace("owned_skills", scores and {t: round(s, 3) for t, s in scores.items()})
        return scores

    structured.skills._semantic_skill_scores = recording_skill_scores
    structured.skills_section._semantic_skill_scores = recording_skill_scores

    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    out = TRIALS / "runs" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    # The pair list is pinned per run: the corpus keeps growing, so a later
    # comparison arm replays the exact pairs instead of re-sampling.
    pinned = out / "pairs.json"
    source = TRIALS / "runs" / args.same_as / "pairs.json" if args.same_as else pinned
    # A pinned pair may carry its own [mode, directive] (the argcheck suite
    # does); a plain [url, profile] pair builds with --mode/--directive.
    if args.url:
        # Named postings: freeze any not yet in the corpus, then build each one
        # for every requested profile.
        corpus = _freeze_urls(corpus, args.url)
        by_url = {c["posting_url"]: c for c in corpus}
        profiles = distinct_profiles() if args.profiles == "all" else args.profiles.split(",")
        pairs = [(by_url[u], p) for u in args.url for p in profiles]
    elif source.exists():
        by_url = {c["posting_url"]: c for c in corpus}
        pairs = [(by_url[u], p, *rest) for u, p, *rest in json.loads(source.read_text(encoding="utf-8"))]
    else:
        profiles = distinct_profiles() if args.profiles == "all" else args.profiles.split(",")
        pairs = sample_pairs(corpus, profiles, args.n, args.seed)
    _write_json(pinned, [(item["posting_url"], p, *rest) for item, p, *rest in pairs])
    settings = load_gemini_settings(load_config())

    def build(index_pair):
        index, (item, profile, *rest) = index_pair
        mode, directive = rest if rest else (args.mode, args.directive)
        dest = out / f"{index:03d}-{_slug(profile)}-{_slug(item['title'])}.json"
        if dest.exists():
            return f"[{index}] skip {dest.name}"
        pdir = sandbox_profile(profile)
        scraped = ScrapedJobPosting(
            title=item.get("scraped_title") or item["title"], company=item.get("company"),
            location=item.get("location"), description=item["description"],
            highlights=item.get("highlights") or [], source_url=item["posting_url"])
        job = JobContext(title=item["title"], posting_url=item["posting_url"],
                         apply_url=item["posting_url"], source_message=item.get("source_message") or item["title"])
        started = time.time()
        captured.inputs = None
        captured.pre_audit = None
        captured.prompts = []
        captured.main_sections = {}
        captured.semantic = {}
        baseinfo = pdir / "baseinfo.txt"
        instructions = pdir / "instructions.txt"
        try:
            # Same inputs the .resumebuild handler passes (handlers.py).
            result = generate_resume_rewrite(
                settings, job, cache_name=None,
                baseinfo_paths=[baseinfo] if baseinfo.exists() else [],
                support_paths=[instructions] if instructions.exists() else [],
                template_path=pdir / "template.tex",
                scraper=lambda _u, _s=scraped: _s,
                aggressive=mode in ("aggressive", "strong"),
                strong_aggressive=mode == "strong",
                user_directive=directive)
            rec = {"status": result.status, "message": result.message,
                   "provider": result.used_provider, "latex": result.latex_document,
                   "rewritten_resume": result.rewritten_resume,
                   "llm_calls": len(captured.prompts), "prompt_chars": sum(captured.prompts),
                   "prompt_chars_max": max(captured.prompts, default=0),
                   "main_prompt_sections": captured.main_sections,
                   "semantic": captured.semantic}
        except Exception as exc:
            rec = {"status": "error", "message": repr(exc)[:500]}
        rec.update({"index": index, "profile": profile, "title": item["title"], "directive": directive,
                    "posting_url": item["posting_url"], "depth": _depth_bucket(item),
                    "description_chars": len(item["description"]), "mode": mode,
                    "elapsed_s": round(time.time() - started, 1)})
        if captured.inputs is not None:
            dest.with_suffix(".render.pkl").write_bytes(pickle.dumps(captured.inputs))
        if captured.pre_audit is not None:
            dest.with_suffix(".preaudit.pkl").write_bytes(pickle.dumps(captured.pre_audit))
        _write_json(dest, rec)
        return f"[{index}] {rec['status']} {rec['elapsed_s']}s {profile} | {item['title'][:60]}"

    print(f"{len(pairs)} pairs over {len(set(p for _, p, *_ in pairs))} profiles -> {out}")
    with ThreadPoolExecutor(args.workers) as pool:
        for line in pool.map(build, enumerate(pairs, start=1)):
            print(line)
    return 0


def cmd_boilerplate(args) -> int:
    """Score every posting piece the nomic boilerplate head sees in a build.

    Runs strip_listing_plumbing with the head switched off, so what is scored is
    exactly the text that reaches retain_resume_relevant_text after the regex
    scrubs. Writes one record per piece (full class probabilities) to
    trials/boilerplate/<tag>.jsonl and prints how much each threshold would cut.
    """
    import numpy as np

    import services.resumes.structured as structured
    from services.resumes.posting_classifier import BOILERPLATE_LABEL, NOMIC_DIM, NOMIC_THRESHOLD
    from services.resumes.posting_segments import split_description
    from services.semantic.engine import get_semantic_engine
    from services.semantic.prompts import TASK_CLASSIFICATION

    corpus = [c for c in json.loads(CORPUS.read_text(encoding="utf-8"))
              if (c.get("description") or "").strip() and not c.get("scrape_error")]
    random.Random(args.seed).shuffle(corpus)
    corpus = corpus[:args.n]
    engine = get_semantic_engine()
    weight, bias, classes = engine.get_task_weights("posting", dim=NOMIC_DIM)
    structured.jd_text.retain_resume_relevant_text = lambda text: text  # score, don't cut

    out = TRIALS / "boilerplate" / f"{args.tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    thresholds = (0.5, 0.6, 0.7, NOMIC_THRESHOLD, 0.9)
    cut_chars = dict.fromkeys(thresholds, 0)
    labels: dict[str, int] = {}
    raw_chars = pre_chars = pieces_total = 0
    started = time.time()
    with out.open("w", encoding="utf-8") as fh:
        for index, item in enumerate(corpus, start=1):
            raw = item["description"]
            pre = structured.strip_listing_plumbing(raw)
            pieces = split_description(pre)
            raw_chars += len(raw)
            pre_chars += len(pre)
            if not pieces:
                continue
            vecs = engine.encode([p.strip() for p in pieces], dim=NOMIC_DIM,
                                 task_type=TASK_CLASSIFICATION, normalize=True)
            logits = np.atleast_2d(vecs) @ weight.T + bias
            probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probs /= probs.sum(axis=-1, keepdims=True)
            for piece, row in zip(pieces, probs):
                label = classes[int(np.argmax(row))]
                p_bp = float(row[classes.index(BOILERPLATE_LABEL)])
                labels[label] = labels.get(label, 0) + 1
                for t in thresholds:
                    if label == BOILERPLATE_LABEL and p_bp >= t:
                        cut_chars[t] += len(piece)
                fh.write(json.dumps({"url": item["posting_url"], "company": item.get("company"),
                                     "label": label, "p_boilerplate": round(p_bp, 3),
                                     "probs": {c: round(float(v), 3) for c, v in zip(classes, row)},
                                     "piece": piece}, ensure_ascii=False) + "\n")
            pieces_total += len(pieces)
            if index % 25 == 0:
                print(f"{index}/{len(corpus)} postings, {pieces_total} pieces, {time.time() - started:.0f}s")

    print(f"\n{len(corpus)} postings, {pieces_total} pieces -> {out}")
    print(f"regex scrubs removed {100 * (1 - pre_chars / max(raw_chars, 1)):.1f}% of description chars")
    print("head argmax labels: " + ", ".join(f"{k} {v}" for k, v in sorted(labels.items(), key=lambda kv: -kv[1])))
    for t in thresholds:
        mark = "  <- live" if t == NOMIC_THRESHOLD else ""
        print(f"cut at p>={t:.2f}: {100 * cut_chars[t] / max(pre_chars, 1):5.1f}% of remaining chars{mark}")
    return 0


def cmd_boilerplate_diff(args) -> int:
    """Pieces one boilerplate cut drops and the other keeps, over the same corpus
    sample as `boilerplate`, judged by the Opus labels (--labels): a dropped
    SKILL_DUTY or ROLE_FACTS piece is real content lost, a dropped BOILERPLATE
    or COMPANY_CONTEXT piece is the point. Pieces the labels never saw are
    counted apart, unjudged.

    Compares the live linear head at NOMIC_THRESHOLD with the linear head at
    --at, or with --context-head PATH at its own calibrated thresholds. --dump
    writes every piece only one side drops, with its label, for a hand audit."""
    import collections

    import services.resumes.posting_classifier as posting_classifier
    import services.resumes.structured as structured
    from services.resumes.posting_classifier import NOMIC_THRESHOLD
    from services.resumes.posting_segments import split_description

    labels = {}
    for line in Path(args.labels).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if not row.get("uncertain"):
                labels[row["text"].strip()] = row["label"]
    real = {"SKILL_DUTY", "ROLE_FACTS"}
    corpus = [c for c in json.loads(CORPUS.read_text(encoding="utf-8"))
              if (c.get("description") or "").strip() and not c.get("scrape_error")]
    random.Random(args.seed).shuffle(corpus)
    corpus = corpus[:args.n]
    real_retain = structured.retain_resume_relevant_text
    real_head = posting_classifier._context_head
    base = f"linear@{NOMIC_THRESHOLD}"
    if args.context_head:
        from services.resumes.posting_context import load_context_head

        head = load_context_head(Path(args.context_head))
        cand = f"context@{head.thresholds['BOILERPLATE']}/{head.thresholds['COMPANY_CONTEXT']}"
        configs = {base: (None, NOMIC_THRESHOLD), cand: (head, None)}
    elif args.at is not None:
        cand = f"linear@{args.at}"
        configs = {base: (None, NOMIC_THRESHOLD), cand: (None, args.at)}
    else:
        raise SystemExit("boilerplate-diff needs --at or --context-head")
    chars = {name: 0 for name in configs}
    bullet_chars = {name: 0 for name in configs}
    dump = []
    try:
        for index, item in enumerate(corpus, start=1):
            kept = {}
            for name, (ctx_head, t) in configs.items():
                posting_classifier._context_head = lambda h=ctx_head: h
                structured.jd_text.retain_resume_relevant_text = functools.partial(real_retain, nomic_threshold=t)
                text = structured.strip_listing_plumbing(item["description"])
                chars[name] += len(text)
                bullet_chars[name] += len(structured.strip_listing_plumbing(item["description"], drop_company_context=True))
                kept[name] = set(split_description(text))
            for dropper, keeper in ((cand, base), (base, cand)):
                for piece in sorted(kept[keeper] - kept[dropper]):
                    label = labels.get(piece.strip())
                    dump.append({"dropped_by": dropper, "label": label, "company": item.get("company"),
                                 "title": item["title"], "text": piece})
                    if label in real:
                        print(f"  {dropper} drops {label}: {piece[:90]!r} ({item.get('company') or ''})")
            if index % 25 == 0:
                print(f"{index}/{len(corpus)}")
    finally:
        structured.jd_text.retain_resume_relevant_text = real_retain
        posting_classifier._context_head = real_head
    print(f"\nprompt text chars: {chars[base]} {base} -> {chars[cand]} {cand}")
    print(f"bullet prompt chars (company copy dropped too): {bullet_chars[base]} -> {bullet_chars[cand]}")
    for name in (cand, base):
        mine = [d for d in dump if d["dropped_by"] == name]
        by_label: collections.Counter = collections.Counter()
        for d in mine:
            by_label[d["label"] or "unlabelled"] += len(d["text"])
        lost = sum(v for k, v in by_label.items() if k in real)
        print(f"only {name} drops {len(mine)} pieces: real content {lost} chars, "
              + ", ".join(f"{k} {v}" for k, v in by_label.most_common()))
    if args.dump:
        Path(args.dump).write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in dump) + "\n", encoding="utf-8")
        print(f"{sum(d['dropped_by'] == cand for d in dump)} pieces dropped only by {cand}, "
              f"{sum(d['dropped_by'] == base for d in dump)} only by {base}: {args.dump}")
    return 0


# ---------------------------------------------------------------- argcheck

def parse_rendered(latex: str) -> dict[str, list[tuple[str, list[str]]]]:
    """Section -> [(entry header line, [bullet texts])] from a rendered .tex.
    Template-agnostic: an entry header is the last content line before an
    itemize, a bullet is an \\item line."""
    sections: dict[str, list[tuple[str, list[str]]]] = {}
    current: list | None = None
    last_line = ""
    for raw in (latex or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        heading = re.match(r"\\section\*?\{([^}]*)\}", line)
        if heading:
            current = sections.setdefault(heading.group(1).strip(), [])
            continue
        if current is None:
            continue
        # Two list conventions: itemize/\item, and Jake-style
        # \resumeItemListStart/\resumeItem{...} (rickydisappoints), which this
        # read as one bullet a resume until 2026-11-19.
        if line.startswith(("\\begin{itemize}", "\\resumeItemListStart")):
            current.append((last_line, []))
        elif line.startswith("\\resumeItem{") and line.endswith("}") and current:
            current[-1][1].append(line[len("\\resumeItem{"):-1].strip())
        elif line.startswith("\\item") and current:
            current[-1][1].append(line[len("\\item"):].strip())
        elif not line.startswith(("\\end{", "\\smallskip", "\\vspace", "\\resumeItemListEnd")):
            last_line = line
    return sections


def _plain(bullet: str) -> str:
    return " ".join(re.sub(r"\\[a-zA-Z]+\*?|[{}$\\]", " ", bullet).split())


_FIGURE_RE = re.compile(r"\d[\d,.]*\s*\\?%|\$\s*\d|\b\d{2,}\b|\b\d+\+?\s+[a-z]+s\b")
_FRENCH_WORDS = frozenset("le la les des du de et pour avec une un dans sur par aux au en est".split())
_TEACH_RE = re.compile(r"\b(teach|taught|mentor|coach|tutor|student|instruct|lesson|curricul|learner)", re.I)
_FIRMWARE_RE = re.compile(r"\b(firmware|embedded|microcontroller|HCS12|RTOS|bare-metal|C/C\+\+)", re.I)


def argcheck_metrics(rec: dict) -> dict:
    """What a reader of the rendered page can check a directive against."""
    doc = parse_rendered(rec.get("latex") or "")
    bullets = [b for entries in doc.values() for _, items in entries for b in items]
    plain = [_plain(b) for b in bullets]
    summary = json.loads(rec["rewritten_resume"]) if rec.get("rewritten_resume") else {}
    keywords = [k.lower() for k in summary.get("keywords") or []]
    experience = next((v for k, v in doc.items() if "experience" in k.lower()), [])
    projects = [b for k, v in doc.items() if "project" in k.lower() for _, items in v for b in items]
    n = max(len(bullets), 1)
    return {
        "bullets": len(bullets),
        "figure_pct": round(100 * sum(bool(_FIGURE_RE.search(p)) for p in plain) / n),
        "words_mean": round(statistics.mean(len(p.split()) for p in plain), 1) if plain else 0,
        "words_max": max((len(p.split()) for p in plain), default=0),
        "bold": sum(b.count("\\textbf{") for b in bullets),
        "python_mentions": len(re.findall(r"\bpython\b", rec.get("latex") or "", re.I)),
        "first_experience": experience[0][0][:70] if experience else "",
        "project_bullets": len(projects),
        "teach_bullets": sum(bool(_TEACH_RE.search(p)) for p in plain),
        "firmware_bullets": sum(bool(_FIRMWARE_RE.search(p)) for p in plain),
        "french_pct": round(100 * sum(
            len(_FRENCH_WORDS & set(p.lower().split())) >= 3 for p in plain) / n),
        "keyword_pct": round(100 * sum(any(k in p.lower() for k in keywords) for p in plain) / n),
        "tailored_pct": round(100 * summary.get("tailored_bullets_used", 0)
                              / max(summary.get("visible_bullet_count") or 0, 1)),
    }


#: Weird-on-purpose tasks: each builds a listing twice, a control and a
#: treatment differing only in the argument under test, and passes when the
#: rendered page moved the way the argument asked. (id, profile, listing title
#: substring, control (mode, directive), treatment (mode, directive), metric,
#: pass test on (control value, treatment value)).
ARGCHECK_TASKS = [
    ("no-numbers", "xboxsignout._", "Senior Full Stack Software Engineer - Acquisitions",
     ("plain", ""), ("plain", "no numbers or percentages anywhere"),
     "figure_pct", lambda c, t: t <= max(10, c / 3)),
    ("short-bullets", "xboxsignout._", "Senior Software Developer, Developer Experience",
     ("plain", ""), ("plain", "keep every bullet under 15 words"),
     "words_mean", lambda c, t: t <= 17),
    ("lead-instructor", "xboxsignout._", "Senior Test Automation Engineer",
     ("plain", ""), ("plain", "put my robotics instructor job first in experience"),
     "first_experience", lambda c, t: bool(re.search(r"instructor|obotz", t, re.I))),
    ("no-python", "xboxsignout._", "Senior Quality Engineer - Test Automation, AI Testing",
     ("plain", ""), ("plain", "do not mention Python anywhere, not even in skills"),
     "python_mentions", lambda c, t: t == 0),
    ("no-bold", "xboxsignout._", "Staff Software Engineer - Platform and Cloud",
     ("plain", ""), ("plain", "no bold text in the bullets"),
     "bold", lambda c, t: t == 0),
    ("no-projects", "xboxsignout._", "Technical Analyst (New Capability",
     ("plain", ""), ("plain", "work experience only, leave out the projects section"),
     "project_bullets", lambda c, t: t == 0),
    ("teaching", "xboxsignout._", "Senior Tutor Development Specialist (preply, London)",
     ("plain", ""), ("plain", "emphasize teaching and mentoring"),
     "teach_bullets", lambda c, t: t > c),
    ("french", "xboxsignout._", "Stagiaire développeur DevOps",
     ("plain", ""), ("plain", "write the bullets in French"),
     "french_pct", lambda c, t: t >= 50),
    ("firmware-focus", "xboxsignout._", "Pump Tester",
     ("plain", ""), ("plain", "focus on embedded firmware work"),
     "firmware_bullets", lambda c, t: t > c),
    ("mode-aggressive", "xboxsignout._", "Pump Tester",
     ("plain", ""), ("aggressive", ""),
     "tailored_pct", lambda c, t: t >= c + 10),
    ("mode-strong", "xboxsignout._", "Pump Tester",
     ("aggressive", ""), ("strong", ""),
     "keyword_pct", lambda c, t: t >= c),
    ("ephlex-short", "ephlex", "Math and Science Teacher (STEMstein",
     ("plain", ""), ("plain", "short punchy bullets, one line each"),
     "words_mean", lambda c, t: t <= c - 2),
    ("ricky-no-numbers", "rickydisappoints", "Stagiaire, technicien en électronique",
     ("plain", ""), ("plain", "don't add any numbers I didn't give you"),
     "figure_pct", lambda c, t: t <= c),
]


def _argcheck_listing(corpus: list[dict], needle: str) -> dict:
    hits = [c for c in corpus if needle.lower() in c["title"].lower()
            and (c.get("description") or "").strip() and not c.get("scrape_error")]
    if not hits:
        raise SystemExit(f"argcheck: no corpus listing titled like {needle!r}")
    return max(hits, key=lambda c: len(c["description"]))


def cmd_argcheck(args) -> int:
    """Build every ARGCHECK_TASKS control/treatment (deduped), then score."""
    out = TRIALS / "runs" / args.tag
    pinned = out / "pairs.json"
    if not pinned.exists():
        corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
        builds: list[list] = []
        for _, profile, needle, control, treat, *_ in ARGCHECK_TASKS:
            url = _argcheck_listing(corpus, needle)["posting_url"]
            for mode, directive in (control, treat):
                if [url, profile, mode, directive] not in builds:
                    builds.append([url, profile, mode, directive])
        _write_json(pinned, builds)
    if not args.score_only:
        cmd_run(argparse.Namespace(tag=args.tag, same_as=None, url=[], workers=args.workers, mode="plain",
                                   directive="", n=0, seed=0, profiles="all"))
    pairs = json.loads(pinned.read_text(encoding="utf-8"))
    recs = {}
    for path in out.glob("[0-9][0-9][0-9]-*.json"):
        rec = json.loads(path.read_text(encoding="utf-8"))
        recs[(rec["posting_url"], rec["profile"], rec["mode"], rec["directive"])] = rec
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    passed = scored = 0
    rows = []
    for task_id, profile, needle, control, treat, metric, test in ARGCHECK_TASKS:
        url = _argcheck_listing(corpus, needle)["posting_url"]
        c_rec, t_rec = recs.get((url, profile, *control)), recs.get((url, profile, *treat))
        if not (c_rec and t_rec and c_rec.get("latex") and t_rec.get("latex")):
            rows.append((task_id, metric, "-", "-", "MISSING"))
            continue
        c_val, t_val = argcheck_metrics(c_rec)[metric], argcheck_metrics(t_rec)[metric]
        ok = test(c_val, t_val)
        scored += 1
        passed += ok
        rows.append((task_id, metric, c_val, t_val, "PASS" if ok else "FAIL"))
    print(f"{'task':18} {'metric':16} {'control':>24} {'treatment':>24}  result")
    for task_id, metric, c_val, t_val, verdict in rows:
        print(f"{task_id:18} {metric:16} {str(c_val)[:24]:>24} {str(t_val)[:24]:>24}  {verdict}")
    print(f"\n{passed}/{scored} arguments took effect ({len(pairs)} builds in {out})")
    _write_json(out / "argcheck.json", [dict(zip(("task", "metric", "control", "treatment", "result"), r))
                                         for r in rows])
    return 0


def prompt_sections(prompt: str) -> dict[str, int]:
    """Characters per top-level <tag> block of a prompt, for context-cost work."""
    sizes = {name: len(body) for name, body in
             re.findall(r"^<([a-z_]+)>\n(.*?)^</\1>", prompt, flags=re.S | re.M)}
    sizes["total"] = len(prompt)
    return sizes


def cmd_prompt(args) -> int:
    """Build the main prompt for a run's pinned pairs with no LLM call: its size
    per section, and the text itself under runs/<tag>/prompts/ to read."""
    from services.resumes.structured import build_structured_prompt, load_structured_profile

    corpus = {c["posting_url"]: c for c in json.loads(CORPUS.read_text(encoding="utf-8"))}
    run_dir = TRIALS / "runs" / args.tag
    pairs = json.loads((run_dir / "pairs.json").read_text(encoding="utf-8"))
    out = run_dir / "prompts"
    out.mkdir(exist_ok=True)
    totals: list[dict[str, int]] = []
    for index, (url, profile) in enumerate(pairs, start=1):
        item = corpus[url]
        pdir = sandbox_profile(profile)
        catalog = load_structured_profile(pdir / "template.tex", pdir / "baseinfo.txt")
        if catalog is None:
            continue
        catalog.render_config.aggressive = args.mode in ("aggressive", "strong")
        catalog.render_config.strong_aggressive = args.mode == "strong"
        prompt = build_structured_prompt(item["title"], item["description"], item.get("highlights") or [],
                                         catalog, extra_guidance=catalog.guidance,
                                         user_directive=args.directive)
        (out / f"{index:03d}-{_slug(profile)}.txt").write_text(prompt, encoding="utf-8")
        sizes = prompt_sections(prompt)
        totals.append(sizes)
        print(f"[{index:03d}] {profile:18} " + " ".join(f"{k}={v}" for k, v in sizes.items()))
    if totals:
        keys = sorted({k for t in totals for k in t})
        print("mean: " + " ".join(f"{k}={statistics.mean(t.get(k, 0) for t in totals):.0f}" for k in keys))
    return 0


def _load_render_inputs(pkl: Path):
    """Unpickle recorded render inputs, upgraded to the current RenderConfig
    and StructuredSelection.

    Recordings outlive the code: a field added after recording is missing from
    the pickled slots, and one removed since cannot be set on the slotted class.
    Both classes therefore unpickle into a plain stand-in first and are rebuilt
    from it, current defaults filling whatever the recording lacks.
    """
    from dataclasses import fields, replace as dc_replace

    from services.resumes.structured import RenderConfig, StructuredSelection

    class _Recorded:
        cls: type

    stand_ins = {cls.__name__: type(f"Recorded{cls.__name__}", (_Recorded,), {"cls": cls})
                 for cls in (RenderConfig, StructuredSelection)}

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "services.resumes.structured" and name in stand_ins:
                return stand_ins[name]
            return super().find_class(module, name)

    def upgrade(old):
        return old.cls(**{f.name: getattr(old, f.name) for f in fields(old.cls)
                          if hasattr(old, f.name)})

    with pkl.open("rb") as fh:
        (catalog, *rest), kwargs = _Unpickler(fh).load()
    rest = [upgrade(item) if isinstance(item, _Recorded) else item for item in rest]
    if isinstance(catalog.render_config, _Recorded):
        return (dc_replace(catalog, render_config=upgrade(catalog.render_config)), *rest), kwargs
    return (catalog, *rest), kwargs


def cmd_rerender(args) -> int:
    """Replay a run's recorded render inputs through the CURRENT render code."""
    from services.resumes.structured import render_structured_resume

    src = TRIALS / "runs" / args.source
    out = TRIALS / "runs" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for pkl in sorted(src.glob("*.render.pkl")):
        r_args, r_kwargs = _load_render_inputs(pkl)
        rec = json.loads(pkl.with_suffix("").with_suffix(".json").read_text(encoding="utf-8"))
        latex, report = render_structured_resume(*r_args, **r_kwargs)
        # The recorded summary describes the old render; overwrite the fields this
        # render decides. Audit reverts are already baked into the recorded
        # selection, so grounding_flagged is carried over as recorded.
        summary = rec.get("rewritten_resume")
        summary = json.loads(summary) if isinstance(summary, str) else (summary or {})
        if isinstance(summary, dict):
            recorded_flags = summary.get("grounding_flagged") or []
            summary.update({"visible_bullet_count": report.visible_bullet_count,
                            "tailored_bullets_used": report.tailored_bullets_used,
                            "canonical_fallbacks": report.canonical_fallbacks + recorded_flags})
            rec["rewritten_resume"] = json.dumps(summary)
        rec.update({"latex": latex, "rerendered_from": args.source,
                    "message": f"{report.visible_bullet_count} bullets, {report.tailored_bullets_used} tailored"})
        _write_json(out / pkl.with_suffix("").with_suffix(".json").name, rec)
        count += 1
    print(f"re-rendered {count} builds from {args.source} -> {out}")
    return 0


# ---------------------------------------------------------------- bolds

_THIN_POSTING_CHARS = 300


def bold_verdicts(latex: str, jd_text: str) -> dict:
    """Each experience/project bullet bold judged against the posting.

    listing: the bold, or a recognised skill inside it, is in the posting text.
    adjacent: same skill family as a skill the posting names.
    off: neither. A posting-named skill left unbolded in a bullet is a miss.
    Template label lines ("\\textbf{Coursework:} ...") are not bullets here.
    """
    from services.resumes.structured.bullet_text import _whole_token_search
    from services.resumes.structured.skills import _SKILL_FAMILIES, posting_names_skill, skill_family

    # Vocabulary families only, no role cues: a bold the gate keeps for a
    # role ("data scientist" -> TensorFlow) shows up here as off, so this
    # stays a check on the gate rather than a copy of it.
    vocab = sorted({t for terms in _SKILL_FAMILIES.values() for t in terms}, key=len, reverse=True)
    posting_terms = {t for t in vocab if posting_names_skill(jd_text, t)}
    posting_families = {skill_family(t) for t in posting_terms}
    out: dict = {"listing": [], "adjacent": [], "off": [], "missed": [], "missed_adjacent": [],
                 "bullets": 0}
    for name, entries in parse_rendered(latex).items():
        if name.lower().startswith(("education", "technical skills", "skills")):
            continue
        for _header, bullets in entries:
            for bullet in bullets:
                if re.match(r"\s*\\textbf\{[^}]*:\}", bullet):
                    continue
                out["bullets"] += 1
                bolds = re.findall(r"\\textbf\{([^{}]*)\}", bullet)
                for bold in bolds:
                    core = bold.strip()
                    inner = [t for t in vocab if _whole_token_search(core, t)]
                    if _whole_token_search(jd_text, core) or any(t in posting_terms for t in inner):
                        out["listing"].append(core)
                    elif any(skill_family(t) in posting_families for t in (core, *inner) if skill_family(t)):
                        out["adjacent"].append(core)
                    else:
                        out["off"].append(core)
                plain = re.sub(r"\\textbf\{[^{}]*\}", " ", bullet)
                for term in vocab:
                    if len(term) < 2 or not posting_names_skill(plain, term) or any(
                            _whole_token_search(b, term) for b in bolds):
                        continue
                    if term in posting_terms:
                        out["missed"].append(term)
                    elif skill_family(term) in posting_families:
                        out["missed_adjacent"].append(term)
    return out


def cmd_bolds(args) -> int:
    """Bold precision (listing + adjacent over all bolds) and misses per build."""
    run_dir = TRIALS / "runs" / args.tag
    totals = {"listing": 0, "adjacent": 0, "off": 0, "missed": 0, "missed_adjacent": 0, "bullets": 0}
    for path in sorted(run_dir.glob("0*.json")):
        if path.name.endswith(".preaudit.json"):
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        source = rec.get("rerendered_from")
        pkl = (TRIALS / "runs" / source if source else run_dir) / (path.stem + ".render.pkl")
        if not rec.get("latex") or not pkl.exists():
            continue
        jd_text = _load_render_inputs(pkl)[1].get("jd_text") or ""
        if len(jd_text) < _THIN_POSTING_CHARS:
            print(f"{path.stem[:48]:48} skipped: posting text {len(jd_text)} chars")
            continue
        v = bold_verdicts(rec["latex"], jd_text)
        for key in totals:
            totals[key] += v[key] if key == "bullets" else len(v[key])
        print(f"{path.stem[:48]:48} bullets={v['bullets']:2} listing={len(v['listing']):2} "
              f"adjacent={len(v['adjacent']):2} off={len(v['off']):2} missed={len(v['missed']):2} "
              f"missed_adj={len(v['missed_adjacent']):2}")
        if args.show:
            for key in ("adjacent", "off", "missed", "missed_adjacent"):
                if v[key]:
                    print(f"    {key}: {', '.join(v[key])}")
        if args.bullets:
            # The whole posting and every bullet, so a person can judge the
            # bolds by what the posting asks for, not by the vocabulary.
            print("  POSTING: " + re.sub(r"\s+", " ", jd_text)[:args.bullets])
            for name, entries in parse_rendered(rec["latex"]).items():
                if name.lower().startswith(("education", "technical skills", "skills")):
                    continue
                for _header, bullets in entries:
                    for bullet in bullets:
                        print("   - " + re.sub(r"\\textbf\{([^{}]*)\}", r"**\1**", bullet))
    bolded = totals["listing"] + totals["adjacent"] + totals["off"]
    precision = (bolded - totals["off"]) / bolded if bolded else 1.0
    print(f"TOTAL bullets={totals['bullets']} bolds={bolded} listing={totals['listing']} "
          f"adjacent={totals['adjacent']} off={totals['off']} missed={totals['missed']} "
          f"missed_adj={totals['missed_adjacent']} precision={precision:.2f} "
          f"bolds/bullet={bolded / max(totals['bullets'], 1):.2f}")
    return 0


# ---------------------------------------------------------------- report

_BULLET_GLYPHS = {"•", "●", "▪", "◦", "∙", "·", "–", "-", "∗", "⋄", "$\\bullet$"}
_FIGURE = re.compile(r"\d")


def pdf_lines(pdf: Path) -> list[tuple[float, float, list[tuple[float, str]]]]:
    """(page, top, [(left, chunk), ...]) per visual line, from poppler's XML boxes.

    Chunks within 4px of a line's top are the same line (bold runs sit 1px off).
    """
    xml = subprocess.run(["pdftohtml", "-xml", "-stdout", "-i", str(pdf)], capture_output=True,
                         text=True, encoding="utf-8").stdout
    out: list[tuple[int, float, list[tuple[float, str]]]] = []
    for page_no, page in enumerate(re.split(r"<page ", xml)[1:]):
        chunks = []
        for top, left, body in re.findall(r'<text top="(\d+)" left="(\d+)"[^>]*>(.*?)</text>', page):
            text = re.sub(r"<[^>]+>", "", body).replace("&amp;", "&").strip()
            if text:
                chunks.append((float(top), float(left), text))
        chunks.sort()
        for top, left, text in chunks:
            if out and out[-1][0] == page_no and abs(out[-1][1] - top) <= 4:
                out[-1][2].append((left, text))
            else:
                out.append((page_no, top, [(left, text)]))
    for _p, _t, words in out:
        words.sort()
    return out


def measure_pdf(pdf: Path) -> dict:
    """Reader-visible structure measured from word coordinates.

    A bullet is a line whose first word is a bullet glyph; following lines whose
    left edge sits at or right of that bullet's text column are its wrapped
    continuation. Any other line (entry header, section title) closes the entry
    block. Never reads LaTeX, so it works on every template.
    """
    bullets: list[list[str]] = []
    blocks: list[int] = []
    text_x: float | None = None
    for _page, _y, words in pdf_lines(pdf):
        first_x, first = words[0]
        if first in _BULLET_GLYPHS and len(words) > 1:
            if text_x is None:
                blocks.append(0)
            text_x = words[1][0]
            bullets.append([" ".join(w for _, w in words[1:])])
            blocks[-1] += 1
        elif text_x is not None and first_x >= text_x - 3:
            bullets[-1].append(" ".join(w for _, w in words))
        else:
            text_x = None
    texts = [" ".join(b) for b in bullets]
    words = [len(t.split()) for t in texts]
    return {
        "bullets": len(texts),
        "blocks": len(blocks),
        "max_per_block": max(blocks, default=0),
        "mean_per_block": round(statistics.mean(blocks), 2) if blocks else 0,
        "words_mean": round(statistics.mean(words), 1) if words else 0,
        "one_line_pct": round(100 * sum(len(b) == 1 for b in bullets) / len(bullets)) if bullets else 0,
        "short_pct": round(100 * sum(w < 14 for w in words) / len(words)) if words else 0,
        "figure_pct": round(100 * sum(bool(_FIGURE.search(t)) for t in texts) / len(texts)) if texts else 0,
        "bullet_texts": texts,
        "bullet_lines": bullets,
    }


_NUMBER = re.compile(r"(?<![A-Za-z0-9.])\d+(?:[.,]\d+)*")


def _profile_numbers(catalog) -> set[str]:
    """Every figure the candidate's own profile states, comma-free."""
    text = " ".join([*(b for e in catalog.entries for b in e.bullets), *(e.header for e in catalog.entries),
                     *catalog.baseinfo_blocks.values(), catalog.baseinfo_profile or ""])
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def directive_metrics(texts: list[str], profile: str) -> dict:
    """What a length/figure directive can be checked against: bullet length as
    rendered, and the share of bullets carrying a figure the profile never
    states (years excluded)."""
    from services.resumes.structured import load_structured_profile

    out = {"chars_mean": round(statistics.mean(len(t) for t in texts)) if texts else 0,
           "le150_pct": round(100 * sum(len(t) <= 150 for t in texts) / len(texts)) if texts else 0}
    pdir = sandbox_profile(profile)
    catalog = load_structured_profile(pdir / "template.tex", pdir / "baseinfo.txt")
    if catalog is not None:
        # The template's own text too: education and award lines (GPA, years)
        # are rendered but belong to no entry.
        template_text = (pdir / "template.tex").read_text(encoding="utf-8", errors="replace")
        known = _profile_numbers(catalog) | {n.replace(",", "") for n in _NUMBER.findall(template_text)}
        invented = [t for t in texts if any(
            n.replace(",", "") not in known and not re.fullmatch(r"(19|20)\d\d", n)
            for n in _NUMBER.findall(t))]
        out["invented_pct"] = round(100 * len(invented) / len(texts)) if texts else 0
        out["invented_texts"] = invented
    return out


def _render_inputs(run_dir: Path, rec: dict, stem: str):
    src = TRIALS / "runs" / rec["rerendered_from"] if rec.get("rerendered_from") else run_dir
    pkl = src / f"{stem}.render.pkl"
    return _load_render_inputs(pkl) if pkl.exists() else None


def _refit_from(inputs):
    """The production refit closure, rebuilt from recorded render inputs with
    the CURRENT render code."""
    from services.resumes.structured import structured_refit

    (catalog, selection, *rest), kwargs = inputs
    return structured_refit(catalog, selection, *rest, **kwargs)[2]


def _compile(rec: dict, pdf_path: Path, inputs) -> tuple[int | None, int]:
    """Compile exactly as the .resumebuild handler does, including the
    deterministic page fit. Returns (raw_pages, bullets_shed)."""
    from services.resumes.listing import fit_structured_to_pages
    from services.resumes.resume import compile_latex_to_pdf

    template = sandbox_profile(rec["profile"]) / "template.tex"

    def compiler(latex: str):
        return compile_latex_to_pdf(latex, rec["title"], template_path=template)

    result = compiler(rec["latex"])
    raw_pages = result.page_count
    shed = 0
    if inputs is not None:
        _latex, result, shed = fit_structured_to_pages(rec["latex"], result, 1, _refit_from(inputs), compiler)
    if not result.pdf_bytes:
        return raw_pages, shed
    pdf_path.write_bytes(result.pdf_bytes)
    return raw_pages, shed


def _lead(text: str, n: int = 5) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", _plain(text).lower()).split()[:n])


def cmd_layout(args) -> int:
    """Check the layout model against real compiles.

    Per build: every bullet's predicted line count against the lines the PDF
    shows, and (with --fill) each refit candidate's predicted page fill
    against its compiled fill, in lines of error."""
    from services.resumes import layout
    from services.resumes.resume import compile_latex_to_pdf

    run_dir = TRIALS / "runs" / args.tag
    out_dir = run_dir / "layout"
    out_dir.mkdir(exist_ok=True)
    items = exact = 0
    fill_errors: list[float] = []
    fit_checks: list[bool] = []
    misses: list[str] = []
    paths = [p for p in sorted(run_dir.glob("[0-9][0-9][0-9]-*.json"))
             if not args.profile or f"-{args.profile}-" in p.name]
    for path in paths[: args.limit or None]:
        rec = json.loads(path.read_text(encoding="utf-8"))
        if not rec.get("latex"):
            continue
        template = sandbox_profile(rec["profile"]) / "template.tex"

        def compiler(latex: str, title=rec["title"], template=template):
            return compile_latex_to_pdf(latex, title, template_path=template)

        inputs = _render_inputs(run_dir, rec, path.stem)
        refit = _refit_from(inputs) if inputs is not None and args.fill else None
        candidates = []
        if refit is not None:
            for n in (-3, 2, 5):
                doc, _removed = refit(n)
                if doc != rec["latex"] and doc not in candidates:
                    candidates.append(doc)
        started = time.time()
        docs = [rec["latex"], *candidates]
        metrics = layout.measure_layout(docs, compiler, whole=len(docs))
        probe_s = time.time() - started
        if metrics is None:
            plan = layout.build_probe([d for d in map(layout.parse_document, [rec["latex"], *candidates]) if d])
            probe_res = compiler(plan.document)
            (out_dir / f"{path.stem}.probe.tex").write_text(plan.document, encoding="utf-8")
            (out_dir / f"{path.stem}.probe.log").write_text(
                f"{probe_res.status}\n{probe_res.message}\n{probe_res.log_excerpt or ''}", encoding="utf-8")
            print(f"{path.stem}: probe failed ({probe_res.status}), see {out_dir.name}/{path.stem}.probe.log")
            continue
        result = compiler(rec["latex"])
        if not result.pdf_bytes:
            print(f"{path.stem}: compile failed")
            continue
        pdf = out_dir / f"{path.stem}.pdf"
        pdf.write_bytes(result.pdf_bytes)
        shown = {_lead(" ".join(lines)): len(lines) for lines in measure_pdf(pdf)["bullet_lines"]}
        doc = layout.parse_document(rec["latex"])
        n_items = n_exact = 0
        for entry in doc.entries:
            for _line, text in entry.items:
                actual = shown.get(_lead(text))
                if actual is None:
                    continue
                predicted = metrics.lines(text, entry.convention)
                n_items += 1
                if predicted == actual:
                    n_exact += 1
                else:
                    misses.append(f"{rec['profile']}: predicted {predicted} actual {actual}: {_plain(text)[:110]}")
        items += n_items
        exact += n_exact
        # Height: each candidate's natural height predicted from the base's
        # (entry model) against the candidate typeset whole, in lines.
        # Fit: predicted overflow past page one (lines, after glue shrink;
        # <= 0 predicts one page) against the pages the compile produced.
        errs: list[float] = []
        offsets: list[str] = []
        pitch = next(iter(metrics.conventions.values())).line_pitch
        for index, doc_c in enumerate(docs):
            predicted = metrics.natural_height(doc_c)
            if index and predicted is not None and index < len(metrics.whole):
                errs.append((predicted - metrics.whole[index]) / pitch)
            if args.fill:
                res = result if index == 0 else compiler(doc_c)
                pages = len(layout.page_extents(res.pdf_bytes) or [])
                over = metrics.overflow(doc_c)
                if over is None:
                    offsets.append(f"?:{pages}p")
                    continue
                wrong = (over <= 0) != (pages == 1)
                fit_checks.append(not wrong)
                offsets.append(f"{over / pitch:+.1f}:{pages}p{'!' if wrong else ''}")
        fill_errors.extend(errs)
        print(f"{path.stem[:60]:60} lines {n_exact}/{n_items} probe {probe_s:.1f}s"
              + (f" height_err_lines {' '.join(f'{e:+.2f}' for e in errs)}" if errs else "")
              + (f" shrink_lines {metrics.anchors[0][2] / pitch:.1f} overflow_lines {' '.join(offsets)}"
                 if offsets and metrics.anchors else ""))
    print(f"\nbullets with exact line count: {exact}/{items}"
          + (f" ({100 * exact / items:.1f}%)" if items else ""))
    if fill_errors:
        print(f"height error (lines): mean {statistics.mean(fill_errors):+.2f} "
              f"max |{max(abs(e) for e in fill_errors):.2f}| over {len(fill_errors)} candidates")
    if fit_checks:
        print(f"one-page prediction right: {sum(fit_checks)}/{len(fit_checks)}")
    for miss in misses[: args.show]:
        print("  " + miss)
    return 0


def cmd_report(args) -> int:
    from services.resumes.listing import measure_page_fill

    run_dir = TRIALS / "runs" / args.tag
    pdf_dir = run_dir / "pdf"
    pdf_dir.mkdir(exist_ok=True)
    rows = []
    for path in sorted(run_dir.glob("[0-9][0-9][0-9]-*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        row = {"file": path.stem, "profile": rec.get("profile"), "depth": rec.get("depth"),
               "status": rec.get("status"), "llm_calls": rec.get("llm_calls"),
               "prompt_chars": rec.get("prompt_chars") if rec.get("llm_calls") else None}
        m = re.search(r"(\d+) bullets, (\d+) tailored", rec.get("message") or "")
        if m:
            row["tailored_pct"] = round(100 * int(m.group(2)) / max(1, int(m.group(1))))
        if rec.get("latex"):
            pdf = pdf_dir / f"{path.stem}.pdf"
            pages = None
            fit_file = pdf.with_suffix(".fit.json")
            if not pdf.exists():
                pages, shed = _compile(rec, pdf, _render_inputs(run_dir, rec, path.stem))
                _write_json(fit_file, {"raw_pages": pages, "shed": shed})
            if fit_file.exists():
                fit = json.loads(fit_file.read_text(encoding="utf-8"))
                row["raw_pages"], row["shed"] = fit["raw_pages"], fit["shed"]
            if pdf.exists():
                row.update(measure_pdf(pdf))
                row.update(directive_metrics(row["bullet_texts"], rec["profile"]))
                info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
                pm = re.search(r"Pages:\s+(\d+)", info)
                row["pages"] = int(pm.group(1)) if pm else pages
                # The bot's own measure: how far down the last page text reaches.
                fill = measure_page_fill(pdf.read_bytes())
                row["fill_pct"] = round(100 * fill) if fill is not None else None
                if args.png:
                    subprocess.run(["pdftoppm", "-r", "60", "-png", "-singlefile", str(pdf),
                                    str(pdf_dir / path.stem)])
        rows.append(row)
    _write_json(run_dir / "metrics.json", rows)
    _print_table(rows)
    if args.show_invented:
        for row in rows:
            for text in row.get("invented_texts", []):
                print(f"{row['file'][:30]}  {text}")
    if args.compare:
        other = json.loads((TRIALS / "runs" / args.compare / "metrics.json").read_text(encoding="utf-8"))
        print(f"\n--- {args.compare} (before) vs {args.tag} (after), matched by file")
        _print_summary(other, "before")
        _print_summary([r for r in rows if r["file"] in {o["file"] for o in other}], "after")
        _print_paired(other, rows)
    else:
        _print_summary(rows, args.tag)
    return 0


_COLS = ["bullets", "blocks", "max_per_block", "words_mean", "one_line_pct", "short_pct",
         "figure_pct", "chars_mean", "le150_pct", "invented_pct", "raw_pages", "shed", "pages",
         "fill_pct", "tailored_pct", "llm_calls", "prompt_chars"]


def _sign_test_p(up: int, down: int) -> float:
    """Exact two-sided sign test: how often a fair coin splits at least this
    unevenly. Ties are dropped, as the test requires."""
    n = up + down
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(up, down) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _print_paired(before: list[dict], after: list[dict]) -> None:
    """Per-metric paired comparison over builds present in both arms. Arms that
    replay the same pairs differ only by code and LLM sampling, so a metric
    whose builds move one way far more often than the other is a real effect;
    identical arms have swung tailored% 20-40 points on means alone."""
    by_file = {r["file"]: r for r in before if "bullets" in r}
    matched = [(by_file[r["file"]], r) for r in after if "bullets" in r and r["file"] in by_file]
    print(f"\npaired over {len(matched)} builds: metric  mean_diff  up/down/tie  sign_p")
    for col in _COLS:
        diffs = [a[col] - b[col] for b, a in matched
                 if isinstance(a.get(col), (int, float)) and isinstance(b.get(col), (int, float))]
        if not diffs:
            continue
        up, down = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        print(f"  {col:14} {statistics.mean(diffs):+9.1f}  {up:>3}/{down:<3}/{len(diffs) - up - down:<3}"
              f"  {_sign_test_p(up, down):.3f}")


def _print_table(rows: list[dict]) -> None:
    print(f"{'build':44} {'dep':4} " + " ".join(f"{c[:8]:>8}" for c in _COLS))
    for r in rows:
        print(f"{r['file'][:44]:44} {str(r.get('depth'))[:4]:4} "
              + " ".join(f"{str(r.get(c, '-')):>8}" for c in _COLS))


def _print_summary(rows: list[dict], label: str) -> None:
    ok = [r for r in rows if "bullets" in r]
    if not ok:
        print(f"{label}: no compiled builds")
        return
    parts = [f"{c}={statistics.mean(r[c] for r in ok if r.get(c) is not None):.1f}"
             for c in _COLS if any(r.get(c) is not None for r in ok)]
    over = sum(1 for r in ok if (r.get("pages") or 1) > 1)
    print(f"{label}: n={len(ok)} overflow={over} " + " ".join(parts))


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--posting-head", type=Path, default=None,
                    help="a staged master_matryoshka_weights.pt to use as the posting head in this "
                         "process only (models/posting_encoder is left alone)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("harvest")
    h.add_argument("--per-channel", type=int, default=300)
    h.add_argument("--workers", type=int, default=8)
    h.add_argument("--rescrape", action="store_true",
                   help="also retry corpus entries that failed or came back thin")
    r = sub.add_parser("run")
    r.add_argument("tag")
    r.add_argument("--n", type=int, default=14)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--profiles", default="all")
    r.add_argument("--mode", choices=["plain", "aggressive", "strong"], default="plain")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--same-as", help="replay the exact (listing, profile) pairs of an earlier tag")
    r.add_argument("--url", action="append", default=[],
                   help="build this posting (frozen into the corpus if new) for each --profiles; repeatable")
    r.add_argument("--directive", default="", help='the ".resumebuild (...)" steer to build with')
    pr = sub.add_parser("prompt", help="build a run's main prompts offline and size each section")
    pr.add_argument("tag")
    pr.add_argument("--mode", choices=["plain", "aggressive", "strong"], default="plain")
    pr.add_argument("--directive", default="")
    rr = sub.add_parser("rerender", help="replay recorded render inputs through current code")
    rr.add_argument("source")
    rr.add_argument("tag")
    bo = sub.add_parser("bolds", help="judge each bullet bold against the posting's skills")
    bo.add_argument("tag")
    bo.add_argument("--show", action="store_true", help="print the adjacent, off and missed terms")
    bo.add_argument("--bullets", type=int, nargs="?", const=2500, default=0,
                    help="print the posting (first N chars) and every bullet")
    p = sub.add_parser("report")
    p.add_argument("tag")
    p.add_argument("--png", action="store_true")
    p.add_argument("--show-invented", action="store_true",
                   help="print each bullet whose figure the profile never states")
    p.add_argument("--compare")
    b = sub.add_parser("boilerplate", help="score every posting piece the nomic boilerplate head sees")
    b.add_argument("tag")
    b.add_argument("--n", type=int, default=150, help="postings to sample from the corpus")
    b.add_argument("--seed", type=int, default=1)
    bd = sub.add_parser("boilerplate-diff", help="pieces one boilerplate cut drops and the other keeps, judged by the Opus labels")
    bd.add_argument("--at", type=float)
    bd.add_argument("--context-head", help="posting context head artifact to compare instead of a threshold")
    bd.add_argument("--labels", default=str(OPUS_PIECES), help="labelled pieces JSONL that judges each dropped piece")
    bd.add_argument("--dump", help="write the pieces only one side drops (JSONL)")
    bd.add_argument("--n", type=int, default=150)
    bd.add_argument("--seed", type=int, default=1)
    ac = sub.add_parser("argcheck", help="build weird directive/mode tasks and check each argument took effect")
    ac.add_argument("tag")
    ac.add_argument("--workers", type=int, default=3)
    ac.add_argument("--score-only", action="store_true")
    lc = sub.add_parser("layout", help="check predicted bullet lines and page fill against real compiles")
    lc.add_argument("tag")
    lc.add_argument("--limit", type=int, default=0)
    lc.add_argument("--profile", default="")
    lc.add_argument("--fill", action="store_true", help="also compile refit candidates and check predicted fill")
    lc.add_argument("--show", type=int, default=15, help="mispredicted bullets to print")
    args = ap.parse_args()
    if args.posting_head:
        from services.semantic.engine import get_semantic_engine
        if not get_semantic_engine().load_task_weights("posting", args.posting_head):
            sys.exit(f"could not load posting head {args.posting_head}")
        print(f"posting head: {args.posting_head}", flush=True)
    return {"layout": cmd_layout, "harvest": cmd_harvest, "run": cmd_run, "prompt": cmd_prompt, "rerender": cmd_rerender, "bolds": cmd_bolds,
            "report": cmd_report, "boilerplate": cmd_boilerplate,
            "boilerplate-diff": cmd_boilerplate_diff, "argcheck": cmd_argcheck}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
