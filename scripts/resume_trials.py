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
  python scripts/resume_trials.py rerender <source_tag> <new_tag>
  python scripts/resume_trials.py report <tag> [--png] [--compare <other_tag>]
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


def sandbox_profile(profile: str) -> Path:
    """A copy of the profile folder to build from. Loading a profile can rewrite
    its files (auto-tagging, repairs), and trials must never edit a real user's
    resume. Copied once per profile; delete trials/sandbox to refresh."""
    import shutil

    from services.resumes.resume import RESUMES_CACHE_ROOT

    dest = TRIALS / "sandbox" / profile
    if not dest.exists():
        shutil.copytree(RESUMES_CACHE_ROOT / profile, dest)
    return dest


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50] or "job"


def cmd_run(args) -> int:
    from config import load_config
    from services.resumes.configkey import load_gemini_settings
    import services.resumes.listing as listing
    from services.resumes.listing import JobContext, ScrapedJobPosting, generate_resume_rewrite
    from services.resumes.resume import RESUMES_CACHE_ROOT

    # Record the exact render inputs (catalog, LLM selection, JD tools) of each
    # build so `rerender` can replay them through changed render code with no
    # new LLM call -- the only comparison free of provider/sampling noise.
    captured = threading.local()
    real_render = listing.render_structured_resume

    def recording_render(*r_args, **r_kwargs):
        captured.inputs = (r_args, r_kwargs)
        return real_render(*r_args, **r_kwargs)

    listing.render_structured_resume = recording_render

    # Context cost: every LLM call a build makes, and its prompt size.
    real_iter = listing._iter_provider_responses

    def recording_iter(settings_, prompt, *i_args, **i_kwargs):
        if not captured.prompts:  # the first call is the main rewrite prompt
            captured.main_sections = prompt_sections(prompt)
        captured.prompts.append(len(prompt))
        return real_iter(settings_, prompt, *i_args, **i_kwargs)

    listing._iter_provider_responses = recording_iter

    # The selection as the model returned it, before the grounding audit blanks
    # flagged bullets -- so an audit change can be replayed without a new build.
    real_audit = listing._audit_selection_grounding

    def recording_audit(settings_, catalog_, selection_, *a_args, **a_kwargs):
        captured.pre_audit = copy.deepcopy(selection_)
        return real_audit(settings_, catalog_, selection_, *a_args, **a_kwargs)

    listing._audit_selection_grounding = recording_audit

    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    out = TRIALS / "runs" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    # The pair list is pinned per run: the corpus keeps growing, so a later
    # comparison arm replays the exact pairs instead of re-sampling.
    pinned = out / "pairs.json"
    source = TRIALS / "runs" / args.same_as / "pairs.json" if args.same_as else pinned
    if source.exists():
        by_url = {c["posting_url"]: c for c in corpus}
        pairs = [(by_url[u], p) for u, p in json.loads(source.read_text(encoding="utf-8"))]
    else:
        profiles = distinct_profiles() if args.profiles == "all" else args.profiles.split(",")
        pairs = sample_pairs(corpus, profiles, args.n, args.seed)
    _write_json(pinned, [(item["posting_url"], p) for item, p in pairs])
    settings = load_gemini_settings(load_config())

    def build(index_pair):
        index, (item, profile) = index_pair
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
                aggressive=args.mode in ("aggressive", "strong"),
                strong_aggressive=args.mode == "strong",
                user_directive=args.directive)
            rec = {"status": result.status, "message": result.message,
                   "provider": result.used_provider, "latex": result.latex_document,
                   "rewritten_resume": result.rewritten_resume,
                   "llm_calls": len(captured.prompts), "prompt_chars": sum(captured.prompts),
                   "prompt_chars_max": max(captured.prompts, default=0),
                   "main_prompt_sections": captured.main_sections}
        except Exception as exc:
            rec = {"status": "error", "message": repr(exc)[:500]}
        rec.update({"index": index, "profile": profile, "title": item["title"], "directive": args.directive,
                    "posting_url": item["posting_url"], "depth": _depth_bucket(item),
                    "description_chars": len(item["description"]), "mode": args.mode,
                    "elapsed_s": round(time.time() - started, 1)})
        if captured.inputs is not None:
            dest.with_suffix(".render.pkl").write_bytes(pickle.dumps(captured.inputs))
        if captured.pre_audit is not None:
            dest.with_suffix(".preaudit.pkl").write_bytes(pickle.dumps(captured.pre_audit))
        _write_json(dest, rec)
        return f"[{index}] {rec['status']} {rec['elapsed_s']}s {profile} | {item['title'][:60]}"

    print(f"{len(pairs)} pairs over {len(set(p for _, p in pairs))} profiles -> {out}")
    with ThreadPoolExecutor(args.workers) as pool:
        for line in pool.map(build, enumerate(pairs, start=1)):
            print(line)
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
    """Unpickle recorded render inputs, upgraded to the current RenderConfig.

    Recordings outlive the code: a field added after recording is missing from
    the pickled slots, so the config is rebuilt with current defaults for it.
    """
    from dataclasses import fields, replace as dc_replace

    from services.resumes.structured import RenderConfig

    (catalog, *rest), kwargs = pickle.loads(pkl.read_bytes())
    old = catalog.render_config
    current = RenderConfig(**{
        f.name: getattr(old, f.name) for f in fields(RenderConfig) if hasattr(old, f.name)
    })
    return (dc_replace(catalog, render_config=current), *rest), kwargs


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
        rec.update({"latex": latex, "rerendered_from": args.source,
                    "message": f"{report.visible_bullet_count} bullets, {report.tailored_bullets_used} tailored"})
        _write_json(out / pkl.with_suffix("").with_suffix(".json").name, rec)
        count += 1
    print(f"re-rendered {count} builds from {args.source} -> {out}")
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
    from services.resumes.resume import RESUMES_CACHE_ROOT, compile_latex_to_pdf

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


def cmd_report(args) -> int:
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
         "tailored_pct", "llm_calls", "prompt_chars"]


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
    r.add_argument("--directive", default="", help='the ".resumebuild (...)" steer to build with')
    pr = sub.add_parser("prompt", help="build a run's main prompts offline and size each section")
    pr.add_argument("tag")
    pr.add_argument("--mode", choices=["plain", "aggressive", "strong"], default="plain")
    pr.add_argument("--directive", default="")
    rr = sub.add_parser("rerender", help="replay recorded render inputs through current code")
    rr.add_argument("source")
    rr.add_argument("tag")
    p = sub.add_parser("report")
    p.add_argument("tag")
    p.add_argument("--png", action="store_true")
    p.add_argument("--show-invented", action="store_true",
                   help="print each bullet whose figure the profile never states")
    p.add_argument("--compare")
    args = ap.parse_args()
    return {"harvest": cmd_harvest, "run": cmd_run, "prompt": cmd_prompt, "rerender": cmd_rerender,
            "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
