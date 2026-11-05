"""Relabel posting pieces with a model that only names a tag; this script does the rest.

The pieces in .resume_lab/boilerplate/pieces.jsonl came from a dozen teachers
(rules, Haiku, Gemini, subagents) with different conventions. This relabels
them with one labeller. The labeller (an Opus subagent) reads chunk files and
writes "<id>:<TAG>" lines; everything else is plumbing here.

  prepare  dedupe pieces by normalised text (37% of rows repeat), group them by
           posting in order, and write chunk files plus GUIDE.md under
           .resume_lab/boilerplate/opus_relabel/. A piece already given an id
           in an earlier posting appears again only as context ("~").
  status   check each labels/chunk_NNN.txt against its chunk: missing ids,
           unknown ids, bad tags, double labels. --pending lists unfinished chunks.
  merge    write pieces_opus.jsonl: every row of pieces.jsonl with the opus tag,
           the tag mapped onto the head's four classes, and the old label kept
           as label_prev. pieces.jsonl itself is never touched.

The labeller gets finer tags than the head's four classes so the mapping can
change without paying for another pass: SOFT_TRAIT (mapped to SKILL_DUTY by
default, the old convention), HEADING (takes the class of the section it
introduces) and UNSURE (keeps the old label, flagged uncertain).

Usage:
    .venv/Scripts/python.exe scripts/opus_relabel.py prepare
    .venv/Scripts/python.exe scripts/opus_relabel.py status [--pending]
    .venv/Scripts/python.exe scripts/opus_relabel.py merge [--partial] [--soft-trait-as BOILERPLATE]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / ".resume_lab" / "boilerplate"
PIECES = LAB / "pieces.jsonl"
OUT = LAB / "opus_relabel"
MANIFEST = OUT / "manifest.json"
MERGED = LAB / "pieces_opus.jsonl"

CLASSES = ("SKILL_DUTY", "ROLE_FACTS", "COMPANY_CONTEXT", "BOILERPLATE")
TAGS = CLASSES + ("SOFT_TRAIT", "HEADING", "UNSURE")
TEACHER = "opus-5.5"

CHUNK_CHARS = 60_000  # ~17k tokens: one Read, three chunks per 100k-token agent
CONTEXT_CHARS = 100  # a repeated piece shown for context is cut to this
PIECE_CHARS = 1_500  # Read cuts long lines; a prefix is enough to label
_LABEL_LINE = re.compile(r"^\s*(\d+)\s*:\s*([A-Z_]+)\s*$")

GUIDE = """# Posting piece labelling guide

You label pieces of job postings for a resume-tailoring tool. A chunk file holds
several postings, each split into pieces IN ORDER under a "## posting" header.

    <id><TAB><text>   label this piece
    ~<TAB><text>      context only (labelled elsewhere, may be cut short); do not label

The question behind every tag: could a candidate honestly echo this piece in a
resume bullet, and if not, why not? Use the surrounding pieces: a line under
"Where you'll be working" is about the company even if it never says so.

Tags, exactly one per id:

SKILL_DUTY: what the job does or requires. Duties, projects, what the team builds
  day to day; required or preferred technical skills, tools, technologies, domain
  knowledge, degrees or certifications asked for as qualifications.
SOFT_TRAIT: personality or generic soft-skill asks with no concrete skill:
  "You are a self-starter", "You love learning", "strong communication skills",
  "team player", "detail-oriented".
ROLE_FACTS: facts about the position a candidate is matched on, not skills:
  level, term or duration, start date, program the candidate must be enrolled in,
  years of experience, location, on-site / hybrid / remote, travel, hours, pay,
  clearance, work-authorization, citizenship or export-control requirements.
COMPANY_CONTEXT: concrete facts about the employer: its products, industry,
  customers, what it builds ("we make playout servers for live broadcast",
  "our clients include NBC and the BBC", "safety-critical rail signalling").
BOILERPLATE: everything else. Equal-opportunity, diversity, accommodation,
  privacy and AI-screening notices; how to apply and hiring-process text;
  recruiting enthusiasm ("What are you waiting for?", "We want to hear from
  you"); benefits and perks; generic praise of the company ("a world leader",
  "a great place to work"); job-board furniture (IDs, dates, "Share",
  "Apply now", "Source site: ...", bare field labels like "Company").
HEADING: a bare section heading with no content of its own ("WHAT YOU'LL BE
  DOING", "Requirements", "About Us").
UNSURE: only when no tag clearly fits even with the posting around it.

Education: enrolment, program, year of study, graduation date or "completed N
years of study" is ROLE_FACTS (who may apply). A degree field asked for as a
qualification ("BSc in Electrical Engineering or related") is SKILL_DUTY.

Mixed pieces: SKILL_DUTY if it states any duty or technical skill; else
ROLE_FACTS if it states any role fact; else COMPANY_CONTEXT if it states a
concrete company fact; else the majority. A heading glued to content is tagged
by its content. A fragment ("U.S.", "Rogers, CTV and the CBC in Canada;") takes
the tag of the sentence or list it belongs to.

Output: one line per id, "<id>:<TAG>", nothing else. No reasoning, no headers,
no code fences. Every id in the chunk appears exactly once.
"""


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def _load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _by_posting(rows: list[dict]) -> dict[str, list[int]]:
    """Row indexes per posting, in piece order."""
    by: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        by.setdefault(row["pid"], []).append(i)
    for idxs in by.values():
        idxs.sort(key=lambda i: rows[i].get("idx", 0))  # the 600 hand negatives are single pieces with no idx
    return by


def prepare(args: argparse.Namespace) -> int:
    labels_dir = OUT / "labels"
    if labels_dir.exists() and any(labels_dir.iterdir()) and not args.force:
        print(f"{labels_dir} already has label files; re-preparing renumbers ids. Use --force.")
        return 1
    rows = _load(PIECES)
    ids: dict[str, int] = {}
    chunks: list[tuple[list[str], list[int]]] = []
    blocks: list[str] = []
    block_ids: list[int] = []
    size = 0
    for pid, idxs in _by_posting(rows).items():
        lines = [f"## posting {pid} ({rows[idxs[0]].get('company') or '?'})"]
        new: list[int] = []
        for i in idxs:
            text = " ".join(rows[i]["text"].split())
            key = _norm(text)
            if not key:
                continue
            if key in ids:
                lines.append(f"~\t{text[:CONTEXT_CHARS]}")
            else:
                ids[key] = len(ids) + 1
                new.append(ids[key])
                lines.append(f"{ids[key]}\t{text[:PIECE_CHARS]}")
        if not new:
            continue
        block = "\n".join(lines)
        if blocks and size + len(block) > CHUNK_CHARS:
            chunks.append((blocks, block_ids))
            blocks, block_ids, size = [], [], 0
        blocks.append(block)
        block_ids.extend(new)
        size += len(block) + 2
    if blocks:
        chunks.append((blocks, block_ids))

    chunk_dir = OUT / "chunks"
    if chunk_dir.exists():
        shutil.rmtree(chunk_dir)
    chunk_dir.mkdir(parents=True)
    labels_dir.mkdir(exist_ok=True)
    names: dict[str, list[int]] = {}
    for n, (chunk_blocks, chunk_ids) in enumerate(chunks, 1):
        name = f"{n:03d}"
        names[name] = chunk_ids
        head = f"# chunk {name}: label ids {chunk_ids[0]}..{chunk_ids[-1]} ({len(chunk_ids)} pieces)"
        (chunk_dir / f"chunk_{name}.txt").write_text(head + "\n\n" + "\n\n".join(chunk_blocks) + "\n", encoding="utf-8")
    (OUT / "GUIDE.md").write_text(GUIDE, encoding="utf-8")
    keys = sorted(ids, key=ids.get)
    MANIFEST.write_text(json.dumps({"rows": len(rows), "keys": keys, "chunks": names}), encoding="utf-8")
    print(f"{len(rows)} rows -> {len(ids)} unique pieces in {len(chunks)} chunks under {OUT}")
    return 0


def _read_labels(name: str, expected: set[int]) -> tuple[dict[int, str], list[str]]:
    path = OUT / "labels" / f"chunk_{name}.txt"
    if not path.exists():
        return {}, ["no label file"]
    got: dict[int, str] = {}
    problems: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        m = _LABEL_LINE.match(line)
        if not m:
            problems.append(f"bad line {line[:60]!r}")
            continue
        piece, tag = int(m[1]), m[2]
        if tag not in TAGS:
            problems.append(f"id {piece}: unknown tag {tag}")
        elif piece not in expected:
            problems.append(f"id {piece} is not in this chunk")
        elif piece in got and got[piece] != tag:
            problems.append(f"id {piece} tagged twice ({got[piece]}, {tag})")
        else:
            got[piece] = tag
    missing = len(expected - got.keys())
    if missing:
        problems.append(f"{missing} ids untagged")
    return got, problems


def _manifest() -> dict:
    if not MANIFEST.exists():
        sys.exit(f"{MANIFEST} missing; run prepare first")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def status(args: argparse.Namespace) -> int:
    chunks = _manifest()["chunks"]
    tags: collections.Counter[str] = collections.Counter()
    pending = []
    for name, ids in chunks.items():
        got, problems = _read_labels(name, set(ids))
        tags.update(got.values())
        if problems:
            pending.append(name)
            if not args.pending and got:
                print(f"chunk {name}: {len(got)}/{len(ids)}; " + "; ".join(problems[:4]))
    if args.pending:
        print(" ".join(pending))
        return 0
    done = len(chunks) - len(pending)
    print(f"{done}/{len(chunks)} chunks clean; tags " + " ".join(f"{t}={n}" for t, n in tags.most_common()))
    return 0


def _chunk_range(spec: str) -> list[str]:
    """"1-33,40" -> ["001", ..., "033", "040"]; a non-numeric part ("edu") is a recheck name."""
    names = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        if not lo.isdigit():
            names.append(part)
            continue
        names.extend(f"{n:03d}" for n in range(int(lo), int(hi or lo) + 1))
    return names


def recheck(args: argparse.Namespace) -> int:
    """Pull pieces matching a pattern out of some chunks into a recheck chunk.

    For a guide rule added after those chunks were labelled: the recheck chunk
    is labelled against the current guide and merge lets its tags win.
    """
    manifest = _manifest()
    pattern = re.compile(args.pattern, re.IGNORECASE)
    rechecks = manifest.setdefault("rechecks", {})
    blocks: list[str] = []
    picked: list[int] = []
    for name in _chunk_range(args.chunks):
        untagged: set[int] | None = None
        if args.untagged:  # redo what a labeller skipped; this recheck takes those ids over
            ids = set(manifest["chunks"].get(name) or rechecks.get(name, []))
            untagged = ids - _read_labels(name, ids)[0].keys()
            if name in rechecks:
                rechecks[name] = [i for i in rechecks[name] if i not in untagged]
        header, lines, prev = None, [], None
        text =(OUT / "chunks" / f"chunk_{name}.txt").read_text(encoding="utf-8")
        for line in text.splitlines() + ["## end"]:
            if line.startswith("## "):
                if lines:
                    blocks.append("\n".join([header, *lines]))
                header, lines, prev = line, [], None
                continue
            piece, sep, body = line.partition("\t")
            if not sep:
                continue
            if piece.isdigit() and pattern.search(body) and (untagged is None or int(piece) in untagged):
                if prev and prev not in lines:
                    lines.append(prev)  # the piece before, for its section
                lines.append(line)
                picked.append(int(piece))
            prev = f"~\t{body[:CONTEXT_CHARS]}"
    rechecks[args.name] = picked
    head = f"# chunk {args.name}: recheck of chunks {args.chunks} ({len(picked)} pieces)"
    (OUT / "chunks" / f"chunk_{args.name}.txt").write_text(head + "\n\n" + "\n\n".join(blocks) + "\n", encoding="utf-8")
    MANIFEST.write_text(json.dumps(manifest), encoding="utf-8")
    print(f"{len(picked)} pieces from chunks {args.chunks} -> chunks/chunk_{args.name}.txt")
    return 0


def _to_class(tag: str | None, soft_trait_as: str) -> str | None:
    if tag in CLASSES:
        return tag
    if tag == "SOFT_TRAIT":
        return soft_trait_as
    return None  # HEADING resolves from its section; UNSURE and untagged keep the old label


def merge(args: argparse.Namespace) -> int:
    manifest = _manifest()
    tags: dict[int, str] = {}
    unclean = []
    for name, ids in manifest["chunks"].items():
        got, problems = _read_labels(name, set(ids))
        tags.update(got)
        if problems:
            unclean.append(name)
    if unclean and not args.partial:
        print(f"{len(unclean)} chunks not clean ({' '.join(unclean[:10])}); finish them or pass --partial")
        return 1
    overridden = 0
    for name, ids in manifest.get("rechecks", {}).items():
        got, problems = _read_labels(name, set(ids))
        if problems and not args.partial:
            print(f"recheck {name} not clean ({'; '.join(problems[:3])}); finish it or pass --partial")
            return 1
        overridden += sum(1 for piece, tag in got.items() if tags.get(piece) != tag)
        tags.update(got)
    key_id = {key: n for n, key in enumerate(manifest["keys"], 1)}
    rows = _load(PIECES)
    if len(rows) != manifest["rows"]:
        print(f"pieces.jsonl has {len(rows)} rows, manifest {manifest['rows']}; ids would not line up")
        return 1

    out = [dict(row, label_prev=row["label"]) for row in rows]
    for idxs in _by_posting(rows).values():
        row_tags = [tags.get(key_id.get(_norm(rows[i]["text"]), 0)) for i in idxs]
        classes = [_to_class(tag, args.soft_trait_as) for tag in row_tags]
        following = None  # a heading takes the class of the next piece that has one
        untagged_after = False  # ...and keeps its old label while that piece is unlabelled
        for k in range(len(idxs) - 1, -1, -1):
            if row_tags[k] == "HEADING":
                classes[k] = following or (None if untagged_after else "BOILERPLATE")
            elif classes[k]:
                following = classes[k]
            elif row_tags[k] is None:
                untagged_after = True
        for i, tag, cls in zip(idxs, row_tags, classes):
            out[i]["opus_tag"] = tag
            if cls:
                out[i]["label"] = cls
                out[i]["teacher"] = TEACHER
            elif tag == "UNSURE":
                out[i]["uncertain"] = True

    relabelled = [r for r in out if r["opus_tag"]]
    confusion = collections.Counter((r["label_prev"], r["label"]) for r in relabelled)
    changed = sum(n for (a, b), n in confusion.items() if a != b)
    report = {
        "rows": len(out),
        "relabelled": len(relabelled),
        "changed": changed,
        "unclean_chunks": unclean,
        "recheck_overrides": overridden,
        "soft_trait_as": args.soft_trait_as,
        "opus_tags": collections.Counter(r["opus_tag"] for r in relabelled),
        "confusion_prev_to_new": {f"{a}->{b}": n for (a, b), n in confusion.most_common()},
    }
    with MERGED.open("w", encoding="utf-8") as fh:
        for row in out:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT / "merge_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(relabelled)}/{len(out)} rows relabelled, {changed} changed class -> {MERGED.name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--force", action="store_true", help="re-prepare even though label files exist")
    s = sub.add_parser("status")
    s.add_argument("--pending", action="store_true", help="print only the names of unfinished chunks")
    m = sub.add_parser("merge")
    m.add_argument("--partial", action="store_true", help="merge whatever chunks are clean")
    m.add_argument("--soft-trait-as", default="SKILL_DUTY", choices=CLASSES)
    r = sub.add_parser("recheck")
    r.add_argument("name", help="recheck chunk name, e.g. edu")
    r.add_argument("--chunks", required=True, help="chunk numbers or recheck names, e.g. 1-33 or edu")
    r.add_argument("--pattern", default=".", help="regex a piece must match")
    r.add_argument("--untagged", action="store_true", help="only pieces those chunks' labellers left untagged")
    args = ap.parse_args(argv)
    return {"prepare": prepare, "status": status, "merge": merge, "recheck": recheck}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
