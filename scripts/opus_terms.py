"""Label the skill terms in posting pieces with a model that only names them.

The "terms" column of pieces_opus.jsonl is the old teachers' (Gemini, Haiku,
rules): the Opus relabel redid each piece's class but never its terms, so
"#LI-EN1" still yields "LI". This pass has an Opus subagent read every piece
Opus classed as content (SKILL_DUTY or ROLE_FACTS) with its posting around it,
and write the terms a candidate would put on a Skills line, copied verbatim and
typed. Pieces classed BOILERPLATE or COMPANY_CONTEXT have no terms by
definition (nothing the job asks of the candidate), so they are shown as
context only and merged with an empty list: free negatives for a tagger.

  prepare  chunk the content pieces by posting under .resume_lab/boilerplate/opus_terms/
  status   check labels/chunk_NNN.txt: missing ids, unknown ids, bad types,
           terms that are not in the piece. --pending lists unfinished chunks.
  merge    write pieces_opus_terms.jsonl: every row of pieces_opus.jsonl with
           "opus_terms" [{"type", "text", "start"}] located in the row's own
           text, the old terms kept as terms_prev.

Usage:
    python scripts/opus_terms.py prepare
    python scripts/opus_terms.py status [--pending]
    python scripts/opus_terms.py merge [--partial]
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
sys.path.insert(0, str(ROOT / "scripts"))

from opus_relabel import _by_posting, _load, _norm  # noqa: E402

LAB = ROOT / ".resume_lab" / "boilerplate"
PIECES = LAB / "pieces_opus.jsonl"
OUT = LAB / "opus_terms"
MANIFEST = OUT / "manifest.json"
MERGED = LAB / "pieces_opus_terms.jsonl"

CONTENT = ("SKILL_DUTY", "ROLE_FACTS")
TYPES = ("TOOL", "STANDARD", "METHOD", "CREDENTIAL")
TEACHER = "opus-5.5"

CHUNK_CHARS = 55_000  # a little under the class pass: the answers are longer
CONTEXT_CHARS = 100
PIECE_CHARS = 1_500
_LABEL_LINE = re.compile(r"^\s*(\d+)\s*:(.*)$")

GUIDE = """# Posting skill-term labelling guide

You mark the skill terms in pieces of job postings for a resume tool. Whatever
you mark can be put on the candidate's Skills line and bolded in a bullet, so
mark only things a person would list under Skills. A chunk file holds several
postings, each split into pieces IN ORDER under a "## posting" header.

    <id><TAB><text>   mark the terms in this piece
    ~<TAB><text>      context only (another piece, or not about the job); no line

Types:

TOOL: a named thing the candidate would use. Software, programming languages,
  frameworks, libraries, platforms, cloud services, databases, operating
  systems, CAD/EDA/simulation packages, hardware, instruments, test equipment,
  machines, vehicles, lab equipment.
  "Python", "SolidWorks", "AWS", "Altium Designer", "oscilloscope", "PLC",
  "forklift", "Excel", "Jira", "LabVIEW", "MATLAB/Simulink", "CNC mill".
STANDARD: a named code, standard, regulation or specification the job works to.
  "ISO 9001", "ASME Y14.5", "IPC-A-610", "IEC 61508", "CSA Z462", "GMP", "HIPAA".
METHOD: a named technical skill, method or field that fits on a Skills line.
  "GD&T", "FEA", "PCB design", "PID control", "machine learning", "root cause
  analysis", "Six Sigma", "Agile", "soldering", "statistical process control",
  "CI/CD", "circuit analysis", "thermodynamics".
  When a named tool sits inside the phrase, mark the tool, not the phrase:
  "writing SQL queries" -> TOOL=SQL; "React Native development" -> TOOL=React Native.
CREDENTIAL: a licence, certification or clearance the candidate holds.
  "P.Eng", "EIT", "G2 licence", "WHMIS", "First Aid/CPR", "Secret clearance",
  "AWS Certified Solutions Architect", "CCNA".

Not terms:
- soft skills and traits: "communication", "teamwork", "problem-solving",
  "attention to detail", "leadership", "time management".
- generic nouns: "software", "systems", "data", "engineering", "hardware",
  "tools", "technology", "design", "documentation", "testing", "reports".
  Mark the specific phrase when there is one: "unit testing", "technical
  documentation" only if it is a named practice; plain "testing" is not.
- degrees, programs, years of study, GPA: "Bachelor's in Mechanical
  Engineering", "3rd year", "co-op program".
- the employer, its products, customers, teams, sites; job titles; locations;
  job-board and hashtag furniture ("#LI-EN1", "Req ID"); application systems
  ("Workday", "iCIMS") when named only as the way to apply.
- a term listed as something the company uses but the candidate is not asked
  to touch is still a term if the piece is about the job's work.

Settled cases:
- Standards bodies used as a requirement ("UL standards", "ULC listing
  requirements", "CSA") are STANDARD: mark "UL", "ULC", "CSA".
- Drawing types the candidate reads or produces are METHOD: "schematics",
  "blueprints", "wiring diagrams", "P&IDs". Plain "drawings" or "documents" is not.
- Bare "troubleshooting", "debugging", "testing", "commissioning" are not
  terms; a qualified one is ("PLC troubleshooting", "regression testing",
  "data center commissioning").
- Coordinated lists: mark only contiguous phrases ("unit and integration
  testing" -> "integration testing"); never stitch words together.
- Subjects a tutor or teacher must know ("calculus", "organic chemistry") are METHOD.
- Screenings and checks a candidate must pass ("vulnerable sector screening",
  "background check") are not terms; a clearance level is ("Secret clearance").

Spans:
- Copy each term EXACTLY as written in the piece: same spelling, case,
  punctuation. It must be a contiguous substring of the piece text.
- Shortest span that names the thing: "experience with Docker containers" ->
  "Docker"; "proficiency in Microsoft Excel" -> "Microsoft Excel".
- Lists: mark each item separately. "C/C++" -> "C/C++" as one term is fine
  when written that way; "Python, Java and Go" -> three terms.
- A term written twice in one piece is marked once.
- Do not expand abbreviations or add words that are not in the text.

Output: one line per id, nothing else. No reasoning, no headers, no fences.

    <id>:TYPE=term|TYPE=term|...
    <id>:-                          (a piece with no terms)

Example:
    412:TOOL=Python|TOOL=Docker|METHOD=CI/CD
    413:-
    414:STANDARD=ISO 9001|METHOD=root cause analysis

Every id in the chunk appears exactly once.
"""


def prepare(args: argparse.Namespace) -> int:
    labels_dir = OUT / "labels"
    if labels_dir.exists() and any(labels_dir.iterdir()) and not args.force:
        print(f"{labels_dir} already has label files; re-preparing renumbers ids. Use --force.")
        return 1
    rows = [r for r in _load(PIECES) if not r.get("uncertain")]
    ids: dict[str, int] = {}
    texts: dict[int, str] = {}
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
            if rows[i]["label"] not in CONTENT or key in ids:
                lines.append(f"~\t{text[:CONTEXT_CHARS]}")
                continue
            ids[key] = len(ids) + 1
            texts[ids[key]] = text[:PIECE_CHARS]
            new.append(ids[key])
            lines.append(f"{ids[key]}\t{texts[ids[key]]}")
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
        head = f"# chunk {name}: mark ids {chunk_ids[0]}..{chunk_ids[-1]} ({len(chunk_ids)} pieces)"
        (chunk_dir / f"chunk_{name}.txt").write_text(head + "\n\n" + "\n\n".join(chunk_blocks) + "\n", encoding="utf-8")
    (OUT / "GUIDE.md").write_text(GUIDE, encoding="utf-8")
    keys = sorted(ids, key=ids.get)
    MANIFEST.write_text(json.dumps({"keys": keys, "texts": texts, "chunks": names}), encoding="utf-8")
    print(f"{len(rows)} rows -> {len(ids)} unique content pieces in {len(chunks)} chunks under {OUT}")
    return 0


def _manifest() -> dict:
    if not MANIFEST.exists():
        sys.exit(f"{MANIFEST} missing; run prepare first")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _read_labels(name: str, expected: set[int], texts: dict) -> tuple[dict[int, list[tuple[str, str]]], list[str]]:
    """Terms per id from one label file, and what is wrong with it.

    A term not found verbatim in its piece is a problem; a case-only mismatch
    is accepted, since merge locates terms case-insensitively.
    """
    path = OUT / "labels" / f"chunk_{name}.txt"
    if not path.exists():
        return {}, ["no label file"]
    got: dict[int, list[tuple[str, str]]] = {}
    problems: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        m = _LABEL_LINE.match(line)
        if not m:
            problems.append(f"bad line {line[:60]!r}")
            continue
        piece, body = int(m[1]), m[2].strip()
        if piece not in expected:
            problems.append(f"id {piece} is not in this chunk")
            continue
        if piece in got:
            problems.append(f"id {piece} labelled twice")
            continue
        terms: list[tuple[str, str]] = []
        if body != "-":
            text = texts[str(piece)].lower()
            for part in body.split("|"):
                kind, sep, term = part.partition("=")
                kind, term = kind.strip(), term.strip()
                if not sep or kind not in TYPES or not term:
                    problems.append(f"id {piece}: bad term {part[:40]!r}")
                elif term.lower() not in text:
                    problems.append(f"id {piece}: {term!r} not in the piece")
                else:
                    terms.append((kind, term))
        got[piece] = terms
    missing = len(expected - got.keys())
    if missing:
        problems.append(f"{missing} ids unlabelled")
    return got, problems


def status(args: argparse.Namespace) -> int:
    manifest = _manifest()
    kinds: collections.Counter[str] = collections.Counter()
    pending = []
    empty = 0
    for name, ids in manifest["chunks"].items():
        got, problems = _read_labels(name, set(ids), manifest["texts"])
        for terms in got.values():
            empty += not terms
            kinds.update(k for k, _ in terms)
        # A few stray terms the labeller misspelled are dropped at merge; only
        # structural problems keep a chunk pending.
        blocking = [p for p in problems if "not in the piece" not in p]
        if blocking:
            pending.append(name)
        if problems and not args.pending and got:
            print(f"chunk {name}: {len(got)}/{len(ids)}; " + "; ".join(problems[:4]))
    if args.pending:
        print(" ".join(pending))
        return 0
    done = len(manifest["chunks"]) - len(pending)
    print(f"{done}/{len(manifest['chunks'])} chunks clean; pieces with no terms {empty}; "
          + " ".join(f"{k}={n}" for k, n in kinds.most_common()))
    return 0


def _locate(text: str, term: str) -> int:
    """Start of `term` in `text`, whitespace-insensitive and case-insensitive; -1 if absent."""
    pattern = r"\s+".join(re.escape(word) for word in term.split())
    m = re.search(pattern, text) or re.search(pattern, text, re.IGNORECASE)
    return m.start() if m else -1


def merge(args: argparse.Namespace) -> int:
    manifest = _manifest()
    by_key: dict[str, list[tuple[str, str]]] = {}
    unfinished = []
    for name, ids in manifest["chunks"].items():
        got, problems = _read_labels(name, set(ids), manifest["texts"])
        if any("not in the piece" not in p for p in problems):
            unfinished.append(name)
            if not args.partial:
                continue
        for piece, terms in got.items():
            by_key[manifest["keys"][piece - 1]] = terms
    if unfinished and not args.partial:
        print(f"{len(unfinished)} chunks unfinished ({' '.join(unfinished[:10])}...); merge --partial to merge anyway")
        return 1

    rows = _load(PIECES)
    out, stats = [], collections.Counter()
    for row in rows:
        row = dict(row)
        row["terms_prev"] = row.get("terms") or []
        if row.get("uncertain"):
            stats["uncertain"] += 1
        elif row["label"] not in CONTENT:
            row["opus_terms"] = []
            stats["junk, no terms"] += 1
        else:
            terms = by_key.get(_norm(" ".join(row["text"].split())))
            if terms is None:
                stats["content, unlabelled"] += 1
            else:
                located = []
                for kind, term in terms:
                    start = _locate(row["text"], term)
                    if start < 0:
                        stats["term not located"] += 1
                        continue
                    end = start + len(re.search(r"\s+".join(re.escape(w) for w in term.split()),
                                                row["text"][start:], re.IGNORECASE)[0])
                    located.append({"type": kind, "text": row["text"][start:end], "start": start})
                row["opus_terms"] = located
                row["terms_teacher"] = TEACHER
                stats["content, labelled"] += 1
        out.append(row)
    MERGED.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")
    print(f"{MERGED}: " + ", ".join(f"{k} {v}" for k, v in stats.most_common()))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--force", action="store_true")
    s = sub.add_parser("status")
    s.add_argument("--pending", action="store_true")
    m = sub.add_parser("merge")
    m.add_argument("--partial", action="store_true")
    args = ap.parse_args(argv)
    return {"prepare": prepare, "status": status, "merge": merge}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
