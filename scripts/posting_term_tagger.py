"""Train a skill-term tagger on the Opus term labels, and score it against the rules.

The terms a resume puts on its Skills line and bolds in bullets come from
structured._extract_jd_tools: curated term lists plus a guess from spelling,
which takes "AODA", "PDF" and "LI" for tools when they survive the boilerplate
cut. This learns the terms instead, from scripts/opus_terms.py's labels
(pieces_opus_terms.jsonl): a typed BIO tag per token (TOOL, STANDARD, METHOD,
CREDENTIAL) read off nomic-embed-text-v1.5's token states.

  --mode frozen    nomic frozen, a small BiGRU head over its token states
  --mode finetune  nomic trained with the head (CUDA)

Scored on employer-held-out pieces (posting_head_context.split_rows, seed 7):
term-level precision and recall per piece and per posting, exact and lenient
(one term inside the other on word boundaries), against the rules extractor
given the same postings' content pieces. Content pieces only, for both, so
the comparison is the picker and not the boilerplate cut in front of it; the
tagger is also scored on every piece, junk included, to show it stays quiet
there.

    .venv/Scripts/python.exe scripts/posting_term_tagger.py [--mode frozen] [--epochs 8] [--save]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from posting_head_context import _company, split_rows  # noqa: E402
from services.semantic.engine import task_prefix  # noqa: E402
from services.resumes.posting_terms import (  # noqa: E402
    IGNORE, MAX_LEN, TAGS, TYPES, Encoded, TermHead, decode, save_term_tagger,
)
from services.semantic.prompts import HF_MODEL_ID, HF_MODEL_REVISION, TASK_CLASSIFICATION  # noqa: E402

LAB = ROOT / ".resume_lab" / "boilerplate"
PIECES = LAB / "pieces_opus_terms.jsonl"
SAVE_DIR = LAB / "heads" / "posting_terms"
REPORT = LAB / "posting_term_tagger_report.json"

CONTENT = ("SKILL_DUTY", "ROLE_FACTS")


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "opus_terms" not in r or len(str(r.get("text") or "").strip()) < 2:
            continue
        r["text"] = str(r["text"])
        rows.append(r)
    return rows


def norm_term(term: str) -> str:
    return " ".join(term.lower().split()).strip(".,;:()[]{}'\"")


def lenient_match(a: str, b: str) -> bool:
    if a == b:
        return True
    short, long_ = sorted((a, b), key=len)
    return bool(short) and re.search(rf"(?<![a-z0-9]){re.escape(short)}(?![a-z0-9])", long_) is not None


class Tagger(TermHead):
    """The production head, with nomic in front of it for --mode finetune."""

    def __init__(self, encoder: nn.Module | None) -> None:
        super().__init__()
        self.encoder = encoder

    def head(self, states: torch.Tensor) -> torch.Tensor:
        return TermHead.forward(self, states)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # bf16 for the encoder only: no loss scaling needed, and the GRU head
        # stays in fp32 where cuDNN supports it.
        with torch.autocast(input_ids.device.type, dtype=torch.bfloat16, enabled=input_ids.is_cuda):
            states = self.encoder(input_ids=input_ids, attention_mask=attention_mask)[0]
        return self.head(states.float())


def pad(seqs: list[list[int]], value: int) -> torch.Tensor:
    width = max(len(s) for s in seqs)
    return torch.tensor([s + [value] * (width - len(s)) for s in seqs])


def token_states(encoder, encs: list[Encoded], device: str, batch: int = 64, fp32: bool = False) -> list[torch.Tensor]:
    """Frozen nomic token states per text, on the CPU: fp16 (training), or fp32 as the bot computes them."""
    out = []
    encoder.eval()
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda" and not fp32):
        for i in range(0, len(encs), batch):
            part = encs[i:i + batch]
            ids = pad([e.input_ids for e in part], 0).to(device)
            mask = (pad([[1] * len(e.input_ids) for e in part], 0)).to(device)
            states = encoder(input_ids=ids, attention_mask=mask)[0]
            out.extend((states[j, :len(e.input_ids)].float() if fp32 else states[j, :len(e.input_ids)].half()).cpu()
                       for j, e in enumerate(part))
    return out


def predict(model: Tagger, encs: list[Encoded], states: list[torch.Tensor] | None, device: str,
            batch: int = 64) -> list[list[int]]:
    model.eval()
    tags = []
    with torch.no_grad():
        for i in range(0, len(encs), batch):
            part = encs[i:i + batch]
            if states is not None:
                x = nn.utils.rnn.pad_sequence([s.float() for s in states[i:i + batch]], batch_first=True).to(device)
                logits = model.head(x)
            else:
                ids = pad([e.input_ids for e in part], 0).to(device)
                mask = pad([[1] * len(e.input_ids) for e in part], 0).to(device)
                logits = model(ids, mask)
            best = logits.float().argmax(-1).cpu()
            tags.extend(best[j, :len(e.input_ids)].tolist() for j, e in enumerate(part))
    return tags


def prf(tp: int, n_pred: int, n_gold: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "pred": n_pred, "gold": n_gold}


def score_sets(pairs: list[tuple[set[str], set[str]]]) -> dict:
    """Micro P/R over (predicted, gold) term sets, exact and lenient."""
    exact = sum(len(p & g) for p, g in pairs)
    n_pred = sum(len(p) for p, _ in pairs)
    n_gold = sum(len(g) for _, g in pairs)
    hit_p = sum(sum(any(lenient_match(x, y) for y in g) for x in p) for p, g in pairs)
    hit_g = sum(sum(any(lenient_match(x, y) for y in p) for x in g) for p, g in pairs)
    lenient = {"precision": round(hit_p / n_pred, 4) if n_pred else 0.0,
               "recall": round(hit_g / n_gold, 4) if n_gold else 0.0}
    pl, rl = lenient["precision"], lenient["recall"]
    lenient["f1"] = round(2 * pl * rl / (pl + rl), 4) if pl + rl else 0.0
    return {"exact": prf(exact, n_pred, n_gold), "lenient": lenient}


def rules_terms(text: str) -> set[str]:
    """What the live picker returns for this text, the boilerplate cut bypassed."""
    import services.resumes.structured as structured

    # _extract_jd_tools looks the cut up in its own submodule.
    real = structured.jd_tools.strip_listing_plumbing
    structured.jd_tools.strip_listing_plumbing = lambda t, **_: t
    try:
        return {norm_term(t) for t in structured._extract_jd_tools(text, ())}
    finally:
        structured.jd_tools.strip_listing_plumbing = real


def evaluate(rows: list[dict], idxs: list[int], preds: dict[str, list[tuple[str, str]]], with_rules: bool) -> dict:
    gold_of = lambda r: {norm_term(t["text"]) for t in r["opus_terms"]}  # noqa: E731
    pred_of = lambda r: {norm_term(t) for _, t in preds[r["text"]]}  # noqa: E731
    content = [rows[i] for i in idxs if rows[i]["label"] in CONTENT]
    report = {
        "pieces_content": score_sets([(pred_of(r), gold_of(r)) for r in content]),
        "junk_pieces_with_a_term": round(sum(bool(preds[rows[i]["text"]]) for i in idxs if rows[i]["label"] not in CONTENT)
                                         / max(1, sum(rows[i]["label"] not in CONTENT for i in idxs)), 4),
    }
    per_type = {}
    for kind in TYPES:
        g = [({norm_term(t) for k, t in preds[r["text"]] if k == kind},
              {norm_term(t["text"]) for t in r["opus_terms"] if t["type"] == kind}) for r in content]
        per_type[kind] = score_sets(g)["exact"]
    report["pieces_by_type"] = per_type
    postings: dict[str, list[dict]] = collections.defaultdict(list)
    for r in content:
        postings[r["pid"]].append(r)
    pairs, rule_pairs, rule_by_type = [], [], collections.Counter()
    gold_by_type = collections.Counter()
    for pid, prs in postings.items():
        prs.sort(key=lambda r: int(r.get("idx") or 0))
        gold = set().union(*(gold_of(r) for r in prs))
        pairs.append((set().union(*(pred_of(r) for r in prs)), gold))
        if with_rules:
            got = rules_terms("\n".join(r["text"] for r in prs))
            rule_pairs.append((got, gold))
            for r in prs:
                for t in r["opus_terms"]:
                    gold_by_type[t["type"]] += 1
                    rule_by_type[t["type"]] += any(lenient_match(norm_term(t["text"]), x) for x in got)
    report["postings"] = {"n": len(postings), "tagger": score_sets(pairs)}
    if with_rules:
        report["postings"]["rules"] = score_sets(rule_pairs)
        report["postings"]["rules_lenient_recall_by_type"] = {
            k: round(rule_by_type[k] / gold_by_type[k], 4) for k in TYPES if gold_by_type[k]}
    return report


def export(rows: list[dict], idxs: list[int], tokenizer, encoder, prefix: str, device: str) -> int:
    """Re-score the saved frozen head on fp32 token states, as the bot computes them, and write
    the production artifact (posting_terms.ARTIFACT_NAME) next to it.

    Training cached fp16 states under autocast; serving runs fp32. The test
    split is scored both ways so the artifact carries what it scores as served.
    """
    from services.resumes.posting_terms import ARTIFACT_NAME

    data = torch.load(SAVE_DIR / "posting_term_tagger_frozen.pt", map_location="cpu", weights_only=True)
    model = Tagger(None)
    model.load_state_dict(data["state"])
    model.to(device)
    seen, encs = set(), []
    for i in idxs:
        if rows[i]["text"] not in seen:
            seen.add(rows[i]["text"])
            encs.append((rows[i]["text"], Encoded(tokenizer, rows[i]["text"], rows[i]["opus_terms"], prefix)))
    long = sum(len(tokenizer(prefix + text)["input_ids"]) > MAX_LEN for text, _ in encs)
    states = token_states(encoder, [e for _, e in encs], device, fp32=True)
    tags = predict(model, [e for _, e in encs], states, device)
    report = evaluate(rows, idxs, {text: decode(e, t, text) for (text, e), t in zip(encs, tags)}, with_rules=False)
    trained = json.loads(REPORT.with_name(f"{REPORT.stem}_frozen.json").read_text(encoding="utf-8"))["test"]
    summary = {
        "pieces_over_max_len": f"{long}/{len(encs)}",
        "posting_f1_fp32": report["postings"]["tagger"]["exact"]["f1"],
        "posting_f1_trained": trained["postings"]["tagger"]["exact"]["f1"],
        "piece_f1_fp32": report["pieces_content"]["exact"]["f1"],
        "piece_f1_trained": trained["pieces_content"]["exact"]["f1"],
    }
    print(json.dumps(summary, indent=1), flush=True)
    save_term_tagger(SAVE_DIR / ARTIFACT_NAME, data["state"], {"test_fp32": report, **summary})
    print(f"artifact: {SAVE_DIR / ARTIFACT_NAME}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pieces", type=Path, default=PIECES)
    ap.add_argument("--mode", choices=("frozen", "finetune"), default="frozen")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--encoder-lr", type=float, default=2e-5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-rules", action="store_true", help="skip the rules baseline (it needs the bot's term lists)")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--export", action="store_true",
                    help="no training: re-score the saved frozen head as served (fp32) and write the bot's artifact")
    args = ap.parse_args()
    device = args.device
    torch.manual_seed(args.seed)

    from sentence_transformers import SentenceTransformer

    rows = load_rows(args.pieces)
    companies = sorted({_company(r) for r in rows})
    splits = split_rows(rows, 7, 0.2, 0.1, companies)
    print(json.dumps({k: len(v) for k, v in splits.items()}), flush=True)

    st = SentenceTransformer(HF_MODEL_ID, revision=HF_MODEL_REVISION, trust_remote_code=True, device=device)
    tokenizer = st.tokenizer
    encoder = st[0].auto_model
    prefix = task_prefix(TASK_CLASSIFICATION)
    if args.export:
        return export(rows, splits["test"], tokenizer, encoder, prefix, device)

    # One example per distinct text within a split.
    data = {}
    for name, idxs in splits.items():
        seen, encs = set(), []
        for i in idxs:
            r = rows[i]
            if r["text"] in seen:
                continue
            seen.add(r["text"])
            encs.append((r["text"], Encoded(tokenizer, r["text"], r["opus_terms"], prefix)))
        data[name] = encs
    print({k: len(v) for k, v in data.items()}, flush=True)

    model = Tagger(encoder if args.mode == "finetune" else None).to(device)
    states = {}
    t0 = time.time()
    if args.mode == "frozen":
        for name, encs in data.items():
            states[name] = token_states(encoder, [e for _, e in encs], device)
        print(f"token states cached ({time.time() - t0:.0f}s)", flush=True)
        encoder.to("cpu")
        params = [{"params": model.parameters(), "lr": args.lr}]
    else:
        head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
        params = [{"params": model.encoder.parameters(), "lr": args.encoder_lr}, {"params": head_params, "lr": args.lr}]

    train = data["train"]
    counts = collections.Counter(t for _, e in train for t in e.labels if t != IGNORE)
    weight = torch.tensor([1.0 if k == 0 else 3.0 for k in range(len(TAGS))], device=device)
    print("train token tags", {TAGS[k]: v for k, v in sorted(counts.items())}, flush=True)
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(train) / args.batch)
    warm = max(1, int(0.06 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    g = torch.Generator().manual_seed(args.seed)

    def predictions(name: str) -> dict[str, list[tuple[str, str]]]:
        encs = data[name]
        tags = predict(model, [e for _, e in encs], states.get(name), device)
        return {text: decode(e, t, text) for (text, e), t in zip(encs, tags)}

    val_idx = splits["val"]
    best, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train), generator=g).tolist()
        running, n = 0.0, 0
        for i in range(0, len(order), args.batch):
            idx = order[i:i + args.batch]
            y = pad([train[j][1].labels for j in idx], IGNORE).to(device)
            if args.mode == "frozen":
                x = nn.utils.rnn.pad_sequence([states["train"][j].float() for j in idx], batch_first=True).to(device)
                logits = model.head(x)
            else:
                ids = pad([train[j][1].input_ids for j in idx], 0).to(device)
                mask = pad([[1] * len(train[j][1].input_ids) for j in idx], 0).to(device)
                logits = model(ids, mask)
            loss = nn.functional.cross_entropy(logits.float().reshape(-1, len(TAGS)), y.reshape(-1),
                                               weight=weight, ignore_index=IGNORE)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            n += 1
        val = evaluate(rows, val_idx, predictions("val"), with_rules=False)
        f1 = val["pieces_content"]["exact"]["f1"]
        history.append({"epoch": epoch, "loss": round(running / n, 4), "val_piece_f1": f1})
        print(f"epoch {epoch} loss {running / n:.4f} val piece F1 {f1} ({time.time() - t0:.0f}s)", flush=True)
        if f1 > best:
            best = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                          if args.mode == "finetune" or not k.startswith("encoder.")}
    model.load_state_dict(best_state, strict=False)

    report = {"args": {k: str(v) for k, v in vars(args).items()}, "history": history,
              "test": evaluate(rows, splits["test"], predictions("test"), with_rules=not args.no_rules)}
    print(json.dumps(report["test"], indent=1), flush=True)
    path = REPORT.with_name(f"{REPORT.stem}_{args.mode}.json")
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.save:
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({"tags": list(TAGS), "mode": args.mode, "state": best_state, "max_len": MAX_LEN,
                    "encoder": {"model": HF_MODEL_ID, "revision": HF_MODEL_REVISION, "prefix": prefix}},
                   SAVE_DIR / f"posting_term_tagger_{args.mode}.pt")
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
