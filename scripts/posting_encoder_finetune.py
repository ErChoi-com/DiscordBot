"""Fine-tune nomic itself for the posting head, and score it against the frozen one.

The live posting head is a linear layer on frozen nomic-embed-text-v1.5
vectors. This trains the whole encoder plus that layer on the same pieces,
splits and loss as scripts/posting_head_retrain.py (focal 2, asym 2.5 on a
duty or role fact predicted as a dropped class, balanced class weights,
warmup + cosine) plus posting_train.py's encoder settings (lr 2e-5 on the
encoder, grad clip 1.0, weight decay 0.01, a few epochs), then scores both on
the employer-held-out test pieces at fixed content budgets.

Deploying a winner is not free: the bot shares one nomic for seniority,
skills and the posting head, so a fine-tuned copy is a second 137M-parameter
encoder pass per posting on the bot's CPU. Measure first.

Needs a CUDA torch (the project .venv has one):
    .venv/Scripts/python.exe scripts/posting_encoder_finetune.py [--epochs 3] [--seed 0] [--save]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from posting_head_context import CLASSES, DROP, PROTECT, evaluate, embeddings  # noqa: E402
from posting_head_retrain import build_splits  # noqa: E402
from services.semantic.engine import HF_MODEL_ID, HF_MODEL_REVISION, task_prefix  # noqa: E402
from services.semantic.prompts import TASK_CLASSIFICATION  # noqa: E402

LAB = ROOT / ".resume_lab" / "boilerplate"
PIECES = LAB / "pieces_opus.jsonl"
STAGED_WEIGHTS = LAB / "heads" / "posting_opus" / "master_matryoshka_weights.pt"
OUT_DIR = LAB / "heads" / "posting_ft"
REPORT = LAB / "posting_encoder_finetune_report.json"


class Classifier(nn.Module):
    def __init__(self, st) -> None:
        super().__init__()
        self.st = st
        self.head = nn.Linear(768, len(CLASSES))

    def forward(self, features: dict) -> torch.Tensor:
        # The engine's path: raw sentence embedding, sliced to 768, unit length.
        emb = self.st(features)["sentence_embedding"][:, :768]
        return self.head(nn.functional.normalize(emb, dim=-1))


def predict(model: Classifier, texts: list[str], device: str, batch: int = 128) -> torch.Tensor:
    model.eval()
    prefix = task_prefix(TASK_CLASSIFICATION)
    out = []
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        for i in range(0, len(texts), batch):
            feats = model.st.tokenize([prefix + t for t in texts[i:i + batch]])
            feats = {k: v.to(device) if torch.is_tensor(v) else v for k, v in feats.items()}
            out.append(torch.softmax(model(feats).float(), -1).cpu())
    return torch.cat(out)


def macro_f1(probs: torch.Tensor, y: torch.Tensor) -> float:
    return evaluate(probs, y, torch.ones(len(y)), torch.ones(len(y)))["macro_f1"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pieces", type=Path, default=PIECES)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--encoder-lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--save", action="store_true", help="keep the best encoder + head under heads/posting_ft")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("needs CUDA; run with the project .venv")
    device = "cuda"
    torch.manual_seed(args.seed)

    from sentence_transformers import SentenceTransformer

    rows = [json.loads(line) for line in args.pieces.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if not r.get("uncertain")]
    splits, stats = build_splits(rows, 7, 0.2, 0.1)
    data = {k: ([t for t, _ in v], torch.tensor([CLASSES.index(l) for _, l in v])) for k, v in splits.items()}
    print(json.dumps(stats["pieces"]), flush=True)

    st = SentenceTransformer(HF_MODEL_ID, revision=HF_MODEL_REVISION, trust_remote_code=True, device=device)
    st.max_seq_length = args.max_len
    model = Classifier(st).to(device)

    # Start the head where the frozen run ended, so epoch 1 refines rather than
    # learns the classes from a random layer through a moving encoder.
    staged = torch.load(STAGED_WEIGHTS, map_location="cpu", weights_only=False)
    order = [list(staged["classes"]).index(c) for c in CLASSES]
    with torch.no_grad():
        model.head.weight.copy_(staged["weight"].float()[order, :768])
        model.head.bias.copy_(staged["bias"].float()[order])

    tr_texts, tr_y = data["train"]
    counts = torch.bincount(tr_y, minlength=len(CLASSES)).float()
    class_w = (counts.sum() / (len(CLASSES) * counts.clamp(min=1))).to(device)
    protect = torch.tensor([CLASSES.index(c) for c in PROTECT], device=device)
    drop = torch.tensor([CLASSES.index(c) for c in DROP], device=device)
    opt = torch.optim.AdamW([
        {"params": model.st.parameters(), "lr": args.encoder_lr},
        {"params": model.head.parameters(), "lr": args.head_lr},
    ], weight_decay=0.01)
    steps = args.epochs * math.ceil(len(tr_texts) / args.batch)
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    )
    scaler = torch.amp.GradScaler("cuda")
    prefix = task_prefix(TASK_CLASSIFICATION)
    g = torch.Generator().manual_seed(args.seed)

    va_texts, va_y = data["val"]
    best_f1, best_epoch, history = -1.0, 0, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order_idx = torch.randperm(len(tr_texts), generator=g).tolist()
        running = 0.0
        for step, i in enumerate(range(0, len(order_idx), args.batch), 1):
            idx = order_idx[i:i + args.batch]
            feats = model.st.tokenize([prefix + tr_texts[j] for j in idx])
            feats = {k: v.to(device) if torch.is_tensor(v) else v for k, v in feats.items()}
            y = tr_y[idx].to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(feats).float()
            ce = nn.functional.cross_entropy(logits, y, weight=class_w, reduction="none")
            pt = torch.softmax(logits, -1).gather(1, y.unsqueeze(1)).squeeze(1)
            ce = (1 - pt.clamp(1e-6, 1)) ** 2.0 * ce
            bad = torch.isin(y, protect) & torch.isin(logits.argmax(-1), drop)
            loss = torch.where(bad, ce * 2.5, ce).mean()
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += float(loss)
            if step % 200 == 0:
                print(f"epoch {epoch} step {step} loss {running / step:.4f} ({time.time() - t0:.0f}s)", flush=True)
        f1 = macro_f1(predict(model, va_texts, device), va_y)
        history.append({"epoch": epoch, "loss": round(running / step, 4), "val_macro_f1": f1})
        print(f"epoch {epoch}: val macro F1 {f1} ({time.time() - t0:.0f}s)", flush=True)
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if args.save:
                # On disk as soon as it is best: a crash in a later epoch
                # (CUDA OOM from another GPU job) should not cost the run.
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                torch.save(best_state, OUT_DIR / f"posting_ft_seed{args.seed}.pt")
    model.load_state_dict(best_state)

    te_texts, te_y = data["test"]
    lengths = torch.tensor([float(len(t)) for t in te_texts])
    ones = torch.ones(len(te_y))
    report = {"args": {k: str(v) for k, v in vars(args).items()}, "test_pieces": len(te_texts),
              "best_epoch": best_epoch, "history": history, "train_seconds": round(time.time() - t0)}
    # The frozen reference on the very same pieces.
    emb = embeddings(set(te_texts))
    x = torch.stack([emb[t] for t in te_texts])
    with torch.no_grad():
        frozen = torch.softmax(x @ staged["weight"].float()[:, :768].T + staged["bias"].float(), -1)[:, order]
    report["posting_opus (frozen)"] = evaluate(frozen, te_y, ones, lengths)
    report["finetuned"] = evaluate(predict(model, te_texts, device), te_y, ones, lengths)
    for name in ("posting_opus (frozen)", "finetuned"):
        print(name, json.dumps(report[name]), flush=True)

    path = REPORT.with_name(f"{REPORT.stem}_seed{args.seed}.json")
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
