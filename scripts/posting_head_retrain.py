"""Retrain the nomic posting-piece head on every labeled piece, then compare.

Input: .resume_lab/boilerplate/pieces.jsonl (scripts/posting_label.py and the
relabel passes). The live head (models/posting_encoder) was fit on ~31k of
those pieces; this fits a candidate on all of them in a staging head directory
under .resume_lab, scores the live head and the candidate on the SAME
employer-held-out pieces, and with --promote copies the candidate over the
live weights (the live ones are backed up first -- they are not in git).

Three employer-disjoint splits, so a company's house boilerplate never sits on
both sides of a comparison:
    test  held-out companies; scored, never trained on or used for selection
    val   the trainer's epoch selection (dataset.jsonl split "val")
    train everything else
Test pieces the live head trained on are excluded from its comparison, so the
live head is not scored on its own training data.

The operating point matters more than macro F1: retain_resume_relevant_text
drops a piece only when the head says BOILERPLATE at >= NOMIC_THRESHOLD, so the
report gives boilerplate recall and content loss (real pieces dropped) there.

Usage:
    .venv/Scripts/python.exe scripts/posting_head_retrain.py
    .venv/Scripts/python.exe scripts/posting_head_retrain.py --promote
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from services.resumes.posting_classifier import BOILERPLATE_LABEL, NOMIC_DIM, NOMIC_THRESHOLD  # noqa: E402
from services.semantic.head_trainer import MatryoshkaLinearHead, SemanticHeadManager  # noqa: E402
from services.semantic.prompts import MASTER_EMBEDDING_DIM, TASK_CLASSIFICATION  # noqa: E402

LAB = ROOT / ".resume_lab" / "boilerplate"
PIECES = LAB / "pieces.jsonl"
LAB_CACHE = LAB / "nomic_embeddings_cache_768.pt"
STAGING_HEADS = LAB / "heads"
CANDIDATE = "posting_candidate"
LIVE_DIR = ROOT / "models" / "posting_encoder"
LIVE_WEIGHTS = LIVE_DIR / "master_matryoshka_weights.pt"
BACKUPS = LAB / "backups"
REPORT = LAB / "posting_head_retrain_report.json"


def _company(row: dict) -> str:
    return str(row.get("company") or "").strip().lower() or "unknown"


def build_splits(
    rows: list[dict], seed: int, test_frac: float, val_frac: float
) -> tuple[dict[str, list[tuple[str, str]]], dict]:
    """One label per unique text, split by employer.

    A text repeated across postings (house boilerplate, stock EEO lines) gets
    its majority label; a tie between labels is dropped as unresolvable. It
    lands in test or val only if EVERY company it appears under is in that
    split -- otherwise it is train, because the same sentence on both sides
    would score memorisation, not generalisation.
    """
    companies = sorted({_company(r) for r in rows})
    random.Random(seed).shuffle(companies)
    n_test = max(1, int(len(companies) * test_frac))
    n_val = max(1, int(len(companies) * val_frac))
    test_c = set(companies[:n_test])
    val_c = set(companies[n_test:n_test + n_val])

    labels: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    seen_in: dict[str, set[str]] = collections.defaultdict(set)
    for row in rows:
        text = str(row.get("text") or "").strip()
        if len(text) < 2 or not row.get("label"):
            continue
        labels[text][row["label"]] += 1
        seen_in[text].add(_company(row))

    splits: dict[str, list[tuple[str, str]]] = {"train": [], "val": [], "test": []}
    ties = 0
    for text, counts in labels.items():
        top = counts.most_common(2)
        if len(top) == 2 and top[0][1] == top[1][1]:
            ties += 1
            continue
        where = seen_in[text]
        split = "test" if where <= test_c else "val" if where <= val_c else "train"
        splits[split].append((text, top[0][0]))
    stats = {
        "rows": len(rows),
        "unique_texts": len(labels),
        "label_ties_dropped": ties,
        "companies": {"test": len(test_c), "val": len(val_c), "train": len(companies) - len(test_c) - len(val_c)},
        "pieces": {k: len(v) for k, v in splits.items()},
        "labels": {k: dict(collections.Counter(lbl for _, lbl in v)) for k, v in splits.items()},
    }
    return splits, stats


def write_staging_head(head_dir: Path, splits: dict, classes: list[str]) -> None:
    head_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat()
    with (head_dir / "dataset.jsonl").open("w", encoding="utf-8") as f:
        for split, items in splits.items():
            for text, label in items:
                f.write(json.dumps({"text": text, "label": label, "split": split, "created_at": stamp}, ensure_ascii=False) + "\n")
    (head_dir / "head_meta.json").write_text(
        json.dumps({"classes": classes, "task_type": TASK_CLASSIFICATION}, indent=2), encoding="utf-8"
    )


def seed_cache(head_dir: Path, texts: list[str]) -> int:
    """Carry the lab's embeddings into the staging cache.

    The lab cache is keyed by sha256(text) and holds unit vectors; the head
    manager keys by text. Scale does not matter -- forward_dim normalises
    after slicing -- and the vectors were checked equal (cosine 1.0) to what
    the engine produces with the classification prefix.
    """
    cache_path = head_dir / "nomic_embeddings_cache_768.pt"
    cache = torch.load(cache_path, map_location="cpu", weights_only=False) if cache_path.is_file() else {}
    if not LAB_CACHE.is_file():
        return 0
    lab = torch.load(LAB_CACHE, map_location="cpu", weights_only=False)
    added = 0
    for text in texts:
        if text in cache:
            continue
        vec = lab.get(hashlib.sha256(text.encode("utf-8")).hexdigest())
        if vec is not None:
            cache[text] = vec.float()
            added += 1
    if added:
        torch.save(cache, cache_path)
    return added


def live_training_texts() -> set[str]:
    """Texts the live head was fit on (its dataset's non-val rows)."""
    path = LIVE_DIR / "dataset.jsonl"
    if not path.is_file():
        return set()
    out = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("split") != "val":
                out.add(str(row.get("text") or "").strip())
    return out


def score(weights_path: Path, items: list[tuple[str, str]], cache: dict) -> dict:
    data = torch.load(weights_path, map_location="cpu", weights_only=False)
    classes = list(data["classes"])
    head = MatryoshkaLinearHead(master_dim=MASTER_EMBEDDING_DIM, num_classes=len(classes))
    with torch.no_grad():
        head.weight.copy_(data["weight"].float())
        head.bias.copy_(data["bias"].float())
    items = [(t, l) for t, l in items if t in cache and l in classes]
    x = torch.stack([cache[t].float() for t, _ in items])
    y = torch.tensor([classes.index(l) for _, l in items])
    out: dict = {"pieces": len(items)}
    for dim in (NOMIC_DIM, 384):
        with torch.no_grad():
            probs = torch.softmax(head.forward_dim(x, dim), dim=-1)
        pred = probs.argmax(-1)
        per = {}
        for i, c in enumerate(classes):
            tp = int(((pred == i) & (y == i)).sum())
            fp = int(((pred == i) & (y != i)).sum())
            fn = int(((pred != i) & (y == i)).sum())
            p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
            per[c] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}
        lengths = torch.tensor([len(t) for t, _ in items], dtype=torch.float)
        bp = classes.index(BOILERPLATE_LABEL)
        out[str(dim)] = {
            "accuracy": round(float((pred == y).float().mean()), 4),
            "macro_f1": round(sum(v["f1"] for v in per.values()) / len(per), 4),
            "per_class": per,
            f"drop@{NOMIC_THRESHOLD}": _drop_metrics(probs, pred, y, lengths, bp, NOMIC_THRESHOLD),
            # Operating curves: heads calibrate differently, so they are
            # compared at equal content loss, not at one shared threshold.
            "sweep": {
                label: {
                    f"{t:.2f}": _drop_metrics(probs, pred, y, lengths, classes.index(label), t)
                    for t in SWEEP_THRESHOLDS
                }
                for label in (BOILERPLATE_LABEL, "COMPANY_CONTEXT") if label in classes
            },
        }
    return out


SWEEP_THRESHOLDS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


def _drop_metrics(probs, pred, y, lengths, label: int, threshold: float) -> dict:
    """What dropping `label` above `threshold` costs: recall of that label,
    precision of the drop, and how much of every other label goes with it."""
    is_label = y == label
    dropped = (pred == label) & (probs[:, label] >= threshold)
    return {
        "recall": round(float((dropped & is_label).sum() / max(1, int(is_label.sum()))), 4),
        "drop_precision": round(float((dropped & is_label).sum() / max(1, int(dropped.sum()))), 4),
        "content_pieces_lost": round(float((dropped & ~is_label).sum() / max(1, int((~is_label).sum()))), 4),
        "content_chars_lost": round(float(lengths[dropped & ~is_label].sum() / max(1.0, float(lengths[~is_label].sum()))), 4),
    }


def promote(candidate_dir: Path, splits: dict) -> Path:
    """Back up the live head, then put the candidate in its place."""
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    backup = BACKUPS / f"posting_encoder-{stamp}"
    backup.mkdir(parents=True, exist_ok=True)
    for name in ("master_matryoshka_weights.pt", "matryoshka_meta.json", "dataset.jsonl"):
        if (LIVE_DIR / name).is_file():
            shutil.copy2(LIVE_DIR / name, backup / name)
    shutil.copy2(candidate_dir / "master_matryoshka_weights.pt", LIVE_WEIGHTS)
    # Keep the live meta's own keys (backbone, format) and refresh the rest.
    live_meta_path = LIVE_DIR / "matryoshka_meta.json"
    live_meta = json.loads(live_meta_path.read_text(encoding="utf-8")) if live_meta_path.is_file() else {}
    cand_meta = json.loads((candidate_dir / "head_meta.json").read_text(encoding="utf-8"))
    live_meta.update({
        "trained_samples": cand_meta.get("train_samples"),
        "val_samples": cand_meta.get("val_samples"),
        "best_epoch": cand_meta.get("best_epoch"),
        "metrics_by_dimension": cand_meta.get("metrics_by_dimension"),
        "trained_at": cand_meta.get("trained_at"),
        "source": "scripts/posting_head_retrain.py",
    })
    live_meta_path.write_text(json.dumps(live_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(candidate_dir / "dataset.jsonl", LIVE_DIR / "dataset.jsonl")
    return backup


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--promote", action="store_true", help="copy the trained candidate over the live head")
    ap.add_argument("--score-only", action="store_true", help="rescore the already-trained candidate, no training")
    ap.add_argument("--pieces", type=Path, default=PIECES,
                    help="labelled pieces (pieces_opus.jsonl from scripts/opus_relabel.py merge)")
    ap.add_argument("--candidate", default=CANDIDATE, help="staging head name, so runs can sit side by side")
    # The methods the earlier encoder runs used (scripts/posting_train.py);
    # --focal-gamma 0 --asym-penalty 1 --warmup-frac 0 --input-dropout 0 is
    # plain CE. Its --grad-clip 1 --weight-decay 0.01 measured no gain on the
    # Opus labels (posting_opus_full), so they default off.
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--asym-penalty", type=float, default=2.5,
                    help="loss multiplier for a duty or role fact predicted as a dropped class")
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--input-dropout", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.pieces.read_text(encoding="utf-8").splitlines() if line.strip()]
    # The relabeller's UNSURE pieces keep their old label; they train nothing.
    uncertain = sum(1 for r in rows if r.get("uncertain"))
    rows = [r for r in rows if not r.get("uncertain")]
    if uncertain:
        print(f"skipping {uncertain} pieces the relabeller marked UNSURE", flush=True)
    live_classes = list(torch.load(LIVE_WEIGHTS, map_location="cpu", weights_only=False)["classes"])
    splits, stats = build_splits(rows, args.seed, args.test_frac, args.val_frac)
    print(json.dumps(stats, indent=2), flush=True)

    manager = SemanticHeadManager(heads_dir=STAGING_HEADS)
    head_dir, _ = manager._resolve_head_path(args.candidate)
    if args.score_only:
        if not (head_dir / "master_matryoshka_weights.pt").is_file():
            sys.exit("no trained candidate to score; run without --score-only first")
    else:
        write_staging_head(head_dir, splits, live_classes)
        all_texts = [t for items in splits.values() for t, _ in items]
        print(f"seeded {seed_cache(head_dir, all_texts)} embeddings from the lab cache", flush=True)

        # The trainer embeds what is still missing, train and val only.
        result = manager.train_head(
            args.candidate, epochs=args.epochs, lr=args.lr, warm_start=False,
            focal_gamma=args.focal_gamma, asym_penalty=args.asym_penalty,
            # Both are dropped from the bullet prompt now, so both are where a
            # misread duty is lost.
            protect_labels=("SKILL_DUTY", "ROLE_FACTS"), drop_labels=(BOILERPLATE_LABEL, "COMPANY_CONTEXT"),
            warmup_frac=args.warmup_frac, input_dropout=args.input_dropout,
            grad_clip=args.grad_clip, weight_decay=args.weight_decay,
            # The saved epoch is the best one at the dim production runs at.
            select_dim=NOMIC_DIM,
        )
        if "error" in result:
            sys.exit(f"training failed: {result['error']}")
        print(f"trained: {result['train_samples']} train / {result['val_samples']} val in {result['training_time_seconds']}s", flush=True)

    # Test pieces are not in the trainer's split, so embed them here.
    from services.semantic.engine import get_semantic_engine

    cache = manager._update_embeddings_cache(head_dir, [t for t, _ in splits["test"]], get_semantic_engine())
    seen_by_live = live_training_texts()
    fair = [(t, l) for t, l in splits["test"] if t not in seen_by_live]
    report = {
        "stats": stats,
        "test_unseen_by_live": len(fair),
        "live": score(LIVE_WEIGHTS, fair, cache),
        "candidate": score(head_dir / "master_matryoshka_weights.pt", fair, cache),
        "candidate_all_test": score(head_dir / "master_matryoshka_weights.pt", splits["test"], cache),
    }
    report_path = REPORT if args.candidate == CANDIDATE else LAB / f"posting_head_retrain_report_{args.candidate}.json"
    report["pieces_file"] = str(args.pieces)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name in ("live", "candidate"):
        r = report[name][str(NOMIC_DIM)]
        print(f"{name:9s} @{NOMIC_DIM}: acc {r['accuracy']} macroF1 {r['macro_f1']} "
              f"| {json.dumps(r[f'drop@{NOMIC_THRESHOLD}'])}")
        print("          " + "  ".join(f"{c} F1 {v['f1']}" for c, v in r["per_class"].items()))
    print(f"report: {report_path}")

    if args.promote:
        backup = promote(head_dir, splits)
        print(f"promoted; previous live head backed up to {backup}")


if __name__ == "__main__":
    main()
