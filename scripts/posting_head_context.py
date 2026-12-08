"""Does the posting head gain from context or a deeper head? Measured, not assumed.

The live head classifies each posting piece from its own embedding alone, so
"Our team" under "About Us" and under "What you'll do" look the same to it,
and a heading's class (it takes the class of what it introduces) is invisible.
Production already embeds every piece of a posting before classifying, so the
neighbours' embeddings and the posting mean cost nothing extra at inference.

Variants, each trained with the posting head's loss (focal 2, asym 2.5 on a
duty or role fact predicted as a dropped class, balanced class weights,
warmup + cosine, input dropout) and scored on the same employer-held-out test:

    piece      e_i                                  (what production does)
    ctx        [e_i, e_prev, e_next, posting mean]
    x linear / mlp heads, several seeds each

Rows are scored per posting piece, so a text's label can depend on where it
sits; each row is weighted 1/(copies of its text in that split) so stock EEO
lines repeated across hundreds of postings count once, as they do in
posting_head_retrain.py. The split reuses that script's company shuffle
(seed 7), so the test employers are the same ones.

The number that matters is drop recall at a fixed content budget: how much
BOILERPLATE / COMPANY_CONTEXT goes when at most 0.13%, 0.5% or 1% of the real
content characters may go with it.

--save trains the shipping version instead: a --seeds ensemble of ctx+mlp,
thresholds calibrated on the validation split for the averaged probabilities
(the lowest that loses at most --budget of content characters there), scored
once on test at those thresholds, written to heads/posting_ctx/. Copying it
into models/posting_encoder/ is what turns it on in the bot.

Usage:
    .venv/Scripts/python.exe scripts/posting_head_context.py [--seeds 3] [--prescrub] [--save]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from services.resumes.posting_context import (  # noqa: E402
    ARTIFACT_NAME,
    CLASSES,
    DIM,
    context_features,
    make_mlp,
    save_context_head,
)

LAB = ROOT / ".resume_lab" / "boilerplate"
PIECES = LAB / "pieces_opus.jsonl"
LAB_CACHE = LAB / "nomic_embeddings_cache_768.pt"
STAGED_CACHE = LAB / "heads" / "posting_opus" / "nomic_embeddings_cache_768.pt"
STAGED_WEIGHTS = LAB / "heads" / "posting_opus" / "master_matryoshka_weights.pt"
REPORT = LAB / "posting_head_context_report.json"
LIVE_WEIGHTS = ROOT / "models" / "posting_encoder" / "master_matryoshka_weights.pt"
SAVE_DIR = LAB / "heads" / "posting_ctx"
PROTECT = ("SKILL_DUTY", "ROLE_FACTS")
DROP = ("BOILERPLATE", "COMPANY_CONTEXT")
BUDGETS = (0.0013, 0.005, 0.01)


def _company(row: dict) -> str:
    return str(row.get("company") or "").strip().lower() or "unknown"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r.get("label") in CLASSES and len(str(r.get("text") or "").strip()) >= 2]
    for n, r in enumerate(rows):
        r["text"] = str(r["text"]).strip()
        # Hard negatives carry no position: each stands alone, no neighbours.
        if r.get("idx") is None:
            r["pid"], r["idx"] = f"solo:{n}", 0
    rows.sort(key=lambda r: (r["pid"], int(r["idx"])))
    return rows


def embeddings(texts: set[str]) -> dict[str, torch.Tensor]:
    """Unit vectors by text: the lab cache, the staged head's cache, then the engine."""
    lab = torch.load(LAB_CACHE, map_location="cpu", weights_only=False) if LAB_CACHE.is_file() else {}
    staged = torch.load(STAGED_CACHE, map_location="cpu", weights_only=False) if STAGED_CACHE.is_file() else {}
    out, missing = {}, []
    for t in texts:
        vec = lab.get(_sha(t))
        if vec is None:
            vec = staged.get(t)
        if vec is None:
            missing.append(t)
        else:
            out[t] = vec.float()
    if missing:
        from services.semantic.engine import get_semantic_engine
        from services.semantic.prompts import TASK_CLASSIFICATION

        print(f"embedding {len(missing)} texts not in either cache", flush=True)
        engine = get_semantic_engine()
        dtype = next(iter(lab.values())).dtype if lab else torch.float32
        for i in range(0, len(missing), 256):
            chunk = missing[i:i + 256]
            vecs = engine.encode(chunk, dim=DIM, task_type=TASK_CLASSIFICATION, normalize=True)
            for t, v in zip(chunk, vecs):
                out[t] = torch.as_tensor(v).float()
                lab[_sha(t)] = out[t].to(dtype)
        torch.save(lab, LAB_CACHE)
    return {t: nn.functional.normalize(v, dim=0) for t, v in out.items()}


def finetuned_embeddings(texts: set[str], state_path: Path, device: str) -> dict[str, torch.Tensor]:
    """Unit vectors from a posting_encoder_finetune.py checkpoint (encoder + head state).

    The engine's recipe on the tuned weights: classification prefix, raw
    sentence embedding sliced to 768, unit length.
    """
    from sentence_transformers import SentenceTransformer

    from services.semantic.engine import task_prefix
    from services.semantic.prompts import HF_MODEL_ID, HF_MODEL_REVISION, TASK_CLASSIFICATION

    st = SentenceTransformer(HF_MODEL_ID, revision=HF_MODEL_REVISION, trust_remote_code=True, device=device)
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    st.load_state_dict({k[len("st."):]: v for k, v in state.items() if k.startswith("st.")})
    st.max_seq_length = 256
    order = sorted(texts)
    prefix = task_prefix(TASK_CLASSIFICATION)
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        vecs = st.encode([prefix + t for t in order], batch_size=128, convert_to_tensor=True,
                         normalize_embeddings=False, show_progress_bar=False)
    vecs = nn.functional.normalize(vecs.float()[:, :DIM], dim=-1).cpu()
    return dict(zip(order, vecs))


def split_rows(rows: list[dict], seed: int, test_frac: float, val_frac: float,
               companies: list[str] | None = None) -> dict[str, list[int]]:
    """posting_head_retrain.build_splits' companies, assigned per row.

    A row is test (or val) only if its text never appears under a company
    outside that split; anything shared goes to train, as there.

    `companies` must be the list from the UNscrubbed rows: --prescrub empties
    one employer, and shuffling 936 names instead of 937 moved a third of the
    test texts into what the staged head and the fine-tuned encoder trained on.
    """
    companies = sorted(companies if companies is not None else {_company(r) for r in rows})
    random.Random(seed).shuffle(companies)
    n_test = max(1, int(len(companies) * test_frac))
    n_val = max(1, int(len(companies) * val_frac))
    test_c, val_c = set(companies[:n_test]), set(companies[n_test:n_test + n_val])
    seen_in: dict[str, set[str]] = collections.defaultdict(set)
    for r in rows:
        seen_in[r["text"]].add(_company(r))
    out: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for i, r in enumerate(rows):
        where = seen_in[r["text"]]
        out["test" if where <= test_c else "val" if where <= val_c else "train"].append(i)
    return out


def features(rows: list[dict], emb: dict[str, torch.Tensor], kind: str) -> torch.Tensor:
    e = torch.stack([emb[r["text"]] for r in rows])
    if kind == "piece":
        return e
    # The production builder, one posting at a time (rows are sorted by pid, idx).
    out = torch.zeros(len(rows), 4 * DIM)
    by_pid: dict[str, list[int]] = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_pid[r["pid"]].append(i)
    for idxs in by_pid.values():
        out[idxs] = context_features(e[idxs])
    return out


def make_head(kind: str, in_dim: int) -> nn.Module:
    if kind == "linear":
        return nn.Linear(in_dim, len(CLASSES))
    return make_mlp(in_dim)


def text_weights(rows: list[dict], idxs: list[int]) -> torch.Tensor:
    counts = collections.Counter(rows[i]["text"] for i in idxs)
    return torch.tensor([1.0 / counts[rows[i]["text"]] for i in idxs])


def macro_f1(pred: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> float:
    f1s = []
    for c in range(len(CLASSES)):
        tp = float(w[(pred == c) & (y == c)].sum())
        fp = float(w[(pred == c) & (y != c)].sum())
        fn = float(w[(pred != c) & (y == c)].sum())
        p, r = tp / max(1e-9, tp + fp), tp / max(1e-9, tp + fn)
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return sum(f1s) / len(f1s)


def train(x, y, w, vx, vy, vw, head_kind: str, seed: int, device: str, epochs: int = 20) -> nn.Module:
    torch.manual_seed(seed)
    model = make_head(head_kind, x.shape[1]).to(device)
    # Balanced weights from the text-weighted class mass, as the trainer does.
    mass = torch.stack([w[y == c].sum() for c in range(len(CLASSES))])
    class_w = (mass.sum() / (len(CLASSES) * mass.clamp(min=1e-6))).to(device)
    protect = torch.tensor([CLASSES.index(c) for c in PROTECT], device=device)
    drop = torch.tensor([CLASSES.index(c) for c in DROP], device=device)
    lr = 2e-3 if head_kind == "linear" else 1e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    batch = 64
    steps = epochs * math.ceil(len(y) / batch)
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    )
    x, y, w = x.to(device), y.to(device), w.to(device)
    vx = vx.to(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_f1 = None, -1.0
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(y), generator=g).to(device)
        for i in range(0, len(y), batch):
            b = order[i:i + batch]
            bx = nn.functional.dropout(x[b], p=0.1, training=True)
            logits = model(bx)
            ce = nn.functional.cross_entropy(logits, y[b], weight=class_w, reduction="none")
            pt = torch.softmax(logits, -1).gather(1, y[b].unsqueeze(1)).squeeze(1)
            ce = (1 - pt.clamp(1e-6, 1)) ** 2.0 * ce
            bad = torch.isin(y[b], protect) & torch.isin(logits.argmax(-1), drop)
            ce = torch.where(bad, ce * 2.5, ce)
            loss = (ce * w[b]).sum() / w[b].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            f1 = macro_f1(model(vx).argmax(-1).cpu(), vy, vw)
        if f1 > best_f1:
            best_f1, best = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    return model.eval()


def evaluate(probs: torch.Tensor, y: torch.Tensor, w: torch.Tensor, lengths: torch.Tensor) -> dict:
    pred = probs.argmax(-1)
    out = {
        "accuracy": round(float(w[pred == y].sum() / w.sum()), 4),
        "macro_f1": round(macro_f1(pred, y, w), 4),
    }
    chars = lengths * w
    for label in DROP:
        c = CLASSES.index(label)
        is_c = y == c
        curve = []
        for t in [i / 100 for i in range(30, 100)]:
            dropped = (pred == c) & (probs[:, c] >= t)
            recall = float(w[dropped & is_c].sum() / w[is_c].sum())
            lost = float(chars[dropped & ~is_c].sum() / chars[~is_c].sum())
            curve.append((t, recall, lost))
        out[label] = {
            f"recall@{b:.2%}": round(max((r for _, r, lost in curve if lost <= b), default=0.0), 4)
            for b in BUDGETS
        }
        out[label]["at_live_threshold"] = next(
            {"recall": round(r, 4), "chars_lost": round(lost, 4)}
            for t, r, lost in curve if abs(t - (0.60 if label == "BOILERPLATE" else 0.75)) < 1e-9
        )
    return out


def prescrub(rows: list[dict]) -> list[dict]:
    """Drop the pieces production never shows the head.

    structured.py runs a contact regex and _scrub_boilerplate_families over the
    description before retain_resume_relevant_text, so in production the
    neighbours and the posting mean come from text with those sentences gone.
    The labelled pieces were split from the raw text; a piece the scrub empties
    is removed here. A piece it only trims keeps its text (its embedding is
    the one cached), a small approximation.
    """
    import re

    from services.resumes.structured import _scrub_boilerplate_families

    contact = re.compile(r"\b[A-Z]\d[A-Z] ?\d[A-Z]\d\b|\S+@\S+\.\w+")
    return [r for r in rows if len(_scrub_boilerplate_families(contact.sub(" ", r["text"]).strip()).strip()) >= 2]


def linear_probs(weights: Path, x: torch.Tensor) -> torch.Tensor:
    data = torch.load(weights, map_location="cpu", weights_only=False)
    order = [list(data["classes"]).index(c) for c in CLASSES]
    with torch.no_grad():
        logits = x @ data["weight"].float()[:, :DIM].T + data["bias"].float()
    return torch.softmax(logits, -1)[:, order]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pieces", type=Path, default=PIECES)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--variants", default="piece+linear,piece+mlp,ctx+linear,ctx+mlp")
    ap.add_argument("--prescrub", action="store_true", help="drop pieces production's regex scrub removes first")
    ap.add_argument("--report", type=Path, default=REPORT)
    ap.add_argument("--encoder", type=Path, help="embed with this fine-tuned checkpoint instead of frozen nomic")
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda when available)")
    ap.add_argument("--save", action="store_true", help="train and write the ctx+mlp ensemble artifact")
    ap.add_argument("--save-dir", type=Path, default=SAVE_DIR, help="destination directory for saved ensemble")
    ap.add_argument("--budget", type=float, default=0.005, help="--save: val content-char loss allowed per drop class")
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    rows = [r for r in load_rows(args.pieces) if not r.get("uncertain")]
    before = len(rows)
    companies = sorted({_company(r) for r in rows})
    if args.prescrub:
        rows = prescrub(rows)
    by_pid = collections.Counter(r["pid"] for r in rows if not r["pid"].startswith("solo:"))
    top = collections.defaultdict(int)
    for r in rows:
        top[r["pid"]] = max(top[r["pid"]], int(r["idx"]) + 1)
    gappy = sum(1 for pid, n in by_pid.items() if top[pid] != n)
    if args.encoder:
        emb = finetuned_embeddings({r["text"] for r in rows}, args.encoder, device)
    else:
        emb = embeddings({r["text"] for r in rows})
    splits = split_rows(rows, seed=7, test_frac=0.2, val_frac=0.1, companies=companies)
    y_all = torch.tensor([CLASSES.index(r["label"]) for r in rows])
    lengths = torch.tensor([float(len(r["text"])) for r in rows])
    print(json.dumps({
        "device": device, "rows": len(rows), "prescrub_removed": before - len(rows),
        "postings_with_idx_gaps": f"{gappy}/{len(by_pid)}",
        "split_rows": {k: len(v) for k, v in splits.items()},
        "split_texts": {k: len({rows[i]["text"] for i in v}) for k, v in splits.items()},
    }), flush=True)

    tr, va, te = (torch.tensor(splits[k]) for k in ("train", "val", "test"))
    w_tr, w_va = (text_weights(rows, splits[k]) for k in ("train", "val"))
    # Test subsets: headings take the next piece's class, which the context
    # features can read off e_next; hard negatives have a solo fingerprint.
    te_rows = [rows[i] for i in splits["test"]]
    subsets = {
        "all": [True] * len(te_rows),
        "no_heading": [r.get("opus_tag") != "HEADING" for r in te_rows],
        "no_solo": [not r["pid"].startswith("solo:") for r in te_rows],
    }

    def scored(probs: torch.Tensor) -> dict:
        out = {}
        for name, keep in subsets.items():
            idx = [i for i, k in enumerate(keep) if k]
            sub = [splits["test"][i] for i in idx]
            out[name] = evaluate(probs[idx], y_all[sub], text_weights(rows, sub), lengths[sub])
        return out

    report: dict = {"args": {k: str(v) for k, v in vars(args).items()},
                    "subset_rows": {k: sum(v) for k, v in subsets.items()}, "results": {}}
    x_piece = features(rows, emb, "piece")
    for name, weights in (("live head", LIVE_WEIGHTS), ("posting_opus (staged)", STAGED_WEIGHTS)):
        report["results"][name] = scored(linear_probs(weights, x_piece[te]))
        print(name, json.dumps(report["results"][name]["all"]), flush=True)

    if args.save:
        x = features(rows, emb, "ctx")
        return save_ensemble(args, rows, x, y_all, lengths, splits, w_tr, w_va, report, scored, device)

    feats = {"piece": x_piece, "ctx": features(rows, emb, "ctx")}
    for variant in args.variants.split(","):
        feat, head = variant.split("+")
        x = feats[feat]
        runs = []
        for seed in range(args.seeds):
            model = train(x[tr], y_all[tr], w_tr, x[va], y_all[va], w_va, head, seed, device, args.epochs)
            with torch.no_grad():
                runs.append(scored(torch.softmax(model(x[te].to(device)), -1).cpu()))
        report["results"][variant] = {"seeds": runs, "mean": _mean(runs)}
        print(variant, json.dumps(report["results"][variant]["mean"]["all"]), flush=True)

    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {args.report}")
    return 0


def calibrate(probs: torch.Tensor, y: torch.Tensor, w: torch.Tensor, lengths: torch.Tensor,
              label: str, budget: float) -> dict:
    """The lowest threshold (argmax == label and p >= t) losing at most `budget` of content chars."""
    c = CLASSES.index(label)
    is_c = y == c
    chars = lengths * w
    for t in [i / 100 for i in range(50, 100)]:
        dropped = (probs.argmax(-1) == c) & (probs[:, c] >= t)
        lost = float(chars[dropped & ~is_c].sum() / chars[~is_c].sum())
        if lost <= budget:
            recall = float(w[dropped & is_c].sum() / w[is_c].sum())
            return {"threshold": t, "recall": round(recall, 4), "chars_lost": round(lost, 4)}
    return {"threshold": 0.99, "recall": 0.0, "chars_lost": 0.0}


def save_ensemble(args, rows, x, y_all, lengths, splits, w_tr, w_va, report, scored, device) -> int:
    tr, va, te = (torch.tensor(splits[k]) for k in ("train", "val", "test"))
    states, val_probs, test_probs = [], [], []
    for seed in range(args.seeds):
        model = train(x[tr], y_all[tr], w_tr, x[va], y_all[va], w_va, "mlp", seed, device, args.epochs)
        states.append(model.state_dict())
        with torch.no_grad():
            val_probs.append(torch.softmax(model(x[va].to(device)), -1).cpu())
            test_probs.append(torch.softmax(model(x[te].to(device)), -1).cpu())
    val_p, test_p = torch.stack(val_probs).mean(0), torch.stack(test_probs).mean(0)
    w_te = text_weights(rows, splits["test"])
    calib = {label: calibrate(val_p, y_all[va], w_va, lengths[va], label, args.budget) for label in DROP}
    thresholds = {label: calib[label]["threshold"] for label in DROP}
    at_test = {}
    for label in DROP:
        c = CLASSES.index(label)
        dropped = (test_p.argmax(-1) == c) & (test_p[:, c] >= thresholds[label])
        is_c = y_all[te] == c
        chars = lengths[te] * w_te
        at_test[label] = {
            "threshold": thresholds[label],
            "recall": round(float(w_te[dropped & is_c].sum() / w_te[is_c].sum()), 4),
            "chars_lost": round(float(chars[dropped & ~is_c].sum() / chars[~is_c].sum()), 4),
        }
    metrics = {"val_calibration": calib, "test_at_thresholds": at_test, "test": scored(test_p),
               "budget": args.budget, "seeds": args.seeds, "prescrub": bool(args.prescrub),
               "pieces": str(args.pieces)}
    report["results"]["ctx+mlp ensemble"] = metrics
    save_dir = args.save_dir or SAVE_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / ARTIFACT_NAME
    save_context_head(path, states, thresholds, {k: v for k, v in metrics.items() if k != "test"})
    print(json.dumps({"val": calib, "test": at_test}), flush=True)
    print("ensemble", json.dumps(metrics["test"]["all"]), flush=True)
    args.report.with_name("posting_ctx_ensemble_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"artifact: {path}")
    return 0


def _mean(runs: list[dict]) -> dict:
    """Average every numeric leaf across seeds."""
    def walk(items):
        if isinstance(items[0], dict):
            return {k: walk([it[k] for it in items]) for k in items[0]}
        return round(sum(items) / len(items), 4)
    return walk(runs)


if __name__ == "__main__":
    raise SystemExit(main())
