"""Train one reaction head per channel from the exported ✅/❌ examples.

A head is L2 logistic regression on the vector the semantic gate scored each
post by. It is trained, then judged against the baseline, the cosine to the
channel's own keyword query, on the same held-out folds. It is promoted only
when it beats that baseline everywhere it is checked:

- enough data: MIN_PER_CLASS of each label, MIN_TOTAL in all;
- no leakage: near-duplicate posts (one job cross-posted on several boards,
  a repost) share a group, and a group is never split across train and test
  (StratifiedGroupKFold, FOLDS folds x REPEATS seeds; C chosen inside each
  training fold only);
- a real gain: paired bootstrap 95% lower bound of (head AUC - baseline AUC)
  above 0, and the mean gain at least MIN_GAIN;
- holds over time: trained on the oldest 80%, it does not lose to the
  baseline on the newest 20%;
- learns signal, not noise: with the labels shuffled its AUC stays near 0.5
  (a leak would keep it high).

Every run is deterministic for a given data set (metrics carry its hash).

    python scripts/train_reaction_heads.py --data DIR --list        # channels, as JSON
    python scripts/train_reaction_heads.py --data DIR --channel ID --out OUT
    python scripts/train_reaction_heads.py --report OUT             # report.md from every metrics.json
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

MIN_PER_CLASS = 20
MIN_TOTAL = 40
FOLDS = 5
REPEATS = 5
C_GRID = (0.01, 0.1, 1.0, 10.0)
DUPLICATE_COSINE = 0.95
MIN_GAIN = 0.02
BOOTSTRAP = 2000
SHUFFLES = 5
SHUFFLE_TOLERANCE = 0.08
SEED = 0


def load(data: Path) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], dict[str, Any]]:
    labels = [json.loads(x) for x in (data / "labels.jsonl").read_text(encoding="utf-8").splitlines() if x]
    vectors = {int(r["message_id"]): r for r in
               (json.loads(x) for x in (data / "vectors.jsonl").read_text(encoding="utf-8").splitlines() if x)}
    channels_path = data / "channels.json"
    channels = json.loads(channels_path.read_text(encoding="utf-8")) if channels_path.is_file() else {}
    return labels, vectors, channels


def channel_data(channel: str, labels: list[dict], vectors: dict[int, dict], embed_version: str
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(X, y, message ids) for one channel: vectors in the current embedding
    space only, oldest post first (Discord ids grow with time)."""
    space = embed_version.split("+", 1)[0]
    rows = sorted((r for r in labels if r["channel"] == channel and int(r["message_id"]) in vectors
                   and vectors[int(r["message_id"])]["space"] == space), key=lambda r: int(r["message_id"]))
    if not rows:
        return np.zeros((0, 0), dtype=np.float32), np.zeros(0, dtype=int), np.zeros(0, dtype=np.int64)
    X = np.stack([np.frombuffer(base64.b64decode(vectors[int(r["message_id"])]["vec"]), dtype=np.float32)
                  for r in rows])
    return X, np.array([int(r["label"]) for r in rows]), np.array([int(r["message_id"]) for r in rows])


def duplicate_groups(X: np.ndarray, threshold: float = DUPLICATE_COSINE) -> np.ndarray:
    """A group id per row: rows whose vectors are this close (transitively) are one posting."""
    n = len(X)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    sims = X @ X.T
    for i in range(n):
        for j in range(i + 1, n):
            if sims[i, j] >= threshold:
                parent[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    order = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([order[r] for r in roots])


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    pos, neg = scores[y == 1], scores[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def _fit(X: np.ndarray, y: np.ndarray, C: float) -> Any:
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X, y)


def _choose_c(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> float:
    """C by inner group-aware CV on the training part alone."""
    from sklearn.model_selection import StratifiedGroupKFold

    splits = min(3, int(np.bincount(y).min()), len(set(groups)))
    if splits < 2:
        return 1.0
    best, best_auc = 1.0, -1.0
    for C in C_GRID:
        scores = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(splits, shuffle=True, random_state=seed).split(X, y, groups):
            if len(set(y[tr])) < 2:
                continue
            scores[te] = _fit(X[tr], y[tr], C).decision_function(X[te])
        a = auc(scores, y)
        if a > best_auc + 1e-9:
            best, best_auc = C, a
    return best


def out_of_fold(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Held-out head scores, averaged over REPEATS group-aware splits (as ranks,
    so splits with different scales average fairly)."""
    from scipy.stats import rankdata
    from sklearn.model_selection import StratifiedGroupKFold

    total = np.zeros(len(y))
    for repeat in range(REPEATS):
        scores = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED + repeat).split(X, y, groups):
            C = _choose_c(X[tr], y[tr], groups[tr], SEED + repeat)
            scores[te] = _fit(X[tr], y[tr], C).decision_function(X[te])
        total += rankdata(scores) / len(y)
    return total / REPEATS


def bootstrap_gain(head: np.ndarray, base: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """(mean, 95% lower bound) of head AUC - baseline AUC, resampling whole groups."""
    rng = np.random.default_rng(SEED)
    ids = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in ids}
    gains = []
    for _ in range(BOOTSTRAP):
        pick = np.concatenate([members[g] for g in rng.choice(ids, len(ids))])
        a, b = auc(head[pick], y[pick]), auc(base[pick], y[pick])
        if a == a and b == b:
            gains.append(a - b)
    gains_arr = np.asarray(gains)
    return float(gains_arr.mean()), float(np.quantile(gains_arr, 0.025))


def temporal_gain(X: np.ndarray, y: np.ndarray, base: np.ndarray, groups: np.ndarray) -> float | None:
    """Head AUC - baseline AUC on the newest 20%, trained on the oldest 80%.
    None when the newest part lacks one of the labels."""
    cut = int(len(y) * 0.8)
    tr, te = np.arange(cut), np.arange(cut, len(y))
    if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
        return None
    C = _choose_c(X[tr], y[tr], groups[tr], SEED)
    head = _fit(X[tr], y[tr], C).decision_function(X[te])
    return auc(head, y[te]) - auc(base[te], y[te])


def shuffled_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Mean held-out AUC over SHUFFLES label permutations: near 0.5 unless something leaks."""
    rng = np.random.default_rng(SEED + 1)
    values = []
    for _ in range(SHUFFLES):
        y_shuffled = rng.permutation(y)
        values.append(auc(out_of_fold(X, y_shuffled, groups), y_shuffled))
    return float(np.mean(values))


def train_channel(X: np.ndarray, y: np.ndarray, query_vec: np.ndarray | None) -> tuple[dict[str, Any], Any]:
    """Metrics for one channel, and the head fitted on all its data (None unless trained)."""
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    metrics: dict[str, Any] = {"n": int(len(y)), "positive": pos, "negative": neg}
    if pos < MIN_PER_CLASS or neg < MIN_PER_CLASS or len(y) < MIN_TOTAL:
        metrics.update(status="insufficient", promoted=False,
                       reason=f"needs {MIN_PER_CLASS} of each label and {MIN_TOTAL} in all")
        return metrics, None
    if query_vec is None:
        metrics.update(status="no-baseline", promoted=False, reason="the channel has no keyword query")
        return metrics, None
    groups = duplicate_groups(X)
    base = X @ query_vec
    head = out_of_fold(X, y, groups)
    mean_gain, low_gain = bootstrap_gain(head, base, y, groups)
    later = temporal_gain(X, y, base, groups)
    noise = shuffled_auc(X, y, groups)
    checks = {
        "gain_lower_bound_above_0": low_gain > 0,
        f"mean_gain_at_least_{MIN_GAIN}": mean_gain >= MIN_GAIN,
        "newest_20pct_not_worse": later is None or later >= 0,
        "shuffled_labels_near_chance": abs(noise - 0.5) <= SHUFFLE_TOLERANCE,
    }
    C = _choose_c(X, y, groups, SEED)
    model = _fit(X, y, C)
    metrics.update(status="trained", promoted=all(checks.values()), groups=int(len(set(groups))),
                   auc_head=round(auc(head, y), 4), auc_baseline=round(auc(base, y), 4),
                   gain_mean=round(mean_gain, 4), gain_lower_95=round(low_gain, 4),
                   gain_newest_20pct=None if later is None else round(later, 4),
                   auc_shuffled=round(noise, 4), C=C, checks=checks)
    if not checks["shuffled_labels_near_chance"]:
        metrics["reason"] = "held-out AUC stays high with shuffled labels: something leaks; not promoted"
    return metrics, model


def data_hash(X: np.ndarray, y: np.ndarray, embed_version: str) -> str:
    h = hashlib.sha256(embed_version.encode())
    h.update(np.ascontiguousarray(X, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def run_channel(data: Path, channel: str, out: Path) -> dict[str, Any]:
    labels, vectors, channels = load(data)
    embed_version = str(channels.get("embed_version") or "")
    info = (channels.get("channels") or {}).get(channel) or {}
    X, y, _ids = channel_data(channel, labels, vectors, embed_version)
    q = info.get("query_vec")
    query_vec = None if q is None else np.asarray(q, dtype=np.float32)
    metrics, model = train_channel(X, y, query_vec)
    metrics.update(channel=channel, query=info.get("query"), embed_version=embed_version,
                   data_hash=data_hash(X, y, embed_version))
    target = out / channel
    target.mkdir(parents=True, exist_ok=True)
    if model is not None:
        np.savez(target / "head.npz", coef=model.coef_[0].astype(np.float32),
                 intercept=np.float32(model.intercept_[0]), embed_version=embed_version,
                 data_hash=metrics["data_hash"])
    (target / "metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return metrics


def channels_with_labels(data: Path) -> list[str]:
    labels, _vectors, _channels = load(data)
    return sorted({str(r["channel"]) for r in labels})


def report(out: Path) -> str:
    lines = ["# Reaction heads", "", "| channel | +/- | status | head AUC | keyword AUC | gain (95% low) | promoted |",
             "|---|---|---|---|---|---|---|"]
    for path in sorted(out.glob("*/metrics.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        gain = f"{m['gain_mean']:+.3f} ({m['gain_lower_95']:+.3f})" if "gain_mean" in m else "-"
        lines.append(f"| {m['channel']} | {m['positive']}/{m['negative']} | {m['status']} | "
                     f"{m.get('auc_head', '-')} | {m.get('auc_baseline', '-')} | {gain} | "
                     f"{'yes' if m['promoted'] else 'no'} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", help="the export directory (labels.jsonl, vectors.jsonl, channels.json)")
    ap.add_argument("--list", action="store_true", help="print the channels with labels, as JSON")
    ap.add_argument("--channel")
    ap.add_argument("--out", default="reaction_heads")
    ap.add_argument("--report", help="write report.md for every metrics.json under this directory")
    args = ap.parse_args()
    if args.report:
        text = report(Path(args.report))
        (Path(args.report) / "report.md").write_text(text, encoding="utf-8")
        print(text)
    elif args.list:
        print(json.dumps(channels_with_labels(Path(args.data))))
    elif args.channel:
        m = run_channel(Path(args.data), args.channel, Path(args.out))
        print(json.dumps(m, sort_keys=True))
    else:
        sys.exit("give --list, --channel or --report")


if __name__ == "__main__":
    main()
