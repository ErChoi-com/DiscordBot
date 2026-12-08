"""The reaction-head pipeline: the export of ✅/❌ examples and the trainer's
promotion gates, on real SQLite and real scikit-learn with planted data."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from services import feedback_store

ROOT = Path(__file__).resolve().parent.parent


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


exporter = _script("export_reaction_examples")
trainer = _script("train_reaction_heads")
pytest.importorskip("sklearn")

DIM = 32
ME, TESTER = 42, 1
SPACE = "nomic-embed-text-v1.5@768"


@pytest.fixture(autouse=True)
def _quick(monkeypatch):
    """Fewer repeats: the gates are the same, the run takes seconds."""
    monkeypatch.setattr(trainer, "REPEATS", 2)
    monkeypatch.setattr(trainer, "SHUFFLES", 2)
    monkeypatch.setattr(trainer, "BOOTSTRAP", 300)


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.float32)


def _planted(n: int, signal: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Posts whose label lives on axis 1, a direction the keyword query (axis 0)
    does not see: a head can learn it, the baseline cannot."""
    rng = np.random.default_rng(seed)
    y = np.array([i % 2 for i in range(n)])
    X = rng.normal(0, 1, (n, DIM))
    X[:, 0] += 3.0
    X[:, 1] += signal * (2 * y - 1)
    q = np.zeros(DIM, dtype=np.float32)
    q[0] = 1.0
    return _unit(X), y, q


# --------------------------------------------------------------------------
# the trainer's gates
# --------------------------------------------------------------------------
def test_a_head_with_real_signal_is_promoted():
    X, y, q = _planted(80, signal=1.5)
    metrics, model = trainer.train_channel(X, y, q)
    assert metrics["status"] == "trained" and metrics["promoted"], metrics
    assert metrics["auc_head"] > metrics["auc_baseline"] + 0.2
    assert model is not None


def test_noise_labels_are_never_promoted():
    X, _, q = _planted(80, signal=0.0)
    y = np.random.default_rng(7).permutation([i % 2 for i in range(80)])
    metrics, _ = trainer.train_channel(X, y, q)
    assert metrics["status"] == "trained" and not metrics["promoted"]
    assert not metrics["checks"]["gain_lower_bound_above_0"]


def test_too_few_examples_are_not_trained():
    X, y, q = _planted(30, signal=1.5)
    metrics, model = trainer.train_channel(X, y, q)
    assert metrics["status"] == "insufficient" and not metrics["promoted"] and model is None


def test_cross_posted_copies_never_straddle_train_and_test():
    # 30 postings, each posted on four boards (near-identical vectors), labels
    # random per posting. Split by row, a copy in train would give its twin
    # away; split by group, there is nothing to learn.
    rng = np.random.default_rng(3)
    base = rng.normal(0, 1, (30, DIM))
    y_group = rng.permutation([i % 2 for i in range(30)])
    X = _unit(np.repeat(base, 4, axis=0) + rng.normal(0, 0.01, (120, DIM)))
    y = np.repeat(y_group, 4)
    groups = trainer.duplicate_groups(X)
    assert len(set(groups)) == 30
    assert abs(trainer.auc(trainer.out_of_fold(X, y, groups), y) - 0.5) < 0.2
    leaky = trainer.out_of_fold(X, y, np.arange(len(y)))       # every row its own group
    assert trainer.auc(leaky, y) > 0.8


def test_training_is_deterministic(tmp_path: Path):
    X, y, q = _planted(80, signal=1.0)
    first, _ = trainer.train_channel(X, y, q)
    second, _ = trainer.train_channel(X, y, q)
    assert first == second


# --------------------------------------------------------------------------
# the export
# --------------------------------------------------------------------------
def _post(message_id: int, channel_id: int = 7) -> None:
    vec = np.zeros(768, dtype=np.float32)
    vec[message_id % 768] = 1.0
    assert feedback_store.record_sent(feedback_store.SentPost(
        message_id, channel_id, f"https://x.test/{message_id}", f"job {message_id}", list(vec), SPACE))


def _export(out: Path) -> tuple[bytes, bytes]:
    conn = sqlite3.connect(f"file:{feedback_store._DB_PATH}?mode=ro", uri=True)
    try:
        exporter.export_examples(conn, out, {TESTER})
    finally:
        conn.close()
    return (out / "labels.jsonl").read_bytes(), (out / "vectors.jsonl").read_bytes()


def test_unreacting_takes_the_example_back_out_and_the_tester_never_counts(tmp_path: Path):
    for i in (1, 2, 3):
        _post(i)
    feedback_store.add_reaction(1, ME, feedback_store.LIKE)
    feedback_store.add_reaction(2, ME, feedback_store.DISLIKE)
    feedback_store.add_reaction(3, TESTER, feedback_store.LIKE)    # the emulated tester only
    before, _ = _export(tmp_path)
    assert [json.loads(x)["message_id"] for x in before.decode().splitlines()] == [1, 2]

    feedback_store.add_reaction(3, ME, feedback_store.DISLIKE)     # a new example...
    added, _ = _export(tmp_path)
    assert [json.loads(x)["label"] for x in added.decode().splitlines()] == [1, 0, 0]
    feedback_store.remove_reaction(3, ME, feedback_store.DISLIKE)  # ...taken back
    after, vectors = _export(tmp_path)
    assert after == before
    rows = [json.loads(x) for x in vectors.decode().splitlines()]
    assert [r["message_id"] for r in rows] == [1, 2, 3]            # vectors only accrue


def test_the_trainer_reads_the_export_and_scores_the_same_vectors(tmp_path: Path):
    for i in (1, 2):
        _post(i)
        feedback_store.add_reaction(i, ME, feedback_store.LIKE if i == 1 else feedback_store.DISLIKE)
    _export(tmp_path)
    (tmp_path / "channels.json").write_text(json.dumps({"embed_version": SPACE + "+posting:x", "channels": {
        "7": {"query": "fpga", "query_vec": [0.0] * 768, "threshold": 0.6}}}), encoding="utf-8")

    labels, vectors, _ = trainer.load(tmp_path)
    X, y, ids = trainer.channel_data("7", labels, vectors, SPACE + "+posting:x")
    assert list(ids) == [1, 2] and list(y) == [1, 0] and X[0, 1] == 1.0
    metrics = trainer.run_channel(tmp_path, "7", tmp_path / "out")
    assert metrics["status"] == "insufficient" and (tmp_path / "out" / "7" / "metrics.json").is_file()
    assert trainer.channels_with_labels(tmp_path) == ["7"]
