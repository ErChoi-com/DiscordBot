"""Export the ✅/❌ reactions as training examples for the reaction heads.

Reads data/feedback/reactions.db read-only and writes, under --out:

- labels.jsonl    {message_id, channel, label}: the posts labelled right now,
                  sorted. A reaction taken back drops its row on the next
                  export, so this file is always the current example set.
- vectors.jsonl   {message_id, channel, space, vec}: each labelled post's
                  vector, the one the semantic gate scored it by
                  (normalize(title + piece-filtered description), float32,
                  base64). Vectors never change, so rows are only added.
- channels.json   {channel: {query, query_vec, threshold}} plus the embedding
                  version: what a trainer needs to score the baseline, the
                  channel's own keyword query, on the same vectors.

No text, no user ids. Reactions from --exclude-user (default 1, the emulated
tester) never become examples. Encoding the channel queries loads nomic once.

    python scripts/export_reaction_examples.py [--out data/feedback/export]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from services import feedback_store  # noqa: E402

STATE = ROOT / ".bot_state.json"
#: The posting head that decides which description pieces the vector keeps:
#: retrain it and every stored vector is from another pipeline.
POSTING_HEAD = ROOT / "models" / "posting_encoder" / "master_matryoshka_weights.pt"
TEST_USER = 1


def embed_version(space: str) -> str:
    digest = hashlib.sha256(POSTING_HEAD.read_bytes()).hexdigest()[:12] if POSTING_HEAD.is_file() else "none"
    return f"{space}+posting:{digest}"


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8", newline="\n")


def export_examples(conn: sqlite3.Connection, out: Path, exclude_users: set[int]) -> tuple[list[dict], list[dict]]:
    """Write labels.jsonl and vectors.jsonl; returns their rows."""
    examples = feedback_store.examples(conn, exclude_users)
    labels = sorted(({"message_id": e.message_id, "channel": str(e.channel_id), "label": e.label} for e in examples),
                    key=lambda r: r["message_id"])
    wanted = {r["message_id"] for r in labels}
    old = out / "vectors.jsonl"
    vectors = {r["message_id"]: r for r in (json.loads(x) for x in old.read_text(encoding="utf-8").splitlines() if x)} \
        if old.is_file() else {}
    for message_id, channel_id, space, blob in conn.execute(
            "SELECT message_id, channel_id, space, vector FROM sent_posts"):
        if int(message_id) in wanted and int(message_id) not in vectors:
            vectors[int(message_id)] = {"message_id": int(message_id), "channel": str(channel_id), "space": str(space),
                                        "vec": base64.b64encode(bytes(blob)).decode("ascii")}
    vector_rows = [vectors[k] for k in sorted(vectors)]
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "labels.jsonl", labels)
    _write_jsonl(old, vector_rows)
    return labels, vector_rows


def export_channels(out: Path, channel_ids: set[str], space: str) -> None:
    """The keyword query each channel's gate scores against, encoded as the gate encodes it."""
    from config import load_config
    from services import job_service
    from state.store import RuntimeStore

    job_service.configure_job_service(load_config())
    store = RuntimeStore(STATE)
    store.load(persist_migration=False)
    model = job_service.load_semantic_plugin_model()
    if model is None:
        sys.exit("the semantic model did not load; channels.json not written")
    channels: dict[str, Any] = {}
    for channel in sorted(channel_ids):
        settings = store.get_job_settings(int(channel))
        query = job_service.semantic_query_text(str(settings.get("keywords") or ""))
        vec = model.encode(query, dim=job_service.SEMANTIC_WATCHER_DIM, task_type="search_query") if query else None
        board, _ats = job_service.channel_semantic_thresholds(settings)
        channels[channel] = {"query": query, "threshold": board,
                             "query_vec": None if vec is None else [round(float(x), 7) for x in vec]}
    doc = {"embed_version": embed_version(space), "channels": channels}
    (out / "channels.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "data" / "feedback" / "export"))
    ap.add_argument("--exclude-user", type=int, action="append", default=None,
                    help=f"user id whose reactions are left out (default {TEST_USER}, the emulated tester)")
    ap.add_argument("--no-channels", action="store_true", help="skip channels.json (no model load)")
    args = ap.parse_args()
    out = Path(args.out)
    exclude = set(args.exclude_user) if args.exclude_user else {TEST_USER}
    conn = sqlite3.connect(f"file:{feedback_store._DB_PATH}?mode=ro", uri=True)
    try:
        labels, vectors = export_examples(conn, out, exclude)
    finally:
        conn.close()
    per: dict[str, list[int]] = {}
    for r in labels:
        per.setdefault(r["channel"], [0, 0])[r["label"]] += 1
    for channel, (neg, pos) in sorted(per.items()):
        print(f"channel {channel}: {pos} positive, {neg} negative")
    print(f"{len(labels)} labelled, {len(vectors)} vectors -> {out}")
    if not args.no_channels and per:
        spaces = {v["space"] for v in vectors}
        export_channels(out, set(per), sorted(spaces)[0] if len(spaces) == 1 else "mixed")


if __name__ == "__main__":
    main()
