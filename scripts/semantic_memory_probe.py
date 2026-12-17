"""Peak memory of one nomic encode over real archive postings, at a given cap.

The watcher embeds title + description for up to a few thousand postings per
channel. With no sequence cap, nomic runs at its 8,192-token default and a
batch of the longest postings needs gigabytes of activations, which the
allocator then keeps committed for the rest of the run. Run one setting per
process (the allocator never gives memory back, so a second run in the same
process would read the first one's peak):

    python scripts/semantic_memory_probe.py --max-seq 8192 --batch 64
    python scripts/semantic_memory_probe.py --max-seq 512 --batch 64

It also prints how far the capped vectors move from uncapped ones on the same
postings (cosine), so a cap is judged on both memory and drift.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from services import platform_support  # noqa: E402

DB = ROOT / "data" / "jba" / "jobs" / "jobs.db"


def _longest_postings(n: int) -> list[str]:
    """The n longest title + description texts in the archive, read-only."""
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT json_extract(data, '$.title'), json_extract(data, '$.description') FROM jobs "
            "WHERE json_extract(data, '$.description') IS NOT NULL "
            "ORDER BY length(json_extract(data, '$.description')) DESC LIMIT ?",
            (n,),
        ).fetchall()
    finally:
        con.close()
    return [f"{title or ''}\n{desc}" for title, desc in rows]


class _PeakSampler:
    """Highest committed and resident MB seen, sampled every 50 ms on a thread."""

    def __init__(self) -> None:
        self.private_mb = 0.0
        self.rss_mb = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def read(self) -> None:
        rss, private = platform_support.process_memory()
        self.rss_mb = max(self.rss_mb, (rss or 0) / 2**20)
        self.private_mb = max(self.private_mb, (private or 0) / 2**20)

    def _run(self) -> None:
        while not self._stop.wait(0.05):
            self.read()

    def __enter__(self) -> _PeakSampler:
        self.read()
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)  # the sampler wakes every 50 ms
        self.read()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-seq", type=int, default=0, help="token cap; 0 keeps the model default")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n", type=int, default=128, help="how many of the longest postings to encode")
    ap.add_argument("--save", type=Path, help="write the vectors here (.npy) for a drift comparison")
    ap.add_argument("--compare", type=Path, help="report cosine drift against vectors saved earlier")
    args = ap.parse_args()

    import numpy as np

    from services.semantic.engine import SemanticEngine

    texts = _longest_postings(args.n)
    engine = SemanticEngine.instance()
    model = engine._load_model()
    if model is None:
        print(f"model unavailable: {engine.unavailable_reason()}")
        return 1
    if args.max_seq:
        model.max_seq_length = args.max_seq
    loaded = _PeakSampler()
    loaded.read()

    started = time.perf_counter()
    with _PeakSampler() as peak:
        vecs = engine.encode(texts, dim=768, task_type="search_document", batch_size=args.batch)
    took = time.perf_counter() - started

    result = {
        "max_seq": model.max_seq_length, "batch": args.batch, "texts": len(texts),
        "longest_chars": max(len(t) for t in texts), "seconds": round(took, 1),
        "after_load_private_mb": round(loaded.private_mb), "peak_private_mb": round(peak.private_mb),
        "peak_rss_mb": round(peak.rss_mb), "encode_added_mb": round(peak.private_mb - loaded.private_mb),
    }
    if args.save and vecs is not None:
        np.save(args.save, vecs)
    if args.compare and vecs is not None:
        base = np.load(args.compare)
        cos = (base * vecs).sum(axis=1)
        result.update(cos_min=round(float(cos.min()), 4), cos_mean=round(float(cos.mean()), 4))
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
