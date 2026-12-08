"""The one switch for the retired MiniLM models.

nomic-embed-text-v1.5 (services.semantic.engine) is the embedding model for
every semantic task. The MiniLM artifacts -- models/_shelved/
posting_encoder_minilm/posting_encoder.pt (piece + term heads) and
models/_shelved/sentence-transformers_all-MiniLM-L6-v2 (dedup) -- stay on
disk only so an old result can be reproduced; models/_shelved/README.md lists
everything shelved there. Nothing loads them unless SEMANTIC_LEGACY_MINILM=1;
without it their callers fail open (keep the text, return no terms) rather
than silently mixing a second model's judgements into nomic-era output.
"""
from __future__ import annotations

import os
from pathlib import Path

LEGACY_MINILM_ENV = "SEMANTIC_LEGACY_MINILM"
# Retired models and heads, kept out of models/ and data/semantic_heads so that
# neither the engine nor the head listing picks them up.
SHELF_DIR = Path(__file__).resolve().parents[3] / "models" / "_shelved"


def legacy_minilm_enabled() -> bool:
    return os.environ.get(LEGACY_MINILM_ENV, "").strip().lower() in {"1", "true", "yes", "on"}
