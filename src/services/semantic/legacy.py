"""The one switch for the retired MiniLM models.

nomic-embed-text-v1.5 (services.semantic.engine) is the embedding model for
every semantic task. The MiniLM artifacts -- models/posting_encoder/
posting_encoder.pt (piece + term heads) and models/sentence-transformers_
all-MiniLM-L6-v2 (dedup) -- stay on disk only so an old result can be
reproduced. Nothing loads them unless SEMANTIC_LEGACY_MINILM=1; without it
their callers fail open (keep the text, return no terms) rather than
silently mixing a second model's judgements into nomic-era output.
"""
from __future__ import annotations

import os

LEGACY_MINILM_ENV = "SEMANTIC_LEGACY_MINILM"


def legacy_minilm_enabled() -> bool:
    return os.environ.get(LEGACY_MINILM_ENV, "").strip().lower() in {"1", "true", "yes", "on"}
