"""Semantic processing: nomic-embed-text-v1.5 behind one engine (MiniLM is legacy-only).

Exports resolve lazily so light submodules (thresholds, legacy, prompts)
can be imported without loading numpy or the engine.
"""
from __future__ import annotations

from typing import Any

__all__ = ["SemanticEngine", "get_semantic_engine"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from services.semantic import engine

        return getattr(engine, name)
    raise AttributeError(name)
