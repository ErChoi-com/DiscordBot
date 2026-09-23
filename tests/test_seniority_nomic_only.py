"""Seniority classification runs on the nomic engine and nothing else.

models/seniority_encoder/seniority_encoder.pt is a fine-tuned
BAAI/bge-small-en-v1.5 -- word_embeddings (30522, 384) -- whose meta.json
claims nomic-embed-text-v1.5 (30528, 768). job_level used to try loading it on
every start, hit a size mismatch, swallow it, and fall back to the engine. The
loader is gone: classify_title_neural goes to the engine's Matryoshka head
directly, so the mislabelled checkpoint is never read.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services import job_level  # noqa: E402
from services.semantic.engine import get_semantic_engine  # noqa: E402


def test_the_mislabelled_bge_loader_is_gone():
    for name in ("_get_fine_tuned_seniority_model", "_SENIORITY_MODEL_CACHE", "NOMIC_HIDDEN_SIZE"):
        assert not hasattr(job_level, name), name
    assert "nomic" in job_level.SENIORITY_BACKBONE.lower()


def test_classify_title_neural_delegates_to_the_engine_with_its_dim():
    engine = get_semantic_engine()
    with patch.object(engine, "classify_seniority", return_value=("senior", 0.9)) as spy:
        assert job_level.classify_title_neural("Senior Engineer", dim=128) == ("senior", 0.9)
    spy.assert_called_once_with("Senior Engineer", dim=128)


def test_classification_works_on_the_real_model():
    engine = get_semantic_engine()
    if not engine.available() or not engine.has_task_weights("seniority"):
        import pytest
        pytest.skip("nomic model or seniority head unavailable on this host")
    level, confidence = job_level.classify_title_neural("Software Engineering Intern")
    assert level == "intern"
    assert level in job_level.LEVELS
    assert 0.0 <= confidence <= 1.0
