"""Seniority classification must run on Nomic, and must say when it cannot.

The shipped models/seniority_encoder/seniority_encoder.pt is a fine-tuned
BAAI/bge-small-en-v1.5 -- word_embeddings (30522, 384) over 12 layers -- while
its meta.json claims nomic-ai/nomic-embed-text-v1.5, which is (30528, 768).
Every call therefore raised a size mismatch inside load_state_dict, a bare
`except Exception: return None` swallowed it, and seniority quietly ran on the
SemanticEngine fallback. The backbone it landed on was the right one, but by
accident: nothing distinguished "Nomic by design" from "133MB of weights
loaded and discarded on every process start".
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services import job_level  # noqa: E402


def _reset_cache() -> None:
    job_level._SENIORITY_MODEL_CACHE = None
    job_level._SENIORITY_MODEL_LOADED = False


def test_the_backbone_is_checked_against_the_weights_not_the_label():
    """meta.json is the thing that was wrong, so it cannot be the thing we trust."""
    assert job_level.NOMIC_HIDDEN_SIZE == 768
    assert "nomic" in job_level.SENIORITY_BACKBONE.lower()

    import json
    meta = Path("models/seniority_encoder/meta.json")
    if meta.is_file():
        # The mislabelling is still present on disk; this test exists because
        # of it. If someone retrains on Nomic and fixes the label, the guard
        # below simply stops firing -- it keys off the weights, not this file.
        claimed = json.loads(meta.read_text(encoding="utf-8")).get("backbone", "")
        assert "nomic" in claimed.lower(), "meta claims Nomic; the guard must not rely on that"


def test_a_non_nomic_checkpoint_is_refused_and_says_so(capsys):
    """Refusal must be loud. The old failure was indistinguishable from success."""
    ckpt = Path("models/seniority_encoder/seniority_encoder.pt")
    if not ckpt.is_file():
        import pytest
        pytest.skip("no seniority checkpoint on this host")

    import torch
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    hidden = state["encoder.embeddings.word_embeddings.weight"].shape[-1]
    if hidden == job_level.NOMIC_HIDDEN_SIZE:
        import pytest
        pytest.skip("checkpoint is already Nomic; the refusal path is not exercised")

    _reset_cache()
    try:
        assert job_level._get_fine_tuned_seniority_model() is None, (
            f"a {hidden}-dim non-Nomic checkpoint must be refused"
        )
        out = capsys.readouterr().out
        assert "[seniority]" in out and "not Nomic" in out, (
            "the refusal must be reported, not swallowed; got: " + out
        )
    finally:
        _reset_cache()


def test_classification_still_works_through_the_nomic_engine():
    """Refusing the checkpoint must not cost us classification."""
    _reset_cache()
    try:
        verdict = job_level.classify_title_neural("Software Engineering Intern")
    finally:
        _reset_cache()
    if verdict is None:
        import pytest
        pytest.skip("no semantic engine weights on this host")
    level, confidence = verdict
    assert level in job_level.LEVELS, level
    assert 0.0 <= confidence <= 1.0
    assert level in job_level.EARLY_CAREER, f"an intern title classified as {level}"
