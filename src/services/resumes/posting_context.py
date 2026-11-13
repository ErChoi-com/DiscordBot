"""The posting context head: a piece classified together with its neighbours.

The linear posting head (engine.predict_task("posting")) sees one piece at a
time, so "Our team builds..." reads the same under "About Us" as under "What
you'll do", and a heading, which takes the class of what it introduces, is
invisible. This head reads [piece, previous piece, next piece, posting mean]
of the unit nomic vectors and runs a small MLP over them. The vectors are the
ones retain_resume_relevant_text already computes, so the context costs
nothing at inference beyond the MLP.

Measured on employer-held-out pieces with Opus labels after the production
pre-scrub (scripts/posting_head_context.py, 3 seeds): macro F1 0.812 vs 0.761
for the staged linear head and 0.661 for the live one, and BOILERPLATE recall
0.48 vs 0.34 and 0.24 at 0.5% of content characters lost.

The artifact is a plain dict (loads with weights_only=True): an ensemble of
MLP state dicts, the thresholds calibrated on the validation split for the
averaged probabilities, and the encoder it was trained on. A head trained on
one encoder means nothing on another, so a mismatch refuses to load.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

FORMAT = "posting_context_head/1"
ARTIFACT_NAME = "posting_context_head.pt"
CLASSES = ("SKILL_DUTY", "ROLE_FACTS", "COMPANY_CONTEXT", "BOILERPLATE")
DIM = 768
HIDDEN = 512


def encoder_identity() -> dict:
    """What produced the input vectors; saved with the head and checked on load."""
    from services.semantic.engine import task_prefix
    from services.semantic.prompts import HF_MODEL_ID, HF_MODEL_REVISION, TASK_CLASSIFICATION

    return {
        "model": HF_MODEL_ID,
        "revision": HF_MODEL_REVISION,
        "prefix": task_prefix(TASK_CLASSIFICATION),
        "dim": DIM,
        "normalize": True,
    }


def context_features(emb: torch.Tensor) -> torch.Tensor:
    """[e, e_prev, e_next, posting mean] for the pieces of ONE posting, in order.

    Zeros stand in for the neighbour past either edge; the mean is re-normalised
    to unit length like the pieces themselves.
    """
    e = nn.functional.normalize(emb.float(), dim=-1)
    zero = torch.zeros(1, e.shape[1])
    prev = torch.cat([zero, e[:-1]])
    nxt = torch.cat([e[1:], zero])
    mean = nn.functional.normalize(e.mean(0), dim=0).expand_as(e)
    return torch.cat([e, prev, nxt, mean], dim=1)


def make_mlp(in_dim: int = 4 * DIM) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, HIDDEN), nn.GELU(), nn.Dropout(0.2), nn.Linear(HIDDEN, len(CLASSES)))


class ContextHead:
    def __init__(self, members: list[nn.Module], thresholds: dict[str, float]) -> None:
        self.members = [m.eval() for m in members]
        self.thresholds = dict(thresholds)

    def probabilities(self, emb: torch.Tensor) -> torch.Tensor:
        """Ensemble-mean class probabilities, (n, len(CLASSES)), for one posting's vectors."""
        with torch.inference_mode():
            x = context_features(torch.as_tensor(emb))
            return torch.stack([torch.softmax(m(x), -1) for m in self.members]).mean(0)

    def predict(self, emb: torch.Tensor) -> list[tuple[str, float]]:
        """(argmax label, its probability) per piece, the shape predict_task returns."""
        probs = self.probabilities(emb)
        best = probs.argmax(-1)
        return [(CLASSES[int(c)], float(probs[i, c])) for i, c in enumerate(best)]


def save_context_head(path: Path, states: list[dict], thresholds: dict[str, float], metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": FORMAT,
        "classes": list(CLASSES),
        "encoder": encoder_identity(),
        "hidden": HIDDEN,
        "states": [{k: v.detach().cpu().float().clone() for k, v in s.items()} for s in states],
        "thresholds": {k: float(v) for k, v in thresholds.items()},
        "metrics": metrics,
    }, path)


def load_context_head(path: Path) -> ContextHead:
    """Load and check an artifact; raises ValueError when it does not fit this encoder."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT:
        raise ValueError(f"unknown format {data.get('format')!r}")
    if tuple(data.get("classes") or ()) != CLASSES:
        raise ValueError(f"classes {data.get('classes')} != {list(CLASSES)}")
    if data.get("encoder") != encoder_identity():
        raise ValueError(f"trained on encoder {data.get('encoder')}, running {encoder_identity()}")
    if data.get("hidden") != HIDDEN:
        raise ValueError(f"hidden width {data.get('hidden')} != {HIDDEN}")
    thresholds = data.get("thresholds") or {}
    if not {"BOILERPLATE", "COMPANY_CONTEXT"} <= set(thresholds):
        raise ValueError(f"thresholds missing: {thresholds}")
    members: list[nn.Module] = []
    for state in data.get("states") or []:
        model = make_mlp()
        model.load_state_dict(state)
        members.append(model)
    if not members:
        raise ValueError("no ensemble members")
    return ContextHead(members, thresholds)
