"""Watcher match thresholds on the nomic scale, and the one-time move off MiniLM's.

The two models score on different scales. Over 1,500 archived postings
against the six enabled channels' queries (2026-09-22), MiniLM cosines ran
~0.08 (p10) to ~0.45 (p99) and nomic @768 (search_query vs search_document)
~0.42 to ~0.62. A threshold carried across unchanged means a different
filter: MiniLM's default 0.30 kept ~8% of postings, but at nomic's 0.30 all of
them pass.

The table maps a MiniLM threshold to the nomic threshold that keeps the same
share of postings (equal keep rate), taken as the median over the six
channels' own mappings. Through 0.50 the channels agree within ~0.03. Above
that, fewer than two postings in 1,500 cleared MiniLM's bar, so those rows
are estimates.

Pure Python: the state store imports this at startup, and the watcher path
must not pay for numpy or torch before it knows it needs them.
"""
from __future__ import annotations

from bisect import bisect_right

# The scale the stored thresholds are on. Written into .bot_state.json so
# the migration runs once.
SEMANTIC_SCALE = "nomic-embed-text-v1.5@768"

# (MiniLM threshold, nomic @768 threshold at equal keep rate)
_MINILM_TO_NOMIC: tuple[tuple[float, float], ...] = (
    (0.00, 0.377),
    (0.05, 0.402),
    (0.10, 0.430),
    (0.15, 0.459),
    (0.20, 0.492),
    (0.25, 0.522),
    (0.30, 0.549),
    (0.35, 0.577),
    (0.40, 0.597),
    (0.45, 0.621),
    (0.50, 0.643),
    (0.55, 0.690),  # estimate: 1 posting in 1,500
    (0.60, 0.715),  # estimate
    (1.00, 1.000),
)

# The old MiniLM defaults (0.30 general, 0.20 ATS) carried across.
DEFAULT_SEMANTIC_THRESHOLD = 0.55
DEFAULT_ATS_SEMANTIC_THRESHOLD = 0.49
# settings.toml semantic.threshold for single-item callers (MiniLM 0.55).
DEFAULT_PLUGIN_THRESHOLD = 0.69

THRESHOLD_KEYS = ("semantic_threshold", "ats_semantic_threshold")


_DISPLAY_DEFAULTS = {
    "semantic_threshold": DEFAULT_SEMANTIC_THRESHOLD,
    "ats_semantic_threshold": DEFAULT_ATS_SEMANTIC_THRESHOLD,
}


def to_display(raw: float, key: str = "semantic_threshold") -> float:
    """The number a user sees: the stored nomic threshold rescaled so the
    field's default reads 0.5.

    Display only -- storage and the watcher keep the raw nomic value. The
    map is piecewise linear through (0, 0), (default, 0.5), (1, 1), so it
    is monotonic, keeps 0-1 as the range, and inverts exactly (from_display).
    """
    d = _DISPLAY_DEFAULTS.get(key, DEFAULT_SEMANTIC_THRESHOLD)
    r = min(1.0, max(0.0, float(raw)))
    shown = 0.5 * r / d if r <= d else 0.5 + 0.5 * (r - d) / (1.0 - d)
    return round(shown, 3)


def from_display(shown: float, key: str = "semantic_threshold") -> float:
    """Inverse of to_display: a user-entered 0-1 value back to the raw nomic threshold."""
    d = _DISPLAY_DEFAULTS.get(key, DEFAULT_SEMANTIC_THRESHOLD)
    s = min(1.0, max(0.0, float(shown)))
    raw = 2.0 * s * d if s <= 0.5 else d + (s - 0.5) * 2.0 * (1.0 - d)
    return round(raw, 4)


def format_display(raw: float, key: str = "semantic_threshold") -> str:
    """to_display as text without trailing zeros ("0.5", not "0.500")."""
    return f"{to_display(raw, key):.3f}".rstrip("0").rstrip(".") or "0"


def minilm_to_nomic(value: float) -> float:
    """Piecewise-linear equal-keep map from a MiniLM threshold to nomic @768."""
    v = min(1.0, max(0.0, float(value)))
    xs = [x for x, _ in _MINILM_TO_NOMIC]
    i = min(len(xs) - 1, max(1, bisect_right(xs, v)))
    (x0, y0), (x1, y1) = _MINILM_TO_NOMIC[i - 1], _MINILM_TO_NOMIC[i]
    return round(y0 + (y1 - y0) * (v - x0) / (x1 - x0), 3)


def migrate_channel_thresholds(settings: dict) -> dict[str, tuple[float, float]]:
    """Rewrite one channel's stored thresholds in place and return {key: (old, new)}.

    Only keys the channel actually stored are touched. An absent key already
    means "the default", and the defaults are on the new scale.
    """
    changed: dict[str, tuple[float, float]] = {}
    for key in THRESHOLD_KEYS:
        if key not in settings or settings[key] is None:
            continue
        try:
            old = float(settings[key])
        except (TypeError, ValueError):
            continue
        new = minilm_to_nomic(old)
        settings[key] = new
        changed[key] = (old, new)
    return changed
