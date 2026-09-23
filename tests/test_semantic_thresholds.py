"""Watcher thresholds: the MiniLM -> nomic migration and the 0.5-centred display scale.

Stored thresholds are raw cosines on the nomic @768 scale. The panel shows
and accepts a rescaled number where each field's default reads 0.5; nothing
downstream of the modal ever sees that number.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.semantic import thresholds as th  # noqa: E402
from services.semantic.legacy import LEGACY_MINILM_ENV, legacy_minilm_enabled  # noqa: E402
from state.store import JOB_DEFAULTS, RuntimeStore  # noqa: E402

KEYS = th.THRESHOLD_KEYS


# ---------------------------------------------------------------- mapping


def test_minilm_map_hits_its_calibration_points_and_is_monotonic():
    for minilm, nomic in th._MINILM_TO_NOMIC:
        assert th.minilm_to_nomic(minilm) == pytest.approx(nomic, abs=1e-3)
    grid = [i / 200 for i in range(201)]
    mapped = [th.minilm_to_nomic(x) for x in grid]
    assert all(b >= a for a, b in zip(mapped, mapped[1:]))
    assert th.minilm_to_nomic(-1) == th.minilm_to_nomic(0)
    assert th.minilm_to_nomic(2) == 1.0


def test_defaults_are_the_old_defaults_carried_across():
    # The defaults are the mapped values rounded to two places.
    assert th.minilm_to_nomic(0.30) == pytest.approx(th.DEFAULT_SEMANTIC_THRESHOLD, abs=0.005)
    assert th.minilm_to_nomic(0.20) == pytest.approx(th.DEFAULT_ATS_SEMANTIC_THRESHOLD, abs=0.005)
    assert th.minilm_to_nomic(0.55) == pytest.approx(th.DEFAULT_PLUGIN_THRESHOLD, abs=0.005)
    assert JOB_DEFAULTS["semantic_threshold"] == th.DEFAULT_SEMANTIC_THRESHOLD
    assert JOB_DEFAULTS["ats_semantic_threshold"] == th.DEFAULT_ATS_SEMANTIC_THRESHOLD


def test_migrate_touches_only_stored_numeric_keys():
    settings = {"semantic_threshold": 0.3, "ats_semantic_threshold": "junk", "hours_old": 24}
    changed = th.migrate_channel_thresholds(settings)
    assert changed == {"semantic_threshold": (0.3, th.minilm_to_nomic(0.3))}
    assert settings["ats_semantic_threshold"] == "junk"
    assert settings["hours_old"] == 24
    assert th.migrate_channel_thresholds({}) == {}


# ---------------------------------------------------------------- display scale


@pytest.mark.parametrize("key", KEYS)
def test_default_displays_as_one_half_and_ends_are_fixed(key):
    default = th._DISPLAY_DEFAULTS[key]
    assert th.to_display(default, key) == 0.5
    assert th.format_display(default, key) == "0.5"
    assert th.to_display(0.0, key) == 0.0
    assert th.to_display(1.0, key) == 1.0
    assert th.from_display(0.5, key) == pytest.approx(default)
    assert th.from_display(0.0, key) == 0.0
    assert th.from_display(1.0, key) == 1.0


@pytest.mark.parametrize("key", KEYS)
def test_display_is_monotonic_and_inverts(key):
    grid = [i / 1000 for i in range(1001)]
    shown = [th.to_display(r, key) for r in grid]
    assert all(b >= a for a, b in zip(shown, shown[1:]))
    for raw in grid:
        # to_display rounds to 3 places; the inverse is exact up to that.
        assert th.from_display(th.to_display(raw, key), key) == pytest.approx(raw, abs=2e-3)


@pytest.mark.parametrize("key", KEYS)
def test_reopening_and_resubmitting_the_modal_does_not_drift(key):
    # A user who opens the panel and presses Submit without editing must not
    # nudge the stored value on every round trip.
    raw = 0.5731
    once = th.from_display(float(th.format_display(raw, key)), key)
    twice = th.from_display(float(th.format_display(once, key)), key)
    assert twice == once


def test_format_strips_trailing_zeros():
    assert th.format_display(th.from_display(0.25)) == "0.25"
    assert th.format_display(0.0) == "0"
    assert th.format_display(1.0) == "1"


# ---------------------------------------------------------------- store migration


def _state(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / ".bot_state.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_store_migrates_minilm_thresholds_once(tmp_path, capsys):
    path = _state(tmp_path, {
        "channel_job_settings": {
            "1": {"semantic_threshold": 0.3, "ats_semantic_threshold": 0.2},
            "2": {"hours_old": 12},
        },
    })
    store = RuntimeStore(path)
    store.load()
    s1 = store.get_job_settings(1)
    assert s1["semantic_threshold"] == th.minilm_to_nomic(0.3)
    assert s1["ats_semantic_threshold"] == th.minilm_to_nomic(0.2)
    assert store.get_job_settings(2)["semantic_threshold"] == th.DEFAULT_SEMANTIC_THRESHOLD
    assert "(MiniLM) ->" in capsys.readouterr().out

    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["semantic_scale"] == th.SEMANTIC_SCALE
    assert on_disk["channel_job_settings"]["1"]["semantic_threshold"] == th.minilm_to_nomic(0.3)

    # A second load must not map the already-migrated value again.
    again = RuntimeStore(path)
    again.load()
    assert again.get_job_settings(1)["semantic_threshold"] == th.minilm_to_nomic(0.3)
    assert "(MiniLM) ->" not in capsys.readouterr().out


def test_store_on_current_scale_is_left_alone(tmp_path):
    path = _state(tmp_path, {
        "semantic_scale": th.SEMANTIC_SCALE,
        "channel_job_settings": {"1": {"semantic_threshold": 0.61}},
    })
    before = path.read_text(encoding="utf-8")
    store = RuntimeStore(path)
    store.load()
    assert store.get_job_settings(1)["semantic_threshold"] == 0.61
    assert path.read_text(encoding="utf-8") == before


# ---------------------------------------------------------------- the modal


class _Interaction:
    def __init__(self):
        self.sent: list[str] = []
        self.response = SimpleNamespace(defer=self._noop)
        self.followup = SimpleNamespace(send=self._send)

    async def _noop(self, **_):
        return None

    async def _send(self, content, **_):
        self.sent.append(content)


def _submit(store: RuntimeStore, general: str, ats: str) -> _Interaction:
    from ui.views import JobThresholdModal

    async def run():
        modal = JobThresholdModal(store, 7)
        shown = (modal.semantic_threshold.default, modal.ats_semantic_threshold.default)
        modal.semantic_threshold._value = general
        modal.ats_semantic_threshold._value = ats
        interaction = _Interaction()
        await modal.on_submit(interaction)
        return shown, interaction

    return asyncio.run(run())


def test_modal_shows_display_scale_and_stores_raw(tmp_path):
    store = RuntimeStore(tmp_path / "state.json")
    (shown_general, shown_ats), _ = _submit(store, "0.5", "")
    assert (shown_general, shown_ats) == ("0.5", "0.5")

    settings = store.get_job_settings(7)
    assert settings["semantic_threshold"] == pytest.approx(th.DEFAULT_SEMANTIC_THRESHOLD)
    # A blank ATS field reuses the general *display* value, i.e. its own default.
    assert settings["ats_semantic_threshold"] == pytest.approx(th.DEFAULT_ATS_SEMANTIC_THRESHOLD)

    _submit(store, "0.75", "0.25")
    settings = store.get_job_settings(7)
    assert settings["semantic_threshold"] == th.from_display(0.75, "semantic_threshold")
    assert settings["ats_semantic_threshold"] == th.from_display(0.25, "ats_semantic_threshold")
    assert settings["semantic_threshold"] > th.DEFAULT_SEMANTIC_THRESHOLD
    assert settings["ats_semantic_threshold"] < th.DEFAULT_ATS_SEMANTIC_THRESHOLD


def test_modal_rejects_out_of_range(tmp_path):
    store = RuntimeStore(tmp_path / "state.json")
    _, interaction = _submit(store, "1.5", "")
    assert "between 0.0 and 1.0" in interaction.sent[-1]
    assert "semantic_threshold" not in store.channel_job_settings.get(7, {})


# ---------------------------------------------------------------- legacy flag


@pytest.mark.parametrize("value,expected", [
    (None, False), ("", False), ("0", False), ("no", False),
    ("1", True), ("true", True), ("YES", True), ("on", True),
])
def test_legacy_flag_parsing(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(LEGACY_MINILM_ENV, raising=False)
    else:
        monkeypatch.setenv(LEGACY_MINILM_ENV, value)
    assert legacy_minilm_enabled() is expected


def test_minilm_never_loads_without_the_flag(monkeypatch):
    from services.resumes import posting_classifier as pc

    monkeypatch.delenv(LEGACY_MINILM_ENV, raising=False)

    def boom():
        raise AssertionError("the legacy MiniLM artifact must not load without the flag")

    monkeypatch.setattr(pc, "_load_legacy_minilm", boom)
    assert pc.load_posting_classifier() is None
    assert pc.extract_posting_terms("Experience with Kubernetes and Terraform.") == []
