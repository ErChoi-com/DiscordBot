"""The repeats control and advanced settings on the job settings panel.

Verifies:
1. Standalone repeats toggle button (Repeats: Blocked vs Repeats: Allowed).
2. Advanced modal aggregating exclusions and thresholds.
3. Row budget and layout safety.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import discord
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ui.apply_endpoint_view import AdvancedMenuView  # noqa: E402
from ui.views import JobSettingsView, JobAdvancedModal, JobTextModal  # noqa: E402


class _Store:
    def __init__(self, location: str = "Canada", allow_repeats: bool = False):
        self.settings: dict[str, object] = {
            "enabled": True,
            "sites": ["indeed"], "keywords": "k", "location": location,
            "radius_miles": 25, "role_filters": [], "exclusion_terms": ["staff", "senior"],
            "hours_old": 24, "results_wanted": 10, "refresh_seconds": 900,
            "semantic_threshold": 0.3, "ats_semantic_threshold": 0.3,
            "allow_repeats": allow_repeats, "cross_platform_repeats": allow_repeats,
        }
        self.writes: list[tuple[str, object]] = []

    def get_job_settings(self, channel_id: int) -> dict[str, object]:
        return dict(self.settings)

    def update_job_setting(self, channel_id: int, key: str, value: object) -> None:
        self.writes.append((key, value))
        self.settings[key] = value


class _Interaction:
    def __init__(self, user_id: int = 456):
        self.edited: dict[str, object] = {}
        self.sent: list[str] = []
        self.modal_sent: discord.ui.Modal | None = None
        self.view_sent: discord.ui.View | None = None
        self.user = type("U", (), {"id": user_id})()
        self.guild = None
        self.message = type("M", (), {"edit": self._async_edit})()
        outer = self

        class _Resp:
            def is_done(self): return False
            async def edit_message(self, **kw): outer.edited = kw
            async def send_message(self, msg, **kw):
                outer.sent.append(msg)
                outer.view_sent = kw.get("view")
            async def send_modal(self, modal): outer.modal_sent = modal

        self.response = _Resp()

    async def _async_edit(self, **kw):
        self.edited = kw


def _panel(store: _Store) -> JobSettingsView:
    return JobSettingsView(
        store=store, manager=None, channel_id=123, owner_id=456,
        resume_profile_dir=Path("."),
    )


def _repeats_button(view: JobSettingsView) -> discord.ui.Button:
    btn = view._repeats_toggle_button()
    assert btn is not None, "the repeats control is not on the panel"
    return btn


# ── it exists and fits ───────────────────────────────────────────────────────

def test_the_panel_carries_a_repeats_control():
    assert _repeats_button(_panel(_Store())) is not None


def test_the_panel_still_fits_discords_row_budget():
    """Five action rows, width 5 each; a select fills a row on its own."""
    view = _panel(_Store())
    width: dict[int, int] = {}
    for item in view.children:
        w = 5 if isinstance(item, discord.ui.Select) else 1
        width[item.row] = width.get(item.row, 0) + w
    assert all(r <= 4 for r in width), f"a row is outside Discord's 0-4 range: {sorted(width)}"
    assert all(v <= 5 for v in width.values()), f"a row overflows: {width}"


def test_no_two_selects_share_a_row():
    view = _panel(_Store())
    rows = [i.row for i in view.children if isinstance(i, discord.ui.Select)]
    assert len(rows) == len(set(rows)), f"selects collide: {rows}"


# ── the label reports repeats status and toggles ─────────────────────────────

def test_the_label_reports_repeats_status():
    assert "Repeats: Blocked" in (_repeats_button(_panel(_Store(allow_repeats=False))).label or "")
    assert "Repeats: Allowed" in (_repeats_button(_panel(_Store(allow_repeats=True))).label or "")


def test_clicking_repeats_toggles_setting():
    store = _Store(allow_repeats=False)
    view = _panel(store)
    inter = _Interaction(user_id=456)
    asyncio.run(view.toggle_repeats.callback(inter))
    assert store.settings["allow_repeats"] is True
    assert "Repeats: Allowed" in (_repeats_button(view).label or "")


def test_a_stranger_cannot_change_repeats():
    store = _Store(allow_repeats=False)
    view = _panel(store)
    inter = _Interaction(user_id=999)
    asyncio.run(view.toggle_repeats.callback(inter))
    assert store.settings["allow_repeats"] is False
    assert inter.sent and "owner" in inter.sent[0].lower()


def test_advanced_modal_aggregates_exclusions_and_thresholds():
    store = _Store()
    view = _panel(store)
    inter = _Interaction(user_id=456)
    asyncio.run(view.edit_advanced.callback(inter))
    # Advanced is a small menu now (thresholds, apply endpoint); its first
    # button opens the same modal.
    menu = inter.view_sent
    assert isinstance(menu, AdvancedMenuView) and inter.modal_sent is None
    asyncio.run(menu.settings.callback(inter))
    assert inter.modal_sent is not None
    assert isinstance(inter.modal_sent, JobAdvancedModal)
    assert hasattr(inter.modal_sent, "exclusion_terms")
    assert hasattr(inter.modal_sent, "semantic_threshold")
    assert hasattr(inter.modal_sent, "ats_semantic_threshold")


