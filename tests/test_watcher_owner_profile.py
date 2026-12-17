"""A watcher's apply endpoint uses its owner's resume profile, not the clicker's.

The bot's main user and the server owner can open every watcher's panel. Before
this, an endpoint they turned on for someone else's watcher got THEIR profile,
because the panel carried whoever opened it. Now whoever else opens a watcher's
panel is recorded as its owner, and the endpoint menu uses that owner's profile.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from commands.handlers import CommandRouter
from services.apply_endpoint import ApplyEndpoints, EndpointStatus
from state.store import RuntimeStore
from ui.apply_endpoint_view import AdvancedMenuView, describe
from ui.views import JobSettingsView

ADMIN, SERVER_OWNER, DANIEL = 555, 777, 317
CHANNEL = 1547785474616074372


def _message(author_id: int) -> SimpleNamespace:
    return SimpleNamespace(author=SimpleNamespace(id=author_id), channel=SimpleNamespace(id=CHANNEL),
                           guild=SimpleNamespace(owner_id=SERVER_OWNER))


def _record(store: RuntimeStore, author_id: int, profile: str) -> None:
    router = SimpleNamespace(config=SimpleNamespace(main_user_id=ADMIN), store=store)
    CommandRouter._record_watcher_owner(router, _message(author_id), profile)  # type: ignore[arg-type]


def _menu_profile(store: RuntimeStore, opener_profile: str) -> str:
    """The profile the Advanced menu hands the endpoint, from a panel `opener_profile` opened."""
    panel = JobSettingsView(store=store, manager=None, channel_id=CHANNEL, owner_id=ADMIN,
                            resume_profile_dir=Path("resumes_cache") / opener_profile)
    sent: dict = {}

    async def send_message(_content, **kw):
        sent.update(kw)

    interaction = SimpleNamespace(user=SimpleNamespace(id=ADMIN), guild=None, message=None,
                                  response=SimpleNamespace(send_message=send_message))
    asyncio.run(panel.edit_advanced.callback(interaction))
    menu = sent["view"]
    assert isinstance(menu, AdvancedMenuView)
    return menu.profile


def test_an_admin_opening_someone_elses_panel_gets_the_owners_profile(tmp_path):
    store = RuntimeStore(tmp_path / "state.json")
    _record(store, DANIEL, "daniel")
    _record(store, ADMIN, "xboxsignout._")          # the admin opening it later changes nothing
    _record(store, SERVER_OWNER, "server-owner")
    assert _menu_profile(store, "xboxsignout._") == "daniel"


def test_the_owner_is_kept_across_a_restart(tmp_path):
    _record(RuntimeStore(tmp_path / "state.json"), DANIEL, "daniel")
    restarted = RuntimeStore(tmp_path / "state.json")
    restarted.load()                        # as app.py does at start
    assert _menu_profile(restarted, "xboxsignout._") == "daniel"


def test_a_watcher_only_an_admin_has_opened_uses_the_openers_profile(tmp_path):
    store = RuntimeStore(tmp_path / "state.json")
    _record(store, ADMIN, "xboxsignout._")
    assert "owner_profile" not in store.get_job_settings(CHANNEL)
    assert _menu_profile(store, "xboxsignout._") == "xboxsignout._"


def test_the_latest_non_admin_opener_becomes_the_owner(tmp_path):
    store = RuntimeStore(tmp_path / "state.json")
    _record(store, DANIEL, "daniel")
    _record(store, 999, "someone-else")
    settings = store.get_job_settings(CHANNEL)
    assert settings["owner_id"] == 999 and settings["owner_profile"] == "someone-else"


def test_the_endpoint_says_whose_profile_it_uses(tmp_path):
    eps = ApplyEndpoints(tmp_path)
    eps.registry.store(CHANNEL).set_enabled(True, "daniel")
    status = eps.status(CHANNEL)            # on, server not running in a test
    assert status.profile == "daniel"
    assert "`daniel` resume profile" in describe(status)


def test_an_endpoint_that_is_off_names_no_profile():
    assert "resume profile" not in describe(EndpointStatus(False, False, ""))
