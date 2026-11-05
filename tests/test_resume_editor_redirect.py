"""Whose resume files the three editors on the `.job` panel open.

The panel is built with the folder of whoever ran `.job`, and the editors
("Edit base info" / "Edit instructions" / "Edit template") always open that
folder. interaction_check lets in only the panel owner, the guild owner and
main_user_id, so admins can open and fix anyone's files from that person's
panel, and nobody else can reach another user's files. These tests click the
real buttons against real profile folders on disk and submit the real modal.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.resumes.resume import PROFILE_ALLOWED_FILE_NAMES  # noqa: E402
from ui.views import JobSettingsView, ResumeFileEditModal  # noqa: E402

OWNER_ID = 456
GUILD_OWNER_ID = 789
MAIN_USER_ID = 321
STRANGER_ID = 999


class _Store:
    def get_job_settings(self, channel_id: int) -> dict[str, object]:
        return {"enabled": False, "location": "Canada"}


class _Manager:
    scheduler = None
    config = type("C", (), {"main_user_id": MAIN_USER_ID})()


class _Interaction:
    def __init__(self, user_id: int, name: str):
        self.user = type("U", (), {"id": user_id, "name": name})()
        self.guild = type("G", (), {"owner_id": GUILD_OWNER_ID})()
        self.message = None
        self.modal: ResumeFileEditModal | None = None
        self.sent: list[str] = []
        self.followups: list[str] = []
        outer = self

        class _Resp:
            def is_done(self): return False
            async def send_modal(self, modal): outer.modal = modal
            async def send_message(self, msg, **kw): outer.sent.append(msg)
            async def defer(self, **kw): pass

        class _Followup:
            async def send(self, msg, **kw): outer.followups.append(msg)

        self.response = _Resp()
        self.followup = _Followup()


@pytest.fixture
def cache_root(tmp_path: Path) -> Path:
    root = tmp_path / "resumes_cache"
    for key, tag in (("panelowner", "OWNER"), ("admin", "ADMIN")):
        folder = root / key
        folder.mkdir(parents=True)
        for file_name in PROFILE_ALLOWED_FILE_NAMES:
            (folder / file_name).write_text(f"{tag} {file_name}", encoding="utf-8")
    return root


def _panel(cache_root: Path) -> JobSettingsView:
    return JobSettingsView(
        store=_Store(), manager=_Manager(), channel_id=123, owner_id=OWNER_ID,
        resume_profile_dir=cache_root / "panelowner",
    )


def _click(view: JobSettingsView, button_name: str, inter: _Interaction) -> None:
    async def run():
        if await view.interaction_check(inter):
            await getattr(view, button_name).callback(inter)
    asyncio.run(run())


def _submit(modal: ResumeFileEditModal, text: str, inter: _Interaction) -> None:
    for index, field in enumerate(modal.parts):
        field._refresh_state(inter, {"value": text if index == 0 else ""})
    asyncio.run(modal.on_submit(inter))


BUTTONS = [
    ("edit_resume_baseinfo", "baseinfo.txt"),
    ("edit_resume_instructions", "instructions.txt"),
    ("edit_template", "template.tex"),
]
ADMINS = [(GUILD_OWNER_ID, "Admin"), (MAIN_USER_ID, "MainUser")]


@pytest.mark.parametrize("button_name,file_name", BUTTONS)
def test_the_panel_owner_edits_their_own_profile(cache_root, button_name, file_name):
    inter = _Interaction(OWNER_ID, "PanelOwner")
    _click(_panel(cache_root), button_name, inter)

    assert inter.modal is not None
    assert inter.modal.file_name == file_name
    assert inter.modal.profile_dir == cache_root / "panelowner"
    assert inter.modal.parts[0].default == f"OWNER {file_name}"


@pytest.mark.parametrize("button_name,file_name", BUTTONS)
@pytest.mark.parametrize("user_id,name", ADMINS)
def test_an_admin_on_someone_elses_panel_sees_that_persons_files(
    cache_root, button_name, file_name, user_id, name
):
    inter = _Interaction(user_id, name)
    _click(_panel(cache_root), button_name, inter)

    assert inter.modal is not None
    assert inter.modal.profile_dir == cache_root / "panelowner"
    assert inter.modal.parts[0].default == f"OWNER {file_name}"


@pytest.mark.parametrize("user_id,name", ADMINS)
def test_an_admins_save_lands_in_the_panel_owners_folder(cache_root, user_id, name):
    inter = _Interaction(user_id, name)
    _click(_panel(cache_root), "edit_resume_baseinfo", inter)
    assert inter.modal is not None
    _submit(inter.modal, "FIXED BY ADMIN", inter)

    assert (cache_root / "panelowner" / "baseinfo.txt").read_text(encoding="utf-8") == "FIXED BY ADMIN"
    assert (cache_root / "admin" / "baseinfo.txt").read_text(encoding="utf-8") == "ADMIN baseinfo.txt"


@pytest.mark.parametrize("button_name,file_name", BUTTONS)
def test_a_stranger_cannot_open_anyones_files(cache_root, button_name, file_name):
    inter = _Interaction(STRANGER_ID, "Stranger")
    _click(_panel(cache_root), button_name, inter)

    assert inter.modal is None
    assert inter.sent and "owner" in inter.sent[0].lower()
    assert not (cache_root / "stranger").exists()
    assert (cache_root / "panelowner" / file_name).read_text(encoding="utf-8") == f"OWNER {file_name}"
