"""Replying to a posted resume PDF with `.resumebuild (...)` revises that draft.

Drives `CommandRouter.handle_resume` with a reply whose referenced message is
the bot's PDF post, through the real revision store on disk. Only the service
call is stubbed, and it records what the handler handed it.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from commands import handlers as handlers_module
from commands.handlers import CMD_RESUME, CommandRouter, _ResumeRequest
from services.resumes import revisions
from services.resumes.structured import StructuredSelection

ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / "src" / "services" / "resumes" / "resumes_cache" / "xboxsignout._"
PDF_MESSAGE_ID = 777

DRAFT = {"ranking": ["job-a"], "bullets": {"job-a": ["Built a scheduler in Python."]}}


def _revision(profile_key: str = "xboxsignout._", aggressive: bool = True) -> revisions.Revision:
    return revisions.Revision(
        "Firmware Intern", "http://example.test/job", None, "[LinkedIn] Firmware Intern http://example.test/job",
        profile_key, aggressive, False, "", DRAFT,
    )


class _Channel:
    def __init__(self, referenced) -> None:
        self.sent: list[str] = []
        self._referenced = referenced

    async def send(self, content=None, **kwargs):
        self.sent.append(str(content))
        return SimpleNamespace(id=1)

    async def fetch_message(self, message_id):
        assert message_id == self._referenced.id
        return self._referenced


def _reply(content: str, *, pdf: bool = True):
    posted = SimpleNamespace(
        id=PDF_MESSAGE_ID, author=SimpleNamespace(bot=True), content="Compiled PDF using `gemini`.",
        attachments=[SimpleNamespace(filename="resume.pdf" if pdf else "notes.txt")],
    )
    return SimpleNamespace(
        content=content, guild=SimpleNamespace(owner_id=50),
        author=SimpleNamespace(id=50, name="author", display_name="author"),
        channel=_Channel(posted), id=999,
        reference=SimpleNamespace(message_id=PDF_MESSAGE_ID, resolved=None),
        to_reference=lambda fail_if_not_exists=False: None,
    )


def _router(monkeypatch, tmp_path: Path, captured: dict, profile_key: str = "xboxsignout._"):
    router = object.__new__(CommandRouter)
    router.config = SimpleNamespace(resume_cache_dir=tmp_path, resume_normalize_json_latex=False)

    async def _run_interactive(fn, *args, cost=None, label=None, **kwargs):
        return fn(*args, **kwargs)

    router._run_interactive = _run_interactive

    async def _prepare(message, command, slash_command):
        # The real one resolves the job through resolve_resume_context.
        captured["job"] = await router.resolve_resume_context(message, command, slash_command)
        if captured["job"] is None:
            return None
        return _ResumeRequest(
            settings=SimpleNamespace(api_key="", openrouter_api_key="k", groq_api_key="", model="m"),
            job=captured["job"], profile_key=profile_key, profile_dir=PROFILE_DIR,
            template_path=PROFILE_DIR / "template.tex", cache_scope="test", reply_send_kwargs={},
        )

    router._prepare_resume_request = _prepare

    def _fake_rewrite(*args, **kwargs):
        captured.update(kwargs)
        captured["called"] = True
        return SimpleNamespace(status="error", message="stopped for test", rewritten_resume=None,
                               latex_document=None, used_provider=None, summary=None)

    monkeypatch.setattr(handlers_module, "generate_resume_rewrite", _fake_rewrite)
    return router


@pytest.mark.skipif(not (PROFILE_DIR / "template.tex").exists(), reason="needs the xboxsignout._ profile cache")
def test_a_reply_to_a_pdf_revises_its_draft_in_its_own_mode(monkeypatch, tmp_path) -> None:
    revisions.save_revision(tmp_path / "revisions", PDF_MESSAGE_ID, _revision())
    captured: dict = {}
    router = _router(monkeypatch, tmp_path, captured)
    message = _reply(f"{CMD_RESUME} (reword it and include more figures)")
    assert asyncio.run(router.handle_resume(message)) is True

    assert captured["revise_from"] == DRAFT
    assert captured["user_directive"] == "reword it and include more figures"
    assert captured["job"].title == "Firmware Intern" and captured["job"].posting_url == "http://example.test/job"
    # The draft was built aggressive and the reply named no mode.
    assert (captured["aggressive"], captured["strong_aggressive"]) == (True, False)


@pytest.mark.skipif(not (PROFILE_DIR / "template.tex").exists(), reason="needs the xboxsignout._ profile cache")
def test_a_reply_without_a_request_asks_for_one(monkeypatch, tmp_path) -> None:
    revisions.save_revision(tmp_path / "revisions", PDF_MESSAGE_ID, _revision())
    captured: dict = {}
    router = _router(monkeypatch, tmp_path, captured)
    message = _reply(CMD_RESUME)
    asyncio.run(router.handle_resume(message))
    assert "called" not in captured
    assert "(what to change)" in message.channel.sent[0]


@pytest.mark.skipif(not (PROFILE_DIR / "template.tex").exists(), reason="needs the xboxsignout._ profile cache")
def test_another_profile_cannot_revise_the_pdf(monkeypatch, tmp_path) -> None:
    revisions.save_revision(tmp_path / "revisions", PDF_MESSAGE_ID, _revision(profile_key="someone-else"))
    captured: dict = {}
    router = _router(monkeypatch, tmp_path, captured)
    message = _reply(f"{CMD_RESUME} (more figures)")
    asyncio.run(router.handle_resume(message))
    assert "called" not in captured
    assert "another profile" in message.channel.sent[-1]


@pytest.mark.skipif(not (PROFILE_DIR / "template.tex").exists(), reason="needs the xboxsignout._ profile cache")
def test_an_unrecorded_pdf_says_to_reply_to_the_job_post(monkeypatch, tmp_path) -> None:
    captured: dict = {}
    router = _router(monkeypatch, tmp_path, captured)
    message = _reply(f"{CMD_RESUME} (more figures)")
    asyncio.run(router.handle_resume(message))
    assert "called" not in captured
    assert "Reply to its job post" in message.channel.sent[0]


def test_the_store_round_trips_and_keeps_only_the_newest(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(revisions, "MAX_REVISIONS", 2)
    for message_id in (1, 2, 3):
        revisions.save_revision(tmp_path, message_id, _revision())
    assert revisions.load_revision(tmp_path, 1) is None
    loaded = revisions.load_revision(tmp_path, 3)
    assert loaded == _revision()
    assert revisions.load_revision(tmp_path, None) is None


def test_a_selection_becomes_the_writers_own_format() -> None:
    selection = StructuredSelection(ranking=["a"], bullets={"a": ["x"]}, exclusions=["b"], keywords=[])
    assert revisions.selection_draft(selection) == {"ranking": ["a"], "bullets": {"a": ["x"]}, "exclude": ["b"]}
    block = revisions.revision_prompt_block(revisions.selection_draft(selection), "more figures")
    assert "EDIT REQUEST: more figures" in block and '"exclude": ["b"]' in block
