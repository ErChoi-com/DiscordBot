"""The Claude Code CLI provider: reply parsing on output `claude -p` really
printed (2026-11-18), the inert flags it is called with, its place in the
provider chain, and a live call when asked for (JOBBOT_LIVE_CLAUDE=1; it
spends the signed-in account's usage)."""
from __future__ import annotations

import json
import os
import subprocess

import pytest

from services.resumes import claude_cli, providers
from services.resumes.configkey import GeminiSettings

# Printed by `claude -p --model claude-haiku-5-5 --output-format json` with an
# expired sign-in: a diagnostic line, then the result (trimmed).
RECORDED_AUTH_ERROR = (
    '[claude-code:unrecognized_model] {"model":"claude-haiku-5-5","query_source":"sdk"}\n'
    '{"duration_api_ms":0,"total_cost_usd":0,"is_error":true,"num_turns":1,"subtype":"success",'
    '"api_error_status":null,"result":"Failed to authenticate: OAuth session expired and could not be refreshed",'
    '"type":"result","duration_ms":79}'
)
RECORDED_OK = json.dumps({
    "type": "result", "subtype": "success", "is_error": False, "num_turns": 1,
    "result": '```json\n{"ok": true}\n```', "total_cost_usd": 0.0021, "duration_ms": 1830,
})


def test_the_reply_is_the_result_text_and_its_cost_is_counted(monkeypatch) -> None:
    monkeypatch.setattr(claude_cli, "_spent", {"usd": 0.0, "calls": 0})
    assert claude_cli.parse_result(RECORDED_OK) == '```json\n{"ok": true}\n```'
    assert claude_cli.spent() == {"usd": 0.0021, "calls": 1}


def test_an_error_result_or_no_result_raises() -> None:
    with pytest.raises(RuntimeError, match="OAuth session expired"):
        claude_cli.parse_result(RECORDED_AUTH_ERROR)
    with pytest.raises(RuntimeError, match="no result"):
        claude_cli.parse_result("not json at all")


def test_a_rate_limit_keeps_the_words_the_chain_cools_down_on() -> None:
    limited = json.dumps({"type": "result", "is_error": True, "api_error_status": 429,
                          "result": "API Error: rate limit reached"})
    with pytest.raises(RuntimeError, match="429.*rate limit"):
        claude_cli.parse_result(limited)


def test_the_call_has_no_tools_mcp_settings_or_session_and_sends_the_prompt_on_stdin(monkeypatch) -> None:
    seen: dict = {}

    def fake_run(args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        return subprocess.CompletedProcess(args, 0, stdout=RECORDED_OK.encode(), stderr=b"")

    monkeypatch.setattr(claude_cli.subprocess, "run", fake_run)
    prompt = "x" * 40_000  # past the Windows 32k command-line cap
    claude_cli.generate("claude", "haiku", prompt, 60)

    args = seen["args"]
    assert args[args.index("--tools") + 1] == ""
    assert args[args.index("--setting-sources") + 1] == ""
    assert {"-p", "--strict-mcp-config", "--no-session-persistence"} <= set(args)
    assert args[args.index("--model") + 1] == "haiku"
    assert prompt not in args and seen["kwargs"]["input"] == prompt.encode()
    assert seen["kwargs"]["cwd"].endswith("jobbot_claude_empty")


def _settings() -> GeminiSettings:
    return GeminiSettings(api_key=None, model="gemini-3.5-flash")


def test_it_joins_the_chain_only_when_the_order_names_it(monkeypatch, tmp_path) -> None:
    fake = tmp_path / "claude.exe"
    fake.write_bytes(b"")
    monkeypatch.setenv("RESUME_CLAUDE_PATH", str(fake))
    monkeypatch.delenv("RESUME_PROVIDER_ORDER", raising=False)
    assert "claude" not in [c.name for c in providers._provider_switch_candidates(_settings())]
    monkeypatch.setenv("RESUME_PROVIDER_ORDER", "claude")
    [only] = providers._provider_switch_candidates(_settings())
    assert (only.name, only.api_key, only.model) == ("claude", str(fake), claude_cli.DEFAULT_MODEL)
    monkeypatch.setenv("RESUME_CLAUDE_PATH", str(tmp_path / "missing.exe"))
    errors: list[str] = []
    assert list(providers._iter_provider_responses(_settings(), "x", errors=errors)) == []
    assert errors == ["claude: missing API key"]


@pytest.mark.skipif(os.getenv("JOBBOT_LIVE_CLAUDE") != "1" or claude_cli.executable() is None,
                    reason="live claude call: set JOBBOT_LIVE_CLAUDE=1 with claude signed in")
def test_a_live_call_through_the_chain_returns_json(monkeypatch) -> None:
    monkeypatch.setenv("RESUME_PROVIDER_ORDER", "claude")
    errors: list[str] = []
    name, text = next(providers._iter_provider_responses(
        _settings(), 'Reply with exactly {"answer": 5} and nothing else.', errors=errors))
    assert name == "claude", errors
    assert json.loads(text.strip().strip("`").removeprefix("json").strip()) == {"answer": 5}
