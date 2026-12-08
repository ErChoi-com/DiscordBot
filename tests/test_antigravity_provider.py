"""The Antigravity CLI provider: reply parsing on output agy really printed
(2026-11-14), its place in the provider chain, and a live call when asked
for (JOBBOT_LIVE_AGY=1; it spends the signed-in account's quota)."""
from __future__ import annotations

import json
import os

import pytest

from services.resumes import antigravity_cli, providers
from services.resumes.configkey import GeminiSettings

RECORDED_OK = "\n".join([
    '{"event":"init","conversation_id":"da95","init":{"model":"gemini-3.8-flash-low","permission_mode":"request-review"}}',
    '{"event":"step_update","step_update":{"step_index":0,"state":"DONE","step_type":"user_input"}}',
    '{"event":"step_update","step_update":{"step_index":1,"state":"ACTIVE","step_type":"agent_response","text_delta":"{\\""}}',
    '{"event":"result","result":{"conversation_id":"da95","status":"SUCCESS","response":"```json\\n{\\"answer\\": 5}\\n```\\n",'
    '"num_turns":1,"usage":{"input_tokens":17393,"output_tokens":17}}}',
])
RECORDED_ERROR = (
    '{"event":"result","result":{"conversation_id":"","status":"ERROR","response":"",'
    '"error":"stream input message is missing the \\"event\\" field","finished_reason":"error"}}'
)


def test_the_reply_is_the_result_events_response() -> None:
    assert antigravity_cli.parse_result(RECORDED_OK) == '```json\n{"answer": 5}\n```\n'


def test_an_error_result_or_no_result_raises() -> None:
    with pytest.raises(RuntimeError, match="missing the \"event\" field"):
        antigravity_cli.parse_result(RECORDED_ERROR)
    with pytest.raises(RuntimeError, match="no result event"):
        antigravity_cli.parse_result('{"event":"init"}\nnot json')


def _settings() -> GeminiSettings:
    return GeminiSettings(api_key=None, model="gemini-3.5-flash")


def test_it_joins_the_chain_only_when_the_order_names_it(monkeypatch, tmp_path) -> None:
    fake = tmp_path / "agy.exe"
    fake.write_bytes(b"")
    monkeypatch.setenv("RESUME_AGY_PATH", str(fake))
    monkeypatch.delenv("RESUME_PROVIDER_ORDER", raising=False)
    assert "antigravity" not in [c.name for c in providers._provider_switch_candidates(_settings())]
    monkeypatch.setenv("RESUME_PROVIDER_ORDER", "antigravity")
    [only] = providers._provider_switch_candidates(_settings())
    assert (only.name, only.api_key, only.model) == ("antigravity", str(fake), antigravity_cli.DEFAULT_MODEL)
    # Not installed: no "key", so the chain skips it as unconfigured.
    monkeypatch.setenv("RESUME_AGY_PATH", str(tmp_path / "missing.exe"))
    errors: list[str] = []
    assert list(providers._iter_provider_responses(_settings(), "x", errors=errors)) == []
    assert errors == ["antigravity: missing API key"]


@pytest.mark.skipif(os.getenv("JOBBOT_LIVE_AGY") != "1" or antigravity_cli.executable() is None,
                    reason="live agy call: set JOBBOT_LIVE_AGY=1 with agy installed")
def test_a_live_call_through_the_chain_returns_json(monkeypatch) -> None:
    monkeypatch.setenv("RESUME_PROVIDER_ORDER", "antigravity")
    name, text = next(providers._iter_provider_responses(
        _settings(), 'Return ONLY JSON, no prose: {"answer": <2+3>}'))
    assert name == "antigravity"
    assert json.loads(text.strip().removeprefix("```json").removesuffix("```")) == {"answer": 5}
