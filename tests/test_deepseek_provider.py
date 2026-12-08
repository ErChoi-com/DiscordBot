"""The paid DeepSeek API slot: it heads the chain, speaks the OpenAI chat
protocol to api.deepseek.com, and a refusal (no balance, rate limit) falls
through to the free providers instead of failing the build."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.resumes import providers
from services.resumes.configkey import DEFAULT_DEEPSEEK_RESUME_MODEL, GeminiSettings


class _FakeEndpoints:
    """Stands in for `_post_with_deadline`: records each request and answers
    per endpoint, so no test reaches a real provider."""

    def __init__(self, replies: dict[str, tuple[int, dict]]) -> None:
        self.replies = replies
        self.calls: list[tuple[str, dict, dict]] = []

    def __call__(self, endpoint: str, headers: dict, body: dict, timeout_seconds: float) -> tuple[int, bytes]:
        self.calls.append((endpoint, headers, body))
        status, payload = self.replies[endpoint]
        return status, json.dumps(payload).encode()


def _chat_reply(text: str) -> dict:
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}


def _settings(**overrides) -> GeminiSettings:
    # No Gemini key, so the only providers that can answer are the ones the
    # test gives keys to.
    values = {"api_key": None, "model": "gemini-3.5-flash", "deepseek_api_key": "fake-deepseek"}
    values.update(overrides)
    return GeminiSettings(**values)


def test_deepseek_leads_the_chain_and_sends_an_openai_request(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeEndpoints({providers.DEEPSEEK_CHAT_COMPLETIONS_URL: (200, _chat_reply('{"ok": true}'))})
    monkeypatch.setattr(providers, "_post_with_deadline", fake)

    first = next(providers._iter_provider_responses(_settings(), "Return JSON.", json_response=True))

    assert first == ("deepseek", '{"ok": true}')
    endpoint, headers, body = fake.calls[0]
    assert endpoint == "https://api.deepseek.com/chat/completions"
    assert headers["Authorization"] == "Bearer fake-deepseek"
    assert body["model"] == DEFAULT_DEEPSEEK_RESUME_MODEL
    assert body["messages"] == [{"role": "user", "content": "Return JSON."}]
    assert body["response_format"] == {"type": "json_object"}


def test_configured_model_is_the_one_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeEndpoints({providers.DEEPSEEK_CHAT_COMPLETIONS_URL: (200, _chat_reply("hi"))})
    monkeypatch.setattr(providers, "_post_with_deadline", fake)

    next(providers._iter_provider_responses(_settings(deepseek_model="deepseek-v4-pro"), "x"))

    assert fake.calls[0][2]["model"] == "deepseek-v4-pro"


def test_out_of_balance_falls_through_to_the_next_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    # DeepSeek answers 402 Insufficient Balance once the top-up is spent.
    fake = _FakeEndpoints({
        providers.DEEPSEEK_CHAT_COMPLETIONS_URL: (402, {"error": {"message": "Insufficient Balance"}}),
        providers.GROQ_CHAT_COMPLETIONS_URL: (200, _chat_reply("from groq")),
    })
    monkeypatch.setattr(providers, "_post_with_deadline", fake)
    errors: list[str] = []

    first = next(providers._iter_provider_responses(_settings(groq_api_key="fake-groq"), "x", errors=errors))

    assert first == ("groq", "from groq")
    assert any(e.startswith("deepseek") and "402" in e for e in errors)


def test_rate_limit_cools_deepseek_down(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(providers, "_PROVIDER_COOLDOWN_UNTIL", {})
    fake = _FakeEndpoints({
        providers.DEEPSEEK_CHAT_COMPLETIONS_URL: (429, {"error": {"message": "rate limit"}}),
        providers.GROQ_CHAT_COMPLETIONS_URL: (200, _chat_reply("from groq")),
    })
    monkeypatch.setattr(providers, "_post_with_deadline", fake)
    settings = _settings(groq_api_key="fake-groq")

    next(providers._iter_provider_responses(settings, "x"))
    deepseek_calls = sum(1 for endpoint, _, _ in fake.calls if endpoint == providers.DEEPSEEK_CHAT_COMPLETIONS_URL)
    next(providers._iter_provider_responses(settings, "x"))

    # The second build skips DeepSeek while it cools down.
    assert deepseek_calls == 1
    assert sum(1 for endpoint, _, _ in fake.calls if endpoint == providers.DEEPSEEK_CHAT_COMPLETIONS_URL) == 1


def test_missing_key_is_skipped_without_a_request(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeEndpoints({providers.GROQ_CHAT_COMPLETIONS_URL: (200, _chat_reply("from groq"))})
    monkeypatch.setattr(providers, "_post_with_deadline", fake)
    errors: list[str] = []

    next(providers._iter_provider_responses(_settings(deepseek_api_key=None, groq_api_key="fake-groq"), "x", errors=errors))

    assert "deepseek: missing API key" in errors
    assert all(endpoint != providers.DEEPSEEK_CHAT_COMPLETIONS_URL for endpoint, _, _ in fake.calls)
