"""The model providers every resume call goes through.

One fallback chain (DeepSeek API, Gemini family, NVIDIA, OpenRouter, Groq)
with per-provider keys, rate-limit cooldowns, prompt truncation that keeps
the output contract, hard deadlines and one retry pass for transient
failures. Callers iterate `_iter_provider_responses` and keep their own
validation; moved out of listing.py, which re-exports these names.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

import requests

from . import antigravity_cli, claude_cli
from .cache import normalize_gemini_model_name
from .configkey import GeminiSettings
from .posting_scrape import _read_dotenv_value, normalize_space
from .resume import GEMINI_LITE_SLOT, GEMINI_MODEL_FAMILY, LLM_PROVIDER_SWITCH_ORDER, resolve_provider_capabilities


# A provider that just rate-limited us will rate-limit the next request too;
# skip it for a cooldown window instead of paying its timeout every build.
PROVIDER_COOLDOWN_SECONDS = 120.0
_PROVIDER_COOLDOWN_UNTIL: dict[str, float] = {}  # quality: allow QD004 (bounded: one per LLM provider)


OPENROUTER_CHAT_COMPLETIONS_URL = "https://openrouter.ai/api/v1/chat/completions"
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
NVIDIA_CHAT_COMPLETIONS_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEEPSEEK_CHAT_COMPLETIONS_URL = "https://api.deepseek.com/chat/completions"
@dataclass(slots=True)
class ResumeProviderCandidate:
    name: str
    api_key: str | None
    model: str


def _extract_generation_text(response: Any) -> str:
    direct = str(getattr(response, "text", "") or "").strip()
    if direct:
        return direct

    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            text = str(getattr(part, "text", "") or "").strip()
            if text:
                return text

    return ""


def _build_cached_content_config(cache_name: str) -> Any:
    try:
        from google.genai import types

        return types.GenerateContentConfig(cached_content=cache_name)
    except Exception:
        # Keep fallback simple for test doubles and degraded environments.
        return {"cached_content": cache_name}


_TRUNCATION_NOTICE = "\n\n[...content truncated to fit provider limit]"


def _truncate_prompt_for_provider(prompt: str, max_chars: int) -> str:
    """Trim a prompt to stay within a provider's character ceiling.

    The structured prompt ends with its ``<output_format>`` block — the rules
    and the JSON contract the response is parsed against. A plain tail cut
    therefore deleted the very instructions that make the answer usable: the
    structured prompt runs ~35k chars against Groq's 24k ceiling, so Groq was
    being sent an instruction list ending mid-sentence with no schema at all.
    Keep that block whole and take the space out of the material before it
    (the candidate/listing content, which degrades gracefully); fall back to
    the old tail cut only when there is no block to protect, or when the block
    alone already exceeds the ceiling.
    """
    if len(prompt) <= max_chars:
        return prompt

    marker = "<output_format>"
    start = prompt.rfind(marker)
    if start != -1:
        contract = prompt[start:]
        budget = max_chars - len(contract) - len(_TRUNCATION_NOTICE)
        if budget > 500:
            head = prompt[:start]
            boundary = head.rfind("\n\n", 0, budget)
            cut = boundary if boundary > budget // 2 else budget
            return head[:cut].rstrip() + _TRUNCATION_NOTICE + "\n\n" + contract

    boundary = prompt.rfind("\n\n", 0, max_chars)
    cut = boundary if boundary > max_chars // 2 else max_chars
    return prompt[:cut].rstrip() + _TRUNCATION_NOTICE


def _openrouter_api_key() -> str | None:
    value = normalize_space(
        os.getenv("OPENROUTER_API_KEY")
        or os.getenv("openRouter")
        or _read_dotenv_value("OPENROUTER_API_KEY", "openRouter")
    )
    return value or None


def _groq_api_key() -> str | None:
    value = normalize_space(
        os.getenv("GROQ_API_KEY") or os.getenv("groqAPI") or _read_dotenv_value("GROQ_API_KEY", "groqAPI")
    )
    return value or None


def _nvidia_api_key() -> str | None:
    value = normalize_space(os.getenv("NVIDIA_API_KEY") or _read_dotenv_value("NVIDIA_API_KEY"))
    return value or None


def _deepseek_api_key() -> str | None:
    """The paid api.deepseek.com key, read fresh on every call so a key
    replaced in .env takes effect without a restart."""
    value = normalize_space(os.getenv("DEEPSEEK_API_KEY") or _read_dotenv_value("DEEPSEEK_API_KEY"))
    return value or None


def _provider_switch_candidates(
    settings: GeminiSettings,
) -> list[ResumeProviderCandidate]:
    gemini_api_key = normalize_space(str(settings.api_key or "")) or None
    providers: dict[str, list[ResumeProviderCandidate]] = {
        "deepseek": [ResumeProviderCandidate(
            name="deepseek",
            api_key=settings.deepseek_api_key or _deepseek_api_key(),
            model=settings.deepseek_model,
        )],
        "gemini": _gemini_family_candidates(settings.model, gemini_api_key),
        "nvidia": [ResumeProviderCandidate(
            name="nvidia",
            api_key=settings.nvidia_api_key or _nvidia_api_key(),
            model=settings.nvidia_model,
        )],
        "openrouter": [ResumeProviderCandidate(
            name="openrouter",
            api_key=settings.openrouter_api_key or _openrouter_api_key(),
            model=settings.openrouter_model,
        )],
        "groq": [ResumeProviderCandidate(
            name="groq",
            api_key=settings.groq_api_key or _groq_api_key(),
            model=settings.groq_model,
        )],
        # Trials only: never in LLM_PROVIDER_SWITCH_ORDER (antigravity_cli.py
        # says why). Its "key" is the CLI's path, absent when not installed.
        "antigravity": [ResumeProviderCandidate(
            name="antigravity",
            api_key=antigravity_cli.executable(),
            model=antigravity_cli.model(),
        )],
        # Trials only, as antigravity (claude_cli.py says why).
        "claude": [ResumeProviderCandidate(
            name="claude",
            api_key=claude_cli.executable(),
            model=claude_cli.model(),
        )],
    }
    # RESUME_PROVIDER_ORDER=nvidia,groq forces a chain, so a trial arm can
    # measure one provider instead of whichever answered first.
    order = tuple(
        name.strip() for name in os.getenv("RESUME_PROVIDER_ORDER", "").split(",") if name.strip()
    ) or LLM_PROVIDER_SWITCH_ORDER
    return [c for name in order for c in providers.get(name, [])]


def _gemini_family_candidates(
    configured_model: str, api_key: str | None
) -> list[ResumeProviderCandidate]:
    """Expand the "gemini" reference: configured model, then GEMINI_MODEL_FAMILY.

    The configured model keeps the plain "gemini" slot (the only one with a
    context cache); the lite model keeps "gemini-flash" because cheap-first
    call sites sort on that name; every other model is "gemini:<model>".
    """
    lite_name, lite_model = GEMINI_LITE_SLOT
    configured = normalize_gemini_model_name(configured_model)
    out = [ResumeProviderCandidate(name="gemini", api_key=api_key, model=configured)]
    for model in GEMINI_MODEL_FAMILY:
        full = normalize_gemini_model_name(model)
        if full == configured:
            continue
        name = lite_name if model == lite_model else f"gemini:{model}"
        out.append(ResumeProviderCandidate(name=name, api_key=api_key, model=full))
    return out


def _build_json_response_config() -> Any:
    try:
        from google.genai import types

        return types.GenerateContentConfig(response_mime_type="application/json")
    except Exception:
        # Keep fallback simple for test doubles and degraded environments.
        return {"response_mime_type": "application/json"}


def _generate_with_gemini(
    settings: GeminiSettings,
    prompt: str,
    cache_name: str | None,
    client_factory: Callable[[str], Any] | None,
    model_override: str | None = None,
    json_response: bool = False,
    timeout_seconds: float | None = None,
) -> str:
    factory = client_factory
    if factory is None:
        from google import genai
        from google.genai import types as genai_types

        # Without an explicit timeout the SDK waits on a stalled connection
        # forever: a trial build sat in this call for 30+ minutes (2026-09-14)
        # while every other provider here already had a request timeout.
        http_options = (
            genai_types.HttpOptions(timeout=int(timeout_seconds * 1000)) if timeout_seconds else None
        )
        factory = lambda api_key: genai.Client(api_key=api_key, http_options=http_options)
    if not settings.api_key:
        # The provider pass skips a provider with no key, so this is unreachable there.
        raise RuntimeError("Gemini API key is missing")
    client = factory(settings.api_key)

    model = model_override or normalize_gemini_model_name(settings.model)
    kwargs: dict[str, Any] = {"model": model, "contents": prompt}
    if cache_name:
        kwargs["config"] = _build_cached_content_config(cache_name)
    elif json_response:
        kwargs["config"] = _build_json_response_config()

    response = client.models.generate_content(**kwargs)
    return _extract_generation_text(response)


def _extract_openai_compatible_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list) or not choices:
        return ""

    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = _got if isinstance(_got := first.get("message"), dict) else None
    if not isinstance(message, dict):
        return ""

    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                text_parts.append(item)
                continue
            if not isinstance(item, dict):
                continue
            value = item.get("text")
            if isinstance(value, str):
                text_parts.append(value)
        return "\n".join(part.strip() for part in text_parts if part.strip())
    return ""


def _generate_with_openai_compatible_provider(
    endpoint: str,
    api_key: str,
    model: str,
    prompt: str,
    include_openrouter_headers: bool = False,
    timeout_seconds: int = 45,
    json_response: bool = False,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if include_openrouter_headers:
        headers["HTTP-Referer"] = "https://discord.com"
        headers["X-Title"] = "Rebuilt Resume Bot"

    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }
    if json_response:
        body["response_format"] = {"type": "json_object"}

    status, raw = _post_with_deadline(endpoint, headers, body, timeout_seconds)
    if json_response and status == 400:
        # Some models behind OpenRouter/Groq reject response_format; retry
        # without it rather than losing the provider entirely.
        body.pop("response_format", None)
        status, raw = _post_with_deadline(endpoint, headers, body, timeout_seconds)
    if status >= 400:
        raise requests.HTTPError(f"{status} Error for url: {endpoint}")
    payload = json.loads(raw)
    text = _extract_openai_compatible_content(payload)
    if not text:
        # "empty response" was all a failed build reported; the payload says why
        # (a 200 carrying an upstream error, or a reasoning model out of tokens).
        error = payload.get("error") if isinstance(payload, dict) else None
        choice = (payload.get("choices") or [{}])[0] if isinstance(payload, dict) else {}
        reason = (error.get("message") if isinstance(error, dict) else None) or f"finish_reason={choice.get('finish_reason')}"
        raise RuntimeError(f"empty response ({str(reason)[:160]})")
    return text


def _post_with_deadline(endpoint: str, headers: dict, body: dict, timeout_seconds: float) -> tuple[int, bytes]:
    """POST whose timeout bounds the WHOLE exchange. A requests timeout is per
    read, and OpenRouter holds queued requests open with keep-alive bytes: one
    trial build waited 47 minutes on a 45 s timeout (2026-09-15)."""
    limit = max(10, int(timeout_seconds))
    deadline = time.monotonic() + limit
    with requests.post(endpoint, headers=headers, json=body, timeout=limit, stream=True) as response:
        chunks = []
        for chunk in response.iter_content(chunk_size=8192):
            chunks.append(chunk)
            if time.monotonic() > deadline:
                raise requests.Timeout(f"no complete response within {limit}s")
        return response.status_code, b"".join(chunks)


#: Seconds before the second pass over transiently failed providers.
TRANSIENT_RETRY_DELAY_SECONDS = 5
_TRANSIENT_PROVIDER_ERROR = re.compile(r"\b50[234]\b|UNAVAILABLE|overloaded|high demand", re.IGNORECASE)


def _iter_provider_responses(
    settings: GeminiSettings,
    prompt: str,
    client_factory: Callable[[str], Any] | None = None,
    *,
    json_response: bool = False,
    cache_name: str | None = None,
    candidates: list[ResumeProviderCandidate] | None = None,
    errors: list[str] | None = None,
):
    """Yield (provider_name, response_text) for each provider in the fallback
    chain that produces a non-empty response.

    The single home for per-provider plumbing that every LLM call site shares:
    API-key and rate-limit-cooldown gating, capability-based prompt truncation
    and timeouts, Gemini context-cache suppression for providers without
    cachedContents, transport dispatch, and 429/RESOURCE_EXHAUSTED cooldown
    marking. Callers keep their own response validation and stop iterating
    (break/return) once a response is accepted; iterating past a yield means
    "rejected, try the next provider".

    `candidates` overrides the default fallback order (e.g. the grounding
    audit puts gemini-flash first). `errors` collects per-provider skip and
    failure reasons when the caller wants to report them.

    Providers that fail fast and transiently get one more pass after a short
    wait: two of eight trial builds went untailored in ~12s on "503 high
    demand" and "Upstream error: temporarily overloaded", and the same call
    succeeded when repeated (2026-09-15).
    """
    sink = errors if errors is not None else []
    providers = candidates if candidates is not None else _provider_switch_candidates(settings)
    retry: list[ResumeProviderCandidate] = []
    yield from _provider_pass(settings, prompt, client_factory, providers, sink, retry,
                              json_response=json_response, cache_name=cache_name)
    if retry:
        time.sleep(TRANSIENT_RETRY_DELAY_SECONDS)
        yield from _provider_pass(settings, prompt, client_factory, retry, sink, None,
                                  json_response=json_response, cache_name=cache_name)


def _provider_pass(
    settings: GeminiSettings,
    prompt: str,
    client_factory: Callable[[str], Any] | None,
    providers: list[ResumeProviderCandidate],
    sink: list[str],
    retry: list[ResumeProviderCandidate] | None,
    *,
    json_response: bool,
    cache_name: str | None,
):
    """One pass of `_iter_provider_responses`; fast transient failures go to `retry`."""
    for provider in providers:
        if not provider.api_key:
            sink.append(f"{provider.name}: missing API key")
            continue
        if time.monotonic() < _PROVIDER_COOLDOWN_UNTIL.get(provider.name, 0.0):
            sink.append(f"{provider.name}: cooling down after rate limit")
            continue

        capabilities = resolve_provider_capabilities(provider.name, provider.model)
        effective_prompt = (
            _truncate_prompt_for_provider(prompt, capabilities.max_prompt_chars)
            if capabilities and len(prompt) > capabilities.max_prompt_chars
            else prompt
        )
        effective_cache_name = (
            cache_name if capabilities and capabilities.supports_context_cache else None
        )
        timeout = capabilities.request_timeout_seconds if capabilities else 45
        started = time.monotonic()

        try:
            if provider.name.startswith("gemini"):
                text = _generate_with_gemini(
                    settings,
                    effective_prompt,
                    effective_cache_name,
                    client_factory,
                    model_override=provider.model if provider.name != "gemini" else None,
                    json_response=json_response,
                    timeout_seconds=timeout,
                )
            elif provider.name == "openrouter":
                text = _generate_with_openai_compatible_provider(
                    endpoint=OPENROUTER_CHAT_COMPLETIONS_URL,
                    api_key=provider.api_key,
                    model=provider.model,
                    prompt=effective_prompt,
                    include_openrouter_headers=True,
                    timeout_seconds=timeout,
                    json_response=json_response,
                )
            elif provider.name == "nvidia":
                text = _generate_with_openai_compatible_provider(
                    endpoint=NVIDIA_CHAT_COMPLETIONS_URL,
                    api_key=provider.api_key,
                    model=provider.model,
                    prompt=effective_prompt,
                    timeout_seconds=timeout,
                    json_response=json_response,
                )
            elif provider.name == "deepseek":
                text = _generate_with_openai_compatible_provider(
                    endpoint=DEEPSEEK_CHAT_COMPLETIONS_URL,
                    api_key=provider.api_key,
                    model=provider.model,
                    prompt=effective_prompt,
                    timeout_seconds=timeout,
                    json_response=json_response,
                )
            elif provider.name == "groq":
                text = _generate_with_openai_compatible_provider(
                    endpoint=GROQ_CHAT_COMPLETIONS_URL,
                    api_key=provider.api_key,
                    model=provider.model,
                    prompt=effective_prompt,
                    timeout_seconds=timeout,
                    json_response=json_response,
                )
            elif provider.name == "antigravity":
                text = antigravity_cli.generate(provider.api_key, provider.model, effective_prompt, timeout)
            elif provider.name == "claude":
                text = claude_cli.generate(provider.api_key, provider.model, effective_prompt, timeout)
            else:
                sink.append(f"{provider.name}: unsupported provider")
                continue
        except Exception as exc:
            message = str(exc)
            elapsed = time.monotonic() - started
            if "429" in message or "RESOURCE_EXHAUSTED" in message or "rate limit" in message.lower():
                _PROVIDER_COOLDOWN_UNTIL[provider.name] = time.monotonic() + PROVIDER_COOLDOWN_SECONDS
            elif retry is not None and elapsed < 30 and _TRANSIENT_PROVIDER_ERROR.search(message):
                retry.append(provider)
            sink.append(f"{provider.name} ({elapsed:.0f}s): {exc}")
            continue

        if not text.strip():
            sink.append(f"{provider.name}: empty response")
            continue

        yield provider.name, text


def generate_validated_with_providers(
    prompt: str,
    settings: GeminiSettings,
    validate: Callable[[str], Any],
    client_factory: Callable[[str], Any] | None = None,
    *,
    json_response: bool = False,
    lowest_priority_first: bool = False,
    errors: list[str] | None = None,
) -> tuple[Any, str | None]:
    """Run a prompt through the provider fallback chain (Gemini -> OpenRouter
    -> Groq) and return the first response that `validate` accepts.

    `validate` maps raw response text to a usable value, or None to reject it
    (rejection advances to the next provider). Returns (value, provider_name),
    or (None, None) when no configured provider produced an accepted response.

    `json_response` asks each provider for structured output.

    `lowest_priority_first` reverses the fallback chain, so the provider the
    resume commands reach for last is tried first here. That is for background
    or bulk work whose whole point is to leave the primary providers' quota
    free for the interactive commands. The rest of the chain still follows in
    reverse, so an unconfigured or failing last-resort provider degrades to the
    next one instead of taking the caller down.

    `errors` collects per-provider skip and failure reasons for callers that
    want to report why nothing succeeded.
    """
    candidates = None
    if lowest_priority_first:
        candidates = list(reversed(_provider_switch_candidates(settings)))

    for provider_name, text in _iter_provider_responses(
        settings,
        prompt,
        client_factory,
        json_response=json_response,
        candidates=candidates,
        errors=errors,
    ):
        value = validate(text)
        if value is not None:
            return value, provider_name
        if errors is not None:
            errors.append(f"{provider_name}: response rejected by validator")

    return None, None
