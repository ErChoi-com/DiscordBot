"""The resume writer: the model call that tailors a structured selection, and
its fallbacks.

The writer's reply is taken from the first provider that fills enough of
the bullet slots (MIN_WRITTEN_SLOT_SHARE). When every provider fails, a
fresh cached selection for the same listing, profile and mode is reused;
when there is none, the build goes deterministic: listing keywords alone
still order the skills and emphasise the tools. The strong-aggressive Skills
section has its own writer here (write_skills), audited in code by
normalize_skills_rewrite_payload. The auditor that checks the bullets is
resume_auditor.py.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import writer_auditor
from .configkey import GeminiSettings
from .structured import (
    StructuredSelection,
    TemplateCatalog,
    build_skills_rewrite_prompt,
    extract_json_object,
    extract_listing_keywords,
    normalize_skills_rewrite_payload,
    parse_structured_response,
)


# rebuilt_app/.resume_cache — same root the compile logs and failed-latex
# artifacts use (via config.resume_cache_dir; this module has no config).
STRUCTURED_CACHE_ROOT = Path(__file__).resolve().parents[3] / ".resume_cache"
STRUCTURED_SELECTION_CACHE_DIR = STRUCTURED_CACHE_ROOT / "structured_selections"
STRUCTURED_TELEMETRY_PATH = STRUCTURED_CACHE_ROOT / "structured_builds.jsonl"
SELECTION_CACHE_TTL_SECONDS = 86400.0


# Least share of the bullet slots, over the entries a reply wrote for, that it
# must fill before it is taken. Rule 1 asks for every slot; a reply far under
# it is a broken contract, not a style choice: gemini flash-lite answered two
# thin teaching listings with one bullet per entry, 7 of 19 slots, and the page
# shipped 3 of 16 bullets tailored (v1base 007/010, 2026-10-01). Another
# provider's reply costs one call, and the short one still serves when no
# provider does better. Strong-aggressive may trade slots for depth, so it is exempt.
MIN_WRITTEN_SLOT_SHARE = 0.6


def _written_slot_share(selection: StructuredSelection, catalog: TemplateCatalog) -> tuple[int, int]:
    """(slots written, slots available) over the entries the reply wrote for."""
    sizes = {entry.entry_id: len(entry.bullets) for entry in catalog.entries}
    written = slots = 0
    for entry_id, texts in selection.bullets.items():
        if entry_id in sizes:
            slots += sizes[entry_id]
            written += min(sizes[entry_id], sum(1 for text in texts if str(text).strip()))
    return written, slots


def _usable_selection(selection: StructuredSelection | None) -> StructuredSelection | None:
    """None for a reply that decided nothing. Groq, handed a prompt truncated
    past its entries, returned the bare JSON skeleton; it was reported as
    tailored and cached over the listing's good selection (2026-09-15)."""
    if selection is None or selection.ranking or any(t.strip() for ts in selection.bullets.values() for t in ts):
        return selection
    return None


def _selection_cache_path(
    job_url: str, template_path_text: str, job_content: str = "", mode: str = "",
) -> Path:
    # job_content ties the key to what was actually scraped; mode isolates
    # aggressive/strong-aggressive selections from each other.
    key = hashlib.sha256(
        f"{job_url}|{template_path_text}|{job_content}|{mode}".encode("utf-8")
    ).hexdigest()[:24]
    return STRUCTURED_SELECTION_CACHE_DIR / f"{key}.json"


def _store_cached_selection(path: Path, raw_response: str, provider: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"ts": time.time(), "provider": provider, "raw": raw_response}),
            encoding="utf-8",
        )
    except OSError:
        pass


def _load_cached_selection(path: Path) -> str | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if time.time() - float(payload.get("ts") or 0) > SELECTION_CACHE_TTL_SECONDS:
        return None
    raw = payload.get("raw")
    return raw if isinstance(raw, str) and raw.strip() else None


def _append_structured_telemetry(record: dict) -> None:
    try:
        STRUCTURED_TELEMETRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with STRUCTURED_TELEMETRY_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    except OSError:
        pass


def _llm_rewrite_skills(
    settings: GeminiSettings,
    catalog: Any,
    job_title: str,
    job_description: str,
    rendered_bullets: str,
    keywords: list[str],
    client_factory: Callable[[str], Any] | None,
    cache_path: Path | None = None,
    jd_inject_tools: tuple[str, ...] = (),
) -> tuple[str, dict[str, list[str]] | None]:
    """Real LLM rewrite of the Skills section (strong-aggressive only): the
    model chooses and orders items from the candidate's OWNED skill_anchors
    (plus the same curated jd_inject_tools allowance the deterministic path
    already injects — see structured._extract_jd_tools) to best match this
    listing and the resume content actually produced, replacing the
    deterministic reorder/inject path (structured._rewrite_skills_for_jd)
    instead of just supplementing it.

    Fail-open by design, same contract as _audit_domain_fit /
    _audit_selection_grounding: any provider failure or malformed response
    returns (status, None) and the caller keeps the deterministic path. The
    "nothing outside owned skills + jd_inject_tools" rule is enforced again
    in code by structured.apply_llm_skills_rewrite regardless of what comes
    back here.

    Two efficiency/quality passes beyond a plain audit call:
    - a response is only ACCEPTED once normalize_skills_rewrite_payload
      confirms at least one item survives that validation — a model that
      returns nothing but invented items (or an empty/malformed dict) is
      treated as a failed attempt and the loop moves to the next provider
      candidate, instead of "succeeding" with a payload that would render as
      a silent no-op anyway.
    - when `cache_path` is given, a fresh validated response is cached raw
      (same file format/TTL as _selection_cache_path) and reused on the next
      build of the same listing+profile+mode, skipping the LLM call
      entirely — this is a second per-build call on top of the main
      selection, so rebuilding an unchanged listing (a common case: retrying
      after a LaTeX compile failure, or re-running with a tweaked directive
      that doesn't touch mode) would otherwise double that cost every time.
    """
    prompt = build_skills_rewrite_prompt(
        catalog, job_title, job_description, rendered_bullets, keywords, jd_inject_tools
    )
    if prompt is None:
        return "skipped", None

    if cache_path is not None:
        cached_raw = _load_cached_selection(cache_path)
        if cached_raw:
            cached_payload = extract_json_object(cached_raw)
            cached_skills = cached_payload.get("skills") if isinstance(cached_payload, dict) else None
            if isinstance(cached_skills, dict) and normalize_skills_rewrite_payload(
                cached_skills, catalog.skill_anchors, catalog.skill_anchor_display, jd_inject_tools,
                allow_unowned=catalog.render_config.strong_aggressive,
            ):
                return "ok:cache", cached_skills

    errors: list[str] = []

    def accept(provider_name: str, text: str) -> dict[str, list[str]] | None:
        # The code audit of this writer: only owned skills (plus the
        # sanctioned JD tools) survive, and a reply with none left is refused.
        payload = extract_json_object(text)
        skills = payload.get("skills") if isinstance(payload, dict) else None
        if not isinstance(skills, dict) or not skills:
            errors.append(f"{provider_name}: no skills object in response")
            return None
        if not normalize_skills_rewrite_payload(
            skills, catalog.skill_anchors, catalog.skill_anchor_display, jd_inject_tools,
            allow_unowned=catalog.render_config.strong_aggressive,
        ):
            errors.append(f"{provider_name}: no skill items survived validation")
            return None
        return skills

    # Cheapest capable model first: selecting from a known list is a small task.
    draft = writer_auditor.write(
        settings, prompt, accept, client_factory,
        candidates=writer_auditor.cheap_first_candidates(settings), errors=errors,
    )
    if draft is None:
        return "failed: " + ("; ".join(errors) if errors else "no providers available"), None
    if cache_path is not None:
        _store_cached_selection(cache_path, draft.raw, draft.provider)
    return f"ok:{draft.provider}", draft.value


def selection_cache_mode(aggressive: bool, strong_aggressive: bool, user_directive: str) -> str:
    """The mode part of a selection's cache key.

    It isolates aggressive and strong-aggressive selections from each other,
    and a directive changes the selection the model returns, so it keys the
    cache too: otherwise the all-providers-failed fallback could serve a
    selection built for "emphasise the embedded work" to a request that asked
    for the opposite.
    """
    mode = "sa" if strong_aggressive else ("ag" if aggressive else "")
    if user_directive.strip():
        mode += "d" + hashlib.sha256(user_directive.strip().encode("utf-8")).hexdigest()[:8]
    return mode


@dataclass(slots=True)
class WrittenSelection:
    """The writer's result: `provider` is the provider name, "cache", or None
    when the build fell back to a deterministic render."""

    selection: StructuredSelection
    provider: str | None
    deterministic: bool
    errors: list[str] = field(default_factory=list)


def write_selection(
    settings: GeminiSettings,
    catalog: TemplateCatalog,
    prompt: str,
    client_factory: Callable[[str], Any] | None,
    *,
    cache_path: Path,
    job_text: str,
    strong_aggressive: bool,
) -> WrittenSelection:
    """Ask the writer for a selection, degrading in stages when it fails.

    1. The first reply that decided something and wrote enough of its slots.
       A short reply is kept and serves when no provider does better.
    2. A fresh cached selection from an earlier build of the same listing.
    3. Deterministic: listing keywords still drive skills order and emphasis.
    """
    errors: list[str] = []
    short: list[writer_auditor.Draft[StructuredSelection]] = []

    def accept(provider_name: str, text: str) -> StructuredSelection | None:
        candidate = _usable_selection(parse_structured_response(text, catalog))
        if candidate is None:
            errors.append(f"{provider_name}: response contained no valid JSON decisions")
            return None
        written, slots = _written_slot_share(candidate, catalog)
        if not strong_aggressive and written < MIN_WRITTEN_SLOT_SHARE * slots:
            errors.append(f"{provider_name}: wrote {written} of {slots} bullet slots, asking the next provider")
            if not short:
                short.append(writer_auditor.Draft(candidate, provider_name, text))
            return None
        return candidate

    # No context cache here: the cached profile files instruct the legacy
    # full-LaTeX output format, which conflicts with the JSON-only contract
    # of the structured prompt.
    draft = writer_auditor.write(settings, prompt, accept, client_factory, errors=errors)
    if draft is None and short:
        draft = short[0]
    if draft is not None:
        _store_cached_selection(cache_path, draft.raw, draft.provider)
        return WrittenSelection(draft.value, draft.provider, False, errors)

    cached_raw = _load_cached_selection(cache_path)
    if cached_raw:
        cached = _usable_selection(parse_structured_response(cached_raw, catalog))
        if cached is not None:
            return WrittenSelection(cached, "cache", False, errors)

    keywords = extract_listing_keywords(job_text, tuple(catalog.skill_anchors))
    return WrittenSelection(StructuredSelection(keywords=keywords), None, True, errors)
