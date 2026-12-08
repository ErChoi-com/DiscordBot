"""Writer then auditor: the one shape every model call in the resume tools takes.

A WRITER call produces the content (bullets, a cover letter, a Skills
section, a fixed LaTeX document). An AUDITOR then reads what was written and
returns verdicts, and code applies only the verdicts that pass its guards.
The writer is never trusted to check itself: a model that pads or invents
does it again when asked to review its own text, while a second reader with
a narrow brief and guarded, mostly delete-only powers catches it.

Both halves run through the provider chain in providers.py and are
fail-open. A writer with no accepted reply returns None and the caller
degrades as before (cached selection, deterministic render); an auditor that
fails or answers nonsense leaves the writer's output exactly as it was, and
the status string says why. An audit outage must never block a build.

Some callers audit in code instead of with a model (a LaTeX fix is audited by
the compiler, a ranking by its parser); `write` alone covers those, with the
check passed as `parse`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from . import providers
from .configkey import GeminiSettings
from .structured import extract_json_object

T = TypeVar("T")

#: The provider small tasks prefer (an audit, picking from a known list):
#: the cheap model goes first and the chain follows.
CHEAP_FIRST_CHOICE = "gemini-flash"


@dataclass(slots=True)
class Draft(Generic[T]):
    """A writer reply that `parse` accepted."""

    value: T
    provider: str
    raw: str


@dataclass(slots=True)
class AuditOutcome:
    """What the auditor did: `status` is "ok:<provider>[ (...)]", "skipped",
    "disabled" or "failed: <why>"; `notes` say what was applied or refused."""

    status: str
    notes: list[str] = field(default_factory=list)
    payload: dict | None = None

    @property
    def ok(self) -> bool:
        return self.status.startswith("ok:")


class AuditRejected(ValueError):
    """Raised by an auditor's `apply` for a reply it cannot use; the next
    provider is asked instead."""


def cheap_first_candidates(settings: GeminiSettings) -> list[providers.ResumeProviderCandidate]:
    """The provider chain with the cheap model moved to the front."""
    return sorted(
        providers._provider_switch_candidates(settings),
        key=lambda c: 0 if c.name == CHEAP_FIRST_CHOICE else 1,
    )


def write(
    settings: GeminiSettings,
    prompt: str,
    parse: Callable[[str, str], T | None],
    client_factory: Callable[[str], Any] | None = None,
    *,
    json_response: bool = True,
    candidates: list[providers.ResumeProviderCandidate] | None = None,
    errors: list[str] | None = None,
) -> Draft[T] | None:
    """The first provider reply that `parse(provider, text)` accepts.

    `parse` returns None to reject a reply (the next provider is asked) and
    may append its reason to `errors` itself.
    """
    for provider_name, text in providers._iter_provider_responses(
        settings, prompt, client_factory,
        json_response=json_response, candidates=candidates, errors=errors,
    ):
        value = parse(provider_name, text)
        if value is not None:
            return Draft(value, provider_name, text)
    return None


def audit(
    settings: GeminiSettings,
    prompt: str | None,
    apply: Callable[[dict], Iterable[str]],
    client_factory: Callable[[str], Any] | None = None,
    *,
    candidates: list[providers.ResumeProviderCandidate] | None = None,
    summarize: Callable[[list[str]], str] | None = None,
) -> AuditOutcome:
    """Send `prompt` to the auditor and hand its JSON object to `apply`.

    `apply` mutates the caller's draft through the guards it owns and returns
    one note per verdict; it raises AuditRejected for a reply it cannot use.
    `prompt` None means there is nothing to audit. `summarize` turns the notes
    into the status suffix (" (2 cut)").
    """
    if prompt is None:
        return AuditOutcome("skipped")
    errors: list[str] = []
    chain = candidates if candidates is not None else cheap_first_candidates(settings)
    for provider_name, text in providers._iter_provider_responses(
        settings, prompt, client_factory, json_response=True, candidates=chain, errors=errors,
    ):
        payload = extract_json_object(text)
        if not isinstance(payload, dict):
            errors.append(f"{provider_name}: no object in response")
            continue
        try:
            notes = list(apply(payload))
        except AuditRejected as exc:
            errors.append(f"{provider_name}: {exc}")
            continue
        suffix = summarize(notes) if summarize else ""
        return AuditOutcome(f"ok:{provider_name}{suffix}", notes, payload)
    return AuditOutcome("failed: " + ("; ".join(errors) if errors else "no providers available"))
