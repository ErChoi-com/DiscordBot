"""The Antigravity CLI (agy) as an opt-in provider for trial runs.

agy is Google's agent CLI, signed in with a personal Google account, so its
quota is separate from the Gemini API key's: a trial A/B run on 2026-11-14
spent the key's quota and left half the builds unaudited. It is not in
LLM_PROVIDER_SWITCH_ORDER; a run asks for it with
RESUME_PROVIDER_ORDER=antigravity, so the live bot never calls it.

What it is not: the plain model. agy wraps every prompt in its agent's own
instructions (about 10.7k tokens, probed 2026-11-14) and offers only the
gemini-3.8-flash tiers, so a run on it is comparable with another run on it,
not with an API run. The call is kept inert: plan mode, the sandbox, and an
empty working folder, so the agent has nothing to read or change.

The prompt goes over stdin as one stream-json message: Windows caps a
command line at 32k characters and the auditor's prompt runs past 37k.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

from services import platform_support

#: The cheapest tier; RESUME_AGY_MODEL picks another (`agy models` lists them).
DEFAULT_MODEL = "gemini-3.8-flash-low"


def executable() -> str | None:
    """agy's path, from RESUME_AGY_PATH or the default install, if it exists."""
    configured = os.getenv("RESUME_AGY_PATH")
    path = Path(configured) if configured else Path.home() / ".gemini" / "bin" / "agy.exe"
    return str(path) if path.is_file() else None


def model() -> str:
    return os.getenv("RESUME_AGY_MODEL") or DEFAULT_MODEL


def _empty_workspace() -> str:
    folder = Path(tempfile.gettempdir()) / "jobbot_agy_empty"
    folder.mkdir(exist_ok=True)
    return str(folder)


def parse_result(stdout: str) -> str:
    """The reply text from agy's stream-json output, or RuntimeError with its
    error. A quota error keeps agy's words, which name the rate limit, so the
    provider chain's cooldown catches it."""
    result = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("event") == "result":
            result = event.get("result") or {}
    if result is None:
        raise RuntimeError("agy: no result event")
    if result.get("status") != "SUCCESS":
        raise RuntimeError(f"agy: {str(result.get('error') or result.get('finished_reason'))[:300]}")
    return str(result.get("response") or "")


def generate(agy_path: str, model_name: str, prompt: str, timeout_seconds: float) -> str:
    message = json.dumps({"event": "user", "message": {"role": "user", "content": prompt}}) + "\n"
    completed = subprocess.run(
        [agy_path, "--model", model_name, "--mode", "plan", "--sandbox",
         "--input-format", "stream-json", "--output-format", "stream-json",
         "--print-timeout", f"{int(timeout_seconds)}s", "-p="],
        input=message.encode("utf-8"), capture_output=True, cwd=_empty_workspace(),
        timeout=timeout_seconds + 30, check=False, **platform_support.no_window_kwargs(),
    )
    return parse_result(completed.stdout.decode("utf-8", "replace"))
