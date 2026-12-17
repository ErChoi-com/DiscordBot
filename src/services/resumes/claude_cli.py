"""The Claude Code CLI (`claude -p`) as an opt-in provider for trial runs.

It runs on the signed-in Claude account, not an API key, so like
antigravity_cli it is not in LLM_PROVIDER_SWITCH_ORDER: a run asks for it with
RESUME_PROVIDER_ORDER=claude and the live bot never calls it.

The call is kept as close to the plain model as the CLI allows: no tools, no
MCP servers, no settings files (so none of the user's hooks run), a one-line
system prompt in place of Claude Code's own, no saved session, and an empty
working folder. `--bare` would go further but reads only ANTHROPIC_API_KEY,
never the OAuth sign-in this provider exists to use.

The prompt goes over stdin: Windows caps a command line at 32k characters and
the auditor's prompt runs past 37k. The CLI takes model aliases (haiku, sonnet,
opus); a full API model id is refused as unrecognized (probed 2026-11-18).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

from services import platform_support

#: RESUME_CLAUDE_MODEL picks another alias or a name the CLI accepts.
DEFAULT_MODEL = "haiku"

SYSTEM_PROMPT = (
    "You are a resume-writing engine called from a program. Follow the user's "
    "instructions exactly and reply with only the output they ask for."
)

_spent_lock = threading.Lock()
_spent = {"usd": 0.0, "calls": 0}  # quality: allow QD004 (two fixed keys, values summed)


def executable() -> str | None:
    """claude's path, from RESUME_CLAUDE_PATH or PATH, if it exists."""
    configured = os.getenv("RESUME_CLAUDE_PATH")
    if configured:
        return configured if Path(configured).is_file() else None
    return shutil.which("claude")


def model() -> str:
    return os.getenv("RESUME_CLAUDE_MODEL") or DEFAULT_MODEL


def spent() -> dict[str, float]:
    """API-equivalent dollars the CLI reported for this process's calls. On a
    subscription nothing is billed per call; this is what the tokens would
    cost on the API, so a trial can put a price on the model."""
    with _spent_lock:
        return dict(_spent)


def _empty_workspace() -> str:
    folder = Path(tempfile.gettempdir()) / "jobbot_claude_empty"
    folder.mkdir(exist_ok=True)
    return str(folder)


def parse_result(stdout: str) -> str:
    """The reply text from `--output-format json`, or RuntimeError with the
    CLI's error. A rate-limit error keeps the CLI's words ("rate limit",
    "429"), so the provider chain's cooldown catches it."""
    result = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue  # the CLI prints diagnostics like "[claude-code:...]" first
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            result = event
    if result is None:
        raise RuntimeError(f"claude: no result ({stdout.strip()[:200]})")
    if result.get("is_error"):
        status = result.get("api_error_status")
        prefix = f"{status} " if status else ""
        raise RuntimeError(f"claude: {prefix}{str(result.get('result'))[:300]}")
    cost = result.get("total_cost_usd")
    if isinstance(cost, (int, float)):
        with _spent_lock:
            _spent["usd"] += float(cost)
            _spent["calls"] += 1
    return str(result.get("result") or "")


def generate(claude_path: str, model_name: str, prompt: str, timeout_seconds: float) -> str:
    completed = subprocess.run(
        [claude_path, "-p", "--model", model_name, "--output-format", "json",
         "--tools", "", "--strict-mcp-config", "--setting-sources", "",
         "--no-session-persistence", "--system-prompt", SYSTEM_PROMPT],
        input=prompt.encode("utf-8"), capture_output=True, cwd=_empty_workspace(),
        timeout=timeout_seconds, check=False, **platform_support.no_window_kwargs(),
    )
    return parse_result(completed.stdout.decode("utf-8", "replace"))
