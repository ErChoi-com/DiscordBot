"""Keep a permanent address pointing at the apply queues' changing tunnel.

The quick tunnel's hostname changes on every start (services.quick_tunnel);
with a named tunnel's fixed host the gist just keeps naming that host.
A static redirect page on the owner's website (netautomate/apply_redirect.html,
served at e.g. https://www.ernestchoi.com/apply/) reads the current host from a
GitHub gist and sends the visitor on to <host>/q/<key>/, with the key taken
from the address's "#" part, which browsers never send anywhere. So each
watcher's permanent address is <page>#<key>.

This module writes the gist: publish(host) after every new tunnel, and
publish(None) when the last endpoint goes off. It is configured by
.netautomate/queue/redirect.json, {"gist": "<gist id>", "page": "<page url>"};
without that file it does nothing. It writes through the GitHub CLI (`gh`)
signed in on this machine.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

GIST_FILE = "apply-endpoint.json"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_GH_INSTALLED = r"C:\Program Files\GitHub CLI\gh.exe"


@dataclass
class RedirectConfig:
    gist: str
    page: str  # the redirect page's URL; a watcher's permanent address is page + "#" + key


def load_config(queue_root: Path) -> RedirectConfig | None:
    try:
        raw = json.loads((queue_root / "redirect.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict) or not raw.get("gist") or not raw.get("page"):
        return None
    return RedirectConfig(str(raw["gist"]), str(raw["page"]))


def _gh() -> str | None:
    found = shutil.which("gh")
    return found or (_GH_INSTALLED if Path(_GH_INSTALLED).exists() else None)


def publish(config: RedirectConfig, host: str | None) -> str:
    """Write `host` (None: offline) to the gist; "" on success, else the problem.
    Blocking (a GitHub API call): run it off the event loop."""
    gh = _gh()
    if gh is None:
        return "the GitHub CLI (gh) is not installed"
    body = json.dumps({"files": {GIST_FILE: {"content": json.dumps({"host": host}) + "\n"}}})
    try:
        done = subprocess.run([gh, "api", "-X", "PATCH", f"gists/{config.gist}", "--input", "-", "--silent"],
                              input=body, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=30, creationflags=_NO_WINDOW)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"gh failed: {exc}"
    return "" if done.returncode == 0 else (done.stderr.strip() or f"gh exited {done.returncode}")[:300]
