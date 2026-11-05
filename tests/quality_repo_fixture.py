"""Throwaway git repositories for the scripts/quality tests.

Each test writes the exact bytes it means to check, so line endings,
byte-order marks and invisible characters reach the checker unchanged.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality.config import Config, load_config  # noqa: E402


def make_repo(root: Path, files: dict[str, str | bytes], config: str = "", git: bool = True) -> Config:
    """Write files (str as UTF-8, bytes as-is) and a pyproject with this [tool.code_quality] body."""
    for rel, body in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body if isinstance(body, bytes) else body.encode("utf-8"))
    # Tests write sub-tables as [layers]; in pyproject they nest under the tool table.
    body = re.sub(r"(?m)^\[(\w+)\]", r"[tool.code_quality.\1]", config)
    (root / "pyproject.toml").write_bytes(("[tool.code_quality]\n" + body).encode("utf-8"))
    if git:
        # autocrlf off so the index holds exactly the bytes written above.
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "-c", "core.autocrlf=false", "add", "-A"], cwd=root, check=True)
    return load_config(root)


def rules_of(findings) -> list[tuple[str, str, int]]:
    return sorted((f.rule, f.path, f.line) for f in findings)
