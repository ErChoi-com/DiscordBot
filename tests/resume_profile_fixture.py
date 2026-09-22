"""A frozen resume profile for tests that need a real, full-size catalog.

Tests used to read the live profile in src/services/resumes/resumes_cache/,
so every edit to the actual resume (renaming one job) broke dozens of them,
and loading it let the profile auto-sync rewrite the live files mid-run.
They now read tests/fixtures/resume_profile/, a snapshot that only changes
when someone refreshes it on purpose, through a throwaway copy so nothing a
test loads can write back to the snapshot.

The snapshot is personal data and gitignored like resumes_cache/; on a
checkout without it, frozen_profile_dir() returns None and callers skip.
To refresh it after a deliberate profile change, copy template.tex,
baseinfo.txt, structured_config.json and instructions.txt from the live
profile folder into tests/fixtures/resume_profile/ and update the tests
that name its entries.
"""

from __future__ import annotations

import atexit
import shutil
import tempfile
from pathlib import Path

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "resume_profile"

_copy: Path | None = None


def frozen_profile_dir() -> Path | None:
    """A per-process scratch copy of the frozen profile, or None if absent."""
    global _copy
    if not (FIXTURE_DIR / "template.tex").exists():
        return None
    if _copy is None:
        root = Path(tempfile.mkdtemp(prefix="resume_profile_"))
        atexit.register(shutil.rmtree, root, ignore_errors=True)
        _copy = root / "profile"
        shutil.copytree(FIXTURE_DIR, _copy)
    return _copy
