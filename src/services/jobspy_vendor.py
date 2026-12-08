"""Where the bot's JobSpy lives, and the lines every JobSpy program starts with.

The job boards come from vendor/JobSpy, a clone of upstream python-jobspy
(github.com/speedyapply/JobSpy). scripts/sync_jobspy.py clones it when it is missing
and fast-forwards it to upstream's main on every launch, the way
scripts/sync_ats_companies.py keeps data/ats_companies current. It is gitignored for
the same reason: it carries its own history.

It runs only in the JobSpy interpreter, never in the bot's own: .venv-jobspy
on a host (scripts/sync_jobspy.py creates it), /opt/jobspy in the image, or whatever
JOBSPY_PYTHON_EXE names. Its dependencies are pinned in requirements-jobspy.txt.

Light on purpose: scripts/sync_jobspy.py imports this before the bot starts, so it
must not pull in job_service.
"""
from __future__ import annotations

from pathlib import Path

from services import platform_support

ROOT = Path(__file__).resolve().parents[2]
REPO_URL = "https://github.com/speedyapply/JobSpy"
REPO_BRANCH = "main"
REPO_DIR = ROOT / "vendor" / "JobSpy"
VENV_DIR = ROOT / ".venv-jobspy"
MISSING = "vendored jobspy not loaded"


def venv_python() -> Path:
    """The interpreter inside .venv-jobspy, whether or not it exists yet."""
    if platform_support.is_windows():
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def import_prelude() -> str:
    """The first lines of every program that imports jobspy.

    The clone goes first on sys.path, and the program exits 1 if some other
    jobspy was loaded instead. The host's Python 3.11 still has pip's
    python-jobspy 1.1.82, whose LinkedIn pager skips results 20-29 and 40-59.
    """
    return (
        "import sys as _sys\n"
        f"_jobspy_repo={str(REPO_DIR)!r}\n"
        "_sys.path.insert(0, _jobspy_repo)\n"
        "import jobspy as _jobspy\n"
        "if not str(_jobspy.__file__).startswith(_jobspy_repo):\n"
        f"    _sys.exit({MISSING!r} + ': ' + str(_jobspy.__file__))\n"
    )
