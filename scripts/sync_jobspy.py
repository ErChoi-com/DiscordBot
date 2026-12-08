"""Keep vendor/JobSpy, the job boards the bot runs, a current clone of upstream.

vendor/JobSpy is a git clone of github.com/speedyapply/JobSpy, gitignored like
data/ats_companies because it carries its own history. run.py and run.bat run
this before every start, beside scripts/sync_ats_companies.py:

- No clone yet: clone upstream's main.
- A clone: fetch main and fast-forward to it. Only a fast-forward. A commit
  made inside the clone is never rebased or dropped; the clone stays where it
  is, and this says so.
- Install what upstream declares. Upstream lists JobSpy's dependencies in its
  pyproject.toml, in the same commit as the code that needs them. When an
  update changes that list, or jobspy does not import, pip installs the list
  into .venv-jobspy. Only what is missing or too old is installed; the pins in
  requirements-jobspy.txt stay wherever they already satisfy it.
- Then import jobspy in the JobSpy interpreter. When the new code still does
  not import, go back to the commit that did. A bad upstream push then costs
  the update, not every board.

The JobSpy interpreter is JOBSPY_PYTHON_EXE when that is set (the image sets
/opt/jobspy). Otherwise it is .venv-jobspy, which this creates from
requirements-jobspy.txt when it is missing. Only .venv-jobspy is installed
into: an interpreter named by JOBSPY_PYTHON_EXE belongs to whoever set it, so
this names what upstream declares and leaves the installing to them.

Never fatal: the bot starts with whatever checkout is on disk. The exit code
says whether this run left JobSpy current and importable.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

from services import jobspy_vendor, platform_support  # noqa: E402  (needs the path insert above)

REPO_DIR = jobspy_vendor.REPO_DIR
REQUIREMENTS = BASE_DIR / "requirements-jobspy.txt"
GIT_TIMEOUT_SECONDS = 120
IMPORT_TIMEOUT_SECONDS = 60
VENV_TIMEOUT_SECONDS = 900
# What a new .venv-jobspy is built from on Windows: the 3.11 JobSpy has run
# under on this host all along. Upstream needs 3.10 or later.
WINDOWS_VENV_BASE = ("py", "-3.11")


def _run(cmd: list[str], cwd: Path | None = None,
         timeout: int = GIT_TIMEOUT_SECONDS) -> subprocess.CompletedProcess:
    """Every child goes through here: captured, bounded and windowless.

    A child that cannot start or runs out of time comes back as exit 1 with
    the reason as its stderr, so callers handle one shape.
    """
    try:
        return subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
            check=False, **platform_support.no_window_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(cmd, 1, "", str(exc))


def _git(*args: str) -> subprocess.CompletedProcess:
    return _run(["git", *args], cwd=REPO_DIR)


def _last_line(text: str) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1] if lines else "no detail"


def _clone() -> bool:
    """Clone upstream into vendor/JobSpy.

    A vendor/JobSpy that exists without .git is left alone rather than
    cleared: unlike data/ats_companies, it could hold someone's edits.
    """
    if REPO_DIR.exists():
        print(f"[jobspy-sync] {REPO_DIR} exists but is not a git clone; leaving it as it is",
              file=sys.stderr)
        return False
    print(f"[jobspy-sync] vendor/JobSpy missing, cloning {jobspy_vendor.REPO_URL}")
    REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
    result = _run(["git", "clone", "--branch", jobspy_vendor.REPO_BRANCH,
                   jobspy_vendor.REPO_URL, str(REPO_DIR)])
    if result.returncode != 0:
        print(f"[jobspy-sync] Clone failed: {_last_line(result.stderr)}", file=sys.stderr)
        print("[jobspy-sync] LinkedIn, Indeed, Google and the other JobSpy boards "
              "will find nothing until this succeeds.", file=sys.stderr)
        return False
    return True


def _head() -> str:
    result = _git("rev-parse", "HEAD")
    return result.stdout.strip() if result.returncode == 0 else ""


def _interpreter() -> Path | None:
    """The JobSpy interpreter, creating .venv-jobspy when there is none."""
    configured = os.getenv("JOBSPY_PYTHON_EXE")
    if configured:
        path = Path(configured).expanduser()
        if path.exists():
            return path
        print(f"[jobspy-sync] JOBSPY_PYTHON_EXE names {path}, which does not exist",
              file=sys.stderr)
        return None
    python = jobspy_vendor.venv_python()
    if python.exists():
        return python
    return _make_venv(python)


def _make_venv(python: Path) -> Path | None:
    base = list(WINDOWS_VENV_BASE) if platform_support.is_windows() else [sys.executable]
    print(f"[jobspy-sync] creating {jobspy_vendor.VENV_DIR} from {' '.join(base)}")
    steps = (
        [*base, "-m", "venv", str(jobspy_vendor.VENV_DIR)],
        [str(python), "-m", "pip", "install", "--disable-pip-version-check", "-q",
         "-r", str(REQUIREMENTS)],
    )
    for step in steps:
        result = _run(step, timeout=VENV_TIMEOUT_SECONDS)
        if result.returncode != 0:
            print(f"[jobspy-sync] {step[0]} {step[1]} {step[2]} failed: "
                  f"{_last_line(result.stderr)}", file=sys.stderr)
            # Half a venv would pass the exists() check above on every later
            # start and never be finished, so it goes.
            shutil.rmtree(jobspy_vendor.VENV_DIR, ignore_errors=True)
            return None
    return python


def _import_error(python: Path) -> str:
    """Why `python` cannot import vendor/JobSpy, or "" when it can."""
    code = jobspy_vendor.import_prelude() + "from jobspy import Site, scrape_jobs\n"
    result = _run([str(python), "-c", code], timeout=IMPORT_TIMEOUT_SECONDS)
    return "" if result.returncode == 0 else _last_line(result.stderr)


def _declared_dependencies(rev: str = "HEAD") -> list[str]:
    """[project].dependencies in upstream's pyproject.toml at `rev`, or [] when
    that commit has none this can read."""
    shown = _git("show", f"{rev}:pyproject.toml")
    if shown.returncode != 0:
        return []
    try:
        deps = tomllib.loads(shown.stdout).get("project", {}).get("dependencies", [])
    except (tomllib.TOMLDecodeError, AttributeError):
        return []
    return [dep for dep in deps if isinstance(dep, str)] if isinstance(deps, list) else []


def _install_declared(python: Path) -> None:
    """pip install what HEAD declares into .venv-jobspy, and only there."""
    deps = _declared_dependencies()
    if not deps:
        return
    if python != jobspy_vendor.venv_python():
        print(f"[jobspy-sync] Not installing into {python}, which JOBSPY_PYTHON_EXE names. "
              f"Upstream declares: {' '.join(deps)}", file=sys.stderr)
        return
    print(f"[jobspy-sync] installing what upstream declares: {' '.join(deps)}")
    result = _run([str(python), "-m", "pip", "install", "--disable-pip-version-check", "-q",
                   *deps], timeout=VENV_TIMEOUT_SECONDS)
    if result.returncode != 0:
        print(f"[jobspy-sync] pip install failed: {_last_line(result.stderr)}", file=sys.stderr)


def _import_with_dependencies(python: Path, moved: tuple[str, str] | None) -> str:
    """_import_error, after installing what upstream declares when the update
    changed that list, or when jobspy does not import for want of it.

    The second case is a venv built from requirements-jobspy.txt after upstream
    gained a dependency, or one whose last install failed. Both install at
    most once per run.
    """
    changed = (moved is not None and moved[0] != moved[1]
               and _declared_dependencies(moved[0]) != _declared_dependencies(moved[1]))
    if changed:
        _install_declared(python)
    error = _import_error(python)
    if error and not changed:
        _install_declared(python)
        error = _import_error(python)
    return error


def _update() -> tuple[str, str] | None:
    """Fast-forward to upstream. (commit before, commit after), or None."""
    before = _head()
    fetch = _git("fetch", "origin", jobspy_vendor.REPO_BRANCH)
    if fetch.returncode != 0:
        print(f"[jobspy-sync] Fetch failed: {_last_line(fetch.stderr)}", file=sys.stderr)
        return None
    merge = _git("merge", "--ff-only", "FETCH_HEAD")
    if merge.returncode != 0:
        print(f"[jobspy-sync] Not updated: the checkout has commits upstream lacks "
              f"({_last_line(merge.stderr)})", file=sys.stderr)
        return None
    return before, _head()


def main() -> int:
    t_start = time.monotonic()
    if not (REPO_DIR / ".git").exists() and not _clone():
        return 1
    python = _interpreter()

    moved = _update()
    if moved is None:
        status = 1
    else:
        before, after = moved
        if before == after:
            print(f"[jobspy-sync] up to date at {after[:7]}")
        else:
            print(f"[jobspy-sync] updated {before[:7]} -> {after[:7]}")
        status = 0

    if python is None:
        print("[jobspy-sync] No JobSpy interpreter: the JobSpy boards will not run",
              file=sys.stderr)
        return 1
    error = _import_with_dependencies(python, moved)
    if error and moved is not None and moved[0] != moved[1]:
        print(f"[jobspy-sync] {moved[1][:7]} does not import ({error}); "
              f"going back to {moved[0][:7]}", file=sys.stderr)
        # --keep, not --hard: it refuses rather than discard an edit in the clone.
        back = _git("reset", "--keep", moved[0])
        if back.returncode != 0:
            print(f"[jobspy-sync] Could not go back: {_last_line(back.stderr)}", file=sys.stderr)
        error = _import_error(python)
        status = 1
    if error:
        print(f"[jobspy-sync] jobspy does not import in {python}: {error}", file=sys.stderr)
        return 1
    print(f"[jobspy-sync] Done in {time.monotonic() - t_start:.1f}s.")
    return status


if __name__ == "__main__":
    sys.exit(main())
