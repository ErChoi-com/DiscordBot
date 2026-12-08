"""sync_jobspy.py keeps vendor/JobSpy a fast-forward of upstream on every start,
and must never leave the bot with a JobSpy that does not import.

These run the real script against real git: a local repository plays upstream,
with a small `jobspy` package in it, and vendor/JobSpy and .venv-jobspy live in
tmp_path. The import probe runs in a real interpreter (this one, through
JOBSPY_PYTHON_EXE), so "does not import" means an actual ImportError.
"""
from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import sync_jobspy  # noqa: E402
from services import jobspy_vendor  # noqa: E402

GOOD = "class Site:\n    pass\n\n\ndef scrape_jobs(**kwargs):\n    return None\n"
# What an upstream push that gained a dependency looks like from here.
BROKEN = "import a_dependency_requirements_jobspy_lacks\n" + GOOD


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def _commit(repo: Path, source: str, message: str) -> str:
    (repo / "jobspy").mkdir(exist_ok=True)
    (repo / "jobspy" / "__init__.py").write_text(source, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _identity(repo: Path) -> None:
    # Test repositories only: a commit needs an author, and a signing setup in
    # the user's global config would otherwise prompt or fail.
    _git(repo, "config", "user.name", "test")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "commit.gpgsign", "false")


@pytest.fixture
def upstream(tmp_path, monkeypatch):
    """A local upstream with one importable commit on main. vendor/JobSpy and
    .venv-jobspy are pointed into tmp_path, and the probe runs in this
    interpreter."""
    origin = tmp_path / "upstream"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    _identity(origin)
    _commit(origin, GOOD, "first")

    clone = tmp_path / "vendor" / "JobSpy"
    monkeypatch.setattr(jobspy_vendor, "REPO_URL", str(origin))
    monkeypatch.setattr(jobspy_vendor, "REPO_DIR", clone)
    monkeypatch.setattr(sync_jobspy, "REPO_DIR", clone)
    monkeypatch.setattr(jobspy_vendor, "VENV_DIR", tmp_path / ".venv-jobspy")
    monkeypatch.setenv("JOBSPY_PYTHON_EXE", sys.executable)
    return origin


def _clone_head(origin: Path) -> str:
    return _git(origin.parent / "vendor" / "JobSpy", "rev-parse", "HEAD")


def test_a_missing_clone_is_cloned(upstream, capsys):
    assert sync_jobspy.main() == 0

    assert _clone_head(upstream) == _git(upstream, "rev-parse", "HEAD")
    out = capsys.readouterr().out
    assert "cloning" in out
    assert "up to date at" in out


def test_a_clone_is_fast_forwarded_to_upstream(upstream, capsys):
    assert sync_jobspy.main() == 0
    first = _clone_head(upstream)
    second = _commit(upstream, GOOD + "\nVERSION = 2\n", "second")
    capsys.readouterr()

    assert sync_jobspy.main() == 0

    assert _clone_head(upstream) == second
    assert f"updated {first[:7]} -> {second[:7]}" in capsys.readouterr().out


def test_an_update_that_does_not_import_is_rolled_back(upstream, capsys):
    assert sync_jobspy.main() == 0
    good = _clone_head(upstream)
    broken = _commit(upstream, BROKEN, "gains a dependency")
    capsys.readouterr()

    assert sync_jobspy.main() == 1

    assert _clone_head(upstream) == good
    err = capsys.readouterr().err
    assert f"{broken[:7]} does not import" in err
    assert "a_dependency_requirements_jobspy_lacks" in err
    assert f"going back to {good[:7]}" in err
    # What is on disk is the commit that imports, not just the ref.
    clone = upstream.parent / "vendor" / "JobSpy"
    assert (clone / "jobspy" / "__init__.py").read_text(encoding="utf-8") == GOOD


def test_the_next_good_push_is_taken_after_a_rollback(upstream):
    assert sync_jobspy.main() == 0
    _commit(upstream, BROKEN, "gains a dependency")
    assert sync_jobspy.main() == 1
    fixed = _commit(upstream, GOOD + "\nVERSION = 3\n", "fixed")

    assert sync_jobspy.main() == 0

    assert _clone_head(upstream) == fixed


def test_a_commit_made_in_the_clone_is_never_dropped(upstream, capsys):
    assert sync_jobspy.main() == 0
    clone = upstream.parent / "vendor" / "JobSpy"
    _identity(clone)
    local = _commit(clone, GOOD + "\nLOCAL = True\n", "local edit")
    _commit(upstream, GOOD + "\nVERSION = 2\n", "upstream moved on")
    capsys.readouterr()

    assert sync_jobspy.main() == 1

    assert _clone_head(upstream) == local
    assert "Not updated: the checkout has commits upstream lacks" in capsys.readouterr().err


def test_a_vendor_dir_that_is_not_a_clone_is_left_alone(upstream, capsys):
    clone = upstream.parent / "vendor" / "JobSpy"
    (clone / "jobspy").mkdir(parents=True)
    (clone / "jobspy" / "__init__.py").write_text("HAND_EDITED = True\n", encoding="utf-8")

    assert sync_jobspy.main() == 1

    assert not (clone / ".git").exists()
    assert (clone / "jobspy" / "__init__.py").read_text(encoding="utf-8") == "HAND_EDITED = True\n"
    assert "is not a git clone; leaving it as it is" in capsys.readouterr().err


def test_an_unreachable_upstream_keeps_the_clone_and_says_so(upstream, capsys):
    assert sync_jobspy.main() == 0
    head = _clone_head(upstream)
    clone = upstream.parent / "vendor" / "JobSpy"
    _git(clone, "remote", "set-url", "origin", str(upstream.parent / "gone"))
    capsys.readouterr()

    assert sync_jobspy.main() == 1

    assert _clone_head(upstream) == head
    assert "Fetch failed:" in capsys.readouterr().err


def test_a_missing_configured_interpreter_is_reported(upstream, monkeypatch, capsys):
    monkeypatch.setenv("JOBSPY_PYTHON_EXE", str(upstream.parent / "no-such-python"))

    assert sync_jobspy.main() == 1

    err = capsys.readouterr().err
    assert "JOBSPY_PYTHON_EXE names" in err
    assert "No JobSpy interpreter" in err
    # The clone still happens: the interpreter can be fixed without it.
    assert _clone_head(upstream) == _git(upstream, "rev-parse", "HEAD")


DEP = "jobspy_sync_testdep"
# jobspy as upstream writes it once it needs DEP.
NEEDS_DEP = f"import {DEP}\n" + GOOD


def _wheel(where: Path, version: str) -> Path:
    """A real, installable wheel of DEP, so pip installs it with no index."""
    where.mkdir(parents=True, exist_ok=True)
    path = where / f"{DEP}-{version}-py3-none-any.whl"
    info = f"{DEP}-{version}.dist-info"
    files = {
        f"{DEP}/__init__.py": f"VERSION = {version!r}\n",
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {DEP}\nVersion: {version}\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record = "".join(f"{name},,\n" for name in files) + f"{info}/RECORD,,\n"
    with zipfile.ZipFile(path, "w") as whl:
        for name, text in {**files, f"{info}/RECORD": record}.items():
            whl.writestr(name, text)
    return path


def _declare(repo: Path, *dependencies: str) -> None:
    """Upstream's pyproject.toml, declaring `dependencies` (staged, not committed)."""
    listed = ", ".join(f'"{dep}"' for dep in dependencies)
    (repo / "pyproject.toml").write_text(
        f'[project]\nname = "python-jobspy"\ndependencies = [{listed}]\n', encoding="utf-8")


@pytest.fixture
def owned_venv(upstream, monkeypatch):
    """No JOBSPY_PYTHON_EXE, so the sync builds and owns a real .venv-jobspy.
    It is built from an empty requirements file, as a venv built from
    requirements-jobspy.txt before upstream gained DEP would be."""
    monkeypatch.delenv("JOBSPY_PYTHON_EXE")
    monkeypatch.setattr(sync_jobspy, "WINDOWS_VENV_BASE", (sys.executable,))
    empty = upstream.parent / "requirements-jobspy.txt"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setattr(sync_jobspy, "REQUIREMENTS", empty)
    return upstream


def _venv_has(version: str | None) -> bool:
    """Whether .venv-jobspy imports DEP at `version` (None: does not import it)."""
    probe = f"import {DEP}; print({DEP}.VERSION)"
    done = subprocess.run([str(jobspy_vendor.venv_python()), "-c", probe],
                          capture_output=True, text=True)
    return done.stdout.strip() == version if version else done.returncode != 0


def test_a_new_venv_gets_what_upstream_declares(owned_venv, capsys):
    wheel = _wheel(owned_venv.parent / "wheels", "1.0")
    _declare(owned_venv, f"{DEP} @ {wheel.as_uri()}")
    _commit(owned_venv, NEEDS_DEP, "needs a dependency from the start")

    assert sync_jobspy.main() == 0

    assert _venv_has("1.0")
    assert "installing what upstream declares" in capsys.readouterr().out


def test_an_update_that_changes_what_upstream_declares_installs_it(owned_venv, capsys):
    # The old version still imports, so only the changed list can bring in
    # the new one: the case an import check alone would miss.
    wheels = owned_venv.parent / "wheels"
    _declare(owned_venv, f"{DEP} @ {_wheel(wheels, '1.0').as_uri()}")
    _commit(owned_venv, NEEDS_DEP, "needs a dependency")
    assert sync_jobspy.main() == 0
    assert _venv_has("1.0")
    _declare(owned_venv, f"{DEP} @ {_wheel(wheels, '2.0').as_uri()}")
    bumped = _commit(owned_venv, NEEDS_DEP + "\nVERSION = 2\n", "needs a newer one")
    capsys.readouterr()

    assert sync_jobspy.main() == 0

    assert _clone_head(owned_venv) == bumped
    assert _venv_has("2.0")


def test_a_declared_dependency_pip_cannot_install_still_rolls_back(owned_venv, capsys):
    assert sync_jobspy.main() == 0
    good = _clone_head(owned_venv)
    _declare(owned_venv, f"{DEP} @ {(owned_venv.parent / 'no-such.whl').as_uri()}")
    _commit(owned_venv, NEEDS_DEP, "needs a dependency nobody can install")
    capsys.readouterr()

    assert sync_jobspy.main() == 1

    assert _clone_head(owned_venv) == good
    err = capsys.readouterr().err
    assert "pip install failed" in err
    assert f"going back to {good[:7]}" in err


def test_a_configured_interpreter_is_never_installed_into(upstream, capsys):
    # JOBSPY_PYTHON_EXE is this interpreter: an install here would land in the
    # test run's own environment. The declared wheel does not exist, so even a
    # wrong install could not change it.
    assert sync_jobspy.main() == 0
    good = _clone_head(upstream)
    _declare(upstream, f"{DEP} @ {(upstream.parent / 'no-such.whl').as_uri()}")
    _commit(upstream, NEEDS_DEP, "needs a dependency")
    capsys.readouterr()

    assert sync_jobspy.main() == 1

    assert _clone_head(upstream) == good
    captured = capsys.readouterr()
    assert f"Not installing into {sys.executable}" in captured.err
    assert DEP in captured.err
    assert "installing what upstream declares" not in captured.out


def test_a_venv_that_fails_to_build_is_removed(upstream, monkeypatch, capsys):
    # Without JOBSPY_PYTHON_EXE the sync builds .venv-jobspy. When pip fails,
    # half a venv would pass the exists() check on every later start and never
    # be finished, so it has to go. The venv is real; the requirements file is
    # one pip cannot open, so nothing is downloaded.
    monkeypatch.delenv("JOBSPY_PYTHON_EXE")
    monkeypatch.setattr(sync_jobspy, "WINDOWS_VENV_BASE", (sys.executable,))
    monkeypatch.setattr(sync_jobspy, "REQUIREMENTS", upstream.parent / "missing-requirements.txt")

    assert sync_jobspy.main() == 1

    assert not jobspy_vendor.VENV_DIR.exists()
    err = capsys.readouterr().err
    assert "-m pip failed" in err
    assert "No JobSpy interpreter" in err
