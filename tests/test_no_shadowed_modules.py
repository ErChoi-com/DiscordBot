"""No module sits beside a package of the same name.

`import x.foo` loads `foo/` and never `foo.py`, so a `foo.py` left beside a
`foo/` package is dead: it keeps importing cleanly in tools that load it by
path, and an edit to it changes nothing the bot runs. The resumes `structured`
split left exactly this pair behind until 2026-12-07.
"""
from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def _shadowed() -> list[str]:
    found = []
    for top in ("src", "scripts", "tests"):
        for module in (_ROOT / top).rglob("*.py"):
            if "__pycache__" not in module.parts and (module.with_suffix("") / "__init__.py").is_file():
                found.append(module.relative_to(_ROOT).as_posix())
    return sorted(found)


def test_every_module_is_the_one_python_imports():
    assert _shadowed() == []
