"""[tool.code_quality] in pyproject.toml, read into one frozen Config."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from quality.rules import rule_matches

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    """Every default leaves a project-specific rule off."""

    root: Path
    baseline: Path
    python_roots: tuple[str, ...] = ("src", "scripts", "tests")
    test_roots: tuple[str, ...] = ("tests",)
    hygiene_exclude: tuple[str, ...] = ()
    zero_tolerance: tuple[str, ...] = ()
    # [layers]
    layer_root: str = "src"
    layers: tuple[tuple[str, ...], ...] = ()
    forbidden_imports: tuple[str, ...] = ()
    # [design]
    design_roots: tuple[str, ...] = ("src", "scripts")
    shared_state_roots: tuple[str, ...] = ()
    module_line_soft_limit: int = 1500
    module_line_step: int = 500
    function_line_limit: int = 200
    # [dead_code]
    dead_code_roots: tuple[str, ...] = ("src", "scripts")
    dead_code_min_confidence: int = 60
    dead_code_ignore_decorators: tuple[str, ...] = ()
    dead_code_ignore_names: tuple[str, ...] = ()
    dead_code_whitelist: str = ""
    # [invariants]
    read_only_databases: tuple[str, ...] = ()
    read_only_exempt_roots: tuple[str, ...] = ()
    tool_decorator: str = ""
    tool_format_default: str = ""
    tool_format_param: str = "format"
    tail_only_names: str = ""

    def layer_rank(self) -> dict[str, int]:
        return {name: rank for rank, names in enumerate(self.layers) for name in names}

    def is_zero_tolerance(self, rule: str) -> bool:
        return any(rule_matches(rule, entry) for entry in self.zero_tolerance)


# (table, key in the table) -> Config field. Top-level keys use table "".
_KEYS = {
    ("", "python_roots"): "python_roots",
    ("", "test_roots"): "test_roots",
    ("", "hygiene_exclude"): "hygiene_exclude",
    ("", "zero_tolerance"): "zero_tolerance",
    ("layers", "root"): "layer_root",
    ("layers", "forbidden_imports"): "forbidden_imports",
    ("design", "roots"): "design_roots",
    ("design", "shared_state_roots"): "shared_state_roots",
    ("design", "module_line_soft_limit"): "module_line_soft_limit",
    ("design", "module_line_step"): "module_line_step",
    ("design", "function_line_limit"): "function_line_limit",
    ("dead_code", "roots"): "dead_code_roots",
    ("dead_code", "min_confidence"): "dead_code_min_confidence",
    ("dead_code", "ignore_decorators"): "dead_code_ignore_decorators",
    ("dead_code", "ignore_names"): "dead_code_ignore_names",
    ("dead_code", "whitelist"): "dead_code_whitelist",
    ("invariants", "read_only_databases"): "read_only_databases",
    ("invariants", "read_only_exempt_roots"): "read_only_exempt_roots",
    ("invariants", "tool_decorator"): "tool_decorator",
    ("invariants", "tool_format_default"): "tool_format_default",
    ("invariants", "tool_format_param"): "tool_format_param",
    ("invariants", "tail_only_names"): "tail_only_names",
}
# Path-like settings lose a trailing slash so "src/" and "src" mean the same.
_PATH_FIELDS = frozenset({
    "python_roots", "test_roots", "hygiene_exclude", "layer_root", "design_roots", "shared_state_roots",
    "dead_code_roots", "read_only_exempt_roots",
})


def _coerce(name: str, value: Any, default: Any) -> Any:
    if isinstance(default, tuple):
        items = tuple(str(v) for v in value)
        return tuple(v.strip("/") for v in items) if name in _PATH_FIELDS else items
    if isinstance(default, str) and name in _PATH_FIELDS:
        return str(value).strip("/")
    return type(default)(value)


def load_config(root: Path = ROOT) -> Config:
    pyproject = root / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8")) if pyproject.is_file() else {}
    top = data.get("tool", {}).get("code_quality", {})
    defaults = {f.name: f.default for f in fields(Config) if f.name not in ("root", "baseline")}
    values: dict[str, Any] = {}
    for (table, key), name in _KEYS.items():
        section = top if not table else top.get(table, {})
        if key in section:
            values[name] = _coerce(name, section[key], defaults[name])
    layers = top.get("layers", {}).get("order")
    if layers is not None:
        values["layers"] = tuple(tuple(str(n) for n in group) for group in layers)
    return Config(root=root, baseline=root / top.get("baseline", "quality_baseline.json"), **values)
