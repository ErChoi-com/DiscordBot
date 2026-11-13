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
    # [tool.mypy] files: what mypy checks, and so what the baseline's QT counts cover.
    type_roots: tuple[str, ...] = ("src",)
    # [types] mypy error codes that ask for an annotation rather than report a defect.
    type_ignore_codes: tuple[str, ...] = ("var-annotated",)
    # [concurrency] Generic defaults; a project adds its own blocking calls and executors.
    concurrency_roots: tuple[str, ...] = ()   # () = python_roots less test_roots
    lock_name_pattern: str = r"(?i)(?:^|[._])(?:\w+_)?(?:r?lock|mutex)$"
    locked_suffix: str = r"_locked$"
    blocking_calls: tuple[str, ...] = (
        "time.sleep", "os.system", "input", "socket.create_connection", "urllib.request.urlopen",
        "subprocess.run", "subprocess.call", "subprocess.check_call", "subprocess.check_output",
        "requests.get", "requests.post", "requests.put", "requests.patch", "requests.delete",
        "requests.head", "requests.request", "httpx.get", "httpx.post", "httpx.request",
    )
    async_blocking_calls: tuple[str, ...] = ()
    executor_factories: tuple[str, ...] = (
        "concurrent.futures.ThreadPoolExecutor", "concurrent.futures.ProcessPoolExecutor",
        "multiprocessing.pool.ThreadPool", "multiprocessing.Pool",
    )
    # [flow]
    flow_roots: tuple[str, ...] = ()          # () = python_roots less test_roots
    # What the person running the program, or a network peer, controls. The
    # environment is left out: it is the deployer's own configuration in most
    # programs (EDITOR, PATH); extra_sources = ["os.environ", "os.getenv"] adds it.
    taint_sources: tuple[str, ...] = (
        "input", "sys.argv", "sys.stdin",
        "requests.get", "requests.post", "requests.put", "requests.patch", "requests.delete",
        "requests.request", "httpx.get", "httpx.post", "httpx.put", "httpx.patch", "httpx.delete",
        "httpx.request", "*.recv", "*.recvfrom",
    )
    taint_sinks: tuple[str, ...] = (
        "eval", "exec", "os.system", "os.popen", "pickle.loads", "pickle.load", "marshal.loads",
        "yaml.load", "yaml.unsafe_load", "*.execute", "*.executemany", "*.executescript",
        "subprocess.run@shell", "subprocess.call@shell", "subprocess.check_call@shell",
        "subprocess.check_output@shell", "subprocess.Popen@shell",
    )
    taint_sanitizers: tuple[str, ...] = (
        "int", "float", "bool", "len", "shlex.quote", "re.escape", "html.escape", "urllib.parse.quote",
        "os.path.basename", "json.dumps",
    )
    taint_parameters: str = ""
    resource_factories: tuple[str, ...] = (
        "sqlite3.connect", "socket.socket", "socket.create_connection", "subprocess.Popen",
        "concurrent.futures.ThreadPoolExecutor", "concurrent.futures.ProcessPoolExecutor",
        "multiprocessing.Pool", "tempfile.NamedTemporaryFile", "tempfile.TemporaryFile",
        "tempfile.SpooledTemporaryFile", "tempfile.TemporaryDirectory", "urllib.request.urlopen",
        "zipfile.ZipFile", "tarfile.open", "http.client.HTTPConnection", "http.client.HTTPSConnection",
    )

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
    ("types", "ignore_codes"): "type_ignore_codes",
    ("concurrency", "roots"): "concurrency_roots",
    ("concurrency", "lock_name_pattern"): "lock_name_pattern",
    ("concurrency", "locked_suffix"): "locked_suffix",
    ("concurrency", "blocking_calls"): "blocking_calls",
    ("concurrency", "async_blocking_calls"): "async_blocking_calls",
    ("concurrency", "executor_factories"): "executor_factories",
    ("flow", "roots"): "flow_roots",
    ("flow", "sources"): "taint_sources",
    ("flow", "sinks"): "taint_sinks",
    ("flow", "sanitizers"): "taint_sanitizers",
    ("flow", "taint_parameters"): "taint_parameters",
    ("flow", "resource_factories"): "resource_factories",
}
# Lists a project may extend rather than replace: `extra_<key>` adds to the default.
_EXTENDABLE = {
    ("concurrency", "extra_blocking_calls"): "blocking_calls",
    ("concurrency", "extra_async_blocking_calls"): "async_blocking_calls",
    ("concurrency", "extra_executor_factories"): "executor_factories",
    ("types", "extra_ignore_codes"): "type_ignore_codes",
    ("flow", "extra_sources"): "taint_sources",
    ("flow", "extra_sinks"): "taint_sinks",
    ("flow", "extra_sanitizers"): "taint_sanitizers",
    ("flow", "extra_resource_factories"): "resource_factories",
}
# Path-like settings lose a trailing slash so "src/" and "src" mean the same.
_PATH_FIELDS = frozenset({
    "python_roots", "test_roots", "hygiene_exclude", "layer_root", "design_roots", "shared_state_roots",
    "dead_code_roots", "read_only_exempt_roots", "concurrency_roots", "flow_roots",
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
    for (table, key), name in _EXTENDABLE.items():
        extra = top.get(table, {}).get(key)
        if extra:
            values[name] = tuple(values.get(name, defaults[name])) + tuple(str(v) for v in extra)
    layers =top.get("layers", {}).get("order")
    if layers is not None:
        values["layers"] = tuple(tuple(str(n) for n in group) for group in layers)
    mypy_files = data.get("tool", {}).get("mypy", {}).get("files")
    if mypy_files:
        values["type_roots"] = tuple(str(f).strip("/") for f in mypy_files)
    return Config(root=root, baseline=root / top.get("baseline", "quality_baseline.json"), **values)
