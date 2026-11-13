"""The in-process check families of scripts/quality, run on real files in a temporary repo.

Characters the hygiene rules look for are built with chr() and encode()
so this file does not contain them itself.
"""
from __future__ import annotations

from pathlib import Path

from quality_repo_fixture import make_repo, rules_of

from quality.checks.design import cyclomatic, function_metrics
from quality.runner import collect

ZWSP = chr(0x200B)
MOJIBAKE_E_ACUTE = "é".encode("utf-8").decode("cp1252")


def _run(cfg, family: str):
    result = collect(cfg, [family])
    assert result.ran == [family] and not result.skipped
    return result.findings


# ---------------------------------------------------------------------------
# hygiene
# ---------------------------------------------------------------------------

def test_hygiene_reports_each_byte_level_problem_where_it_is(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {
        "src/latin1.py": b"x = 1\ny = '\xe9'\n",
        "src/bom.py": b"\xef\xbb\xbfx = 1\n",
        "tools/run.ps1": b"\xef\xbb\xbfWrite-Host hi\r\n",
        "src/mixed.py": b"a = 1\r\nb = 2\r\nc = 3\n",
        "src/stored_crlf.txt": b"one\r\ntwo\r\n",
        "src/hidden.py": f"name = 'a{ZWSP}b'\n".encode(),
        "docs/prose.md": f"soft{ZWSP}break\n".encode(),
        "docs/garbled.md": f"line one\ncaf{MOJIBAKE_E_ACUTE}\n".encode(),
    })
    found = rules_of(_run(cfg, "hygiene"))
    assert ("QH001", "src/latin1.py", 2) in found
    assert ("QH002", "src/bom.py", 1) in found
    assert not any(r == "QH002" and p == "tools/run.ps1" for r, p, _ in found), "PowerShell 5.1 needs its BOM"
    assert ("QH003", "src/mixed.py", 3) in found, "the line with the minority ending"
    assert ("QH004", "src/stored_crlf.txt", 1) in found
    assert ("QH004", "src/mixed.py", 1) in found
    assert ("QH005", "src/hidden.py", 1) in found
    assert not any(r == "QH005" and p == "docs/prose.md" for r, p, _ in found), "invisible characters only matter in code"
    assert ("QH006", "docs/garbled.md", 2) in found


def test_clean_files_produce_nothing(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {
        "src/ok.py": "text = 'caf\u00e9 \u2014 na\u00efve'\n",
        "README.md": "# Title\n\nPlain text.\n",
    })
    assert _run(cfg, "hygiene") == []


def test_emoji_and_script_joiners_are_not_invisible_characters(tmp_path: Path) -> None:
    technologist = chr(0x1F468) + chr(0x200D) + chr(0x1F4BB)
    persian = chr(0x0645) + chr(0x06CC) + chr(0x200C) + chr(0x062E) + chr(0x0648) + chr(0x0627) + chr(0x0647) + chr(0x0645)
    cfg = make_repo(tmp_path, {"src/embed.py": f"TITLE = '{technologist} {persian}'\n".encode()})
    assert _run(cfg, "hygiene") == []


def test_hygiene_exclude_and_pragma_silence_findings(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {
        "vendor/upstream.py": b"\xef\xbb\xbfx = 1\n",
        "tests/fixture.py": f"TITLE = 'caf{MOJIBAKE_E_ACUTE}'  # quality: allow QH006\n".encode(),
        "tests/other.py": f"TITLE = 'caf{MOJIBAKE_E_ACUTE}'  # quality: allow QH005\n".encode(),
    }, config='hygiene_exclude = ["vendor"]\n')
    found = rules_of(_run(cfg, "hygiene"))
    assert found == [("QH006", "tests/other.py", 1)], "a pragma waives only the rule it names"


def test_implicit_encoding_calls_are_found_and_explicit_ones_are_not(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {
        "src/io_calls.py": (
            "import subprocess\n"
            "from pathlib import Path\n"
            "p = Path('x')\n"
            "open(p)\n"                                        # 4: text, no encoding
            "open(p, 'rb')\n"                                  # binary
            "open(p, 'w', encoding='utf-8')\n"                 # explicit
            "open(p, mode)\n"                                  # computed mode: unknown
            "p.read_text()\n"                                  # 8
            "p.read_text(encoding='utf-8')\n"
            "p.write_text('hi')\n"                             # 10
            "subprocess.run(['x'], text=True)\n"               # 11
            "subprocess.run(['x'], capture_output=True)\n"     # bytes
            "subprocess.run(['x'], text=True, encoding='utf-8')\n"
            "open(p, **opts)\n"                                # could carry encoding
        ),
        "tests/test_io.py": "open('x')\n",
    })
    found = [(f.rule, f.path, f.line) for f in _run(cfg, "hygiene") if f.rule == "QH007"]
    assert found == [("QH007", "src/io_calls.py", n) for n in (4, 8, 10, 11)]


# ---------------------------------------------------------------------------
# layers
# ---------------------------------------------------------------------------

LAYERS = '[layers]\norder = [["app"], ["services"], ["state", "config"]]\nforbidden_imports = ["vendorlib"]\n'


def test_a_lower_layer_importing_a_higher_one_is_reported(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {
        "src/app.py": "import services.jobs\nfrom state import store\n",
        "src/services/__init__.py": "",
        "src/services/jobs.py": "from state.store import load\nfrom . import helpers\n",
        "src/state/__init__.py": "",
        "src/state/store.py": (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    from services.jobs import Job\n"            # annotations only
            "def load():\n"
            "    from services import jobs\n"                # 5: runs, even nested
            "    return jobs\n"
        ),
        "src/config.py": "import state.store\nimport vendorlib\n",   # peer import is fine
        "scripts/tool.py": "import vendorlib\nimport app\n",        # outside the layered root
    }, config=LAYERS)
    found = rules_of(_run(cfg, "layers"))
    assert found == [("QL001", "src/state/store.py", 5), ("QL002", "src/config.py", 2)]


def test_layers_do_nothing_without_configuration(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {"src/state/store.py": "import services\n"})
    assert _run(cfg, "layers") == []


# ---------------------------------------------------------------------------
# design
# ---------------------------------------------------------------------------

def test_design_sizes_functions_and_shared_state(tmp_path: Path) -> None:
    long_body = "".join(f"    x{i} = {i}\n" for i in range(30))
    cfg = make_repo(tmp_path, {
        "src/big.py": "def long():\n" + long_body + "".join(f"# filler {i}\n" for i in range(60)),
        "src/state.py": (
            "cache = {}\n"                    # 1: written below
            "LIMITS = {}\n"                   # 2: UPPER_CASE, but written below
            "_seen = set()\n"                 # 3: written below
            "_TABLE = {'a': 1}\n"             # read-only lookup
            "names = []\n"                    # only a local of the same name is written
            "__all__ = []\n"
            "def put(k, v):\n    cache[k] = v\n    LIMITS.update({k: v})\n"
            "def mark(x):\n    _seen.add(x)\n    return _TABLE[x]\n"
            "def local():\n    names = []\n    names.append(1)\n    return names\n"
        ),
        "scripts/tool.py": "cache = {}\ndef put(k):\n    cache[k] = 1\n",
    }, config=(
        "[design]\nroots = ['src', 'scripts']\nshared_state_roots = ['src']\n"
        "module_line_soft_limit = 40\nmodule_line_step = 20\nfunction_line_limit = 25\n"
    ))
    findings = _run(cfg, "design")
    by_rule = {(f.rule, f.path, f.line): f for f in findings}
    # 91 lines: 51 over a limit of 40, one count per 20 started.
    assert by_rule[("QD001", "src/big.py", 1)].weight == 3
    assert ("QD002", "src/big.py", 1) in by_rule
    assert sorted(k for k in by_rule if k[0] == "QD003") == [("QD003", "src/state.py", n) for n in (1, 2, 3)]


_GROWTH_SRC = '''\
import collections
import functools


class Watch:
    def __init__(self):
        self._seen = {}                                  # LEAK seen
        self._evicted = {}
        self._table = {}
        self._ring = collections.deque(maxlen=5)
        self._by_kind = collections.defaultdict(list)    # LEAK by_kind
        self._handed = []
        self._reset = []
        self.public = {}
        for k in ("a", "b"):
            self._table[k] = 1

    def note(self, link, kind):
        self._seen[link] = None
        self._evicted[link] = None
        self._ring.append(link)
        self._by_kind[kind].append(link)
        self._handed.append(link)
        self._reset.append(link)
        self.public[link] = 1
        return self._table.get(kind)

    def trim(self):
        self._evicted.pop(next(iter(self._evicted)))
        keep(self._handed)
        self._reset = []

    def count(self):
        return len(self._seen) + sum(len(v) for v in self._by_kind.values())


_memo = {}                                               # LEAK memo
_trimmed = {}
_quiet = {}  # quality: allow QD004 (bounded: two keys)
names = []


def lookup(key):
    if key not in _memo:
        _memo[key] = key.upper()
    _trimmed[key] = 1
    if len(_trimmed) > 10:
        _trimmed.clear()
    _quiet[key] = 1
    return _memo[key]


def local():
    names = []
    names.append(1)
    return names


@functools.cache                                         # LEAK cache
def parse(text):
    return text.split()


@functools.lru_cache(maxsize=128)
def bounded(text):
    return text.split()
'''


def test_growth_reports_containers_that_only_grow_and_nothing_bounded(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {
        "src/watch.py": _GROWTH_SRC,
        # Another module trims .public, which the class alone cannot see.
        "src/user.py": "def clean(w):\n    w.public.clear()\n",
        "scripts/tool.py": "cache = {}\ndef put(k):\n    cache[k] = 1\n",   # a one-shot script
    }, config="[design]\nroots = ['src', 'scripts']\nshared_state_roots = ['src']\n")
    leaks = {i for i, line in enumerate(_GROWTH_SRC.splitlines(), 1) if "# LEAK" in line}
    found = [f for f in _run(cfg, "design") if f.rule == "QD004"]
    assert {(f.path, f.line) for f in found} == {("src/watch.py", n) for n in leaks}
    messages = " | ".join(f.message for f in found)
    assert "self._seen in Watch only grows (note add to it" in messages
    assert "module-level '_memo' only grows (lookup" in messages
    assert "parse has an unbounded cache" in messages
    # A run narrowed to the one file still sees src/user.py trimming .public.
    narrowed = collect(cfg, ["design"], ["src/watch.py"]).findings
    assert {f.line for f in narrowed if f.rule == "QD004"} == leaks


def test_cyclomatic_counts_decisions_like_mccabe() -> None:
    import ast

    tree = ast.parse(
        "def f(a, b):\n"
        "    if a and b:\n"            # if +1, and +1
        "        return [x for x in a if x]\n"   # comprehension +1, its if +1
        "    for i in b:\n"            # +1
        "        try:\n"
        "            pass\n"
        "        except ValueError:\n"  # +1
        "            pass\n"
        "    def inner():\n"           # scored on its own
        "        if a: pass\n"
        "    return 1 if a else 2\n"   # +1
    )
    outer, inner = function_metrics(tree)
    assert (outer.qualname, outer.complexity, outer.args) == ("f", 8, 2)
    assert (inner.qualname, inner.complexity) == ("f.inner", 2)
    assert cyclomatic(tree.body[0]) == 8


# ---------------------------------------------------------------------------
# invariants
# ---------------------------------------------------------------------------

INVARIANTS = (
    "[invariants]\n"
    "read_only_databases = ['jobs.db']\n"
    "read_only_exempt_roots = ['src']\n"
    "tool_decorator = 'mcp.tool'\n"
    "tool_format_default = 'compact'\n"
    "tail_only_names = '(?i)(?<![a-z0-9])logs?(?![a-z0-9])'\n"
)


def test_invariants_check_what_configuration_names(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {
        "scripts/db_tool.py": (
            "import sqlite3\n"
            "DB = 'data/jobs.db'\n"
            "a = sqlite3.connect(DB)\n"                                   # 3: writable
            "b = sqlite3.connect(f'file:{DB}?mode=ro', uri=True)\n"
            "URI = f'file:{DB}?mode=ro'\n"
            "c = sqlite3.connect(URI, uri=True)\n"                        # read-only via the variable
        ),
        "scripts/other_db.py": "import sqlite3\nsqlite3.connect('scratch.db')\n",  # not a guarded database
        "src/bot_store.py": "import sqlite3\nsqlite3.connect('jobs.db')\n",         # the owner may write
        "scripts/server.py": (
            "@mcp.tool()\n"
            "def good(limit: int = 5, format: str = 'compact'): ...\n"
            "@mcp.tool()\n"
            "def loose(format: str = 'compact', **kwargs): ...\n"        # 4: the def line, not the decorator
            "@mcp.tool()\n"
            "def noisy(format: str = 'json'): ...\n"                      # 6
            "@mcp.tool()\n"
            "def bare(limit: int = 5): ...\n"                             # 8
            "def helper(**kwargs): ...\n"                                 # not a tool
        ),
        "scripts/logs_tool.py": (
            "from pathlib import Path\n"
            "LOG_DIR = Path('logs')\n"
            "(LOG_DIR / 'bot.log').read_text(encoding='utf-8')\n"        # 3
            "Path('catalog.json').read_text(encoding='utf-8')\n"         # 'log' inside a word
            "console_log.read_text(encoding='utf-8')\n"                  # 5
        ),
    }, config=INVARIANTS)
    found = rules_of(_run(cfg, "invariants"))
    assert found == [
        ("QI001", "scripts/db_tool.py", 3),
        ("QI002", "scripts/server.py", 4),
        ("QI003", "scripts/server.py", 6),
        ("QI003", "scripts/server.py", 8),
        ("QI004", "scripts/logs_tool.py", 3),
        ("QI004", "scripts/logs_tool.py", 5),
    ]


def test_invariants_do_nothing_without_configuration(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {
        "scripts/x.py": "import sqlite3\nsqlite3.connect('jobs.db')\n@mcp.tool()\ndef t(**kw): ...\n",
    })
    assert _run(cfg, "invariants") == []
