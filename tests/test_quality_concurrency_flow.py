"""The concurrency (QC) and flow (QF) families, the ratchet carrying ceilings for moved code,
and a crashing checker never reading as clean.

Every fixture marks the lines a rule must report with a trailing tag (`# QC001`)
and holds the near misses each rule must stay quiet on, so a test fails both
when a finding goes missing and when a false one appears.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from quality_repo_fixture import make_repo

from quality.checks import concurrency
from quality.cli import main
from quality.runner import collect

_CONC = '''\
import asyncio
import queue
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, wait

_lock = threading.Lock()
_other = threading.Lock()
_cv = threading.Condition(_lock)
_cache = {}
_db = sqlite3.connect(":memory:", check_same_thread=False)
_pool = ThreadPoolExecutor(4)
_worker = threading.Thread(target=print)
_start_lock = threading.Lock()
_registry = {}
_count = 0


def put(key, value):
    with _lock:
        _cache[key] = value


def _purge_locked(key):
    _cache.pop(key, None)


def _drop(key):
    _cache.pop(key, None)


def purge(key):
    with _lock:
        _drop(key)
        _purge_locked(key)


def clear():
    _cache.clear()  # QC001


def snapshot():
    with _lock:
        return _cache  # QC006


def copy():
    with _lock:
        return dict(_cache)


def slow():
    with _lock:
        time.sleep(1)  # QC002


def manual():
    _lock.acquire()
    try:
        time.sleep(1)  # QC002
    finally:
        _lock.release()
    time.sleep(1)


def private_query(path):
    with _lock:
        conn = sqlite3.connect(path)
        conn.execute("select 1")  # QC002
        conn.close()


def shared_query():
    with _lock:
        return _db.execute("select 1").fetchall()


def joins():
    t = threading.Thread(target=slow)
    t.start()
    t.join()  # its own thread, started right here
    _worker.join()  # QC003
    _worker.join(5)
    return ", ".join(["a", "b"])


def finished(items):
    futures = [_pool.submit(len, i) for i in items]
    for f in as_completed(futures):
        f.result()
    done, _pending = wait(futures)
    for f in done:
        f.result()
    return _pool.submit(len, items).result()  # QC003


def consumer():
    q = queue.Queue()
    while True:
        q.get()
    q.get()  # QC003


def waiter():
    with _cv:
        while not _cache:
            _cv.wait()


def ab():
    with _lock:
        with _other:  # QC004
            pass


def ba():
    with _other:
        with _lock:  # QC004
            pass


def _inner():
    with _lock:  # QC004
        pass


def outer():
    with _lock:
        _inner()


def _task(x):
    return _pool.submit(len, x).result(timeout=1)  # QC005


def fan(xs):
    return _pool.submit(_task, xs)


async def handler(items):
    f = _pool.submit(len, items)
    await asyncio.sleep(0)
    return f.result(timeout=1)  # QC007


def _seed():
    _registry["boot"] = 1  # import-time set-up: no other thread exists yet


_seed()


def register(name):
    global _count
    with _lock:
        _registry[name] = 1
        _count += 1


def bump():
    global _count
    _count += 1  # QC001


def reset():
    global _count
    _count = 0  # one store of a new value: nothing to lose


def start_once():
    with _start_lock:
        time.sleep(1)  # the lock's one section: waiting behind it is its job


def poll():
    with _lock:
        time.sleep(0)


def transfer(lock, other_lock):
    with lock:
        with other_lock:
            pass


def transfer_back(other_lock, lock):
    with other_lock:
        with lock:  # parameters: any caller's locks, not the same two
            pass


async def settled():
    f = _pool.submit(len, "x")
    await asyncio.wrap_future(f)
    g = _pool.submit(len, "y")
    if g.done():
        g.result()
    return f.result()


class Store:
    def __init__(self):
        self._lock = threading.RLock()
        self.items = {}
        self._fill()

    def _fill(self):
        self.items["seed"] = 1  # only __init__ calls it

    def reload(self, payload):
        with self._lock:
            self.items = dict(payload)

    def set(self, key, value):
        self.items[key] = value  # QC001

    def nested(self):
        with self._lock:
            with self._lock:
                return len(self.items)
'''

_FLOW = '''\
import atexit
import io
import os
import pickle
import requests
import shlex
import sqlite3
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

_pool = ThreadPoolExecutor(2)


def _command():
    return requests.get("https://example.com/cmd", timeout=5).text


def run_it():
    cmd = _command()
    subprocess.run(cmd, shell=True)  # QF001
    subprocess.run(["ls", cmd])
    subprocess.run(shlex.quote(cmd), shell=True)


def from_argv(db):
    name = sys.argv[1]
    query = f"SELECT * FROM t WHERE name = '{name}'"
    db.execute(query)  # QF001
    db.execute("SELECT * FROM t WHERE name = ?", (name,))
    limit = int(sys.argv[2])
    db.execute(f"SELECT * FROM t LIMIT {limit}")


def boxed(blob):
    parts = []
    parts.append(input())
    pickle.loads(parts[0])  # QF001
    pickle.loads(blob)


def handler(message):
    eval(message)  # PARAM


def leaks(path):
    conn = sqlite3.connect(path)  # QF002
    return conn.execute("select 1").fetchall()


def happy_path_only(path):
    conn = sqlite3.connect(path)  # QF002
    rows = conn.execute("select 1").fetchall()
    conn.close()
    return rows


def inline(path):
    return sqlite3.connect(path).execute("select 1").fetchall()  # QF002


def dropped():
    ThreadPoolExecutor(2)  # QF002


def safe(path):
    conn = sqlite3.connect(path)
    try:
        return conn.execute("select 1").fetchall()
    finally:
        conn.close()


def managed(path):
    with sqlite3.connect(path) as conn:
        return conn.execute("select 1").fetchall()


def handed_over(path):
    return sqlite3.connect(path)


def wrapped(path):
    bundle = zipfile.ZipFile(path)
    return io.TextIOWrapper(bundle.open("a.txt"), encoding="utf-8")


def reassigned():
    cmd = input()
    cmd = "ls"
    os.system(cmd)


def one_arm(flag):
    cmd = input()
    if flag:
        cmd = "ls"
    os.system(cmd)  # QF001


def later_line():
    os.system(cmd)
    cmd = input()


def loop_carry():
    cmd = "ls"
    for _ in range(3):
        os.system(cmd)  # QF001
        cmd = input()


def from_env(path):
    editor = os.environ.get("EDITOR", "vi")
    subprocess.run(f"{editor} {path}", shell=True)  # ENV


def closed_at_exit(path):
    conn = sqlite3.connect(path)
    atexit.register(conn.close)
    return conn.execute("select 1").fetchall()


def spawn(cmd):
    subprocess.Popen(cmd, start_new_session=True)


def waited(cmd):
    proc = subprocess.Popen(cmd)
    print(cmd)
    proc.wait()


class Owner:
    def __init__(self, path):
        self.conn = sqlite3.connect(path)
'''


def _tagged(source: str, tag: str) -> set[int]:
    return {i for i, line in enumerate(source.splitlines(), 1) if re.search(rf"# {tag}\b", line)}


def _found(cfg, family: str) -> list:
    result = collect(cfg, [family])
    assert result.ran == [family] and not result.skipped, result.skipped
    return result.findings


# ---------------------------------------------------------------------------
# concurrency
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rule", ["QC001", "QC002", "QC003", "QC004", "QC005", "QC006", "QC007"])
def test_each_concurrency_rule_reports_exactly_its_tagged_lines(tmp_path: Path, rule: str) -> None:
    cfg = make_repo(tmp_path, {"src/conc.py": _CONC})
    lines = {f.line for f in _found(cfg, "concurrency") if f.rule == rule}
    assert lines == _tagged(_CONC, rule)


def test_concurrency_messages_name_the_lock_and_the_other_side(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {"src/conc.py": _CONC})
    text = {f.line: f.message for f in _found(cfg, "concurrency")}
    clear = _tagged(_CONC, "QC001")
    assert any("_cache changed in clear() with no lock; it is changed under _lock" in text[n] for n in clear)
    assert any("Store.items changed in set() with no lock; it is changed under Store._lock" in text[n] for n in clear)
    assert any("_inner" not in text[n] and "already held" in text[n] for n in _tagged(_CONC, "QC004"))
    assert any("takes _other while holding _lock" in text[n] for n in _tagged(_CONC, "QC004"))
    (pool_line,) = _tagged(_CONC, "QC005")
    assert "_task() runs on _pool and waits for work it queued on _pool" in text[pool_line]


def test_the_lock_name_pattern_covers_locks_passed_in_and_can_be_turned_off(tmp_path: Path) -> None:
    src = (
        "import time\n"
        "def work(state_lock, items):\n"
        "    with state_lock:\n"
        "        time.sleep(1)\n"
        "        items.append(1)\n"
    )
    cfg = make_repo(tmp_path, {"src/w.py": src})
    assert [(f.rule, f.line) for f in _found(cfg, "concurrency")] == [("QC002", 4)]
    off = make_repo(tmp_path / "off", {"src/w.py": src}, config='[concurrency]\nlock_name_pattern = ""\n')
    assert _found(off, "concurrency") == []


def test_project_blocking_calls_extend_the_defaults(tmp_path: Path) -> None:
    src = (
        "import threading\n"
        "import time\n"
        "from client import fetch\n"
        "_lock = threading.Lock()\n"
        "def a():\n"
        "    with _lock:\n"
        "        fetch('x')\n"
        "        time.sleep(1)\n"
        "async def b():\n"
        "    fetch('y')\n"
        "def c():\n"  # a second section: the lock is shared, not one job's
        "    with _lock:\n"
        "        pass\n"
    )
    plain = make_repo(tmp_path / "plain", {"src/m.py": src})
    assert [(f.rule, f.line) for f in _found(plain, "concurrency")] == [("QC002", 8)]
    cfg = make_repo(tmp_path / "cfg", {"src/m.py": src}, config=(
        "[concurrency]\nextra_blocking_calls = ['client.fetch']\nextra_async_blocking_calls = ['client.fetch']\n"))
    assert sorted((f.rule, f.line) for f in _found(cfg, "concurrency")) == [
        ("QC002", 7), ("QC002", 8), ("QC007", 10)]


def test_tests_are_not_checked_for_concurrency(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {"src/conc.py": "x = 1\n", "tests/test_conc.py": _CONC})
    assert _found(cfg, "concurrency") == []


def test_check_module_is_pure_and_repeatable() -> None:
    import ast
    settings = concurrency.Settings(r"(?i)lock$", "_locked$", ("time.sleep",), (),
                                    ("concurrent.futures.ThreadPoolExecutor",))
    tree = ast.parse(_CONC)
    first = sorted(concurrency.check_module(tree, settings))
    assert first == sorted(concurrency.check_module(tree, settings))
    assert first


# ---------------------------------------------------------------------------
# flow
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rule", ["QF001", "QF002"])
def test_each_flow_rule_reports_exactly_its_tagged_lines(tmp_path: Path, rule: str) -> None:
    cfg = make_repo(tmp_path, {"src/flow.py": _FLOW})
    lines = {f.line for f in _found(cfg, "flow") if f.rule == rule}
    assert lines == _tagged(_FLOW, rule)


def test_taint_messages_say_where_the_data_came_from(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {"src/flow.py": _FLOW})
    text = {f.line: f.message for f in _found(cfg, "flow") if f.rule == "QF001"}
    first, sql, boxed, *_ = sorted(_tagged(_FLOW, "QF001"))
    assert text[first].startswith("subprocess.run() gets data from _command()")
    assert "requests.get" in text[first]
    assert "sys.argv" in text[sql]
    assert "input()" in text[boxed]


def test_the_environment_is_a_source_only_when_a_project_says_so(tmp_path: Path) -> None:
    plain = make_repo(tmp_path / "plain", {"src/flow.py": _FLOW})
    assert {f.line for f in _found(plain, "flow") if f.rule == "QF001"} == _tagged(_FLOW, "QF001")
    cfg = make_repo(tmp_path / "env", {"src/flow.py": _FLOW}, config='[flow]\nextra_sources = ["os.environ"]\n')
    lines = {f.line for f in _found(cfg, "flow") if f.rule == "QF001"}
    assert lines == _tagged(_FLOW, "QF001") | _tagged(_FLOW, "ENV")


def test_tainted_parameters_are_a_project_setting(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {"src/flow.py": _FLOW}, config='[flow]\ntaint_parameters = "^message$"\n')
    lines = {f.line for f in _found(cfg, "flow") if f.rule == "QF001"}
    assert lines == _tagged(_FLOW, "QF001") | _tagged(_FLOW, "PARAM")


def test_resource_messages_tell_never_from_happy_path(tmp_path: Path) -> None:
    cfg = make_repo(tmp_path, {"src/flow.py": _FLOW})
    text = {f.line: f.message for f in _found(cfg, "flow") if f.rule == "QF002"}
    leak, happy, inline, dropped = sorted(_tagged(_FLOW, "QF002"))
    assert text[leak].endswith("is never closed")
    assert "closed only if nothing raises first" in text[happy]
    assert "used inline and never closed" in text[inline]
    assert "dropped without being closed" in text[dropped]


# ---------------------------------------------------------------------------
# the ratchet and moved code
# ---------------------------------------------------------------------------

_LEAKY = "import sqlite3\ndef {name}(p):\n    c = sqlite3.connect(p)\n    return c.execute('x').fetchall()\n"


def _counts(root: Path) -> dict:
    return json.loads((root / "quality_baseline.json").read_text(encoding="utf-8"))["counts"]


def test_splitting_a_file_carries_its_ceilings_to_the_new_one(tmp_path: Path, capsys) -> None:
    make_repo(tmp_path, {"src/big.py": _LEAKY.format(name="a") + _LEAKY.format(name="b").replace("import sqlite3\n", "")})
    only = ["--only", "flow"]
    assert main([*only, "--update"], root=tmp_path) == 0
    assert _counts(tmp_path) == {"src/big.py": {"QF002": 2}}

    (tmp_path / "src" / "big.py").write_text(_LEAKY.format(name="a"), encoding="utf-8")
    (tmp_path / "src" / "part.py").write_text(_LEAKY.format(name="b"), encoding="utf-8")
    capsys.readouterr()
    assert main(only, root=tmp_path) == 0
    assert "MOVED 1 QF002 to src/part.py, from counts freed in src/big.py" in capsys.readouterr().out
    assert main([*only, "--update"], root=tmp_path) == 0, "a move is not an increase"
    assert _counts(tmp_path) == {"src/big.py": {"QF002": 1}, "src/part.py": {"QF002": 1}}
    assert main(only, root=tmp_path) == 0, "and the next run still passes"

    (tmp_path / "src" / "part.py").write_text(_LEAKY.format(name="b") + _LEAKY.format(name="c"), encoding="utf-8")
    capsys.readouterr()
    assert main(only, root=tmp_path) == 1, "growth on top of a move is still growth"
    assert "src/part.py QF002: 1 -> 2" in capsys.readouterr().out


def test_moves_need_a_whole_repo_run_and_never_cover_zero_tolerance(tmp_path: Path) -> None:
    make_repo(tmp_path, {"src/old.py": _LEAKY.format(name="a")}, config='zero_tolerance = ["QF002"]\n')
    assert main(["--only", "flow", "--update"], root=tmp_path) == 0
    (tmp_path / "src" / "old.py").unlink()
    (tmp_path / "src" / "new.py").write_text(_LEAKY.format(name="a"), encoding="utf-8")
    assert main(["--only", "flow"], root=tmp_path) == 1

    make_repo(tmp_path / "t", {"src/old.py": _LEAKY.format(name="a")})
    assert main(["--only", "flow", "--update"], root=tmp_path / "t") == 0
    (tmp_path / "t" / "src" / "old.py").unlink()
    (tmp_path / "t" / "src" / "new.py").write_text(_LEAKY.format(name="a"), encoding="utf-8")
    assert main(["--only", "flow", "src/new.py"], root=tmp_path / "t") == 1, "a narrowed run cannot see the donor"
    assert main(["--only", "flow"], root=tmp_path / "t") == 0


# ---------------------------------------------------------------------------
# a crashing checker
# ---------------------------------------------------------------------------

def test_a_checker_crash_on_one_file_keeps_the_rest_and_never_reads_clean(tmp_path: Path, monkeypatch,
                                                                         capsys) -> None:
    make_repo(tmp_path, {"src/a.py": _LEAKY.format(name="a"), "src/b.py": _LEAKY.format(name="b"),
                         "src/c.py": _LEAKY.format(name="c")})
    assert main(["--only", "flow", "--update"], root=tmp_path) == 0
    real = concurrency.ModuleModel.__init__

    def boom(self, tree, *args, **kwargs):
        if any(isinstance(n, __import__("ast").FunctionDef) and n.name == "b" for n in tree.body):
            raise RecursionError("odd file")
        real(self, tree, *args, **kwargs)

    monkeypatch.setattr(concurrency.ModuleModel, "__init__", boom)
    result = collect(make_repo(tmp_path, {}, git=False), ["flow"])
    assert result.failed == {"flow": ["src/b.py"]}
    assert "src/b.py: RecursionError: odd file" in result.skipped["flow"]
    assert sorted(f.path for f in result.findings) == ["src/a.py", "src/c.py"]

    # Fixing a.py while b.py cannot be checked: exit 2, and b.py's ceiling survives --update.
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    capsys.readouterr()
    assert main(["--only", "flow"], root=tmp_path) == 2
    assert "SKIPPED flow: checker crashed on 1 file(s)" in capsys.readouterr().out
    assert main(["--only", "flow", "--update"], root=tmp_path) == 0
    assert _counts(tmp_path) == {"src/b.py": {"QF002": 1}, "src/c.py": {"QF002": 1}}
