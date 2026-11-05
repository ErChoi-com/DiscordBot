"""Hardware probes that cannot change under a running process are not repeated.

Every workers()/timeout() call used to re-read five cgroup/proc files that do
not exist on Windows, raising and catching an exception for each.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services import capacity, platform_support  # noqa: E402


def test_a_missing_system_path_is_remembered(monkeypatch):
    monkeypatch.setattr(capacity, "_ABSENT", set())
    path = capacity._CGROUP_V2_CPU
    calls = []
    real = Path.read_text

    def spy(self, *a, **kw):
        if self == path:
            calls.append(1)
            raise FileNotFoundError(str(self))
        return real(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", spy)
    assert capacity._read_text(path) is None
    assert capacity._read_text(path) is None
    assert len(calls) == 1
    assert path in capacity._ABSENT


def test_caller_supplied_paths_are_never_remembered(tmp_path, monkeypatch):
    monkeypatch.setattr(capacity, "_ABSENT", set())
    quota = tmp_path / "cpu.max"
    absent = tmp_path / "nope"
    assert capacity.cgroup_cpu_limit(v2=quota, v1_quota=absent, v1_period=absent) is None
    quota.write_text("150000 100000\n", encoding="utf-8")
    assert capacity.cgroup_cpu_limit(v2=quota, v1_quota=absent, v1_period=absent) == 1.5
    assert capacity._ABSENT == set()


def test_permission_errors_are_not_treated_as_absent(monkeypatch):
    monkeypatch.setattr(capacity, "_ABSENT", set())
    path = capacity._CGROUP_V2_MEM

    def denied(self, *a, **kw):
        raise PermissionError(str(self))

    monkeypatch.setattr(Path, "read_text", denied)
    assert capacity._read_text(path) is None
    assert capacity._ABSENT == set()


def test_system_paths_are_the_module_defaults():
    assert capacity._MEMINFO in capacity._SYSTEM_PATHS
    assert capacity._CGROUP_V1_MEM in capacity._SYSTEM_PATHS


def test_physical_memory_is_asked_once_and_explicit_system_bypasses_cache(monkeypatch):
    if not platform_support.is_windows():
        assert platform_support.total_physical_memory() is None
        return
    monkeypatch.setattr(platform_support, "_physical_memory_cache", [])
    first = platform_support.total_physical_memory()
    assert first and platform_support._physical_memory_cache == [first]
    monkeypatch.setattr(platform_support, "_physical_memory_cache", [123])
    assert platform_support.total_physical_memory() == 123
    assert platform_support.total_physical_memory(platform_support.LINUX) is None


def test_a_probe_file_that_is_not_text_reads_as_unavailable(tmp_path):
    probe = tmp_path / "cpu.max"
    probe.write_bytes(b"\xff\xfe\x00max")
    assert capacity._read_text(probe) is None
