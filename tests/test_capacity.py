"""Hardware-aware pool scaling.

These tests drive *fake* hardware (patched cpu/memory limits and synthetic
cgroup files) rather than asserting against whatever machine runs the suite, so
they mean the same thing on a 12-core dev box and a 1-core CI runner.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

from services import capacity

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quality import properties as P  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_overrides(monkeypatch):
    """The env overrides short-circuit detection, so unset them for every test
    and let the ones that care set them explicitly."""
    monkeypatch.delenv("BOT_WORKER_SCALE", raising=False)
    monkeypatch.delenv("BOT_MAX_WORKERS", raising=False)


def _fake_hardware(monkeypatch, cpus: float, memory_gb: float | None):
    monkeypatch.setattr(capacity, "cpu_limit", lambda: cpus)
    monkeypatch.setattr(
        capacity, "memory_limit_bytes",
        lambda: None if memory_gb is None else int(memory_gb * 1024 ** 3),
    )


# ---------------------------------------------------------------------------
# Scaling direction
# ---------------------------------------------------------------------------

def test_reference_hardware_leaves_tuned_values_untouched(monkeypatch):
    _fake_hardware(monkeypatch, capacity.REFERENCE_CPUS, capacity.REFERENCE_MEMORY_GB)

    for nominal in (5, 6, 20, 30, 50):
        assert capacity.workers(nominal, minimum=2) == nominal



def test_upward_scaling_requires_an_explicit_maximum(monkeypatch):
    """Big hardware must not silently increase load on third-party sites."""
    _fake_hardware(monkeypatch, 64, 256.0)

    # Politeness-capped pool: no `maximum`, so it stays at the tuned value.
    assert capacity.workers(30, minimum=4) == 30
    # Local-resource pool: opts in, so it grows.
    assert capacity.workers(6, minimum=2, maximum=12) == 12



# ---------------------------------------------------------------------------
# Environment overrides
# ---------------------------------------------------------------------------

def test_worker_scale_override_forces_the_factor(monkeypatch):
    _fake_hardware(monkeypatch, capacity.REFERENCE_CPUS, capacity.REFERENCE_MEMORY_GB)
    monkeypatch.setenv("BOT_WORKER_SCALE", "0.5")

    assert capacity.scale_factor() == 0.5
    assert capacity.workers(30, minimum=2) == 15


def test_worker_scale_override_can_scale_up(monkeypatch):
    _fake_hardware(monkeypatch, 1, 1.0)
    monkeypatch.setenv("BOT_WORKER_SCALE", "2")

    assert capacity.scale_factor() == 2.0
    assert capacity.workers(6, minimum=2, maximum=20) == 12



# ---------------------------------------------------------------------------
# Container (cgroup) detection -- the case where os.cpu_count() lies
# ---------------------------------------------------------------------------

def test_cgroup_v2_cpu_quota_is_read_as_fractional_cores(tmp_path):
    quota = tmp_path / "cpu.max"
    quota.write_text("150000 100000\n", encoding="utf-8")

    assert capacity.cgroup_cpu_limit(v2=quota) == pytest.approx(1.5)


def test_cgroup_v2_max_means_unlimited(tmp_path):
    quota = tmp_path / "cpu.max"
    quota.write_text("max 100000\n", encoding="utf-8")

    missing = tmp_path / "absent"
    assert capacity.cgroup_cpu_limit(v2=quota, v1_quota=missing, v1_period=missing) is None


def test_cgroup_v1_quota_and_period_are_combined(tmp_path):
    v2 = tmp_path / "absent-v2"
    quota = tmp_path / "cpu.cfs_quota_us"
    period = tmp_path / "cpu.cfs_period_us"
    quota.write_text("50000\n", encoding="utf-8")
    period.write_text("100000\n", encoding="utf-8")

    assert capacity.cgroup_cpu_limit(v2=v2, v1_quota=quota, v1_period=period) == pytest.approx(0.5)


def test_cgroup_v1_negative_quota_means_unlimited(tmp_path):
    v2 = tmp_path / "absent-v2"
    quota = tmp_path / "cpu.cfs_quota_us"
    period = tmp_path / "cpu.cfs_period_us"
    quota.write_text("-1\n", encoding="utf-8")
    period.write_text("100000\n", encoding="utf-8")

    assert capacity.cgroup_cpu_limit(v2=v2, v1_quota=quota, v1_period=period) is None


def test_cgroup_limit_absent_when_no_files_exist(tmp_path):
    missing = tmp_path / "nope"
    assert capacity.cgroup_cpu_limit(v2=missing, v1_quota=missing, v1_period=missing) is None


def test_container_cpu_quota_overrides_host_core_count(monkeypatch, tmp_path):
    """The whole point: a 2-core container on a 64-core host must size for 2."""
    monkeypatch.setattr(capacity, "cgroup_cpu_limit", lambda **_kw: 2.0)
    monkeypatch.setattr("os.cpu_count", lambda: 64)

    assert capacity.cpu_limit() == pytest.approx(2.0)


def test_meminfo_is_parsed_into_bytes(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:        2048000 kB\nMemFree:          100000 kB\n", encoding="utf-8"
    )
    assert capacity._meminfo_bytes(meminfo) == 2048000 * 1024


def test_meminfo_missing_returns_none(tmp_path):
    assert capacity._meminfo_bytes(tmp_path / "absent") is None


def test_describe_reports_hardware_without_raising(monkeypatch):
    _fake_hardware(monkeypatch, 2, 4.0)
    summary = capacity.describe()

    assert "cpu=2" in summary
    assert "4.0GB" in summary
    assert "scale=" in summary


def test_describe_tolerates_undetectable_memory(monkeypatch):
    _fake_hardware(monkeypatch, 2, None)
    assert "unknown" in capacity.describe()


def test_real_hardware_detection_returns_sane_values():
    """Smoke test against the actual host: whatever it is, the values must be
    self-consistent rather than zero, negative, or absurd."""
    assert capacity.cpu_limit() > 0
    memory = capacity.memory_limit_bytes()
    assert memory is None or memory > 0
    assert 0 < capacity.scale_factor() <= capacity.MAX_SCALE


# ---------------------------------------------------------------------------
# Memory affordability gate (semantic model) and memory-proportional caps
# ---------------------------------------------------------------------------

def test_can_afford_rejects_allocation_larger_than_host_memory(monkeypatch):
    _fake_hardware(monkeypatch, 1, 1.0)
    assert capacity.can_afford(2.0) is False


def test_can_afford_accepts_when_host_has_room(monkeypatch):
    _fake_hardware(monkeypatch, 4, 8.0)
    assert capacity.can_afford(2.0) is True


def test_can_afford_defaults_to_yes_when_memory_is_undetectable(monkeypatch):
    """Failing to detect memory must not silently disable features."""
    _fake_hardware(monkeypatch, 4, None)
    assert capacity.can_afford(64.0) is True


def test_scaled_cap_shrinks_on_small_hosts_but_never_grows(monkeypatch):
    _fake_hardware(monkeypatch, 1, 1.0)
    assert capacity.scaled_cap(80_000, minimum=5_000) < 80_000
    assert capacity.scaled_cap(80_000, minimum=5_000) >= 5_000

    _fake_hardware(monkeypatch, 128, 512.0)
    assert capacity.scaled_cap(80_000, minimum=5_000) == 80_000


def test_scaled_cap_honours_its_floor(monkeypatch):
    """Where the scaled value would fall below the floor, the floor wins."""
    _fake_hardware(monkeypatch, 0.1, 0.1)
    # 10_000 * MIN_SCALE (0.08) == 800, which is below the 5_000 floor.
    assert capacity.scaled_cap(10_000, minimum=5_000) == 5_000


# ---------------------------------------------------------------------------
# Timeouts: these scale INVERSELY to pool sizes
# ---------------------------------------------------------------------------

def test_timeouts_stretch_on_slow_hardware(monkeypatch):
    """The interaction that matters: pools shrink AND each item gets slower, so
    a fixed budget that was generous on the reference box becomes marginal."""
    _fake_hardware(monkeypatch, 1, 1.0)

    assert capacity.workers(50, minimum=2) < 50        # pool scaled down
    assert capacity.timeout(90) > 90                   # budget scaled up


def test_timeouts_are_unchanged_on_reference_hardware(monkeypatch):
    _fake_hardware(monkeypatch, capacity.REFERENCE_CPUS, capacity.REFERENCE_MEMORY_GB)

    assert capacity.timeout(90) == pytest.approx(90, rel=0.02)
    assert capacity.latency_multiplier() == pytest.approx(1.0, rel=0.02)



def test_timeout_respects_a_caller_supplied_stretch_cap(monkeypatch):
    _fake_hardware(monkeypatch, 1, 1.0)
    assert capacity.timeout(90, maximum_multiplier=1.5) == pytest.approx(135)



def test_scrape_cache_ttl_stays_under_the_stretched_subprocess_budget(monkeypatch):
    """Both derive from the same multiplier, so the cache TTL must not overtake
    the scrape budget it is meant to sit just under."""
    for cpus, gb in ((1, 1.0), (4, 8.0), (12, 16.0), (64, 256.0)):
        _fake_hardware(monkeypatch, cpus, gb)
        assert capacity.timeout(55.0) < capacity.timeout(90)


# ── templates ────────────────────────────────────────────────────────────────

def _log(rng, lo, hi):
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def _hosts(rng):
    """Any host from a Pi to a 4,096-core box, memory detected or not, with the
    env overrides set, unset or mistyped."""
    scale_env = rng.choice([None, None, "abc", "", "-1", "0", f"{rng.uniform(0.01, 12):.2f}"])
    cap_env = rng.choice([None, None, None, "x", "0", "-3", str(rng.randint(1, 60))])
    return (_log(rng, 0.05, 4096), rng.choice([None, _log(rng, 0.05, 8192)]), scale_env, cap_env)


def _on(monkeypatch, host):
    cpus, memory_gb, scale_env, cap_env = host
    _fake_hardware(monkeypatch, cpus, memory_gb)
    for name, value in (("BOT_WORKER_SCALE", scale_env), ("BOT_MAX_WORKERS", cap_env)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def _positive(text, kind):
    try:
        value = kind(text)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def test_the_scale_is_the_scarcer_resource_kept_in_range(monkeypatch):
    """CPU and memory both constrain concurrent scrapes, so the scarcer one
    sets the scale; a valid override replaces detection, a mistyped one is
    ignored. Either way it stays between MIN_SCALE and MAX_SCALE."""
    def by_the_rule(host):
        cpus, memory_gb, scale_env, _ = host
        forced = _positive((scale_env or "").strip() or None, float)
        if forced:
            return min(forced, capacity.MAX_SCALE)
        ratios = [cpus / capacity.REFERENCE_CPUS]
        if memory_gb:
            ratios.append(int(memory_gb * 1024 ** 3) / 1024 ** 3 / capacity.REFERENCE_MEMORY_GB)
        return max(capacity.MIN_SCALE, min(capacity.MAX_SCALE, min(ratios)))

    def scale(host):
        _on(monkeypatch, host)
        return capacity.scale_factor()

    P.matches_reference(scale, by_the_rule, _hosts, eq=lambda a, b: a == pytest.approx(b))


def _pools(rng):
    nominal = rng.randint(1, 80)
    return _hosts(rng), nominal, rng.randint(1, 100), rng.choice([None, rng.randint(1, 200)])


def test_a_pool_stays_inside_its_floor_ceiling_and_hard_cap(monkeypatch):
    """Down-only unless the caller names a maximum (more hardware must not mean
    more load on someone else's site); never under the caller's floor except
    where BOT_MAX_WORKERS says less; never under one."""
    def ceiling(case):
        _, nominal, minimum, maximum = case
        return nominal if maximum is None else max(maximum, minimum)

    def cap(case):
        return _positive((case[0][3] or "").strip() or None, int)

    def lo(case):
        floor = max(1, min(case[2], ceiling(case)))
        return max(1, min(floor, cap(case) or floor))

    def hi(case):
        return min(ceiling(case), cap(case) or ceiling(case))

    def pool(case):
        _on(monkeypatch, case[0])
        return capacity.workers(*case[1:])

    P.bounded(pool, _pools, lo=lo, hi=hi)


def test_a_timeout_only_ever_stretches_and_never_past_its_cap(monkeypatch):
    """Shortening a budget on a fast box would invent failures; stretching one
    without limit on a mis-detected box would hang a cycle for an hour."""
    def cases(rng):
        return _hosts(rng), _log(rng, 0.5, 600), rng.choice([capacity.MAX_TIMEOUT_STRETCH, rng.uniform(0, 5)])

    def stretched(case):
        _on(monkeypatch, case[0])
        return capacity.timeout(case[1], maximum_multiplier=case[2])

    P.bounded(stretched, cases, lo=lambda c: c[1] * (1 - 1e-12),
              hi=lambda c: c[1] * min(capacity.MAX_TIMEOUT_STRETCH, max(1.0, c[2])) * (1 + 1e-12))


def test_more_hardware_never_shrinks_a_pool_or_stretches_a_timeout(monkeypatch):
    def bigger(rng):
        small = (_log(rng, 0.05, 512), _log(rng, 0.05, 1024), None, None)
        large = (small[0] * _log(rng, 1, 8), small[1] * _log(rng, 1, 8), None, None)
        return small, large

    nominal, minimum, maximum = 30, 2, 120

    def pool(host):
        _on(monkeypatch, host)
        return capacity.workers(nominal, minimum, maximum)

    def slack(host):                    # a shorter timeout is "more", so negate
        _on(monkeypatch, host)
        return -capacity.timeout(90)

    P.monotonic(pool, bigger)
    P.monotonic(slack, bigger)
