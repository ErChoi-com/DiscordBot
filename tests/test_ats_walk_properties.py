"""Rules of the ATS fleet walk, grouped by property template.

Each test fills in a template from scripts/quality/properties.py with the
walk's own functions and a generator of cases, and the template checks the
rule against every generated case. These replace example tests that each
tried one hand-picked case: 100 companies reaching 43, 300 reaching all, a
head of 150 cut at 60, a restart after 40. Examples that document a measured
incident (icims 103 of 600, workday 14,989 of 14,990) stay in their own files.

    bounded        the ask stays between the head and the fleet, and inside
                   what a cut-off or a finished cycle earned
    monotonic      a cycle that reached more is never asked less
    nothing lost   a rotation is the fleet rearranged
    order indep.   the walk's order does not depend on the fleet file's order
    round trip     the rotation state survives being saved and read back
    idempotent     ordering the fleet again, with no new fan-out, changes nothing
    in order       the stateful model: whole generated histories of cut-offs,
                   failed fan-outs and restarts, driven through the real
                   WatcherManager, state file and fan-out record; joined up,
                   what the cycles reached reads the fleet in order with
                   nothing skipped and nothing re-asked
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "scripts"))

from quality import properties as P  # noqa: E402
from services import ats_service  # noqa: E402
from services import ats_traversal as T  # noqa: E402
from watchers.manager import WatcherManager, ats_fanout_cap  # noqa: E402

PLATFORM = "icims"
WALK_SEEDS = range(50)


# ── generators ───────────────────────────────────────────────────────────────

def _cap_case(rng: random.Random) -> dict[str, Any]:
    """One ats_fanout_cap call. Edges (zero, equal, larger-than) are drawn on
    purpose, since that is where a clamp goes wrong."""
    fleet = rng.choice([0, 1, rng.randint(2, 50), rng.randint(51, 20_000)])
    submitted = rng.choice([0, rng.randint(1, fleet + 10)])
    return {
        "fleet_size": fleet,
        "head_size": rng.choice([0, fleet, rng.randint(0, fleet + 5), rng.randint(0, 2_000)]),
        "floor": rng.choice([0, rng.randint(1, 50), rng.randint(51, 1_000)]),
        "last_submitted": submitted,
        "last_completed": rng.choice([0, submitted, rng.randint(0, submitted)]),
        "growth": rng.choice([1.25, rng.uniform(0.1, 3.0)]),
        "min_tail": rng.choice([None, 0, rng.randint(0, 2_000)]),
    }


def _cut_off_case(rng: random.Random) -> dict[str, Any]:
    case = _cap_case(rng)
    submitted = case["last_submitted"] = max(1, case["last_submitted"])
    case["last_completed"] = rng.randint(0, submitted - 1)
    return case


def _finished_case(rng: random.Random) -> dict[str, Any]:
    case = _cap_case(rng)
    case["last_submitted"] = case["last_completed"] = max(1, case["last_submitted"])
    return case


def _fleet_case(rng: random.Random) -> list[str]:
    """A fleet as the company lists hold it: duplicates, blanks and padding included."""
    fleet = [f"co{i:05d}" for i in range(rng.choice([0, 1, rng.randint(2, 40), rng.randint(41, 2_000)]))]
    if fleet and rng.random() < 0.3:
        fleet += rng.sample(fleet, min(len(fleet), 5)) + ["", "  ", f" {fleet[0]} "]
    return fleet


def _cap(case: dict[str, Any]) -> int:
    return ats_fanout_cap(**case)


def _head(case: dict[str, Any]) -> int:
    return min(case["head_size"], case["fleet_size"])


def _min_tail(case: dict[str, Any]) -> int:
    return case["floor"] if case["min_tail"] is None else min(case["min_tail"], case["floor"])


# ── bounded ──────────────────────────────────────────────────────────────────

def test_the_ask_stays_between_the_head_and_the_fleet():
    """Never above the fleet; never below the head, which is asked whole
    because it is the part that yields; a head larger than the fleet is
    clamped, not an error."""
    P.bounded(_cap, _cap_case, lo=_head, hi=lambda c: c["fleet_size"])


def test_a_cut_off_keeps_what_it_completed_and_one_wave_of_tail_but_no_more_than_the_floor():
    """A cut-off measured what fits, so the next ask is at least that, plus
    one wave of tail so discovery never stops. min_tail never exceeds the
    floor: it is a share of what the floor promised, not extra."""
    P.bounded(
        _cap, _cut_off_case,
        lo=lambda c: min(c["fleet_size"], max(c["last_completed"], _head(c) + _min_tail(c))),
        hi=lambda c: max(_head(c), c["last_completed"], _head(c) + c["floor"]),
    )


def test_a_finished_cycle_is_never_asked_less_than_it_finished():
    """Whatever the growth factor, even one below 1."""
    P.bounded(
        _cap, _finished_case,
        lo=lambda c: min(c["fleet_size"], max(c["last_completed"], _head(c) + c["floor"])),
    )


# ── monotonic ────────────────────────────────────────────────────────────────

def test_a_cycle_that_reached_more_is_never_asked_less():
    def pairs(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
        case = _cap_case(rng)
        lo, hi = sorted(rng.randint(0, case["last_submitted"]) for _ in range(2))
        return {**case, "last_completed": lo}, {**case, "last_completed": hi}

    P.monotonic(_cap, pairs)


# ── nothing lost ─────────────────────────────────────────────────────────────

def test_a_rotation_is_the_fleet_rearranged_wherever_its_cursor_points():
    """It reorders, never filters. If it could lose a slug, wiring it in
    front of the scraper would shrink coverage -- the opposite of its job.
    The cursor may name a present slug, a slug that has gone, or nothing."""
    def case(rng: random.Random) -> tuple[list[str], str | None]:
        fleet = _fleet_case(rng)
        cursor = rng.choice([None, T.digest_for(f"gone{rng.random()}")] + ([T.digest_for(rng.choice(fleet))] if fleet else []))
        return fleet, cursor

    P.nothing_lost(
        lambda c: T.rotate(*c), case,
        expected=lambda c: {s.strip() for s in c[0] if s.strip()},
    )


# ── order independent ────────────────────────────────────────────────────────

def test_the_walk_order_does_not_depend_on_the_fleet_files_order():
    """The cursor recorded by one run must mean the same thing to the next,
    whatever order that run's company list came back in."""
    P.order_independent(T.stable_order, _fleet_case)


# ── round trip ───────────────────────────────────────────────────────────────

def test_the_rotation_state_reads_back_as_it_was_saved(tmp_path):
    def case(rng: random.Random) -> dict[str, Any]:
        platforms = {}
        for name in rng.sample(["icims", "lever", "workday", "ashby"], rng.randint(0, 4)):
            platforms[name] = {
                "last_digest": rng.choice([None, T.digest_for(str(rng.random()))]),
                "cycle_wraps": rng.randint(0, 9), "slices": rng.randint(0, 999),
                "fanout": {"submitted": rng.randint(1, 9_999), "completed": rng.randint(0, 9_999),
                           "stamp": rng.randint(1, 2**62)},
            }
        return {"platforms": platforms}

    path = tmp_path / "rotation.json"

    def save(state: dict[str, Any]) -> Path:
        T.save_state(path, state)
        return path

    P.round_trip(save, T.load_state, case)


# ── the scrape loop, driven through the real manager ────────────────────────

class _Store:
    def __init__(self, channels):
        self.channel_job_settings = channels


class _Config:
    def __init__(self, base_dir):
        self.base_dir = base_dir


def _manager(base: Path) -> WatcherManager:
    mgr = WatcherManager.__new__(WatcherManager)
    mgr.store = _Store({1: {"enabled": True, "location": "Canada"}})
    mgr.config = _Config(base)
    return mgr


@pytest.fixture
def scrape_loop(monkeypatch, tmp_path):
    """Install one generated fleet; returns a function that does that and
    hands back (fleet, preferred, state dir).

    One worker pins the floor at 15 boards, so the ask is usually a slice of
    the tail. The head comes from slugs_for; the country lookup would only
    add a geo.db read to every cycle. LAST_FANOUT is a fresh dict, written
    only by the scraper's own record_fanout.
    """
    from services.jba import geo_priority

    monkeypatch.setattr(ats_service, "fanout_workers", lambda platform, fleet_size: 1)
    monkeypatch.setattr(WatcherManager, "_ats_fanout_budget_seconds", lambda self: 480)
    monkeypatch.setattr(WatcherManager, "_priority_countries", lambda self: ["CA"])

    def install(seed: int, rng: random.Random) -> tuple[list[str], set[str], Path]:
        n = rng.randint(1, 120)
        fleet = [f"c{i}" for i in range(n)]
        preferred = set(rng.sample(fleet, rng.choice([0, 0, rng.randint(1, n)])))
        monkeypatch.setattr(ats_service, "load_company_lists", lambda: {PLATFORM: list(fleet)})
        monkeypatch.setattr(geo_priority, "slugs_for", lambda country, *a, **k: frozenset(preferred))
        monkeypatch.setattr(ats_service, "LAST_FANOUT", {})
        base = tmp_path / f"seed{seed}"
        base.mkdir()
        return fleet, preferred, base

    return install


def _finish_cycle(mgr: WatcherManager, ordered: list[str], reached: int) -> None:
    """What the scrape loop does once a fan-out happened: the scraper records
    it, then the manager saves it for the next process."""
    ats_service.record_fanout(PLATFORM, len(ordered), reached)
    mgr._remember_fanout(PLATFORM, mgr._ats_last_fanout(PLATFORM))


# ── idempotent ───────────────────────────────────────────────────────────────

def test_ordering_again_without_a_new_fan_out_changes_nothing(scrape_loop, capsys):
    """The walk moves once per recorded fan-out. Asking for the order again
    before the next one -- the Go fleet failed, or the bot restarted between
    ordering and fan-out -- must hand out the same order, in this process
    and in a fresh one. Before fan-out records carried a stamp, the second
    ask moved the cursor by the old record again and jumped that many
    companies."""
    def case(rng: random.Random) -> dict[str, Any]:
        seed = rng.randint(0, 10**9)
        fleet, preferred, base = scrape_loop(seed, rng)
        mgr = _manager(base)
        for _ in range(rng.randint(0, 3)):                       # some history first
            ordered = mgr._ordered_slugs(PLATFORM)
            _finish_cycle(mgr, ordered, rng.randint(0, len(ordered)))
        return {"mgr": mgr, "base": base, "restart": rng.random() < 0.5, "seed": seed}

    def order(c: dict[str, Any]) -> list[str] | None:
        """Order the fleet, in this process or (restart) in a fresh one that
        knows only what the last one saved."""
        if c["restart"]:
            ats_service.LAST_FANOUT.clear()
            return _manager(c["base"])._ordered_slugs(PLATFORM)
        return c["mgr"]._ordered_slugs(PLATFORM)

    P.idempotent_in_place(order, case, seeds=WALK_SEEDS)


# ── in order: the stateful model ─────────────────────────────────────────────

def test_the_slice_walk_jumps_nobody_across_restarts_and_crashed_cycles(tmp_path):
    """plan_cycle/next_slice. Any fleet size, any slice size: every company
    is asked once per pass, a restart resumes where the last saved cycle
    stopped, and a cycle that dies before saving is asked again rather than
    skipped -- re-asking is cheap, skipping costs those companies a pass."""
    def history(rng: random.Random) -> dict[str, Any]:
        size = rng.choice([1, 2, rng.randint(3, 50), rng.randint(51, 1_500)])
        fleet = [f"co{i:05d}" for i in range(size)]
        path = tmp_path / f"walk{rng.random()}.json"
        state = T.load_state(path)
        count = rng.randint(1, size + 20)
        asked: list[str] = []
        for cycle in range(rng.randint(1, 12)):
            picked = T.plan_cycle(state, "greenhouse", fleet, count, now=float(cycle))
            assert len(picked) == min(count, size), f"asked {len(picked)} of {size}, the slice is {count}"
            event = rng.random()
            if event < 0.2:                       # died before save_state
                state = T.load_state(path)
                continue
            asked += picked
            T.save_state(path, state)
            if event < 0.4:                       # a fresh process
                state = T.load_state(path)
        return {"size": size, "slice": count, "asked": asked, "order": [s for _, s in T.stable_order(fleet)]}

    P.in_order(lambda h: {"slices": (h["asked"], h["order"])}, history)


def test_the_scrape_loop_walk_jumps_nobody_across_cut_offs_failed_fan_outs_and_restarts(scrape_loop, capsys):
    """Each cycle: order the fleet, reach a random prefix of the ask, and
    record the fan-out the way the scrape loop does -- or, three times in
    ten, end with no record at all (the Go fleet failing, the process dying
    mid-cycle). Three times in ten the bot restarts. Cut off anywhere --
    inside the head, inside the tail, at zero, at all of it -- the walk
    resumes exactly where the last recorded cycle stopped.

    Only recorded cycles count as reached; an unrecorded one may have asked
    companies, and asking them again is the correct, cheap outcome."""
    def history(rng: random.Random) -> dict[str, Any]:
        seed = rng.randint(0, 10**9)
        fleet, preferred, base = scrape_loop(seed, rng)
        mgr = _manager(base)
        head_seq: list[str] = []
        tail_seq: list[str] = []
        steps: list[str] = []
        for _ in range(rng.randint(3, 15)):
            ordered = mgr._ordered_slugs(PLATFORM)
            assert ordered is not None, "ordering failed"
            # Nothing lost or invented: the head whole and first, then a slice.
            assert len(ordered) == len(set(ordered)), "a board asked twice in one cycle"
            assert set(ordered) <= set(fleet), "a board not in the fleet"
            assert set(ordered[: len(preferred)]) == preferred, "the head was sliced or moved"
            if rng.random() < 0.3:
                steps.append(f"asked {len(ordered)}, no fan-out recorded")
            else:
                reached = rng.randint(0, len(ordered))
                _finish_cycle(mgr, ordered, reached)
                got = ordered[:reached]
                head_part = [s for s in got if s in preferred]
                if 0 < len(head_part) < len(preferred):           # cut off inside the head
                    head_seq += head_part
                tail_seq += [s for s in got if s not in preferred]
                steps.append(f"asked {len(ordered)}, reached {reached}")
            if rng.random() < 0.3:
                ats_service.LAST_FANOUT.clear()
                mgr = _manager(base)
                steps.append("restart")
        return {
            "fleet": len(fleet), "head": len(preferred), "steps": " -> ".join(steps),
            "head_seq": head_seq, "head_order": [s for _, s in T.stable_order(preferred)],
            "tail_seq": tail_seq, "tail_order": [s for _, s in T.stable_order(set(fleet) - preferred)],
        }

    P.in_order(lambda h: {"tail": (h["tail_seq"], h["tail_order"]), "head": (h["head_seq"], h["head_order"])},
               history, seeds=WALK_SEEDS)
