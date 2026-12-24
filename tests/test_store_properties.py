"""The state file and the job deduper, checked by rule rather than by example.

`.bot_state.json` has two writers, the bot and the MCP server, and each save
merges in what the other wrote since. dedupe_job_rows decides what a channel
is shown once. Both are checked here against what they promise over generated
histories and inputs, with the property templates in scripts/quality.
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import properties as P  # noqa: E402
from services import job_service  # noqa: E402
from state import store as store_mod  # noqa: E402
from state.store import RuntimeStore  # noqa: E402

# ── the state file: two writers, one file ────────────────────────────────────

_OWNED = {"bot": (1, 2, 3), "mcp": (4, 5, 6)}
# Same length on purpose: a save that leaves the file the same size is the
# case a size-and-mtime change check is weakest on.
_MODES = ["jobs", "redd", "off_", "mute"]


class _Writers:
    def __init__(self, path: Path):
        self.path = path
        self.stores = {name: RuntimeStore(path) for name in _OWNED}
        self.clock = 1_700_000_000 * 10**9

    def tick(self):
        """Stamp the file as written a second after the last write. Real saves
        land whenever the OS clock says, so a test of the merge rule fixes the
        clock; writes that share a tick are the separate test below."""
        if self.path.exists():
            self.clock += 10**9
            os.utime(self.path, ns=(self.clock, self.clock))

    def on_disk(self) -> dict:
        if not self.path.exists():
            return {}
        return {int(k): v for k, v in json.loads(self.path.read_text(encoding="utf-8"))["channel_modes"].items()}


class _Shared:
    """What the file promises: each channel holds what its owner last saved,
    and a writer sees its own edits plus everything the other has saved."""

    def __init__(self):
        self.saved: dict[int, str] = {}
        self.current: dict[str, dict[int, str]] = {name: {} for name in _OWNED}

    def view(self, name: str) -> dict[int, str]:
        theirs = {ch: mode for ch, mode in self.saved.items() if ch not in _OWNED[name]}
        return {**theirs, **self.current[name]}


def _edit(w, name, channel, mode):
    w.stores[name].channel_modes[channel] = mode


def _model_edit(m, name, channel, mode):
    m.current[name][channel] = mode


def _save(w, name):
    w.stores[name].save()
    w.tick()
    w.stores[name]._disk_signature = store_mod._file_signature(w.path)
    return dict(w.stores[name].channel_modes)


def _model_save(m, name):
    m.saved.update(m.current[name])
    return m.view(name)


def _refresh(w, name):
    w.stores[name].refresh_if_changed()
    return dict(w.stores[name].channel_modes)


def _edits(rng: random.Random):
    name = rng.choice(list(_OWNED))
    return name, rng.choice(_OWNED[name]), rng.choice(_MODES)


_WRITER_STEPS = [
    P.Step("edit", _edits, _edit, _model_edit, compare=False),
    P.Step("save", lambda rng: (rng.choice(list(_OWNED)),), _save, _model_save),
    P.Step("refresh", lambda rng: (rng.choice(list(_OWNED)),), _refresh, lambda m, name: m.view(name)),
]


def test_two_writers_never_lose_each_others_saved_settings(tmp_path):
    paths = iter(range(10**6))

    def fresh():
        return _Writers(tmp_path / f"state{next(paths)}.json")

    P.stateful(fresh, _Shared, _WRITER_STEPS, length=(4, 20),
               agree=lambda w, m: None if w.on_disk() == m.saved else f"the file holds {w.on_disk()}", seeds=range(200))


def test_a_same_size_write_in_the_same_tick_is_still_seen(tmp_path):
    path = tmp_path / "state.json"
    mcp, bot = RuntimeStore(path), RuntimeStore(path)
    mcp.channel_modes[6] = "off_"
    mcp.save()
    bot.refresh_if_changed()
    stamp = path.stat().st_mtime_ns
    mcp.channel_modes[6] = "redd"
    mcp.save()
    os.utime(path, ns=(stamp, stamp))           # the clock had not ticked
    bot.channel_modes[1] = "jobs"
    bot.save()
    after = RuntimeStore(path)
    after.load(persist_migration=False)
    assert after.channel_modes[6] == "redd", "the bot's save reverted the MCP server's edit"


def _random_state(rng: random.Random) -> dict:
    ids = rng.sample(range(1, 10**6), rng.randint(0, 5))
    text = lambda: rng.choice(["", "jobs", "Toronto, ON", "é 🙂", "x" * 40])  # noqa: E731
    return {
        "channel_modes": {i: rng.choice(_MODES) for i in ids},
        "channel_reddit_settings": {i: {"subs": [text() for _ in range(rng.randint(0, 3))], "on": rng.random() < .5}
                                    for i in ids if rng.random() < 0.5},
        "channel_job_seen": {i: {text() + str(n): None for n in range(rng.randint(0, 6))} for i in ids},
        "channel_cheatsheet_ids": {f"{i}:{text()}": rng.randint(1, 10**18) for i in ids if rng.random() < 0.3},
    }


def test_the_state_file_reads_back_as_it_was_saved(tmp_path):
    paths = iter(range(10**6))

    def save(state):
        path = tmp_path / f"s{next(paths)}.json"
        store = RuntimeStore(path)
        for field, value in state.items():
            setattr(store, field, value)
        store.save()
        return path

    def load(path):
        store = RuntimeStore(path)
        store.load(persist_migration=False)
        return {field: getattr(store, field) for field in
                ("channel_modes", "channel_reddit_settings", "channel_job_seen", "channel_cheatsheet_ids")}

    P.round_trip(save, load, _random_state, seeds=range(60),
                 eq=lambda back, x: back == x and all(list(back["channel_job_seen"][k]) == list(v)
                                                      for k, v in x["channel_job_seen"].items()))


# ── the deduper ──────────────────────────────────────────────────────────────

_TITLES = ["Software Engineer Intern", "software engineer intern", "Data Analyst", "Data Analyst (Co-op)", ""]
_COMPANIES = ["Acme", "Acme Inc.", "ACME Corp", "Acme Labs", "Globex", "", "Café Naïve Ltd"]
_PLACES = ["Toronto, ON", "toronto, on", "Remote", ""]
_SITES = ["linkedin", "indeed", "greenhouse", "lever", None]


def _rows(rng: random.Random) -> list[dict]:
    rows = []
    for _ in range(rng.randint(0, 14)):
        row = {"title": rng.choice(_TITLES), "company": rng.choice(_COMPANIES), "location": rng.choice(_PLACES)}
        if rng.random() < 0.7:
            row["job_url"] = rng.choice([f"https://jobs.example.com/{rng.randint(0, 5)}",
                                         f"https://jobs.example.com/{rng.randint(0, 5)}?utm_source=x"])
        site = rng.choice(_SITES)
        if site:
            row["site"] = site
        rows.append(row)
    return rows


def _shape(rows):
    return [(r.get("title"), r.get("company"), r.get("location"), r.get("job_url"),
             tuple(job_service.collect_job_sites(r))) for r in rows]


def test_no_two_postings_a_channel_is_shown_share_a_key():
    def distinct(case, out):
        rows, repeats = case
        seen: dict[str, int] = {}
        for i, row in enumerate(out):
            for key in job_service.job_row_dedupe_keys(row, allow_cross_platform_repeats=repeats):
                assert key not in seen, f"rows {seen[key]} and {i} share {key!r}"
                seen[key] = i

    P.postcondition(lambda case: job_service.dedupe_job_rows(*case),
                    lambda rng: (_rows(rng), rng.random() < 0.3), distinct, seeds=range(300))


def test_deduping_deduped_rows_changes_nothing():
    P.idempotent(job_service.dedupe_job_rows, _rows, eq=lambda a, b: _shape(a) == _shape(b), seeds=range(300))


def test_a_merged_posting_keeps_every_site_it_was_found_on():
    def every_site(rows, out):
        found = {s for r in rows for s in job_service.collect_job_sites(r)}
        kept = {s for r in out for s in job_service.collect_job_sites(r)}
        assert kept == found, f"lost {sorted(found - kept)}"

    P.postcondition(job_service.dedupe_job_rows, _rows, every_site, seeds=range(300))


def test_every_posting_shown_is_one_that_was_scraped():
    def from_the_input(rows, out):
        scraped = _shape(rows)
        for shown in _shape(out):
            assert any(shown[:4] == s[:4] for s in scraped), f"{shown} was not scraped"

    P.postcondition(job_service.dedupe_job_rows, _rows, from_the_input, seeds=range(300))


# ── dead-slug files: this process and the Go fleet ───────────────────────────

from services import ats_service as A  # noqa: E402

_PLAT, _SLUGS = "plat", ("a", "b", "c", "d")


class _DeadFiles:
    """The real dead-slug store over a fresh folder, plus the Go fleet as a
    second writer that edits the same file directly."""

    def __init__(self, folder: Path):
        self.file = folder / f"{_PLAT}.json"
        A.clear_dead_slugs()
        A._dead_book.deltas.reset()
        A._dead_book.dirty.clear()
        A._dead_book.dates.clear()

    def on_disk(self) -> set[str]:
        return set(json.loads(self.file.read_text(encoding="utf-8"))) if self.file.exists() else set()

    def go_writes(self, slugs: set[str]) -> None:
        today = __import__("time").strftime("%Y-%m-%d")
        self.file.write_text(json.dumps({s: today for s in sorted(slugs)}), encoding="utf-8")


class _DeadModel:
    """The promise in _save_dead_slugs: the file as it is now, minus what this
    process found alive, plus what it found dead. This process reads the file
    at its first probe, and a 200 clears a mark that is in the file at the
    time of the 200, whoever made it: a mark the Go fleet makes after the
    200 stays."""

    def __init__(self):
        self.file: set[str] = set()
        self.known: set[str] | None = None
        self.marked: set[str] = set()
        self.cleared: set[str] = set()

    def _probe(self):
        if self.known is None:
            self.known = set(self.file)

    def dead(self, slug):
        self._probe()
        self.known.add(slug)
        self.marked.add(slug)
        self.cleared.discard(slug)

    def alive(self, slug):
        self._probe()
        if slug not in self.known:
            # The file as it is now, with this process's unsaved changes over it.
            self.known = (self.file - self.cleared) | self.marked
        if slug in self.known:
            self.known.discard(slug)
            self.cleared.add(slug)
            self.marked.discard(slug)

    def flush(self):
        if self.marked or self.cleared:
            self.file = (self.file - self.cleared) | self.marked
            self.known = set(self.file)
        self.marked, self.cleared = set(), set()
        return sorted(self.file)


def _probe_then(record):
    """What the scraper does: ask whether to skip the slug, then record the answer."""
    def step(files, slug):
        A._is_dead(_PLAT, slug)
        record(_PLAT, slug)
    return step


def _real_flush(files):
    A.flush_dead_slugs()
    return sorted(files.on_disk())


def _go_edit(files, slug, add):
    files.go_writes(files.on_disk() | {slug} if add else files.on_disk() - {slug})


def _model_go_edit(m, slug, add):
    m.file = m.file | {slug} if add else m.file - {slug}


_DEAD_STEPS = [
    P.Step("dead", lambda rng: (rng.choice(_SLUGS),), _probe_then(A._mark_dead), _DeadModel.dead, compare=False),
    P.Step("alive", lambda rng: (rng.choice(_SLUGS),), _probe_then(A._mark_alive), _DeadModel.alive,
           compare=False),
    P.Step("go_edits", lambda rng: (rng.choice(_SLUGS), rng.random() < 0.5), _go_edit, _model_go_edit,
           compare=False),
    P.Step("flush", lambda rng: (), _real_flush, _DeadModel.flush),
]


def test_neither_writer_loses_the_others_dead_slug_changes(tmp_path, monkeypatch):
    folders = iter(range(10**6))

    def fresh():
        folder = tmp_path / f"d{next(folders)}"
        folder.mkdir()
        monkeypatch.setattr(A._dead_book, "folder", folder)
        return _DeadFiles(folder)

    try:
        P.stateful(fresh, _DeadModel, _DEAD_STEPS, length=(3, 16), seeds=range(300))
    finally:
        A.clear_dead_slugs()
        A._dead_book.deltas.reset()


def test_a_success_clears_a_mark_the_go_fleet_made_after_this_process_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(A._dead_book, "folder", tmp_path)
    files = _DeadFiles(tmp_path)
    try:
        A._is_dead(_PLAT, "b")                  # this process loads the (empty) file
        files.go_writes({"b"})                  # the Go fleet gets a 404 for b
        A._mark_alive(_PLAT, "b")               # later, this process gets a 200 for b
        A.flush_dead_slugs()
        assert "b" not in files.on_disk(), "b is live and still skipped"
    finally:
        A.clear_dead_slugs()
