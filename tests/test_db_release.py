"""Daily jobs.db GitHub release: snapshot, compression, publish, prune.

The database, VACUUM INTO, the compressor and the subprocess are all real.
`gh` is tests/fixtures/fake_gh.py, run as a real process, holding release
state in a JSON file -- so what these assert is what the bot would have sent
to GitHub, and the uploaded asset is opened and read back.
"""
from __future__ import annotations

import gzip
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.jba import db_release, description_cache, merge_data  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quality import properties as P  # noqa: E402

FAKE_GH = Path(__file__).parent / "fixtures" / "fake_gh.py"
REPO = "someone/somerepo"
DAY = "2026-09-22"


@pytest.fixture
def gh(tmp_path, monkeypatch):
    state = tmp_path / "gh" / "state.json"
    state.parent.mkdir()
    monkeypatch.setenv("FAKE_GH_STATE", str(state))
    monkeypatch.delenv("FAKE_GH_FAIL", raising=False)
    monkeypatch.setattr(db_release, "_gh_argv", lambda: [sys.executable, str(FAKE_GH)])

    class GH:
        def state(self) -> dict:
            return json.loads(state.read_text()) if state.exists() else {"releases": {}, "calls": []}

        def seed(self, tags: list[str]) -> None:
            state.write_text(json.dumps({"releases": {t: {} for t in tags}, "calls": []}))

        def subcommands(self) -> list[str]:
            return [c[1] for c in self.state()["calls"]]

    return GH()


def _make_db(path: Path, days: dict[str, int], *, deleted: int = 0) -> None:
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL")
    merge_data._init_tables(conn)
    description_cache._ensure_schema(conn)
    for day, n in days.items():
        conn.executemany(
            "INSERT INTO jobs (date_key, dedup_key, scraped_at, data) VALUES (?, ?, ?, ?)",
            [(day, f"{day}-{i}", f"{day}T00:00", json.dumps({"i": i, "pad": "p" * 2000}))
             for i in range(n)],
        )
    if deleted:
        conn.executemany(
            "INSERT INTO jobs (date_key, dedup_key, scraped_at, data) VALUES ('2026-09-01', ?, '', ?)",
            [(f"old-{i}", "x" * 2000) for i in range(deleted)],
        )
        conn.commit()
        conn.execute("DELETE FROM jobs WHERE date_key = '2026-09-01'")
    conn.execute(
        "INSERT INTO job_descriptions (url_key, body, status, fetched_at) VALUES ('u', 'b', 'ok', 't')"
    )
    conn.commit()
    conn.close()


def _on_disk(db: Path) -> int:
    wal = db.with_name(db.name + "-wal")
    return db.stat().st_size + (wal.stat().st_size if wal.exists() else 0)


def _open_asset(path: Path, tmp_path: Path) -> sqlite3.Connection:
    out = tmp_path / "restored.db"
    if path.suffix == ".zst":
        from compression import zstd
        out.write_bytes(zstd.decompress(path.read_bytes()))
    else:
        out.write_bytes(gzip.decompress(path.read_bytes()))
    return sqlite3.connect(str(out))


# ---------------------------------------------------------------- snapshot


def test_snapshot_is_consistent_under_a_live_writer_and_drops_free_pages(tmp_path):
    db = tmp_path / "jobs.db"
    _make_db(db, {DAY: 200}, deleted=2000)
    on_disk = _on_disk(db)

    # Committed rows still sitting in the WAL must be in the copy; a writer's
    # uncommitted rows must not.
    writer = sqlite3.connect(str(db))
    writer.execute("INSERT INTO jobs (date_key, dedup_key, scraped_at, data) VALUES (?, 'late', '', '{}')", (DAY,))
    writer.commit()
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("INSERT INTO jobs (date_key, dedup_key, scraped_at, data) VALUES (?, 'dirty', '', '{}')", (DAY,))
    try:
        stats = db_release.snapshot(db, tmp_path / "snap.db")
    finally:
        writer.rollback()
        writer.close()

    snap = sqlite3.connect(str(tmp_path / "snap.db"))
    keys = {r[0] for r in snap.execute("SELECT dedup_key FROM jobs")}
    snap.close()
    assert "late" in keys and "dirty" not in keys
    assert stats["jobs"] == 201 and stats["days"] == {DAY: 201}
    assert stats["descriptions"] == 1
    # 2,000 deleted rows' worth of free pages stay behind.
    assert stats["bytes"] < on_disk * 0.3, (stats["bytes"], on_disk)


def _decompress(path):
    if path.suffix == ".zst":
        from compression import zstd
        return zstd.decompress(path.read_bytes())
    return gzip.decompress(path.read_bytes())


def test_compress_round_trips(tmp_path):
    names = iter(range(10**6))

    def payloads(rng):
        kind = rng.choice(["repeats", "random", "past_one_chunk"])   # empty: see the xfail below
        if kind == "repeats":
            return rng.choice([b"jobs ", b"\x00", b"ab"]) * rng.randint(1, 50_000)
        size = rng.randint(1, 5_000) if kind == "random" else (1 << 20) + rng.randint(1, 4096)
        return rng.randbytes(size)

    def compress(data):
        src = tmp_path / f"blob{next(names)}.db"
        src.write_bytes(data)
        out = db_release.compress(src, src)
        assert out.name in (src.name + ".zst", src.name + ".gz")
        return out

    P.round_trip(compress, _decompress, payloads, seeds=range(40))


def test_an_empty_file_round_trips_too(tmp_path):
    src = tmp_path / "empty.db"
    src.write_bytes(b"")
    assert _decompress(db_release.compress(src, src)) == b""


def test_a_database_compresses_well(tmp_path):
    src = tmp_path / "blob.db"
    src.write_bytes(b"jobs " * 200_000)
    out = db_release.compress(src, src)
    assert out.stat().st_size < src.stat().st_size / 20


# ---------------------------------------------------------------- publish


def test_publish_uploads_a_readable_database(tmp_path, gh):
    db = tmp_path / "jobs.db"
    _make_db(db, {"2026-09-22": 30, "2026-09-23": 12})

    assert db_release.publish("2026-09-23", db_path=db, repo=REPO) is True

    rel = gh.state()["releases"]["jobs-db-2026-09-23"]
    assert rel["repo"] == REPO
    restored = _open_asset(Path(rel["asset"]), tmp_path)
    assert restored.execute("SELECT count(*) FROM jobs").fetchone()[0] == 42
    assert restored.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    restored.close()
    assert "**42 jobs** over 2 day(s)" in rel["notes"]
    assert "| 2026-09-23 | 12 |" in rel["notes"]
    create = next(c for c in gh.state()["calls"] if c[1] == "create")
    assert create[create.index("--title") + 1] == "jobs.db 2026-09-23"


def test_publish_is_idempotent_within_a_day(tmp_path, gh):
    db = tmp_path / "jobs.db"
    _make_db(db, {DAY: 5})
    assert db_release.publish(DAY, db_path=db, repo=REPO)
    assert db_release.publish(DAY, db_path=db, repo=REPO)
    assert gh.subcommands().count("create") == 1


def test_prune_keeps_the_newest_snapshots_and_nothing_else_is_touched(tmp_path, gh):
    old = [f"jobs-db-2026-09-{d:02d}" for d in range(1, 16)]  # 15 older days
    gh.seed(old + ["v1.0", "jobs-db-notes"])
    db = tmp_path / "jobs.db"
    _make_db(db, {DAY: 3})

    assert db_release.publish(DAY, db_path=db, repo=REPO)

    left = set(gh.state()["releases"])
    snapshots = sorted(t for t in left if t.startswith("jobs-db-2026"))
    assert len(snapshots) == db_release.KEEP
    assert snapshots[-1] == f"jobs-db-{DAY}"
    assert snapshots[0] == "jobs-db-2026-09-06"  # 1st..5th went
    # Unrelated releases, including one that merely shares the prefix, stay.
    assert {"v1.0", "jobs-db-notes"} <= left
    deletes = [c for c in gh.state()["calls"] if c[1] == "delete"]
    assert all("--cleanup-tag" in c and "--yes" in c for c in deletes)


def test_a_failed_upload_is_retried_next_cycle_not_tomorrow(tmp_path, gh, monkeypatch):
    db = tmp_path / "jobs.db"
    _make_db(db, {DAY: 3})
    monkeypatch.setattr(merge_data, "_DB_PATH", db)
    monkeypatch.setattr(db_release, "github_repo", lambda: REPO)
    monkeypatch.setattr(db_release, "_last_release_day", None)
    monkeypatch.setenv("JBA_DB_RELEASE", "1")

    monkeypatch.setenv("FAKE_GH_FAIL", "create")
    assert db_release.publish_daily() is False
    assert db_release._last_release_day is None
    assert gh.state()["releases"] == {}

    monkeypatch.delenv("FAKE_GH_FAIL")
    assert db_release.publish_daily() is True
    assert len(gh.state()["releases"]) == 1
    # Done for the day: a later cycle does not even ask GitHub.
    calls = len(gh.state()["calls"])
    assert db_release.publish_daily() is False
    assert len(gh.state()["calls"]) == calls


def test_off_by_default_makes_no_calls(tmp_path, gh, monkeypatch):
    monkeypatch.delenv("JBA_DB_RELEASE", raising=False)
    monkeypatch.setattr(db_release, "_last_release_day", None)
    assert db_release.publish_daily() is False
    assert gh.state()["calls"] == []


@pytest.mark.parametrize("url,expected", [
    ("https://github.com/ErChoi-com/DiscordBot.git", "ErChoi-com/DiscordBot"),
    ("https://github.com/ErChoi-com/DiscordBot", "ErChoi-com/DiscordBot"),
    ("git@github.com:ErChoi-com/DiscordBot.git", "ErChoi-com/DiscordBot"),
    ("https://gitlab.com/someone/repo.git", None),
])
def test_github_repo_from_the_push_remote(monkeypatch, url, expected):
    monkeypatch.setattr(merge_data, "_resolve_remote", lambda: "DiscordBot")
    monkeypatch.setattr(merge_data, "_run_git", lambda argv, context: (0, url + "\n"))
    assert db_release.github_repo() == expected


def test_github_repo_resolves_this_checkout():
    # The real remote of this repository, through the real git.
    repo = db_release.github_repo()
    if repo is None:
        pytest.skip("no GitHub remote in this checkout")
    assert repo.count("/") == 1
