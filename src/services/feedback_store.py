"""The ✅/❌ verdicts people give the job posts a watcher sends.

One row per sent post, written when the bot sends it: the Discord message id,
the channel, the posting, and the vector the semantic gate judged it by
(job_service.SEMANTIC_VECTOR_KEY), so a reaction later needs no model run.
Reactions are kept per (message, user, kind) and a post's label is derived
from them, so taking one reaction back leaves the other standing, and taking
the last one back unlabels the post: examples() is always the current set of
positive and negative examples, never a log of what was once said.

The bot is this file's only writer. Like jba.description_cache, every entry
point tolerates an unusable store: feedback sharpens the gate, and a gate that
cannot reach its feedback judges as it did before, never fails.
"""

from __future__ import annotations

import sqlite3
from array import array
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "feedback" / "reactions.db"

LIKE = "like"
DISLIKE = "dislike"
#: Reactions read as a verdict; anything else on a post is ignored.
EMOJI_KINDS = {"✅": LIKE, "✔️": LIKE, "☑️": LIKE, "❌": DISLIKE, "✖️": DISLIKE, "❎": DISLIKE}


@dataclass(frozen=True)
class SentPost:
    """What the gate knew about a post when the bot sent it."""
    message_id: int
    channel_id: int
    link: str
    title: str
    vector: Sequence[float]
    space: str


@dataclass(frozen=True)
class Example:
    """One labelled post: 1 liked (a positive example), 0 disliked (a negative)."""
    message_id: int
    channel_id: int
    link: str
    title: str
    label: int
    sent_at: str


def kind_of(emoji: str) -> str | None:
    return EMOJI_KINDS.get(str(emoji))


def _now() -> datetime:
    return datetime.now(timezone.utc)


@contextmanager
def _opened() -> Iterator[sqlite3.Connection | None]:
    """A connection for one call, always closed after it; None when the store
    is unusable. Not one per thread: reactions are written from
    asyncio.to_thread's pool, whose threads would each keep a handle open
    for good. A call is a few rows, so opening costs next to nothing."""
    conn = None
    try:
        _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(_DB_PATH), timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=10000")
        _ensure_schema(conn)
    except (sqlite3.Error, OSError) as exc:
        print(f"[feedback] store unavailable ({exc}); reactions are not recorded")
        if conn is not None:
            conn.close()
        conn = None
    try:
        yield conn
    finally:
        if conn is not None:
            conn.close()


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sent_posts (
            message_id INTEGER PRIMARY KEY,
            channel_id INTEGER NOT NULL,
            link       TEXT NOT NULL,
            title      TEXT NOT NULL,
            vector     BLOB NOT NULL,   -- float32, unit length: normalize(title + content) in `space`
            space      TEXT NOT NULL,   -- embedding space; vectors of another are never mixed in
            explored   INTEGER NOT NULL DEFAULT 0,   -- unused since the veto was removed
            sent_at    TEXT NOT NULL    -- ISO 8601, UTC
        );
        CREATE INDEX IF NOT EXISTS idx_sent_posts_channel ON sent_posts (channel_id, sent_at);
        CREATE TABLE IF NOT EXISTS reactions (
            message_id INTEGER NOT NULL,
            user_id    INTEGER NOT NULL,
            kind       TEXT NOT NULL,   -- like / dislike
            at         TEXT NOT NULL,
            PRIMARY KEY (message_id, user_id, kind)
        );
        """
    )
    conn.commit()


def _blob(vector: Sequence[float]) -> bytes:
    return array("f", (float(x) for x in vector)).tobytes()


def _write(sql: str, params: tuple, what: str) -> bool:
    with _opened() as conn:
        if conn is None:
            return False
        try:
            conn.execute(sql, params)
            conn.commit()
        except sqlite3.Error as exc:
            print(f"[feedback] could not {what}: {exc}")
            return False
        return True


def _read(sql: str, params: tuple, what: str) -> list[tuple] | None:
    """Rows, or None when the store is down or the read failed (logged)."""
    with _opened() as conn:
        if conn is None:
            return None
        try:
            return conn.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            print(f"[feedback] could not {what}: {exc}")
            return None


def record_sent(post: SentPost) -> bool:
    return _write(
        "INSERT OR REPLACE INTO sent_posts (message_id, channel_id, link, title, vector, space,"
        " sent_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (post.message_id, post.channel_id, post.link, post.title, _blob(post.vector),
         post.space, _now().isoformat()),
        f"record message {post.message_id}",
    )


def is_recorded(message_id: int) -> bool:
    rows = _read("SELECT 1 FROM sent_posts WHERE message_id = ?", (message_id,), f"look up message {message_id}")
    return bool(rows)


def add_reaction(message_id: int, user_id: int, kind: str) -> bool:
    return _write(
        "INSERT OR IGNORE INTO reactions (message_id, user_id, kind, at) VALUES (?, ?, ?, ?)",
        (message_id, user_id, kind, _now().isoformat()),
        f"record a reaction on {message_id}",
    )


def remove_reaction(message_id: int, user_id: int, kind: str) -> bool:
    return _write(
        "DELETE FROM reactions WHERE message_id = ? AND user_id = ? AND kind = ?",
        (message_id, user_id, kind),
        f"remove a reaction on {message_id}",
    )


def replace_reactions(message_id: int, present: set[tuple[int, str]]) -> bool:
    """Make the stored reactions on one post exactly `present` (user, kind):
    what a catch-up scan read from Discord, so running it twice changes nothing."""
    with _opened() as conn:
        if conn is None:
            return False
        try:
            stored = {(int(u), str(k)) for u, k in conn.execute(
                "SELECT user_id, kind FROM reactions WHERE message_id = ?", (message_id,))}
            for user_id, kind in stored - present:
                conn.execute("DELETE FROM reactions WHERE message_id = ? AND user_id = ? AND kind = ?",
                             (message_id, user_id, kind))
            now = _now().isoformat()
            for user_id, kind in present - stored:
                conn.execute("INSERT OR IGNORE INTO reactions (message_id, user_id, kind, at) VALUES (?, ?, ?, ?)",
                             (message_id, user_id, kind, now))
            conn.commit()
        except sqlite3.Error as exc:
            print(f"[feedback] could not sync reactions on {message_id}: {exc}")
            return False
        return True


def label_of(kinds_by_user: dict[int, set[str]]) -> int | None:
    """A post's label from its reactions: each person's vote is like, dislike
    or nothing (both from one person cancel); the majority wins, a tie is none."""
    votes: Counter[int] = Counter()
    for kinds in kinds_by_user.values():
        if kinds == {LIKE}:
            votes[1] += 1
        elif kinds == {DISLIKE}:
            votes[0] += 1
    if votes[1] == votes[0]:
        return None
    return 1 if votes[1] > votes[0] else 0


def examples(conn: sqlite3.Connection, exclude_users: Iterable[int] = ()) -> list[Example]:
    """Every labelled post, oldest first, from reactions as they stand now.

    Takes its connection: readers outside the bot open the store read-only
    (`file:...?mode=ro`); the bot is its only writer. Reactions from
    `exclude_users` are left out before labelling, so a test user's
    reactions never become examples."""
    skip = {int(u) for u in exclude_users}
    by_message: dict[int, dict[int, set[str]]] = {}
    for message_id, user_id, kind in conn.execute("SELECT message_id, user_id, kind FROM reactions"):
        if int(user_id) not in skip:
            by_message.setdefault(int(message_id), {}).setdefault(int(user_id), set()).add(str(kind))
    out: list[Example] = []
    for message_id, channel_id, link, title, sent_at in conn.execute(
            "SELECT message_id, channel_id, link, title, sent_at FROM sent_posts ORDER BY sent_at"):
        label = label_of(by_message.get(int(message_id), {}))
        if label is not None:
            out.append(Example(int(message_id), int(channel_id), str(link), str(title), label, str(sent_at)))
    return out


def recent_message_ids(channel_id: int, days: int) -> set[int]:
    """Posts recorded for a channel in the last `days`: what a catch-up scan looks for."""
    since = (_now() - timedelta(days=days)).isoformat()
    rows = _read("SELECT message_id FROM sent_posts WHERE channel_id = ? AND sent_at >= ?",
                 (channel_id, since), f"list channel {channel_id}")
    return {int(r[0]) for r in rows or []}
