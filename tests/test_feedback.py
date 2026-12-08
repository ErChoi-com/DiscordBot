"""✅/❌ feedback: the store, the reaction events and the catch-up scan that
turn reactions into labelled examples. Real SQLite (conftest points it at a
tmp file), real numpy; no model, no Discord."""

from __future__ import annotations

import asyncio
import itertools
import math
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import discord
import numpy as np
import pytest

from services import feedback_store, job_service
from watchers import feedback_hooks

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quality import properties as P  # noqa: E402
from quality import structures as S  # noqa: E402

SPACE = "nomic-embed-text-v1.5@768"
DIM = 8
BOT_ID = 1
ME = 42


@pytest.fixture(autouse=True)
def _reactions_on(monkeypatch):
    """JOBBOT_REACTIONS=0 in the test's environment must not turn these off."""
    monkeypatch.setattr(feedback_hooks, "ENABLED", True)


def _unit(*parts: tuple[int, float], noise: float = 0.0, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.normal(0, noise, DIM) if noise else np.zeros(DIM)
    for axis, weight in parts:
        v[axis] += weight
    return list(v / np.linalg.norm(v))


def _hit(i: int) -> list[float]:
    return _unit((0, 1.0), (1, 0.8), noise=0.25, seed=i)


def _record(message_id: int, vector: list[float], channel_id: int = 7, space: str = SPACE, link: str = "") -> None:
    assert feedback_store.record_sent(feedback_store.SentPost(
        message_id, channel_id, link or f"https://x.test/{message_id}", f"job {message_id}", vector, space))


def _react(message_id: int, kind: str, user: int = ME) -> None:
    assert feedback_store.add_reaction(message_id, user, kind)


# --------------------------------------------------------------------------
# the store
# --------------------------------------------------------------------------
def test_label_rules():
    L, D = feedback_store.LIKE, feedback_store.DISLIKE
    assert feedback_store.label_of({}) is None
    assert feedback_store.label_of({ME: {L}}) == 1
    assert feedback_store.label_of({ME: {D}}) == 0
    assert feedback_store.label_of({ME: {L, D}}) is None           # one person both ways: no verdict
    assert feedback_store.label_of({ME: {L}, 9: {D}}) is None      # a tie
    assert feedback_store.label_of({ME: {L}, 9: {L}, 8: {D}}) == 1  # the majority


def _examples(exclude_users: tuple[int, ...] = ()) -> list[feedback_store.Example]:
    """examples() as an outside reader sees it: through a read-only connection."""
    conn = sqlite3.connect(f"file:{feedback_store._DB_PATH}?mode=ro", uri=True)
    try:
        return feedback_store.examples(conn, exclude_users)
    finally:
        conn.close()


def test_an_example_follows_the_reactions_and_unreacting_removes_it():
    _record(1, _hit(0))
    assert _examples() == []

    _react(1, feedback_store.LIKE)
    assert [e.label for e in _examples()] == [1]                # a positive example
    _react(1, feedback_store.DISLIKE)                           # ✅ and ❌ from one person
    assert _examples() == []
    feedback_store.remove_reaction(1, ME, feedback_store.LIKE)  # the ❌ still stands: a negative
    assert [e.label for e in _examples()] == [0]
    feedback_store.remove_reaction(1, ME, feedback_store.DISLIKE)
    assert _examples() == []                                    # unreacted: no longer an example


def test_examples_carry_the_post_and_leave_out_excluded_users():
    _record(1, _hit(0), channel_id=7, link="https://x.test/a")
    _record(2, _hit(1), channel_id=8, link="https://x.test/b")
    _react(1, feedback_store.LIKE)
    _react(2, feedback_store.DISLIKE, user=BOT_ID)              # a test user's reaction only

    [only] = _examples(exclude_users=(BOT_ID,))
    assert (only.message_id, only.channel_id, only.link, only.title, only.label) == (1, 7, "https://x.test/a",
                                                                                      "job 1", 1)
    assert [e.label for e in _examples()] == [1, 0]


# --------------------------------------------------------------------------
# reaction events
# --------------------------------------------------------------------------
class _Client:
    def __init__(self, channels: dict[int, Any] | None = None) -> None:
        self.user = SimpleNamespace(id=BOT_ID)
        self._channels = channels or {}

    def get_channel(self, channel_id: int) -> Any:
        return self._channels.get(channel_id)


def _recorder(client: _Client | None = None) -> tuple[feedback_hooks.FeedbackRecorder, list[Any]]:
    spawned: list[Any] = []
    return feedback_hooks.FeedbackRecorder(client or _Client(), spawned.append), spawned  # type: ignore[arg-type]


def _payload(message_id: int, emoji: str, user: int = ME) -> Any:
    return SimpleNamespace(message_id=message_id, user_id=user, emoji=emoji)


def test_reaction_events_label_recorded_posts_only():
    recorder, _ = _recorder()
    _record(1, _hit(0))

    async def go() -> None:
        await recorder.on_reaction(_payload(1, "✅", user=BOT_ID), added=True)  # the bot's own button
        await recorder.on_reaction(_payload(1, "🔥"), added=True)               # not a verdict
        await recorder.on_reaction(_payload(2, "✅"), added=True)               # a message never recorded
    asyncio.run(go())
    assert _examples() == []

    asyncio.run(recorder.on_reaction(_payload(1, "✔️"), added=True))
    assert [e.label for e in _examples()] == [1]
    asyncio.run(recorder.on_reaction(_payload(1, "✔️"), added=False))
    assert _examples() == []


class _Users:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids

    def __aiter__(self) -> Any:
        async def gen() -> Any:
            for i in self.ids:
                yield SimpleNamespace(id=i)
        return gen()


class _Reaction:
    def __init__(self, emoji: str, users: list[int]) -> None:
        self.emoji = emoji
        self.me = BOT_ID in users
        self.count = len(users)
        self.users_calls = 0
        self._users = users

    def users(self) -> _Users:
        self.users_calls += 1
        return _Users(self._users)


class _HistoryChannel(discord.abc.Messageable):
    def __init__(self, messages: list[Any]) -> None:
        self.messages = messages

    async def _get_channel(self) -> Any:  # pragma: no cover - abstract on Messageable
        return self

    def history(self, **_: Any) -> Any:
        messages = self.messages

        async def gen() -> Any:
            for message in messages:
                yield message
        return gen()


def test_catch_up_reads_missed_reactions_and_is_idempotent():
    for message_id in (1, 2, 3):
        _record(message_id, _hit(message_id))
    _react(3, feedback_store.LIKE)  # stored, then taken back while the bot was down
    only_bot = _Reaction("✅", [BOT_ID])
    messages = [
        SimpleNamespace(id=1, reactions=[_Reaction("✅", [BOT_ID, ME]), only_bot]),
        SimpleNamespace(id=2, reactions=[_Reaction("❌", [BOT_ID, ME]), _Reaction("🔥", [ME])]),
        SimpleNamespace(id=3, reactions=[_Reaction("✅", [BOT_ID])]),
        SimpleNamespace(id=99, reactions=[_Reaction("✅", [ME])]),  # not a recorded post
    ]
    recorder, _ = _recorder(_Client({7: _HistoryChannel(messages)}))

    assert asyncio.run(recorder.catch_up([7])) == 3
    labels = sorted(e.label for e in _examples())
    assert labels == [0, 1]                      # 1 liked, 2 disliked, 3 cleared
    assert only_bot.users_calls == 0             # no request for a reaction only the bot gave

    assert asyncio.run(recorder.catch_up([7])) == 3
    assert sorted(e.label for e in _examples()) == labels


def test_catch_up_starts_once_per_process():
    recorder, spawned = _recorder()
    recorder.start_catch_up([7])
    recorder.start_catch_up([7])
    assert len(spawned) == 1
    spawned[0].close()


class _Message:
    def __init__(self, message_id: int, fail: bool = False) -> None:
        self.id = message_id
        self.fail = fail
        self.reactions: list[str] = []

    async def add_reaction(self, emoji: str) -> None:
        if self.fail:
            raise discord.HTTPException(SimpleNamespace(status=403, reason="Forbidden"), "missing permission")
        self.reactions.append(emoji)


def test_off_the_layer_adds_no_buttons_and_records_nothing(monkeypatch):
    monkeypatch.setattr(feedback_hooks, "ENABLED", False)
    monkeypatch.setattr(feedback_hooks, "_current_space", lambda: SPACE)
    recorder, spawned = _recorder()
    item = {"link": "https://x.test/9", "title": "FPGA Intern", job_service.SEMANTIC_VECTOR_KEY: _hit(0)}
    message = _Message(9)

    recorder.on_sent(7, item)(message)
    recorder.start_catch_up([7])

    assert spawned == [] and message.reactions == [] and not feedback_store.is_recorded(9)


def test_a_sent_post_is_recorded_and_gets_both_buttons(monkeypatch):
    monkeypatch.setattr(feedback_hooks, "_current_space", lambda: SPACE)
    recorder, spawned = _recorder()
    item = {"link": "https://x.test/9", "title": "FPGA Intern", job_service.SEMANTIC_VECTOR_KEY: _hit(0)}
    message = _Message(9)

    recorder.on_sent(7, item)(message)
    asyncio.run(spawned[0])

    assert message.reactions == ["✅", "❌"]
    assert feedback_store.is_recorded(9)
    failing = _Message(10, fail=True)
    recorder.on_sent(7, dict(item, link="https://x.test/10"))(failing)
    asyncio.run(spawned[1])                       # logged, never raised
    assert feedback_store.is_recorded(10)


def test_send_watcher_message_hands_the_sent_message_to_on_sent(tmp_path: Path, monkeypatch):
    from state.store import RuntimeStore
    from tests.test_watcher_dedup_resilience import _ChannelClient, _health, _make_config, _SendableChannel
    from watchers.manager import WatcherManager

    async def _never_skip(*args: Any, **kwargs: Any) -> bool:
        return False

    class _Channel(_SendableChannel):
        async def send(self, content: str | None = None, embeds: object | None = None) -> Any:
            await super().send(content, embeds)
            return SimpleNamespace(id=555)

    manager = WatcherManager(client=_ChannelClient(_Channel()), config=_make_config(tmp_path),
                             store=RuntimeStore(tmp_path / ".bot_state.json"), health=_health())
    got: list[Any] = []

    async def go() -> bool:
        monkeypatch.setattr(manager, "should_skip_duplicate_message", _never_skip)
        return await manager.send_watcher_message(9091, "[Site] Job\nhttps://x.test/1", on_sent=got.append)

    assert asyncio.run(go()) is True
    assert [m.id for m in got] == [555]


# --------------------------------------------------------------------------
# the gate's posting vector
# --------------------------------------------------------------------------
def test_posting_vector_is_the_normalized_sum():
    v = job_service._posting_vector([[1.0, 0.0], [0.0, 1.0]])
    assert list(v) == pytest.approx([math.sqrt(0.5), math.sqrt(0.5)])


# --------------------------------------------------------------------------
# rules, over generated reactions
# --------------------------------------------------------------------------
_USERS = [ME, 9, 8, 7]
_KINDS = [feedback_store.LIKE, feedback_store.DISLIKE]


def _stored(message_id: int) -> set[tuple[int, str]]:
    conn = sqlite3.connect(f"file:{feedback_store._DB_PATH}?mode=ro", uri=True)
    try:
        return {(int(u), str(k)) for u, k in conn.execute(
            "SELECT user_id, kind FROM reactions WHERE message_id = ?", (message_id,))}
    finally:
        conn.close()


def test_a_posts_reactions_are_a_set_of_user_and_kind():
    """Clicking twice is one reaction, unclicking what was never clicked is
    nothing, and another post's reactions never leak in."""
    ids = itertools.count(1000)

    def make():
        message_id = next(ids)
        feedback_store.add_reaction(message_id + 10**6, ME, feedback_store.LIKE)   # a neighbour's
        return message_id

    S.behaves_like_set(make, lambda rng: (rng.choice(_USERS), rng.choice(_KINDS)),
                       add=lambda m, r: feedback_store.add_reaction(m, *r),
                       remove=lambda m, r: feedback_store.remove_reaction(m, *r),
                       contains=lambda m, r: r in _stored(m), members=_stored, seeds=range(60))


def _votes(rng) -> dict[int, set[str]]:
    return {user: set(rng.sample(_KINDS, rng.randint(0, 2))) for user in rng.sample(_USERS, rng.randint(0, 4))}


def test_swapping_like_and_dislike_for_everyone_flips_the_label():
    swap = {feedback_store.LIKE: feedback_store.DISLIKE, feedback_store.DISLIKE: feedback_store.LIKE}
    P.metamorphic(feedback_store.label_of, _votes,
                  change=lambda votes: {u: {swap[k] for k in ks} for u, ks in votes.items()},
                  expect=lambda a, b: b == (None if a is None else 1 - a), seeds=range(500))


def test_one_more_like_never_lowers_the_label():
    """Ordered dislike < no verdict < like: a new person liking a post can
    only move it up."""
    rank = {0: -1, None: 0, 1: 1}
    P.monotonic(lambda votes: rank[feedback_store.label_of(votes)],
                lambda rng: (v := _votes(rng), {**v, 99: {feedback_store.LIKE}}), seeds=range(500))


def test_catch_up_storage_leaves_exactly_what_discord_shows_and_twice_is_once():
    ids = itertools.count(5000)

    def system(rng):
        message_id = next(ids)
        for user, kind in rng.sample(list(itertools.product(_USERS, _KINDS)), rng.randint(0, 5)):
            feedback_store.add_reaction(message_id, user, kind)
        present = set(rng.sample(list(itertools.product(_USERS, _KINDS)), rng.randint(0, 5)))
        return message_id, present

    def act(case):
        message_id, present = case
        assert feedback_store.replace_reactions(message_id, present)
        assert _stored(message_id) == present
    P.idempotent_in_place(act, system, observe=lambda case: _stored(case[0]), seeds=range(80))
