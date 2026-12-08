"""✅/❌ on every job post, and what people answer: labelled examples for the
semantic model (scripts/export_reaction_labels.py turns them into positive and
negative pairs). Reactions never filter anything; the semantic gate alone does.

- FeedbackRecorder.on_sent(): handed to send_watcher_message; records the sent
  post with the vector the gate judged it by, then adds ✅ and ❌ to it (in a
  task of its own, so a reaction rate limit never holds up the next send).
- FeedbackRecorder.on_reaction(): the gateway's raw reaction events, for any
  message however old. The bot's own reactions and any emoji that is not a
  verdict are ignored; so are messages it never recorded.
- FeedbackRecorder.catch_up(): reactions given while the bot was down are
  never replayed by Discord, so once per process it reads the recorded posts
  of the last CATCH_UP_DAYS back from each channel's history.

JOBBOT_REACTIONS=0 turns it off: posts get no ✅/❌ and nothing is recorded.
The Rocchio veto that once ran here was removed 2026-11-11: on held-out
reactions it ranked no better than the channel's keywords alone.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Coroutine, Iterable
from datetime import datetime, timedelta, timezone
from typing import Any

import discord

from services import feedback_store, job_service

VOTE_EMOJIS = ("✅", "❌")
CATCH_UP_DAYS = 7
#: Seconds between channels in a catch-up scan: history and reaction reads
#: share Discord's rate limits with the watchers' own sends.
CATCH_UP_PAUSE_SECONDS = 1.0
#: Read once at import: the layer is on or off for the life of the process.
ENABLED = os.environ.get("JOBBOT_REACTIONS", "").strip() != "0"


def _kept_by_users(present: Iterable[tuple[int, str]], bot_id: int | None) -> set[tuple[int, str]]:
    return {(user_id, kind) for user_id, kind in present if user_id != bot_id}


class FeedbackRecorder:
    """Records sent job posts and the reactions people give them."""

    def __init__(self, client: discord.Client, spawn: Callable[[Coroutine[Any, Any, Any]], Any]) -> None:
        self.client = client
        self._spawn = spawn
        self._caught_up = False

    def _bot_id(self) -> int | None:
        user = self.client.user
        return user.id if user is not None else None

    def on_sent(self, channel_id: int, item: dict[str, Any]) -> Callable[[discord.Message], None]:
        """A send_watcher_message callback for one job post."""
        if not ENABLED:
            return lambda message: None
        vector = item.get(job_service.SEMANTIC_VECTOR_KEY)
        link = str(item.get("link") or "")
        title = str(item.get("title") or "")

        def sent(message: discord.Message) -> None:
            self._spawn(self._after_send(message, channel_id, link, title, vector))

        return sent

    async def _after_send(self, message: discord.Message, channel_id: int, link: str, title: str,
                          vector: Any) -> None:
        if vector is not None:
            space = await asyncio.to_thread(_current_space)
            if space:
                post = feedback_store.SentPost(message.id, channel_id, link, title, list(vector), space)
                await asyncio.to_thread(feedback_store.record_sent, post)
        for emoji in VOTE_EMOJIS:
            try:
                await message.add_reaction(emoji)
            except discord.HTTPException as exc:  # Forbidden and NotFound included
                print(f"[feedback] could not add {emoji} to message {message.id} in {channel_id}: {exc}")
                return

    async def on_reaction(self, payload: discord.RawReactionActionEvent, added: bool) -> None:
        """One raw reaction event. payload.member is None on removal, so the
        bot is recognised by user id on both."""
        if not ENABLED or payload.user_id == self._bot_id():
            return
        kind = feedback_store.kind_of(str(payload.emoji))
        if kind is None:
            return
        if not await asyncio.to_thread(feedback_store.is_recorded, payload.message_id):
            return
        change = feedback_store.add_reaction if added else feedback_store.remove_reaction
        await asyncio.to_thread(change, payload.message_id, payload.user_id, kind)

    def start_catch_up(self, channel_ids: Iterable[int]) -> None:
        """Once per process: on_ready fires again on every reconnect."""
        if not ENABLED or self._caught_up:
            return
        self._caught_up = True
        self._spawn(self.catch_up(list(channel_ids)))

    async def catch_up(self, channel_ids: list[int]) -> int:
        """Re-read the reactions on recorded posts from the last CATCH_UP_DAYS.
        Returns how many posts were synced."""
        synced = 0
        after = datetime.now(timezone.utc) - timedelta(days=CATCH_UP_DAYS)
        for channel_id in channel_ids:
            wanted = await asyncio.to_thread(feedback_store.recent_message_ids, channel_id, CATCH_UP_DAYS)
            channel = self.client.get_channel(channel_id)
            if not wanted or not isinstance(channel, discord.abc.Messageable):
                continue
            try:
                synced += await self._catch_up_channel(channel, wanted, after)
            except discord.HTTPException as exc:
                print(f"[feedback] catch-up stopped in channel {channel_id}: {exc}")
            await asyncio.sleep(CATCH_UP_PAUSE_SECONDS)
        if synced:
            print(f"[feedback] caught up on reactions to {synced} post(s)")
        return synced

    async def _catch_up_channel(self, channel: discord.abc.Messageable, wanted: set[int], after: datetime) -> int:
        synced = 0
        async for message in channel.history(after=after, limit=None):
            if message.id not in wanted:
                continue
            present: set[tuple[int, str]] = set()
            for reaction in message.reactions:
                kind = feedback_store.kind_of(str(reaction.emoji))
                if kind is None or reaction.count - (1 if reaction.me else 0) <= 0:
                    continue  # nobody but the bot: no request for the users
                async for user in reaction.users():
                    present.add((user.id, kind))
            await asyncio.to_thread(
                feedback_store.replace_reactions, message.id, _kept_by_users(present, self._bot_id())
            )
            synced += 1
        return synced


def _current_space() -> str:
    model = job_service.load_semantic_plugin_model()
    return job_service.semantic_vector_space(model) if model is not None else ""
