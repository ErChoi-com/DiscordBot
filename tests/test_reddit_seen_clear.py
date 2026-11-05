"""Clearing a channel's Reddit seen list has to reach a watcher that is already running.

The poll loop loaded the seen file once and rewrote it from memory after every
post, so .clearredditseen (and the MCP clear_seen_reddit) was undone by the
next post and never let anything repost until the bot restarted.
"""

from __future__ import annotations

import asyncio
import json

from services import reddit_service


class _Stop(Exception):
    pass


def test_a_running_watcher_reposts_after_its_seen_list_is_cleared(tmp_path, monkeypatch):
    state_file = tmp_path / ".reddit_seen_42.json"
    post = {"id": "p1", "link": "https://i.redd.it/a.jpg"}
    monkeypatch.setattr(reddit_service, "scrape_subreddit_media", lambda **_: [dict(post)])

    sleeps = {"n": 0}

    async def _sleep(_seconds):
        sleeps["n"] += 1
        if sleeps["n"] == 1:
            reddit_service.clear_channel_seen_files(tmp_path, 42)
            return
        raise _Stop

    monkeypatch.setattr(reddit_service.asyncio, "sleep", _sleep)
    posted: list[str] = []

    try:
        asyncio.run(reddit_service.poll_subreddit_media(
            subreddit="pics",
            post_callback=lambda item: posted.append(item["id"]),
            state_file=state_file,
        ))
    except _Stop:
        pass

    assert posted == ["p1", "p1"]


def test_clearing_covers_every_subreddit_file_and_the_seen_urls(tmp_path):
    for name in (".reddit_seen_7.json", ".reddit_seen_7_pics.json", ".reddit_seen_70.json"):
        (tmp_path / name).write_text(json.dumps({"seen_ids": ["a"], "seen_urls": ["u"]}), encoding="utf-8")

    assert reddit_service.clear_channel_seen_files(tmp_path, 7) == 2

    for name in (".reddit_seen_7.json", ".reddit_seen_7_pics.json"):
        assert json.loads((tmp_path / name).read_text(encoding="utf-8")) == {"seen_ids": [], "seen_urls": []}
    # Another channel whose ID merely starts with 7 is left alone.
    assert json.loads((tmp_path / ".reddit_seen_70.json").read_text(encoding="utf-8"))["seen_ids"] == ["a"]
