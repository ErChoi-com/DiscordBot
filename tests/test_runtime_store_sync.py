"""The bot and the MCP server both write .bot_state.json.

The bot used to load it once and rewrite the whole file from memory on every
save, so an MCP change (a setting, a cleared seen list) was undone by the
bot's next save. A save now merges in what changed on disk since the store
last synced, and refresh_if_changed pulls outside edits in between saves.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from state.store import RuntimeStore, merge_state_payloads  # noqa: E402

BOT = 111
OTHER = 222


def _bot_and_outsider(tmp_path: Path) -> tuple[RuntimeStore, RuntimeStore]:
    path = tmp_path / ".bot_state.json"
    seed = RuntimeStore(path)
    seed.channel_job_settings[BOT] = {"keywords": "python", "radius_miles": 25, "enabled": True}
    seed.channel_job_seen[BOT] = dict.fromkeys(["https://x/1", "https://x/2"])
    seed.save()

    bot = RuntimeStore(path)
    bot.load()
    outsider = RuntimeStore(path)
    outsider.load()
    return bot, outsider


def _on_disk(store: RuntimeStore) -> dict:
    return json.loads(store.state_path.read_text(encoding="utf-8"))


def test_a_bot_save_keeps_a_setting_changed_by_another_writer(tmp_path):
    bot, outsider = _bot_and_outsider(tmp_path)

    outsider.update_job_setting(BOT, "radius_miles", 100)
    bot.channel_job_seen[BOT]["https://x/3"] = None
    bot.save()

    disk = _on_disk(bot)
    assert disk["channel_job_settings"][str(BOT)]["radius_miles"] == 100
    assert set(disk["channel_job_seen"][str(BOT)]) == {"https://x/1", "https://x/2", "https://x/3"}
    assert bot.get_job_settings(BOT)["radius_miles"] == 100


def test_both_writers_changing_different_keys_of_one_channel_keep_both(tmp_path):
    bot, outsider = _bot_and_outsider(tmp_path)

    outsider.update_job_setting(BOT, "radius_miles", 100)
    bot.update_job_setting(BOT, "keywords", "rust")

    settings = _on_disk(bot)["channel_job_settings"][str(BOT)]
    assert settings["radius_miles"] == 100
    assert settings["keywords"] == "rust"


def test_a_seen_list_cleared_elsewhere_stays_cleared_and_the_watchers_set_is_the_same_object(tmp_path):
    bot, outsider = _bot_and_outsider(tmp_path)
    watcher_reference = bot.channel_job_seen[BOT]

    outsider.channel_job_seen[BOT].clear()
    outsider.save()
    watcher_reference["https://x/9"] = None
    bot.save()

    assert set(_on_disk(bot)["channel_job_seen"][str(BOT)]) == {"https://x/9"}
    assert bot.channel_job_seen[BOT] is watcher_reference


def test_refresh_pulls_in_an_outside_edit_without_a_save(tmp_path):
    bot, outsider = _bot_and_outsider(tmp_path)
    assert bot.refresh_if_changed() is False

    outsider.update_job_setting(OTHER, "enabled", True)

    assert bot.refresh_if_changed() is True
    assert bot.get_job_settings(OTHER)["enabled"] is True
    assert bot.refresh_if_changed() is False


def test_the_stores_own_save_is_not_mistaken_for_an_outside_edit(tmp_path):
    bot, _ = _bot_and_outsider(tmp_path)
    bot.update_job_setting(BOT, "keywords", "go")
    assert bot.refresh_if_changed() is False


def test_the_save_leaves_no_temp_file_behind(tmp_path):
    bot, _ = _bot_and_outsider(tmp_path)
    bot.save()
    assert sorted(p.name for p in tmp_path.iterdir()) == [".bot_state.json"]


def test_merge_takes_their_deletions_and_keeps_our_new_channels():
    base = {"channel_job_settings": {"1": {"a": 1}, "2": {"a": 2}}, "channel_job_seen": {}}
    theirs = {"channel_job_settings": {"1": {"a": 1}}, "channel_job_seen": {}}
    ours = {"channel_job_settings": {"1": {"a": 1}, "2": {"a": 2}, "3": {"a": 3}}, "channel_job_seen": {}}

    merged = merge_state_payloads(ours, base, theirs)

    assert merged["channel_job_settings"] == {"1": {"a": 1}, "3": {"a": 3}}
