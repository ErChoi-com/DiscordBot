from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from services.semantic.thresholds import (
    DEFAULT_ATS_SEMANTIC_THRESHOLD,
    DEFAULT_SEMANTIC_THRESHOLD,
    SEMANTIC_SCALE,
    migrate_to_current_scale,
)

MODE_DESCRIPTIONS = {
    "normal": "Default behavior for general use.",
    "build": "Build-oriented workflow.",
    "analyze": "Analysis workflow.",
    "export": "Export/report workflow.",
}
DEFAULT_MODE = "normal"

SCRAPE_DEFAULTS: dict[str, Any] = {
    "max_items": 20,
    "timeout_seconds": 20,
    "use_ai_cleanup": True,
}

JOB_DEFAULTS: dict[str, Any] = {
    "sites": ["all"],
    "keywords": "python developer",
    "location": "Canada",
    "radius_miles": 25,
    "role_filters": [],
    "exclusion_terms": [],
    "hours_old": 72,
    "results_wanted": 50,
    "refresh_seconds": 900,
    "country_indeed": "AUTO",
    # nomic @768 scale (services.semantic.thresholds): MiniLM's 0.30 / 0.20.
    "semantic_threshold": DEFAULT_SEMANTIC_THRESHOLD,
    "ats_semantic_threshold": DEFAULT_ATS_SEMANTIC_THRESHOLD,
    "enabled": False,
}

REDDIT_DEFAULTS: dict[str, Any] = {
    "subreddits": ["wallpapers"],
    "sort": "new",
    "time_filter": "day",
    "flair_tags": "",
    "include_nsfw": False,
    "include_spoiler": False,
    "media_mode": "image",
    "limit": 10,
    "refresh_seconds": 300,
    "enabled": False,
}

DEFAULT_CONFIG_OVERRIDES: tuple[tuple[dict[str, Any], tuple[tuple[str, str, type], ...]], ...] = (
    (
        SCRAPE_DEFAULTS,
        (
            ("max_items", "scrape_max_items", int),
            ("timeout_seconds", "scrape_timeout_seconds", int),
            ("use_ai_cleanup", "scrape_use_ai_cleanup", bool),
        ),
    ),
    (
        JOB_DEFAULTS,
        (
            ("keywords", "job_default_keywords", str),
            ("location", "job_default_location", str),
            ("radius_miles", "job_default_radius_miles", int),
            ("hours_old", "job_default_hours_old", int),
            ("results_wanted", "job_default_results_wanted", int),
            ("refresh_seconds", "job_default_refresh_seconds", int),
            ("country_indeed", "job_default_country_indeed", str),
        ),
    ),
    (
        REDDIT_DEFAULTS,
        (
            ("sort", "reddit_default_sort", str),
            ("time_filter", "reddit_default_time_filter", str),
            ("limit", "reddit_default_limit", int),
            ("refresh_seconds", "reddit_default_refresh_seconds", int),
        ),
    ),
)


def init_store_defaults(config: Any) -> None:
    """Overwrite the module-level default dicts from settings.toml values (via AppConfig).
    Call once from app.py after load_config().
    """
    for defaults, overrides in DEFAULT_CONFIG_OVERRIDES:
        for key, config_attr, value_type in overrides:
            defaults[key] = value_type(getattr(config, config_attr, defaults[key]))
    REDDIT_DEFAULTS["subreddits"] = [str(getattr(config, "reddit_default_subreddit", "wallpapers"))]


_MISSING = object()

# Sections whose values are per-channel (or per-guild) dicts of settings: an
# outside edit to one key must not take the rest of that channel's settings
# with it.
_NESTED_SECTIONS = (
    "channel_scrape_settings",
    "channel_job_settings",
    "channel_reddit_settings",
    "guild_quotas",
)
_FLAT_SECTIONS = ("channel_modes", "channel_cheatsheet_ids")


def _merge_section(ours: dict, base: dict, theirs: dict, nested: bool) -> dict:
    """Three-way merge: whatever the other writer changed since ``base`` wins, the rest stays ours."""
    merged = dict(ours)
    for key in base.keys() | theirs.keys():
        before = base.get(key, _MISSING)
        after = theirs.get(key, _MISSING)
        if before == after:
            continue
        if after is _MISSING:
            merged.pop(key, None)
            continue
        current = merged.get(key, _MISSING)
        if nested and isinstance(after, dict) and isinstance(current, dict):
            merged[key] = _merge_section(current, before if isinstance(before, dict) else {}, after, nested=False)
        else:
            merged[key] = after
    return merged


def _merge_seen(ours: dict, base: dict, theirs: dict) -> dict:
    """Seen links merge as sets: keep our adds, take theirs, honour what they removed.

    The lists are oldest first and the watcher trims from the front, so the
    merge keeps that order: ours as it was, then what only they added.
    """
    merged: dict[str, list[str]] = {}
    for key in ours.keys() | theirs.keys():
        mine = list(dict.fromkeys(ours.get(key, ())))
        before = set(base.get(key, ()))
        after = list(dict.fromkeys(theirs.get(key, ())))
        removed = before - set(after)
        links = [link for link in mine if link not in removed]
        kept = set(links)
        links += [link for link in after if link not in before and link not in kept]
        if links or key in theirs:
            merged[key] = links
    return merged


def merge_state_payloads(ours: dict, base: dict, theirs: dict) -> dict:
    merged = dict(ours)
    for section in _NESTED_SECTIONS + _FLAT_SECTIONS:
        merged[section] = _merge_section(
            ours.get(section) or {},
            base.get(section) or {},
            theirs.get(section) or {},
            nested=section in _NESTED_SECTIONS,
        )
    merged["channel_job_seen"] = _merge_seen(
        ours.get("channel_job_seen") or {},
        base.get("channel_job_seen") or {},
        theirs.get("channel_job_seen") or {},
    )
    return merged


def _file_signature(path: Path) -> tuple[int, int, int] | None:
    """What tells one write of the state file from the next.

    mtime and size alone miss a same-size write in the same clock tick, and
    the other writer's next save then reverts it. Every save replaces the
    file through a rename, so the file id changes with each one.
    """
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def write_text_atomic(path: Path, text: str) -> None:
    """Replace ``path`` in one step so a reader in another process never sees half a file.

    Windows refuses the rename while another process has the file open, and
    those readers are brief, so it retries before falling back to a plain write.
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
    except OSError:
        tmp.unlink(missing_ok=True)  # a full disk leaves half a temp file behind
        raise
    for attempt in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            # save() holds the store lock so its merge and this replace are one step;
            # the retries total under 0.5 s and happen only while a reader has the file open.
            time.sleep(0.02 * (attempt + 1))  # quality: allow QC002 (see above)
    try:
        path.write_text(text, encoding="utf-8")
    finally:
        tmp.unlink(missing_ok=True)


class RuntimeStore:
    """The bot's per-channel state, kept in memory and mirrored to ``.bot_state.json``.

    The bot is not the only writer: the MCP server changes settings and clears
    seen links in the same file. So a save merges in whatever changed on disk
    since this store last read or wrote it, instead of overwriting it, and
    ``refresh_if_changed`` pulls those outside edits in between saves.
    """

    def __init__(self, state_path: Path) -> None:
        self.state_path = state_path
        self._lock = threading.RLock()
        # What the file held when this store last synced with it (the merge
        # base), and the file signature at that moment.
        self._base: dict[str, Any] = {}
        self._disk_signature: tuple[int, int, int] | None = None
        # The threshold scale the file was on when last read (load).
        self.disk_scale: str | None = SEMANTIC_SCALE
        self.channel_modes: dict[int, str] = {}
        self.channel_scrape_settings: dict[int, dict[str, Any]] = {}
        self.channel_job_settings: dict[int, dict[str, Any]] = {}
        self.channel_reddit_settings: dict[int, dict[str, Any]] = {}
        # Links a channel was sent, oldest first: a dict used as an ordered
        # set, so the watcher's cap drops the oldest. A set would drop any.
        self.channel_job_seen: dict[int, dict[str, None]] = {}
        self.channel_cheatsheet_ids: dict[str, int] = {}
        # Guild-scoped rather than channel-scoped: a member's share of the
        # expensive commands should not change with the channel they type in.
        self.guild_quotas: dict[int, dict[str, Any]] = {}

    def get_cheatsheet_message_id(self, channel_id: int, sheet_kind: str) -> int | None:
        return self.channel_cheatsheet_ids.get(f"{channel_id}:{sheet_kind}")

    def set_cheatsheet_message_id(self, channel_id: int, sheet_kind: str, message_id: int) -> None:
        with self._lock:
            self.channel_cheatsheet_ids[f"{channel_id}:{sheet_kind}"] = message_id
            self.save()

    def clear_cheatsheet_message_id(self, channel_id: int, sheet_kind: str) -> None:
        with self._lock:
            self.channel_cheatsheet_ids.pop(f"{channel_id}:{sheet_kind}", None)
            self.save()

    def get_quota_policy(self, guild_id: int | None):
        """The guild's QuotaPolicy, defaults when nothing has been set."""
        from services.quota import QuotaPolicy

        if guild_id is None:
            return QuotaPolicy()
        return QuotaPolicy.from_dict(self.guild_quotas.get(int(guild_id), {}))

    def set_quota_policy(self, guild_id: int, policy) -> None:
        with self._lock:
            self.guild_quotas[int(guild_id)] = policy.to_dict()
            self.save()

    def get_mode(self, channel_id: int) -> str:
        return self.channel_modes.get(channel_id, DEFAULT_MODE)

    def set_mode(self, channel_id: int, mode_name: str) -> None:
        with self._lock:
            self.channel_modes[channel_id] = mode_name
            self.save()

    def get_scrape_settings(self, channel_id: int) -> dict[str, Any]:
        merged = dict(SCRAPE_DEFAULTS)
        merged.update(self.channel_scrape_settings.get(channel_id, {}))
        return merged

    def update_scrape_setting(self, channel_id: int, key: str, value: Any) -> None:
        with self._lock:
            current = self.channel_scrape_settings.setdefault(channel_id, {})
            current[key] = value
            self.save()

    def get_job_settings(self, channel_id: int) -> dict[str, Any]:
        merged = dict(JOB_DEFAULTS)
        current = self.channel_job_settings.get(channel_id, {})
        merged.update(current)
        merged["sites"] = list(current.get("sites", JOB_DEFAULTS["sites"]))
        merged["role_filters"] = list(current.get("role_filters", JOB_DEFAULTS["role_filters"]))
        merged["exclusion_terms"] = list(current.get("exclusion_terms", JOB_DEFAULTS["exclusion_terms"]))
        return merged

    def update_job_setting(self, channel_id: int, key: str, value: Any) -> None:
        with self._lock:
            current = self.channel_job_settings.setdefault(channel_id, {})
            current[key] = value
            self.save()

    def remove_job_channel(self, channel_id: int) -> None:
        """Remove all persisted job-watcher state for a channel."""
        with self._lock:
            self.channel_job_settings.pop(channel_id, None)
            self.channel_job_seen.pop(channel_id, None)
            self.save()

    def get_reddit_settings(self, channel_id: int) -> dict[str, Any]:
        merged = dict(REDDIT_DEFAULTS)
        merged.update(self.channel_reddit_settings.get(channel_id, {}))
        if "subreddit" in merged and "subreddits" not in merged:
            raw = str(merged.pop("subreddit")).strip()
            merged["subreddits"] = [raw[2:] if raw.lower().startswith("r/") else raw]
        else:
            merged.pop("subreddit", None)
        merged["subreddits"] = list(merged["subreddits"] or ())
        return merged

    def update_reddit_setting(self, channel_id: int, key: str, value: Any) -> None:
        with self._lock:
            current = self.channel_reddit_settings.setdefault(channel_id, {})
            current[key] = value
            self.save()

    def _payload(self) -> dict[str, Any]:
        return {
            "channel_modes": {str(k): v for k, v in self.channel_modes.items()},
            "channel_scrape_settings": {str(k): v for k, v in self.channel_scrape_settings.items()},
            "channel_job_settings": {str(k): v for k, v in self.channel_job_settings.items()},
            "channel_reddit_settings": {str(k): v for k, v in self.channel_reddit_settings.items()},
            "channel_job_seen": {str(k): list(v) for k, v in self.channel_job_seen.items()},
            "channel_cheatsheet_ids": dict(self.channel_cheatsheet_ids),
            "guild_quotas": {str(k): v for k, v in self.guild_quotas.items()},
            "semantic_scale": SEMANTIC_SCALE,
        }

    def _read_disk(self) -> dict[str, Any] | None:
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        return payload if isinstance(payload, dict) else None

    def _outside_edit(self) -> tuple[dict[str, Any], tuple[int, int, int] | None] | None:
        """The file's contents, when something other than this store wrote it since the last sync."""
        signature = _file_signature(self.state_path)
        if signature is None or signature == self._disk_signature:
            return None
        payload = self._read_disk()
        if payload is None:
            return None
        return payload, signature

    def refresh_if_changed(self) -> bool:
        """Pull in edits another process made to the state file. True when there were any."""
        with self._lock:
            edit = self._outside_edit()
            if edit is None:
                return False
            theirs, signature = edit
            merged = merge_state_payloads(self._payload(), self._base, theirs)
            self._apply_payload(merged)
            self._base = theirs
            self._disk_signature = signature
            return True

    def save(self) -> None:
        with self._lock:
            payload = self._payload()
            edit = self._outside_edit()
            if edit is not None:
                # Something else wrote the file since we last did: keep its
                # changes rather than overwrite them with our older copy.
                merged = merge_state_payloads(payload, self._base, edit[0])
                self._apply_payload(merged)
                payload = self._payload()
            text = json.dumps(payload, ensure_ascii=True, indent=2)
            try:
                write_text_atomic(self.state_path, text)
            except OSError as exc:
                print(f"Failed to save runtime state: {exc}")
                return
            self._base = json.loads(text)
            self._disk_signature = _file_signature(self.state_path)

    def load(self, *, persist_migration: bool = True) -> None:
        """Read the state file. A threshold-scale migration is applied in
        memory and, when `persist_migration`, written back at once.

        Readers outside the bot pass persist_migration=False: the bot that is
        running may still be on the older code, and a file on a scale it does
        not know is one it would misread."""
        with self._lock:
            if not self.state_path.exists():
                return
            signature = _file_signature(self.state_path)
            payload = self._read_disk()
            if payload is None:
                # The store starts empty and its first save replaces the file,
                # so keep the unreadable copy: it holds every channel's settings.
                backup = self.state_path.with_name(f"{self.state_path.stem}.corrupt-{int(time.time())}.json")
                try:
                    shutil.copy2(self.state_path, backup)
                    print(f"Runtime state unreadable; kept a copy at {backup.name}")
                except OSError as exc:
                    print(f"Runtime state unreadable and could not be copied: {exc}")
                return
            needs_scale_migration = self._apply_payload(payload)
            self._base = payload
            self._disk_signature = signature
            if needs_scale_migration and persist_migration:
                self.save()

    def _apply_payload(self, payload: dict[str, Any]) -> bool:
        """Set the in-memory state from a file payload. True when thresholds were migrated.

        Seen-link sets are updated in place: a running job watcher holds a
        reference to its channel's set across a whole send cycle.
        """
        self.channel_modes = {int(k): str(v) for k, v in payload.get("channel_modes", {}).items()}
        self.guild_quotas = {}
        for key, value in (payload.get("guild_quotas") or {}).items():
            # A malformed entry costs that guild its quota settings, not the
            # whole state file: this is read at startup, before anything else
            # the bot needs can run.
            try:
                self.guild_quotas[int(key)] = dict(value)
            except (TypeError, ValueError):
                continue
        self.channel_scrape_settings = {int(k): dict(v) for k, v in payload.get("channel_scrape_settings", {}).items()}
        self.channel_job_settings = {int(k): dict(v) for k, v in payload.get("channel_job_settings", {}).items()}
        # Thresholds are stored on whichever scale was current when they were
        # set (services.semantic.thresholds). Bring them to the current one
        # once and record the scale, so a later load leaves them alone.
        stored_scale = payload.get("semantic_scale")
        self.disk_scale = stored_scale
        needs_scale_migration = stored_scale != SEMANTIC_SCALE
        if needs_scale_migration:
            for channel_id, settings in self.channel_job_settings.items():
                for line in migrate_to_current_scale(settings, stored_scale):
                    print(f"[state] channel {channel_id} {line}")
        reddit_raw = payload.get("channel_reddit_settings", {})
        migrated_reddit: dict[int, dict[str, Any]] = {}
        for k, v in reddit_raw.items():
            d = dict(v)
            if "subreddit" in d:
                if "subreddits" not in d:
                    raw = str(d["subreddit"]).strip()
                    d["subreddits"] = [raw[2:] if raw.lower().startswith("r/") else raw]
                del d["subreddit"]
            migrated_reddit[int(k)] = d
        self.channel_reddit_settings = migrated_reddit
        incoming_seen = {
            int(k): dict.fromkeys(str(item) for item in values)
            for k, values in payload.get("channel_job_seen", {}).items()
        }
        for channel_id, current in self.channel_job_seen.items():
            if channel_id not in incoming_seen:
                # Emptied, not dropped, so a watcher's reference stays live.
                current.clear()
        for channel_id, links in incoming_seen.items():
            existing = self.channel_job_seen.get(channel_id)
            if existing is None:
                self.channel_job_seen[channel_id] = links
            elif existing != links:
                existing.clear()
                existing.update(links)
        self.channel_cheatsheet_ids = {
            str(k): int(v)
            for k, v in payload.get("channel_cheatsheet_ids", {}).items()
        }
        return needs_scale_migration
