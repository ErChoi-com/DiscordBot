"""What keeps a posting in a watcher's apply queue (services.apply_endpoint):
the watcher would post it again, dedup aside.

Every gate the watcher runs after its scrape is asked again: the posting-age
window, the role, exclusion and location filters (job_service.channel_misfit)
and the semantic gate. A posting that fails any of them leaves the queue.

The cheap gates run on every pass, since the age window moves with the clock.
The semantic gate's inputs are the posting, which does not change, and the
watcher's settings, so it is asked again only when those settings differ from
the last time it was asked (and once after start, for changes made while the
bot was down): one batched model call per change, not one a minute.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from typing import Any

from services import board_descriptions, job_service


def would_post_again(jobs: list[dict[str, Any]], settings: dict[str, Any], semantic: bool,
                     now: datetime | None = None) -> list[str]:
    """Why each job would not be posted again, "" for each that would.

    Blocking when `semantic` (one model call): run it off the event loop. A
    job queued before the queue kept its sites is left to the cheap gates:
    which threshold held it is unknown. A model that fails keeps everything,
    as the watcher's own gate does."""
    reasons = [job_service.channel_misfit(job, settings, now) for job in jobs]
    if not semantic:
        return reasons
    judged = [job for job, why in zip(jobs, reasons) if not why and "sites" in job]
    if not judged:
        return reasons
    board_descriptions.attach_content(judged)
    try:
        kept = {id(job) for job in job_service.channel_semantic_filter(judged, settings)}
    finally:
        for job in judged:
            job.pop(job_service.SEMANTIC_CONTENT_KEY, None)
            job.pop(job_service.SEMANTIC_VECTOR_KEY, None)
    asked = {id(job) for job in judged}
    return [why or ("outside the watcher's field (semantic gate)" if id(job) in asked and id(job) not in kept
                    else "") for job, why in zip(jobs, reasons)]


class QueueCriteria:
    """The apply queues' criteria (ApplyEndpoints.use_criteria): each
    watcher's current settings, read from `settings_of(channel_id)`."""

    def __init__(self, settings_of: Callable[[int], dict[str, Any]]) -> None:
        self._settings_of = settings_of
        # channel -> the settings its semantic gate last saw; one entry per watcher.
        self._judged_under: dict[int, str] = {}  # quality: allow QD004 (bounded by the number of watchers)

    def __call__(self, channel_id: int, jobs: list[dict[str, Any]]) -> list[str]:
        settings = self._settings_of(channel_id)
        signature = json.dumps(settings, sort_keys=True, default=str)
        semantic = self._judged_under.get(channel_id) != signature
        reasons = would_post_again(jobs, settings, semantic)
        self._judged_under[channel_id] = signature
        return reasons
