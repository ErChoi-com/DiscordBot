---
name: scheduler-balance
description: Diagnose whether the bot's PriorityWorkScheduler is starved, saturated or balanced, and which work is holding the pool. Use when job watchers go quiet, commands feel slow, or the watchdog reports a full pool.
---

# Scheduler balance runbook

`PriorityWorkScheduler` (`src/services/priority_scheduler.py`) orders the
**queue**. It cannot preempt work that is already running. A background task
that runs for minutes holds its worker for those minutes, however the queue
is sorted.

- Tiers: `INTERACTIVE` (user commands), `PROMOTED` (background work aged up
  after waiting), `BACKGROUND` (job scrapes, ATS fan-out, Reddit).
- `reserved_interactive = max(1, workers // 6)` workers take only
  INTERACTIVE work. That is 2 of 12 on this host. Scrapes, Reddit and ATS work
  are all BACKGROUND and compete with each other for the rest.
- The ATS fan-out is gated by `dynamic_ats_platform_slots` in
  `src/watchers/manager.py`. Its static fallback is `ats_platform_slots`, half
  of the general workers. The gate exists so watchers always have a worker.
  `ats_cycle_timeout` must be given that gate width, not the pool size;
  otherwise the last wave of platforms is cancelled.

## 1. Live snapshot

```bash
node scripts/mcp_server.cjs call get_scheduler_diagnostics
```

You can also use the `get_scheduler_diagnostics` MCP tool. It reports total,
reserved, active and idle workers, the queue split by tier, completed and
dropped totals, and the runners in flight with their ages. A healthy
snapshot reads `[BALANCED]` with idle workers and an empty queue.

## 2. Starvation over time: the watchdog dump

`src/watchers/manager.py` prints three lines to `logs/bot_console.log`:

- `[watchdog] scheduler: workers=N(reserved=R) active=.. queued=.. (commands=.., aged=.., background=..) completed=.. dropped=.. aged-up-total=..`
- `[watchdog] scheduler oldest in-flight: <label>=<age>, ...` (the three oldest)
- `[watchdog] scheduler learned costs: <label>=<median>s(n=..), ...`

Tail them with `_tail_lines` (seek from the end). Never read the whole log.

**The sign of starvation is `completed` staying the same across consecutive
dumps.** `active == workers` alone means nothing. When `completed` is frozen:

1. Check `oldest in-flight` to see what has held a worker the longest.
2. Check `learned costs`. A label with a huge median (for example
   `ats_scrape:lever=2584s`) is the one occupying the pool. `0.0s(n=0)` means
   the task has never completed. It does not mean the task is free.

## 3. Common causes and levers

| Symptom | Likely cause | Lever |
|---|---|---|
| Watchers silent for hours; scrapes work by hand | ATS fan-out holding every general worker | ATS slot gate width (`dynamic_ats_platform_slots`) |
| Last ATS platforms never finish | `ats_cycle_timeout` computed from pool size, not gate width | pass the gate width |
| Commands slow while the pool is full | `commands=` above 0 with the reserved workers busy on other commands | `reserved_interactive` (pool size / 6) |
| `aged-up-total` climbing fast | background backlog older than the promotion age | fewer or cheaper background tasks per cycle |

Change one lever at a time. Confirm the change with two watchdog dumps where
`completed` advances, and with a `[BALANCED]` diagnostics snapshot.
