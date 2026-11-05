---
name: dead-code-triage
description: Decide whether functions, classes or branches that vulture reports (QV001, QV002, QV005) are really dead in this repo, and what to do with each. Use when check_code_quality lists QV findings or when asked to find or remove dead code.
---

# Dead-code triage

vulture finds names nothing in the scanned tree refers to. In a Discord bot with
an MCP server, plenty of code is called by a framework, by name, or from another
process, so every finding is a lead to confirm, not a verdict.

## 1. List the leads

`check_code_quality(families="dead", path="src", limit=100)`. Already ignored, by
`[tool.code_quality.dead_code]`: functions registered with `@mcp.tool`, discord
commands, events, listeners, `discord.ui` callbacks, `tasks.loop`, pytest fixtures,
and the `on_*`, `visit_*`, `do_*`, `handle_*` overrides frameworks call by name.
Tests count as callers.

## 2. Confirm each one

Search for the bare name, not only calls: `grep_codebase(pattern="\bName\b", file_extension="all")`.
It is alive if any of these turn up:

- a string with the name: `getattr(obj, f"..._{kind}")`, a dispatch dict, a JSON or
  settings key, a `.cjs` or `.bat` file, a GitHub workflow, the Dockerfile
- a registration call instead of a decorator: `add_view`, `add_command`, `add_item`,
  `register(...)`, a list of classes built at import time
- a `discord.ui.View`/`Modal`/`Select` subclass that persistent views or a
  `custom_id` restore after a restart
- use from `scripts/` by import path, or from the JobSpy subprocess (`.venv-jobspy`)
- a public helper in `src/` that the user's other tools import (ask if unsure)

QV005 (unreachable code, a condition that is always true or false) is usually a
real bug or a leftover debug switch; read the surrounding function before acting.

## 3. Decide

| Finding | Action |
|---|---|
| Confirmed unused, no string references, no history of recent use | Propose deleting it; delete only when the user asks |
| Called only by a framework this config does not know | Add the decorator or name pattern to `ignore_decorators`/`ignore_names` (generic patterns, not one-off names), with the user's okay |
| Used dynamically in one place | Leave it; mention it once, or add it to a vulture whitelist file named in `dead_code.whitelist` |
| Unsure | Report it as unconfirmed with what you searched |

Check `git log -S"Name" --oneline -5` before proposing a deletion: something
removed from its last caller in the past week may be mid-refactor on another branch.

## Boundaries

- Never delete code as a side effect of another task, and never in bulk.
- Do not lower `min_confidence` to find more; 60 already includes guesses.
- Deleting a function lowers the QV001 count; the baseline update that locks
  it in is the user's call (see the `code-quality` skill).
