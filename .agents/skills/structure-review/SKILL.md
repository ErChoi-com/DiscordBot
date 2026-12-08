---
name: structure-review
description: Review a module or folder for structure (single responsibility, layering, coupling, hidden shared state, size and complexity) from measured evidence, and propose scoped refactors. Use when asked whether code follows SOLID/OOP or good structure, or when check_code_quality reports QD, C901, PLR09xx or QL findings.
---

# Structure review

A review reports what the measurements show and what to do about the worst of
it. It does not rewrite code unless the user asks for the refactor.

## 1. Measure first

- `code_structure_report(kind="design", path="src/services")`: a row per file with
  lines, functions, classes, max complexity, long functions, fan-out/fan-in and
  mutable globals, largest first.
- `code_structure_report(kind="design", path="src/state/store.py")`: one file's
  classes, longest and most complex functions, mutable globals, and who it
  imports and who imports it.
- `code_structure_report(kind="complexity", path="src", min_complexity=25)`: the
  hottest functions across a tree.
- `check_code_quality(path=..., families="layers,design")` for the ratchet view.

Read the code behind a number before judging it (`get_function_source`). A long
function that is a flat table or a single linear pipeline is not the same
problem as one that branches on many unrelated concerns.

## 2. What the signals mean

| Signal | Usually means | Principle |
|---|---|---|
| Many functions or classes with unrelated vocabulary in one file; QD001 | The file has several reasons to change | Single responsibility |
| High fan-in and high fan-out on the same module | A hub every change goes through | Dependency direction, cohesion |
| QL001 (a lower layer imports a higher one) | The dependency points the wrong way; the fix is usually a parameter, a callback or moving the shared piece down | Dependency inversion |
| `isinstance` chains or `if kind == ...` ladders that grow with each new platform/source | New cases need edits in many places | Open/closed |
| QD003 or many `global` statements in src/ | State shared across threads with no owner | Encapsulation |
| A subclass that overrides to raise or to no-op | It is not substitutable for its base | Liskov substitution |
| A class whose callers each use a different small slice of it | The interface is wider than any caller needs | Interface segregation |
| C901 / PLR0912 / PLR0915 on one function | Too many decisions in one place | Decomposition |

Prefer the principles that matter here, in this order: single responsibility,
dependency direction (the layers in `[tool.code_quality.layers]`), and no hidden
shared state. The others matter where the code already uses classes and
inheritance; do not push classes onto code that is clearer as functions.

## 3. Report

For each finding worth acting on, give: the file:line, the measured evidence, the
principle, and the smallest change that fixes it (extract this function, move this
helper down a layer, pass this dependency in). Rank by how often the code changes
and how much it blocks, not by the raw number. Say what you would leave alone and why.

## Boundaries

- Propose; refactor only when asked, and then one responsibility per change, with tests
  passing before and after.
- Do not rename public functions, change signatures other modules use, or move files
  as a side effect of another task.
- Do not change the thresholds in `pyproject.toml` to make a file pass; that is the user's call.
- Large files that are large for a reason (generated tables, vendored code) are noted, not split.
