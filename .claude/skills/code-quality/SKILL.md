---
name: code-quality
description: Run the repo's code-quality ratchet (encoding, line endings, layering, design size, AGENTS.md invariants, ruff, dead code, mypy) after editing Python, and act on what it reports. Use before handing back any change to src/, scripts/ or tests/, or when asked whether code meets the standards.
---

# Code quality ratchet

`scripts/code_quality.py` holds every (file, rule) count in `quality_baseline.json`
to a ceiling. A change may lower a count, never raise one. The rules, their
families and what each checks are in `docs/CODING_STANDARDS.md`; the checkers
are generic and every project specific lives in `[tool.code_quality]` in
`pyproject.toml`.

## Run it

Prefer the MCP tool; it is the same engine and never writes anything.

| Want | Call |
|---|---|
| The verdict for the files you touched | `check_code_quality(path="src/services/job_service.py")` |
| The whole repo (about 7 s) | `check_code_quality()` |
| One rule's findings | `check_code_quality(path="src", rule="QD002", limit=50)` |
| Types only (seconds warm, about 2 min with no cache) | `check_code_quality(families="types")` |
| What a rule means | `code_structure_report(kind="rules")` |

From a shell: `python scripts/code_quality.py [paths] [--only fam,fam] [--report] [--no-types]`.
Exit 0 clean, 1 a count rose, 2 a checker could not run (a skipped checker is never clean).

## Read the verdict

- `ok`: nothing rose. If `improvements` is above 0, say so; locking them in is the user's call.
- `regressed`: each entry names path, rule, baseline and now. Fix the code so the count
  returns to its ceiling. A `zero_tolerance` entry is a bug or a broken invariant: fix it,
  there is no override.
- `incomplete`: a tool was missing or timed out (see `skipped`). Report it; do not call the code clean.
- `no baseline`: someone deleted `quality_baseline.json`. Ask before recording a new one.

## Fixing regressions

- Fix what you introduced, in the lines you changed. Do not clean up unrelated findings in
  the same change unless asked; the ratchet already stops them growing.
- A finding you believe is wrong on one line gets a pragma with a reason a reviewer can judge:
  `# quality: allow QH006 (misdecoded on purpose)`. A pragma waives only the rule it names.
  For ruff codes the waiver is `# noqa: CODE`, under the same rule. Do not use either
  to make a regression go away.
- A rule that is wrong everywhere is a configuration question for the user, not a pragma sweep.

## The baseline

- `--update` lowers counts to today's and refuses any increase. Run it only when the user asks.
- `--allow-increase` raises ceilings (never for zero-tolerance rules). Use it only with the
  user's explicit go-ahead and say which counts rose and why.
- Never edit `quality_baseline.json` by hand, and never delete it.
- A tool version change (`WARNING ruff X is not the Y the baseline was recorded with`) can move
  counts with no code change; mention it instead of chasing those counts.

## Checking the tests

Advisory, no baseline; details in `docs/CODING_STANDARDS.md`, "Tests".

- `python scripts/code_quality.py coverage`: changed lines (since HEAD) no test ran. Run it
  after a change; an unrun changed line is untested behaviour, say so or test it.
- `python scripts/code_quality.py mutate src/x.py --tests tests/test_x.py`: one test run per
  mutant, so pass the module's own tests and run it in the background, one at a time.
  Read each survivor: a real gap gets a test of the behaviour, an equivalent mutant
  (no observable difference) is reported as such. Never write a test only to kill a mutant.
- Property tests use the templates in `scripts/quality/properties.py` (idempotent,
  round_trip, bounded, monotonic, nothing_lost, metamorphic, undoes, matches_reference,
  never_crashes, stateful, ...). Prefer one over a pile of hand-picked examples when a rule
  should hold for every input; make the generator produce the edge cases.

## Boundaries

- The checks report; they never edit code. Do not add autofix, `ruff --fix`, git hooks or
  pre-commit installs on your own.
- No MCP tool runs the full pytest suite; run tests separately as AGENTS.md section 3 says.
- For design-level findings (QD001 size, C901 complexity, QL001 layering) use the
  `structure-review` skill; for QV001/QV002/QV005 use `dead-code-triage`.
