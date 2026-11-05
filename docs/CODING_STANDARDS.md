# Coding standards

What the code in this repo is held to, and how it is checked. The checks are
about structure and correctness, not style: nothing here reformats code,
reorders imports or asks for newer syntax.

One command checks everything:

```
python scripts/code_quality.py
```

## How it is enforced: a ratchet, not a gate

The repo did not start clean, so a rule cannot simply fail on every instance.
`quality_baseline.json` records how many findings each file has for each rule.
A change may lower a count; it may not raise one.

- New code is held to the standard from day one: a new file has a ceiling of zero.
- Old code is not forced through a big cleanup, but it cannot get worse, and every
  fix is locked in by `--update`.
- **Zero-tolerance rules** (listed in `[tool.code_quality] zero_tolerance`) are bugs
  or broken invariants. Their counts can fall but can never be raised, even with
  `--allow-increase`.

Exit status: `0` nothing rose, `1` a count rose, `2` a checker could not run. A
checker that could not run is never reported as clean.

## The standards

### Text files: encoding and line endings (hygiene, `QH`)

- Text is UTF-8 without a byte-order mark. `.ps1` files keep their BOM, which
  Windows PowerShell 5.1 needs to read them as UTF-8.
- Files are stored with LF in git (`.gitattributes`: `* text=auto`); the working
  copy follows `core.autocrlf`. `.bat`, `.cmd` and `.vbs` stay CRLF.
- One line-ending style per file, no invisible or bidirectional control characters
  in code, no mojibake (UTF-8 decoded as cp1252, or U+FFFD).
- Text I/O names its encoding (`open(..., encoding="utf-8")`,
  `subprocess.run(..., text=True, encoding="utf-8")`): Windows defaults to cp1252.
  Tests are exempt.

`.editorconfig` sets the same defaults for editors.

### Structure (layers `QL`, design `QD`, ruff `C901`/`PLR09xx`/`PLW0603`)

- **Dependencies point down.** `src/` is layered, highest first: `app`, `commands`,
  `ui`, `watchers`, `services`, then `state` and `config`. A lower layer does not
  import a higher one at runtime (imports under `TYPE_CHECKING` are fine). Pass a
  dependency in, or move the shared piece down.
- **One responsibility per module.** A module over 1500 lines needs a reason; each
  further 500 lines counts again. Functions stay within 200 lines, with
  cyclomatic complexity of at most 15, and at most 15 branches, 60 statements and 8 arguments.
- **No hidden shared state.** In `src/`, a module-level dict, list or set that
  functions write to (item assignment, `append`, `update`, `add`, `pop`, ...) is
  state shared between threads with no owner: give it an owner (a class, or a
  lock and an accessor). A table that is only read is fine, whatever its name.
  `global` statements count too (ruff `PLW0603`).
- Use classes where there is state and behaviour that belong together; plain
  functions are fine elsewhere. Subclasses must be usable wherever their base is.

### Correctness (ruff `F`, `E9`, `PLE`, `B`)

Undefined names, unused imports and variables, syntax errors, duplicate dict
keys, mutable default arguments and loop-variable closures. These are zero tolerance.

### Error handling (ruff `S110`, `S112`)

An `except` whose body is only `pass` or `continue` hides the failure: log what
was caught, or catch only the exceptions you expect. Catching `Exception` and
logging it is allowed; the bot's handlers and loops do it on purpose.

### Project invariants (`QI`, from AGENTS.md section 2)

- `jobs.db` is opened read-only (`?mode=ro`, `uri=True`) by everything outside `src/`.
- MCP tool functions take explicit parameters (no `**kwargs`) and default to
  `format="compact"`.
- Logs are read with `_tail_lines`, never `read_text()`.

### Dead code (`QV`, vulture)

Unused functions, classes and unreachable branches in `src/` and `scripts/`.
Framework entry points (MCP tools, discord commands, events and views, test
fixtures, `on_*` overrides) are ignored by configuration. A finding is a lead:
confirm it before deleting (see `.claude/skills/dead-code-triage`).

### Types (`QT`, mypy, on request)

`python scripts/code_quality.py --with-types` adds mypy over `src/`. It takes
about two minutes cold, so it is not part of the default run.

## Commands

```
python scripts/code_quality.py                 check against the baseline
python scripts/code_quality.py src/services    only these paths
python scripts/code_quality.py --report        list every finding, not only regressions
python scripts/code_quality.py --only lint,dead
python scripts/code_quality.py --with-types    also run mypy
python scripts/code_quality.py --update        lower the baseline to today's counts
python scripts/code_quality.py --list-rules    every rule and what it checks
```

From an MCP client: `check_code_quality` (the same check, read-only) and
`code_structure_report` (design, complexity and rule summaries).

The tools are pinned in `requirements-dev.txt`
(`pip install -r requirements-dev.txt`). A different version can change what a
rule reports, so the check warns when the installed version is not the one the
baseline was recorded with.

## Waivers

A line that is right as written can waive one rule with a comment a reviewer
can judge:

```python
text = "caf\xc3\xa9"  # quality: allow QH006 (misdecoded on purpose)
```

A pragma waives only the rules it names, on its own line. For ruff codes the
waiver is ruff's own `# noqa: S110`, held to the same standard: name the code and
say why. A rule that is wrong everywhere is a configuration change, not a pragma sweep.

## Changing the rules

Everything project-specific is configuration in `pyproject.toml`:
`[tool.ruff.lint]` for ruff, and `[tool.code_quality]` with its `layers`,
`design`, `dead_code` and `invariants` tables for the rest. The checkers in
`scripts/quality/` are generic; a rule with no configuration does nothing.

Tightening a threshold raises counts, so it goes with a baseline update
(`--update --allow-increase`) in the same change, with the reason in the commit.

## CI

`.github/workflows/quality.yml` runs the default check on every push and pull
request. mypy is left to local runs: its findings depend on which packages are
installed, which CI does not reproduce exactly.
