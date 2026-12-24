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

- **Moved code keeps its ceilings.** Splitting or renaming a file puts its
  findings under a path the baseline has never seen. On a whole-repo run, a new
  path may take up to what the same rule freed elsewhere in that run, so the
  rule's total still cannot rise; each move prints as `MOVED n RULE to path`.
  A narrowed run cannot see where the counts came from, and zero-tolerance
  rules never move. The cost: fixing a finding in one file while adding the
  same rule's finding in a brand-new file also passes. The `MOVED` line shows it.

Exit status: `0` nothing rose, `1` a count rose, `2` a checker could not run. A
checker that could not run is never reported as clean. That includes a bug in
one of the in-process checkers: the run finds the files it crashes on, checks
every other file, reports the family as skipped (exit 2), and leaves those
files' baseline entries alone on `--update`.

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

### Memory and resources (`QD004`, ruff `B019`/`SIM115`, test warnings)

Python is memory-safe: no buffer overruns or use-after-free in this code. What
a process that runs for weeks can still do is keep things it no longer needs,
or hold handles it never closes. Four checks cover that:

- **Containers that only grow (`QD004`, in `src/`).** An attribute or
  module-level container that is added to after setup and never removed from
  holds every key it was given for the life of the bot. Bound it (a
  `deque(maxlen=n)`, a size cap, eviction), or, when its keys come from a fixed
  set, say so on its line: `# quality: allow QD004 (bounded: one per channel)`.
  `functools.cache` and `lru_cache(maxsize=None)` count too. The check stays
  quiet when it cannot see the container's whole life (passed to a call,
  aliased, or reached from outside its class), so a clean result is not proof.
  It found `GatewayWatch.silences`, `LoopWatch.stalls` and the country-lookup
  cache, which kept every silence, stall and location string forever.
- **`B019`:** `lru_cache` on a method keeps every `self` alive.
- **`SIM115`:** `open()` outside a `with` leaves the handle to the garbage
  collector; when a `with` cannot work, say what closes it.
- **Tests fail on a leaked file, socket, connection or subprocess.**
  `pytest.ini` turns `ResourceWarning`, and the unraisable warning it becomes
  in `__del__`, into errors.
- **Memory budgets (`tests/test_memory_budget.py`).** The long-lived objects run
  for thousands of real cycles; memory that `src/` still holds after the second
  phase, beyond the first, must stay under 16 KB. A budget test proves its own
  teeth: run against the old unbounded list, it fails.

### Project invariants (`QI`, from AGENTS.md section 2)

- `jobs.db` is opened read-only (`?mode=ro`, `uri=True`) by everything outside `src/`.
- MCP tool functions take explicit parameters (no `**kwargs`) and default to
  `format="compact"`.
- Logs are read with `_tail_lines`, never `read_text()`.

### Concurrency (`QC`) and data flow (`QF`)

Generic checks read from each module's own source, with stdlib defaults; a
project extends the lists in `[tool.code_quality.concurrency]` and `[flow]`
(`extra_blocking_calls`, `extra_async_blocking_calls`, `extra_executor_factories`,
`extra_sources`, `extra_sinks`, `extra_sanitizers`, `extra_resource_factories`,
`taint_parameters`) instead of the checkers naming anything in it. Tests are
not checked. Both families are off in a plain run until their first counts are
in the baseline; `--only concurrency,flow` runs them.

- `QC001` state changed under a lock in one place and with no lock in another.
  A helper counts as locked when every caller in its module holds the lock, or
  its name ends in `_locked`.
- `QC002` blocking call (sleep, network, subprocess, a wait on other work, a
  private database connection) while a lock is held. A shared connection used
  under its lock, and `Condition.wait()`, are not.
- `QC003` wait with no timeout. A future from `as_completed()` or `wait()`'s
  done set is already finished, and a worker loop parked on its queue or
  condition is the design.
- `QC004` locks taken in opposite orders, or a plain `Lock` taken again by its
  holder, through calls in the same module too.
- `QC005` work on an executor that waits for work it queued on the same
  executor: once every worker does it, the pool starves.
- `QC006` a container changed in place under a lock, returned while the lock
  is held.
- `QC007` a thread-side wait (`future.result()`, `join()`, ...) or a configured
  blocking call inside `async def`; ruff's `ASYNC` rules cover the stdlib calls.
- `QF001` data from a source (`input()`, `sys.argv`, `sys.stdin`, a `requests` or
  `httpx` response, `recv()`, parameters matching `taint_parameters`; the
  environment only through `extra_sources`) reaching a sink (`eval`, `os.system`,
  `subprocess(..., shell=True)`, `pickle.loads`, a query passed to `execute()`)
  with no sanitizer. Within a function, plus same-module helpers that return a
  source.
- `QF002` a connection, socket, executor, process or temporary file created in
  a function and not closed on every path (`open()` is ruff's `SIM115`).

Receivers are resolved before a method counts, so `", ".join(...)` is never a
thread join. What a module cannot show (a caller elsewhere, an alias) reads as
"no lock held", so a finding is a lead to read; waive a deliberate one on its
line with `# quality: allow QC003 (reason)`.

### Dead code (`QV`, vulture)

Unused functions, classes and unreachable branches in `src/` and `scripts/`.
Framework entry points (MCP tools, discord commands, events and views, test
fixtures, `on_*` overrides) are ignored by configuration. A finding is a lead:
confirm it before deleting (see `.claude/skills/dead-code-triage`).

### Types (`QT`, mypy)

mypy over `src/`, part of the default run. Its incremental cache lives in the
temp folder: about two minutes with no cache, a few seconds after that.
`--no-types` skips it. Before it ran by default, eight errors crept into
committed code unseen, and one accepted finding was a real bug (a `set`
trimmed with `pop()` as if it kept insertion order).

Each `QT001` is one defect. mypy repeats an error for each member of a union,
or for each parameter a `**` spread could fill, so the same code on the same
line counts once. Two kinds of error are dropped because they say nothing
about the code being wrong:
- `var-annotated`: mypy asking for an annotation it could not infer. `[types]
  ignore_codes` replaces this list, and `extra_ignore_codes` adds to it.
- `arg-type` or `call-overload` on a call that spreads a `**dict`: a
  `dict[str, object]` of options fails against every parameter, whatever keys
  it really holds.

## Tests: property templates, changed-line coverage, mutation

These are not ratcheted and have no baseline. They answer questions a static
check cannot: does the rule hold for every input, did any test run the line
I changed, would any test notice if that line were wrong.

### Property templates (`scripts/quality/properties.py`)

A property test states a rule and checks it on a few hundred generated cases
instead of three hand-picked ones. The templates are the common shapes of such
rules; a test fills one in with the real function and a case generator
(`gen(rng) -> case`, `rng` a seeded `random.Random`). A failure names the
template, the seed and the case, so `seeds=[that seed]` replays it.

| Template | The rule |
|---|---|
| `idempotent(f, gen)` | doing it twice is the same as once: `f(f(x)) == f(x)` |
| `idempotent_in_place(act, systems, observe=)` | the same for a save, a poll or a cursor move, which change the thing itself |
| `round_trip(enc, dec, gen)` | what goes in comes back: `dec(enc(x)) == x` |
| `bounded(f, gen, lo=, hi=)` | the result stays within limits that depend on the input |
| `monotonic(f, pairs)` | a larger input never gives a smaller result |
| `order_independent(f, gen)` | shuffling the input changes nothing |
| `nothing_lost(f, gen)` | the output is the input rearranged: nothing dropped, invented or repeated |
| `in_order(walks, histories)` | a walk that stops and resumes skips nothing and repeats nothing |
| `postcondition(f, gen, holds)` | every answer passes a check that is easier than computing it |
| `metamorphic(f, gen, change=, expect=)` | changing the input a known way changes the result a known way |
| `undoes(do, undo, gen)` | the undo puts the state back exactly |
| `matches_reference(f, ref, gen)` | the fast version agrees with an obviously right slow one; `f` against itself: the same input gives the same result |
| `never_crashes(f, gen, allowed=)` | hostile input raises nothing but the allowed errors |
| `equivalence_relation(same, triples)` | "the same as" holds both ways and in a chain, so groups do not depend on order |
| `stateful(make_real, make_model, steps)` | random sequences of operations: the real object agrees with a simple model after every step; a failure lists the steps |
| `for_all(gen, check)` | anything else; `check_in_order` and `check_nothing_lost` are the walk and multiset checks |

The function under test gets a copy of each case, so one that changes its
input in place is compared with the original, not with its own change. Things
that cannot be copied, or are compared by identity, are passed as they are.

Three more files hold templates for a kind of code each:

| Template | The rule |
|---|---|
| `structures.py`: `behaves_like(make, a_set(...))`, or `a_map`, `a_queue`, `a_counter` | the program's own structure does what the textbook one does |
| `failures.py`: `survives_faults(save, load, cases, reports=)` | killed, disk full or file held open at any step of a save: the old or the new contents remain, and no error is hidden |
| `failures.py`: `resources_returned(use, held, cases)` | every slot, lock or handle taken comes back, also after an error |
| `failures.py`: `no_leak(use, cases, allow=)` | used again and again, it does not keep more and more memory |
| `failures.py`: `spares_the_rest(run, items)` | one bad item costs only itself |
| `failures.py`: `calls_at_most(use, cases, times=)` | the expensive call is made at most so often for the same arguments |
| `threads.py`: `safe_under_threads(make, act, items, holds=, at_most=)` | many threads at once: all finish, nothing is lost, the limit is kept |
| `threads.py`: `linearizable(make_real, make_model, steps)` | every answer the threads got fits some one-at-a-time order of the same steps |
| `threads.py`: `no_starvation(make, wait=, rival=, patience=)` | a waiting task gets its turn while others keep coming |
| `threads.py`: `finishes_within(f, cases, seconds=)` | the call returns or gives up in time |

`tests/test_failures_and_threads.py` shows each on the bot's own code. Two
programs that share a file need no template of their own: use a thread
template, and let each thread open the file with an instance of its own. The
textbook types serve both: `linearizable(make, book.model, book.steps)` runs
`book = a_queue(...)` under threads. The thread templates depend on timing: a
pass means no race was found, and a failing seed may need several runs to fail again.

A generator may return `SKIP` for a case that does not apply; `min_cases`
(default 1) fails a test where fewer cases than that ran. Write the generator to produce the hard cases
(cut-offs, restarts, empty and duplicate inputs), not only typical ones:
`tests/test_ats_walk_properties.py` is the worked example, and its walk test
found a cursor that skipped companies after a failed fan-out.

### Changed-line coverage (`code_quality.py coverage`)

Runs the tests for the files you changed and lists every changed line no test
ran. Changed means changed since HEAD (`git diff -U0`); an untracked file
counts whole. Tracing is stdlib (`sys.monitoring`), a few percent slower than
a plain run.

### Mutation testing (`code_quality.py mutate`)

Makes small wrong versions of the changed lines (`>=` to `>`, `and` to `or`,
`+` to `-`, a constant plus one, `return x` to `return None`) and runs the
tests against each in a scratch copy. A mutant no test fails on is a
*survivor*: either the tests do not check that line's behaviour, or the
change makes no difference (an equivalent mutant, such as a buffer size).
Read each survivor and decide which; do not add a test only to kill one.
Lines no test runs are listed apart, not mutated. A run refuses to start if
the tests already fail. It costs one test run per mutant, so give it the
module's own tests (`--tests`) and run it in the background.

Without `--tests`, both commands pick the test files that import the target
module, or, when none does, the ones that name its top-level functions or
classes.

## Commands

```
python scripts/code_quality.py                 check against the baseline
python scripts/code_quality.py src/services    only these paths
python scripts/code_quality.py --report        list every finding, not only regressions
python scripts/code_quality.py --only lint,dead
python scripts/code_quality.py --no-types      skip mypy
python scripts/code_quality.py --update        lower the baseline to today's counts
python scripts/code_quality.py --list-rules    every rule and what it checks
python scripts/code_quality.py coverage        changed lines no test ran (changed src files, their tests)
python scripts/code_quality.py coverage src/x.py --tests tests/test_x.py
python scripts/code_quality.py mutate src/x.py --tests tests/test_x.py [--all-lines] [--max-mutants N]
python scripts/code_quality.py mutate src/x.py --tests tests/test_x.py --all-lines --lines 81,179,303-311
                                               re-check only the last run's survivors
python scripts/code_quality.py handoff         before handing a change back: the ratchet, the tests
                                               the change touches, and its untested changed lines;
                                               exits 1 on a regression or a failing test
python scripts/code_quality.py mutate-any FILE --cmd "node --test \"tests/js/*.test.mjs\"" [--root DIR]
                                               mutate and coverage for any language: any test command,
python scripts/code_quality.py coverage-any FILE --cmd "..." --lcov lcov.info
                                               LCOV coverage, token-level text mutants
                                               (scripts/quality/agnostic.py; Python keeps the AST ones)
```

From an MCP client: `check_code_quality` (the same check, read-only),
`code_structure_report` (design, complexity and rule summaries), `test_coverage`
and `mutation_test` (the `coverage` and `mutate` commands; keep `max_mutants`
small or narrow `lines`, since each mutant reruns the tests).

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
`design`, `dead_code`, `invariants`, `concurrency` and `flow` tables for the rest. The checkers in
`scripts/quality/` are generic; a rule with no configuration does nothing.

Tightening a threshold raises counts, so it goes with a baseline update
(`--update --allow-increase`) in the same change, with the reason in the commit.

## CI

`.github/workflows/quality.yml` runs the default check on every push and pull
request with `--no-types`. mypy is left to local runs: its findings depend on
which packages are installed, which CI does not reproduce exactly.
