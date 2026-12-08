"""Structure, hygiene and dead-code checks, held to a per-file count ratchet.

The package is split by job:

    rules       rule ids, families, Finding
    config      [tool.code_quality] from pyproject.toml
    sources     which files exist, read and parsed once per run
    astutil     small AST helpers the checks share
    checks/     one module per in-process family (hygiene, layers, design, invariants,
                concurrency, flow); model.py is the per-module lock and call model they share
    external    ruff, vulture and mypy, run as subprocesses
    runner      the family registry and collect()
    ratchet     the baseline: tally, compare, update
    reports     design and complexity summaries
    properties  property templates for tests (idempotent, round_trip, bounded, ...);
                not a check, stdlib only, nothing else here imports it
    api         read-only, plain-data check() and report() for the MCP server
    cli         python scripts/code_quality.py

The checkers are generic; what they apply to comes from configuration, and a
rule with no configuration does nothing. Nothing here edits code.
"""
from quality.config import Config, load_config
from quality.rules import FAMILIES, RULES, Finding
from quality.runner import DEFAULT_FAMILIES, RunResult, collect

__all__ = ["DEFAULT_FAMILIES", "FAMILIES", "RULES", "Config", "Finding", "RunResult", "collect", "load_config"]
