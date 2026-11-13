"""Structure, hygiene and dead-code checks, held to a per-file count ratchet.

    python scripts/code_quality.py                 check against the baseline
    python scripts/code_quality.py --report        list every finding, not only regressions
    python scripts/code_quality.py --update        lower the baseline to today's counts
    python scripts/code_quality.py --no-types      skip mypy (about two minutes with no cache, seconds after)
    python scripts/code_quality.py --list-rules    what each rule checks

The checks live in scripts/quality/; this file is only the entry point.
Settings are [tool.code_quality] in pyproject.toml.
"""
from quality.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
