"""Rule ids, the families they belong to, and the Finding every check returns."""
from __future__ import annotations

from dataclasses import dataclass

# In run order. mypy ("types") is the slow one, so it runs last.
FAMILIES = ("hygiene", "layers", "design", "invariants", "concurrency", "flow", "lint", "dead", "types")

# Own rules carry a two-letter prefix naming their family; anything else is a ruff code.
_FAMILY_PREFIX = {"QH": "hygiene", "QL": "layers", "QD": "design", "QI": "invariants", "QC": "concurrency",
                  "QF": "flow", "QV": "dead", "QT": "types"}

RULES = {
    "QH001": "file is not valid UTF-8",
    "QH002": "UTF-8 byte-order mark (allowed in .ps1, which Windows PowerShell 5.1 needs)",
    "QH003": "CRLF and LF line endings mixed in one working-tree file",
    "QH004": "CRLF stored in the git index",
    "QH005": "invisible or bidirectional control character in a code file",
    "QH006": "mojibake: UTF-8 text that was decoded as cp1252, or U+FFFD",
    "QH007": "text I/O without an explicit encoding (Windows defaults to cp1252)",
    "QL001": "a lower layer imports a higher one ([layers] order)",
    "QL002": "the layered package imports a forbidden module ([layers] forbidden_imports)",
    "QD001": "module over the soft size limit; one count per further step",
    "QD002": "function longer than the line limit",
    "QD003": "module-level container mutated from functions (shared state with no owner)",
    "QD004": "container that only grows: added to after setup, never removed from (a leak in a long run)",
    "QI001": "a read-only database opened without ?mode=ro ([invariants] read_only_databases)",
    "QI002": "**kwargs on a tool function ([invariants] tool_decorator)",
    "QI003": "tool function whose format default is not [invariants] tool_format_default",
    "QI004": "read_text() on a file that must be tailed ([invariants] tail_only_names)",
    "QC001": "shared state changed under a lock in one place and with no lock in another",
    "QC002": "blocking call (I/O, sleep, a wait on other work) while a lock is held",
    "QC003": "wait with no timeout (future.result(), join(), wait(), queue.get())",
    "QC004": "locks taken in opposite orders, or a plain Lock taken again by its holder (deadlock)",
    "QC005": "work on an executor waiting for work it queued on the same executor (pool starvation)",
    "QC006": "lock-guarded container returned while the lock is held (the caller uses it unlocked)",
    "QC007": "thread-side wait or a configured blocking call inside async def (stalls the event loop)",
    "QF001": "data from an untrusted source reaches a dangerous call with no sanitizer",
    "QF002": "resource (connection, socket, executor, process, temp file) not closed on every path",
    "QV001": "unused function or method (vulture)",
    "QV002": "unused class (vulture)",
    "QV005": "unreachable code or a condition that is always the same (vulture)",
    "QT001": "mypy error",
}


@dataclass(frozen=True)
class Finding:
    rule: str
    path: str
    line: int
    message: str
    # How many counts this finding is worth; only QD001 uses more than one.
    weight: int = 1

    def text(self) -> str:
        return f"{self.path}:{self.line}: {self.rule} {self.message}"


def family_of(rule: str) -> str:
    return _FAMILY_PREFIX.get(rule[:2], "lint")


def rule_matches(rule: str, entry: str) -> bool:
    """Whether a configured entry covers a rule: 'F' covers F401 and 'E9' covers
    E999, but 'B' does not cover BLE001."""
    if not rule.startswith(entry):
        return False
    rest = rule[len(entry):]
    return not rest or rest[0].isdigit() or entry[-1].isdigit()
