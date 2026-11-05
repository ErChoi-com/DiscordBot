"""Which part of the layered package may import which (QL)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from quality.astutil import runtime_imports
from quality.config import Config
from quality.rules import Finding
from quality.sources import python_files

if TYPE_CHECKING:
    from quality.runner import RunContext


def run(ctx: RunContext) -> list[Finding]:
    cfg = ctx.cfg
    rank = cfg.layer_rank()
    forbidden = set(cfg.forbidden_imports)
    if not rank and not forbidden:
        return []
    findings = []
    for rel in python_files(ctx.files, (cfg.layer_root,)):
        tree = ctx.sources.tree(rel)
        if tree is None:
            continue
        own = layer_of(cfg, rel, rank)
        for line, level, module, names in runtime_imports(tree):
            if level:
                continue  # relative imports stay inside their own package
            for target in imported_tops(cfg, module, names):
                if target in forbidden:
                    findings.append(Finding("QL002", rel, line, f"imports {target}, which {cfg.layer_root}/ must not"))
                elif own is not None and target in rank and rank[target] < rank[own]:
                    findings.append(Finding("QL001", rel, line, f"{own} imports {target}, a higher layer"))
    return findings


def strip_root(cfg: Config, module: str) -> str:
    """'src.services.x' -> 'services.x', for code that imports the root by name."""
    prefix = cfg.layer_root.replace("/", ".") + "."
    return module[len(prefix):] if module.startswith(prefix) else module


def imported_tops(cfg: Config, module: str, names: tuple[str, ...]) -> list[str]:
    """The top-level packages an absolute import reaches."""
    module = strip_root(cfg, module)
    if module == cfg.layer_root.replace("/", "."):
        return list(names)
    return [module.split(".", 1)[0]] if module else []


def layer_of(cfg: Config, rel: str, rank: dict[str, int]) -> str | None:
    prefix = cfg.layer_root + "/"
    if not rel.startswith(prefix):
        return None
    first = rel[len(prefix):].split("/", 1)[0]
    top = first[:-3] if first.endswith(".py") else first
    return top if top in rank else None
