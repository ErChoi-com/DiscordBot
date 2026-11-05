"""Read-only summaries for people and the MCP tools: design shape, complexity, imports."""
from __future__ import annotations

import ast

from quality.astutil import runtime_imports
from quality.checks.design import function_metrics, module_mutable_globals
from quality.checks.layers import strip_root
from quality.config import Config
from quality.sources import SourceCache, list_files, python_files


def module_name(cfg: Config, rel: str) -> str | None:
    """'src/services/job_service.py' -> 'services.job_service', the way the layered package imports it."""
    prefix = cfg.layer_root + "/"
    if not (rel.startswith(prefix) and rel.endswith(".py")):
        return None
    parts = rel[len(prefix):-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) or None


def import_graph(cfg: Config, files: list[str], sources: SourceCache) -> dict[str, set[str]]:
    """Module -> the modules of the layered package it imports at runtime."""
    modules = {m: rel for rel in files if (m := module_name(cfg, rel))}
    graph: dict[str, set[str]] = {m: set() for m in modules}
    for mod, rel in modules.items():
        tree = sources.tree(rel)
        if tree is None:
            continue
        package = mod if rel.endswith("__init__.py") else mod.rpartition(".")[0]
        for _line, level, module, names in runtime_imports(tree):
            if level:
                base = package.split(".") if package else []
                base = base[: len(base) - (level - 1)] if level > 1 else base
                module = ".".join([*base, module] if module else base)
            module = strip_root(cfg, module)
            for cand in [f"{module}.{n}" for n in names] + [module]:
                while cand and cand not in modules:
                    cand = cand.rpartition(".")[0]
                if cand and cand != mod:
                    graph[mod].add(cand)
    return graph


def file_design(cfg: Config, rel: str, sources: SourceCache, graph: dict[str, set[str]]) -> dict | None:
    text, tree = sources.text(rel), sources.tree(rel)
    if text is None or tree is None:
        return None
    fns = function_metrics(tree)
    mod = module_name(cfg, rel)
    return {
        "file": rel,
        "lines": len(text.splitlines()),
        "functions": len(fns),
        "classes": [
            {"name": c.name, "line": c.lineno, "lines": (c.end_lineno or c.lineno) - c.lineno + 1,
             "methods": sum(isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)) for b in c.body)}
            for c in ast.walk(tree) if isinstance(c, ast.ClassDef)
        ],
        "longest": [{"name": f.qualname, "line": f.line, "lines": f.length} for f in sorted(fns, key=lambda f: -f.length)[:5]],
        "most_complex": [{"name": f.qualname, "line": f.line, "complexity": f.complexity}
                         for f in sorted(fns, key=lambda f: -f.complexity)[:5]],
        "max_complexity": max((f.complexity for f in fns), default=0),
        "long_functions": sum(f.length > cfg.function_line_limit for f in fns),
        "mutable_globals": [name for _line, name in module_mutable_globals(tree)],
        "global_statements": sum(isinstance(n, ast.Global) for n in ast.walk(tree)),
        "imports": sorted(graph.get(mod, ())) if mod else [],
        "imported_by": sorted(m for m, deps in graph.items() if mod in deps) if mod else [],
    }


def design_summary(cfg: Config, target: str = "", top: int = 10) -> dict:
    """Size, complexity, state and coupling for one file, or a row per file for a folder."""
    files = list_files(cfg.root)
    sources = SourceCache(cfg.root)
    graph = import_graph(cfg, files, sources)
    chosen = list(python_files(files, [target] if target else cfg.design_roots))
    rows = [r for rel in chosen if (r := file_design(cfg, rel, sources, graph))]
    if len(rows) == 1 and target.endswith(".py"):
        return rows[0]
    rows.sort(key=lambda r: -r["lines"])
    return {
        "target": target or ",".join(cfg.design_roots),
        "files": len(rows),
        "rows": [
            {"file": r["file"], "lines": r["lines"], "functions": r["functions"], "classes": len(r["classes"]),
             "max_complexity": r["max_complexity"], "long_functions": r["long_functions"],
             "fan_out": len(r["imports"]), "fan_in": len(r["imported_by"]), "mutable_globals": len(r["mutable_globals"])}
            for r in rows[:top]
        ],
    }


def complexity_rows(cfg: Config, target: str = "", minimum: int = 1) -> list[dict]:
    """Every function at or above a complexity, most complex first."""
    sources = SourceCache(cfg.root)
    rows = []
    for rel in python_files(list_files(cfg.root), [target] if target else cfg.design_roots):
        tree = sources.tree(rel)
        for fn in function_metrics(tree) if tree is not None else ():
            if fn.complexity >= minimum:
                rows.append({"file": rel, "line": fn.line, "name": fn.qualname, "complexity": fn.complexity,
                             "lines": fn.length, "args": fn.args})
    rows.sort(key=lambda r: (-r["complexity"], -r["lines"]))
    return rows
