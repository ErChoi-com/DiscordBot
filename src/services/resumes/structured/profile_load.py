"""Loading a profile's catalog, cached by the template and baseinfo stamps.
"""

from __future__ import annotations

import copy
from pathlib import Path

from .catalog import RenderConfig, STRUCTURED_CONFIG_FILENAME, STRUCTURED_GUIDANCE_FILENAME, TemplateCatalog
from .template_parse import drop_mismatched_baseinfo_blocks, parse_baseinfo_blocks, parse_skill_anchor_display, parse_skill_anchors, parse_template_catalog, reconcile_baseinfo_blocks
from .template_sync import _seed_structured_tags, sync_template_baseinfo


# (template, baseinfo) paths -> (file-mtime stamp, parsed catalog). A single
# command resolves the same profile 2-3 times (structured-or-legacy check in
# handlers, then the rewrite, then cover/bootstrap), each of which used to
# re-read and re-parse from disk. Keyed by the mtimes of all four profile
# files, so any edit — including load's own on-disk auto-sync — invalidates.
_PROFILE_CATALOG_CACHE: dict[tuple[str, str], tuple[tuple, TemplateCatalog | None]] = {}  # quality: allow QD004 (bounded: one per resume profile)


def _profile_cache_stamp(template_path: Path, baseinfo_path: Path) -> tuple:
    # mtime_ns + size, not float mtime: rapid successive writes (tests, the
    # auto-sync) can land inside float-mtime granularity and go stale.
    def _stat(path: Path) -> tuple[int, int]:
        try:
            st = path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return (-1, -1)

    return (
        _stat(template_path),
        _stat(baseinfo_path),
        _stat(template_path.parent / STRUCTURED_CONFIG_FILENAME),
        _stat(template_path.parent / STRUCTURED_GUIDANCE_FILENAME),
    )


def load_structured_profile(
    template_path: Path,
    baseinfo_path: Path,
) -> TemplateCatalog | None:
    """Load the catalog for a profile, or None if unsupported.

    A profile is structured when its template parses under the `% [category]`
    entry convention — nothing else gates it. Also picks up two optional
    per-profile files next to template.tex:
    - structured_config.json: rendering knobs (bullet budget, rewrite scope)
    - instructions.txt: free-text prompt guidance (voice, seniority). Legacy
      (non-structured) profiles also read this file, but for a full step-by-step
      LaTeX-authoring prompt instead — the two uses are mutually exclusive per
      profile since a profile is either structured or legacy, never both.

    Results are cached by file mtimes. Returns a DEEP COPY of the cached
    catalog: callers mutate render_config in place (the aggressive flags), and
    a shared instance would leak one build's mode into the next.
    """
    cache_key = (str(template_path), str(baseinfo_path))
    stamp = _profile_cache_stamp(template_path, baseinfo_path)
    cached = _PROFILE_CATALOG_CACHE.get(cache_key)
    if cached is not None and cached[0] == stamp:
        return copy.deepcopy(cached[1])

    catalog = _load_structured_profile_uncached(template_path, baseinfo_path)
    # Re-stamp after loading: the auto-sync inside may have rewritten files.
    _PROFILE_CATALOG_CACHE[cache_key] = (
        _profile_cache_stamp(template_path, baseinfo_path),
        catalog,
    )
    return copy.deepcopy(catalog)


def _load_structured_profile_uncached(
    template_path: Path,
    baseinfo_path: Path,
) -> TemplateCatalog | None:
    try:
        template_text = template_path.read_text(encoding="utf-8")
        baseinfo_text = baseinfo_path.read_text(encoding="utf-8")
    except OSError:
        return None
    catalog = parse_template_catalog(template_text)
    if catalog is None:
        # No tags at all. The auto-sync below only ever ran for a template that
        # already carried one, so a profile whose first tag was never added by
        # hand stayed on the legacy free-form path for good — which is where
        # every profile but one sat, none of them reached by any of the work
        # that has gone into this module. Seed the tags from the template's own
        # structure instead, and keep the legacy path for what genuinely cannot
        # be parsed.
        template_text, baseinfo_text, seed_messages = _seed_structured_tags(
            template_path, baseinfo_path, template_text, baseinfo_text,
        )
        for msg in seed_messages:
            print(f"[profile-sync] {msg}")
        catalog = parse_template_catalog(template_text)
        if catalog is None:
            return None

    # Auto-sync: detect entries the parser missed (no % [tag]) and fix on disk.
    parsed_titles = {entry.title for entry in catalog.entries}
    template_text, baseinfo_text, sync_messages = sync_template_baseinfo(
        template_path, baseinfo_path, template_text, baseinfo_text, parsed_titles,
    )
    if sync_messages:
        for msg in sync_messages:
            print(f"[profile-sync] {msg}")
        catalog = parse_template_catalog(template_text)
        if catalog is None:
            return None

    baseinfo_text, reconcile_messages = reconcile_baseinfo_blocks(baseinfo_path, catalog, baseinfo_text)
    for msg in reconcile_messages:
        print(f"[profile-sync] {msg}")

    catalog.skill_anchors = parse_skill_anchors(baseinfo_text)
    catalog.skill_anchor_display = parse_skill_anchor_display(baseinfo_text)
    catalog.baseinfo_blocks, catalog.baseinfo_profile = parse_baseinfo_blocks(baseinfo_text)
    for msg in drop_mismatched_baseinfo_blocks(catalog):
        print(f"[profile-sync] {msg}")

    config_path = template_path.parent / STRUCTURED_CONFIG_FILENAME
    if config_path.is_file():
        catalog.render_config = RenderConfig.from_file(config_path)

    guidance_path = template_path.parent / STRUCTURED_GUIDANCE_FILENAME
    if guidance_path.is_file():
        try:
            catalog.guidance = guidance_path.read_text(encoding="utf-8").strip()
        except OSError:
            catalog.guidance = ""

    return catalog
