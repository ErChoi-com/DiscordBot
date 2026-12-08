"""Rendering a selection into LaTeX: render_structured_resume and the
refit entry points that re-render the same selection with fewer or more
bullets for page fit.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from .catalog import MAX_ENTRY_DEPTH, MAX_VISIBLE_BULLETS, MIN_ENTRY_DEPTH, RenderConfig, RenderReport, STRONG_DEPTH_LENGTH_RATIO, STRONG_FREE_ENTRY_HEADERS, StructuredSelection, TemplateCatalog, TemplateEntry, _effective_render_config
from .template_parse import _arrange_sections
from .posting_echo import trim_posting_echoes
from .bullet_text import _cap_bold_density, _cap_bold_per_clause, _demote_unworthy_bolds, _is_boldworthy, _whole_token_search, validate_tailored_bullet
from .skills_llm import apply_llm_skills_rewrite
from .emphasis import cap_term_bolds, decide_bullet_bolds, restore_name_casing, retarget_header_tech
from .skills import _SKILLS_DEFAULT_FILTER_GENEROSITY, _collect_skills_items, _filter_keywordless_bullets, _inject_jd_tools_into_skills, _reconcile_skills_and_bullets, _rewrite_skills_for_jd
from .consistency import MAX_BOLD_TERM_BULLETS, _complete_ranking, _entry_date_span, _rank_index, diversify_opening_verbs, drop_swapped_canonical_duplicates, enforce_cross_bullet_consistency, lint_render_fidelity, restore_thinned_rewrites, revert_borrowed_figures
from .skills_section import _augment_skills_with_owned_anchors, _dedupe_skills_items, printed_skills, reorder_skills_for_keywords


def refit_render_config(config: RenderConfig, visible_bullets: int, fewer: int) -> RenderConfig:
    """Budget to re-render a selection with `fewer` bullets (negative: more).
    Growing retires the char estimate; the compile that follows judges fit.
    """
    target = max(1, visible_bullets - fewer)
    if fewer >= 0:
        return replace(
            config,
            max_visible_bullets=target,
            min_visible_bullets=min(config.min_visible_bullets, target),
        )
    return replace(
        config,
        max_visible_bullets=target,
        min_visible_bullets=target,
        max_total_bullet_chars=10**6,
    )


def structured_refit(catalog: "TemplateCatalog", selection: "StructuredSelection", *args: Any, **kwargs: Any):
    """Render once and return (latex, report, refit) for page fit.

    refit(n) re-renders the same selection with n fewer bullets (negative:
    more) and reports how many it actually removed. Growth never passes the
    page's bullet ceiling: short bullets let one page grow to 19 one-liners
    (2026-09-15). A growth step that would returns "nothing added", which
    sends page fit on to its next, smaller step.
    """
    latex_document, report = render_structured_resume(catalog, selection, *args, **kwargs)
    rendered = report.visible_bullet_count

    def refit(fewer: int) -> tuple[str, int]:
        config = refit_render_config(catalog.render_config, rendered, fewer)
        latex, new = render_structured_resume(replace(catalog, render_config=config), selection, *args, **kwargs)
        if fewer < 0 and new.visible_bullet_count > max(MAX_VISIBLE_BULLETS, rendered):
            return latex_document, 0
        return latex, rendered - new.visible_bullet_count

    return latex_document, report, refit


def render_structured_resume(
    catalog: TemplateCatalog,
    selection: StructuredSelection,
    jd_inject_tools: tuple[str, ...] = (),
    jd_text: str = "",
    llm_domain_gated: frozenset[str] = frozenset(),
    llm_rewritten_skills: Any = None,
    skills_vetoed: frozenset[str] = frozenset(),
) -> tuple[str, RenderReport]:
    """Deterministically render the resume from template parts + selection.

    `llm_rewritten_skills` is the strong-aggressive LLM skills-rewrite
    payload ({label: [items]]}), or None when that pass was skipped/failed —
    see structured.build_skills_rewrite_prompt / resume_writer._llm_rewrite_skills.
    It only ever overlays labels it covers with owned-skill items; the
    deterministic reorder/inject path underneath always runs first, so a
    partial or missing payload still yields a fully reordered tail.

    Every entry is eligible; the model's ranking decides what fills the page.
    No entry is unconditionally forced in or barred by category — the only
    guarantee is capacity-based: exclusions are honoured while the remaining
    entries can still meet the bullet minimum, and rolled back (in ranked
    order) when they cannot.
    """
    config = _effective_render_config(catalog.render_config)
    template_order = [entry.entry_id for entry in catalog.entries]
    known_ids = set(template_order)
    ranking = _complete_ranking(catalog, selection)

    # Featured entries lead the ranking (stable sort keeps their relative
    # order) so the budget loop places them before anything it could run out
    # of room for.
    featured_ids = {eid for eid in selection.featured if eid in known_ids}
    ranked_entries = sorted(
        catalog.entries,
        key=lambda e: (
            e.entry_id not in featured_ids,
            _rank_index(e.entry_id, ranking, template_order),
        ),
    )
    excluded_ids = {eid for eid in selection.exclusions if eid in known_ids} - featured_ids
    ignored_exclusions: list[str] = []

    # Domain-fit gate: a specialist-tagged entry only earns ranking-eligibility
    # when the JD text itself names its domain, not just a generic shared verb.
    # This runs BEFORE the budget loop and folds into excluded_ids so it gets
    # the exact same capacity-rollback safety net as a model-chosen exclusion.
    domain_gated_ids: set[str] = set()
    if jd_text:
        jd_lower = jd_text.lower()
        for entry in catalog.entries:
            if entry.entry_id in excluded_ids:
                continue
            terms = [
                term
                for category in entry.categories
                for term in config.specialist_categories.get(category, ())
            ]
            if terms and not any(_whole_token_search(jd_lower, term) for term in terms):
                domain_gated_ids.add(entry.entry_id)
    # General-purpose companion to the term-list gate above: entries the LLM
    # domain-fit audit flagged (see DOMAIN_FIT_AUDIT_PROMPT_HEADER), which
    # needs no curated category/term list and so covers domains the profile
    # owner never configured. Reported through the same domain_gated_entries
    # field — both sources get the identical capacity-rollback safety net.
    domain_gated_ids |= {eid for eid in llm_domain_gated if eid in known_ids}
    domain_gated_ids -= featured_ids
    excluded_ids |= domain_gated_ids

    # Bullet budget: entries by relevance until the minimum is reached (or all
    # are placed while still under the maximum).
    kept_indices: dict[str, list[int]] = {}
    included: list[TemplateEntry] = []
    total = 0

    def _try_add(entry: TemplateEntry) -> bool:
        nonlocal total
        shown = min(len(entry.bullets), MAX_ENTRY_DEPTH)
        if total >= config.min_visible_bullets and total + shown > config.max_visible_bullets:
            return False
        included.append(entry)
        # Every index stays a candidate until the front-load below has put the
        # model's preferred bullets first; the cap is applied after that.
        kept_indices[entry.entry_id] = list(range(len(entry.bullets)))
        total += shown
        return True

    for entry in ranked_entries:
        if entry.entry_id in excluded_ids:
            continue
        _try_add(entry)

    # Capacity rollback: if honouring the exclusions leaves the page
    # under-full, re-admit excluded entries in relevance order. Floored at
    # min_page_bullets (gating once left 3 bullets on a 70%-empty page).
    rollback_floor = max(
        config.min_visible_bullets,
        min(config.min_page_bullets, sum(min(len(e.bullets), MAX_ENTRY_DEPTH) for e in catalog.entries)),
    )
    if total < rollback_floor:
        for entry in ranked_entries:
            if entry.entry_id not in excluded_ids:
                continue
            if _try_add(entry):
                excluded_ids.discard(entry.entry_id)
                ignored_exclusions.append(entry.entry_id)
            if total >= rollback_floor:
                break

    excluded_entries = sorted(excluded_ids)

    # Front-load each entry: display bullets most-relevant-first when the
    # model provided an order ("place key qualifications where the reader
    # looks first"). Trimming below then cuts from the tail, i.e. the least
    # relevant bullets are sacrificed first.
    for entry in included:
        order = selection.bullet_order.get(entry.entry_id)
        if not order:
            continue
        kept = kept_indices[entry.entry_id]
        ordered = [index for index in order if index in kept]
        kept_indices[entry.entry_id] = ordered + [i for i in kept if i not in ordered]

    # Per-entry cap: shed the model's flagged weak bullets first, then the
    # least relevant tail.
    for entry in included:
        kept = kept_indices[entry.entry_id]
        for weak_index in selection.weak_bullets.get(entry.entry_id, []):
            if len(kept) <= MAX_ENTRY_DEPTH:
                break
            if weak_index in kept:
                kept.remove(weak_index)
        del kept[MAX_ENTRY_DEPTH:]

    # Over budget: trim from the least relevant entries first, never below one
    # bullet per included entry. Within an entry, trim the
    # model's flagged weakest bullet first, otherwise the last one. Budget is
    # both bullet COUNT and total bullet CHARACTERS: tailored bullets run
    # longer than canonical ones, and a 15-bullet render of long bullets
    # overflows to a second page even though the count fits.
    # The rewrite-scope dial: "selection" ignores model bullet text entirely;
    # "limited" applies it only to the first N bullets in document order (the
    # ones a skimming recruiter reads); "full" applies it everywhere.
    effective_bullets: dict[str, list[str]] = (
        {} if config.rewrite_scope == "selection" else selection.bullets
    )

    def _estimated_chars() -> int:
        chars = 0
        for entry in included:
            provided = effective_bullets.get(entry.entry_id, [])
            for index in kept_indices[entry.entry_id]:
                if index < len(provided) and provided[index].strip():
                    chars += min(len(provided[index]), config.max_bullet_chars)
                else:
                    chars += len(entry.bullets[index])
        if config.strong_aggressive:
            # Fabricated bullets run near max length AND entry headers eat
            # real page height the char model otherwise ignores — count each
            # included entry past a normal page's share as roughly one
            # bullet-line of overhead (observed live: 12 fabricated bullets
            # overflowed while a 14-bullet page with fewer entries fit).
            #
            # Charged only ABOVE the entry count a normal page already
            # carries: max_total_bullet_chars was calibrated on normal-mode
            # renders at ~5-6 entries, which pay for those headers implicitly;
            # billing all of them again held strong-aggressive to 9-10 bullets
            # (measured 2026-08-26 over the 14-JD corpus).
            entry_count = sum(1 for e in included if kept_indices[e.entry_id])
            chars += 110 * max(0, entry_count - STRONG_FREE_ENTRY_HEADERS)
        return chars

    def _trim_order() -> list[TemplateEntry]:
        return list(reversed(included))

    def _trim_one(entry: TemplateEntry) -> None:
        nonlocal total
        kept = kept_indices[entry.entry_id]
        for weak_index in selection.weak_bullets.get(entry.entry_id, []):
            if weak_index in kept and len(kept) > 1:
                kept.remove(weak_index)
                total -= 1
                return
        kept.pop()
        total -= 1

    def _drop(entry: TemplateEntry) -> None:
        nonlocal total
        total -= len(kept_indices[entry.entry_id])
        included.remove(entry)
        del kept_indices[entry.entry_id]

    def _trim_depth_first() -> bool:
        """One page-fit step, preferring depth over breadth.

        Costs are paid from the least relevant entry upward: it is thinned to
        MIN_ENTRY_DEPTH, then dropped whole, before any more relevant entry
        loses a bullet.

        A listing thinned below MIN_ENTRY_DEPTH is a stub — the header of a job
        with a single line under it — and a page of stubs reads as a broken
        render rather than a lean one. So dropping the least relevant entry
        outright always beats stubbing: three entries carrying two bullets each
        say more than five carrying one. Thinning to a single bullet is
        therefore reachable only when ONE entry is left to thin, which is the
        genuine floor of the page rather than a budget artefact.
        """
        nonlocal total
        order = _trim_order()
        for entry in order:
            # Least relevant first, and each entry is spent completely — thinned
            # to MIN_ENTRY_DEPTH, then dropped — before a more relevant entry is
            # touched at all. Sweeping the page thinning everything to the
            # minimum first would be breadth-first, which is what this exists to
            # avoid: it costs the best entry its depth to keep the worst alive.
            if len(kept_indices[entry.entry_id]) > MIN_ENTRY_DEPTH:
                _trim_one(entry)
                return True
            if sum(1 for other in included if other.section == entry.section) > 1:
                _drop(entry)
                return True
        # Every section is down to a single entry, so nothing can be given up
        # without emptying one. Only here is stubbing the lesser evil.
        for entry in order:
            if len(kept_indices[entry.entry_id]) > 1:
                _trim_one(entry)
                return True
        return False

    # Page fit beats the bullet minimum: character trimming may dip slightly
    # below min_visible_bullets, because a second page is the worse outcome.
    # Aggressive builds get more headroom here (live-trial evidence,
    # 2026-07-12: not stripping filler clauses and loosening the cross-bullet
    # repetition reverts both mean fewer bullets fall back to short canonical
    # text, so aggressive bullets run longer on average — a real Operations
    # Development listing still overflowed to 2 pages at the normal floor of
    # min_visible_bullets-2 even after max_bullet_chars stopped scaling).
    # How far below min_visible_bullets character pressure may push the count
    # before a second page becomes the worse outcome. Modes that write longer
    # bullets need more room (see the 2026-07-12 note above).
    char_trim_headroom = 6 if config.strong_aggressive else 5 if config.aggressive else 2

    # Deliberately NOT also floored at MIN_ENTRY_DEPTH per included entry. That
    # looks like the natural place to stop the page stubbing every listing, but
    # it deadlocks: once every entry sits at MIN_ENTRY_DEPTH the structural
    # floor equals `total`, this condition goes false, and the loop stops
    # trimming no matter how far over the character budget the page is — the
    # drop step that would have relieved the pressure lives INSIDE the loop it
    # just switched off. A 5-entry page of 2 long bullets each stayed 40x over
    # budget (2026-09-16). Stubbing is prevented in _trim_depth_first instead,
    # which spends entries whole rather than thinning them into stubs.
    char_trim_floor = max(config.min_visible_bullets - char_trim_headroom, 1)

    # No line budget here any more. A 95-chars-per-line estimate held strong
    # builds to 10-13 bullets (r62st, 2026-10-02) and, applied inside refit,
    # undid every growth step on an underfilled page. Page fit now measures
    # each bullet's wrapped lines in the real font (layout.py) and sheds
    # exactly what the page cannot hold, in this same depth-first order.
    while total > config.max_visible_bullets or (
        total > char_trim_floor and _estimated_chars() > config.max_total_bullet_chars
    ):
        if not _trim_depth_first():
            break

    # Order entries inside each section by relevance to this listing.
    def _entry_sort_key(entry: TemplateEntry) -> tuple[int, int]:
        return _rank_index(entry.entry_id, ranking, template_order)

    fallbacks: list[str] = []
    tailored_used = 0
    rendered_bullet_count = 0
    header_tech_applied: list[str] = []
    header_tech_rejected: list[str] = []
    flexible_headers: dict[str, str] = {}
    listing_keywords = tuple(selection.keywords)

    def _entry_grounding(entry: TemplateEntry) -> str:
        background = " ".join(
            catalog.baseinfo_blocks.get(tag, "") for tag in entry.categories
        )
        return f"{' '.join(entry.bullets)} {entry.header} {background}".strip()

    # Header tech lists: the model may re-aim each entry's \textit{...} tool
    # list at the listing, grounded strictly in that entry's own facts.
    for entry in included:
        tools = selection.header_tech.get(entry.entry_id)
        if not tools:
            continue
        # Grounded in the entry's own facts in EVERY mode. Strong-aggressive
        # used to append `tools` to the grounding text before validating
        # `tools` against it, which is self-certifying: every proposed item
        # passed because it had just been added to its own ground truth.
        #
        # That is how "eebot Mobile Robot System | TCP/IP, VPN, VMware" reached
        # a rendered PDF — the same project reads "Arduino, Raspberry Pi, C++"
        # on another listing. Strong-aggressive may fabricate BULLETS from the
        # JD, which is the mode's whole point, but a header tech list is
        # structural: it states what the project WAS, not how it is being
        # pitched, and a mobile robot running VMware is incoherent on its face.
        # Fabricating bullets is the licence; fabricating the entry's identity
        # is not.
        grounding = _entry_grounding(entry)
        listed_skills = catalog.skill_anchors + tuple(item.lower() for item in _collect_skills_items(catalog.tail))
        new_header, reason = retarget_header_tech(
            entry.header, tools, grounding, listed_skills,
        )
        if new_header is not None and new_header != entry.header:
            flexible_headers[entry.entry_id] = new_header
            header_tech_applied.append(entry.entry_id)
        elif reason is not None:
            header_tech_rejected.append(f"{entry.entry_id}: {reason}")

    # Section order follows the RANKING, not the template, so a candidate whose
    # strongest answer to this listing is a project is not forced to show two
    # weaker jobs first. A student's Projects section is often the most
    # relevant thing on the page and the template pinned it below Experience
    # unconditionally.
    #
    # Keyed on each section's BEST entry: whichever section owns the top-ranked
    # entry leads. The sort is stable, so sections whose best entries tie keep
    # template order, and a profile whose ranking puts an experience entry
    # first renders exactly as before. `_entry_sort_key` already falls back to
    # template order for entries the model did not rank, so an unranked or
    # failed response also renders exactly as before.
    section_order = sorted(
        catalog.entry_sections,
        key=lambda name: min(
            (_entry_sort_key(e) for e in included if e.section == name),
            default=(10**6, 10**6),
        ),
    )

    # Resolve every kept bullet's final text first (in document order), so the
    # cross-bullet guards can see the whole page before anything renders.
    def _section_entries(section_name: str) -> list[TemplateEntry]:
        """Entries for one section, in the order a reader expects them.

        Dated sections go newest first. Relevance decides which entries appear,
        which section leads and what every bullet says -- it should not also
        scramble the dates, because a page that runs July 2022 -> January 2026
        -> September 2025 reads as a mistake however well targeted it is.
        Measured over 28 builds of HEAD: 89% rendered Experience out of order,
        and both PDF reviews reached it independently.

        Undated sections keep the relevance ranking. Projects have no
        chronology to respect, so this is decided by whether the entries carry
        dates at all rather than by naming a section -- a template calling the
        section "Work History" or "Research" behaves the same way.

        All-or-nothing per section: if any entry's date is unreadable the whole
        section falls back to relevance, because a half-sorted section is worse
        than either order done consistently.
        """
        entries = [e for e in included if e.section == section_name]
        spans = {e.entry_id: _entry_date_span(e.header) for e in entries}
        if len(entries) > 1 and all(spans[e.entry_id] for e in entries):
            # Ends first, then starts, so two ongoing roles order by which
            # began more recently. Rank breaks a genuine tie so the result
            # stays deterministic.
            return sorted(
                entries,
                key=lambda e: (
                    tuple(-v for pair in spans[e.entry_id] or () for v in pair),
                    _entry_sort_key(e),
                ),
            )
        return sorted(entries, key=_entry_sort_key)

    ordered_entries: list[TemplateEntry] = []
    for section_name in section_order:
        ordered_entries.extend(_section_entries(section_name))

    ordered_keys: list[tuple[str, int]] = []
    canonical_texts: dict[tuple[str, int], str] = {}
    resolved: dict[tuple[str, int], str] = {}
    tailored_flags: dict[tuple[str, int], bool] = {}
    if config.strong_aggressive:
        # Depth over breadth: in strong-aggressive a SHORTER bullets list is an
        # intentional "fewer, heavier bullets" choice — drop the unwritten
        # trailing slots instead of padding them with canonical text (canonical
        # filler is off-message on a fabricated page).
        #
        # The discount is conditional on actually paying for it. Measured
        # 2026-08-25: strong-aggressive returned 9 bullets per page against
        # normal mode's 14, at the SAME average length (~130 chars) — it took
        # the shorter list without writing heavier bullets, leaving a third of
        # the page empty. So honour the short list only when what was written
        # is genuinely denser than the canonical text it replaced.
        #
        # A per-bullet MEAN-length ratio was the wrong meter for that, and is
        # why the page still came back short: dropping 5 slots for 3 bullets
        # clears a 1.15x mean while writing 30% less text than the slots it
        # replaced. The trade is measured in total characters instead — the
        # written bullets must carry at least as much text as the canonical
        # slots they stand in for (plus the ratio's margin), so a shorter list
        # can never shrink the page's text volume.
        #
        # Volume parity alone is still not enough: it holds entry by entry
        # while the PAGE ends up with too few bullets to look filled, because
        # nothing was looking at the total. Trims are therefore collected
        # first, then applied heaviest-first only while the page stays at or
        # above min_visible_bullets.
        candidate_trims: list[tuple[float, str, list[int]]] = []
        for entry in ordered_entries:
            provided = effective_bullets.get(entry.entry_id, [])
            if not provided:
                continue
            trimmed_kept = [
                i for i in kept_indices[entry.entry_id] if i < len(provided)
            ]
            # The trade shortens an entry to however many bullets the model
            # chose to write, so a model that writes one bullet for a two- or
            # four-slot entry renders that entry as a stub. The page total below
            # is the only other guard and it is a PAGE total: it happily lets one
            # entry collapse to a lone line while the rest stay full, which is
            # exactly the shape the complaint describes.
            #
            # Refused rather than topped back up to MIN_ENTRY_DEPTH. A top-up
            # shrinks the drop, which can carry a trim over the page-total guard
            # that would otherwise have been refused outright — this guard is
            # meant to remove renders, never to enable new ones.
            if len(trimmed_kept) < MIN_ENTRY_DEPTH:
                continue
            if not trimmed_kept or len(trimmed_kept) == len(kept_indices[entry.entry_id]):
                continue
            written_chars = sum(
                len(str(provided[i])) for i in trimmed_kept if str(provided[i]).strip()
            )
            canonical_chars = sum(
                len(entry.bullets[i]) for i in kept_indices[entry.entry_id]
            )
            if written_chars < canonical_chars * STRONG_DEPTH_LENGTH_RATIO:
                continue
            ratio = written_chars / canonical_chars if canonical_chars else 0.0
            candidate_trims.append((ratio, entry.entry_id, trimmed_kept))

        total_kept = sum(len(v) for v in kept_indices.values())
        for ratio, entry_id, trimmed_kept in sorted(
            candidate_trims, key=lambda item: item[0], reverse=True
        ):
            dropped = len(kept_indices[entry_id]) - len(trimmed_kept)
            if total_kept - dropped < config.min_visible_bullets:
                continue
            kept_indices[entry_id] = trimmed_kept
            total_kept -= dropped

    for entry in ordered_entries:
        provided = effective_bullets.get(entry.entry_id, [])
        for index in kept_indices[entry.entry_id]:
            key = (entry.entry_id, index)
            canonical = entry.bullets[index]
            text = canonical
            tailored = False
            rewrite_allowed = (
                config.rewrite_scope != "limited"
                or rendered_bullet_count < config.limited_rewrite_bullets
            )
            rendered_bullet_count += 1
            # Empty slots mean "no rewrite for this index" (e.g. a bullet the
            # grounding audit stripped) — render canonical without a fallback
            # reason; the audit reports its own reasons.
            if rewrite_allowed and index < len(provided) and str(provided[index]).strip():
                sanitised, reason = validate_tailored_bullet(
                    provided[index],
                    canonical,
                    config,
                    catalog.skill_anchors,
                    entry_context=_entry_grounding(entry),
                    listing_keywords=listing_keywords,
                )
                if sanitised is not None and entry.entry_id in domain_gated_ids:
                    # Judged off-domain but kept for capacity: no listing tools
                    # the entry never used ("Perl script to audit financial logs").
                    grounding = _entry_grounding(entry)
                    borrowed = [tool for tool in jd_inject_tools
                                if _whole_token_search(sanitised, tool) and not _whole_token_search(grounding, tool)]
                    if borrowed:
                        sanitised, reason = None, f"listing tool {borrowed[0]!r} on an off-domain entry"
                if sanitised is not None:
                    text = sanitised
                    tailored = True
                else:
                    fallbacks.append(f"{entry.entry_id}[{index}]: {reason}")
            ordered_keys.append(key)
            canonical_texts[key] = canonical
            resolved[key] = text
            tailored_flags[key] = tailored

    # Before every revert-aware pass below, so the duplicate and consistency
    # checks see the canonical text this restores.
    fallbacks += restore_thinned_rewrites(ordered_keys, canonical_texts, resolved, tailored_flags)
    if not config.strong_aggressive:
        entry_texts = {entry.entry_id: " ".join(entry.bullets) for entry in catalog.entries}
        fallbacks += revert_borrowed_figures(ordered_keys, canonical_texts, resolved, tailored_flags, entry_texts)

    if config.strong_aggressive:
        fallbacks += _filter_keywordless_bullets(
            ordered_keys, resolved, kept_indices, selection.keywords, jd_inject_tools,
            tailored_flags=tailored_flags,
            min_visible=config.min_visible_bullets,
        )
        total = sum(len(v) for v in kept_indices.values() if v)

    consistency_kwargs = (
        {
            "near_duplicate_jaccard": 0.95,
            "opening_overlap_jaccard": 0.85,
            # 10 let "Peer Tutor in Graphic Design" open 6 bullets across four
            # entries; 5 reverted 3 bullets in 36 recorded strong builds.
            "max_phrase_bullets": 5,
            "max_stem_bullets": 12,
            # NOT loosened with the rest. The others are relaxed because a mode
            # that writes bullets from the JD legitimately reuses the JD's
            # vocabulary; this one is the guard against that licence collapsing
            # into a single word repeated down the page, which is the failure
            # this mode actually produces.
            "max_bold_bullets": MAX_BOLD_TERM_BULLETS,
        }
        if config.strong_aggressive
        else {
            "near_duplicate_jaccard": 0.92,
            "opening_overlap_jaccard": 0.75,
            "max_phrase_bullets": 4,
            "max_stem_bullets": 5,
            "max_bold_bullets": MAX_BOLD_TERM_BULLETS,
        }
        if config.aggressive
        else {}
    )
    fallbacks += enforce_cross_bullet_consistency(
        ordered_keys, canonical_texts, resolved, tailored_flags, **consistency_kwargs
    )
    if not config.strong_aggressive and jd_text:
        # A posting word the candidate never uses, appended to bullet after
        # bullet; strong mode is built to inject the posting and keeps its own caps.
        fallbacks += trim_posting_echoes(ordered_keys, canonical_texts, resolved, tailored_flags, jd_text)
    superseded = drop_swapped_canonical_duplicates(
        ordered_keys, canonical_texts, resolved, tailored_flags, kept_indices
    )
    if superseded:
        fallbacks += superseded
        total = sum(len(v) for v in kept_indices.values() if v)
    # Runs AFTER the consistency pass: that pass reverts bullets to canonical
    # text, and the canonical text is where most of the opener repetition comes
    # from — diversifying earlier would be silently undone by every revert.
    diversify_opening_verbs(ordered_keys, resolved)

    # Canonical bullets never pass through validate_tailored_bullet, so without
    # this they render the template's raw emphasis — up to 6 bolds a bullet,
    # including descriptive spans like \textbf{PCB circuits} — right beside
    # tailored bullets just held to the tool-name policy. Two conventions on one
    # page is worse than either alone.
    #
    # This runs AFTER the consistency pass on purpose: that pass reverts
    # bullets to canonical text (`_revert` -> resolved[key] = canonicals[key]),
    # so normalising earlier gets silently undone. Found live (2026-08-11, CMiC
    # Software Engineer Co-op): a reverted bullet rendered with 5 bolds under a
    # cap of 3. _render_entry redecides every bold from the posting; this still
    # shapes the bullets a posting too thin to judge leaves as they are.
    if not config.strong_aggressive:
        for key, is_tailored in tailored_flags.items():
            if is_tailored:
                continue
            text = _demote_unworthy_bolds(resolved[key], catalog.skill_anchors)
            text = _cap_bold_density(
                text, listing_keywords, config.max_bold_per_bullet
            )
            resolved[key] = _cap_bold_per_clause(
                text, listing_keywords, config.max_bold_per_clause
            )

    tailored_used = sum(1 for used in tailored_flags.values() if used)

    # Later sources win: the listing's own tool spellings over the model's
    # keywords, the profile's over both.
    name_spelling = {
        term.lower(): term
        for term in (*selection.keywords, *jd_inject_tools, *catalog.skill_anchor_display.values())
        if term != term.lower()
    }

    # The posting's own names, for the bold: its extracted tools, and the
    # model's keywords that appear in the posting and are the candidate's own
    # skill or shaped like a product name (a digit or symbol, or an inner
    # capital beside lower case: PyTorch). Capitalised alone is not a name:
    # "Computer science" came back as \textbf{Computer} (gem-bold-1119), an
    # all-caps discipline as \textbf{QA} (wa_live 004), and "continuous
    # improvement" bolded on a live ABB trial read as prose.
    anchors_lower = {a.lower() for a in catalog.skill_anchors}

    def _product_shaped(term: str) -> bool:
        return bool(re.search(r"[0-9.#+/]", term)
                    or (re.search(r"[a-z]", term) and re.search(r"[A-Z]", term[1:])))

    posting_names = tuple(dict.fromkeys(
        term for term in (*jd_inject_tools, *selection.keywords)
        if _is_boldworthy(term, catalog.skill_anchors)
        and (term in jd_inject_tools
             or (_whole_token_search(jd_text or "", term)
                 and (term.lower() in anchors_lower or _product_shaped(term))))
    ))
    bold_seen: dict[str, int] = {}

    def _render_entry(entry: TemplateEntry) -> str:
        lines: list[str] = []
        if entry.smallskip:
            lines.append("\\smallskip")
        lines.append(f"% [{', '.join(entry.categories)}]")
        lines.append(flexible_headers.get(entry.entry_id, entry.header))
        lines.append(entry.list_begin)
        for index in kept_indices[entry.entry_id]:
            text = resolved[(entry.entry_id, index)]
            # Bold is decided once, here, in every mode: what the posting names,
            # then tools beside those, from the bullet's plain words. The
            # template's and the writer's bolds name the PROFILE's tools
            # (Angular on a Thai-teacher posting, 2026-11-19), and the adding
            # and removing passes that used to run here each let a different
            # span through.
            text = decide_bullet_bolds(
                text, jd_text, selection.keywords, posting_names, config.max_bold_per_bullet
            )
            text = cap_term_bolds(text, bold_seen)
            text = restore_name_casing(text, name_spelling)
            if entry.item_style == "braced":
                lines.append(f"  {entry.item_command}{{{text}}}")
            else:
                lines.append(f"  {entry.item_command} {text}")
        lines.append(entry.list_end)
        return "\n".join(lines)

    section_chunks: list[str] = []
    for section_name in section_order:
        section_entries = [e for e in ordered_entries if e.section == section_name]
        if not section_entries:
            continue
        rendered_entries = "\n\n".join(_render_entry(entry) for entry in section_entries)
        section_command = catalog.section_headers.get(
            section_name, f"\\section*{{{section_name}}}"
        )
        prefix, suffix = catalog.section_chrome.get(section_name, ("", ""))
        chunk_parts = [section_command]
        if prefix:
            chunk_parts.append(prefix)
        chunk_parts.append("")
        chunk_parts.append(rendered_entries)
        if suffix:
            chunk_parts.append(suffix)
        section_chunks.append("\n".join(chunk_parts))

    tail = catalog.tail
    if catalog.tail:
        if config.strong_aggressive:
            augmented_tail = _augment_skills_with_owned_anchors(
                catalog.tail, catalog.skill_anchors, catalog.skill_anchor_display,
                jd_text, selection.keywords,
            )
            # The deterministic reorder runs FIRST in this mode too. Two
            # docstrings already state that it does -- apply_llm_skills_rewrite
            # says "the caller runs this over an already deterministically-
            # reordered tail", and its coursework branch says "the
            # deterministic reorder still runs on this line, so JD-relevant
            # courses lead; only the model's substitution is refused". Neither
            # was true here: `reorder_skills_for_keywords` had exactly one call
            # site, in the `else` arm below, so strong-aggressive never reached
            # the four-tier item ranking OR `course_item_bounds`.
            #
            # The visible cost was the coursework line, which the model is
            # forbidden to touch and nothing else was ordering: 89% of 28 builds
            # rendered the SAME eleven courses in the same order, led by
            # whichever course the template happens to list first, including on
            # an IT posting whose own keywords rank Operating Systems top. The
            # recruiter review called it "the same eleven-course dump in 5 of 6".
            #
            # Order-only: no absolute cap and generosity 100, which that
            # function documents as reproducing reorder-only behaviour exactly.
            # Trimming stays with the two passes below that already own it in
            # this mode -- `course_bounds` is applied on its own branch there,
            # independent of the item cap, so the coursework line still gets
            # sized to the listing.
            tail = reorder_skills_for_keywords(
                augmented_tail,
                selection.keywords,
                0,
                jd_text=jd_text,
                resume_text="\n\n".join(section_chunks),
                generosity=100,
                course_bounds=config.course_item_bounds,
            )
            tail = _rewrite_skills_for_jd(
                tail, jd_inject_tools, selection.keywords, catalog.skill_anchors,
                max_items=config.max_skill_items_per_line,
                generosity=config.skills_generosity,
                jd_text=jd_text,
            )
            if llm_rewritten_skills:
                tail = apply_llm_skills_rewrite(
                    tail,
                    llm_rewritten_skills,
                    catalog.skill_anchors,
                    catalog.skill_anchor_display,
                    max_items_per_line=config.max_skill_items_per_line,
                    jd_inject_tools=jd_inject_tools,
                    generosity=config.skills_generosity,
                    # Half the mode's own cap. Strong-aggressive requires every
                    # bolded keyword to also appear in Skills, so a section the
                    # model has pared to one item per line works against the
                    # rest of the mode.
                    min_items_per_line=max(4, config.max_skill_items_per_line // 2),
                    # Strong mode fabricates Skills from the listing, the same
                    # as its bullets; aggressive (RESUME_LLM_SKILLS) keeps owned
                    # skills plus the listing's tools. Courses stay real -- the
                    # label check inside this function refuses them regardless.
                    allow_unowned=bool(config.strong_aggressive),
                )
            all_rendered = "\n\n".join(section_chunks)
            tail = _reconcile_skills_and_bullets(
                tail,
                all_rendered,
                jd_inject_tools,
                catalog.skill_anchors,
                keywords=selection.keywords,
                # Same floor the LLM overlay uses; without it the prune here
                # undoes that refill on the very next pass.
                min_items_per_line=max(4, config.max_skill_items_per_line // 2),
                allow_unowned=True,
                own_skills=tuple(item.lower() for item in _collect_skills_items(catalog.tail)),
                home_lines={item.lower(): label.lower().rstrip(":")
                            for label, items in printed_skills(catalog.tail).items() for item in items},
            )
        else:
            # A profile that hasn't configured its own cap (the RenderConfig
            # defaults, 0 / 100) previously got reorder-only Skills: every
            # item always rendered, just reshuffled -- so an entirely
            # off-domain block (React/Flask/TensorFlow on a hardware
            # posting) never actually left the page. Falling back to a
            # modest default keep-fraction here (not inside
            # reorder_skills_for_keywords itself, which keeps its tested
            # "cap 0 == no-op" contract for direct callers) is what makes the
            # Skills section genuinely filtered by default in normal and
            # aggressive modes, not just reordered.
            effective_generosity = config.skills_generosity
            if config.max_skill_items_per_line <= 0 and config.skills_generosity >= 100:
                effective_generosity = _SKILLS_DEFAULT_FILTER_GENEROSITY
            # Coursework stays out of this pass, exactly like
            # apply_llm_skills_rewrite refuses model-proposed course items:
            # a course line only gets sized by _course_line_length's own
            # relevance-tier counting, never by the blanket per-line cap
            # above. When a profile hasn't configured course_item_bounds,
            # default to a bounds tuple here so the course line still routes
            # through that dedicated path instead of falling into the
            # generic cap now that the generic cap defaults to something
            # other than "keep everything".
            effective_course_bounds = config.course_item_bounds or (4, 10)
            # Owned skills the template's Skills lines never listed (e.g. a
            # hardware project's Altium/KiCad, present in baseinfo's SKILL
            # ANCHORS but not in any \textbf{...} line) get a chance to enter
            # the pool BEFORE the reorder/cap pass below, so they compete for
            # a slot on their own JD-relevance rather than being appended
            # afterward and bypassing that pass's cap.
            augmented_tail = _augment_skills_with_owned_anchors(
                catalog.tail, catalog.skill_anchors, catalog.skill_anchor_display,
                jd_text, selection.keywords,
            )
            tail = reorder_skills_for_keywords(
                augmented_tail,
                selection.keywords,
                config.max_skill_items_per_line,
                jd_text=jd_text,
                resume_text="\n\n".join(section_chunks),
                generosity=effective_generosity,
                course_bounds=effective_course_bounds,
                # Stable minimum, render-pipeline-only (see reorder_skills_
                # for_keywords docstring on min_items_per_line): a short or
                # generic JD must not collapse a Skills line to 0-1 items.
                min_items_per_line=4,
            )
            if jd_inject_tools:
                tail = _inject_jd_tools_into_skills(tail, jd_inject_tools, catalog.skill_anchors)
        # Last, after every path that can add an item: the three writers above
        # each dedupe against what they can see, and none of them can see the
        # others. The auditor's removals (skills_vetoed) go here too, so no
        # earlier pass can put one back.
        tail = _dedupe_skills_items(tail, skills_vetoed, config.max_skill_items_per_line)
    parts = [
        catalog.preamble,
        "",
        catalog.header_block,
        "",
        _arrange_sections(catalog, section_chunks, tail),
        "",
        "\\end{document}",
        "",
    ]
    document = "\n".join(parts)

    visible_ids = {entry.entry_id for entry in included}
    report = RenderReport(
        visible_entries=[entry.entry_id for entry in included],
        hidden_entries=[
            entry.entry_id for entry in catalog.entries if entry.entry_id not in visible_ids
        ],
        visible_bullet_count=total,
        tailored_bullets_used=tailored_used,
        canonical_fallbacks=fallbacks,
        excluded_entries=excluded_entries,
        ignored_exclusions=ignored_exclusions,
        domain_gated_entries=sorted(domain_gated_ids),
        fidelity_findings=lint_render_fidelity(
            catalog, document, included, flexible_headers=flexible_headers
        ),
        rewrite_scope=config.rewrite_scope,
        header_tech_applied=header_tech_applied,
        header_tech_rejected=header_tech_rejected,
        entry_depths={
            entry.entry_id: len(kept_indices[entry.entry_id]) for entry in included
        },
    )
    return document, report
