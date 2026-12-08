"""Rewrites that change what a strong bullet claims go back to the bullet.
The cases are Gemini's rewrites of the owner's own bullets in trial ern3-1119
(2026-11-19), each one a defect a reviewer reading the page would catch."""
from __future__ import annotations

from services.resumes.structured.bullet_text import validate_tailored_bullet
from services.resumes.structured.consistency import (
    diversify_opening_verbs,
    enforce_cross_bullet_consistency,
)

MALLOC = (r"Cut 99th-percentile malloc latency 6.8x and free latency 27x versus glibc in unmodified "
          r"\textbf{Linux} programs loaded through LD\_PRELOAD, raising throughput from 2.6M to 6.2M "
          r"messages per second.")
RECLAIM = ("Returned cross-thread frees through a lock-free compare-and-swap in batches of 8, "
           "keeping a 1.2 microsecond reclaim stall out of the 99th percentile.")
KERNEL = (r"Wrote a bare-metal x86-64 kernel in \textbf{Rust} to host it, and showed in \textbf{QEMU} "
          r"that a 1 kHz timer interrupt raises 99.99th-percentile allocation latency from 0.6 to 2.2 "
          r"microseconds.")


def _reason(rewrite: str, canonical: str) -> str | None:
    return validate_tailored_bullet(rewrite, canonical)[1]


def test_a_cut_latency_is_not_said_to_rise() -> None:
    bad = ("Accelerated 99th-percentile malloc latency 6.8x versus glibc in Linux environments, "
           "raising throughput to 6.2M messages per second.")
    assert _reason(bad, MALLOC) == "a lower-is-better figure is said to rise"
    # The canonical that itself says latency rises licenses saying so.
    assert _reason("Showed in QEMU that a 1 kHz timer interrupt raises allocation latency "
                   "from 0.6 to 2.2 microseconds.", KERNEL) is None


def test_a_ratio_keeps_what_it_is_measured_against() -> None:
    bare = "Cut 99th-percentile malloc latency 6.8x and free latency 27x in Linux programs."
    assert _reason(bare, MALLOC) == "figure 6.8x lost its baseline"
    kept = "Cut malloc latency 6.8x and free latency 27x versus glibc via LD\\_PRELOAD."
    assert _reason(kept, MALLOC) is None


def test_a_figure_does_not_gain_a_bound_it_never_had() -> None:
    bad = "Optimized reclamation through compare-and-swap batching, keeping stalls under 1.2 microseconds."
    assert _reason(bad, RECLAIM) == "figure 1.2 gained a bound"
    archive = "Archived 369,000+ unique job postings in one week."
    assert _reason("Archived over 369,000 unique job postings in one week.", archive) is None
    boards = "Polled about 95,000 company career boards."
    assert _reason("Polled over 95,000 company career boards.", boards) == "figure 95,000 gained a bound"


def test_a_phrasal_synonym_never_lands_before_a_pronoun() -> None:
    keys = [("bot", 0), ("bot", 1), ("bot", 2), ("bot", 3)]
    resolved = {
        keys[0]: "Deployed Tableau dashboards company-wide.",
        keys[1]: "Shipped React features.",
        keys[2]: "Released a CLI.",
        keys[3]: "Deployed it as an always-on Discord service.",
    }
    diversify_opening_verbs(keys, resolved)
    assert resolved[keys[3]] == "Launched it as an always-on Discord service."


def test_a_maintained_bullet_is_not_turned_into_documentation() -> None:
    keys = [("a", 0), ("a", 1)]
    resolved = {keys[0]: "Maintained SQL queries.", keys[1]: "Maintained the CI runners."}
    diversify_opening_verbs(keys, resolved)
    assert resolved[keys[1]] == "Maintained the CI runners."


def test_a_present_tense_rewrite_of_an_ended_role_reads_past() -> None:
    fixes = {
        "Ship production features in React and TypeScript.": "Shipped production features in React and TypeScript.",
        "Expand automated test coverage across Azure DevOps pipelines.":
            "Expanded automated test coverage across Azure DevOps pipelines.",
        "Deployed features in Docker containers and maintain technical documentation.":
            "Deployed features in Docker containers and maintained technical documentation.",
        # "and" before a noun stays a noun.
        "Built build and release pipelines with unit and test coverage.":
            "Built build and release pipelines with unit and test coverage.",
    }
    for rewrite, expected in fixes.items():
        assert validate_tailored_bullet(rewrite, "Shipped features.")[0] == expected


def test_a_short_summary_of_a_sibling_reverts_and_the_full_bullet_stays() -> None:
    from services.resumes.structured.consistency import drop_swapped_canonical_duplicates

    keys = [("alloc", 2), ("alloc", 3)]
    canonicals = {keys[0]: RECLAIM, keys[1]: KERNEL}
    resolved = {keys[0]: ("Developed a bare-metal Rust kernel on x86-64 to demonstrate "
                          "low-latency performance in QEMU."), keys[1]: KERNEL}
    tailored = {keys[0]: True, keys[1]: False}
    kept = {"alloc": [0, 1, 2, 3]}
    drop_swapped_canonical_duplicates(keys, canonicals, resolved, tailored, kept)
    assert resolved == {keys[0]: RECLAIM, keys[1]: KERNEL} and kept["alloc"] == [0, 1, 2, 3]


def test_a_rewrite_that_restates_a_sibling_s_phrase_reverts() -> None:
    keys = [("bot", 0), ("bot", 1)]
    canonicals = {
        keys[0]: ("Isolated failing sources behind per-platform circuit breakers, with a priority "
                  "scheduler so interactive asyncio commands preempt background scraping."),
        keys[1]: ("Designed an LLM pipeline that returns structured JSON for Python to render "
                  "deterministically into LaTeX."),
    }
    resolved = dict(canonicals)
    resolved[keys[1]] = ("Managed asyncio workers to preempt background scraping while maintaining "
                         "high uptime for automation tasks.")
    tailored = {keys[0]: False, keys[1]: True}
    reasons = enforce_cross_bullet_consistency(keys, canonicals, resolved, tailored)
    assert resolved[keys[1]] == canonicals[keys[1]]
    assert "preempt background scraping" in reasons[0]


def test_the_article_matches_the_word_after_it() -> None:
    from services.resumes.structured.bullet_text import _fix_articles

    cases = {
        "Engineered modules within an Scrum team.": "Engineered modules within a Scrum team.",
        "Released a service backed by a MCP server.": "Released a service backed by an MCP server.",
        "Wrote a x86-64 kernel behind a REST API.": "Wrote an x86-64 kernel behind a REST API.",
        "Built an unique tool for a user on an Ubuntu host.": "Built a unique tool for a user on an Ubuntu host.",
        "Saved an hour per run with a SQL view.": "Saved an hour per run with a SQL view.",
        "A ERP module for an UI.": "An ERP module for a UI.",
    }
    for text, expected in cases.items():
        assert _fix_articles(text) == expected
    bold = chr(92) + "textbf{"
    assert _fix_articles("within an " + bold + "Scrum} team") == "within a " + bold + "Scrum} team"


def test_a_rewrite_that_carries_another_entrys_figure_reverts() -> None:
    from services.resumes.structured.consistency import revert_borrowed_figures

    keys = [("kafka", 0), ("alloc", 1)]
    canonicals = {keys[0]: "Built a low-latency pipeline streaming Kafka market data into FastAPI services.",
                  keys[1]: MALLOC}
    resolved = dict(canonicals)
    resolved[keys[0]] = ("Developed a low-latency pipeline streaming Kafka market data into FastAPI services, "
                         "increasing throughput to 6.2M messages per second.")
    tailored = {keys[0]: True, keys[1]: False}
    entry_texts = {"kafka": canonicals[keys[0]], "alloc": MALLOC}
    reasons = revert_borrowed_figures(keys, canonicals, resolved, tailored, entry_texts)
    assert resolved[keys[0]] == canonicals[keys[0]] and reasons == ["kafka[0]: carried figure 6.2m from alloc"]
    # An invented figure no other entry has is left to the figure policy.
    resolved[keys[0]] = canonicals[keys[0]].rstrip(".") + ", processing 2,500 messages per second."
    tailored[keys[0]] = True
    assert revert_borrowed_figures(keys, canonicals, resolved, tailored, entry_texts) == []
