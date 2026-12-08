"""Listing keywords for the deterministic fallback, when no model answered:
the terms that still drive skills order and tool emphasis.
"""

from __future__ import annotations

import re

from services.resumes.posting_classifier import (
    SKILL_TERM_MARGIN,
    extract_posting_terms,
    score_skill_terms,
)
from .jd_text import URL_IN_TEXT_PATTERN, _LISTING_CALENDAR_WORDS, _LISTING_STOPWORDS, _listing_lines, _scrub_listing_plumbing
from .jd_tools import _tagged_jd_tools


# Two- and three-letter all-caps acronyms, which the main token scan (minimum
# four characters) cannot see. Case-sensitive on purpose: "IT" is a listing
# term, "it" is not.
ACRONYM_TOKEN_PATTERN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2,3}(?![A-Za-z0-9])")


# How many of the count-ranked candidates the nomic skill scorer re-reads:
# one batched encode of short terms, well under a second.
_SKILL_TERM_CANDIDATES = 40


def extract_listing_keywords(
    job_text: str,
    skill_anchors: tuple[str, ...] = (),
    max_keywords: int = 10,
) -> list[str]:
    """Deterministic listing-keyword extraction — no LLM required.

    Used when every provider fails, so the canonical fallback render still
    gets listing-aware skills ordering and tool emphasis. Anchors the listing
    explicitly names come first (they drive emphasize_listing_tools and the
    skills reorder), then frequent content tokens weighted toward the title
    and tech-shaped words.
    """
    # The scraped description opens with a metadata header ("Source site: …",
    # "Company: Saatchi & Saatchi Canada", "Location: Toronto, Ontario"). Its
    # tokens are posting plumbing, but they scored like listing vocabulary and
    # reached the model's rule-15 checklist as terms to work into bullets —
    # observed output offered "Johns", "Saatchi", "Tesla" and "Toronto".
    body_lines: list[str] = []
    suppressed: set[str] = set()
    title_lower = ""
    for line, header in _listing_lines(job_text):
        if not line.strip():
            continue
        if header:
            field, value = header.group(1).lower(), header.group(2)
            if field == "title":
                title_lower = value.lower()
                body_lines.append(value)
            elif field == "description":
                # The body often rides on the same line as its label; dropping
                # the line whole would discard the entire posting.
                if value.strip():
                    clean_val = re.sub(r"<[^>]+>", " ", value)
                    body_lines.append(URL_IN_TEXT_PATTERN.sub(" ", clean_val))
            elif field in {"company", "location"}:
                suppressed.update(re.findall(r"[A-Za-z][A-Za-z0-9.+#-]*", value.lower()))
            continue
        # Strip HTML tags and URLs: excise markup and link plumbing, keep the prose.
        clean_line = re.sub(r"<[^>]+>", " ", line)
        body_lines.append(URL_IN_TEXT_PATTERN.sub(" ", clean_line))
    if not title_lower and body_lines:
        title_lower = body_lines[0].lower()
    # The term tagger below takes the listing as scraped: its gates read the
    # Company/Location header, and its memo is keyed on the text the JD tool
    # pick already tagged.
    listing_text = job_text
    job_text = "\n".join(body_lines)

    keywords: list[str] = []
    anchor_hits: list[tuple[int, str]] = []
    for anchor in skill_anchors:
        hits = len(
            re.findall(
                rf"(?<![a-zA-Z0-9.+#]){re.escape(anchor)}(?![a-zA-Z0-9+#])(?!\.[a-zA-Z0-9])",
                job_text,
                re.IGNORECASE,
            )
        )
        if hits:
            anchor_hits.append((hits, anchor))
    anchor_hits.sort(key=lambda pair: -pair[0])
    keywords.extend(anchor for _, anchor in anchor_hits)

    scores: dict[str, tuple[int, str]] = {}
    # Short all-caps acronyms are the densest listing vocabulary there is —
    # SEM, ETL, CAD, PLC, ERP, CRM, SQL — and the token scan below never sees
    # them: its minimum length is four characters. Score them explicitly.
    for token in ACRONYM_TOKEN_PATTERN.findall(job_text):
        low = token.lower()
        if low in _LISTING_STOPWORDS or low in suppressed:
            continue
        score = scores.get(low, (0, token))[0] + 3
        if low in title_lower:
            score += 2
        scores[low] = (score, token)
    # Accented letters stay inside a token — bilingual Canadian postings
    # otherwise shed fragments like "veloppement" (from "développement") into
    # the keyword list shown to the model.
    for token in re.findall(
        r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9.+#/-]{3,}", job_text
    ):
        low = token.lower().strip("-/.")
        if not low or low in _LISTING_STOPWORDS or low in suppressed:
            continue
        if low in _LISTING_CALENDAR_WORDS:
            continue
        # URL paths, domains, and job-key hex ids are posting plumbing, not
        # listing language ("ca.indeed.com/viewjob", "af3732d8e7f6a952").
        # Slash compounds ("React/TypeScript") are redundant with their parts,
        # which the anchor pass already surfaces individually.
        if (
            "/" in low
            or re.search(r"\.(?:com|ca|org|net|io|dev|ai)$", low)
            or re.fullmatch(r"[0-9a-f]{10,}", low)
        ):
            continue
        # The all-caps bonus is for acronyms ("SEM", "SQL", "ETL"), not for a
        # posting shouting its instructions: "PLEASE", "CAREFULLY", "EMAIL"
        # and "INFORMATION" were outscoring the listing's real vocabulary.
        acronym_shaped = token.isupper() and len(token) <= 4
        tech_shaped = (
            bool(re.search(r"[0-9.+#/]", token))
            or acronym_shaped
            or (token[:1].isupper() and not token.istitle() and not token.isupper())
        )
        display = token.strip("-/.")  # sentence-ending punctuation is not part of the term
        score = scores.get(low, (0, display))[0] + 1
        if low in title_lower:
            score += 2
        if tech_shaped:
            score += 2
        scores[low] = (score, scores.get(low, (0, display))[1])

    # Model evidence on top of the counts. The nomic skill anchors re-score
    # the strongest candidates the counts already found: a margin past
    # SKILL_TERM_MARGIN adds +2 -- a tie-breaker, sized to its held-out 0.77
    # AUC, not a verdict. Spans a term model tags add +5.
    try:
        candidates = [
            original
            for _, (_, original) in sorted(scores.items(), key=lambda kv: -kv[1][0])[:_SKILL_TERM_CANDIDATES]
        ]
        margins = score_skill_terms(candidates) if candidates else None
        for term, margin in (margins or {}).items():
            if margin >= SKILL_TERM_MARGIN:
                low = term.lower().strip("-/.")
                cur_score, original = scores[low]
                scores[low] = (cur_score + 2, original)
        # The trained term tagger when it is deployed, through the same gates
        # the Skills line uses; the legacy MiniLM head otherwise ([] unless
        # SEMANTIC_LEGACY_MINILM=1).
        from services.resumes import posting_terms

        tagged = posting_terms.posting_terms(_scrub_listing_plumbing(listing_text))
        model_terms = (
            _tagged_jd_tools(listing_text, tagged, ()) if tagged is not None else extract_posting_terms(job_text)
        )
        for term in model_terms:
            low = term.lower().strip("-/.")
            if low and low not in _LISTING_STOPWORDS and low not in suppressed:
                cur_score = scores.get(low, (0, term))[0]
                scores[low] = (cur_score + 5, scores.get(low, (0, term))[1])
    except Exception:
        pass

    taken = {k.lower() for k in keywords}
    for low, (score, original) in sorted(scores.items(), key=lambda kv: -kv[1][0]):
        if len(keywords) >= max_keywords:
            break
        if score < 3 or low in taken:
            continue
        taken.add(low)
        keywords.append(original)
    return keywords[:max_keywords]
