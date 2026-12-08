# ATS keyword gate redesign (draft for debate, 2026-11-09)

## Problem
ATS postings come from the fleet archive (`job_service.archived_ats_rows`, ~55-78k rows over 2 days) and,
unlike LinkedIn/Indeed (whose own search is loose), must pass a literal title gate
`ats_service._matches_keywords(title, keywords)` before any other filter sees them.

Measured on the 2,086-pair labelled benchmark (`scripts/benchmark_semantic_watcher.py`, weighted):
| gate | P | R | F |
|---|---|---|---|
| HEAD OR gate (any token, whole word) | 0.52 | 0.81 | 0.63 |
| Gemini's AND gate (any prefix term AND last term) | 0.97 | 0.14 | 0.25 |
| benchmark "qualified" gate (level words + broad nouns count only when nothing else given) | 0.90 | 0.79 | 0.84 |

Live, last 2 days, rows reaching the gate after loc+age+role: compeng 34, mech-aero 65. The AND gate
passes 0 of them; the OR gate passes all (Pharmacy Student, Field Marketing Coordinator Intern...),
because "intern" alone is a token. Real hits with none of the channel's field words in the title:
"FPGA Design Verification Intern", "FY27 Intern - Firmware Engineering Internship".

## What is smart and stays
- Whole-word matching (no substrings: "intern" must not find "Internal", "International").
- Quoted phrases are one term.
- Intern/internship/co-op/coop treated as one family.
- Gemini's intuition that a level word alone ("intern") is not a field match. It is right, but the fix
  belongs in level enforcement, not in AND-ing the title.
- Role filter (`matches_role_filters` -> `job_level`) as the level authority, with its STAFF/SENIOR guard.
- Seen links dropped before the model; ATS rows held to their own threshold.

## Proposed design
1. **Field gate (title).** Split keyword terms into level words (`_LEVEL_WORDS`), broad nouns
   (engineer, analyst, manager...) and field terms. A title passes when it contains any field term;
   with no field terms, any broad noun; with only level words, any level word. Phrases match by stem
   ("electrical engineering" finds "Electrical Engineer"; only a stemmed word gets endings back).
   Same function at the `_scrape_*` call sites (which only receive keywords).
2. **Level from keywords where the channel set none.** Keywords with level words but no `role_filters`
   (e.g. "physics intern") imply a role filter (intern/co-op -> internship, junior, senior, new grad -> entry)
   in `channel_prefilter`. This is where "intern is required" is enforced, for boards too.
3. **Semantic rescue for gate misses.** `archived_ats_rows` also returns gate-failing rows that pass
   loc+age (+ role, cheap) marked `_keyword_miss`; `channel_semantic_filter` holds them to a higher bar
   (ATS threshold + margin). Bounded: only rows after role filter and seen-link drop, with a cap.
4. **Revert Gemini's boilerplate strip** in `normalize_description_text` (no AUC gain, ~96 ms/description,
   rewrites stored descriptions). Done 2026-11-10: live it stalled every watcher for 40-110 min.

## Acceptance
- New `pipeline` benchmark: role filter applied, bars leave-one-query-out, gate x semantic x rescue.
  Win = higher macro F than "OR gate AND semantic" and than "qualified gate AND semantic", without
  recall below the OR gate's.
- Unit tests for `_matches_keywords` cases and the implied role filter; `npm test`, selftest, quality ratchet.
