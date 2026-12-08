# Documentation

`README.md` at the repo root is the short overview. `REFERENCE.md` is the full
manual. Everything else here is reference material and the record of how the
code got this way.

| File | What it is |
| --- | --- |
| [REFERENCE.md](REFERENCE.md) | The full manual: installation per OS, every `.env` / `settings.toml` key, each subsystem's design, dedup, data layout and the operational runbook. |
| [USE_CASES.md](USE_CASES.md) | Inventory of every command, background loop, pipeline, data store and UI surface, with the test coverage each one has. Start here when you need to know whether something is exercised. |
| [ci-cd.md](ci-cd.md) | The GitHub Actions workflows: what runs on push and what runs on a tag. |
| [semantic-models.md](semantic-models.md) | The semantic engine: which models are loaded, the thresholds they are used at, and what each one decides. |
| [handoffs/](handoffs/) | Session handoffs. See below — only one of them is live. |

## Handoffs

These are written for whoever picks the work up next, so they age differently
from the rest of the docs. Read the live one; treat the others as history.

| File | Status |
| --- | --- |
| [handoffs/HANDOFF_NEXT.md](handoffs/HANDOFF_NEXT.md) | **Live.** ATS company-site discovery: the current plan and its open work. |
| [handoffs/ATS_HANDOFF.md](handoffs/ATS_HANDOFF.md) | **Live reference.** The deep ATS pipeline document: platform-by-platform endpoints, probe/scraper alignment, standing constraints. Its own "Prompt" section is superseded by `HANDOFF_NEXT.md`. |
| [handoffs/HANDOFF.md](handoffs/HANDOFF.md) | **Historical.** A finished audit of a 2026-08-30 session, kept for the reasoning behind those changes. |

Docs that live next to the code they describe stay there rather than moving
here: [`deploy/DOCKER.md`](../deploy/DOCKER.md) for the container,
[`src/resumes/resume-system.md`](../src/resumes/resume-system.md) for the resume
pipeline. Work that is staged but not applied is in
[`future_work/README.md`](future_work/README.md); competitor research is in
[`research/`](research/).
