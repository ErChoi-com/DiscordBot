<div align="center">

# DiscordBot

**Job hunting from a Discord server.** Watches job boards and company ATS pages,
posts new listings to your channels, and builds a tailored LaTeX resume for any
posting in one reply.

[![CI](https://github.com/ErChoi-com/DiscordBot/actions/workflows/ci.yml/badge.svg)](https://github.com/ErChoi-com/DiscordBot/actions/workflows/ci.yml)
![Python 3.14](https://img.shields.io/badge/python-3.14-blue)
![discord.py](https://img.shields.io/badge/discord.py-2.x-5865F2)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

</div>

## Features

| | |
| --- | --- |
| **Job watchers** | Per-channel keywords, location, radius, age limit, role filters and exclusions. The same job found on several boards is posted once. |
| **27 ATS platforms** | Greenhouse, Lever, Ashby, Workday, iCIMS, BambooHR, SmartRecruiters, Workable, Oracle Cloud, Personio, UKG, ADP, Eightfold, Amazon, Taleo, Avature and 11 more, scraped directly. |
| **Job boards** | Indeed, LinkedIn, Glassdoor, ZipRecruiter and Google Jobs through JobSpy and custom scrapers. |
| **Semantic filter** | Optional `nomic-embed-text-v1.5` scoring of each posting against the channel's search. |
| **Resume builder** | Reply to a job post and the bot tailors your resume to it, compiles the PDF and uploads it. Cover letters too. |
| **Best matches** | Ranks the day's or week's archived jobs against your profile with an LLM. |
| **Reddit mirror** | Mirrors subreddits into a channel, galleries included. |
| **Self-healing** | Watchdog, circuit breakers, proxy rotation, graceful shutdown, LLM fallback (Gemini → OpenRouter → Groq). |

## Requirements

- **Python 3.14**
- **Chrome or Chromium** installed on the system. Don't run `playwright install`, because the bot only launches the system browser.
- **A Discord application** with the **Message Content Intent** enabled. The bot needs View Channel, Send Messages, Read Message History, Embed Links and Attach Files.
- **A TeX distribution** with `pdflatex` (only for the resume commands)
- **An LLM API key** from Gemini, OpenRouter or Groq (only for the resume and ranking commands)

## Setup

```bash
git clone https://github.com/ErChoi-com/DiscordBot.git && cd DiscordBot
pip install -r requirements.txt

python scripts/sync_ats_companies.py      # ATS company lists (not in git)
python scripts/sync_geonames.py           # builds data/geo.db for city/region matching

echo "discordtoken=YOUR_TOKEN" > .env
python run.py                     # --forcerun replaces a running instance
```

Optional extras:

```bash
pip install -r requirements-semantic.txt   # semantic filter (installs torch, about 2 GB)
python scripts/setup_reddit_browser.py             # one-time Reddit login; run it while the bot is stopped
```

### Deploying

| Target | How |
| --- | --- |
| Any OS | `python run.py` |
| Docker | `docker compose up -d --build`. See [deploy/DOCKER.md](deploy/DOCKER.md) |
| Linux (systemd) | [deploy/discordbot.service](deploy/discordbot.service): daily restart, logs in journald |
| Windows (Task Scheduler) | `wscript.exe //B //Nologo run_hidden.vbs scheduler`. Don't point the task at `cmd.exe`, or it opens a console window every minute. |

Thread pools and timeouts scale to the host's CPU and memory automatically, and the scaling respects container limits. You can override it with `BOT_WORKER_SCALE` or `BOT_MAX_WORKERS`.

## Configuration

| Where | What goes there |
| --- | --- |
| `.env` | Secrets and machine-specific paths. Environment variables take precedence over it. |
| `settings.toml` | Optional behaviour defaults: semantic model and threshold, dedup window, timeouts, starting settings for new channels |
| Discord panels | Per-channel settings, edited through `.job` / `.reddit` / `.cfg` and saved to `.bot_state.json` |

Common `.env` keys:

| Key | Purpose |
| --- | --- |
| `discordtoken` | Bot token (**required**) |
| `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY` | LLM providers, tried in that order. Leave out any you don't use. |
| `MAIN_USER_ID`, `MAIN_USER_PROFILE` | Owner's Discord ID and resume profile folder |
| `JOBSPY_PROXIES`, `REDDIT_PROXIES` | Proxy pools (comma separated), rotated per request |
| `CHROME_EXECUTABLE` | Browser path, if it isn't found automatically |

Every key, with its default, is in the [reference manual](docs/REFERENCE.md#configuration).

## Commands

Commands use the `.` prefix, and most also work as `/` slash commands. Run `.cmd` in Discord for the live list.

| Jobs | |
| --- | --- |
| `.job` | Job watcher settings for this channel |
| `.jobtest` | Run the pipeline once and show counts for each stage |
| `.best [day\|week] [count]` | Top archived jobs for your profile. Add `--fast` to skip fetching descriptions. |
| `.st` | Watcher status |

| Resumes *(reply to a job post)* | |
| --- | --- |
| `.resumebuild` | Tailored resume PDF. `--aggressive` rewrites more. |
| `.resumecoverbuild` | Cover letter built from what the resume left out |
| `.resumecheck` | Compile your template as-is, no LLM |

| Other | |
| --- | --- |
| `.reddit` / `.rclear` | Reddit watcher settings / clear seen posts |
| `.scrape <url> [\| selector]` | One-off page scrape |
| `.cfg` | Scrape settings |
| `.health [all]` | Scrape health, errors and uptime |
| `.more` | Next page of long output |
| `.quota` | *(owner)* Set each member's share of the AI commands |
| `.reset` | *(owner)* Restart the bot |

## How it works

```
Discord ─► CommandRouter ─► PriorityWorkScheduler ─┬─ WatcherManager  job / Reddit / ATS loops + watchdog
                                                   ├─ services/       scraping, browser, health, archive
                                                   └─ resumes/        LLM picks and rewrites, Python renders
```

- **One scheduler for all work.** Commands a user is waiting on run before background scraping. Background tasks run shortest-first, based on how long they actually take.
- **Scrapers are isolated.** JobSpy runs in a subprocess with a time limit, so a hung scraper can't stall the bot.
- **ATS scraping is shared.** One loop serves every channel. It uses conditional requests (ETag), caches companies whose boards no longer exist, and has per-platform rate limits.
- **The LLM proposes, Python renders.** The model returns JSON: which entries to keep, their order and the reworded bullets. Python checks every bullet against your real experience and writes the LaTeX itself, so output always compiles and never includes invented experience.
- **Everything is archived.** Posted jobs are logged to `data/jba/jobs/`, with a weekly SQLite database and monthly zip files. `.best` ranks jobs from this archive.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Commands do nothing | Enable the Message Content Intent |
| Channel stopped posting | Run `.jobtest` to see which stage drops everything, then `.health` |
| Everything gets filtered out | Lower the channel's semantic threshold in `.job` |
| ATS finds zero jobs | Run `python scripts/sync_ats_companies.py` |
| "Another runtime owner is active" | Run `python run.py --forcerun` |
| Resume won't compile | Run `.resumecheck`, then read `.resume_cache/compile_logs/<profile>.log` |
| Reddit returns nothing | Run `python scripts/verify_reddit.py` |

More entries are in the [runbook](docs/REFERENCE.md#operational-runbook).

## Project layout

```
src/
  app.py              startup, single-instance lock, graceful shutdown
  commands/           command routing, aliases, permissions
  watchers/           background loops and watchdog
  services/           job, ATS, browser, Reddit, scheduler, health, archive
  services/resumes/   resume and cover-letter pipeline
data/                 ATS company lists, dead slugs, geo DB, job archive
deploy/               Docker and systemd
scripts/              harvest, validation and maintenance tools
tests/                pytest suite
autofill_extension/   companion Chrome extension that fills job applications
```

## Development

```bash
pytest -q
```

CI runs the tests on Python 3.14 for every push and pull request. Pushing a `v*` tag publishes a release ([docs/ci-cd.md](docs/ci-cd.md)).

| Doc | Covers |
| --- | --- |
| [REFERENCE.md](docs/REFERENCE.md) | Full manual: every config key, subsystem internals, data layout |
| [USE_CASES.md](docs/USE_CASES.md) | Every command and pipeline, and the tests that cover it |
| [semantic-models.md](docs/semantic-models.md) | Embedding models and thresholds |
| [resume-system.md](src/resumes/resume-system.md) | Resume pipeline details |

## License

[MIT](LICENSE)
