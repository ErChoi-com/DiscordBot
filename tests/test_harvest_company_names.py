"""The harvest workflow's name reader, and the bot taking in what it publishes.

The reader goes through every company in turn; a name it reads is added, or
replaces the one stored; a failed read or a page naming nobody leaves what was
stored. The bodies are real page shapes run through the real resolvers, and
fetch_text is tested against a real local HTTP server.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import harvest_company_names as H  # noqa: E402

from services.company_names import CompanyNameCleaner, CompanyNames  # noqa: E402
from services.company_names.resolvers import SLUG_RESOLVERS, same_board  # noqa: E402

TODAY = "2026-10-15"


def _bamboo(name: str) -> str:
    return json.dumps({"result": {"name": name, "careersUrl": "x"}})


class Pages:
    """A fetcher over a dict of url -> body (None: the read failed). Records order."""

    def __init__(self, pages: dict[str, str | None]) -> None:
        self.pages = pages
        self.asked: list[str] = []

    def __call__(self, url: str) -> str | None:
        self.asked.append(url)
        return self.pages.get(url)


def _url(platform: str, slug: str) -> str:
    return SLUG_RESOLVERS[platform].url_for(slug, "")


def _run(slugs, names, pages, platform="bamboohr", **kw):
    return H.name_companies(slugs, names, SLUG_RESOLVERS[platform], pages, today=TODAY, **kw)


# ── the reader ───────────────────────────────────────────────────────────────

def test_every_company_is_read_in_turn_and_named():
    pages = Pages({_url("bamboohr", "acme"): _bamboo("Acme  Inc."),
                   _url("bamboohr", "zeta"): _bamboo("Zeta Labs")})
    names: H.Names = {}
    tally = _run(["acme", "zeta"], names, pages)

    assert names == {"acme": {"raw": "Acme Inc.", "checked": TODAY},
                     "zeta": {"raw": "Zeta Labs", "checked": TODAY}}
    assert tally == {"added": 2}
    assert pages.asked == [_url("bamboohr", "acme"), _url("bamboohr", "zeta")]


def test_a_company_already_named_is_read_again_and_updated():
    names = {"acme": {"raw": "Acme Old", "checked": "2026-10-08"},
             "zeta": {"raw": "Zeta Labs", "checked": "2026-10-08"}}
    pages = Pages({_url("bamboohr", "acme"): _bamboo("Acme New"),
                   _url("bamboohr", "zeta"): _bamboo("Zeta Labs")})
    tally = _run(["acme", "zeta"], names, pages)

    assert names["acme"] == {"raw": "Acme New", "checked": TODAY}
    # Unchanged, but read: its date moves, so it is not first in line next run.
    assert names["zeta"] == {"raw": "Zeta Labs", "checked": TODAY}
    assert tally == {"updated": 1, "same": 1}


def test_a_failed_read_or_a_nameless_page_keeps_what_was_stored():
    names = {"down": {"raw": "Down Co", "checked": "2026-10-08"},
             "blank": {"raw": "Blank Co", "checked": "2026-10-08"}}
    pages = Pages({_url("bamboohr", "down"): None,
                   _url("bamboohr", "blank"): _bamboo("  ")})
    tally = _run(["down", "blank", "never"], names, pages)

    assert names == {"down": {"raw": "Down Co", "checked": "2026-10-08"},
                     "blank": {"raw": "Blank Co", "checked": "2026-10-08"}}
    assert tally == {"failed": 2, "unnamed": 1}


def test_a_slug_pruned_from_the_list_takes_its_name_with_it():
    names = {"gone": {"raw": "Gone Co", "checked": "2026-10-08"}}
    _run(["acme"], names, Pages({_url("bamboohr", "acme"): _bamboo("Acme")}))
    assert set(names) == {"acme"}


def test_a_run_cut_short_carries_on_where_the_last_one_stopped():
    slugs = [f"co{i}" for i in range(6)]
    pages = Pages({_url("bamboohr", s): _bamboo(f"Company {s}") for s in slugs})
    names: H.Names = {}
    ticks = iter(range(100))
    tally = _run(slugs, names, pages, deadline=3, clock=lambda: next(ticks))
    assert tally == {"added": 3, "unread": 3}
    assert sorted(names) == ["co0", "co1", "co2"]

    # Next week: the three never read go first, then the oldest read.
    pages.asked.clear()
    tally = H.name_companies(slugs, names, SLUG_RESOLVERS["bamboohr"], pages,
                             today="2026-10-22", limit=4)
    assert pages.asked == [_url("bamboohr", s) for s in ("co3", "co4", "co5", "co0")]
    assert tally == {"added": 3, "same": 1}


def test_progress_is_saved_as_it_goes():
    slugs = [f"co{i:04d}" for i in range(H.SAVE_EVERY + 10)]
    pages = Pages({_url("bamboohr", s): _bamboo(f"Company {s}") for s in slugs})
    saved: list[int] = []
    _run(slugs, {}, pages, save=lambda n: saved.append(len(n)))
    # A job killed past its timeout still leaves what it read up to there.
    assert saved == [H.SAVE_EVERY]


@pytest.mark.parametrize("platform", sorted(SLUG_RESOLVERS))
def test_every_slug_platform_builds_its_url_from_the_slug_alone(platform):
    url = SLUG_RESOLVERS[platform].url_for("acme-co", "")
    assert url.startswith("https://") and "acme-co" in url


@pytest.mark.parametrize("platform,body,raw", [
    ("greenhouse", json.dumps({"name": "Acme Robotics", "content": "<p>x</p>"}), "Acme Robotics"),
    ("jazzhr", "<html><head><title>Acme Inc - Career Page</title></head></html>",
     "Acme Inc - Career Page"),
    ("jobvite", "<title>Acme &amp; Sons Careers</title>", "Acme & Sons Careers"),
    ("applicantpro", "<title>Job Listings - Acme Jobs</title>", "Job Listings - Acme Jobs"),
    ("oracle", '<meta property="og:site_name" content="Definity">', "Definity"),
    ("rippling", '<script>{"companyName":"Acme \\u0026 Co"}</script>', "Acme & Co"),
])
def test_each_source_reads_the_raw_name(platform, body, raw):
    names: H.Names = {}
    _run(["acme"], names, Pages({_url(platform, "acme"): body}), platform=platform)
    assert names["acme"]["raw"] == raw


# ── the file and the command line ────────────────────────────────────────────

def test_main_reads_the_list_and_writes_the_names_back(tmp_path, monkeypatch, capsys):
    (tmp_path / "bamboohr.json").write_text(json.dumps(["acme", "zeta"]), encoding="utf-8")
    H.save_names(H.names_path(tmp_path, "bamboohr"),
                 {"zeta": {"raw": "Zeta Old", "checked": "2026-10-01"}})
    pages = Pages({_url("bamboohr", "acme"): _bamboo("Acme"),
                   _url("bamboohr", "zeta"): _bamboo("Zeta New")})
    monkeypatch.setattr(H, "fetch_text", pages)

    assert H.main(["--platform", "bamboohr", "--dir", str(tmp_path)]) == 0
    stored = H.load_names(H.names_path(tmp_path, "bamboohr"))
    assert {s: e["raw"] for s, e in stored.items()} == {"acme": "Acme", "zeta": "Zeta New"}
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["added"] == 1 and summary["updated"] == 1 and summary["named"] == 2
    assert not list(tmp_path.glob("*.tmp"))


def test_main_without_a_slug_list_fails_and_writes_nothing(tmp_path):
    assert H.main(["--platform", "lever", "--dir", str(tmp_path)]) == 1
    assert not H.names_path(tmp_path, "lever").exists()


def test_the_command_line_offers_exactly_the_slug_platforms():
    with pytest.raises(SystemExit):
        H.main(["--platform", "icims"])


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path == "/ok":
            body = "<title>Acme</title>".encode()
            self.send_response(200)
        elif self.path in ("/board", "/support"):
            # A dead board's redirect, and the vendor page it lands on.
            if self.path == "/board":
                self.send_response(302)
                self.send_header("Location", "/support")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = b"<title>Job Seeker FAQs and Support | Jobvite</title>"
            self.send_response(200)
        elif self.path == "/big":
            body = b"x" * (H.MAX_BYTES + 1000)
            self.send_response(200)
        else:
            body = b"gone"
            self.send_response(404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_fetch_text_reads_a_page_and_refuses_what_is_not_200(server):
    assert H.fetch_text(f"{server}/ok") == "<title>Acme</title>"
    assert H.fetch_text(f"{server}/missing") is None
    assert len(H.fetch_text(f"{server}/big")) == H.MAX_BYTES
    assert H.fetch_text("http://127.0.0.1:9/closed") is None


def test_a_board_that_redirects_away_from_itself_is_not_read(server):
    assert H.fetch_text(f"{server}/board") is None


@pytest.mark.parametrize("requested,final,same", [
    # Measured 2026-10-15: dead boards.
    ("https://jobs.jobvite.com/nexcess",
     "https://www.jobvite.com/support/job-seeker-support/?invalid=1", False),
    ("https://x.bamboohr.com/careers/company-info", "https://www.bamboohr.com/", False),
    ("https://x.applytojob.com/apply", "https://www.jazzhr.com/job-seekers", False),
    ("https://1jhomes.applicantpro.com/jobs/",
     "https://1jhomes.applicantpro.com/notset.php?1jhomes&root=4&disabled=1", False),
    # Live boards.
    ("https://jobs.jobvite.com/synqor-careers", "https://jobs.jobvite.com/synqor-careers", True),
    ("https://airborneo-iacatj.fa.ocs.oraclecloud.com/hcmUI/CandidateExperience/en/sites/CX_1",
     "https://airborneo-iacatj.fa.ocs.oraclecloud.com/hcmUI/CandidateExperience/en/sites/CX_1001",
     True),
    # A live board embedded in the employer's own careers site.
    ("https://jobs.jobvite.com/allisonlaneanimalhospital",
     "https://unitedveterinarycare.com/career-opportunities/?jobviteiframe=jobs&nl=1", True),
])
def test_same_board_tells_a_live_redirect_from_a_dead_one(requested, final, same):
    assert same_board(requested, final) is same


# ── the bot takes the published names in ────────────────────────────────────

def _publish(directory: Path, platform: str, raws: dict[str, str]) -> None:
    path = H.names_path(directory, platform)
    H.save_names(path, {s: {"raw": r, "checked": TODAY} for s, r in raws.items()})
    # A distinct mtime per write, as a sync a day later would give.
    stamp = time.time() + len(list(directory.glob("*"))) + _publish.n
    _publish.n += 10
    os.utime(path, (stamp, stamp))


_publish.n = 0


def test_the_bot_names_companies_from_the_published_raws(tmp_path):
    published = tmp_path / "ats_harvest_ci"
    published.mkdir()
    _publish(published, "jazzhr", {"acme": "Acme Inc - Career Page"})
    store = CompanyNames(tmp_path / "company_names.json", published=published)

    store.flush()
    assert store.lookup("jazzhr", "acme") == "Acme"
    # Another process (the MCP server) reads it from the bot's file.
    reader = CompanyNames(tmp_path / "company_names.json")
    assert reader.lookup("jazzhr", "acme") == "Acme"


def test_a_republished_name_replaces_the_stored_one(tmp_path):
    published = tmp_path / "ats_harvest_ci"
    published.mkdir()
    _publish(published, "bamboohr", {"acme": "Acme Corp", "zeta": "Zeta Labs"})
    store = CompanyNames(tmp_path / "company_names.json", published=published)
    store.flush()
    # A name the bot recorded itself is replaced too, when the workflow reads anew.
    store.record("bamboohr", "zeta", "Zeta Labs Old")

    _publish(published, "bamboohr", {"acme": "Acme Robotics", "zeta": "Zeta Labs"})
    store.flush()
    assert store.lookup("bamboohr", "acme") == "Acme Robotics"
    assert store.lookup("bamboohr", "zeta") == "Zeta Labs"


def test_an_unchanged_published_file_is_not_read_again(tmp_path):
    published = tmp_path / "ats_harvest_ci"
    published.mkdir()
    _publish(published, "lever", {"acme": "Acme"})
    store = CompanyNames(tmp_path / "company_names.json", published=published)
    store.flush()

    store.record("lever", "acme", "Acme Other")
    store.flush()
    # The file did not change, so it does not put "Acme" back over the bot's own read.
    assert store.lookup("lever", "acme") == "Acme Other"


def test_a_reader_never_takes_published_names_in(tmp_path):
    published = tmp_path / "ats_harvest_ci"
    published.mkdir()
    _publish(published, "lever", {"acme": "Acme"})
    reader = CompanyNames(tmp_path / "company_names.json", published=published)
    assert reader.lookup("lever", "acme") == ""
    assert not (tmp_path / "company_names.json").exists()


def test_the_published_names_teach_the_platform_template(tmp_path):
    published = tmp_path / "ats_harvest_ci"
    published.mkdir()
    # A template no fixed rule knows: only learning from the fleet cuts it.
    raws = {f"co{i}": f"Firm{i} | Talent Network" for i in range(40)}
    assert CompanyNameCleaner().clean(raws["co7"]) == "Firm7 | Talent Network"
    _publish(published, "jazzhr", raws)
    store = CompanyNames(tmp_path / "company_names.json", published=published)
    store.flush()
    assert store.lookup("jazzhr", "co7") == "Firm7"


# ── the workflow runs it ─────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def jobs() -> dict:
    data = yaml.safe_load((ROOT / ".github" / "workflows" / "ats-harvest.yml").read_text(encoding="utf-8"))
    return data["jobs"]


def _runs(job: dict) -> dict[str, str]:
    return {s["name"]: s.get("run", "") for s in job["steps"]}


def test_the_workflow_names_every_platform_the_reader_can(jobs):
    assert sorted(jobs["names"]["strategy"]["matrix"]["platform"]) == sorted(SLUG_RESOLVERS)
    assert jobs["names"]["strategy"]["fail-fast"] is False


def test_the_names_job_tests_then_reads_with_a_deadline_inside_its_timeout(jobs):
    runs = _runs(jobs["names"])
    names = list(runs)
    assert names.index("Verify the name reader before running it") < names.index("Read every company's name")
    assert "tests/test_harvest_company_names.py" in runs["Verify the name reader before running it"]
    read = " ".join(runs["Read every company's name"].replace("\\\n", " ").split())
    assert "scripts/harvest_company_names.py --platform \"$PLATFORM\"" in read
    minutes = int(read.split("--max-minutes ")[1].split()[0])
    assert minutes + 15 <= jobs["names"]["timeout-minutes"] <= 360


def test_the_harvest_carries_the_names_through_its_force_push(jobs):
    seed = _runs(jobs["harvest"])["Fetch the previously published state"]
    assert "_names_" in seed and "data/ats_harvest/$f" in seed
    # The manifest step republishes every _-prefixed file it finds there.
    assert 'path.name.startswith("_")' in _runs(jobs["harvest"])["Build the manifest"]


def test_names_are_published_on_top_of_the_harvest_not_over_it(jobs):
    assert jobs["publish-names"]["needs"] == "names"
    publish = _runs(jobs["publish-names"])["Add the names to the ats-harvest branch"]
    assert "--force" not in publish and "--orphan" not in publish
    assert "secrets.GITHUB_TOKEN" not in publish and "${GH_TOKEN}" in publish
    assert "git add ./_names_*.json" in publish
