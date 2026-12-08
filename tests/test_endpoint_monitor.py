"""The endpoint monitor passes a well-behaved endpoint and names each way a
broken one breaks its promises, without ever printing the key."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import endpoint_monitor as M  # noqa: E402

KEY = "k3y-that-must-not-print"
BASE = f"http://host/q/{KEY}"
GUARD = {"X-Robots-Tag": "noindex, nofollow", "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
         "Content-Security-Policy": "default-src 'none'"}


def _site(**override):
    jobs = [{"id": "a1", "title": "Intern", "company": "Acme", "page": f"/q/{KEY}/job/a1.json"},
            {"id": "b2", "title": "Co-op", "company": "Beta", "page": f"/q/{KEY}/job/b2.json"}]
    site = {
        "/": ("text/plain", "jobs.json\njob/\nmuse/\nmuse/start.md\nkit\n"),
        "/jobs.json": ("application/json", json.dumps(jobs)),
        "/job/": ("text/plain", "a1.json\nb2.json\n"),
        "/job/a1.json": ("application/json", json.dumps({"id": "a1", "title": "Intern", "company": "Acme"})),
        "/job/b2.json": ("application/json", json.dumps({"id": "b2", "title": "Co-op", "company": "Beta"})),
        "/muse/": ("text/plain", "start.md\n"),
        "/muse/start.md": ("text/markdown", "# Start\nOpen jobs.json."),
        "/kit": ("application/json", json.dumps({"template_tex": "\\name{} jane@example.com 416-555-0199"})),
    }
    site.update(override)
    return site


class _Fake(M.Monitor):
    def __init__(self, site, headers=GUARD, secrets=()):
        super().__init__(BASE, KEY, list(secrets))
        self.site, self.headers = site, headers

    def get(self, url):
        path = url.split(KEY, 1)[1] if KEY in url else None
        if path is None:
            return M.Answer(404, dict(GUARD), b"Not found", 0.01)
        if path not in self.site:
            return M.Answer(404, dict(GUARD), b"Not found", 0.01)
        kind, body = self.site[path]
        return M.Answer(200, {**self.headers, "Content-Type": kind}, body.encode(), 0.01)


SECRETS = [("email", "jane@example.com"), ("phone number", "416-555-0199"),
           ("profile text", "i led the robotics team through two national finals")]


def _problems(monitor):
    monitor.run(max_jobs=20)
    assert all(KEY not in p for p in monitor.problems + monitor.notes)
    return monitor.problems


def test_a_well_behaved_endpoint_passes_and_kits_resume_header_is_only_a_note():
    monitor = _Fake(_site(), secrets=SECRETS)
    assert _problems(monitor) == []
    assert len(monitor.notes) == 2 and all("kit" in n for n in monitor.notes)


@pytest.mark.parametrize("override, expect", [
    ({"/muse/start.md": ("text/markdown", "Reach me at jane@example.com")}, "muse/start.md: serves the applicant's email"),
    ({"/job/a1.json": ("application/json", json.dumps({"id": "a1", "title": "Intern", "company": "Acme",
                                                       "note": "I  led the Robotics team through two national finals"}))},
     "job/a1.json: serves the applicant's profile text"),
    ({"/job/": ("text/plain", "a1.json\n")}, "job/: 1 id(s) differ from jobs.json"),
    ({"/job/b2.json": ("application/json", json.dumps({"id": "b2", "title": "Senior", "company": "Beta"}))},
     "job/b2.json: title differs"),
    ({"/jobs.json": ("application/json", "{}")}, "jobs.json: is a dict"),
    ({"/muse/start.md": ("text/html", "x")}, "content-type"),
])
def test_each_broken_promise_is_named(override, expect):
    site = _site(**override)
    assert any(expect in p for p in _problems(_Fake(site, secrets=SECRETS))), expect


def test_a_missing_page_and_a_missing_header_are_named():
    site = _site()
    del site["/job/b2.json"]
    assert "<key>/job/b2.json: status 404" in _problems(_Fake(site))
    bare = {k: v for k, v in GUARD.items() if k != "Content-Security-Policy"}
    assert any("content-security-policy" in p for p in _problems(_Fake(_site(), headers=bare)))


def test_a_wrong_key_that_answers_is_a_failure():
    class Open(_Fake):
        def get(self, url):
            return M.Answer(200, dict(GUARD), b"welcome", 0.01) if KEY not in url else super().get(url)
    assert any("<wrong key>/: status 200" in p for p in _problems(Open(_site())))


def test_personal_secrets_come_from_the_personal_files(tmp_path):
    (tmp_path / "about_me.md").write_text("# About\nEmail: Jane@Example.com\nPhone: (416) 555-0199\n"
                                          "- I led the robotics team through two national finals\nShort line\n",
                                          encoding="utf-8")
    found = M.personal_secrets(tmp_path)
    assert ("email", "jane@example.com") in found and ("phone number", "(416) 555-0199") in found
    assert ("profile text", "i led the robotics team through two national finals") in found
    assert not any(s == "short line" for _, s in found)
