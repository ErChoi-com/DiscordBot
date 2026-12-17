"""scripts/platform_canary.py: telling a runner's refused address from a broken scraper.

A refusal is excused only for a listed platform, only when the host was seen
refusing, and only on a GitHub runner. Everything else that returns nothing
still fails the check.
"""
from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import platform_canary as pc
from services import job_service


class _Resp:
    def __init__(self, status: int, jobs: list[dict[str, Any]] | None = None) -> None:
        self.status_code = status
        self._jobs = jobs or []

    def json(self) -> dict[str, Any]:
        return {"jobs": self._jobs}


def _fake_ats(answer: Any) -> SimpleNamespace:
    """A stand-in ats_service whose one scraper goes through _http_get, as the real ones do."""
    fake = SimpleNamespace(reset_refusal_breaker=lambda _p: None)

    def http_get(url: str, **_kw: Any) -> _Resp:
        if isinstance(answer, Exception):
            raise answer
        return answer

    fake._http_get = http_get
    fake._http_post = http_get

    def scrape(slug: str, _kw: str, _loc: str, _n: int) -> list[dict[str, Any]]:
        try:
            resp = fake._http_get(f"https://ats.example/{slug}")  # looked up at call time, like ats_vendors
        except Exception:
            return []  # the real scrapers swallow this too
        if resp.status_code != 200:
            return []
        return [{"title": j["title"], "job_url": j["url"]} for j in resp.json()["jobs"]]

    fake._SCRAPERS = {"workday": scrape}
    pc.observe_http(fake)
    return fake


def test_a_blocked_platform_reports_its_refusals():
    outcome = pc.check_ats(_fake_ats(_Resp(403)), "workday", ["a", "b"])
    assert not outcome.ok and outcome.refused
    assert "HTTP answers: 403 x2" in outcome.detail


def test_an_empty_board_is_not_a_refusal():
    outcome = pc.check_ats(_fake_ats(_Resp(200, [])), "workday", ["a"])
    assert not outcome.ok and not outcome.refused
    assert "200 x1" in outcome.detail


def test_a_timeout_is_not_a_refusal():
    outcome = pc.check_ats(_fake_ats(TimeoutError("slow")), "workday", ["a"])
    assert not outcome.ok and not outcome.refused
    assert "TimeoutError x1" in outcome.detail


def test_a_working_platform_passes_and_records_nothing_afterwards():
    fake = _fake_ats(_Resp(200, [{"title": "Engineer", "url": "https://ats.example/1"}]))
    assert pc.check_ats(fake, "workday", ["a"]).ok
    fake._http_get("https://ats.example/later")  # outside a check: no log, no error
    assert getattr(pc._seen, "answers", None) is None


@pytest.mark.parametrize(("answers", "refused"), [
    ([403, 403], True),
    ([429], True),
    ([403, 200], False),          # got through once: rate-limited, not blocked
    ([500, "ConnectionError"], False),
    ([], False),
])
def test_was_refused(answers, refused):
    assert pc.was_refused(answers) is refused


LISTED = {"workday": {"reason": "runner block", "verified_on_host": "2026-12-16"}}


def _failed(platform: str, refused: bool) -> pc.Outcome:
    return pc.Outcome(platform, False, "every canary returned nothing", refused=refused)


def test_a_listed_refusal_on_a_runner_is_excused():
    [o] = pc.excuse_runner_refusals([_failed("workday", True)], LISTED, on_runner=True)
    assert o.excused and "2026-12-16" in o.detail


@pytest.mark.parametrize(("platform", "refused", "on_runner"), [
    ("workday", False, True),        # listed, but answered empty: the scraper's problem
    ("zip_recruiter", True, True),   # refused, but not known to work from the host
    ("workday", True, False),        # refused off a runner: the bot's own outage
])
def test_everything_else_still_fails(platform, refused, on_runner):
    [o] = pc.excuse_runner_refusals([_failed(platform, refused)], LISTED, on_runner)
    assert not o.excused


def test_main_exits_clean_when_only_excused_platforms_failed(monkeypatch, tmp_path, capsys):
    canaries = tmp_path / "canaries.json"
    canaries.write_text(json.dumps({"ats": {}, "runner_refused": LISTED}), encoding="utf-8")
    monkeypatch.setattr(pc, "CANARIES", canaries)
    monkeypatch.setattr(pc.load_runner_refused, "__defaults__", (canaries,))
    monkeypatch.setattr(pc, "run", lambda platforms, _c: [_failed(p, True) for p in platforms])
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)

    assert pc.main(["--platform", "workday"]) == 0
    out = capsys.readouterr().out
    assert "WARN  workday" in out and "::warning title=workday" in out

    assert pc.main(["--platform", "workday", "--platform", "bayt"]) == 1  # bayt is not in this list
    assert "failed: bayt" in capsys.readouterr().out


def test_refresh_keeps_the_runner_list(monkeypatch, tmp_path):
    canaries = tmp_path / "canaries.json"
    canaries.write_text(json.dumps({"ats": {"lever": ["old"]}, "runner_refused": LISTED}), encoding="utf-8")
    monkeypatch.setattr(pc, "CANARIES", canaries)
    monkeypatch.setattr(pc.load_canaries, "__defaults__", (canaries,))
    monkeypatch.setattr(pc.load_runner_refused, "__defaults__", (canaries,))
    monkeypatch.setattr(pc, "_ats", lambda: object())
    monkeypatch.setattr(pc, "refresh_platform", lambda _a, _p: ["new"])

    assert pc.main(["--refresh", "--platform", "lever"]) == 0
    saved = json.loads(canaries.read_text(encoding="utf-8"))
    assert saved["ats"] == {"lever": ["new"]} and saved["runner_refused"] == LISTED


def test_the_bot_still_prints_what_the_subprocess_said(monkeypatch, capsys, tmp_path):
    def fake_run(*_a, **_k):
        return subprocess.CompletedProcess([], 1, stdout="", stderr="trace\nbayt: response status code 403\n")

    monkeypatch.setattr(job_service.subprocess, "run", fake_run)
    assert job_service.run_site_scrape_subprocess(tmp_path / "python", "bayt", "") == []
    assert capsys.readouterr().out.strip() == "Job site 'bayt' failed: bayt: response status code 403"

    rows, note = job_service.site_scrape_subprocess(tmp_path / "python", "bayt", "")
    assert rows == [] and pc.REFUSAL_TEXT.search(note)
