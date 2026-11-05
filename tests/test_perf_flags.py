"""Each runtime optimization can be switched off on its own for an A/B run."""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services import ats_service, perf_flags  # noqa: E402


def test_everything_defaults_on(monkeypatch):
    for name in perf_flags.FLAGS:
        monkeypatch.delenv(f"BOT_PERF_{name}", raising=False)
        assert perf_flags.enabled(name)


@pytest.mark.parametrize("value", ["0", "false", "OFF", " no "])
def test_off_values(monkeypatch, value):
    monkeypatch.setenv("BOT_PERF_COOKIE_JAR", value)
    assert not perf_flags.enabled("COOKIE_JAR")


def test_unknown_values_leave_it_on(monkeypatch):
    monkeypatch.setenv("BOT_PERF_COOKIE_JAR", "maybe")
    assert perf_flags.enabled("COOKIE_JAR")


def test_a_typo_in_a_flag_name_is_an_error():
    with pytest.raises(KeyError):
        perf_flags.enabled("COOKIEJAR")


def test_describe_lists_both_sides(monkeypatch):
    monkeypatch.setenv("BOT_PERF_LOOP_EXECUTOR", "0")
    text = perf_flags.describe()
    assert text.startswith("[perf] on: ")
    assert "off: LOOP_EXECUTOR" in text


def _fresh_session_in_thread():
    out = {}

    def run():
        out["s"] = ats_service._http()

    t = threading.Thread(target=run)
    t.start()
    t.join(10)
    return out["s"]


def test_cookie_jar_switch(monkeypatch):
    monkeypatch.setenv("BOT_PERF_COOKIE_JAR", "0")
    assert type(_fresh_session_in_thread().cookies) is requests.cookies.RequestsCookieJar
    monkeypatch.setenv("BOT_PERF_COOKIE_JAR", "1")
    assert isinstance(_fresh_session_in_thread().cookies, ats_service._RecentDomainsCookieJar)


def test_cert_fastpath_switch(monkeypatch):
    # A throwaway thread-local, so the session built here is not left behind
    # as this (the main) thread's cached session for later tests.
    monkeypatch.setattr(ats_service, "_HTTP_LOCAL", threading.local())
    adapter = ats_service._http().get_adapter("https://example.com")

    class _Conn:
        cert_reqs = ca_certs = ca_cert_dir = "unset"

    monkeypatch.setenv("BOT_PERF_CERT_FASTPATH", "0")
    calls = []
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "cert_verify",
                        lambda self, *a: calls.append(a))
    adapter.cert_verify(_Conn(), "https://example.com", True, None)
    assert calls, "with the fast path off, requests' own cert_verify runs"

    monkeypatch.setenv("BOT_PERF_CERT_FASTPATH", "1")
    calls.clear()
    conn = _Conn()
    adapter.cert_verify(conn, "https://example.com", True, None)
    assert not calls and conn.cert_reqs == "CERT_REQUIRED"
