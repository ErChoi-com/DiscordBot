"""A worker thread's cookie jar holds only the last few domains it talked to.

requests copies the whole session jar on every request (prepare_request ->
merge_cookies) and walks it twice more to build the Cookie header. A worker's
Session lives as long as its thread and reads a new company host on nearly
every fetch, so an unbounded jar made every request slower than the last --
21.8ms of GIL-held Python per request at 2,000 cookies, measured. A live GIL
profile of a scrape wave put about a quarter of the scrapers' samples there.

Nothing here touches the network.
"""
from __future__ import annotations

import sys
import threading
import time
from http.cookiejar import Cookie
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services import ats_service as a  # noqa: E402


def _cookie(domain: str, name: str = "__cf_bm") -> Cookie:
    return Cookie(
        0, name, "v" * 40, None, False, domain, True, domain.startswith("."),
        "/", True, True, None, False, None, None, {},
    )


def _domains(jar) -> set[str]:
    return {c.domain for c in jar}


def test_only_the_most_recent_domains_are_kept():
    jar = a._RecentDomainsCookieJar()
    for i in range(20):
        jar.set_cookie(_cookie(f".company{i}.example.com"))
    keep = a._RecentDomainsCookieJar.KEEP_DOMAINS
    assert _domains(jar) == {f".company{i}.example.com" for i in range(20 - keep, 20)}


def test_a_domain_that_sets_again_stays_fresh():
    jar = a._RecentDomainsCookieJar()
    keep = a._RecentDomainsCookieJar.KEEP_DOMAINS
    jar.set_cookie(_cookie("board.example.com", "session"))
    for i in range(keep - 1):
        jar.set_cookie(_cookie(f"other{i}.example.com"))
        # The board answers again between every other host, as a board and its
        # detail pages do, so its cookie must survive.
        jar.set_cookie(_cookie("board.example.com", "session"))
    jar.set_cookie(_cookie("late.example.com"))
    assert "board.example.com" in _domains(jar)


def test_several_cookies_from_one_domain_all_survive():
    jar = a._RecentDomainsCookieJar()
    for name in ("a", "b", "c", "d", "e", "f", "g", "h"):
        jar.set_cookie(_cookie("jobs.example.com", name))
    assert len(list(jar)) == 8


def test_the_cookie_header_still_reaches_the_host_that_set_it():
    session = requests.Session()
    session.cookies = a._RecentDomainsCookieJar()
    session.cookies.set_cookie(_cookie("jobs.example.com", "csrf"))
    prepared = session.prepare_request(requests.Request("GET", "https://jobs.example.com/api"))
    assert "csrf=" in prepared.headers.get("Cookie", "")


def test_the_jar_stays_small_however_many_hosts_a_thread_visits():
    session = requests.Session()
    session.cookies = a._RecentDomainsCookieJar()
    for i in range(2000):
        session.cookies.set_cookie(_cookie(f".company{i}.example.com"))
    assert len(list(session.cookies)) <= a._RecentDomainsCookieJar.KEEP_DOMAINS
    req = requests.Request("GET", "https://jobs.target.com/api")
    started = time.perf_counter()
    for _ in range(50):
        session.prepare_request(req)
    # An unbounded jar of 2,000 took ~22ms per call; bounded it is ~0.1ms.
    # The bound is loose so a slow CI machine cannot flake it.
    assert (time.perf_counter() - started) / 50 < 0.005


def test_the_worker_session_is_built_with_the_bounded_jar(monkeypatch):
    monkeypatch.setattr(a, "_HTTP_LOCAL", threading.local())
    assert isinstance(a._http().cookies, a._RecentDomainsCookieJar)


def test_copying_the_jar_still_works():
    # merge_cookies and Session.copy both lean on RequestsCookieJar.copy.
    jar = a._RecentDomainsCookieJar()
    jar.set_cookie(_cookie("jobs.example.com", "x"))
    assert {c.name for c in jar.copy()} == {"x"}


class _Conn:
    cert_reqs = ca_certs = ca_cert_dir = "unset"
    cert_file = key_file = None


def test_default_verification_skips_the_per_request_bundle_lookup(monkeypatch):
    def _boom(*_a, **_k):
        raise AssertionError("bundle path looked up on the default path")

    monkeypatch.setattr(requests.adapters, "extract_zipped_paths", _boom)
    conn = _Conn()
    a._PreloadedTLSAdapter().cert_verify(conn, "https://jobs.example.com/", True, None)
    assert (conn.cert_reqs, conn.ca_certs, conn.ca_cert_dir) == ("CERT_REQUIRED", None, None)


def test_an_explicit_bundle_still_reaches_urllib3(tmp_path):
    bundle = tmp_path / "ca.pem"
    bundle.write_text("x")
    conn = _Conn()
    a._PreloadedTLSAdapter().cert_verify(conn, "https://jobs.example.com/", str(bundle), None)
    assert conn.cert_reqs == "CERT_REQUIRED"
    assert conn.ca_certs == str(bundle)


def test_verification_off_is_still_off():
    conn = _Conn()
    a._PreloadedTLSAdapter().cert_verify(conn, "https://jobs.example.com/", False, None)
    assert conn.cert_reqs == "CERT_NONE"
