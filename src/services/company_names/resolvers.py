"""Where each ATS keeps the employer's name when its job feed does not.

A resolver is two pure steps -- the URL to read for a tenant, and the name in
that page's body -- so the HTTP stays with the caller and every resolver can
be tested on a saved page. Adding a platform is one entry in DEFAULT_RESOLVERS.

Platforms whose feed already carries the name (greenhouse, workable, ...) have
no resolver: the scraper stamps the name on its rows and nothing is fetched.
"""
from __future__ import annotations

import html
import json
import re
from collections.abc import Callable, Sequence
from typing import Any, Protocol
from urllib.parse import urlparse


class NameResolver(Protocol):
    def url_for(self, company: str, sample_url: str) -> str:
        """The page naming *company*'s employer, or "" when none can be built."""

    def extract(self, body: str) -> str:
        """The raw name in that page, or "". Cleaning is the caller's."""


def _meta(prop: str) -> tuple[re.Pattern[str], ...]:
    """A <meta property=prop content=...> in either attribute order."""
    name = re.escape(prop)
    return (
        re.compile(rf"<meta[^>]*?(?:property|name)=[\"']{name}[\"'][^>]*?content=[\"']([^\"']*)",
                   re.IGNORECASE),
        re.compile(rf"<meta[^>]*?content=[\"']([^\"']*)[\"'][^>]*?(?:property|name)=[\"']{name}[\"']",
                   re.IGNORECASE),
    )


_TITLE = re.compile(r"<title[^>]*>([^<]*)</title>", re.IGNORECASE)


def page_title(body: str) -> str:
    """A page's raw <title>, for boards whose listing page is the only name."""
    match = _TITLE.search(body or "")
    return _decode(match.group(1)) if match else ""


# The vendors' own domains, board hosts and marketing sites alike: a redirect
# that lands on one of these, off the tenant's board, lands on the vendor.
VENDOR_DOMAINS = frozenset({
    "adp.com", "applicantpro.com", "applytojob.com", "ashbyhq.com", "avature.net", "bamboohr.com",
    "careers-page.com", "eightfold.ai", "gem.com", "greenhouse.io", "jazzhr.com",
    "jobvite.com", "lever.co", "manatal.com", "oraclecloud.com", "personio.com",
    "personio.de", "pinpointhq.com", "rippling.com", "taleo.net", "ultipro.com",
})


def _domain(host: str) -> str:
    return ".".join(host.lower().split(":")[0].split(".")[-2:])


def same_board(requested: str, final: str) -> bool:
    """Whether a redirect still lands on a page naming the tenant.

    A board that does not exist answers 200 from the vendor: Jobvite's goes
    to www.jobvite.com/support (whose title, "Job Seeker FAQs and Support |
    Jobvite", was 347 of 1,062 Jobvite "names" before this check),
    BambooHR's and JazzHR's to the vendor's home page, ApplicantPro's to
    <slug>.applicantpro.com/notset.php. A live board stays on its host and
    first path segment (Oracle's CX_1 -> CX_1001), or goes to the
    employer's own careers site with the board embedded (59 United
    Veterinary Care clinics on Jobvite). Fetchers hand a page to extract()
    only when this holds.
    """
    a, b = urlparse(requested), urlparse(final)
    if (a.netloc.lower() == b.netloc.lower()
            and a.path.strip("/").split("/")[0] == b.path.strip("/").split("/")[0]):
        return True
    # Off the board but on its own domain is the vendor too; JazzHR's boards
    # (applytojob.com) send dead ones to a second domain, hence the list.
    return _domain(b.netloc) not in {_domain(a.netloc), *VENDOR_DOMAINS}


def _json_field(*path: str) -> re.Pattern[str]:
    """A JSON string field embedded in a page: "a":{..."b":"<value>".

    Escapes are kept in the capture and decoded by PagePatternResolver, so
    "Foo \\u0026 Bar" reads as "Foo & Bar".
    """
    lead = "".join(rf"\"{re.escape(key)}\"\s*:\s*\{{[^{{}}]*?" for key in path[:-1])
    return re.compile(lead + rf"\"{re.escape(path[-1])}\"\s*:\s*\"((?:[^\"\\]|\\.)*)\"")


class PagePatternResolver:
    """Reads the name out of a page with the first pattern that matches."""

    def __init__(self, url_for: Callable[[str, str], str],
                 patterns: Sequence[re.Pattern[str]]) -> None:
        self._url_for = url_for
        self._patterns = tuple(patterns)

    def url_for(self, company: str, sample_url: str) -> str:
        return self._url_for(company, sample_url)

    def extract(self, body: str) -> str:
        for pattern in self._patterns:
            match = pattern.search(body)
            if match and match.group(1).strip():
                return _decode(match.group(1))
        return ""


class JsonResolver:
    """Reads the name from a JSON document by key path."""

    def __init__(self, url_for: Callable[[str, str], str], path: Sequence[str]) -> None:
        self._url_for = url_for
        self._path = tuple(path)

    def url_for(self, company: str, sample_url: str) -> str:
        return self._url_for(company, sample_url)

    def extract(self, body: str) -> str:
        try:
            node: Any = json.loads(body)
        except ValueError:
            return ""
        for key in self._path:
            node = node.get(key) if isinstance(node, dict) else None
        return node.strip() if isinstance(node, str) else ""


def _decode(captured: str) -> str:
    if "\\" in captured:
        try:
            captured = json.loads(f'"{captured}"')
        except ValueError:
            pass
    return html.unescape(captured).strip()


def _host_of(sample_url: str) -> str:
    return urlparse(sample_url).netloc if sample_url else ""


def _lever_url(company: str, sample_url: str) -> str:
    # EU tenants live on jobs.eu.lever.co and 404 on the US host; the posting
    # the tenant served says which region it is in.
    host = _host_of(sample_url)
    host = host if host.endswith("lever.co") else "jobs.lever.co"
    return f"https://{host}/{company}"


def _icims_url(company: str, sample_url: str) -> str:
    # The tenant answers at careers-<slug>.icims.com or <slug>.icims.com
    # depending on the tenant, so the host is taken from a posting it served.
    host = _host_of(sample_url)
    return f"https://{host}/jobs/intro" if host else ""


# The board a UKG posting came from: .../<TENANT>/JobBoard/<guid>/...
_UKG_BOARD = re.compile(r"^(https://recruiting\d*\.ultipro\.com/[^/?#]+/JobBoard/[0-9a-f-]{36})/",
                        re.IGNORECASE)


def _ukg_url(company: str, sample_url: str) -> str:
    # The tenant code ("ABC1000ABCD") is all the scraper's rows carry, and
    # tenants answer on recruiting or recruiting2 under a board guid, so the
    # board comes from a posting it served.
    match = _UKG_BOARD.match(sample_url or "")
    return f"{match.group(1)}/" if match else ""


class UkgBrandResolver(PagePatternResolver):
    """A UKG board's employer: the alt of its brand logo, else the board's name.

    The page's <title> is empty. The logo's alt is the name of the tenant's
    UKG "brand" record, which is the employer on 81 of 90 boards sampled
    (2026-10-19) -- but tenants name the record as a record: "CorVel Brand",
    "The Landings Golf & Athletic Club Logo", "Vancity (2.0)", and three
    "Default Brand". Those tails come off here, where they are known to be
    UKG's; a record left naming nothing falls through to the board's own name
    ("ms consultants Job Board"), which the cleaner reduces or rejects.
    """

    _BRAND = re.compile(r'class="navbar-brand"[^>]*>\s*<img[^>]*?\balt="([^"]*)"', re.IGNORECASE)
    _BOARD = re.compile(r'jobBoard:\s*\{[^{}]*?"Name"\s*:\s*"((?:[^"\\]|\\.)*)"')
    _RECORD_TAIL = re.compile(r"(?:\s+(?:brand|logo)|\s*\(\s*v?\d+(?:\.\d+)*\s*\))+$", re.IGNORECASE)
    _UNNAMED = re.compile(r"(?:default|main|new|test)?\s*(?:brand|template)?", re.IGNORECASE)

    def __init__(self) -> None:
        super().__init__(_ukg_url, (self._BRAND,))
        self._board = PagePatternResolver(_ukg_url, (self._BOARD,))

    def extract(self, body: str) -> str:
        name = self._RECORD_TAIL.sub("", super().extract(body)).strip()
        if self._UNNAMED.fullmatch(name):  # also "", when the board shows no logo
            return self._board.extract(body)
        return name


DEFAULT_RESOLVERS: dict[str, NameResolver] = {
    # The Fusion host names no employer, but the Candidate Experience page's
    # og:site_name does ("Definity", "WSP", "Nokia").
    "oracle": PagePatternResolver(
        lambda c, _u: f"https://{c}/hcmUI/CandidateExperience/en/sites/CX_1",
        (*_meta("og:site_name"), _TITLE)),
    "bamboohr": JsonResolver(
        lambda c, _u: f"https://{c}.bamboohr.com/careers/company-info", ("result", "name")),
    "ashby": PagePatternResolver(
        lambda c, _u: f"https://jobs.ashbyhq.com/{c}",
        (_json_field("organization", "name"), *_meta("og:title"), _TITLE)),
    "lever": PagePatternResolver(_lever_url, (_TITLE,)),
    "rippling": PagePatternResolver(
        lambda c, _u: f"https://ats.rippling.com/{c}/jobs", (_json_field("companyName"),)),
    "personio": PagePatternResolver(
        lambda c, _u: f"https://{c}.jobs.personio.de/", (*_meta("og:title"), _TITLE)),
    # "Working at CommonSpirit Health"; the cleaner takes the prefix off.
    "icims": PagePatternResolver(_icims_url, (_TITLE,)),
    # The listing names no employer; the career center's settings do, as the
    # value of its "ClientName" feature.
    "adp": PagePatternResolver(
        lambda c, _u: ("https://workforcenow.adp.com/mascsr/default/careercenter/public/"
                       f"events/staffing/client-features?cid={c}&lang=en_US"),
        (re.compile(r'"stringValue"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"nameCode"\s*:\s*'
                    r'\{\s*"codeValue"\s*:\s*"ClientName"'),)),
    # "11x.ai Careers", " - 10 Percent Recruiting | Career Page". Manatal's
    # og:title is the vendor's own name, so only the title is read.
    "gem": PagePatternResolver(lambda c, _u: f"https://jobs.gem.com/{c}", (_TITLE,)),
    "manatal": PagePatternResolver(lambda c, _u: f"https://www.careers-page.com/{c}", (_TITLE,)),
    # The scraper stamps the brand from this same page; this is the fallback
    # for a tenant whose page sets only a title ("Careers at Bayer").
    "eightfold": PagePatternResolver(
        lambda c, _u: f"https://{c}.eightfold.ai/careers",
        (_json_field("brandName"), _TITLE)),
    "ukg": UkgBrandResolver(),
    # "Jobs at Actica Consulting | Actica Consulting Careers". The og:title
    # ("Careers at Actica Consulting") cleans to the same name, so only the
    # title is read.
    "pinpoint": PagePatternResolver(lambda c, _u: f"https://{c}.pinpointhq.com/", (_TITLE,)),
}

# Where a tenant's name is read from its slug alone, with no posting in hand:
# what the harvest workflow uses, since it has the slug lists and nothing else.
# iCIMS is absent because its host comes from a posting; UKG because its rows
# are keyed by tenant code, not by the host/tenant/board slug a harvest would
# name; Workday, because its name sits on a posting's detail page.
_POSTING_ONLY = frozenset({"icims", "ukg"})
SLUG_RESOLVERS: dict[str, NameResolver] = {
    **{p: r for p, r in DEFAULT_RESOLVERS.items() if p not in _POSTING_ONLY},
    "greenhouse": JsonResolver(
        lambda c, _u: f"https://boards-api.greenhouse.io/v1/boards/{c}", ("name",)),
    # "<name> - Career Page", "Job Listings - <name> Jobs": the board's title.
    "jazzhr": PagePatternResolver(lambda c, _u: f"https://{c}.applytojob.com/apply", (_TITLE,)),
    "jobvite": PagePatternResolver(lambda c, _u: f"https://jobs.jobvite.com/{c}", (_TITLE,)),
    "applicantpro": PagePatternResolver(
        lambda c, _u: f"https://{c}.applicantpro.com/jobs/", (_TITLE,)),
}
