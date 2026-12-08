"""Scrapers for UKG, ADP, Eightfold, Amazon, Gem, Manatal, Pinpoint, Taleo and Avature.

Kept apart from ats_service only for size: everything shared -- the fetch,
dead-marking, refusal breaker, deadline, row shaping and archive dedup -- is
ats_service's, and is called through the module (`A.`) rather than imported
by name, so a test that stubs `ats_service._http_get` stubs these too.
ats_service imports this module as its last line; the scrapers register
themselves in `ats_service._SCRAPERS` below.

Every API here was read live before it was written (2026-10-19); the shapes
pinned in tests/test_ats_vendors.py are those responses.

Paging rule shared by the paged boards (UKG, ADP, Eightfold, Amazon, Taleo): stop on
the board's own total or a short page, never by asking past the end, and stop
once postings fall outside the archive's write window (merge_data keeps seven
days). Only the first page of a board may dead-mark it (Eightfold's API
never does; its careers page decides). Avature is the exception: it has no
total and no order to stop on, so it reads a bounded window (see there).

Rows outside that window are dropped before shaping, not left to merge_data:
the archive dedup cannot catch them (the archive never held them), so each
would cost its HTML conversion and, on ADP and Eightfold, a detail request
every cycle for as long as the board lists it.
"""
from __future__ import annotations

import html
import json
import re
import threading
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from typing import Any
from urllib.parse import unquote, urljoin, urlparse

from services import ats_service as A
from services.jba.geolocation import COUNTRY_ALIASES

# The archive's write window, which is what makes a page of older postings
# worthless. Named for Oracle, the first paged board to stop on it.
FRESH_DAYS = A.ORACLE_FRESH_DAYS

_GUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")


def _cutoff() -> str:
    return (date.today() - timedelta(days=FRESH_DAYS)).isoformat()


def _is_stale(posted: Any, cutoff: str) -> bool:
    """True when *posted* is a readable date older than *cutoff*. Undated is
    not stale: nothing known is not evidence."""
    return _dated(posted) and A._normalise_posted(posted)[:10] < cutoff


def _dated(posted: Any) -> bool:
    return bool(_DAY.fullmatch(A._normalise_posted(posted)[:10]))


def _in_window(items: Any, posted_of: Callable[[dict[str, Any]], Any],
               cutoff: str) -> list[dict[str, Any]]:
    """The rows merge_data could still archive: readably stale ones dropped
    (see the module docstring). Merge would discard them, so nothing is lost."""
    return [j for j in items or [] if isinstance(j, dict)
            and not _is_stale(posted_of(j), cutoff)]


def _newest_first(page: list[Any], posted_of: Callable[[dict[str, Any]], Any]) -> bool:
    """Whether the page's readable dates never rise: the order a stale last
    row needs before it can mean every later page is stale too."""
    days = [A._normalise_posted(posted_of(j))[:10] for j in page if isinstance(j, dict)]
    days = [d for d in days if _DAY.fullmatch(d)]
    return all(a >= b for a, b in zip(days, days[1:]))


def _out_of_time(platform: str) -> bool:
    """Whether another page would finish past the fan-out's deadline.

    One request's timeout of margin, not zero: a board's rows only count if
    its future returns before the deadline, so a page started at the edge
    costs the pages already read.
    """
    return A.platform_is_expired(platform, float(A.REQUEST_TIMEOUT))


def epoch_iso(value: Any) -> str:
    """Epoch seconds (or milliseconds) as ISO 8601 UTC; "" when unreadable.

    _normalise_posted leaves a bare number alone, and an unparseable date
    exempts a row from the age filter, so a board that dates in epochs must
    convert before shaping.
    """
    try:
        stamp = float(value)
    except (TypeError, ValueError):
        return ""
    if stamp <= 0:
        return ""
    if stamp > 1e12:
        stamp /= 1000.0
    try:
        return datetime.fromtimestamp(stamp, tz=timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return ""


def _lazy_text(raw: Any) -> Callable[[], str]:
    """A description converted only if the row survives the archive dedup."""
    return lambda: A._html_to_text(raw)


def _detail_json(platform: str, url: str) -> Any:
    """One posting's own JSON, for boards whose listing omits the body.

    Called only from a row's description callable, so only for postings the
    archive lacks. A plain GET rather than _fetch_board_json: the listing
    already proved the board, and a 404 on one posting must not dead-mark it
    or count as the platform refusing. None past the deadline or on failure.
    """
    if _out_of_time(platform):
        return None
    try:
        resp = A._http_get(url, headers=A._make_headers(), timeout=A.REQUEST_TIMEOUT)
        return resp.json() if resp.status_code == 200 else None
    except Exception:
        return None


def _humanise(value: Any) -> str:
    """"full_time" -> "Full Time", for job_level.classify and the reader."""
    return " ".join(str(value or "").replace("_", " ").replace("-", " ").split()).title()


# ── UKG Pro Recruiting (formerly UltiPro) ───────────────────────────────────

UKG_PAGE_SIZE = 50
UKG_MAX_PAGES = 6

# "recruiting2/col1038cwhs/<board guid>": the host matters (a board answers on
# exactly one of recruiting/recruiting2) and the tenant's case does not.
_UKG_SLUG = re.compile(rf"^(recruiting\d*)/([a-z0-9]{{6,}})/({_GUID})$")


def _ukg_body(skip: int) -> dict[str, Any]:
    terms: list[dict[str, Any]] = [{"t": "TermsSearchFilterDto", "fieldName": n, "extra": None, "values": []}
             for n in (4, 5, 6)]
    return {
        "opportunitySearch": {
            "Top": UKG_PAGE_SIZE, "Skip": skip, "QueryString": "",
            "OrderBy": [{"Value": "postedDateDesc", "PropertyName": "PostedDate",
                         "Ascending": False}],
            "Filters": terms,
        },
        "matchCriteria": {"PreferredJobs": [], "Educations": [],
                          "LicenseAndCertifications": [], "Skills": [],
                          "hasNoLicenses": False, "SkippedSkills": []},
    }


def _ukg_location(job: dict[str, Any]) -> str:
    """City, state and the ISO country, which UKG gives as alpha-3 ("USA").

    The country is what keeps a "CA" state code from reading as Canada.
    """
    for loc in job.get("Locations") or []:
        address = (loc or {}).get("Address") or {}
        state = (address.get("State") or {}).get("Code")
        country = (address.get("Country") or {}).get("Code")
        joined = A._join_location(address.get("City"), state, country)
        if joined:
            return joined
    return ""


def scrape_ukg(slug: str, keywords: str, location: str, max_jobs: int) -> list[dict[str, Any]]:
    """A UKG job board: POSTed searches, newest first, UKG_PAGE_SIZE a page."""
    match = _UKG_SLUG.match(slug)
    if not match or A._is_dead(A.UKG, slug):
        return []
    host, tenant, board = match.groups()
    base = f"https://{host}.ultipro.com/{tenant.upper()}/JobBoard/{board}"
    wanted = max_jobs if max_jobs > 0 else 10_000
    cutoff = _cutoff()
    rows: list[dict[str, Any]] = []
    skip = 0

    def shape(j: dict[str, Any]) -> tuple:
        return (j.get("Title"), _ukg_location(j),
                f"{base}/OpportunityDetail?opportunityId={j.get('Id')}" if j.get("Id") else "",
                j.get("PostedDate"), _lazy_text(j.get("BriefDescription")),
                "Full-time" if j.get("FullTime") else "Part-time")

    for page_no in range(UKG_MAX_PAGES):
        if page_no and _out_of_time(A.UKG):
            break
        data = A._fetch_board_json(A.UKG, slug, f"{base}/JobBoardView/LoadSearchResults",
                                   expect=dict, body=_ukg_body(skip),
                                   may_mark_dead=page_no == 0)
        page = A._items(A._obj(data).get("opportunities"))
        if not page:
            break
        rows.extend(A._board_rows(A.UKG, slug,
                                  _in_window(page, lambda j: j.get("PostedDate"), cutoff),
                                  keywords, location, wanted, shape, company=tenant.upper()))
        skip += len(page)
        if (skip >= A._count(data.get("totalCount")) or len(rows) >= wanted
                or _is_stale(A._obj(page[-1]).get("PostedDate"), cutoff)):
            break
    return rows[:wanted]


# ── ADP Workforce Now recruitment ───────────────────────────────────────────

ADP_PAGE_SIZE = 20  # the API's own cap: $top=100 still returns 20
ADP_MAX_PAGES = 10
_ADP_API = ("https://workforcenow.adp.com/mascsr/default/careercenter/public/events/"
            "staffing/v1/job-requisitions")
_ADP_SLUG = re.compile(rf"^{_GUID}$")
_ADP_COUNTRY = re.compile(r",\s*([A-Z]{2})$")


def _adp_external_id(job: dict[str, Any]) -> str:
    for field in ((job.get("customFieldGroup") or {}).get("stringFields") or []):
        if ((field or {}).get("nameCode") or {}).get("codeValue") == "ExternalJobID":
            return str(field.get("stringValue") or "").strip()
    return ""


def _adp_url(cid: str, job: dict[str, Any]) -> str:
    job_id = _adp_external_id(job) or str(job.get("itemID") or "").strip()
    if not job_id:
        return ""
    return ("https://workforcenow.adp.com/mascsr/default/mdf/recruitment/recruitment.html"
            f"?cid={cid}&jobId={job_id}&lang=en_US")


def _adp_location(job: dict[str, Any]) -> str:
    """City, state code, and the country from the location's display name.

    The address carries no country, and an ADP client in California
    otherwise reads as Canada; the display name ends in it
    ("California, Santa Ana, CA, US").
    """
    for loc in job.get("requisitionLocations") or []:
        address = (loc or {}).get("address") or {}
        display = str(((loc or {}).get("nameCode") or {}).get("shortName") or "").strip()
        country = _ADP_COUNTRY.search(display)
        state = (address.get("countrySubdivisionLevel1") or {}).get("codeValue")
        joined = A._join_location(address.get("cityName"), state,
                                  country.group(1) if country else "")
        if joined and (address.get("cityName") or state):
            return joined
        if display:
            return display
    return ""


def _adp_description(cid: str, item_id: str) -> str:
    """The posting body, which only the per-requisition endpoint carries."""
    if not item_id:
        return ""
    data = _detail_json(A.ADP, f"{_ADP_API}/{item_id}?cid={cid}&lang=en_US&locale=en_US")
    return A._html_to_text((data or {}).get("requisitionDescription") if isinstance(data, dict) else "")


def scrape_adp(slug: str, keywords: str, location: str, max_jobs: int) -> list[dict[str, Any]]:
    """An ADP career center, by its client id (a GUID). Newest first."""
    cid = slug.strip().lower()
    if not _ADP_SLUG.match(cid) or A._is_dead(A.ADP, slug):
        return []
    wanted = max_jobs if max_jobs > 0 else 10_000
    cutoff = _cutoff()
    rows: list[dict[str, Any]] = []
    skip = 0

    def shape(j: dict[str, Any]) -> tuple:
        item_id = str(j.get("itemID") or "")
        posted = j.get("postDate")
        # An undated row is one merge_data drops, so its detail is never read.
        return (j.get("requisitionTitle"), _adp_location(j), _adp_url(cid, j), posted,
                (lambda: _adp_description(cid, item_id)) if _dated(posted) else "",
                (j.get("workLevelCode") or {}).get("shortName"))

    for page_no in range(ADP_MAX_PAGES):
        if page_no and _out_of_time(A.ADP):
            break
        data = A._fetch_board_json(
            A.ADP, slug,
            f"{_ADP_API}?cid={cid}&lang=en_US&locale=en_US&$top={ADP_PAGE_SIZE}&$skip={skip}",
            expect=dict, may_mark_dead=page_no == 0)
        page = A._items(A._obj(data).get("jobRequisitions"))
        if not page:
            break
        rows.extend(A._board_rows(A.ADP, slug,
                                  _in_window(page, lambda j: j.get("postDate"), cutoff),
                                  keywords, location, wanted, shape, company=cid))
        skip += len(page)
        total = A._count(A._obj(data.get("meta")).get("totalNumber"))
        if skip >= total or len(page) < ADP_PAGE_SIZE or len(rows) >= wanted:
            break
        # Newest first by default (measured; $orderby is ignored), but that is
        # the board's choice, so a stale last row ends the walk only on a page
        # that is itself in that order.
        if (_is_stale(A._obj(page[-1]).get("postDate"), cutoff)
                and _newest_first(page, lambda j: j.get("postDate"))):
            break
    # The API names no employer; the career center's client-features call
    # does, and is read by the company_names resolver after the fan-out.
    return rows[:wanted]


# ── Eightfold talent sites ──────────────────────────────────────────────────

EIGHTFOLD_PAGE_SIZE = 10  # fixed by the API; `num` is ignored
EIGHTFOLD_MAX_PAGES = 20
# Pages in a row with nothing inside the write window before giving up. The
# timestamp sort is only roughly descending, so one stale page is not proof.
EIGHTFOLD_STALE_PAGES = 2
_EIGHTFOLD_SLUG = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_EIGHTFOLD_DOMAIN = re.compile(r'"domain"\s*:\s*"([a-z0-9.-]+\.[a-z]{2,})"')
_EIGHTFOLD_BRAND = re.compile(r'"(?:brandName|companyName)"\s*:\s*"([^"]+)"')


class EightfoldTenants:
    """What each tenant's careers page says, read once per process.

    The job API wants the tenant's email domain, which the slug does not
    carry and which cannot be guessed (a wrong one 404s, and a 404 dead-marks
    the tenant). The careers page names it, and the employer. The API also
    comes in two variants -- "pcsx" and the older "v2" -- and a tenant enabled
    for one refuses the other with a 403 naming PCSX; that probe is a plain
    GET outside the refusal breaker, since it is not the platform refusing us.

    Only definite answers are kept. A throttled or failed read is asked again
    next time rather than remembered as "no board".
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._known: dict[str, tuple[str, str, str] | None] = {}

    def clear(self) -> None:
        with self._lock:
            self._known.clear()

    def lookup(self, tenant: str) -> tuple[str, str, str] | None:
        """(domain, employer name, api variant), or None when there is no board."""
        with self._lock:
            if tenant in self._known:
                return self._known[tenant]
        found, definite = self._discover(tenant)
        if definite:
            with self._lock:
                self._known[tenant] = found
        return found

    def absent(self, tenant: str) -> bool:
        """Whether discovery decided the tenant has no board (not merely failed)."""
        with self._lock:
            return tenant in self._known and self._known[tenant] is None

    def _discover(self, tenant: str) -> tuple[tuple[str, str, str] | None, bool]:
        page = _plain_get(f"https://{tenant}.eightfold.ai/careers")
        if page is None:
            return None, False
        status, body = page
        if status != 200:
            return None, status in (404, 410)
        text = html.unescape(body)
        domain = _EIGHTFOLD_DOMAIN.search(text)
        if not domain:
            return None, True  # a retired tenant serves a shell with no domain
        brand = _EIGHTFOLD_BRAND.search(text)
        name = brand.group(1).strip() if brand else ""
        probe = _plain_get(_eightfold_url(tenant, domain.group(1), "pcsx", 0))
        if probe is None:
            return None, False
        if probe[0] == 200:
            return (domain.group(1), name, "pcsx"), True
        if probe[0] == 403 and "PCSX" in probe[1]:
            return (domain.group(1), name, "v2"), True
        return None, False


def _plain_get(url: str) -> tuple[int, str] | None:
    try:
        resp = A._http_get(url, headers=A._make_headers({"Accept": "text/html,application/json"}),
                           timeout=A.REQUEST_TIMEOUT)
    except Exception:
        return None
    return resp.status_code, str(getattr(resp, "text", "") or "")


EIGHTFOLD_TENANTS = EightfoldTenants()


def _eightfold_url(tenant: str, domain: str, variant: str, start: int) -> str:
    if variant == "pcsx":
        return (f"https://{tenant}.eightfold.ai/api/pcsx/search?domain={domain}"
                f"&query=&location=&start={start}&sort_by=timestamp")
    return (f"https://{tenant}.eightfold.ai/api/apply/v2/jobs?domain={domain}"
            f"&start={start}&num={EIGHTFOLD_PAGE_SIZE}&sort_by=timestamp")


def _eightfold_page(data: Any, variant: str) -> tuple[list[Any], int]:
    node = (data or {}).get("data") if variant == "pcsx" else data
    node = node if isinstance(node, dict) else {}
    return list(node.get("positions") or []), int(node.get("count") or 0)


def _eightfold_posted(job: dict[str, Any], variant: str) -> str:
    if variant == "pcsx":
        return epoch_iso(job.get("postedTs") or job.get("creationTs"))
    return epoch_iso(job.get("t_create"))


def _eightfold_description(tenant: str, domain: str, variant: str, position: Any) -> str:
    """The posting body. Both listings omit it (v2 sends the key, empty)."""
    if not position:
        return ""
    if variant == "pcsx":
        data = _detail_json(A.EIGHTFOLD, f"https://{tenant}.eightfold.ai/api/pcsx/position_details"
                                         f"?position_id={position}&domain={domain}&hl=en")
        node = (data or {}).get("data") if isinstance(data, dict) else None
        raw = (node or {}).get("jobDescription") if isinstance(node, dict) else ""
    else:
        data = _detail_json(A.EIGHTFOLD, f"https://{tenant}.eightfold.ai/api/apply/v2/jobs/"
                                         f"{position}?domain={domain}")
        raw = data.get("job_description") if isinstance(data, dict) else ""
    return A._html_to_text(raw)


def _eightfold_shape(tenant: str, domain: str, variant: str) -> Callable[[dict[str, Any]], tuple]:
    def shape(j: dict[str, Any]) -> tuple:
        places = j.get("locations") or ([j.get("location")] if j.get("location") else [])
        # "Vancouver,British Columbia,Canada": the API joins without spaces.
        loc = "; ".join(", ".join(s.strip() for s in str(p).split(",") if s.strip())
                        for p in list(places)[:3] if str(p or "").strip())
        if variant == "pcsx":
            path = str(j.get("positionUrl") or "")
            url = f"https://{tenant}.eightfold.ai{path}" if path.startswith("/") else ""
        else:
            url = str(j.get("canonicalPositionUrl") or "")
        if not url and j.get("id"):
            url = f"https://{tenant}.eightfold.ai/careers/job/{j.get('id')}"
        position = j.get("id")
        posted = _eightfold_posted(j, variant)
        # An undated row is one merge_data drops, so its detail is never read.
        return (j.get("name"), loc, url, posted,
                (lambda: _eightfold_description(tenant, domain, variant, position))
                if _dated(posted) else "")
    return shape


def scrape_eightfold(slug: str, keywords: str, location: str, max_jobs: int) -> list[dict[str, Any]]:
    """An Eightfold talent site, by tenant (<tenant>.eightfold.ai)."""
    tenant = slug.strip().lower()
    if not _EIGHTFOLD_SLUG.match(tenant) or A._is_dead(A.EIGHTFOLD, slug):
        return []
    if A.platform_is_refusing(A.EIGHTFOLD) or A.platform_is_expired(A.EIGHTFOLD):
        return []
    found = EIGHTFOLD_TENANTS.lookup(tenant)
    if found is None:
        # The careers page is what says a tenant is gone; the API answers 404
        # for a wrong domain parameter too, so its pages never dead-mark.
        if EIGHTFOLD_TENANTS.absent(tenant):
            A._mark_dead(A.EIGHTFOLD, slug)
        return []
    domain, name, variant = found
    wanted = max_jobs if max_jobs > 0 else 10_000
    cutoff = _cutoff()
    shape = _eightfold_shape(tenant, domain, variant)
    rows: list[dict[str, Any]] = []
    stale_pages = 0
    for page_no in range(EIGHTFOLD_MAX_PAGES):
        if page_no and _out_of_time(A.EIGHTFOLD):
            break
        start = page_no * EIGHTFOLD_PAGE_SIZE
        data = A._fetch_board_json(A.EIGHTFOLD, slug,
                                   _eightfold_url(tenant, domain, variant, start),
                                   expect=dict, may_mark_dead=False)
        page, count = _eightfold_page(data, variant)
        if not page:
            break
        rows.extend(A._board_rows(A.EIGHTFOLD, slug,
                                  _in_window(page, lambda j: _eightfold_posted(j, variant), cutoff),
                                  keywords, location, wanted, shape,
                                  company=tenant, company_name=name))
        fresh = any(not _is_stale(_eightfold_posted(j, variant), cutoff)
                    for j in page if isinstance(j, dict))
        stale_pages = 0 if fresh else stale_pages + 1
        if (start + len(page) >= count or len(rows) >= wanted
                or stale_pages >= EIGHTFOLD_STALE_PAGES):
            break
    return rows[:wanted]


# ── Amazon (amazon.jobs) ────────────────────────────────────────────────────

AMAZON_PAGE_SIZE = 100
# amazon.jobs serves at most 10,000 hits to a search, whatever the total.
AMAZON_MAX_OFFSET = 9_900
AMAZON_STALE_PAGES = 2  # sort=recent is newest-first at the top, mixed deeper
_AMAZON_SLUG = re.compile(r"^[A-Z]{3}$")


def _amazon_shape(j: dict[str, Any]) -> tuple:
    path = str(j.get("job_path") or "")
    loc = j.get("normalized_location") or A._join_location(
        j.get("city"), j.get("state"), j.get("country_code"))
    body = " ".join(str(j.get(k) or "") for k in
                    ("description", "basic_qualifications", "preferred_qualifications"))
    kind = "Internship" if j.get("is_intern") else _humanise(j.get("job_schedule_type"))
    return (j.get("title"), loc,
            f"https://www.amazon.jobs{path}" if path.startswith("/") else "",
            j.get("posted_date"), _lazy_text(body), kind)


def scrape_amazon(slug: str, keywords: str, location: str, max_jobs: int) -> list[dict[str, Any]]:
    """Amazon's own careers search, one country (ISO alpha-3) per slug.

    `normalized_country_code[]` is the filter that works; `country[]` is
    accepted and ignored. A country code is not a board, so nothing here
    dead-marks.
    """
    code = slug.strip().upper()
    if not _AMAZON_SLUG.match(code):
        return []
    wanted = max_jobs if max_jobs > 0 else 10_000
    cutoff = _cutoff()
    rows: list[dict[str, Any]] = []
    stale_pages = 0
    offset = 0
    while offset <= AMAZON_MAX_OFFSET:
        if offset and _out_of_time(A.AMAZON):
            break
        data = A._fetch_board_json(
            A.AMAZON, slug,
            f"https://www.amazon.jobs/en/search.json?result_limit={AMAZON_PAGE_SIZE}"
            f"&offset={offset}&sort=recent&normalized_country_code%5B%5D={code}",
            expect=dict, may_mark_dead=False)
        page = (data or {}).get("jobs") or []
        if not page:
            break
        rows.extend(A._board_rows(A.AMAZON, slug,
                                  _in_window(page, lambda j: j.get("posted_date"), cutoff),
                                  keywords, location, wanted, _amazon_shape,
                                  company="Amazon", company_name="Amazon"))
        fresh = any(not _is_stale(j.get("posted_date"), cutoff)
                    for j in page if isinstance(j, dict))
        stale_pages = 0 if fresh else stale_pages + 1
        offset += len(page)
        if (offset >= A._count(data.get("hits")) or len(rows) >= wanted
                or stale_pages >= AMAZON_STALE_PAGES):
            break
    return rows[:wanted]


# ── Gem ─────────────────────────────────────────────────────────────────────

_GEM_SLUG = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def scrape_gem(slug: str, keywords: str, location: str, max_jobs: int) -> list[dict[str, Any]]:
    """A Gem job board: the whole board in one response.

    Not revalidated: the API sends no ETag or Last-Modified, so a validator
    would never be recorded.
    """
    board = slug.strip().lower()
    if not _GEM_SLUG.match(board) or A._is_dead(A.GEM, slug):
        return []
    data = A._fetch_board_json(A.GEM, slug, f"https://api.gem.com/job_board/v0/{board}/job_posts/",
                               expect=list)
    posted_of: Callable[[dict[str, Any]], Any] = (
        lambda j: j.get("first_published_at") or j.get("created_at"))
    return A._board_rows(
        A.GEM, slug, _in_window(data, posted_of, _cutoff()), keywords, location,
        max_jobs if max_jobs > 0 else 10_000,
        lambda j: (j.get("title"),
                   (j.get("location") or {}).get("name")
                   or ", ".join(str((o or {}).get("name") or "") for o in j.get("offices") or []),
                   j.get("absolute_url"), posted_of(j),
                   j.get("content_plain") or _lazy_text(j.get("content")),
                   _humanise(j.get("employment_type"))))


# ── Manatal (careers-page.com) ──────────────────────────────────────────────

MANATAL_MAX_PAGES = 5
_MANATAL_SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_MANATAL_API = "https://api.manatal.com/open/v3/career-page/"


def _manatal_next_ok(url: str, board: str) -> bool:
    """Whether a `next` link is this board's own next page.

    `next` is a URL the response chose, so it is followed only on Manatal's
    API and only for this board. The API answers on api.manatal.com but pages
    from core.api.manatal.com, so the host test is a suffix, not equality.
    """
    parts = urlparse(url)
    host = parts.netloc.lower()
    return (parts.scheme == "https"
            and (host == "api.manatal.com" or host.endswith(".api.manatal.com"))
            and parts.path.startswith(f"/open/v3/career-page/{board}/jobs"))


def scrape_manatal(slug: str, keywords: str, location: str, max_jobs: int) -> list[dict[str, Any]]:
    """A Manatal career page, following the API's own `next` links.

    The listing carries no posting date, so merge_data treats the platform as
    dateless (each posting is archived once, on first sight).
    """
    board = slug.strip().lower()
    if not _MANATAL_SLUG.match(board) or A._is_dead(A.MANATAL, slug):
        return []
    wanted = max_jobs if max_jobs > 0 else 10_000
    url = f"{_MANATAL_API}{board}/jobs/"
    jobs: list[Any] = []
    for page_no in range(MANATAL_MAX_PAGES):
        if page_no and _out_of_time(A.MANATAL):
            break
        data = A._fetch_board_json(A.MANATAL, slug, url, expect=dict,
                                   may_mark_dead=page_no == 0)
        jobs.extend(A._items(A._obj(data).get("results")))
        url = str(A._obj(data).get("next") or "")
        if not _manatal_next_ok(url, board) or len(jobs) >= wanted:
            break
    return A._board_rows(
        A.MANATAL, slug, jobs, keywords, location, wanted,
        lambda j: (j.get("position_name"),
                   j.get("location_display")
                   or A._join_location(j.get("city"), j.get("state"), j.get("country")),
                   f"https://www.careers-page.com/{board}/job/{j.get('hash')}" if j.get("hash") else "",
                   "", _lazy_text(j.get("description")), _humanise(j.get("contract_details"))),
        company_name=A._first_name(jobs, "organization_name"))


# ── Pinpoint (pinpointhq.com) ───────────────────────────────────────────────

_PINPOINT_SLUG = re.compile(r"^[a-z0-9][a-z0-9-]*$")
# A posting's body comes in up to four sections, each but the first under a
# heading the tenant chose; the board shows them in this order.
_PINPOINT_SECTIONS = (("description", ""),
                      ("key_responsibilities", "key_responsibilities_header"),
                      ("skills_knowledge_expertise", "skills_knowledge_expertise_header"),
                      ("benefits", "benefits_header"))


def _pinpoint_body(j: dict[str, Any]) -> str:
    parts: list[str] = []
    for field, header in _PINPOINT_SECTIONS:
        if not j.get(field):
            continue
        if header and j.get(header):
            parts.append(f"<h3>{html.escape(str(j[header]))}</h3>")
        parts.append(str(j[field]))
    return "".join(parts)


def _pinpoint_location(j: dict[str, Any]) -> str:
    """City and region, which locate the posting; `name` is the tenant's own
    label for the office ("Tremont Library", "Tilbury 1") and only a fallback.
    Tenants often fill both fields with one place ("Portugal", "Portugal")."""
    loc = j.get("location") or {}
    city, region = (str(loc.get(k) or "").strip() for k in ("city", "province"))
    place = (A._join_location(city, "" if region.lower() == city.lower() else region)
             or str(loc.get("name") or "").strip())
    if j.get("workplace_type") == "remote" and "remote" not in place.lower():
        place = A._join_location(place, "Remote")
    return place


def scrape_pinpoint(slug: str, keywords: str, location: str, max_jobs: int) -> list[dict[str, Any]]:
    """A Pinpoint board: the whole board in one response, revalidated.

    The feed carries no posting date -- only each posting's own page does,
    which would be a request per posting -- so merge_data treats the platform
    as dateless, as it does Manatal. It names no employer either; that comes
    from the board's page, through company_names.
    """
    board = slug.strip().lower()
    if not _PINPOINT_SLUG.match(board) or A._is_dead(A.PINPOINT, slug):
        return []
    data = A._fetch_board_json(A.PINPOINT, slug, f"https://{board}.pinpointhq.com/postings.json",
                               revalidate=True, expect=dict)
    return A._board_rows(
        A.PINPOINT, slug, (data or {}).get("data"), keywords, location,
        max_jobs if max_jobs > 0 else 10_000,
        lambda j: (j.get("title"), _pinpoint_location(j), j.get("url"), "",
                   _lazy_text(_pinpoint_body(j)),
                   j.get("employment_type_text") or _humanise(j.get("employment_type"))))


# ── Taleo Enterprise (<tenant>.taleo.net/careersection/<section>) ────────────

TALEO_PAGE_SIZE = 25  # fixed by the API
TALEO_MAX_PAGES = 4
# A board with no readable date column cannot stop on age, so it reads only
# its newest postings (sorted by posting date even where the page offers no
# such sort, measured on four tenants) and leaves the rest to later cycles.
TALEO_UNDATED_PAGES = 2
# The search answers 200 with an empty body unless the caller names a time
# zone; a fixed one keeps a tenant's date column in one rendering run to run.
_TALEO_HEADERS = {"tz": "GMT+00:00"}
# "hyatt/10880": the tenant subdomain and the career section, whose case is
# the tenant's own ("Lateral", "ex", "cu_career_teach").
_TALEO_SLUG = re.compile(r"^([a-z0-9][a-z0-9-]*)/([A-Za-z0-9][A-Za-z0-9_.+-]*)$")
_TALEO_PORTAL = re.compile(r"portal=(\d+)")
_TALEO_HISTORY = re.compile(r'id="initialHistory"[^>]*value="([^"]*)"')
# A section with no portal is gone for good only past this many such answers
# in a process, or while they are no more than the sections that answered.
# Sampled, 11 of 30 harvested sections had no portal; a fleet-wide run of them
# is Taleo serving something else -- a maintenance window shows every section
# the same page a missing one gets -- which must not dead-mark every board.
TALEO_ABSENT_FLOOR = 10
# Formats a tenant's date column was seen in ("Oct 18, 2026", "11/Nov/2026"),
# plus the numeric ones, which are read only where a column proves its order.
_TALEO_DATE_FORMATS = ("%b %d, %Y", "%B %d, %Y", "%d/%b/%Y", "%d-%b-%Y", "%d %b %Y",
                       "%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%d.%m.%Y")


class TaleoPortals:
    """Each section's portal id, read once per process from its search page.

    The search API is addressed by a numeric portal that only the section's
    own page names. Verdicts that are kept: the id, and "absent" (404/410, a
    redirect off taleo.net, or a page with no portal), which the scraper
    dead-marks while such verdicts stay a minority. A failed or refused read is
    asked again next time.

    No portal is either a legacy template (mcps, cookcountyil), which this
    cannot read, or Taleo's "Career Section Unavailable" page. That page is
    not a pause: measured 2026-10-19 it is byte-identical for a section that
    never existed (hdr/nosuchsection), so it is what a retired section serves.

    Also remembers each tenant's first search page per section, because one
    tenant often lists the same postings under several sections (hyatt's
    goazc and 10880 both carry 2,057); the second such section is skipped.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._known: dict[str, tuple[str, str]] = {}
        self._found = 0
        self._absent = 0
        self._boards: dict[str, dict[tuple, str]] = {}

    def clear(self) -> None:
        with self._lock:
            self._known.clear()
            self._boards.clear()
            self._found = self._absent = 0

    def lookup(self, host: str, section: str) -> str | None:
        """The portal id, or None when there is none to use this process."""
        slug = f"{host}/{section}"
        with self._lock:
            if slug in self._known:
                portal, _ = self._known[slug]
                return portal or None
        portal, verdict = self._discover(host, section)
        if verdict != "retry":
            with self._lock:
                self._known[slug] = (portal, verdict)
                if verdict == "found":
                    self._found += 1
                elif verdict == "absent":
                    self._absent += 1
        return portal or None

    def absent(self, slug: str) -> bool:
        """Whether the section is gone, on evidence trusted enough to mark."""
        with self._lock:
            verdict = self._known.get(slug, ("", ""))[1]
            trusted = self._absent <= max(TALEO_ABSENT_FLOOR, self._found)
            return verdict == "absent" and trusted

    def forget(self, slug: str) -> None:
        """Drop a portal its search did not answer for, to be read afresh."""
        with self._lock:
            self._known.pop(slug, None)

    def duplicate(self, host: str, section: str, fingerprint: tuple) -> bool:
        """Whether another of the tenant's sections just served this page."""
        with self._lock:
            seen = self._boards.setdefault(host, {})
            owner = seen.setdefault(fingerprint, section)
            if len(seen) > 64:  # a fingerprint per section per cycle
                seen.clear()
                seen[fingerprint] = owner
            return owner != section

    @staticmethod
    def _discover(host: str, section: str) -> tuple[str, str]:
        url = f"https://{host}.taleo.net/careersection/{section}/jobsearch.ftl?lang=en"
        try:
            resp = A._http_get(url, headers=A._make_headers({"Accept": "text/html"}),
                               timeout=A.REQUEST_TIMEOUT)
        except Exception:
            return "", "retry"
        if resp.status_code in (404, 410):
            return "", "absent"
        if resp.status_code != 200:
            return "", "retry"
        final = (urlparse(str(getattr(resp, "url", "") or url)).hostname or "").lower()
        if not final.endswith(".taleo.net"):
            return "", "absent"
        text = str(getattr(resp, "text", "") or "")
        portal = _TALEO_PORTAL.search(text)
        if portal:
            return portal.group(1), "found"
        return "", "absent"


TALEO_PORTALS = TaleoPortals()


def _taleo_body(page_no: int) -> dict[str, Any]:
    """One page of the whole board, newest posting first (sort 1, descending)."""
    return {"multilineEnabled": False,
            "sortingSelection": {"sortBySelectionParam": "1", "ascendingSortingOrder": "false"},
            "fieldData": {"fields": {"KEYWORD": "", "LOCATION": ""}, "valid": True},
            "filterSelectionParam": {"searchFilterSelections": []},
            "advancedSearchFiltersSelectionParam": {"searchFilterSelections": []},
            "pageNo": page_no}


def _taleo_cell(row: dict[str, Any], index: Any) -> str:
    cells = row.get("column") or []
    if isinstance(index, int) and 0 <= index < len(cells):
        return str(cells[index] or "").strip()
    return ""


def _taleo_parse(value: str, fmt: str) -> date | None:
    try:
        return datetime.strptime(value, fmt).date()
    except ValueError:
        return None


def _taleo_dating(page: list[dict[str, Any]]) -> tuple[int, str] | None:
    """Which column dates the postings, and in what format, from page one.

    Columns are the tenant's choice and unlabelled. The posting date is the
    column every value of which parses, none in the future (a closing date
    is), and which never rises down a page sorted newest first. A column two
    formats both read differently ("11/12/2026") is no answer at all.
    """
    if not page:
        return None
    first = page[0]
    skip = {first.get("linkedColumn"), *(first.get("locationsColumns") or [])}
    latest = date.today() + timedelta(days=1)
    for index in range(len(first.get("column") or [])):
        if index in skip:
            continue
        values = [v for v in (_taleo_cell(r, index) for r in page) if v]
        readings: dict[str, list[date]] = {}
        for fmt in _TALEO_DATE_FORMATS:
            parsed = [_taleo_parse(v, fmt) for v in values]
            days = [d for d in parsed if d is not None]
            if (values and len(days) == len(parsed) and all(d <= latest for d in days)
                    and all(a >= b for a, b in zip(days, days[1:]))):
                readings[fmt] = days
        if len({tuple(days) for days in readings.values()}) == 1:
            return index, next(iter(readings))
    return None


def _taleo_posted(row: dict[str, Any], dating: tuple[int, str] | None) -> str:
    if dating is None:
        return ""
    day = _taleo_parse(_taleo_cell(row, dating[0]), dating[1])
    return day.isoformat() if day else ""


def _taleo_place(raw: str) -> str:
    """"US-TX-San Antonio" as "San Antonio, TX, US"; anything else as given.

    Taleo writes a location as its hierarchy, widest first, joined by "-".
    Only a string that opens on a country or a US/Canadian region is turned
    round: a city may contain the separator ("North Carolina-Winston-Salem"),
    and tenants also use free text ("LAS VEGAS-HRU HUMAN RESOURCES UNIT").
    """
    parts = [p.strip() for p in raw.split("-")]
    head = parts[0]
    if len(parts) < 2 or not all(parts):
        return raw.strip()
    if head.lower() in COUNTRY_ALIASES or (len(parts) > 2 and re.fullmatch(r"[A-Z]{2}", head)):
        if len(parts) > 2:
            return A._join_location("-".join(parts[2:]), parts[1], head)
        return A._join_location(parts[1], head)
    if head.lower() in A._REGION_NAME_TO_CODE or head in A._REGION_NAME_TO_CODE.values():
        return A._join_location("-".join(parts[1:]), head)
    return raw.strip()


def _taleo_location(row: dict[str, Any]) -> str:
    """Up to three places from the row's location columns, each a JSON list."""
    places: list[str] = []
    for index in row.get("locationsColumns") or []:
        cell = _taleo_cell(row, index)
        try:
            listed = json.loads(cell)
        except ValueError:
            listed = [cell]
        for place in listed if isinstance(listed, list) else [cell]:
            text = _taleo_place(str(place or ""))
            if text and text not in places:
                places.append(text)
    return "; ".join(places[:3])


def _taleo_detail_text(page: str) -> str:
    """The posting body from a jobdetail page.

    The page renders it from a hidden field of "!|!"-separated values; the
    rich-text ones (description, the tenant's extra sections) start "!*!"
    and are URL-encoded HTML with colons escaped.
    """
    found = _TALEO_HISTORY.search(page or "")
    if not found:
        return ""
    sections: list[str] = []
    for part in html.unescape(found.group(1)).split("!|!"):
        if part.startswith("!*!"):
            text = unquote(part[3:]).replace("\\:", ":").strip()
            if text and text not in sections:
                sections.append(text)
    return A._html_to_text("\n".join(sections))


def _taleo_description(url: str) -> str:
    """Read only for postings the archive lacks. A plain GET: a posting's 404
    says nothing about the board, which its search already proved."""
    if _out_of_time(A.TALEO):
        return ""
    page = _plain_get(url)
    return _taleo_detail_text(page[1]) if page and page[0] == 200 else ""


def _taleo_section(slug: str) -> tuple[str, str, str] | None:
    """(host, section, portal) for a section worth searching, dead-marking
    one whose page said it has no board."""
    match = _TALEO_SLUG.match(slug)
    if not match or A._is_dead(A.TALEO, slug):
        return None
    if A.platform_is_refusing(A.TALEO) or A.platform_is_expired(A.TALEO):
        return None
    host, section = match.groups()
    portal = TALEO_PORTALS.lookup(host, section)
    if portal is None:
        if TALEO_PORTALS.absent(slug):
            A._mark_dead(A.TALEO, slug)
        return None
    return host, section, portal


def scrape_taleo(slug: str, keywords: str, location: str, max_jobs: int) -> list[dict[str, Any]]:
    """A Taleo Enterprise career section, by "<tenant>/<section>".

    The search names no employer and its page's title is "Job Search", so a
    row's company is the tenant subdomain.
    """
    found = _taleo_section(slug)
    if found is None:
        return []
    host, section, portal = found
    api =f"https://{host}.taleo.net/careersection/rest/jobboard/searchjobs?lang=en&portal={portal}"
    detail = f"https://{host}.taleo.net/careersection/{section}/jobdetail.ftl?lang=en&job="
    wanted = max_jobs if max_jobs > 0 else 10_000
    cutoff = _cutoff()
    dating: tuple[int, str] | None = None
    rows: list[dict[str, Any]] = []
    seen = 0

    def posted_of(r: dict[str, Any]) -> str:
        return _taleo_posted(r, dating)

    def shape(r: dict[str, Any]) -> tuple:
        url = f"{detail}{r.get('jobId')}" if r.get("jobId") else ""
        return (_taleo_cell(r, r.get("linkedColumn")), _taleo_location(r), url, posted_of(r),
                (lambda: _taleo_description(url)) if url else "")

    for page_no in range(TALEO_MAX_PAGES):
        if page_no and _out_of_time(A.TALEO):
            break
        data = A._fetch_board_json(A.TALEO, slug, api, expect=dict, body=_taleo_body(page_no + 1),
                                   may_mark_dead=page_no == 0, extra_headers=_TALEO_HEADERS)
        page = [r for r in (data or {}).get("requisitionList") or [] if isinstance(r, dict)]
        if not page:
            if data is None and page_no == 0:
                TALEO_PORTALS.forget(slug)
            break
        total = int(((data or {}).get("pagingData") or {}).get("totalCount") or 0)
        if page_no == 0:
            fingerprint = (total, *(str(r.get("jobId")) for r in page[:5]))
            if TALEO_PORTALS.duplicate(host, section, fingerprint):
                return []
            dating = _taleo_dating(page)
        rows.extend(A._board_rows(A.TALEO, slug, _in_window(page, posted_of, cutoff),
                                  keywords, location, wanted, shape, company=host))
        seen += len(page)
        if seen >= total or len(page) < TALEO_PAGE_SIZE or len(rows) >= wanted:
            break
        if dating is None and page_no + 1 >= TALEO_UNDATED_PAGES:
            break
        if _is_stale(posted_of(page[-1]), cutoff) and _newest_first(page, posted_of):
            break
    return rows[:wanted]


# ── Avature (<tenant>.avature.net/<portal>) ──────────────────────────────────

# "bloomberg/careers": the tenant subdomain and the portal, whose case is the
# tenant's own ("CareersDe", "GOVCACareers"). A locale ("en_US/careers") is no
# part of it: the bare portal redirects to the tenant's default locale.
_AVATURE_SLUG = re.compile(r"^([a-z0-9][a-z0-9-]*)/([A-Za-z0-9][A-Za-z0-9_-]*)$")
# Avature's staging copies of a tenant (sandboxbnc, uatashfieldhealthcare),
# the only ones seen among 80 harvested tenants.
_AVATURE_STAGING = re.compile(r"^(?:sandbox|uat)")
# The listing is HTML only. Its RSS feed always serves the same 20 oldest
# postings, whatever it is asked, and the sort fields are per-tenant hidden
# values. A page holds a tenant-fixed number of rows (5 to 25) and ignores
# any page-size parameter, so page one's length is the page size.
#
# Order is the tenant's choice too: bloomberg and cicor list newest first,
# transcom and nva in no order. So every cycle reads the top of the board
# until a page holds nothing this process has seen (at most
# AVATURE_TOP_PAGES), then AVATURE_WINDOW_PAGES further pages from where the
# last cycle stopped, wrapping at the end -- every posting is reached in time
# on a board in no order, and a newest-first one costs a page a cycle.
AVATURE_TOP_PAGES = 4
AVATURE_WINDOW_PAGES = 2
_AVATURE_LINK = re.compile(r'<a\b[^>]*?\bhref="([^"]*?/JobDetail/[^"/?#]*/(\d+))(?:[?#][^"]*)?"'
                           r'[^>]*>(.*?)</a>', re.S | re.I)
# Where a page landed when it is not a board: an internal or referral portal
# signs in on the tenant (/Login) or at the employer's identity provider.
_AVATURE_SIGN_IN = re.compile(r"/(?:login|idp|sso)\b", re.I)
# IBM's and Delta's tenants answer 202 with an empty page: a bot wall.
_AVATURE_REFUSALS = frozenset({202, *A._REFUSAL_STATUSES})
_AVATURE_DAY = re.compile(r"\b(\d{1,2}-[A-Z][a-z]{2}-\d{4})\b")
_AVATURE_PLACE_CLASS = re.compile(r'class="[^"]*\b(?:list-item-location|locationText)\b')
_AVATURE_COUNTRY_CLASS = re.compile(r'class="[^"]*\blist-item-country\b')
_AVATURE_LABEL = re.compile(r"([^:]{2,30}):\s*(.*)")
# A row's labelled place, as the templates measured name it: the parts of an
# address, else one field for the whole place.
_AVATURE_ADDRESS = ("city", "state/province", "state", "country")
_AVATURE_PLACE = ("location", "location(s)", "work location", "primary location")
_AVATURE_SITE_NAME = re.compile(r'<meta[^>]+property="og:site_name"[^>]+content="([^"]*)"', re.I)
# Two patterns, tried in turn: as one alternation the <body> that opens before
# any <main> would always be the leftmost match.
_AVATURE_MAIN = re.compile(r"<main\b.*?</main>", re.S | re.I)
_AVATURE_BODY = re.compile(r"<body\b.*?</body>", re.S | re.I)
_AVATURE_CHROME = re.compile(r"<(script|style|nav|header|footer|form)\b.*?</\1>", re.S | re.I)


class AvatureBoards:
    """Each board's posting ids read this process, and the page its rotating
    window resumes from. Ids are per tenant, never reused, so an id once
    read says nothing on its page is new."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seen: dict[str, set[str]] = {}
        self._cursor: dict[str, int] = {}

    def clear(self) -> None:
        with self._lock:
            self._seen.clear()
            self._cursor.clear()

    def unseen(self, slug: str, ids: set[str]) -> bool:
        with self._lock:
            return not ids <= self._seen.get(slug, set())

    def note(self, slug: str, ids: set[str]) -> None:
        with self._lock:
            self._seen.setdefault(slug, set()).update(ids)

    def cursor(self, slug: str) -> int:
        with self._lock:
            return self._cursor.get(slug, 1)

    def resume_at(self, slug: str, page_no: int) -> None:
        with self._lock:
            self._cursor[slug] = page_no


AVATURE_BOARDS = AvatureBoards()


def _avature_get(slug: str, url: str, may_mark_dead: bool) -> tuple[str, str] | None:
    """(final URL, HTML) of one listing page, empty for a 404; None when it
    did not answer or landed somewhere other than a search.

    Its own fetch rather than _fetch_board_html, because what decides a board
    is where the page landed. A custom domain is still the board (transcom's
    is apply.careers.transcom.com), so the host is no evidence; a page that
    is not a search is. A sign-in redirect is a portal with no public board
    and is marked dead; anything else off the search is left unmarked.
    """
    if A.platform_is_refusing(A.AVATURE) or A.platform_is_expired(A.AVATURE):
        return None
    headers = A._make_headers({"Accept": "text/html"})
    for attempt in range(3):
        try:
            resp = A._http_get(url, headers=headers, timeout=A.REQUEST_TIMEOUT)
        except Exception:
            return None
        status = resp.status_code
        if status in (200, 404, 410):
            A._note_board_answered(A.AVATURE)
        if status == 200:
            final = str(getattr(resp, "url", "") or url)
            path = urlparse(final).path
            if "/SearchJobs" in path:
                A._mark_alive(A.AVATURE, slug)
                return final, str(getattr(resp, "text", "") or "")
            if may_mark_dead and _AVATURE_SIGN_IN.search(path):
                A._mark_dead(A.AVATURE, slug)
            return None
        if status in (404, 410):
            if may_mark_dead:
                A._mark_dead(A.AVATURE, slug)
            # An answer, unlike a failure: an empty page, so a window that
            # reaches one wraps rather than asking for it every cycle.
            return url, ""
        if status in _AVATURE_REFUSALS and A._note_board_refused(A.AVATURE):
            print(f"[ats] {A.AVATURE}: {A._REFUSAL_TRIP} consecutive refusals "
                  f"(HTTP {status}) and no successful request — "
                  "stopping this platform for the rest of the cycle")
            return None
        if (status in (429, 503, 502) and attempt < 2
                and not A.platform_is_refusing(A.AVATURE)
                and not A.platform_is_expired(A.AVATURE)):
            A.time.sleep(A.retry_backoff_delay(attempt))
            continue
        return None
    return None


def _avature_pieces(fragment: str) -> list[str]:
    """The text of each element in *fragment*, in order, blanks dropped."""
    pieces = (" ".join(html.unescape(p).split()) for p in re.split(r"<[^>]+>", fragment))
    return [p for p in pieces if p]


def _avature_classed(segment: str, pattern: re.Pattern[str]) -> str:
    """The first text after the element *pattern* names, which is its own
    (an icon before the text is an empty element)."""
    found = pattern.search(segment)
    if not found:
        return ""
    pieces = _avature_pieces(segment[segment.find(">", found.end()) + 1:][:1000])
    return pieces[0] if pieces else ""


def _avature_labelled(pieces: list[str]) -> str:
    """The place from "City: | Bristol | Country: | United Kingdom", or from
    "City: Remote - USA." with label and value in one element."""
    fields: dict[str, str] = {}
    for index, piece in enumerate(pieces):
        match = _AVATURE_LABEL.fullmatch(piece)
        if not match:
            continue
        label = match.group(1).strip().lower()
        value = match.group(2).strip()
        if not value and index + 1 < len(pieces):
            value = pieces[index + 1]
        fields.setdefault(label, value.rstrip(". "))
    address: list[str] = []
    for label in _AVATURE_ADDRESS:
        part = fields.get(label, "")
        if part and part not in address:
            address.append(part)
    if address:
        return A._join_location(*address)
    return next((fields[label] for label in _AVATURE_PLACE if fields.get(label)), "")


def _avature_location(segment: str, pieces: list[str]) -> str:
    place = _avature_classed(segment, _AVATURE_PLACE_CLASS)
    if place:
        country = _avature_classed(segment, _AVATURE_COUNTRY_CLASS)
        return A._join_location(place, country if country not in place else "")
    return _avature_labelled(pieces)


def _avature_posted(pieces: list[str]) -> str:
    """The row's "14-Oct-2026", the one date format templates were seen to
    print unambiguously; "10/19/2026" could be either way round."""
    latest = date.today() + timedelta(days=1)
    for found in _AVATURE_DAY.finditer(" ".join(pieces)):
        day = _taleo_parse(found.group(1), "%d-%b-%Y")
        if day and day <= latest:
            return day.isoformat()
    return ""


def _avature_listings(page: str, final_url: str) -> list[dict[str, str]]:
    """One row per posting the page links to.

    A row is the markup from its posting's first link to the next posting's;
    its title is its first link with text (the others are "Apply" or "Ver
    detalles"). The last row ends where the longest other one would, so the
    page's footer is not read as part of it.
    """
    firsts: dict[str, re.Match[str]] = {}
    titles: dict[str, str] = {}
    for link in _AVATURE_LINK.finditer(page or ""):
        job_id = link.group(2)
        firsts.setdefault(job_id, link)
        text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", link.group(3))).split())
        if text and not titles.get(job_id):
            titles[job_id] = text
    starts = [link.start() for link in firsts.values()]
    spans = [b - a for a, b in zip(starts, starts[1:])]
    rows: list[dict[str, str]] = []
    for index, (job_id, link) in enumerate(firsts.items()):
        end = starts[index + 1] if index + 1 < len(starts) else link.start() + max(spans, default=6000)
        segment = page[link.start():end]
        pieces = _avature_pieces(segment)
        rows.append({"id": job_id, "title": titles.get(job_id, ""),
                     "url": urljoin(final_url, html.unescape(link.group(1))),
                     "location": _avature_location(segment, pieces),
                     "posted": _avature_posted(pieces)})
    return rows


def _avature_name(page: str) -> str:
    """The employer as the board names it; the cleaner strips "Job Search |"."""
    found = _AVATURE_SITE_NAME.search(page or "")
    return html.unescape(found.group(1)).strip() if found else A.page_title(page)


def _avature_detail_text(page: str) -> str:
    """A posting page's body: its <main>, less scripts, menus and forms.
    Templates share no description field (bloomberg's is rich text, cicor's
    a run of labelled fields, nva's its own markup), but all but one put the
    posting, and only the posting, in <main>; that one gets its <body>."""
    found = _AVATURE_MAIN.search(page or "") or _AVATURE_BODY.search(page or "")
    return A._html_to_text(_AVATURE_CHROME.sub(" ", found.group(0))) if found else ""


def _avature_description(url: str) -> str:
    """Read only for postings the archive lacks; a plain GET, as Taleo's."""
    if _out_of_time(A.AVATURE):
        return ""
    page = _plain_get(url)
    return _avature_detail_text(page[1]) if page and page[0] == 200 else ""


def _avature_walk(slug: str, search: str, size: int, read: set[str]) -> list[list[dict[str, str]]]:
    """Pages past the first: the top walk, then the rotating window.

    A page whose ids were all read already this cycle is the end of the
    board as surely as a short or empty one (a board that wraps past its end
    would otherwise be read twice), and either sends the window back to page
    one. A page that failed leaves the window where it was.
    """
    pages: list[list[dict[str, str]]] = []

    def fetch(page_no: int) -> list[dict[str, str]] | None:
        if _out_of_time(A.AVATURE):
            return None
        got = _avature_get(slug, f"{search}?jobOffset={page_no * size}", may_mark_dead=False)
        if got is None:
            return None
        rows = _avature_listings(got[1], got[0])
        ids = {r["id"] for r in rows}
        if not ids or ids <= read:
            return []
        read.update(ids)
        pages.append(rows)
        return rows

    page_no, fresh = 1, AVATURE_BOARDS.unseen(slug, read)
    while fresh and page_no < AVATURE_TOP_PAGES:
        rows = fetch(page_no)
        if rows is None:
            return pages
        if len(rows) < size:
            return pages
        fresh = AVATURE_BOARDS.unseen(slug, {r["id"] for r in rows})
        page_no += 1
    start = max(AVATURE_BOARDS.cursor(slug), page_no)
    for page_no in range(start, start + AVATURE_WINDOW_PAGES):
        rows = fetch(page_no)
        if rows is None:
            AVATURE_BOARDS.resume_at(slug, page_no)
            return pages
        if len(rows) < size:
            AVATURE_BOARDS.resume_at(slug, 1)
            return pages
    AVATURE_BOARDS.resume_at(slug, start + AVATURE_WINDOW_PAGES)
    return pages


def scrape_avature(slug: str, keywords: str, location: str, max_jobs: int) -> list[dict[str, Any]]:
    """An Avature career portal, by "<tenant>/<portal>".

    Only some templates print a date, so most rows are undated; merge_data
    archives Avature's on first sight. A row's company is the tenant.
    """
    match = _AVATURE_SLUG.match(slug)
    if not match or _AVATURE_STAGING.match(match.group(1)) or A._is_dead(A.AVATURE, slug):
        return []
    host, portal = match.groups()
    got = _avature_get(slug, f"https://{host}.avature.net/{portal}/SearchJobs/", may_mark_dead=True)
    if got is None:
        return []
    final, page = got
    first = _avature_listings(page, final)
    if not first:
        return []
    read = {r["id"] for r in first}
    search = final.split("?", 1)[0].split("#", 1)[0]
    pages = [first, *_avature_walk(slug, search, len(first), read)]
    AVATURE_BOARDS.note(slug, read)
    listed: dict[str, dict[str, str]] = {}
    for row in (r for rows in pages for r in rows):
        listed.setdefault(row["id"], row)
    wanted = max_jobs if max_jobs > 0 else 10_000
    return A._board_rows(
        A.AVATURE, slug, _in_window(listed.values(), lambda r: r["posted"], _cutoff()),
        keywords, location, wanted,
        lambda r: (r["title"], r["location"], r["url"], r["posted"],
                   lambda: _avature_description(r["url"])),
        company=host, company_name=_avature_name(page))


SCRAPERS: dict[str, Callable[[str, str, str, int], list[dict[str, Any]]]] = {
    A.UKG: scrape_ukg,
    A.ADP: scrape_adp,
    A.EIGHTFOLD: scrape_eightfold,
    A.AMAZON: scrape_amazon,
    A.GEM: scrape_gem,
    A.MANATAL: scrape_manatal,
    A.PINPOINT: scrape_pinpoint,
    A.TALEO: scrape_taleo,
    A.AVATURE: scrape_avature,
}

A._SCRAPERS.update(SCRAPERS)
