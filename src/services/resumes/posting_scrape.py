"""Fetching one job posting's text: per-board direct APIs first, then board
search, then the browser.

Moved out of listing.py unchanged (2026-11-13) so the resume pipeline module
holds the pipeline. listing re-exports the names its callers import.
"""

from __future__ import annotations

import html
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import parse_qs, urlparse

import requests
from bs4 import BeautifulSoup
from config import load_env

from .. import (
    compact_job_description,
    job_site_from_url,
    scrape_job_descriptions_from_all_sites,
    scrape_jobs_from_board_url,
)
from .. import browser_service

# rebuilt_app/.resume_cache, the root listing.STRUCTURED_CACHE_ROOT names.
_CACHE_ROOT = Path(__file__).resolve().parents[3] / ".resume_cache"

# One JSON line per scrape attempt recording which fallback rung rescued it
# (or that all rungs failed) — watch this for silent endpoint rot the way
# structured_builds.jsonl is watched for provider degradation.
SCRAPE_TELEMETRY_PATH = _CACHE_ROOT / "scrape_events.jsonl"


SPACE_PATTERN = re.compile(r"\s+")
TITLE_PREFIX_PATTERN = re.compile(r"^\[[^\]]+\]\s*")
URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)
DESCRIPTION_HINT_PATTERN = re.compile(
    r"responsib|qualif|requirement|what you|about (the )?role|skills|experience",
    re.IGNORECASE,
)


INDEED_GRAPHQL_ENDPOINTS = (
    "https://apis.indeed.com/graphql",
    "https://www.indeed.com/graphql",
)


@dataclass(slots=True)
class ScrapedJobPosting:
    title: str
    company: str | None
    location: str | None
    description: str
    highlights: list[str]
    source_url: str


def normalize_space(text: str) -> str:
    return SPACE_PATTERN.sub(" ", text).strip()


def clean_title(raw_title: str) -> str:
    title = TITLE_PREFIX_PATTERN.sub("", raw_title).strip()
    return title or raw_title.strip() or "Target Role"


def extract_first_url(text: str) -> str | None:
    match = URL_PATTERN.search(text)
    if match is None:
        return None
    return match.group(0).rstrip(")],.>")


def extract_message_lines(message_content: str) -> list[str]:
    return [line.strip() for line in message_content.splitlines() if line.strip()]


# Errors that typically mean "transient network/TLS hiccup" (including the
# JA3/TLS-fingerprint connection resets some job boards use for bot
# detection) rather than a hard, permanent block — worth a couple of quick
# retries before falling through to the next scraping strategy.
_TRANSIENT_REQUEST_EXCEPTIONS = (
    requests.exceptions.SSLError,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
)


def _get_with_retry(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: int,
    max_attempts: int = 3,
    backoff_seconds: float = 0.6,
) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return requests.get(url, headers=headers, timeout=timeout)
        except _TRANSIENT_REQUEST_EXCEPTIONS as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                time.sleep(backoff_seconds * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _post_with_retry(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    json_payload: Any = None,
    timeout: int,
    max_attempts: int = 3,
    backoff_seconds: float = 0.6,
) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return requests.post(url, headers=headers, json=json_payload, timeout=timeout)
        except _TRANSIENT_REQUEST_EXCEPTIONS as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                time.sleep(backoff_seconds * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _parse_company_from_soup(soup: BeautifulSoup) -> str | None:
    selectors = [
        "meta[property='og:site_name']",
        "meta[name='application-name']",
        "meta[name='twitter:site']",
    ]
    for selector in selectors:
        node = soup.select_one(selector)
        if not node:
            continue
        value = str(node.get("content") or "").strip()
        if value:
            return value.lstrip("@")
    return None


def _parse_location_from_text(description: str) -> str | None:
    for line in description.split("\n"):
        lowered = line.lower()
        if "location" not in lowered:
            continue
        _, _, suffix = line.partition(":")
        candidate = normalize_space(suffix or line)
        if candidate:
            return candidate[:120]
    return None


def _visible_text_from_soup(soup: BeautifulSoup) -> str:
    for node in soup(["script", "style", "noscript", "svg", "footer", "nav"]):
        node.extract()
    scope = soup.select_one("main") or soup.select_one("article") or soup.body or soup
    lines = [normalize_space(line) for line in scope.get_text("\n", strip=True).splitlines()]
    return "\n".join(line for line in lines if line)


HIGHLIGHT_MIN_CHARS = 35
HIGHLIGHT_MAX_CHARS = 260


#: Structure that survives whitespace collapse, in the order it is trusted.
#: List glyphs are unambiguous; a sentence end followed by a capital is next;
#: a spaced dash is the weakest and runs last so it only splits what is left.
#: The sentence rule requires a letter or ")" before the stop so that version
#: numbers and "3.5 years" are not boundaries.
_HIGHLIGHT_GLYPHS = re.compile(r"[•▪‣●·◦⁃∙]+")
_HIGHLIGHT_SENTENCE = re.compile(r"(?<=[a-zA-Z)][.!?])\s+(?=[A-Z])")
_HIGHLIGHT_DASH = re.compile(r"\s[-–—]\s")


def _segment_collapsed_text(raw_text: str) -> list[str]:
    """Recover line-ish pieces from text whose line breaks were collapsed.

    Every ATS scraper below builds its detail text as
    `normalize_space(soup.get_text("\\n", strip=True))`. `get_text("\\n")`
    creates the newlines and `normalize_space` — `re.sub(r"\\s+", " ")` — then
    collapses every one of them back into a space. Measured on the archive,
    **97.2% of postings arrive as a single unbroken line**, and a 4,000-char
    line clears neither the 35 nor the 260 bound, so `_extract_highlights`
    returned nothing for 96.2% of them.

    HTML entities are unescaped first, and not only for tidiness: `&amp;` and
    `&nbsp;` end in a semicolon, which the sentence rule would read as a
    boundary — that split "Required Skills &amp;" from "Abilities): 5+ years
    experience..." in testing.
    """
    pieces = [html.unescape(raw_text)]
    for splitter in (_HIGHLIGHT_GLYPHS, _HIGHLIGHT_SENTENCE, _HIGHLIGHT_DASH):
        pieces = [part for piece in pieces for part in splitter.split(piece)]
    return [normalize_space(piece) for piece in pieces]


def _extract_highlights(raw_text: str, limit: int = 10) -> list[str]:
    """Requirement-shaped lines from a posting, for the resume prompt.

    These are a prompt input — `build_structured_prompt` renders them and falls
    back to the literal "- (none parsed)" — so a posting that yields none hands
    the model an unstructured blob and no requirements list.
    """
    highlights = _collect_highlights(raw_text.split("\n"), limit)
    if highlights:
        return highlights
    # Only when the structured pass found NOTHING. Segmentation is a recovery
    # path for text that lost its line breaks, never a second opinion about
    # text that still has them: an early return here is what guarantees every
    # posting that works today keeps its exact highlights.
    return _collect_highlights(_segment_collapsed_text(raw_text), limit)


def _collect_highlights(lines: Iterable[str], limit: int) -> list[str]:
    seen: set[str] = set()
    highlights: list[str] = []
    for line in lines:
        candidate = normalize_space(line)
        if len(candidate) < HIGHLIGHT_MIN_CHARS or len(candidate) > HIGHLIGHT_MAX_CHARS:
            continue
        if not DESCRIPTION_HINT_PATTERN.search(candidate):
            continue
        key = candidate.lower()
        if key in seen:
            continue
        seen.add(key)
        highlights.append(candidate)
        if len(highlights) >= limit:
            break
    return highlights


def _extract_indeed_job_key(posting_url: str) -> str | None:
    parsed = urlparse(posting_url)
    query = parse_qs(parsed.query or "")
    for key in ("jk", "vjk", "jobKey"):
        values = query.get(key)
        if not values:
            continue
        candidate = normalize_space(values[0])
        if candidate:
            return candidate
    return None


def _find_first_text(payload: Any, keys: set[str]) -> str | None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in keys and isinstance(value, str):
                candidate = normalize_space(value)
                if candidate:
                    return candidate
            nested = _find_first_text(value, keys)
            if nested:
                return nested
    elif isinstance(payload, list):
        for item in payload:
            nested = _find_first_text(item, keys)
            if nested:
                return nested
    return None


def _read_dotenv_value(*keys: str) -> str:
    env_path = Path(__file__).resolve().parents[3] / ".env"
    env_values = load_env(env_path)
    for key in keys:
        value = normalize_space(str(env_values.get(key) or ""))
        if value:
            return value
    return ""


def _scrape_indeed_job_posting_with_graphql(
    posting_url: str,
    timeout_seconds: int,
    user_agent: str,
) -> ScrapedJobPosting | None:
    job_key = _extract_indeed_job_key(posting_url)
    if not job_key:
        return None

    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Origin": "https://www.indeed.com",
        "Referer": posting_url,
        "User-Agent": user_agent,
    }
    indeed_api_key = normalize_space(
        os.getenv("INDEED_GRAPHQL_API_KEY")
        or os.getenv("INDEED_API_KEY")
        or _read_dotenv_value("INDEED_GRAPHQL_API_KEY", "INDEED_API_KEY")
    )
    if indeed_api_key:
        headers["x-api-key"] = indeed_api_key
        headers["Indeed-Api-Key"] = indeed_api_key
    indeed_bearer_token = normalize_space(
        os.getenv("INDEED_GRAPHQL_BEARER") or _read_dotenv_value("INDEED_GRAPHQL_BEARER")
    )
    if indeed_bearer_token:
        headers["Authorization"] = f"Bearer {indeed_bearer_token}"

    # Best-effort GraphQL probes against common Indeed endpoints.
    payloads: list[dict[str, Any]] = [
        {
            "operationName": "JobDataQuery",
            "query": (
                "query JobDataQuery($jobKeys:[ID!]){"
                "jobData(input:{jobKeys:$jobKeys}){"
                "results{job{title sourceEmployerName url location{city postalCode} description{text html}}}"
                "}"
                "}"
            ),
            "variables": {"jobKeys": [job_key]},
        },
    ]

    for endpoint in INDEED_GRAPHQL_ENDPOINTS:
        for payload in payloads:
            try:
                response = _post_with_retry(
                    endpoint,
                    headers=headers,
                    json_payload=payload,
                    timeout=max(5, int(timeout_seconds)),
                )
                response.raise_for_status()
                data = response.json()
            except (requests.RequestException, ValueError):
                continue

            graphql_data = data.get("data") if isinstance(data, dict) else None
            if not isinstance(graphql_data, dict):
                continue

            title: str | None = None
            company: str | None = None
            location: str | None = None
            detail_text: str | None = None

            results = None
            job_data = graphql_data.get("jobData") if isinstance(graphql_data, dict) else None
            if isinstance(job_data, dict):
                results = job_data.get("results")
            if isinstance(results, list) and results:
                first_result = results[0]
                job = first_result.get("job") if isinstance(first_result, dict) else None
                if isinstance(job, dict):
                    title = normalize_space(str(job.get("title") or "")) or None
                    company = normalize_space(str(job.get("sourceEmployerName") or "")) or None
                    job_location = _got if isinstance(_got := job.get("location"), dict) else None
                    if isinstance(job_location, dict):
                        city = normalize_space(str(job_location.get("city") or ""))
                        postal = normalize_space(str(job_location.get("postalCode") or ""))
                        location = normalize_space(", ".join(part for part in (city, postal) if part)) or None
                    job_description = _got if isinstance(_got := job.get("description"), dict) else None
                    if isinstance(job_description, dict):
                        text_value = normalize_space(str(job_description.get("text") or ""))
                        html_value = normalize_space(str(job_description.get("html") or ""))
                        detail_text = text_value or html_value or None

            # Keep generic extraction as a safety net for schema drift.
            title = title or _find_first_text(graphql_data, {"title", "jobTitle"})
            company = company or _find_first_text(graphql_data, {"sourceEmployerName", "company", "employerName"})
            location = location or _find_first_text(graphql_data, {"formattedLocation", "label", "location"})
            detail_text = detail_text or _find_first_text(graphql_data, {"description", "text", "html", "sanitizedHtml"})
            if not detail_text:
                continue

            normalized_title = title or "Job Posting"
            description_raw = compact_job_description(
                posting_url=posting_url,
                title=normalized_title,
                company=company,
                location=location,
                site="indeed",
                detail_text=detail_text,
            )
            highlights = _extract_highlights(detail_text or description_raw)
            if not highlights:
                highlights = [line for line in description_raw.splitlines() if ":" in line][:5]

            return ScrapedJobPosting(
                title=normalized_title,
                company=company,
                location=location,
                description=description_raw,
                highlights=highlights,
                source_url=posting_url,
            )

    return None


LINKEDIN_JOB_ID_PATTERN = re.compile(r"\d{8,12}")


def _extract_linkedin_job_id(posting_url: str) -> str | None:
    parsed = urlparse(posting_url)
    query = parse_qs(parsed.query or "")
    for key in ("currentJobId", "jobId"):
        values = query.get(key)
        if not values:
            continue
        candidate = normalize_space(values[0])
        if candidate.isdigit():
            return candidate

    matches = LINKEDIN_JOB_ID_PATTERN.findall(parsed.path)
    if matches:
        return matches[-1]
    return None


def _scrape_linkedin_job_posting_with_guest_api(
    posting_url: str,
    timeout_seconds: int,
    user_agent: str,
) -> ScrapedJobPosting | None:
    """Fetch a LinkedIn job posting via its public "guest" widget API.

    LinkedIn's normal job pages block plain `requests` clients via TLS/JA3
    fingerprinting (surfaces as SSLError/EOF), but this anonymous endpoint —
    used by LinkedIn itself to render embeddable job cards — serves the same
    title/company/location/description over plain HTTP(S) without a login
    wall or fingerprint check.
    """
    job_id = _extract_linkedin_job_id(posting_url)
    if not job_id:
        return None

    api_url = f"https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{job_id}"
    headers = {
        "User-Agent": user_agent,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": posting_url,
    }
    try:
        response = _get_with_retry(api_url, headers=headers, timeout=max(5, int(timeout_seconds)))
    except requests.RequestException:
        return None
    if response.status_code in RATE_LIMIT_STATUSES:
        raise PostingRateLimitedError(posting_url, response.status_code)
    try:
        response.raise_for_status()
        html_text = response.text
    except requests.RequestException:
        return None

    if not html_text or not html_text.strip():
        return None

    soup = BeautifulSoup(html_text, "html.parser")

    title_node = soup.select_one("h2.top-card-layout__title") or soup.select_one("h2.topcard__title")
    title = normalize_space(title_node.get_text(" ", strip=True)) if title_node else ""

    company_node = soup.select_one("a.topcard__org-name-link")
    company = normalize_space(company_node.get_text(" ", strip=True)) if company_node else None

    location_node = soup.select_one("span.topcard__flavor--bullet")
    location = normalize_space(location_node.get_text(" ", strip=True)) if location_node else None

    description_node = soup.select_one("div.show-more-less-html__markup")
    detail_text = ""
    if description_node is not None:
        for br in description_node.find_all("br"):
            br.replace_with("\n")
        for li in description_node.find_all("li"):
            li.insert(0, "\n")
        raw_lines = description_node.get_text("\n", strip=False).splitlines()
        detail_text = "\n".join(normalize_space(line) for line in raw_lines if normalize_space(line))

    criteria_lines: list[str] = []
    for item in soup.select("li.description__job-criteria-item"):
        header = item.select_one("h3.description__job-criteria-subheader")
        value = item.select_one("span.description__job-criteria-text")
        if header is None or value is None:
            continue
        header_text = normalize_space(header.get_text(" ", strip=True))
        value_text = normalize_space(value.get_text(" ", strip=True))
        if header_text and value_text:
            criteria_lines.append(f"{header_text} {value_text}")

    if not detail_text and not criteria_lines:
        return None

    full_detail_text = "\n".join(([detail_text] if detail_text else []) + criteria_lines)

    normalized_title = title or "Job Posting"
    description_raw = compact_job_description(
        posting_url=posting_url,
        title=normalized_title,
        company=company,
        location=location,
        site="linkedin",
        detail_text=full_detail_text,
    )
    highlights = _extract_highlights(full_detail_text or description_raw)
    if not highlights:
        highlights = [line for line in description_raw.splitlines() if ":" in line][:5]

    return ScrapedJobPosting(
        title=normalized_title,
        company=company,
        location=location,
        description=description_raw,
        highlights=highlights,
        source_url=posting_url,
    )


GREENHOUSE_JOB_PATH_PATTERN = re.compile(r"^/([^/]+)/jobs/(\d+)")


def _extract_greenhouse_job_ref(posting_url: str) -> tuple[str, str] | None:
    parsed = urlparse(posting_url)
    match = GREENHOUSE_JOB_PATH_PATTERN.match(parsed.path)
    if not match:
        return None
    return match.group(1), match.group(2)


def _greenhouse_job_refs(posting_url: str) -> list[tuple[str, str]]:
    """Board/job candidates, including embedded boards (careerpuck, company
    career pages) that only carry ?gh_jid= -- their token is the /job-board/
    segment or the company domain ("observe.ai" -> observe, observeai)."""
    refs = [ref for ref in [_extract_greenhouse_job_ref(posting_url)] if ref]
    parsed = urlparse(posting_url)
    job_id = (parse_qs(parsed.query).get("gh_jid") or [""])[0]
    if job_id.isdigit():
        segments = [part for part in parsed.path.split("/") if part]
        if "job-board" in segments[:-1]:
            refs.append((segments[segments.index("job-board") + 1], job_id))
        labels = [label for label in parsed.netloc.lower().split(".")[:-1] if label not in ("www", "careers", "jobs", "app")]
        refs += [(labels[-1], job_id), ("".join(labels) + parsed.netloc.rsplit(".", 1)[-1], job_id)] if labels else []
    return list(dict.fromkeys(refs))[:4]


def _scrape_greenhouse_job_posting_with_api(
    posting_url: str,
    timeout_seconds: int,
    user_agent: str,
) -> ScrapedJobPosting | None:
    """Fetch a Greenhouse job posting via its public boards API.

    `boards.greenhouse.io` / `job-boards.greenhouse.io` pages are ordinary
    server-rendered HTML and normally work fine with `requests`, but the
    JSON API is the more precise (and marginally more scrape-resistant)
    source, and matches the same "prefer the vendor's public API over
    scraping a rendered page" pattern used for LinkedIn/Indeed.
    """
    headers = {"User-Agent": user_agent, "Accept": "application/json"}
    data = None
    for board_token, job_id in _greenhouse_job_refs(posting_url):
        api_url = f"https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs/{job_id}?content=true"
        try:
            response = _get_with_retry(api_url, headers=headers, timeout=max(5, int(timeout_seconds)))
            response.raise_for_status()
            data = response.json()
            break
        except (requests.RequestException, ValueError):
            continue

    if not isinstance(data, dict):
        return None

    title = normalize_space(str(data.get("title") or "")) or "Job Posting"
    company = normalize_space(str(data.get("company_name") or "")) or None
    location_data = _got if isinstance(_got := data.get("location"), dict) else None
    location = normalize_space(str(location_data.get("name") or "")) if location_data else None
    location = location or None

    content_html = str(data.get("content") or "")
    detail_text = normalize_space(BeautifulSoup(content_html, "html.parser").get_text("\n", strip=True)) if content_html else ""
    if not detail_text:
        return None

    description_raw = compact_job_description(
        posting_url=posting_url,
        title=title,
        company=company,
        location=location,
        site="greenhouse",
        detail_text=detail_text,
    )
    highlights = _extract_highlights(detail_text or description_raw)
    if not highlights:
        highlights = [line for line in description_raw.splitlines() if ":" in line][:5]

    return ScrapedJobPosting(
        title=title,
        company=company,
        location=location,
        description=description_raw,
        highlights=highlights,
        source_url=posting_url,
    )


LEVER_POSTING_PATH_PATTERN = re.compile(r"^/([^/]+)/([0-9a-fA-F-]{16,})")


def _extract_lever_posting_ref(posting_url: str) -> tuple[str, str] | None:
    parsed = urlparse(posting_url)
    match = LEVER_POSTING_PATH_PATTERN.match(parsed.path)
    if not match:
        return None
    return match.group(1), match.group(2)


def _scrape_lever_job_posting_with_api(
    posting_url: str,
    timeout_seconds: int,
    user_agent: str,
) -> ScrapedJobPosting | None:
    """Fetch a Lever job posting via its public postings API (same pattern
    as the Greenhouse/LinkedIn/Indeed direct-API fallbacks)."""
    posting_ref = _extract_lever_posting_ref(posting_url)
    if posting_ref is None:
        return None
    company, posting_id = posting_ref

    api_url = f"https://api.lever.co/v0/postings/{company}/{posting_id}?mode=json"
    headers = {"User-Agent": user_agent, "Accept": "application/json"}
    try:
        response = _get_with_retry(api_url, headers=headers, timeout=max(5, int(timeout_seconds)))
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError):
        return None

    if not isinstance(data, dict):
        return None

    title = normalize_space(str(data.get("text") or "")) or "Job Posting"
    # Lever's postings API has no company-name field; the URL slug is the
    # company identifier, so humanize that instead (same convention used for
    # other ATS slugs in ats_service.py).
    company_name = normalize_space(company.replace("-", " ").replace("_", " ")).title() or None
    categories = _got if isinstance(_got := data.get("categories"), dict) else {}
    location = normalize_space(str(categories.get("location") or "")) or None
    team = normalize_space(str(categories.get("team") or categories.get("department") or ""))

    detail_html = str(data.get("descriptionPlain") or data.get("description") or "")
    detail_text = normalize_space(BeautifulSoup(detail_html, "html.parser").get_text("\n", strip=True)) if "<" in detail_html else normalize_space(detail_html)
    lists = _got if isinstance(_got := data.get("lists"), list) else []
    list_lines: list[str] = []
    if team:
        list_lines.append(f"Team: {team}")
    for section in lists:
        if not isinstance(section, dict):
            continue
        section_title = normalize_space(str(section.get("text") or ""))
        section_content = str(section.get("content") or "")
        section_text = normalize_space(BeautifulSoup(section_content, "html.parser").get_text("\n", strip=True)) if section_content else ""
        if section_title:
            list_lines.append(section_title)
        if section_text:
            list_lines.extend(line for line in section_text.split("\n") if line)

    full_detail_text = "\n".join(([detail_text] if detail_text else []) + list_lines)
    if not full_detail_text:
        return None

    description_raw = compact_job_description(
        posting_url=posting_url,
        title=title,
        company=company_name,
        location=location,
        site="lever",
        detail_text=full_detail_text,
    )
    highlights = _extract_highlights(full_detail_text or description_raw)
    if not highlights:
        highlights = [line for line in description_raw.splitlines() if ":" in line][:5]

    return ScrapedJobPosting(
        title=title,
        company=company_name,
        location=location,
        description=description_raw,
        highlights=highlights,
        source_url=posting_url,
    )


ASHBY_JOB_PATH_PATTERN = re.compile(r"^/([^/]+)/([0-9a-fA-F-]{16,})")


def _extract_ashby_job_ref(posting_url: str) -> tuple[str, str] | None:
    parsed = urlparse(posting_url)
    match = ASHBY_JOB_PATH_PATTERN.match(parsed.path)
    if not match:
        return None
    return match.group(1), match.group(2)


_ASHBY_JOB_POSTING_QUERY = """
query ApiJobPosting($organizationHostedJobsPageName: String!, $jobPostingId: String!) {
  jobPosting(organizationHostedJobsPageName: $organizationHostedJobsPageName, jobPostingId: $jobPostingId) {
    id
    title
    departmentName
    teamNames
    locationName
    employmentType
    descriptionHtml
  }
}
"""


def _scrape_ashby_job_posting_with_api(
    posting_url: str,
    timeout_seconds: int,
    user_agent: str,
) -> ScrapedJobPosting | None:
    """Fetch an Ashby job posting via its public non-user GraphQL API (same
    pattern as the LinkedIn/Greenhouse/Lever direct-API fallbacks)."""
    job_ref = _extract_ashby_job_ref(posting_url)
    if job_ref is None:
        return None
    slug, job_id = job_ref

    payload = {
        "operationName": "ApiJobPosting",
        "variables": {"organizationHostedJobsPageName": slug, "jobPostingId": job_id},
        "query": _ASHBY_JOB_POSTING_QUERY,
    }
    headers = {"User-Agent": user_agent, "Content-Type": "application/json"}
    try:
        response = _post_with_retry(
            "https://jobs.ashbyhq.com/api/non-user-graphql?op=ApiJobPosting",
            headers=headers,
            json_payload=payload,
            timeout=max(5, int(timeout_seconds)),
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError):
        return None

    # {"data": null} is how the API answers an unknown posting id.
    inner = data.get("data") if isinstance(data, dict) else None
    posting = inner.get("jobPosting") if isinstance(inner, dict) else None
    if not isinstance(posting, dict):
        return None

    title = normalize_space(str(posting.get("title") or "")) or "Job Posting"
    company = normalize_space(slug.replace("-", " ").replace("_", " ")).title() or None
    location = normalize_space(str(posting.get("locationName") or "")) or None
    department = normalize_space(str(posting.get("departmentName") or ""))

    content_html = str(posting.get("descriptionHtml") or "")
    detail_text = normalize_space(BeautifulSoup(content_html, "html.parser").get_text("\n", strip=True)) if content_html else ""
    if department:
        detail_text = f"Department: {department}\n{detail_text}" if detail_text else f"Department: {department}"
    if not detail_text:
        return None

    description_raw = compact_job_description(
        posting_url=posting_url,
        title=title,
        company=company,
        location=location,
        site="ashby",
        detail_text=detail_text,
    )
    highlights = _extract_highlights(detail_text or description_raw)
    if not highlights:
        highlights = [line for line in description_raw.splitlines() if ":" in line][:5]

    return ScrapedJobPosting(
        title=title,
        company=company,
        location=location,
        description=description_raw,
        highlights=highlights,
        source_url=posting_url,
    )


def _extract_workday_job_ref(posting_url: str) -> tuple[str, str, str, str] | None:
    """Parse `{company}.{wd_num}.myworkdayjobs.com/{site_id}/job/{external_path}`
    into (company, wd_num, site_id, external_path)."""
    parsed = urlparse(posting_url)
    host_parts = parsed.hostname.split(".") if parsed.hostname else []
    if len(host_parts) < 4 or not host_parts[1].lower().startswith("wd"):
        return None
    company, wd_num = host_parts[0], host_parts[1]

    path = parsed.path.strip("/")
    if not path:
        return None
    segments = path.split("/")
    if "job" not in segments:
        return None
    job_index = segments.index("job")
    site_id = "/".join(segments[:job_index])
    external_path = "/" + "/".join(segments[job_index:])
    if not site_id or external_path == "/":
        return None
    return company, wd_num, site_id, external_path


def _scrape_workday_job_posting_with_api(
    posting_url: str,
    timeout_seconds: int,
    user_agent: str,
) -> ScrapedJobPosting | None:
    """Fetch a Workday job posting via its `wday/cxs` JSON API — the same
    endpoint Workday's own careers page calls client-side, and (unlike the
    rendered page) always plain JSON with no TLS fingerprinting involved."""
    job_ref = _extract_workday_job_ref(posting_url)
    if job_ref is None:
        return None
    company, wd_num, site_id, external_path = job_ref

    base_url = f"https://{company}.{wd_num}.myworkdayjobs.com"
    api_url = f"{base_url}/wday/cxs/{company}/{site_id}{external_path}"
    headers = {
        "User-Agent": user_agent,
        "Accept": "application/json",
        "Origin": base_url,
        "Referer": posting_url,
    }
    try:
        response = _get_with_retry(api_url, headers=headers, timeout=max(5, int(timeout_seconds)))
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError):
        return None

    if not isinstance(data, dict):
        return None
    info = _got if isinstance(_got := data.get("jobPostingInfo"), dict) else None
    if not info:
        return None

    title = normalize_space(str(info.get("title") or "")) or "Job Posting"
    hiring_org = _got if isinstance(_got := data.get("hiringOrganization"), dict) else {}
    company_name = normalize_space(str(hiring_org.get("name") or "")) or None
    location = normalize_space(str(info.get("location") or "")) or None

    content_html = str(info.get("jobDescription") or "")
    detail_text = normalize_space(BeautifulSoup(content_html, "html.parser").get_text("\n", strip=True)) if content_html else ""
    if not detail_text:
        return None

    description_raw = compact_job_description(
        posting_url=posting_url,
        title=title,
        company=company_name,
        location=location,
        site="workday",
        detail_text=detail_text,
    )
    highlights = _extract_highlights(detail_text or description_raw)
    if not highlights:
        highlights = [line for line in description_raw.splitlines() if ":" in line][:5]

    return ScrapedJobPosting(
        title=title,
        company=company_name,
        location=location,
        description=description_raw,
        highlights=highlights,
        source_url=posting_url,
    )


_LD_JSON_PATTERN = re.compile(r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', re.DOTALL)


def _scrape_icims_job_posting_with_ld_json(
    posting_url: str,
    timeout_seconds: int,
    user_agent: str,
) -> ScrapedJobPosting | None:
    """Fetch an iCIMS job posting's structured (JSON-LD) data.

    Many iCIMS career portals serve a client-side-rendered shell for the
    plain job URL (no JSON-LD present) but return the fully rendered page,
    JSON-LD included, for the same URL with `in_iframe=1` appended — the
    parameter iCIMS's own portal uses to load the job content into an
    iframe. Neither variant is fingerprint-gated; this just targets the one
    that actually contains the data.
    """
    parsed = urlparse(posting_url)
    query = parse_qs(parsed.query or "")
    query["in_iframe"] = ["1"]
    iframe_url = parsed._replace(query="&".join(f"{k}={v[0]}" for k, v in query.items())).geturl()

    headers = {"User-Agent": user_agent, "Accept": "text/html,application/xhtml+xml"}
    try:
        response = _get_with_retry(iframe_url, headers=headers, timeout=max(5, int(timeout_seconds)))
        response.raise_for_status()
        html_text = response.text
    except requests.RequestException:
        return None

    if not html_text:
        return None
    return _posting_from_ld_json(html_text, posting_url, "icims")


def _fetch_page_impersonated(url: str, timeout_seconds: int) -> str | None:
    """Page HTML through a Chrome-fingerprinted session, or None."""
    try:
        from curl_cffi import requests as browser_requests

        response = browser_requests.Session(impersonate="chrome").get(url, timeout=max(5, int(timeout_seconds)))
    except Exception:
        return None
    return response.text if response.status_code == 200 and response.text else None


def _posting_from_ld_json(html_text: str, posting_url: str, site: str) -> ScrapedJobPosting | None:
    """The schema.org JobPosting a page embeds as JSON-LD, or None.

    Job boards publish this block for search engines, so it carries the full
    description even on pages whose visible markup is a script shell.
    """
    posting: dict[str, Any] | None = None
    for match in _LD_JSON_PATTERN.finditer(html_text):
        try:
            candidate = json.loads(match.group(1))
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(candidate, list):
            candidate = next((item for item in candidate if isinstance(item, dict) and item.get("@type") == "JobPosting"), None)
        if isinstance(candidate, dict) and candidate.get("@type") == "JobPosting":
            posting = candidate
            break

    if posting is None:
        return None

    title = normalize_space(str(posting.get("title") or "")) or "Job Posting"
    hiring_org = _got if isinstance(_got := posting.get("hiringOrganization"), dict) else {}
    company = normalize_space(str(hiring_org.get("name") or "")) or None

    job_location = posting.get("jobLocation")
    if isinstance(job_location, list):
        job_location = job_location[0] if job_location else None
    location = None
    if isinstance(job_location, dict):
        address = job_location.get("address") or {}
        if isinstance(address, dict):
            parts = [
                normalize_space(str(address.get("addressLocality") or "")),
                normalize_space(str(address.get("addressRegion") or "")),
                normalize_space(str(address.get("addressCountry") or "")),
            ]
            location = ", ".join(part for part in parts if part) or None

    content_html = str(posting.get("description") or "")
    detail_text = normalize_space(BeautifulSoup(content_html, "html.parser").get_text("\n", strip=True)) if content_html else ""
    if not detail_text:
        return None

    description_raw = compact_job_description(
        posting_url=posting_url,
        title=title,
        company=company,
        location=location,
        site=site,
        detail_text=detail_text,
    )
    highlights = _extract_highlights(detail_text or description_raw)
    if not highlights:
        highlights = [line for line in description_raw.splitlines() if ":" in line][:5]

    return ScrapedJobPosting(
        title=title,
        company=company,
        location=location,
        description=description_raw,
        highlights=highlights,
        source_url=posting_url,
    )


# Sites with a stable, public, non-fingerprint-gated JSON/HTML API for a
# *specific* posting. Tried before the generic page fetch, since it's the
# only one of these fallbacks precise enough to hit the exact posting (the
# job-board search fallback further below only does generic keyword search).
_GLASSDOOR_JOB_QUERY = (
    "query JobDetailQuery($jl: Long!, $queryString: String, $pageTypeEnum: PageTypeEnum) {"
    " jobview: jobView(listingId: $jl contextHolder: {queryString: $queryString, pageTypeEnum: $pageTypeEnum}) {"
    " job { description jobTitleText } header { employerNameFromSearch locationName } } }"
)


def _scrape_glassdoor_job_posting_with_graph(
    posting_url: str,
    timeout_seconds: int,
    user_agent: str,
) -> ScrapedJobPosting | None:
    """One Glassdoor listing via its JobDetail GraphQL query. Pages 403 plain
    clients; a Chrome-fingerprinted session warmed on /Job/index.htm with any
    gd-csrf-token header gets the full description.
    """
    listing_id = (parse_qs(urlparse(posting_url).query).get("jl") or [""])[0]
    if not listing_id.isdigit():
        return None
    try:
        from curl_cffi import requests as browser_requests
    except ImportError:
        return None
    origin = "{0.scheme}://{0.netloc}".format(urlparse(posting_url))
    timeout = max(5, int(timeout_seconds))
    try:
        session = browser_requests.Session(impersonate="chrome")
        warmup = session.get(f"{origin}/Job/index.htm", timeout=timeout)
        # The warm-up's cookies are what the endpoint checks; the CSRF header
        # only has to be present (measured: any value passes, omitting it 403s).
        token_match = re.search(r'"token":\s*"([^"]+)"', warmup.text or "")
        response = session.post(
            f"{origin}/graph",
            json=[{
                "operationName": "JobDetailQuery",
                "variables": {"jl": int(listing_id), "queryString": "q", "pageTypeEnum": "SERP"},
                "query": _GLASSDOOR_JOB_QUERY,
            }],
            headers={
                "gd-csrf-token": token_match.group(1) if token_match else "1",
                "apollographql-client-name": "job-search-next",
            },
            timeout=timeout,
        )
        status = response.status_code
        jobview = ((response.json() or [{}])[0].get("data") or {}).get("jobview") or {} if status == 200 else {}
    except Exception:
        return None
    if status in RATE_LIMIT_STATUSES:
        raise PostingRateLimitedError(posting_url, status)
    if status != 200:
        return None

    job = jobview.get("job") or {}
    header = jobview.get("header") or {}
    detail_text = normalize_space(
        BeautifulSoup(str(job.get("description") or ""), "html.parser").get_text("\n", strip=True)
    )
    if not detail_text:
        return None
    title = normalize_space(str(job.get("jobTitleText") or "")) or "Job Posting"
    company = normalize_space(str(header.get("employerNameFromSearch") or "")) or None
    location = normalize_space(str(header.get("locationName") or "")) or None
    description_raw = compact_job_description(
        posting_url=posting_url,
        title=title,
        company=company,
        location=location,
        site="glassdoor",
        detail_text=detail_text,
    )
    highlights = _extract_highlights(detail_text) or [
        line for line in description_raw.splitlines() if ":" in line
    ][:5]
    return ScrapedJobPosting(
        title=title,
        company=company,
        location=location,
        description=description_raw,
        highlights=highlights,
        source_url=posting_url,
    )


_ORACLE_JOB_URL = re.compile(r"^https://([^/]+\.oraclecloud\.com)/hcmUI/CandidateExperience/[^/]+/sites/([^/]+)/job/(\d+)")


def _scrape_oracle_job_posting_with_api(
    posting_url: str,
    timeout_seconds: int,
    user_agent: str,
) -> ScrapedJobPosting | None:
    """Oracle Cloud HCM pages are an empty JS shell; the requisition-details
    REST endpoint the page itself calls is public."""
    match = _ORACLE_JOB_URL.match(posting_url)
    if match is None:
        return None
    host, site_number, job_id = match.groups()
    api_url = (f"https://{host}/hcmRestApi/resources/latest/recruitingCEJobRequisitionDetails"
               f'?expand=all&onlyData=true&finder=ById;Id="{job_id}",siteNumber={site_number}')
    try:
        response = _get_with_retry(api_url, headers={"User-Agent": user_agent, "Accept": "application/json"},
                                   timeout=max(5, int(timeout_seconds)))
        response.raise_for_status()
        item = (response.json().get("items") or [None])[0]
    except (requests.RequestException, ValueError, AttributeError):
        return None
    if not isinstance(item, dict):
        return None
    parts = [item.get(key) or "" for key in (
        "ShortDescriptionStr", "ExternalDescriptionStr", "ExternalResponsibilitiesStr", "ExternalQualificationsStr")]
    detail_text = "\n".join(
        normalize_space(BeautifulSoup(part, "html.parser").get_text("\n", strip=True)) for part in parts if part)
    if not detail_text:
        return None
    title = normalize_space(str(item.get("Title") or "")) or "Job Posting"
    location = normalize_space(str(item.get("PrimaryLocation") or "")) or None
    description_raw = compact_job_description(
        posting_url=posting_url, title=title, company=None, location=location, site="oracle", detail_text=detail_text)
    return ScrapedJobPosting(
        title=title,
        company=None,
        location=location,
        description=description_raw,
        highlights=_extract_highlights(detail_text),
        source_url=posting_url,
    )


_DIRECT_API_SCRAPERS: dict[str, Callable[[str, int, str], "ScrapedJobPosting | None"]] = {
    "oracle": _scrape_oracle_job_posting_with_api,
    "glassdoor": _scrape_glassdoor_job_posting_with_graph,
    "linkedin": _scrape_linkedin_job_posting_with_guest_api,
    "indeed": _scrape_indeed_job_posting_with_graphql,
    "greenhouse": _scrape_greenhouse_job_posting_with_api,
    "lever": _scrape_lever_job_posting_with_api,
    "ashby": _scrape_ashby_job_posting_with_api,
    "workday": _scrape_workday_job_posting_with_api,
    "icims": _scrape_icims_job_posting_with_ld_json,
}


#: Query parameters that carry a posting's own id (Glassdoor jl, Indeed jk,
#: LinkedIn currentJobId, Greenhouse gh_jid, generic jobId).
_POSTING_ID_PARAMS = ("jl", "jk", "currentjobid", "gh_jid", "jobid")


def _posting_identity(url: str) -> set[str]:
    """Tokens identifying ONE posting: id query params, 9+ digit path ids, path."""
    parsed = urlparse(url.strip())
    tokens: set[str] = set()
    for key, values in parse_qs(parsed.query).items():
        if key.lower() in _POSTING_ID_PARAMS:
            tokens.update(f"id:{v}" for v in values if len(v) >= 5)
    tokens.update(f"id:{n}" for n in re.findall(r"\d{9,}", parsed.path))
    path = parsed.path.rstrip("/").lower()
    if path.count("/") >= 2:
        tokens.add(f"path:{path}")
    return tokens


def _is_same_posting(row: dict, posting_url: str) -> bool:
    candidate = str(row.get("link") or row.get("job_url") or row.get("url") or "")
    return bool(candidate) and bool(_posting_identity(candidate) & _posting_identity(posting_url))


def _fallback_scrape_job_posting_with_job_service(posting_url: str) -> ScrapedJobPosting | None:
    site = job_site_from_url(posting_url)
    if site is None:
        return None

    # Both sources are searches, not fetches: use a row only when it IS the
    # requested posting (72 of 117 Glassdoor links came back as another job).
    rows = [row for row in scrape_jobs_from_board_url(posting_url, max_items=5) if _is_same_posting(row, posting_url)]
    if not rows:
        # Secondary fallback: query the new description-export path, narrowed to the same board.
        # The host's suffix, not a substring: ".ca" is also in ".careers" and ".cat".
        host = (urlparse(posting_url).hostname or "").lower()
        default_location = "Canada" if host.endswith(".ca") else "United States"
        exported_rows = scrape_job_descriptions_from_all_sites(
            keywords="jobs",
            location=default_location,
            site_names=[site],
            results_per_site=5,
            max_descriptions=5,
        )
        exported_rows = [row for row in exported_rows or [] if _is_same_posting(row, posting_url)]
        if not exported_rows:
            return None

        exported = exported_rows[0]
        title = normalize_space(str(exported.get("title") or "Job Posting")) or "Job Posting"
        description_raw = normalize_space(str(exported.get("description") or ""))
        highlights = _extract_highlights(description_raw)
        if not highlights:
            highlights = [line for line in description_raw.splitlines() if ":" in line][:5]

        return ScrapedJobPosting(
            title=title,
            company=None,
            location=None,
            description=description_raw,
            highlights=highlights,
            source_url=posting_url,
        )

    first = rows[0]
    title = normalize_space(str(first.get("title") or "Job Posting")) or "Job Posting"
    company = normalize_space(str(first.get("company") or "")) or None
    location = normalize_space(str(first.get("location") or "")) or None
    description_raw = compact_job_description(
        posting_url=posting_url,
        title=title,
        company=company,
        location=location,
        site=site,
        row=first,
    )
    highlights = _extract_highlights(description_raw)
    if not highlights:
        highlights = [line for line in description_raw.splitlines() if ":" in line][:5]

    return ScrapedJobPosting(
        title=title,
        company=company,
        location=location,
        description=description_raw,
        highlights=highlights,
        source_url=posting_url,
    )


def _scrape_job_posting_with_browser(
    posting_url: str,
    timeout_seconds: int,
) -> str | None:
    """Fetch a posting page through the persistent Chrome context.

    Sites like LinkedIn block plain `requests` calls via TLS/JA3 fingerprinting
    or bot detection (surfaces as SSLError/EOF), but allow a real browser
    through. Returns rendered HTML, or None if the browser layer is
    unavailable or the fetch fails.
    """
    if not browser_service.ensure_ready():
        return None
    # priority=True: an interactive .resumebuild/.resumecoverbuild scrape must
    # not be starved out of the single Playwright slot by reddit watcher polls.
    return browser_service.fetch_html(
        posting_url,
        timeout_ms=max(5000, int(timeout_seconds) * 1000),
        priority=True,
    )


def _append_scrape_telemetry(record: dict) -> None:
    try:
        SCRAPE_TELEMETRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with SCRAPE_TELEMETRY_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    except OSError:
        pass


def _record_scrape_outcome(posting_url: str, rung: str, started: float, error: str = "") -> None:
    _append_scrape_telemetry(
        {
            "ts": round(time.time(), 1),
            "url": posting_url[:300],
            "site": job_site_from_url(posting_url),
            "rung": rung,
            "ok": not error,
            "elapsed": round(time.monotonic() - started, 2),
            **({"error": error[:300]} if error else {}),
        }
    )


def scrape_job_posting(
    posting_url: str,
    timeout_seconds: int = 20,
    user_agent: str = "Mozilla/5.0 (compatible; RebuiltResumeBot/1.0)",
    allow_browser: bool = True,
) -> ScrapedJobPosting:
    """Scrape one posting through the ladder: per-platform API, plain HTTP,
    browser, job_service fallback.

    `allow_browser=False` drops the browser rung. There is one shared browser
    context (services.browser_service) and the Reddit watcher depends on it, so
    a caller scraping postings in bulk should not let a handful of blocked
    fetches queue up behind it -- for those callers a missing description is a
    far better outcome than monopolising the browser.
    """
    started = time.monotonic()
    # Some job sites (LinkedIn especially) block plain `requests` clients via
    # TLS/JA3 fingerprinting (surfaces as SSLError/EOF). For sites with a
    # public, non-fingerprint-gated API for a specific posting, try that
    # first — it's both more reliable and more precise than the generic
    # page-fetch path below (which, on fallback, can only search by keyword,
    # not fetch the exact posting).
    site_key = job_site_from_url(posting_url) or (
        "oracle" if _ORACLE_JOB_URL.match(posting_url) else "greenhouse" if "gh_jid=" in posting_url else "")
    direct_api_scraper = _DIRECT_API_SCRAPERS.get(site_key)
    if direct_api_scraper is not None:
        try:
            direct_result = direct_api_scraper(posting_url, timeout_seconds, user_agent)
        except Exception:
            # A direct-API scraper bug (schema drift, parse edge) must degrade
            # to the next rung, never kill the whole chain.
            direct_result = None
        if direct_result is not None:
            _record_scrape_outcome(posting_url, "direct_api", started)
            return direct_result

    html_rung = "page"
    html_text: str | None = None
    try:
        response = _get_with_retry(
            posting_url,
            headers={"User-Agent": user_agent},
            timeout=max(5, int(timeout_seconds)),
        )
        response.raise_for_status()
        landed = str(getattr(response, "url", None) or posting_url)
        if _redirected_off_posting(posting_url, landed):
            _record_scrape_outcome(posting_url, "expired", started, error=f"redirected to {landed}")
            raise PostingUnavailableError(f"posting no longer available (redirected to {landed})")
        html_text = response.text
    except PostingUnavailableError:
        raise
    except requests.RequestException as page_exc:
        # Blocks are usually TLS-fingerprint gates: a Chrome-fingerprinted fetch
        # gets the page (ZipRecruiter 403s plain requests). Only its JSON-LD
        # JobPosting is trusted; otherwise continue to the browser rung.
        impersonated = _fetch_page_impersonated(posting_url, timeout_seconds)
        structured = (
            _posting_from_ld_json(impersonated, posting_url, job_site_from_url(posting_url) or "page")
            if impersonated
            else None
        )
        if structured is not None:
            _record_scrape_outcome(posting_url, "impersonated_ld_json", started)
            return structured
        html_rung = "browser"
        html_text = (
            _scrape_job_posting_with_browser(posting_url, timeout_seconds)
            if allow_browser
            else None
        )
        if html_text is None:
            try:
                fallback = _fallback_scrape_job_posting_with_job_service(posting_url)
            except Exception:
                fallback = None
            if fallback is not None:
                _record_scrape_outcome(posting_url, "job_service", started)
                return fallback
            _record_scrape_outcome(
                posting_url, "exhausted", started,
                error=f"{type(page_exc).__name__}: {page_exc}",
            )
            raise

    soup = BeautifulSoup(html_text, "html.parser")
    h1 = soup.select_one("h1")
    page_title = normalize_space(str((soup.title.string if soup.title else "") or (h1.get_text(" ", strip=True) if h1 else "")))
    visible_text = _visible_text_from_soup(soup)
    location = _parse_location_from_text(visible_text)
    company = _parse_company_from_soup(soup)
    site = job_site_from_url(posting_url)
    description_raw = compact_job_description(
        posting_url=posting_url,
        title=page_title or "Job Posting",
        company=company,
        location=location,
        site=site,
        detail_text=visible_text,
    )
    highlights = _extract_highlights(visible_text or description_raw)

    _record_scrape_outcome(posting_url, html_rung, started)
    return ScrapedJobPosting(
        title=page_title or "Job Posting",
        company=company,
        location=location,
        description=description_raw,
        highlights=highlights,
        source_url=posting_url,
    )


class PostingUnavailableError(RuntimeError):
    """The posting URL now lands somewhere else (the listing was taken down)."""


RATE_LIMIT_STATUSES = frozenset({429, 999})  # 999: LinkedIn's guest API refusing a client


class PostingRateLimitedError(RuntimeError):
    """A direct-API scraper's board is throttling us (scrape_job_posting treats it as a miss)."""

    def __init__(self, posting_url: str, status_code: int) -> None:
        super().__init__(f"{status_code} from {urlparse(posting_url).netloc}")
        self.status_code = status_code


def scrape_job_posting_direct(posting_url: str, timeout_seconds: int = 8,
                              user_agent: str = "Mozilla/5.0 (compatible; RebuiltResumeBot/1.0)") -> ScrapedJobPosting | None:
    """Only scrape_job_posting's first rung, the posting's one-request API (None when it has none or
    gave nothing): the later rungs search boards, which a bulk caller must not set off. Raises
    PostingRateLimitedError when the board throttles."""
    direct_api_scraper = _DIRECT_API_SCRAPERS.get(job_site_from_url(posting_url) or "")
    return None if direct_api_scraper is None else direct_api_scraper(posting_url, timeout_seconds, user_agent)


def _redirected_off_posting(requested: str, final: str) -> bool:
    """True when a fetch was redirected up to a parent page. An expired
    Greenhouse job lands on its board index (`/<board>?error=true`), whose
    list of 30+ other openings was tailored to as if it were the posting
    (36 of 1135 trial listings, 2026-09-15)."""
    asked, landed = urlparse(requested), urlparse(final)
    asked_path, landed_path = asked.path.rstrip("/"), landed.path.rstrip("/")
    if landed.netloc != asked.netloc or landed_path == asked_path:
        return False
    return "error=true" in landed.query or asked_path.startswith(landed_path + "/")
