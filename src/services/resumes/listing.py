from __future__ import annotations

import hashlib
import json
import os
import html
import re
import time
from dataclasses import dataclass, replace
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
from . import deepseek_web
from .cache import normalize_gemini_model_name
from .configkey import GeminiSettings
from .resume import GEMINI_LITE_SLOT, GEMINI_MODEL_FAMILY, LLM_PROVIDER_SWITCH_ORDER, PROVIDER_CAPABILITIES, TEMPLATE_PATH, extract_latex_document, read_resume_template, resolve_provider_capabilities
from .structured import (
    StructuredSelection,
    TemplateCatalog,
    refit_render_config,
    structured_refit,
    _build_user_request_block,
    _effective_render_config,
    _extract_jd_tools,
    apply_domain_fit_verdicts,
    apply_grounding_verdicts,
    build_domain_fit_audit_items,
    apply_metric_injection,
    build_grounding_audit_items,
    build_metric_injection_items,
    build_skills_rewrite_prompt,
    build_structured_prompt,
    domain_fit_audit_prompt,
    excerpt_job_description,
    extract_json_object,
    extract_listing_keywords,
    gather_rewritten_bullet_text,
    grounding_audit_prompt,
    metric_injection_prompt,
    load_structured_profile,
    normalize_skills_rewrite_payload,
    parse_structured_response,
    render_structured_resume,
    THIN_JOB_DESCRIPTION_CHARS,
    usable_job_description_chars,
)

# rebuilt_app/.resume_cache — same root the compile logs and failed-latex
# artifacts use (via config.resume_cache_dir; this module has no config).
STRUCTURED_CACHE_ROOT = Path(__file__).resolve().parents[3] / ".resume_cache"
STRUCTURED_SELECTION_CACHE_DIR = STRUCTURED_CACHE_ROOT / "structured_selections"
STRUCTURED_TELEMETRY_PATH = STRUCTURED_CACHE_ROOT / "structured_builds.jsonl"
# One JSON line per scrape attempt recording which fallback rung rescued it
# (or that all rungs failed) — watch this for silent endpoint rot the way
# structured_builds.jsonl is watched for provider degradation.
SCRAPE_TELEMETRY_PATH = STRUCTURED_CACHE_ROOT / "scrape_events.jsonl"
SELECTION_CACHE_TTL_SECONDS = 86400.0

# A provider that just rate-limited us will rate-limit the next request too;
# skip it for a cooldown window instead of paying its timeout every build.
PROVIDER_COOLDOWN_SECONDS = 120.0
_PROVIDER_COOLDOWN_UNTIL: dict[str, float] = {}

SPACE_PATTERN = re.compile(r"\s+")
TITLE_PREFIX_PATTERN = re.compile(r"^\[[^\]]+\]\s*")
URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)
DESCRIPTION_HINT_PATTERN = re.compile(
    r"responsib|qualif|requirement|what you|about (the )?role|skills|experience",
    re.IGNORECASE,
)
DEFAULT_BASEINFO_PATH = Path(__file__).resolve().parent / "resumes_cache" / "baseinfo.txt"
DEFAULT_INSTRUCTIONS_PATH = Path(__file__).resolve().parent / "resumes_cache" / "instructions.txt"
INDEED_GRAPHQL_ENDPOINTS = (
    "https://apis.indeed.com/graphql",
    "https://www.indeed.com/graphql",
)
OPENROUTER_CHAT_COMPLETIONS_URL = "https://openrouter.ai/api/v1/chat/completions"
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
NVIDIA_CHAT_COMPLETIONS_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
@dataclass(slots=True)
class ResumeProviderCandidate:
    name: str
    api_key: str | None
    model: str


@dataclass(slots=True)
class JobContext:
    title: str
    posting_url: str
    apply_url: str | None
    source_message: str


@dataclass(slots=True)
class ScrapedJobPosting:
    title: str
    company: str | None
    location: str | None
    description: str
    highlights: list[str]
    source_url: str


@dataclass(slots=True)
class ResumeRewriteResult:
    status: str
    message: str
    rewritten_resume: str | None = None
    prompt_preview: str | None = None
    scraped_job: ScrapedJobPosting | None = None
    used_cache_name: str | None = None
    latex_document: str | None = None
    used_provider: str | None = None
    # Structured builds only: re-render the SAME selection with `k` fewer
    # visible bullets (negative k: more) and no LLM call, returning
    # (latex, bullets_removed). See fit_structured_to_pages.
    refit: Callable[[int], tuple[str, int]] | None = None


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
        if response.status_code != 200:
            return None
        jobview = ((response.json() or [{}])[0].get("data") or {}).get("jobview") or {}
    except Exception:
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


def load_baseinfo_text(extra_paths: list[Path] | None = None) -> str:
    candidates = list(extra_paths or []) + [DEFAULT_BASEINFO_PATH]
    sections: list[str] = []
    for path in candidates:
        if not path.exists() or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if text:
            if path.name == "baseinfo.txt":
                sections.append(f"<context>\n{text}\n</context>")
            else:
                sections.append(text)
    return "\n\n".join(sections)


def load_supporting_prompt_context(
    extra_paths: list[Path] | None = None,
    template_path: Path = TEMPLATE_PATH,
) -> str:
    candidates = list(extra_paths or []) + [DEFAULT_INSTRUCTIONS_PATH]
    sections: list[str] = []
    for path in candidates:
        if not path.exists() or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if text:
            if path.name == "instructions.txt":
                sections.append(f"<instructions>\n{text}\n</instructions>")
            else:
                sections.append(text)

    template_text = read_resume_template(template_path).strip() if template_path.exists() else ""
    if template_text:
        sections.append(f"<template>\n{template_text}\n</template>")

    return "\n\n".join(sections)


def build_resume_rewrite_prompt(
    job: JobContext,
    scraped_job: ScrapedJobPosting,
    baseinfo: str,
    supporting_context: str,
    user_directive: str = "",
) -> str:
    highlights = "\n".join(f"- {line}" for line in scraped_job.highlights[:10]) or "- No specific highlights parsed"
    company_text = scraped_job.company or "Unknown company"
    location_text = scraped_job.location or "Unknown location"
    # Most profiles are legacy (non-structured), so without this the ``(...)``
    # argument would be accepted and silently do nothing for nearly everyone.
    directive_section = _build_user_request_block(user_directive, "a compilable LaTeX document as <output_format> specifies")

    return (
        "<task>\n"
        "Tailor the resume for the job in <input>. Only use facts present in <context> — do not invent achievements, employers, dates, certifications, or technologies. Follow the structure and style of <template> exactly.\n"
        "Where sections or bullets are irrelevant to the listing, comment them out using % for single lines or \\begin{comment}...\\end{comment} for multi-line blocks. Where commented-out sections are relevant, uncomment them. Only include content that meaningfully matches the role.\n"
        "</task>\n\n"
        "<input>\n"
        "Job metadata:\n"
        f"- Requested title: {job.title}\n"
        f"- Posting URL: {job.posting_url}\n"
        f"- Page title: {scraped_job.title}\n"
        f"- Company: {company_text}\n"
        f"- Location: {location_text}\n\n"
        "Job highlights:\n"
        f"{highlights}\n\n"
        "Job description excerpt:\n"
        f"{excerpt_job_description(scraped_job.description)}\n"
        "</input>\n\n"
        f"{baseinfo or '<context>No baseinfo content available.</context>'}\n\n"
        f"{supporting_context or '<instructions>No additional instructions provided.</instructions>'}\n\n"
        f"{directive_section}"
        "<output_format>\n"
        "1. rewritten_tex: a complete compilable standalone LaTeX document that follows template.tex.\n"
        "2. Append exactly one <latex>...</latex> block containing the same rewritten_tex document.\n"
        "3. Write concisely — do not pad bullets, summaries, or descriptions. Every line must earn its place or the PDF will overflow.\n"
        "4. PROSE QUALITY — every bullet must read as one coherent sentence a human editor would sign off on:\n"
        "   - Lead with a strong past-tense verb and keep one idea per bullet; tie each named tool to the specific thing it did rather than chaining names ('pipeline using Kafka using Python' and 'to serve as X, serving as Y' are forbidden shapes).\n"
        "   - Use 'using' at most once per bullet, and vary sentence structure across bullets so consecutive bullets never share the same shape or opening verb.\n"
        "   - Keep each metric attached to work that could plausibly have produced it, and never end a bullet with a vague gerund tail (', ensuring reliability and performance') — state a concrete outcome or stop at the fact.\n"
        "   - Calibrate credit to <context>: solo-ownership verbs (Owned, Led, Spearheaded, Directed) only where the background states individual ownership or leadership; otherwise open with an active collaborative verb (Built, Developed, Engineered, Co-led). Where the background states a scope fact (team size, user base, live operation), state it early in the bullet — scope before tool names.\n"
        "   - ADOPT THE LISTING'S LANGUAGE wherever it truthfully describes the work: mirror the posting's exact terminology and functional vocabulary, aiming for every bullet to carry at least one listing term. Spread DIFFERENT terms across bullets rather than repeating one, and never claim a named tool, system, or certification absent from <context>.\n"
        "   - Read each rewritten bullet back to itself: if any clause would make a domain expert wince or a recruiter stumble, restructure the sentence around its strongest fact before returning.\n"
        "5. LaTeX comment environments use \\begin{comment}...\\end{comment} to close — NEVER </comment> (that is an HTML closing tag and will cause a fatal pdflatex error).\n"
        "6. STRICTLY FORBIDDEN IN OUTPUT (examples):\n"
        "   - Adding non-template sections such as 'Summary', 'Objective', or standalone 'Contact Information'.\n"
        "   - Placeholder identity/contact text such as '[Insert Address]', '[Insert Phone Number]', 'example.com', or dummy numbers.\n"
        "   - Replacing real candidate details with fake identities (for example 'John Doe').\n"
        "   - HTML tags in LaTeX output (for example </comment>, </ul>, </li>).\n"
        "   - Unsupported domain claims/terms not grounded in baseinfo (for example power systems hardware, SCADA, HVAC, substation work).\n"
        "7. If any forbidden pattern appears, regenerate before returning.\n"
        "</output_format>"
    )


def _extract_generation_text(response: Any) -> str:
    direct = str(getattr(response, "text", "") or "").strip()
    if direct:
        return direct

    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            text = str(getattr(part, "text", "") or "").strip()
            if text:
                return text

    return ""


def _build_cached_content_config(cache_name: str) -> Any:
    try:
        from google.genai import types

        return types.GenerateContentConfig(cached_content=cache_name)
    except Exception:
        # Keep fallback simple for test doubles and degraded environments.
        return {"cached_content": cache_name}


_TRUNCATION_NOTICE = "\n\n[...content truncated to fit provider limit]"


def _truncate_prompt_for_provider(prompt: str, max_chars: int) -> str:
    """Trim a prompt to stay within a provider's character ceiling.

    The structured prompt ends with its ``<output_format>`` block — the rules
    and the JSON contract the response is parsed against. A plain tail cut
    therefore deleted the very instructions that make the answer usable: the
    structured prompt runs ~35k chars against Groq's 24k ceiling, so Groq was
    being sent an instruction list ending mid-sentence with no schema at all.
    Keep that block whole and take the space out of the material before it
    (the candidate/listing content, which degrades gracefully); fall back to
    the old tail cut only when there is no block to protect, or when the block
    alone already exceeds the ceiling.
    """
    if len(prompt) <= max_chars:
        return prompt

    marker = "<output_format>"
    start = prompt.rfind(marker)
    if start != -1:
        contract = prompt[start:]
        budget = max_chars - len(contract) - len(_TRUNCATION_NOTICE)
        if budget > 500:
            head = prompt[:start]
            boundary = head.rfind("\n\n", 0, budget)
            cut = boundary if boundary > budget // 2 else budget
            return head[:cut].rstrip() + _TRUNCATION_NOTICE + "\n\n" + contract

    boundary = prompt.rfind("\n\n", 0, max_chars)
    cut = boundary if boundary > max_chars // 2 else max_chars
    return prompt[:cut].rstrip() + _TRUNCATION_NOTICE


def _openrouter_api_key() -> str | None:
    value = normalize_space(
        os.getenv("OPENROUTER_API_KEY")
        or os.getenv("openRouter")
        or _read_dotenv_value("OPENROUTER_API_KEY", "openRouter")
    )
    return value or None


def _groq_api_key() -> str | None:
    value = normalize_space(
        os.getenv("GROQ_API_KEY") or os.getenv("groqAPI") or _read_dotenv_value("GROQ_API_KEY", "groqAPI")
    )
    return value or None


def _nvidia_api_key() -> str | None:
    value = normalize_space(os.getenv("NVIDIA_API_KEY") or _read_dotenv_value("NVIDIA_API_KEY"))
    return value or None


def _deepseek_web_token() -> str | None:
    """The chat.deepseek.com userToken (localStorage), read fresh on every call
    so a token refreshed in .env takes effect without a restart."""
    value = deepseek_web.normalize_token(
        os.getenv("DEEPSEEK_WEB_TOKEN") or _read_dotenv_value("DEEPSEEK_WEB_TOKEN")
    )
    return value or None


def _provider_switch_candidates(
    settings: GeminiSettings,
) -> list[ResumeProviderCandidate]:
    gemini_api_key = normalize_space(str(settings.api_key or "")) or None
    providers: dict[str, list[ResumeProviderCandidate]] = {
        "gemini": _gemini_family_candidates(settings.model, gemini_api_key),
        "nvidia": [ResumeProviderCandidate(
            name="nvidia",
            api_key=settings.nvidia_api_key or _nvidia_api_key(),
            model=settings.nvidia_model,
        )],
        "openrouter": [ResumeProviderCandidate(
            name="openrouter",
            api_key=settings.openrouter_api_key or _openrouter_api_key(),
            model=settings.openrouter_model,
        )],
        "deepseek-web": [ResumeProviderCandidate(
            name="deepseek-web",
            api_key=settings.deepseek_web_token or _deepseek_web_token(),
            model=deepseek_web.MODEL_LABEL,
        )],
        "groq": [ResumeProviderCandidate(
            name="groq",
            api_key=settings.groq_api_key or _groq_api_key(),
            model=settings.groq_model,
        )],
    }
    # RESUME_PROVIDER_ORDER=nvidia,groq forces a chain, so a trial arm can
    # measure one provider instead of whichever answered first.
    order = tuple(
        name.strip() for name in os.getenv("RESUME_PROVIDER_ORDER", "").split(",") if name.strip()
    ) or LLM_PROVIDER_SWITCH_ORDER
    return [c for name in order for c in providers.get(name, [])]


def _gemini_family_candidates(
    configured_model: str, api_key: str | None
) -> list[ResumeProviderCandidate]:
    """Expand the "gemini" reference: configured model, then GEMINI_MODEL_FAMILY.

    The configured model keeps the plain "gemini" slot (the only one with a
    context cache); the lite model keeps "gemini-flash" because cheap-first
    call sites sort on that name; every other model is "gemini:<model>".
    """
    lite_name, lite_model = GEMINI_LITE_SLOT
    configured = normalize_gemini_model_name(configured_model)
    out = [ResumeProviderCandidate(name="gemini", api_key=api_key, model=configured)]
    for model in GEMINI_MODEL_FAMILY:
        full = normalize_gemini_model_name(model)
        if full == configured:
            continue
        name = lite_name if model == lite_model else f"gemini:{model}"
        out.append(ResumeProviderCandidate(name=name, api_key=api_key, model=full))
    return out


def _build_json_response_config() -> Any:
    try:
        from google.genai import types

        return types.GenerateContentConfig(response_mime_type="application/json")
    except Exception:
        # Keep fallback simple for test doubles and degraded environments.
        return {"response_mime_type": "application/json"}


def _generate_with_gemini(
    settings: GeminiSettings,
    prompt: str,
    cache_name: str | None,
    client_factory: Callable[[str], Any] | None,
    model_override: str | None = None,
    json_response: bool = False,
    timeout_seconds: float | None = None,
) -> str:
    factory = client_factory
    if factory is None:
        from google import genai
        from google.genai import types as genai_types

        # Without an explicit timeout the SDK waits on a stalled connection
        # forever: a trial build sat in this call for 30+ minutes (2026-09-14)
        # while every other provider here already had a request timeout.
        http_options = (
            genai_types.HttpOptions(timeout=int(timeout_seconds * 1000)) if timeout_seconds else None
        )
        factory = lambda api_key: genai.Client(api_key=api_key, http_options=http_options)
    if not settings.api_key:
        # The provider pass skips a provider with no key, so this is unreachable there.
        raise RuntimeError("Gemini API key is missing")
    client = factory(settings.api_key)

    model = model_override or normalize_gemini_model_name(settings.model)
    kwargs: dict[str, Any] = {"model": model, "contents": prompt}
    if cache_name:
        kwargs["config"] = _build_cached_content_config(cache_name)
    elif json_response:
        kwargs["config"] = _build_json_response_config()

    response = client.models.generate_content(**kwargs)
    return _extract_generation_text(response)


def _extract_openai_compatible_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list) or not choices:
        return ""

    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = _got if isinstance(_got := first.get("message"), dict) else None
    if not isinstance(message, dict):
        return ""

    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                text_parts.append(item)
                continue
            if not isinstance(item, dict):
                continue
            value = item.get("text")
            if isinstance(value, str):
                text_parts.append(value)
        return "\n".join(part.strip() for part in text_parts if part.strip())
    return ""


class PostingUnavailableError(RuntimeError):
    """The posting URL now lands somewhere else (the listing was taken down)."""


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


# Least share of the bullet slots, over the entries a reply wrote for, that it
# must fill before it is taken. Rule 1 asks for every slot; a reply far under
# it is a broken contract, not a style choice: gemini flash-lite answered two
# thin teaching listings with one bullet per entry, 7 of 19 slots, and the page
# shipped 3 of 16 bullets tailored (v1base 007/010, 2026-10-01). Another
# provider's reply costs one call, and the short one still serves when no
# provider does better. Strong-aggressive may trade slots for depth, so it is exempt.
MIN_WRITTEN_SLOT_SHARE = 0.6


def _written_slot_share(selection: StructuredSelection, catalog: TemplateCatalog) -> tuple[int, int]:
    """(slots written, slots available) over the entries the reply wrote for."""
    sizes = {entry.entry_id: len(entry.bullets) for entry in catalog.entries}
    written = slots = 0
    for entry_id, texts in selection.bullets.items():
        if entry_id in sizes:
            slots += sizes[entry_id]
            written += min(sizes[entry_id], sum(1 for text in texts if str(text).strip()))
    return written, slots


def _usable_selection(selection: StructuredSelection | None) -> StructuredSelection | None:
    """None for a reply that decided nothing. Groq, handed a prompt truncated
    past its entries, returned the bare JSON skeleton; it was reported as
    tailored and cached over the listing's good selection (2026-09-15)."""
    if selection is None or selection.ranking or any(t.strip() for ts in selection.bullets.values() for t in ts):
        return selection
    return None


def _generate_with_openai_compatible_provider(
    endpoint: str,
    api_key: str,
    model: str,
    prompt: str,
    include_openrouter_headers: bool = False,
    timeout_seconds: int = 45,
    json_response: bool = False,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if include_openrouter_headers:
        headers["HTTP-Referer"] = "https://discord.com"
        headers["X-Title"] = "Rebuilt Resume Bot"

    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }
    if json_response:
        body["response_format"] = {"type": "json_object"}

    status, raw = _post_with_deadline(endpoint, headers, body, timeout_seconds)
    if json_response and status == 400:
        # Some models behind OpenRouter/Groq reject response_format; retry
        # without it rather than losing the provider entirely.
        body.pop("response_format", None)
        status, raw = _post_with_deadline(endpoint, headers, body, timeout_seconds)
    if status >= 400:
        raise requests.HTTPError(f"{status} Error for url: {endpoint}")
    payload = json.loads(raw)
    text = _extract_openai_compatible_content(payload)
    if not text:
        # "empty response" was all a failed build reported; the payload says why
        # (a 200 carrying an upstream error, or a reasoning model out of tokens).
        error = payload.get("error") if isinstance(payload, dict) else None
        choice = (payload.get("choices") or [{}])[0] if isinstance(payload, dict) else {}
        reason = (error.get("message") if isinstance(error, dict) else None) or f"finish_reason={choice.get('finish_reason')}"
        raise RuntimeError(f"empty response ({str(reason)[:160]})")
    return text


def _post_with_deadline(endpoint: str, headers: dict, body: dict, timeout_seconds: float) -> tuple[int, bytes]:
    """POST whose timeout bounds the WHOLE exchange. A requests timeout is per
    read, and OpenRouter holds queued requests open with keep-alive bytes: one
    trial build waited 47 minutes on a 45 s timeout (2026-09-15)."""
    limit = max(10, int(timeout_seconds))
    deadline = time.monotonic() + limit
    with requests.post(endpoint, headers=headers, json=body, timeout=limit, stream=True) as response:
        chunks = []
        for chunk in response.iter_content(chunk_size=8192):
            chunks.append(chunk)
            if time.monotonic() > deadline:
                raise requests.Timeout(f"no complete response within {limit}s")
        return response.status_code, b"".join(chunks)


#: Seconds before the second pass over transiently failed providers.
TRANSIENT_RETRY_DELAY_SECONDS = 5
_TRANSIENT_PROVIDER_ERROR = re.compile(r"\b50[234]\b|UNAVAILABLE|overloaded|high demand", re.IGNORECASE)


def _iter_provider_responses(
    settings: GeminiSettings,
    prompt: str,
    client_factory: Callable[[str], Any] | None = None,
    *,
    json_response: bool = False,
    cache_name: str | None = None,
    candidates: list[ResumeProviderCandidate] | None = None,
    errors: list[str] | None = None,
):
    """Yield (provider_name, response_text) for each provider in the fallback
    chain that produces a non-empty response.

    The single home for per-provider plumbing that every LLM call site shares:
    API-key and rate-limit-cooldown gating, capability-based prompt truncation
    and timeouts, Gemini context-cache suppression for providers without
    cachedContents, transport dispatch, and 429/RESOURCE_EXHAUSTED cooldown
    marking. Callers keep their own response validation and stop iterating
    (break/return) once a response is accepted; iterating past a yield means
    "rejected, try the next provider".

    `candidates` overrides the default fallback order (e.g. the grounding
    audit puts gemini-flash first). `errors` collects per-provider skip and
    failure reasons when the caller wants to report them.

    Providers that fail fast and transiently get one more pass after a short
    wait: two of eight trial builds went untailored in ~12s on "503 high
    demand" and "Upstream error: temporarily overloaded", and the same call
    succeeded when repeated (2026-09-15).
    """
    sink = errors if errors is not None else []
    providers = candidates if candidates is not None else _provider_switch_candidates(settings)
    retry: list[ResumeProviderCandidate] = []
    yield from _provider_pass(settings, prompt, client_factory, providers, sink, retry,
                              json_response=json_response, cache_name=cache_name)
    if retry:
        time.sleep(TRANSIENT_RETRY_DELAY_SECONDS)
        yield from _provider_pass(settings, prompt, client_factory, retry, sink, None,
                                  json_response=json_response, cache_name=cache_name)


def _provider_pass(
    settings: GeminiSettings,
    prompt: str,
    client_factory: Callable[[str], Any] | None,
    providers: list[ResumeProviderCandidate],
    sink: list[str],
    retry: list[ResumeProviderCandidate] | None,
    *,
    json_response: bool,
    cache_name: str | None,
):
    """One pass of `_iter_provider_responses`; fast transient failures go to `retry`."""
    for provider in providers:
        if not provider.api_key:
            sink.append(f"{provider.name}: missing API key")
            continue
        if time.monotonic() < _PROVIDER_COOLDOWN_UNTIL.get(provider.name, 0.0):
            sink.append(f"{provider.name}: cooling down after rate limit")
            continue

        capabilities = resolve_provider_capabilities(provider.name, provider.model)
        effective_prompt = (
            _truncate_prompt_for_provider(prompt, capabilities.max_prompt_chars)
            if capabilities and len(prompt) > capabilities.max_prompt_chars
            else prompt
        )
        effective_cache_name = (
            cache_name if capabilities and capabilities.supports_context_cache else None
        )
        timeout = capabilities.request_timeout_seconds if capabilities else 45
        started = time.monotonic()

        try:
            if provider.name.startswith("gemini"):
                text = _generate_with_gemini(
                    settings,
                    effective_prompt,
                    effective_cache_name,
                    client_factory,
                    model_override=provider.model if provider.name != "gemini" else None,
                    json_response=json_response,
                    timeout_seconds=timeout,
                )
            elif provider.name == "openrouter":
                text = _generate_with_openai_compatible_provider(
                    endpoint=OPENROUTER_CHAT_COMPLETIONS_URL,
                    api_key=provider.api_key,
                    model=provider.model,
                    prompt=effective_prompt,
                    include_openrouter_headers=True,
                    timeout_seconds=timeout,
                    json_response=json_response,
                )
            elif provider.name == "nvidia":
                text = _generate_with_openai_compatible_provider(
                    endpoint=NVIDIA_CHAT_COMPLETIONS_URL,
                    api_key=provider.api_key,
                    model=provider.model,
                    prompt=effective_prompt,
                    timeout_seconds=timeout,
                    json_response=json_response,
                )
            elif provider.name == "deepseek-web":
                # No response_format on the web chat; the prompts already ask
                # for JSON and extract_json_object strips a fenced reply.
                text = deepseek_web.generate(provider.api_key, effective_prompt, timeout)
            elif provider.name == "groq":
                text = _generate_with_openai_compatible_provider(
                    endpoint=GROQ_CHAT_COMPLETIONS_URL,
                    api_key=provider.api_key,
                    model=provider.model,
                    prompt=effective_prompt,
                    timeout_seconds=timeout,
                    json_response=json_response,
                )
            else:
                sink.append(f"{provider.name}: unsupported provider")
                continue
        except Exception as exc:
            message = str(exc)
            elapsed = time.monotonic() - started
            if "429" in message or "RESOURCE_EXHAUSTED" in message or "rate limit" in message.lower():
                _PROVIDER_COOLDOWN_UNTIL[provider.name] = time.monotonic() + PROVIDER_COOLDOWN_SECONDS
            elif retry is not None and elapsed < 30 and _TRANSIENT_PROVIDER_ERROR.search(message):
                retry.append(provider)
            sink.append(f"{provider.name} ({elapsed:.0f}s): {exc}")
            continue

        if not text.strip():
            sink.append(f"{provider.name}: empty response")
            continue

        yield provider.name, text


def _selection_cache_path(
    job_url: str, template_path_text: str, job_content: str = "", mode: str = "",
) -> Path:
    # job_content ties the key to what was actually scraped; mode isolates
    # aggressive/strong-aggressive selections from each other.
    key = hashlib.sha256(
        f"{job_url}|{template_path_text}|{job_content}|{mode}".encode("utf-8")
    ).hexdigest()[:24]
    return STRUCTURED_SELECTION_CACHE_DIR / f"{key}.json"


def _store_cached_selection(path: Path, raw_response: str, provider: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"ts": time.time(), "provider": provider, "raw": raw_response}),
            encoding="utf-8",
        )
    except OSError:
        pass


def _load_cached_selection(path: Path) -> str | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if time.time() - float(payload.get("ts") or 0) > SELECTION_CACHE_TTL_SECONDS:
        return None
    raw = payload.get("raw")
    return raw if isinstance(raw, str) and raw.strip() else None


def _append_structured_telemetry(record: dict) -> None:
    try:
        STRUCTURED_TELEMETRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with STRUCTURED_TELEMETRY_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    except OSError:
        pass


def _audit_selection_grounding(
    settings: GeminiSettings,
    catalog: Any,
    selection: StructuredSelection,
    client_factory: Callable[[str], Any] | None,
) -> tuple[str, list[str]]:
    """One batched judge call over every tailored bullet; strips bullets that
    claim a domain/industry/equipment the entry's verified background never
    mentions (they render canonical instead).

    Fail-open by design: if every provider fails or the response is
    malformed, the selection is left untouched and the status string records
    why — a judge outage must never block a build. Returns
    (status, flagged_reasons).
    """
    items, id_map = build_grounding_audit_items(catalog, selection)
    if not items:
        return "skipped", []

    prompt = grounding_audit_prompt(items, tuple(catalog.skill_anchors))
    errors: list[str] = []
    # Cheapest capable model first: the audit is a small classification task.
    candidates = sorted(
        _provider_switch_candidates(settings),
        key=lambda c: 0 if c.name == "gemini-flash" else 1,
    )
    for provider_name, text in _iter_provider_responses(
        settings,
        prompt,
        client_factory,
        json_response=True,
        candidates=candidates,
        errors=errors,
    ):
        payload = extract_json_object(text)
        verdicts = payload.get("verdicts") if isinstance(payload, dict) else None
        if not isinstance(verdicts, list):
            errors.append(f"{provider_name}: no verdicts in response")
            continue
        # Every mode reverts only the claims that make a resume indefensible
        # in an interview — invented credentials and invented outcome figures.
        # Reverting everything the judge flags took a 64-listing aggressive run
        # from 89.8% tailored to 17.7%, and normal mode's stricter policy
        # (named tools, audiences, trimmed soft clauses) was the same strangle
        # at a smaller scale; the owner asked for it gone (2026-10-01). Other
        # flags stay visible in the status as allowed light fabrication.
        # Strong-aggressive never reaches here, since it disables the audit.
        observed: list[str] = []
        flagged = apply_grounding_verdicts(
            selection,
            id_map,
            verdicts,
            revert_only_high_risk=True,
            observed=observed,
        )
        # Reported in the STATUS, never appended to `flagged`: the caller adds
        # `flagged` to `canonical_fallbacks`, so a claim that was deliberately
        # left standing would be counted as a bullet that fell back to
        # canonical — inflating the exact metric this change exists to protect.
        status = f"ok:{provider_name}"
        trimmed = sum("trimmed ungrounded clause" in note for note in observed)
        if len(observed) > trimmed:
            status += f" ({len(observed) - trimmed} allowed as light fabrication)"
        if trimmed:
            status += f" ({trimmed} trimmed)"
        return status, flagged

    return "failed: " + ("; ".join(errors) if errors else "no providers available"), []



def _inject_metrics(
    settings: GeminiSettings,
    catalog: Any,
    job_title: str,
    selection: Any,
    client_factory: Callable[[str], Any] | None,
    user_directive: str = "",
) -> tuple[str, list[str]]:
    """One batched call that adds a figure to every bullet that lacks one.

    Quantified achievement is the strongest signal recruiter guidance names,
    and permission alone does not produce it: strong-aggressive has always
    allowed invented numbers and returns the fewest, and enabling
    allow_invented_metrics plus rewriting the prompt rules moved the corpus
    ~4 points, inside sampling noise. This pass is what actually closes it.

    Fail-open like the other audits: a provider outage leaves the selection
    untouched and the status records why.
    """
    items, id_map = build_metric_injection_items(catalog, selection)
    if not items:
        return "skipped", []

    prompt = metric_injection_prompt(job_title, items, user_directive)
    errors: list[str] = []
    candidates = sorted(
        _provider_switch_candidates(settings),
        key=lambda c: 0 if c.name == "gemini-flash" else 1,
    )
    for provider_name, text in _iter_provider_responses(
        settings,
        prompt,
        client_factory,
        json_response=True,
        candidates=candidates,
        errors=errors,
    ):
        payload = extract_json_object(text)
        if not isinstance(payload, dict):
            errors.append(f"{provider_name}: no object in response")
            continue
        notes = apply_metric_injection(selection, payload, id_map)
        return f"ok:{provider_name}", notes

    return "failed: " + ("; ".join(errors) if errors else "no providers available"), []

def _audit_domain_fit(
    settings: GeminiSettings,
    catalog: Any,
    job_title: str,
    job_description: str,
    client_factory: Callable[[str], Any] | None,
) -> tuple[str, frozenset[str], list[str]]:
    """One batched judge call over every catalog entry; flags entries whose
    core subject matter is a narrow specialist domain unrelated to this
    listing's field (see DOMAIN_FIT_AUDIT_PROMPT_HEADER).

    General-purpose companion to the deterministic specialist_categories
    gate in structured.py, which needs a hand-curated term list per category
    (currently only "electrical"). This judge needs no per-domain
    configuration, so it covers any specialist field (healthcare,
    construction, culinary, legal, ...) a profile owner never anticipated.

    Fail-open by design: if every provider fails or the response is
    malformed, nothing is gated and the status string records why — same
    contract as _audit_selection_grounding.
    """
    items, id_map = build_domain_fit_audit_items(catalog)
    if not items:
        return "skipped", frozenset(), []

    prompt = domain_fit_audit_prompt(job_title, job_description, items)
    errors: list[str] = []
    # Cheapest capable model first: the audit is a small classification task.
    candidates = sorted(
        _provider_switch_candidates(settings),
        key=lambda c: 0 if c.name == "gemini-flash" else 1,
    )
    for provider_name, text in _iter_provider_responses(
        settings,
        prompt,
        client_factory,
        json_response=True,
        candidates=candidates,
        errors=errors,
    ):
        payload = extract_json_object(text)
        verdicts = payload.get("verdicts") if isinstance(payload, dict) else None
        if not isinstance(verdicts, list):
            errors.append(f"{provider_name}: no verdicts in response")
            continue
        gated, reasons = apply_domain_fit_verdicts(id_map, verdicts)
        return f"ok:{provider_name}", frozenset(gated), reasons

    return "failed: " + ("; ".join(errors) if errors else "no providers available"), frozenset(), []


def _llm_rewrite_skills(
    settings: GeminiSettings,
    catalog: Any,
    job_title: str,
    job_description: str,
    rendered_bullets: str,
    keywords: list[str],
    client_factory: Callable[[str], Any] | None,
    cache_path: Path | None = None,
    jd_inject_tools: tuple[str, ...] = (),
) -> tuple[str, dict[str, list[str]] | None]:
    """Real LLM rewrite of the Skills section (strong-aggressive only): the
    model chooses and orders items from the candidate's OWNED skill_anchors
    (plus the same curated jd_inject_tools allowance the deterministic path
    already injects — see structured._extract_jd_tools) to best match this
    listing and the resume content actually produced, replacing the
    deterministic reorder/inject path (structured._rewrite_skills_for_jd)
    instead of just supplementing it.

    Fail-open by design, same contract as _audit_domain_fit /
    _audit_selection_grounding: any provider failure or malformed response
    returns (status, None) and the caller keeps the deterministic path. The
    "nothing outside owned skills + jd_inject_tools" rule is enforced again
    in code by structured.apply_llm_skills_rewrite regardless of what comes
    back here.

    Two efficiency/quality passes beyond a plain audit call:
    - a response is only ACCEPTED once normalize_skills_rewrite_payload
      confirms at least one item survives that validation — a model that
      returns nothing but invented items (or an empty/malformed dict) is
      treated as a failed attempt and the loop moves to the next provider
      candidate, instead of "succeeding" with a payload that would render as
      a silent no-op anyway.
    - when `cache_path` is given, a fresh validated response is cached raw
      (same file format/TTL as _selection_cache_path) and reused on the next
      build of the same listing+profile+mode, skipping the LLM call
      entirely — this is a second per-build call on top of the main
      selection, so rebuilding an unchanged listing (a common case: retrying
      after a LaTeX compile failure, or re-running with a tweaked directive
      that doesn't touch mode) would otherwise double that cost every time.
    """
    prompt = build_skills_rewrite_prompt(
        catalog, job_title, job_description, rendered_bullets, keywords, jd_inject_tools
    )
    if prompt is None:
        return "skipped", None

    if cache_path is not None:
        cached_raw = _load_cached_selection(cache_path)
        if cached_raw:
            cached_payload = extract_json_object(cached_raw)
            cached_skills = cached_payload.get("skills") if isinstance(cached_payload, dict) else None
            if isinstance(cached_skills, dict) and normalize_skills_rewrite_payload(
                cached_skills, catalog.skill_anchors, catalog.skill_anchor_display, jd_inject_tools,
                allow_unowned=catalog.render_config.strong_aggressive,
            ):
                return "ok:cache", cached_skills

    errors: list[str] = []
    # Cheapest capable model first: reordering/selecting from a known list is
    # a small task, same reasoning as the other audits above.
    candidates = sorted(
        _provider_switch_candidates(settings),
        key=lambda c: 0 if c.name == "gemini-flash" else 1,
    )
    for provider_name, text in _iter_provider_responses(
        settings,
        prompt,
        client_factory,
        json_response=True,
        candidates=candidates,
        errors=errors,
    ):
        payload = extract_json_object(text)
        skills = payload.get("skills") if isinstance(payload, dict) else None
        if not isinstance(skills, dict) or not skills:
            errors.append(f"{provider_name}: no skills object in response")
            continue
        if not normalize_skills_rewrite_payload(
            skills, catalog.skill_anchors, catalog.skill_anchor_display, jd_inject_tools,
            allow_unowned=catalog.render_config.strong_aggressive,
        ):
            errors.append(f"{provider_name}: no skill items survived validation")
            continue
        if cache_path is not None:
            _store_cached_selection(cache_path, text, provider_name)
        return f"ok:{provider_name}", skills

    return "failed: " + ("; ".join(errors) if errors else "no providers available"), None


def _within_allowance(allowance: Any, feature: str) -> bool:
    """Whether an optional model call is inside the caller's quota share.

    `None` means no quota applies (the owner, a scheduled job, a direct API
    caller), so every pass runs -- the quota system must never change what
    happens when nobody has configured one.
    """
    return allowance is None or bool(allowance.permits(feature))


def _generate_structured_rewrite(
    settings: GeminiSettings,
    job: JobContext,
    scraped_job: ScrapedJobPosting,
    catalog: Any,
    client_factory: Callable[[str], Any] | None,
    aggressive: bool = False,
    strong_aggressive: bool = False,
    user_directive: str = "",
    allowance: Any = None,
) -> ResumeRewriteResult:
    """Structured pipeline: LLM returns JSON decisions, Python renders LaTeX.

    Degrades in stages when providers fail: a fresh cached selection for the
    same listing is reused first; otherwise a deterministic render with
    keyword-extracted listing terms still gets skills ordering and tool
    emphasis right, so a useful resume is always produced.

    `aggressive` sets catalog.render_config.aggressive before the prompt is
    built and before rendering, so both stay in sync (see
    structured._effective_render_config): it never touches number/employer/
    title/date/certification grounding, only the style/conservatism guards.
    `strong_aggressive` is a superset that fabricates all content from the JD.
    `user_directive` is the caller's free-form ``(...)`` steer, passed to the
    prompt as a request the model honours only within the existing rules.
    """
    build_started = time.monotonic()

    def _within_time_budget() -> bool:
        return time.monotonic() - build_started < OPTIONAL_PASS_TIME_BUDGET_SECONDS

    if strong_aggressive:
        catalog.render_config.strong_aggressive = True
        catalog.render_config.aggressive = True
    elif aggressive:
        catalog.render_config.aggressive = True
    job_text = f"{job.title}\n{scraped_job.title}\n{scraped_job.description}"
    prompt = build_structured_prompt(
        job_title=job.title,
        job_description=scraped_job.description,
        job_highlights=scraped_job.highlights,
        catalog=catalog,
        extra_guidance=catalog.guidance,
        user_directive=user_directive,
    )

    provider_errors: list[str] = []
    selection: StructuredSelection | None = None
    used_provider: str | None = None
    raw_response = ""

    # No context cache here: the cached profile files instruct the legacy
    # full-LaTeX output format, which conflicts with the JSON-only contract
    # of the structured prompt.
    short_reply: tuple[str, StructuredSelection, str] | None = None
    for provider_name, text in _iter_provider_responses(
        settings,
        prompt,
        client_factory,
        json_response=True,
        errors=provider_errors,
    ):
        candidate = _usable_selection(parse_structured_response(text, catalog))
        if candidate is None:
            provider_errors.append(f"{provider_name}: response contained no valid JSON decisions")
            continue
        written, slots = _written_slot_share(candidate, catalog)
        if not strong_aggressive and written < MIN_WRITTEN_SLOT_SHARE * slots:
            provider_errors.append(
                f"{provider_name}: wrote {written} of {slots} bullet slots, asking the next provider"
            )
            if short_reply is None:
                short_reply = (provider_name, candidate, text)
            continue

        selection = candidate
        used_provider = provider_name
        raw_response = text
        break
    if selection is None and short_reply is not None:
        used_provider, selection, raw_response = short_reply

    # Keyed by listing URL + the profile's name/contact block (profile-unique)
    # + the scraped description, so a reposted/edited listing never reuses a
    # selection made against the old text.
    _cache_mode = "sa" if strong_aggressive else ("ag" if aggressive else "")
    # A directive changes the selection the model returns, so it has to key the
    # cache too — otherwise the all-providers-failed fallback can serve a
    # selection built for "emphasise the embedded work" to a request that asked
    # for the opposite.
    if user_directive.strip():
        _cache_mode += "d" + hashlib.sha256(user_directive.strip().encode("utf-8")).hexdigest()[:8]
    cache_path = _selection_cache_path(job.posting_url, catalog.header_block, scraped_job.description, mode=_cache_mode)
    if selection is not None and raw_response:
        _store_cached_selection(cache_path, raw_response, used_provider or "")

    # Stage 2: every provider failed — reuse a fresh cached selection from a
    # previous successful build of the same listing before going deterministic.
    if selection is None:
        cached_raw = _load_cached_selection(cache_path)
        if cached_raw:
            cached_selection = _usable_selection(parse_structured_response(cached_raw, catalog))
            if cached_selection is not None:
                selection = cached_selection
                used_provider = "cache"

    # Stage 3: fully deterministic — keyword-extracted listing terms still
    # drive skills reordering and anchor-tool emphasis without any LLM.
    deterministic_fallback = False
    if selection is None:
        selection = StructuredSelection(
            keywords=extract_listing_keywords(job_text, tuple(catalog.skill_anchors)),
        )
        deterministic_fallback = True

    # Grounding audit: catch domain fabrications (industries/equipment/processes
    # the candidate never touched) that per-bullet regex validation cannot see.
    # Cached selections are audited too — they are LLM output. Deterministic
    # renders carry no rewrites, so there is nothing to audit.
    # Gate on the EFFECTIVE config, not the raw profile config: aggressive and
    # strong-aggressive modes disable the audit by design (domain reframing /
    # fabrication is their entire point), and reading the raw flag here was
    # letting the audit blank nearly every strong-aggressive bullet, which the
    # keywordless filter then scrapped — 5-bullet, 0-tailored pages.
    grounding_audit_status = "disabled"
    grounding_flagged: list[str] = []
    if (
        _effective_render_config(catalog.render_config).grounding_audit
        and selection.bullets
        and _within_allowance(allowance, "grounding_audit")
        # Not time-budgeted: in modes that enable it this is the only guard
        # against invented claims, and skipping it shipped a fabricated plant
        # dashboard (2026-09-15). Provider calls have hard deadlines now.
    ):
        grounding_audit_status, grounding_flagged = _audit_selection_grounding(
            settings, catalog, selection, client_factory
        )

    # Domain-fit audit: general-purpose companion to the deterministic
    # specialist_categories gate (structured.py) — no per-domain term list
    # needed, so it also catches specialist fields the profile owner never
    # curated (healthcare, construction, ...). Same gating as the grounding
    # audit above (aggressive modes exempt by design); additionally skipped
    # when every provider already just failed (deterministic_fallback) since
    # the audit call would only fail again for the same reason.
    domain_fit_status = "disabled"
    domain_fit_flagged: list[str] = []
    llm_domain_gated: frozenset[str] = frozenset()
    if (
        _effective_render_config(catalog.render_config).grounding_audit
        and not deterministic_fallback
        and _within_allowance(allowance, "domain_fit_audit")
        and _within_time_budget()
    ):
        domain_fit_status, llm_domain_gated, domain_fit_flagged = _audit_domain_fit(
            settings, catalog, job.title, scraped_job.description or "", client_factory
        )

    jd_tools = (
        tuple(_extract_jd_tools(job_text, catalog.skill_anchors))
        if catalog.render_config.aggressive
        else ()
    )

    # Metric injection: adds a figure to every bullet that came back without
    # one. Runs AFTER both audits on purpose — an invented figure has no
    # grounding by construction, so auditing it would only strip what this
    # pass just added. Gated on allow_invented_metrics (owner decision), and
    # skipped on deterministic_fallback since no provider is reachable.
    metric_injection_status = "disabled"
    metric_injection_notes: list[str] = []
    if (
        _effective_render_config(catalog.render_config).allow_invented_metrics
        and selection.bullets
        and not deterministic_fallback
        and _within_time_budget()
    ):
        metric_injection_status, metric_injection_notes = _inject_metrics(
            settings, catalog, job.title, selection, client_factory, user_directive
        )


    # Skills rewrite: strong-aggressive only, and the actual feature (not an
    # audit) — unlike the two gates above, this is not skipped by the
    # grounding_audit flag, since that flag exists to exempt aggressive modes
    # from anti-fabrication audits, and this pass IS the anti-fabrication
    # guard for the skills section (see structured.apply_llm_skills_rewrite).
    # Still skipped on deterministic_fallback: no LLM reachable for the main
    # rewrite means none is reachable here either. jd_tools is passed through
    # so this rewrite can't regress the deterministic path's already-
    # sanctioned JD-tool injection (structured._extract_jd_tools) — without
    # it, this pass's stricter "owned skills only" validation would silently
    # strip that injection back out.
    skills_rewrite_status = "disabled"
    llm_rewritten_skills: dict[str, list[str]] | None = None
    if (
        catalog.render_config.strong_aggressive
        and not deterministic_fallback
        and _within_allowance(allowance, "skills_rewrite")
        and _within_time_budget()
    ):
        # Own cache entry (mode suffix keeps it from colliding with the main
        # selection cache above) — rebuilding the same listing/profile/mode
        # (e.g. retrying after a LaTeX compile failure) reuses the validated
        # skills rewrite instead of paying for a second LLM call every time.
        skills_cache_path = _selection_cache_path(
            job.posting_url, catalog.header_block, scraped_job.description, mode=_cache_mode + "-skills"
        )
        skills_rewrite_status, llm_rewritten_skills = _llm_rewrite_skills(
            settings,
            catalog,
            job.title,
            scraped_job.description or "",
            gather_rewritten_bullet_text(catalog, selection),
            selection.keywords,
            client_factory,
            cache_path=skills_cache_path,
            jd_inject_tools=jd_tools,
        )
    latex_document, report, refit = structured_refit(
        catalog,
        selection,
        jd_tools,
        jd_text=scraped_job.description or "",
        llm_domain_gated=llm_domain_gated,
        llm_rewritten_skills=llm_rewritten_skills,
    )

    summary = {
        "mode": "structured",
        "rewrite_scope": report.rewrite_scope,
        "visible_entries": report.visible_entries,
        "hidden_entries": report.hidden_entries,
        "visible_bullet_count": report.visible_bullet_count,
        "tailored_bullets_used": report.tailored_bullets_used,
        "canonical_fallbacks": report.canonical_fallbacks + grounding_flagged,
        "grounding_audit": grounding_audit_status,
        "metric_injection": metric_injection_status,
        "grounding_flagged": grounding_flagged,
        "domain_fit_audit": domain_fit_status,
        "domain_fit_flagged": domain_fit_flagged,
        "skills_rewrite": skills_rewrite_status,
        "excluded_entries": report.excluded_entries,
        "ignored_exclusions": report.ignored_exclusions,
        "domain_gated_entries": report.domain_gated_entries,
        "header_tech_applied": report.header_tech_applied,
        "header_tech_rejected": report.header_tech_rejected,
        "fidelity_findings": report.fidelity_findings,
        "keywords": selection.keywords,
        "core_work": selection.core_work,
        "deterministic_fallback": deterministic_fallback,
        "provider_errors": provider_errors,
        "aggressive": aggressive,
        "strong_aggressive": strong_aggressive,
    }

    aggressive_suffix = (
        " [strong-aggressive mode]" if strong_aggressive
        else " [aggressive mode]" if aggressive
        else ""
    )
    if deterministic_fallback:
        message = (
            "Structured resume rendered deterministically with extracted listing keywords "
            "(all LLM providers failed: "
            + ("; ".join(provider_errors) or "none attempted")
            + ")."
        )
    elif used_provider == "cache":
        message = (
            f"Structured resume rebuilt from cached selection (providers unavailable): "
            f"{report.visible_bullet_count} bullets, "
            f"{report.tailored_bullets_used} tailored.{aggressive_suffix}"
        )
    else:
        message = (
            f"Structured resume tailored via {used_provider}: "
            f"{report.visible_bullet_count} bullets, {report.tailored_bullets_used} tailored.{aggressive_suffix}"
        )

    # Say so when there was nothing to tailor against. A scrape that returns
    # only its metadata header still produces a confident-looking "N tailored"
    # line, and without this the reader cannot tell that those rewrites were
    # steered by the job title alone.
    usable_chars = usable_job_description_chars(scraped_job.description)
    if usable_chars < THIN_JOB_DESCRIPTION_CHARS:
        message += (
            f" WARNING: the posting scrape returned only {usable_chars} characters "
            "of description, so the tailoring is based on the title alone — "
            "re-run once the listing loads, or paste the description in."
        )

    _append_structured_telemetry(
        {
            "ts": round(time.time(), 1),
            "title": job.title[:120],
            "url": job.posting_url,
            "provider": used_provider or ("deterministic" if deterministic_fallback else None),
            "bullets": report.visible_bullet_count,
            "tailored": report.tailored_bullets_used,
            "fallback_count": len(report.canonical_fallbacks),
            "fallback_reasons": report.canonical_fallbacks,
            "fidelity_count": len(report.fidelity_findings),
            "header_tech_applied": len(report.header_tech_applied),
            "grounding_audit": grounding_audit_status,
            "grounding_flagged": grounding_flagged,
            "metric_injection": metric_injection_status,
            "metric_injection_notes": metric_injection_notes,
            "skills_rewrite": skills_rewrite_status,
            "deterministic": deterministic_fallback,
            "provider_error_count": len(provider_errors),
        }
    )

    return ResumeRewriteResult(
        status="ok",
        message=message,
        rewritten_resume=json.dumps(summary, indent=2, ensure_ascii=True),
        prompt_preview=prompt[:500],
        scraped_job=scraped_job,
        latex_document=latex_document,
        used_provider=used_provider,
        refit=refit,
    )


_TEMPLATE_PLACEHOLDER = re.compile(
    r"\b(Job Title|Project Title|Company Name|Your Name|School Name|City, ST|Month Year)\b|\{(Company|School)\}")


def _template_placeholders(template_text: str) -> list[str]:
    """Every sample-template placeholder on live (uncommented) template lines."""
    found: list[str] = []
    for line in template_text.splitlines():
        live = re.split(r"(?<!\\)%", line, maxsplit=1)[0]
        found += [match.group(0) for match in _TEMPLATE_PLACEHOLDER.finditer(live)]
    return found


def posting_from_listing_message(job: JobContext) -> ScrapedJobPosting | None:
    """A minimal posting built from the Discord listing when the page cannot
    be loaded: its title line plus any other message text, links removed."""
    title = normalize_space(job.title)
    if not title:
        return None
    lines = [
        # The "[Oracle/Fa Evmr ...]" routing tag named a vendor the model then wrote in as a skill.
        normalize_space(re.sub(r"https?://\S+|^\s*\[[^\]]*\]", "", line))
        for line in (job.source_message or "").splitlines()
    ]
    body = "\n".join(line for line in lines if line and line != title)
    return ScrapedJobPosting(
        title=title,
        company=None,
        location=None,
        description=f"Title: {title}\n{body}".strip(),
        highlights=[],
        source_url=job.posting_url,
    )


def generate_resume_rewrite(
    settings: GeminiSettings,
    job: JobContext,
    cache_name: str | None,
    baseinfo_paths: list[Path] | None = None,
    support_paths: list[Path] | None = None,
    template_path: Path = TEMPLATE_PATH,
    scraper: Callable[[str], ScrapedJobPosting] | None = None,
    client_factory: Callable[[str], Any] | None = None,
    aggressive: bool = False,
    strong_aggressive: bool = False,
    user_directive: str = "",
    allowance: Any = None,
) -> ResumeRewriteResult:
    try:
        template_text = read_resume_template(template_path)
    except OSError:
        template_text = None  # missing templates are handled by the paths below
    if template_text is not None and (
        "\\documentclass" not in template_text or "\\begin{document}" not in template_text
    ):
        # A saved "template" that is not a LaTeX document (one profile held a
        # pasted Lorem Ipsum web page) produced an empty PDF after spending
        # every LLM call. Say so before any of that work.
        return ResumeRewriteResult(
            status="error",
            message=(
                "Your saved resume template is not a LaTeX document (no \\documentclass / "
                "\\begin{document}). Re-upload your resume's .tex file, then run this again."
            ),
        )
    placeholders = _template_placeholders(template_text or "")
    if len(placeholders) >= 3:
        # 6 of 9 saved profiles were an unfilled sample; every build printed
        # "Job Title, Company -- City, ST" above invented bullets (2026-09-15).
        return ResumeRewriteResult(
            status="error",
            message=(
                "Your saved resume template is still the unfilled sample (it contains "
                + ", ".join(f'"{p}"' for p in list(dict.fromkeys(placeholders))[:3])
                + "). Replace those with your own jobs, projects and school, re-upload it, then run this again."
            ),
        )

    scrape = scraper or scrape_job_posting
    try:
        scraped_job = scrape(job.posting_url)
    except Exception as exc:
        # An unreachable posting used to end the build with no resume at all.
        # The Discord listing still names the role (and often company and
        # location), which is exactly what the thin-description path below
        # already tailors from and warns about.
        fallback = posting_from_listing_message(job)
        if fallback is None:
            return ResumeRewriteResult(status="error", message=f"Failed to scrape posting URL: {exc}")
        scraped_job = fallback
    else:
        # A JS-shell page "succeeds" with no description; the listing's own
        # preview text is then the better source.
        from_message = posting_from_listing_message(job)
        scraped_body = scraped_job.description.partition("Description:")[2].strip()
        if from_message is not None and len(from_message.description) > len(scraped_body) + 150:
            scraped_job = replace(scraped_job, description=f"{scraped_job.description}\n{from_message.description}")

    # Profiles whose template uses the % [category] convention get the
    # structured pipeline: the LLM only returns JSON decisions and the LaTeX is
    # rendered deterministically from template parts, so it always compiles.
    baseinfo_path = (baseinfo_paths or [DEFAULT_BASEINFO_PATH])[0]
    catalog = load_structured_profile(template_path, baseinfo_path)
    if catalog is not None:
        return _generate_structured_rewrite(
            settings,
            job,
            scraped_job,
            catalog,
            client_factory,
            aggressive=aggressive,
            strong_aggressive=strong_aggressive,
            user_directive=user_directive,
            allowance=allowance,
        )

    baseinfo = load_baseinfo_text(baseinfo_paths)
    supporting_context = load_supporting_prompt_context(support_paths, template_path=template_path)
    prompt = build_resume_rewrite_prompt(
        job, scraped_job, baseinfo, supporting_context, user_directive
    )

    provider_errors: list[str] = []
    text = ""
    used_provider: str | None = None

    # Context caching is Gemini-only; the iterator suppresses cache_name for
    # providers that do not support cachedContents to avoid silent failures.
    for provider_name, text in _iter_provider_responses(
        settings,
        prompt,
        client_factory,
        cache_name=cache_name,
        errors=provider_errors,
    ):
        # Validate LaTeX extraction before committing to this provider.
        # Some models return non-empty text that contains no valid LaTeX document
        # (e.g. a refusal, a truncated response, or a plain-text resume). Fall
        # through to the next provider in that case rather than returning
        # latex_document=None to the caller.
        _candidate: str | None = None
        try:
            _parsed_check = json.loads(text)
            if isinstance(_parsed_check, dict):
                for _key in ("rewritten_tex", "latex", "latex_document"):
                    _val = _parsed_check.get(_key)
                    if isinstance(_val, str) and "\\documentclass" in _val and "\\end{document}" in _val:
                        _candidate = _val.strip()
                        break
        except json.JSONDecodeError:
            pass
        if _candidate is None:
            _candidate = extract_latex_document(text)
        if _candidate is not None:
            used_provider = provider_name
            break
        provider_errors.append(f"{provider_name}: response contained no valid LaTeX document")

    # Not `if not text`: when every provider answered without a LaTeX document,
    # text holds the last refusal and would pass as an ok result with no resume.
    if used_provider is None:
        details = "; ".join(provider_errors) if provider_errors else "No providers attempted"
        return ResumeRewriteResult(
            status="error",
            message=f"All resume providers failed: {details}",
            prompt_preview=prompt[:500],
            scraped_job=scraped_job,
            used_cache_name=cache_name,
        )

    parsed_payload: dict[str, Any] | None = None

    # Keep response machine-readable when possible.
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            parsed_payload = parsed
        pretty_text = json.dumps(parsed, indent=2, ensure_ascii=True)
    except json.JSONDecodeError:
        pretty_text = text

    latex_document: str | None = None
    if parsed_payload is not None:
        for key in ("rewritten_tex", "latex", "latex_document"):
            value = parsed_payload.get(key)
            if not isinstance(value, str):
                continue
            candidate = value.strip()
            if "\\documentclass" in candidate and "\\end{document}" in candidate:
                latex_document = candidate
                break
    if latex_document is None:
        latex_document = extract_latex_document(text)

    return ResumeRewriteResult(
        status="ok",
        message=f"Generated tailored resume content from job posting context via {used_provider or 'unknown provider'}.",
        rewritten_resume=pretty_text,
        prompt_preview=prompt[:500],
        scraped_job=scraped_job,
        used_cache_name=cache_name,
        latex_document=latex_document,
        used_provider=used_provider or None,
    )


def build_latex_repair_prompt(broken_latex: str, compile_error_excerpt: str) -> str:
    return (
        "<task>\n"
        "The LaTeX document in <broken_latex> failed to compile with pdflatex/xelatex. "
        "The compiler's error output is in <compile_error>. Fix ONLY the syntax that is "
        "breaking compilation. Do not rewrite, reword, shorten, expand, or restructure "
        "any content — every word, bullet, section, and command that isn't the direct "
        "cause of the compile error must remain byte-for-byte identical.\n"
        "</task>\n\n"
        "<compile_error>\n"
        f"{compile_error_excerpt[-3000:]}\n"
        "</compile_error>\n\n"
        "<broken_latex>\n"
        f"{broken_latex}\n"
        "</broken_latex>\n\n"
        "<output_format>\n"
        "1. Return the complete corrected LaTeX document — not just the fixed line/section.\n"
        "2. Append exactly one <latex>...</latex> block containing that document.\n"
        "3. Do not add commentary, explanations, or markdown fences outside the tag.\n"
        "</output_format>"
    )


def generate_validated_with_providers(
    prompt: str,
    settings: GeminiSettings,
    validate: Callable[[str], Any],
    client_factory: Callable[[str], Any] | None = None,
    *,
    json_response: bool = False,
    lowest_priority_first: bool = False,
    errors: list[str] | None = None,
) -> tuple[Any, str | None]:
    """Run a prompt through the provider fallback chain (Gemini -> OpenRouter
    -> Groq) and return the first response that `validate` accepts.

    `validate` maps raw response text to a usable value, or None to reject it
    (rejection advances to the next provider). Returns (value, provider_name),
    or (None, None) when no configured provider produced an accepted response.

    `json_response` asks each provider for structured output.

    `lowest_priority_first` reverses the fallback chain, so the provider the
    resume commands reach for last is tried first here. That is for background
    or bulk work whose whole point is to leave the primary providers' quota
    free for the interactive commands. The rest of the chain still follows in
    reverse, so an unconfigured or failing last-resort provider degrades to the
    next one instead of taking the caller down.

    `errors` collects per-provider skip and failure reasons for callers that
    want to report why nothing succeeded.
    """
    candidates = None
    if lowest_priority_first:
        candidates = list(reversed(_provider_switch_candidates(settings)))

    for provider_name, text in _iter_provider_responses(
        settings,
        prompt,
        client_factory,
        json_response=json_response,
        candidates=candidates,
        errors=errors,
    ):
        value = validate(text)
        if value is not None:
            return value, provider_name
        if errors is not None:
            errors.append(f"{provider_name}: response rejected by validator")

    return None, None


def _generate_fixed_latex_with_providers(
    prompt: str,
    original_latex: str,
    settings: GeminiSettings,
    client_factory: Callable[[str], Any] | None = None,
) -> tuple[str | None, str | None]:
    """Run a LaTeX-fixing prompt through the provider fallback chain and
    return the first response containing a complete LaTeX document different
    from the input. Returns (fixed_latex, provider_name) or (None, None)."""

    def _validate(text: str) -> str | None:
        fixed = extract_latex_document(text)
        if fixed and "\\documentclass" in fixed and "\\end{document}" in fixed and fixed != original_latex:
            return fixed
        return None

    return generate_validated_with_providers(prompt, settings, _validate, client_factory)


def repair_latex_with_llm(
    broken_latex: str,
    compile_error_excerpt: str,
    settings: GeminiSettings,
    client_factory: Callable[[str], Any] | None = None,
) -> tuple[str | None, str | None]:
    """Ask an available LLM provider to fix a LaTeX document that failed to
    compile, as a last resort after the deterministic auto-fix passes in
    resume.py's `compile_latex_to_pdf` have been exhausted.

    Returns (fixed_latex, provider_name), or (None, None) if no configured
    provider produced a usable fix.
    """
    prompt = build_latex_repair_prompt(broken_latex, compile_error_excerpt)
    return _generate_fixed_latex_with_providers(prompt, broken_latex, settings, client_factory)


def repair_latex_until_compiles(
    latex_document: str,
    initial_result: Any,
    settings: GeminiSettings,
    compiler: Callable[[str], Any],
    max_rounds: int = 2,
    client_factory: Callable[[str], Any] | None = None,
) -> tuple[str, Any, str | None, int]:
    """Iteratively LLM-repair a failing LaTeX document, feeding each new
    compile error back to the model, until it compiles or rounds run out.

    A single repair pass often trades one compile error for another (fixing
    an unclosed brace can expose a bad macro further down); iterating on the
    *fresh* error each round converges where the one-shot approach gave up.

    `compiler` maps a LaTeX document to a LatexCompileResult-like object
    (duck-typed: `.status` and `.log_excerpt` are used). Returns
    (final_document, final_result, provider_name, rounds_attempted); the
    original inputs come back unchanged when no repair succeeded, so callers
    can use the result unconditionally.
    """
    current_document = latex_document
    current_result = initial_result
    rounds_attempted = 0

    for _ in range(max(0, int(max_rounds))):
        if getattr(current_result, "status", None) != "error" or not getattr(current_result, "log_excerpt", None):
            break
        fixed_latex, provider = repair_latex_with_llm(
            current_document,
            current_result.log_excerpt,
            settings,
            client_factory,
        )
        if not fixed_latex:
            break
        rounds_attempted += 1
        repaired_result = compiler(fixed_latex)
        if getattr(repaired_result, "status", None) == "ok":
            return fixed_latex, repaired_result, provider, rounds_attempted
        current_document = fixed_latex
        current_result = repaired_result

    return latex_document, initial_result, None, rounds_attempted


def build_latex_condense_prompt(latex_document: str, page_count: int, max_pages: int) -> str:
    return (
        "<task>\n"
        f"The LaTeX resume in <overflowing_latex> compiles cleanly but produces {page_count} pages; "
        f"the expected format is at most {max_pages} page(s). Reduce it to fit by commenting out the "
        "LEAST relevant bullet points using a leading % (never delete lines, never use "
        "\\begin{comment}). Prefer commenting out whole bullets over rewording. You may tighten "
        "wording only where a bullet barely wraps onto a new line. Do not remove or comment out "
        "section headers, education, contact details, or entire experience/project blocks, and do "
        "not change the preamble, packages, or any formatting commands.\n"
        "</task>\n\n"
        "<overflowing_latex>\n"
        f"{latex_document}\n"
        "</overflowing_latex>\n\n"
        "<output_format>\n"
        "1. Return the complete condensed LaTeX document — every line of the original must still be "
        "present, either active or %-commented.\n"
        "2. Append exactly one <latex>...</latex> block containing that document.\n"
        "3. Do not add commentary, explanations, or markdown fences outside the tag.\n"
        "</output_format>"
    )


#: Seconds into a build after which the optional LLM passes (grounding and
#: domain-fit audits, metric injection, skills rewrite) are skipped, exactly as
#: when their providers fail. A build on fallback providers (300s timeouts)
#: took 31 minutes end to end (2026-09-14).
OPTIONAL_PASS_TIME_BUDGET_SECONDS = 180

#: Bullet counts a deterministic refit sheds, in order, before giving up. One
#: at a time to 4, then coarser: a page 30% onto page two needed 6 (2026-09-15).
SHED_STEPS = (1, 2, 3, 4, 6, 8)
#: A last page filled below this fraction gets bullets back (see
#: fit_structured_to_pages). A full page with 0.5in margins measures ~0.95;
#: at 0.85, pages at 0.88-0.90 shipped four blank lines over the margin
#: (3 of 9 live builds, 2026-09-28).
UNDERFILL_FRACTION = 0.92
#: Text reaching further down than this does not fit, whatever the page count
#: says. Templates end sections on \vspace{-24pt}, which lets TeX pack a line
#: past the text area; with a 0.25in bottom margin it printed on the paper's
#: edge as a "1 page" build (2026-09-28). 1 - 12pt/792pt: about the band a
#: printer cannot reach.
MAX_PAGE_FILL = 0.985
#: Growth steps tried largest first; each costs one compile (~5s).
GROW_STEPS = (4, 2, 1)
#: A page still under UNDERFILL_FRACTION once no bullet can be added has its
#: spare room spread over line spacing and section gaps, within these bounds.
#: 63 replayed ephlex builds (17 bullets in the whole profile, 15 renderable)
#: stopped at 71-84% full, as did strong-mode pages of short bullets at the
#: 16-bullet ceiling (2026-09-27).
SPREAD_LINESPREADS = (1.1, 1.05, 1.025)
SPREAD_MAX_SECTION_GAP_PT = 12.0
#: Shares of the spare room tried as section gaps, largest first.
SPREAD_GAP_SHARES = (1.0, 0.5, 0.25)
SPREAD_TARGET_FILL = 0.93
#: Where a template's text area ends (layout.text_area_bottom) is what a full
#: page measures: 0.954 with a 0.5in bottom margin, 0.977 with 0.25in. The
#: fixed fractions above are the fallback when no probe can answer; against
#: them a 0.25in-margin page stopped 2.5 lines short and an ephlex page 1.5,
#: and both counted as full (13 of 30 trial builds at 93-94%, 2026-10-14).
#: A page more than FULL_SLACK_PT above that line is grown, then spread to
#: within SPREAD_SLACK_PT of it.
FULL_SLACK_PT = 9.0
SPREAD_SLACK_PT = 2.0
_LIVE_SECTION_LINE = re.compile(r"^[ \t]*\\section\*?\{", re.MULTILINE)


def _last_page(pdf_bytes: bytes | None):
    if not pdf_bytes:
        return None
    try:
        import io

        from pypdf import PdfReader

        return PdfReader(io.BytesIO(pdf_bytes)).pages[-1]
    except Exception:
        return None


def measure_page_fill(pdf_bytes: bytes | None) -> float | None:
    """How far down the last page the lowest text reaches, 0..1 (None if unknown)."""
    page = _last_page(pdf_bytes)
    if page is None:
        return None
    try:
        height = float(page.mediabox.height)
        lows: list[float] = []

        def visit(text, cm, tm, _font, _size):
            y = tm[5] * cm[3] + cm[5]
            # y <= 0 is text pypdf could not place (math-mode "$|$" header
            # separators come back at the origin), not text at the paper's
            # edge; counting it read one template as 100% full on every build.
            if text.strip() and y > 0:
                lows.append(y)

        page.extract_text(visitor_text=visit)
        return (1.0 - min(lows) / height) if lows and height else None
    except Exception:
        return None


def _fits_pages(
    result: Any, limit: int, page_fill: Callable[[bytes | None], float | None]
) -> bool:
    """Compiled, within the page budget, and no text past MAX_PAGE_FILL."""
    pages = getattr(result, "page_count", None) or 0
    if getattr(result, "status", None) != "ok" or not 0 < pages <= limit:
        return False
    fill = page_fill(getattr(result, "pdf_bytes", None))
    return fill is None or fill <= MAX_PAGE_FILL


def fill_targets(latex_document: str, compile_result: Any, compiler: Callable[[str], Any]) -> tuple[float, float]:
    """(underfilled below, spread up to) as page fill fractions for this
    document's template. Probed only for a compile that returned a PDF: a
    compiler without one cannot report the text area either."""
    if getattr(compile_result, "pdf_bytes", None):
        from . import layout

        try:
            area = layout.text_area_bottom(latex_document, compiler)
        except Exception as exc:  # the probe refines the targets; the fixed ones still work
            print(f"[resume] text area probe failed: {type(exc).__name__}: {exc}")
            area = None
        if area is not None and 0.5 < area[0] <= MAX_PAGE_FILL:
            bottom, paper_pt = area
            return bottom - FULL_SLACK_PT / paper_pt, bottom - SPREAD_SLACK_PT / paper_pt
    return UNDERFILL_FRACTION, SPREAD_TARGET_FILL


def spread_to_fill(
    latex_document: str,
    compile_result: Any,
    max_pages: int,
    compiler: Callable[[str], Any],
    page_fill: Callable[[bytes | None], float | None] = measure_page_fill,
    targets: tuple[float, float] | None = None,
) -> tuple[str, Any]:
    """Spread an underfilled page's spare room over its layout, no content added.

    Tries the largest SPREAD_LINESPREADS step that still fits the page budget,
    then widens the gap before each section after the first by up to
    SPREAD_MAX_SECTION_GAP_PT, aiming at the template's spread target
    (fill_targets). Every step is compiled and kept only if it still fits and
    fills more, so the result is never worse than the input.
    """
    limit = max(1, int(max_pages))
    fill = page_fill(getattr(compile_result, "pdf_bytes", None))
    begin = latex_document.find("\\begin{document}")
    if fill is None or begin < 0:
        return latex_document, compile_result
    underfill, target = targets or fill_targets(latex_document, compile_result, compiler)
    if fill >= underfill:
        return latex_document, compile_result
    begin += len("\\begin{document}")
    head, body = latex_document[:begin], latex_document[begin:]

    def attempt(candidate: str):
        result = compiler(candidate)
        if not _fits_pages(result, limit, page_fill):
            return None
        new_fill = page_fill(getattr(result, "pdf_bytes", None))
        return (result, new_fill) if new_fill is not None else None

    best_doc, best_result, best_fill = latex_document, compile_result, fill
    for spread in SPREAD_LINESPREADS:
        candidate = f"{head}\n\\linespread{{{spread}}}\\selectfont{body}"
        outcome = attempt(candidate)
        if outcome and outcome[1] > best_fill:
            best_doc, (best_result, best_fill) = candidate, outcome
            break

    page = _last_page(getattr(best_result, "pdf_bytes", None))
    sections = list(_LIVE_SECTION_LINE.finditer(best_doc, pos=best_doc.find("\\begin{document}")))[1:]
    if page is not None and sections and best_fill < target:
        spare_pt = (target - best_fill) * float(page.mediabox.height)
        # Halved on overflow: 7.7pt over three headings with 9.7pt to spare
        # still broke the page (the last line's depth and the heading glue
        # count too), and giving up there left three ephlex builds 1.5 lines
        # short (2026-10-14).
        for share in SPREAD_GAP_SHARES:
            gap = min(SPREAD_MAX_SECTION_GAP_PT, share * spare_pt / len(sections))
            candidate = best_doc
            for match in reversed(sections):
                candidate = f"{candidate[:match.start()]}\\vspace{{{gap:.1f}pt}}\n{candidate[match.start():]}"
            outcome = attempt(candidate)
            if outcome and outcome[1] > best_fill:
                best_doc, (best_result, best_fill) = candidate, outcome
                break
    return best_doc, best_result


#: Layout-model fit (see _fit_by_layout): bullets tried either side of the
#: rendered count, and compiles spent confirming a prediction before the
#: compile-and-measure loop takes over.
LAYOUT_FIT_RANGE = 8
LAYOUT_FIT_COMPILES = 3


def _fit_by_layout(
    latex_document: str,
    compile_result: Any,
    refit: Callable[[int], tuple[str, int]],
    compiler: Callable[[str], Any],
    page_fill: Callable[[bytes | None], float | None],
    targets: tuple[float, float] | None = None,
) -> tuple[str, Any, int] | None:
    """One page by prediction instead of trial compiles.

    Renders every bullet count within LAYOUT_FIT_RANGE, has the layout model
    (one probe compile, font-exact line breaking) predict which fit on the
    page, with and without autofit, and compiles the fullest to confirm. None
    when the model cannot measure this template or no prediction held up.
    """
    from . import layout

    options: dict[str, int] = {latex_document: 0}
    for n in range(-LAYOUT_FIT_RANGE, LAYOUT_FIT_RANGE + 1):
        if n:
            doc, removed = refit(n)
            options.setdefault(doc, removed)
    metrics = layout.measure_layout(list(options), compiler)
    if metrics is None or not metrics.anchors:
        return None
    ranked: list[tuple[int, bool, str]] = []
    for doc, removed in options.items():
        fitted = layout.autofit(doc, metrics)[0]
        for variant in (doc, fitted) if fitted != doc else (doc,):
            over = metrics.overflow(variant)
            if over is not None and over <= 0:
                ranked.append((removed, variant is fitted, variant))
                break  # autofit only when the plain page does not fit
    ranked.sort(key=lambda item: (item[0], item[1]))  # most bullets, then plain
    for removed, _autofit, doc in ranked[:LAYOUT_FIT_COMPILES]:
        result = compile_result if doc == latex_document else compiler(doc)
        if _fits_pages(result, 1, page_fill):
            doc, result = spread_to_fill(doc, result, 1, compiler, page_fill, targets)
            return doc, result, removed
    return None


def fit_structured_to_pages(
    latex_document: str,
    compile_result: Any,
    max_pages: int,
    refit: Callable[[int], tuple[str, int]] | None,
    compiler: Callable[[str], Any],
    page_fill: Callable[[bytes | None], float | None] = measure_page_fill,
) -> tuple[str, Any, int]:
    """Fit a structured build to its page budget by re-rendering, no LLM.

    Overflow (too many pages, or text past MAX_PAGE_FILL): shed bullets by the
    renderer's depth-first rules until it fits.
    Underfilled (below fill_targets: short of the template's text area bottom,
    or UNDERFILL_FRACTION where it cannot be probed): add bullets back, largest step that fits,
    then spread_to_fill whatever room no bullet could take.
    Capacity is template-specific, so the compile is the measurement. Returns
    (document, compile_result, bullets_removed); negative means bullets added.
    """
    pages = getattr(compile_result, "page_count", None)
    limit = max(1, int(max_pages))
    if refit is None or getattr(compile_result, "status", None) != "ok" or not pages:
        return latex_document, compile_result, 0
    targets = fill_targets(latex_document, compile_result, compiler)
    underfill = targets[0]
    already_full = _fits_pages(compile_result, limit, page_fill) and (
        (page_fill(getattr(compile_result, "pdf_bytes", None)) or 1.0) >= underfill
    )
    # The model reads its probe back from the PDF; a compiler that returns no
    # PDF bytes cannot answer one.
    if limit == 1 and not already_full and getattr(compile_result, "pdf_bytes", None):
        try:
            fitted = _fit_by_layout(latex_document, compile_result, refit, compiler, page_fill, targets)
        except Exception as exc:  # the model is an optimisation; the loop below is the fallback
            print(f"[resume] layout fit failed, using compile loop: {type(exc).__name__}: {exc}")
            fitted = None
        if fitted is not None:
            return fitted
    tried: set[str] = set()
    if _fits_pages(compile_result, limit, page_fill):
        fill = page_fill(getattr(compile_result, "pdf_bytes", None))
        if fill is None or fill >= underfill:
            return latex_document, compile_result, 0
        # Greedy: keep the largest step that still fits, then re-measure. One
        # step and done left a fifth of a page blank (2026-09-15).
        best, added = (latex_document, compile_result, 0), 0
        for more in GROW_STEPS:
            while True:
                candidate, removed = refit(-(added + more))
                if removed >= -added or candidate in tried:
                    break  # nothing left to add at this step
                tried.add(candidate)
                result = compiler(candidate)
                if not _fits_pages(result, limit, page_fill):
                    break
                best, added = (candidate, result, removed), -removed
                fill = page_fill(getattr(result, "pdf_bytes", None))
                if fill is None or fill >= underfill:
                    return best
        # Out of bullets that fit: spread what room is left instead.
        doc, result = spread_to_fill(best[0], best[1], limit, compiler, page_fill, targets)
        return doc, result, best[2]
    for fewer in SHED_STEPS:
        candidate, removed = refit(fewer)
        # A step may remove more than asked when the trim drops a whole entry;
        # giving up there shipped a 2-page resume that one more bullet fixed
        # (2026-09-15). The step count above is the bound.
        if candidate in tried or candidate == latex_document:
            continue  # this step rendered the same page as a previous one
        tried.add(candidate)
        result = compiler(candidate)
        if _fits_pages(result, limit, page_fill):
            # A step that dropped a whole entry can leave the page short.
            doc, result = spread_to_fill(candidate, result, limit, compiler, page_fill, targets)
            return doc, result, removed
    return latex_document, compile_result, 0


def condense_latex_if_overflowing(
    latex_document: str,
    compile_result: Any,
    max_pages: int,
    settings: GeminiSettings,
    compiler: Callable[[str], Any],
    client_factory: Callable[[str], Any] | None = None,
) -> tuple[str, Any, str | None]:
    """If a compiled resume exceeds the page budget, ask an LLM to comment
    out the least-relevant bullets and recompile. Strictly best-effort: the
    condensed version is only adopted when it compiles AND has fewer pages
    than the original, so the caller can never end up worse off.

    Returns (document, compile_result, provider_name); provider_name is None
    when the original was kept.
    """
    page_count = getattr(compile_result, "page_count", None)
    if (
        getattr(compile_result, "status", None) != "ok"
        or not page_count
        or page_count <= max(1, int(max_pages))
    ):
        return latex_document, compile_result, None

    prompt = build_latex_condense_prompt(latex_document, page_count, max_pages)
    condensed_latex, provider = _generate_fixed_latex_with_providers(prompt, latex_document, settings, client_factory)
    if not condensed_latex:
        return latex_document, compile_result, None

    condensed_result = compiler(condensed_latex)
    condensed_pages = getattr(condensed_result, "page_count", None)
    if (
        getattr(condensed_result, "status", None) == "ok"
        and condensed_pages is not None
        and condensed_pages < page_count
    ):
        return condensed_latex, condensed_result, provider

    return latex_document, compile_result, None


def extract_job_urls(lines: list[str], message_content: str) -> tuple[str | None, str | None]:
    posting_url: str | None = None
    apply_url: str | None = None

    for line in lines[1:]:
        lowered = line.lower()
        if lowered.startswith("apply:"):
            apply_url = apply_url or extract_first_url(line)
            continue
        posting_url = posting_url or extract_first_url(line)

    return posting_url or extract_first_url(message_content), apply_url


def extract_job_context_from_message(message_content: str) -> JobContext | None:
    lines = extract_message_lines(message_content)
    if not lines:
        return None

    posting_url, apply_url = extract_job_urls(lines, message_content)
    # A bare link is not a title: a pasted LinkedIn profile URL was built
    # against as a job named "https://www.linkedin.com/in/..." (2026-09-15).
    title = next((line for line in lines if not re.fullmatch(r"<?https?://\S+>?", line.strip())), None)
    if posting_url is None or title is None:
        return None

    return JobContext(
        title=clean_title(title),
        posting_url=posting_url,
        apply_url=apply_url,
        source_message=message_content.strip(),
    )