"""What one ZipRecruiter search page says about each posting.

The ld+json ItemList is the only place the posting URLs survive: the card
anchors point at company profiles (/co/...) and refine-search links. Each
job's company, location and exact post time come from the metadata the page
embeds, matched to the ItemList by `jid`, with the rendered cards and the
employer slug in the posting URL as fallbacks.

Captured live on 2026-10-19, the redesign dropped the card test ids the card
reader looks for, moved each job's metadata after its seat id instead of
before it, and wrote the post time as a protobuf Timestamp. Until this read
the metadata, 64 of 70 ZipRecruiter posts that week went out with no company.
"""
from __future__ import annotations

import bisect
import json
import re
from datetime import datetime, timezone
from urllib.parse import unquote, urlparse

from bs4 import BeautifulSoup

_LD_JSON_RE = re.compile(r'<script[^>]+type="application/ld\+json"[^>]*>(.*?)</script>', re.S)
JID_RE = re.compile(r"jid=([0-9a-f]+)")
_SEAT_RE = re.compile(r'"openSeatId":"([0-9a-f]+)"')
# The 2026-07 page wrote the stamp as an ISO string; the 2026-10 redesign
# writes a protobuf Timestamp object ({"seconds": "1792437477", ...}).
_POSTED_RE = re.compile(r'"rollingPostedAtUtc":(?:"([^"]+)"|\{[^{}]*?"seconds":"?(\d+))')
# "$typeName" leads the object only on the redesigned page.
_COMPANY_RE = re.compile(
    r'"company":\{(?:"\$typeName":"[^"]*",)?"id":"[^"]*","name":"((?:[^"\\]|\\.)*)"'
)
# The job's LocationObject; the search's own {"location": "Toronto, ON", ...}
# carries no displayName and so never matches.
_PLACE_RE = re.compile(r'"location":\{[^{}]*?"displayName":"((?:[^"\\]|\\.)*)"')
_COMPANY_SLUG_RE = re.compile(r"/c/([^/]+)/Job/")


def ld_json_items(html: str) -> list[dict[str, str]]:
    """Ordered title/URL pairs from the search page's ld+json ItemList."""
    for match in _LD_JSON_RE.finditer(html):
        try:
            data = json.loads(match.group(1).strip())
        except ValueError:
            continue
        if not isinstance(data, dict) or data.get("@type") != "ItemList":
            continue
        items: list[dict[str, str]] = []
        for entry in data.get("itemListElement") or []:
            if not isinstance(entry, dict):
                continue
            title = str(entry.get("name") or "").strip()
            job_url = str(entry.get("url") or "").strip()
            if title and job_url:
                items.append({"title": title, "job_url": job_url})
        if items:
            return items
    return []


def card_details(html: str) -> list[dict[str, str]]:
    """Per-card company/location in the same order as the ItemList entries."""
    soup = BeautifulSoup(html, "html.parser")
    details: list[dict[str, str]] = []
    for card in soup.select("div.job_result_two_pane_v2"):
        # Each card is rendered twice (mobile + desktop panes) with identical
        # values, so the first node of each kind is the one to read.
        company = card.select_one('[data-testid="job-card-company"]')
        card_location = card.select_one('[data-testid="job-card-location"]')
        details.append({
            "company": company.get_text(" ", strip=True) if company else "",
            "location": card_location.get_text(" ", strip=True) if card_location else "",
        })
    return details


def _json_string(raw: str) -> str:
    """A JSON string body ("Interac \\u0026 Co") as text, or *raw* if it is not one."""
    try:
        value = json.loads(f'"{raw}"')
    except ValueError:
        return raw
    return value if isinstance(value, str) else raw


def _stamp(match: re.Match[str]) -> str:
    if match.group(1):
        return match.group(1)
    moment = datetime.fromtimestamp(int(match.group(2)), tz=timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _place(display_name: str) -> str:
    # "Toronto, ON CA M5H 3S5" -> "Toronto, ON": the country code and postal
    # code after the province are the location object's, not the place name.
    return re.sub(r"^(.*?,\s*[A-Z]{2})\s+[A-Z]{2}\b.*$", r"\1", _json_string(display_name).strip())


def _slug_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def job_metadata(html: str, job_urls: list[str]) -> dict[str, dict[str, str]]:
    """Map a posting's `jid` to its company, location and exact post time.

    ZipRecruiter's own date filter is day-granular (`days=N`); the stamp here
    is to the second, which lets callers apply an exact hours_old window.

    The metadata is JSON escaped inside a JS string, with an `openSeatId` equal
    to the ld+json `jid`. Its objects nest `listingKey` fields, so they cannot
    be split into one block per job. What holds is that each job's fields sit
    between its own seat id and a neighbour's -- but on which side changed
    with the 2026-10 redesign: the old page wrote them before the seat id, the
    new one after it. Read both ways, the right one is the one whose companies
    agree with the employer slug in each posting URL (/c/Nvidia/Job/...);
    reading the wrong way hands every job its neighbour's employer, which is
    worse than no employer at all.
    """
    text = html.replace('\\"', '"')
    seats = [(m.start(), m.group(1)) for m in _SEAT_RE.finditer(text)]
    if not seats:
        return {}
    fields = {
        "company": [(m.start(), _json_string(m.group(1)).strip()) for m in _COMPANY_RE.finditer(text)],
        "location": [(m.start(), _place(m.group(1))) for m in _PLACE_RE.finditer(text)],
        "date_posted": [(m.start(), _stamp(m)) for m in _POSTED_RE.finditer(text)],
    }
    slugs: dict[str, str] = {}
    for url in job_urls:
        jid = JID_RE.search(url)
        slug = _COMPANY_SLUG_RE.search(urlparse(url).path)
        if jid and slug:
            slugs[jid.group(1)] = _slug_key(unquote(slug.group(1)))

    def read(after_seat: bool) -> dict[str, dict[str, str]]:
        found: dict[str, dict[str, str]] = {}
        for index, (offset, seat) in enumerate(seats):
            if seat in found:
                continue
            if after_seat:
                low = offset
                high = seats[index + 1][0] if index + 1 < len(seats) else len(text)
            else:
                low = seats[index - 1][0] if index else 0
                high = offset
            meta: dict[str, str] = {}
            for name, values in fields.items():
                offsets = [at for at, _ in values]
                pick = (bisect.bisect_left(offsets, low) if after_seat
                        else bisect.bisect_left(offsets, high) - 1)
                if 0 <= pick < len(values) and low <= values[pick][0] < high and values[pick][1]:
                    meta[name] = values[pick][1]
            found[seat] = meta
        return found

    def score(found: dict[str, dict[str, str]]) -> tuple[int, int]:
        agree = sum(
            1 for seat, meta in found.items()
            if seat in slugs and _slug_key(meta.get("company", "")) == slugs[seat]
        )
        return agree, sum(1 for meta in found.values() if meta.get("company"))

    return max((read(False), read(True)), key=score)


def slug_company(job_url: str) -> str:
    """The employer as the posting URL spells it, when that is a readable name.

    "/c/La-Rose-Italian-Bakery-&-Delicatessen/Job/" reads as a name; an
    obfuscated tenant code ("/c/L3HHCM20/Job/") does not, and is left out.
    """
    match = _COMPANY_SLUG_RE.search(urlparse(job_url).path)
    if not match:
        return ""
    slug = unquote(match.group(1)).strip()
    if not re.search(r"[A-Za-z]", slug) or re.search(r"\d", slug):
        return ""
    return re.sub(r"\s+", " ", slug.replace("-", " ")).strip()
