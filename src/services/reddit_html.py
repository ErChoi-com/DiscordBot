"""Parse old.reddit.com listing pages into plain post rows.

Reddit has 403-blocked the listing ``.json`` endpoints for the bot since
2026-11-03, while the HTML pages still load in the logged-in browser. Each
post on an old.reddit listing is a ``div.thing`` whose ``data-*`` attributes
carry what the watcher needs, so no JavaScript has to run.
"""
from __future__ import annotations

from typing import Any

from bs4 import BeautifulSoup, Tag

REDDIT_ORIGIN = "https://www.reddit.com"


def _absolute(url: str) -> str:
    """Make a reddit-relative URL absolute on www.reddit.com.

    Permalinks must live on www, not old, so dedup and seen URLs keep matching
    what the RSS and JSON layers stored.
    """
    url = url.strip()
    if url.startswith("/"):
        return REDDIT_ORIGIN + url
    return url


def _flag(thing: Tag, name: str) -> bool:
    return str(thing.get(name) or "").lower() == "true"


def _row(thing: Tag) -> dict[str, Any] | None:
    fullname = str(thing.get("data-fullname") or "")
    if not fullname.startswith("t3_"):
        return None
    title_tag = thing.select_one("a.title")
    flair_tag = thing.select_one("span.linkflairlabel")
    try:
        created_utc: int | None = int(str(thing.get("data-timestamp") or "")) // 1000
    except ValueError:
        created_utc = None
    flair = ""
    if flair_tag is not None:
        flair = str(flair_tag.get("title") or flair_tag.get_text(strip=True))
    permalink = _absolute(str(thing.get("data-permalink") or ""))
    return {
        "id": fullname[3:],
        "title": title_tag.get_text(strip=True) if title_tag is not None else "",
        "url": _absolute(str(thing.get("data-url") or "")) or permalink,
        "permalink": permalink,
        "created_utc": created_utc,
        "stickied": "stickied" in (thing.get("class") or []),
        "promoted": _flag(thing, "data-promoted"),
        "nsfw": _flag(thing, "data-nsfw"),
        "spoiler": _flag(thing, "data-spoiler"),
        "is_gallery": _flag(thing, "data-is-gallery"),
        "flair": flair,
    }


def parse_old_listing(html: str) -> list[dict[str, Any]] | None:
    """Return the posts on an old.reddit listing page, in page order.

    Returns None when the page has no ``#siteTable`` (a block page, an
    over-18 or quarantine interstitial, a missing subreddit), so the caller
    can tell "not a listing" apart from "a listing with no posts".
    """
    soup = BeautifulSoup(html, "html.parser")
    table = soup.select_one("#siteTable")
    if table is None:
        return None
    rows = []
    for thing in table.select("div.thing[data-fullname]"):
        row = _row(thing)
        if row is not None:
            rows.append(row)
    return rows


def is_logged_in(html: str) -> bool:
    """True when the old.reddit header shows a signed-in account (a logout form)."""
    return 'action="https://old.reddit.com/logout"' in html or "class=\"logout" in html


def old_listing_url(sub: str, listing: str, time_filter: str, limit: int) -> str:
    """URL of an old.reddit listing page; old reddit caps ``limit`` at 100."""
    sort = listing if listing in ("hot", "new", "rising", "top", "controversial") else "new"
    limit = max(1, min(100, int(limit)))
    url = f"https://old.reddit.com/r/{sub}/{sort}/?limit={limit}"
    if sort in ("top", "controversial"):
        url += f"&t={time_filter}"
    return url
