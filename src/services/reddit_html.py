"""Parse reddit.com listing HTML into plain post rows.

Reddit has 403-blocked the listing ``.json`` endpoints for the bot since
2026-11-03, and since 2026-12-29 it redirects old.reddit.com listings to the
new site. A new-site subreddit page carries only 3 posts until its scripts
run, so the bot reads the feed partial that page itself loads: about 25 posts,
server-rendered, each a ``shreddit-post`` element whose attributes carry what
the watcher needs.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any
from urllib.parse import urlencode

from bs4 import BeautifulSoup, Tag

REDDIT_ORIGIN = "https://www.reddit.com"
_FEED_ROUTE = "community-more-posts"


def _absolute(url: str) -> str:
    """Make a reddit-relative URL absolute on www.reddit.com, so dedup and seen
    URLs keep matching what the RSS and JSON layers stored."""
    url = url.strip()
    if url.startswith("/"):
        return REDDIT_ORIGIN + url
    return url


def _created_utc(post: Tag) -> int | None:
    try:
        return int(datetime.fromisoformat(str(post.get("created-timestamp") or "")).timestamp())
    except ValueError:
        return None


def _row(post: Tag) -> dict[str, Any] | None:
    fullname = str(post.get("id") or "")
    if not fullname.startswith("t3_"):
        return None
    flair_tag = post.select_one("shreddit-post-flair")
    permalink = _absolute(str(post.get("permalink") or ""))
    # Flags are bare attributes (``nsfw=""``): present means true.
    return {
        "id": fullname[3:],
        "title": str(post.get("post-title") or "").strip(),
        "url": _absolute(str(post.get("content-href") or "")) or permalink,
        "permalink": permalink,
        "created_utc": _created_utc(post),
        "stickied": post.has_attr("stickied"),
        "nsfw": post.has_attr("nsfw"),
        "spoiler": post.has_attr("spoiler"),
        "is_gallery": post.has_attr("gallery") or post.get("post-type") == "gallery",
        "flair": " ".join(flair_tag.get_text(" ").split()) if flair_tag is not None else "",
    }


def parse_listing(html: str) -> list[dict[str, Any]] | None:
    """Return the posts in a feed partial, in feed order. Ads are separate
    ``shreddit-ad-post`` elements and never match.

    Returns None when the page is not a listing (a block page, a missing
    subreddit, posts in markup this parser can't read), so the caller can tell
    that apart from a listing with no posts. Reddit answers 200 for a missing
    subreddit too; only a real feed has the ``faceplate-batch`` wrapper.
    """
    soup = BeautifulSoup(html, "html.parser")
    rows = [row for row in map(_row, soup.select("shreddit-post")) if row is not None]
    if rows:
        return rows
    is_feed = soup.select_one(f'shreddit-app[routename="{_FEED_ROUTE}"] faceplate-batch') is not None
    return [] if is_feed and "t3_" not in html else None


def is_logged_in(html: str) -> bool:
    """True when the page was rendered for a signed-in account."""
    return 'user-logged-in="true"' in html


def listing_url(sub: str, listing: str, time_filter: str) -> str:
    """URL of a subreddit's feed partial. Reddit fixes its size at about 25 posts."""
    sort = listing if listing in ("hot", "new", "rising", "top", "controversial") else "new"
    params = {"name": sub}
    if sort in ("top", "controversial"):
        params["t"] = time_filter.upper()
    return f"{REDDIT_ORIGIN}/svc/shreddit/{_FEED_ROUTE}/{sort}/?{urlencode(params)}"
