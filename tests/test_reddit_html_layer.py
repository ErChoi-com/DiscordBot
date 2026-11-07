"""The Playwright layer reads old.reddit listing HTML (listing .json is 403'd
since 2026-11-03) and fills galleries from single-post .json. Fixtures are
real pages captured 2026-11-07 from the bot's logged-in Chrome."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from services import browser_service, reddit_html, reddit_service

FIXTURES = Path(__file__).parent / "fixtures" / "reddit"
LISTING = (FIXTURES / "old_listing_mechanicalkeyboards.html").read_text(encoding="utf-8")
GALLERY_POST = json.loads((FIXTURES / "post_1xq3lt4.json").read_text(encoding="utf-8"))
GALLERY_MEDIA_IDS = ["wd3yt0lb760i1", "rfidxfvc760i1", "dyg735sd760i1"]
BLOCK_PAGE = (
    "<html><body><h1>whoa there, pardner!</h1><p>You've been blocked by network security."
    "</p></body></html>"
)
PERMALINK = "https://www.reddit.com/r/MechanicalKeyboards/comments/"


def _set_attr(html: str, fullname: str, attr: str, value: str) -> str:
    """Rewrite one data-* attribute on one post's opening tag."""
    tag = re.search(rf'<div [^>]*data-fullname="{fullname}"[^>]*>', html)
    assert tag, fullname
    new_tag, n = re.subn(rf'{attr}="[^"]*"', f'{attr}="{value}"', tag.group(0))
    assert n == 1, (fullname, attr)
    return html[: tag.start()] + new_tag + html[tag.end():]


@pytest.fixture
def browser(monkeypatch):
    """Stub the browser: listing HTML per test, per-post JSON only for the gallery."""
    calls: dict[str, list[str]] = {"html": [], "json": []}
    state = {"page": LISTING}

    def fetch_html(url, timeout_ms=20_000):
        calls["html"].append(url)
        return state["page"]

    def fetch_json(url, timeout_ms=15_000):
        calls["json"].append(url)
        return GALLERY_POST if "/comments/1xq3lt4.json" in url else None

    monkeypatch.setattr(browser_service, "ensure_ready", lambda: True)
    monkeypatch.setattr(browser_service, "fetch_html", fetch_html)
    monkeypatch.setattr(browser_service, "fetch_json", fetch_json)
    reddit_service._playwright_consecutive_failures = 0
    reddit_service._playwright_breaker_open_until = 0.0
    return calls, state


def _scrape(mode: str = "all", **overrides):
    args = dict(
        sub="MechanicalKeyboards", listing="hot", tf="day", max_items=10, cutoff_unix=None,
        seen_lookup=None, include_nsfw=False, include_spoiler=False, wanted_flairs=set(), mode=mode,
    )
    args.update(overrides)
    return reddit_service._scrape_via_playwright(**args)


def test_parser_reads_every_post_with_www_permalinks():
    rows = reddit_html.parse_old_listing(LISTING)
    assert [r["id"] for r in rows] == ["1xpy1be", "1xq3lt4", "1xqb0ag", "1xpyxha", "1xp58j1", "1xpcepa"]
    assert [r["stickied"] for r in rows] == [True, False, False, False, False, False]
    gallery = rows[1]
    assert gallery["is_gallery"] and gallery["url"] == "https://www.reddit.com/gallery/1xq3lt4"
    assert gallery["title"] == "Masterpiece !" and gallery["flair"] == "Builds"
    assert gallery["created_utc"] == 1794048611  # data-timestamp is milliseconds
    assert all(r["permalink"].startswith(PERMALINK) for r in rows)
    # A self post's relative data-url becomes the absolute www permalink.
    assert rows[4]["url"] == rows[4]["permalink"]
    assert reddit_html.is_logged_in(LISTING)


def test_parser_tells_a_block_page_from_an_empty_listing():
    assert reddit_html.parse_old_listing(BLOCK_PAGE) is None
    assert reddit_html.parse_old_listing('<div id="siteTable" class="sitetable"></div>') == []


def test_listing_url_clamps_limit_and_only_top_takes_a_time_filter():
    assert reddit_html.old_listing_url("x", "hot", "day", 300) == "https://old.reddit.com/r/x/hot/?limit=100"
    assert reddit_html.old_listing_url("x", "top", "week", 30) == "https://old.reddit.com/r/x/top/?limit=30&t=week"
    assert reddit_html.old_listing_url("x", "bogus", "day", 5) == "https://old.reddit.com/r/x/new/?limit=5"


def test_all_mode_fills_the_gallery_and_keeps_listing_links_for_the_rest(browser):
    calls, _ = browser
    items = _scrape("all")
    by_id = {i["id"]: i for i in items}

    assert calls["html"] == ["https://old.reddit.com/r/MechanicalKeyboards/hot/?limit=30"]
    assert "1xpy1be" not in by_id  # stickied
    assert [i["id"] for i in items] == ["1xq3lt4", "1xqb0ag", "1xpyxha", "1xp58j1", "1xpcepa"]

    gallery = by_id["1xq3lt4"]
    assert gallery["type"] == "image"
    assert [re.search(r"redd\.it/(\w+)\.", u).group(1) for u in gallery["gallery_links"]] == GALLERY_MEDIA_IDS
    assert gallery["link"] == gallery["gallery_links"][0]
    assert gallery["permalink"] == PERMALINK + "1xq3lt4/masterpiece/"

    # The video's .json failed to load: it degrades to the v.redd.it link.
    assert (by_id["1xqb0ag"]["type"], by_id["1xqb0ag"]["link"]) == ("video", "https://v.redd.it/6my9n353080i1")
    assert (by_id["1xpyxha"]["type"], by_id["1xpyxha"]["link"]) == ("image", "https://i.redd.it/ngzb04mfq40i1.jpeg")
    assert (by_id["1xp58j1"]["type"], by_id["1xp58j1"]["link"]) == ("link", by_id["1xp58j1"]["permalink"])

    # Only posts whose media the listing can't show cost a per-post fetch.
    assert calls["json"] == [
        "https://www.reddit.com/comments/1xq3lt4.json?raw_json=1",
        "https://www.reddit.com/comments/1xqb0ag.json?raw_json=1",
    ]
    assert reddit_service._playwright_consecutive_failures == 0


def test_image_mode_drops_video_and_self_posts_without_fetching_them(browser):
    calls, _ = browser
    items = _scrape("image")
    assert [i["id"] for i in items] == ["1xq3lt4", "1xpyxha", "1xpcepa"]
    assert calls["json"] == ["https://www.reddit.com/comments/1xq3lt4.json?raw_json=1"]


def test_link_mode_posts_permalinks_and_still_lists_gallery_images(browser):
    calls, _ = browser
    items = _scrape("link")
    assert all(i["type"] == "link" and i["link"] == i["permalink"] for i in items)
    assert len(next(i for i in items if i["id"] == "1xq3lt4")["gallery_links"]) == 3
    assert calls["json"] == ["https://www.reddit.com/comments/1xq3lt4.json?raw_json=1"]


def test_watcher_filters_apply_to_listing_rows(browser):
    _, state = browser
    page = _set_attr(LISTING, "t3_1xpyxha", "data-nsfw", "true")
    page = _set_attr(page, "t3_1xpcepa", "data-promoted", "true")
    page = _set_attr(page, "t3_1xp58j1", "data-spoiler", "true")
    state["page"] = page

    ids = [i["id"] for i in _scrape("all")]
    assert ids == ["1xq3lt4", "1xqb0ag"]  # nsfw, promoted and spoiler rows gone
    assert "1xpyxha" in [i["id"] for i in _scrape("all", include_nsfw=True)]

    assert [i["id"] for i in _scrape("all", wanted_flairs={"photos"})] == ["1xqb0ag"]
    assert [i["id"] for i in _scrape("all", seen_lookup={"1xq3lt4"})] == ["1xqb0ag"]
    # 1794040000 sits between the image (…30731) and the gallery (…48611).
    assert [i["id"] for i in _scrape("all", cutoff_unix=1794040000)] == ["1xq3lt4", "1xqb0ag"]
    seen_url = {"https://i.redd.it/ngzb04mfq40i1.jpeg"}
    assert "1xpyxha" not in [i["id"] for i in _scrape("all", include_nsfw=True, seen_url_set=seen_url)]


def test_block_page_falls_through_and_counts_against_the_breaker(browser, capsys):
    calls, state = browser
    state["page"] = BLOCK_PAGE
    assert _scrape("all") is None
    assert reddit_service._playwright_consecutive_failures == 1
    assert "page had no post listing" in capsys.readouterr().out
    assert calls["json"] == []


def test_logged_out_listing_still_parses_but_says_so(browser, capsys):
    _, state = browser
    state["page"] = re.sub(r'<form action="https://old\.reddit\.com/logout"[^>]*></form>', "", LISTING)
    assert len(_scrape("all")) == 5
    assert "without the reddit_session login" in capsys.readouterr().out


def test_rss_gallery_supplement_fetches_only_the_posts_it_needs(browser):
    calls, _ = browser
    rss_items = [
        {"id": "1xq3lt4", "link": "https://www.reddit.com/gallery/1xq3lt4", "gallery_links": []},
        {"id": "1xpyxha", "link": "https://i.redd.it/ngzb04mfq40i1.jpeg", "gallery_links": []},
    ]
    out = reddit_service._supplement_rss_galleries(
        rss_items, sub="MechanicalKeyboards", listing="hot", tf="day", max_items=10,
        cutoff_unix=None, mode="image", user_agent="test", fingerprint_seed=0, proxy_url=None,
    )
    assert len(out[0]["gallery_links"]) == 3 and out[0]["link"] == out[0]["gallery_links"][0]
    assert out[1]["gallery_links"] == []
    assert calls["html"] == []
    assert calls["json"] == ["https://www.reddit.com/comments/1xq3lt4.json?raw_json=1"]
