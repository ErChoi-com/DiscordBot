"""The Playwright layer reads the new site's feed partial (listing .json is
403'd since 2026-11-03, old.reddit redirects since 2026-12-29) and fills
galleries from single-post .json. Fixtures are real posts captured 2026-12-30
from the bot's logged-in Chrome, trimmed to the attributes that matter; the ad
is made up."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from services import browser_service, reddit_html, reddit_service

FIXTURES = Path(__file__).parent / "fixtures" / "reddit"
LISTING = (FIXTURES / "feed_mechanicalkeyboards.html").read_text(encoding="utf-8")
GALLERY_POST = json.loads((FIXTURES / "post_1yxbajv.json").read_text(encoding="utf-8"))
GALLERY_MEDIA_IDS = ["pzy7i7tbgpai1", "dzqi1btbgpai1", "zqj04dtbgpai1", "gy03ectbgpai1"]
BLOCK_PAGE = (
    "<html><body><h1>whoa there, pardner!</h1><p>You've been blocked by network security."
    "</p></body></html>"
)
PERMALINK = "https://www.reddit.com/r/MechanicalKeyboards/comments/"


def _flag_post(html: str, fullname: str, flag: str) -> str:
    """Add a bare flag attribute (``nsfw=""``) to one post, as Reddit writes it."""
    marked, n = re.subn(rf'(<shreddit-post [^>]*id="{fullname}")', rf'\1 {flag}=""', html)
    assert n == 1, fullname
    return marked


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
        return GALLERY_POST if "/comments/1yxbajv.json" in url else None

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
    rows = reddit_html.parse_listing(LISTING)
    assert [r["id"] for r in rows] == ["1yx1iqb", "1yxbajv", "1ywattd", "1yx5w81", "1ywugib", "1yw6x0e"]
    assert [r["stickied"] for r in rows] == [True, False, False, False, False, False]
    gallery = rows[1]
    assert gallery["is_gallery"] and gallery["url"] == "https://www.reddit.com/gallery/1yxbajv"
    assert gallery["title"] == "Locus" and gallery["flair"] == "Builds"
    assert gallery["created_utc"] == 1798640278
    assert all(r["permalink"].startswith(PERMALINK) for r in rows)
    # A self post links to its own permalink.
    assert rows[4]["url"] == rows[4]["permalink"]
    assert reddit_html.is_logged_in(LISTING)


def test_parser_tells_a_block_page_from_an_empty_listing():
    assert reddit_html.parse_listing(BLOCK_PAGE) is None
    empty = '<shreddit-app routename="community-more-posts"><faceplate-batch></faceplate-batch></shreddit-app>'
    assert reddit_html.parse_listing(empty) == []
    # Reddit answers 200 for a missing subreddit: the same page, no feed wrapper.
    assert reddit_html.parse_listing('<shreddit-app routename="community-more-posts"></shreddit-app>') is None


def test_renamed_post_markup_is_a_failure_not_an_empty_listing():
    assert reddit_html.parse_listing(LISTING.replace("shreddit-post", "shreddit-item")) is None


def test_a_crosspost_links_to_the_original_on_www():
    page = LISTING.replace('content-href="https://i.redd.it/z0gsh874ifai1.jpeg"', 'content-href="/r/x/comments/1abcde/orig/"')
    assert reddit_html.parse_listing(page)[-1]["url"] == "https://www.reddit.com/r/x/comments/1abcde/orig/"


def test_listing_url_names_the_sub_and_only_top_takes_a_time_filter():
    base = "https://www.reddit.com/svc/shreddit/community-more-posts"
    assert reddit_html.listing_url("x", "hot", "day") == f"{base}/hot/?name=x"
    assert reddit_html.listing_url("x", "top", "week") == f"{base}/top/?name=x&t=WEEK"
    assert reddit_html.listing_url("x", "bogus", "day") == f"{base}/new/?name=x"


def test_all_mode_fills_the_gallery_and_keeps_listing_links_for_the_rest(browser):
    calls, _ = browser
    items = _scrape("all")
    by_id = {i["id"]: i for i in items}

    assert calls["html"] == [
        "https://www.reddit.com/svc/shreddit/community-more-posts/hot/?name=MechanicalKeyboards"
    ]
    assert "1yx1iqb" not in by_id  # stickied
    assert [i["id"] for i in items] == ["1yxbajv", "1ywattd", "1yx5w81", "1ywugib", "1yw6x0e"]

    gallery = by_id["1yxbajv"]
    assert gallery["type"] == "image"
    assert [re.search(r"redd\.it/(\w+)\.", u).group(1) for u in gallery["gallery_links"]] == GALLERY_MEDIA_IDS
    assert gallery["link"] == gallery["gallery_links"][0]
    assert gallery["permalink"] == PERMALINK + "1yxbajv/locus/"

    # The video's .json failed to load: it degrades to the v.redd.it link.
    assert (by_id["1ywattd"]["type"], by_id["1ywattd"]["link"]) == ("video", "https://v.redd.it/315m8mi9kgai1")
    assert (by_id["1yx5w81"]["type"], by_id["1yx5w81"]["link"]) == ("image", "https://i.redd.it/fykli3awznai1.jpeg")
    assert (by_id["1ywugib"]["type"], by_id["1ywugib"]["link"]) == ("link", by_id["1ywugib"]["permalink"])

    # Only posts whose media the listing can't show cost a per-post fetch.
    assert calls["json"] == [
        "https://www.reddit.com/comments/1yxbajv.json?raw_json=1",
        "https://www.reddit.com/comments/1ywattd.json?raw_json=1",
    ]
    assert reddit_service._playwright_consecutive_failures == 0


def test_image_mode_drops_video_and_self_posts_without_fetching_them(browser):
    calls, _ = browser
    items = _scrape("image")
    assert [i["id"] for i in items] == ["1yxbajv", "1yx5w81", "1yw6x0e"]
    assert calls["json"] == ["https://www.reddit.com/comments/1yxbajv.json?raw_json=1"]


def test_link_mode_posts_permalinks_and_still_lists_gallery_images(browser):
    calls, _ = browser
    items = _scrape("link")
    assert all(i["type"] == "link" and i["link"] == i["permalink"] for i in items)
    assert len(next(i for i in items if i["id"] == "1yxbajv")["gallery_links"]) == len(GALLERY_MEDIA_IDS)
    assert calls["json"] == ["https://www.reddit.com/comments/1yxbajv.json?raw_json=1"]


def test_watcher_filters_apply_to_listing_rows(browser):
    _, state = browser
    page = _flag_post(LISTING, "t3_1yx5w81", "nsfw")
    page = _flag_post(page, "t3_1yw6x0e", "stickied")
    page = _flag_post(page, "t3_1ywugib", "spoiler")
    state["page"] = page

    ids = [i["id"] for i in _scrape("all")]
    assert ids == ["1yxbajv", "1ywattd"]  # nsfw, stickied and spoiler rows gone
    assert "1yx5w81" in [i["id"] for i in _scrape("all", include_nsfw=True)]

    assert [i["id"] for i in _scrape("all", wanted_flairs={"group buy"})] == ["1ywattd"]
    assert [i["id"] for i in _scrape("all", seen_lookup={"1yxbajv"})] == ["1ywattd"]
    # 1798630000 sits between the image (…22422) and the gallery (…40278).
    assert [i["id"] for i in _scrape("all", cutoff_unix=1798630000)] == ["1yxbajv"]
    seen_url = {"https://i.redd.it/fykli3awznai1.jpeg"}
    assert "1yx5w81" not in [i["id"] for i in _scrape("all", include_nsfw=True, seen_url_set=seen_url)]


def test_block_page_falls_through_and_counts_against_the_breaker(browser, capsys):
    calls, state = browser
    state["page"] = BLOCK_PAGE
    assert _scrape("all") is None
    assert reddit_service._playwright_consecutive_failures == 1
    assert "page had no post listing" in capsys.readouterr().out
    assert calls["json"] == []


def test_logged_out_listing_still_parses_but_says_so(browser, capsys):
    _, state = browser
    state["page"] = LISTING.replace(' user-logged-in="true"', "")
    assert len(_scrape("all")) == 5
    assert "without the reddit_session login" in capsys.readouterr().out


def test_rss_gallery_supplement_fetches_only_the_posts_it_needs(browser):
    calls, _ = browser
    rss_items = [
        {"id": "1yxbajv", "link": "https://www.reddit.com/gallery/1yxbajv", "gallery_links": []},
        {"id": "1yx5w81", "link": "https://i.redd.it/fykli3awznai1.jpeg", "gallery_links": []},
    ]
    out = reddit_service._supplement_rss_galleries(
        rss_items, sub="MechanicalKeyboards", listing="hot", tf="day", max_items=10,
        cutoff_unix=None, mode="image", user_agent="test", fingerprint_seed=0, proxy_url=None,
    )
    assert len(out[0]["gallery_links"]) == len(GALLERY_MEDIA_IDS) and out[0]["link"] == out[0]["gallery_links"][0]
    assert out[1]["gallery_links"] == []
    assert calls["html"] == []
    assert calls["json"] == ["https://www.reddit.com/comments/1yxbajv.json?raw_json=1"]
