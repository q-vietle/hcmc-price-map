"""Tests for the homedy.com collector: URL extraction and detail-page
parsing, against fixture HTML (tests/fixtures/) rather than live
network. The fixtures mirror the real site's class-name structure
(verified 2026-09-18) with synthetic placeholder content.
"""

from pathlib import Path
from unittest.mock import patch

from src.collection.base import CollectionConfig, FetchError, PoliteFetcher
from src.collection.homedy import (
    _category_from_url,
    _listing_id_from_url,
    collect_listing_urls,
    collect_listings,
    extract_listing_urls,
    parse_listing_html,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _read_fixture(name: str) -> str:
    return (FIXTURES_DIR / name).read_text(encoding="utf-8")


def test_extract_listing_urls_finds_both_absolute_and_relative_hrefs():
    html = _read_fixture("homedy_search_fixture.html")
    urls = extract_listing_urls(html, base_url="https://homedy.com")

    assert urls == [
        "https://homedy.com/ban-dat-quan-9-tp-ho-chi-minh/dat-fixture-mot-es10000001",
        "https://homedy.com/ban-dat-quan-7-tp-ho-chi-minh/dat-fixture-hai-es10000002",
    ]


def test_extract_listing_urls_ignores_non_listing_links():
    html = _read_fixture("homedy_search_fixture.html")
    urls = extract_listing_urls(html, base_url="https://homedy.com")

    # the pagination link ("/ban-dat-tp-ho-chi-minh/p2") has no -esNNN
    # suffix and must not be picked up as a listing URL
    assert all("/p2" not in u for u in urls)


def test_extract_listing_urls_empty_page_returns_empty_list():
    assert extract_listing_urls("<html><body>no listings</body></html>", "https://homedy.com") == []


def test_listing_id_from_url_uses_numeric_id():
    assert (
        _listing_id_from_url("https://homedy.com/ban-dat-quan-9-tp-ho-chi-minh/foo-es10000001")
        == "homedy_10000001"
    )


def test_listing_id_from_url_falls_back_to_hash_when_no_id_pattern():
    listing_id = _listing_id_from_url("https://homedy.com/some/weird/url-without-an-id")
    assert listing_id.startswith("homedy_")
    suffix = listing_id.removeprefix("homedy_")
    assert len(suffix) == 16
    assert all(ch in "0123456789abcdef" for ch in suffix)

    # deterministic: the same URL always falls back to the same id
    assert _listing_id_from_url("https://homedy.com/some/weird/url-without-an-id") == listing_id


def test_category_from_url_extracts_first_path_segment():
    assert (
        _category_from_url("https://homedy.com/ban-dat-quan-9-tp-ho-chi-minh/dat-fixture-es123")
        == "ban-dat-quan-9-tp-ho-chi-minh"
    )
    assert (
        _category_from_url("https://homedy.com/ban-can-ho-tp-ho-chi-minh/can-ho-fixture-es456")
        == "ban-can-ho-tp-ho-chi-minh"
    )


def test_category_from_url_none_when_no_path_segment():
    assert _category_from_url("https://homedy.com/") is None


def test_parse_listing_html_extracts_all_fields():
    html = _read_fixture("homedy_detail_fixture.html")
    url = "https://homedy.com/ban-dat-quan-9-tp-ho-chi-minh/dat-fixture-mot-es10000001"
    raw = parse_listing_html(html, source_url=url, source_name="homedy")

    assert raw.listing_id == "homedy_10000001"
    assert raw.source == "homedy"
    assert raw.source_url == url
    assert raw.source_category == "ban-dat-quan-9-tp-ho-chi-minh"
    assert raw.title_raw == "Ban dat fixture mot mat tien duong lon"
    assert raw.price_text_raw == "3 Ty"
    assert "90" in raw.area_text_raw
    assert "Duong Fixture" in raw.location_text_raw
    assert "Dat fixture mot" in raw.description_raw


def test_parse_listing_html_leaves_missing_fields_null_not_guessed():
    html = _read_fixture("homedy_detail_fixture_sparse.html")
    url = "https://homedy.com/some/sparse-listing-es99999999"
    raw = parse_listing_html(html, source_url=url, source_name="homedy")

    assert raw.title_raw == "Dat fixture khong ro gia"
    assert raw.price_text_raw is None
    assert raw.area_text_raw is None
    assert raw.location_text_raw is None
    # description is still captured even when price/area/location are not
    assert "Gia thoa thuan" in raw.description_raw


_ONE_CATEGORY = ("/ban-dat-tp-ho-chi-minh",)


def test_collect_listing_urls_paginates_until_limit_reached(tmp_path):
    config = CollectionConfig(
        source_name="homedy", base_url="https://homedy.com",
        html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY,
    )
    fetcher = PoliteFetcher(config)
    search_html = _read_fixture("homedy_search_fixture.html")  # 2 listings per "page"

    with patch.object(fetcher, "fetch", return_value=search_html) as mock_fetch:
        urls = collect_listing_urls(fetcher, limit=2, max_pages_per_category=5)

    assert len(urls) == 2
    assert mock_fetch.call_count == 1  # one page was enough to reach the limit


def test_collect_listing_urls_uses_path_based_pagination(tmp_path):
    # homedy.com paginates via "/p2", "/p3" (path segments), NOT a "?cp=N"
    # query string like mogi.vn -- verify the second page's URL is built
    # that way.
    config = CollectionConfig(
        source_name="homedy", base_url="https://homedy.com",
        html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY,
    )
    fetcher = PoliteFetcher(config)
    page1_html = _read_fixture("homedy_search_fixture.html")
    page2_html = page1_html.replace("es10000001", "es30000001").replace("es10000002", "es30000002")

    fetched_urls = []

    def fake_fetch(url: str) -> str:
        fetched_urls.append(url)
        return page2_html if url.endswith("/p2") else page1_html

    with patch.object(fetcher, "fetch", side_effect=fake_fetch):
        collect_listing_urls(fetcher, limit=4, max_pages_per_category=5)

    assert "https://homedy.com/ban-dat-tp-ho-chi-minh/p2" in fetched_urls


def test_collect_listing_urls_stops_when_page_has_no_listings(tmp_path):
    config = CollectionConfig(
        source_name="homedy", base_url="https://homedy.com",
        html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY,
    )
    fetcher = PoliteFetcher(config)

    with patch.object(fetcher, "fetch", return_value="<html>empty page</html>"):
        urls = collect_listing_urls(fetcher, limit=50, max_pages_per_category=5)

    assert urls == []


def test_collect_listing_urls_stops_on_fetch_error(tmp_path):
    config = CollectionConfig(
        source_name="homedy", base_url="https://homedy.com",
        html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY,
    )
    fetcher = PoliteFetcher(config)

    with patch.object(fetcher, "fetch", side_effect=FetchError("robots.txt disallows")):
        urls = collect_listing_urls(fetcher, limit=50, max_pages_per_category=5)

    assert urls == []


def test_collect_listing_urls_stops_on_repeated_page(tmp_path):
    config = CollectionConfig(
        source_name="homedy", base_url="https://homedy.com",
        html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY,
    )
    fetcher = PoliteFetcher(config)
    search_html = _read_fixture("homedy_search_fixture.html")  # always the same 2 listings

    with patch.object(fetcher, "fetch", return_value=search_html) as mock_fetch:
        urls = collect_listing_urls(fetcher, limit=50, max_pages_per_category=20)

    assert len(urls) == 2  # only the first page's 2 unique listings
    assert mock_fetch.call_count == 2  # page 1 (new) + page 2 (all repeated -> stop)


def test_collect_listings_end_to_end_with_mocked_fetcher(tmp_path):
    config = CollectionConfig(
        source_name="homedy", base_url="https://homedy.com",
        html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY,
    )
    search_page_url = f"{config.base_url}{config.search_paths[0]}"
    search_html = _read_fixture("homedy_search_fixture.html")
    detail_html = _read_fixture("homedy_detail_fixture.html")

    def fake_fetch(url: str) -> str:
        if url == search_page_url:
            return search_html
        return detail_html

    with patch("src.collection.homedy.PoliteFetcher.fetch", side_effect=fake_fetch):
        records = list(collect_listings(limit=2, config=config))

    assert len(records) == 2
    assert all(r.source == "homedy" for r in records)
    assert all(r.title_raw for r in records)


def test_collect_listings_skips_listing_that_quotes_a_rent_price(tmp_path):
    config = CollectionConfig(
        source_name="homedy", base_url="https://homedy.com",
        html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY,
    )
    search_page_url = f"{config.base_url}{config.search_paths[0]}"
    search_html = _read_fixture("homedy_search_fixture.html")  # 2 listings
    detail_html = _read_fixture("homedy_detail_fixture.html")
    dual_offer_html = detail_html.replace(
        "Dat fixture mot, vi tri dep, gan truong hoc.",
        "Dat fixture mot, vi tri dep. Gia thue: 15 trieu/thang neu khong ban duoc.",
    )

    call_count = {"n": 0}

    def fake_fetch(url: str) -> str:
        if url == search_page_url:
            return search_html
        call_count["n"] += 1
        return dual_offer_html if call_count["n"] == 1 else detail_html

    with patch("src.collection.homedy.PoliteFetcher.fetch", side_effect=fake_fetch):
        records = list(collect_listings(limit=2, config=config))

    # one of the two candidate listings quoted a rent price and was skipped
    assert len(records) == 1


def test_collect_listings_skips_pages_that_fail_to_fetch(tmp_path):
    config = CollectionConfig(
        source_name="homedy", base_url="https://homedy.com",
        html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY,
    )
    search_page_url = f"{config.base_url}{config.search_paths[0]}"
    search_html = _read_fixture("homedy_search_fixture.html")

    call_count = {"n": 0}

    def fake_fetch(url: str) -> str:
        if url == search_page_url:
            return search_html
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise FetchError("simulated network failure")
        return _read_fixture("homedy_detail_fixture.html")

    with patch("src.collection.homedy.PoliteFetcher.fetch", side_effect=fake_fetch):
        records = list(collect_listings(limit=2, config=config))

    assert len(records) == 1
