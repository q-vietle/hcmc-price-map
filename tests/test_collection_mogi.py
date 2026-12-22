"""Tests for the mogi.vn collector: URL extraction and detail-page
parsing, against fixture HTML (tests/fixtures/) rather than live
network. The fixtures mirror the real site's class-name structure
(verified 2026-09-11) with synthetic placeholder content.
"""

from pathlib import Path
from unittest.mock import patch

from src.collection.base import CollectionConfig, FetchError, PoliteFetcher
from src.collection.mogi_vn import (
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
    html = _read_fixture("mogi_search_fixture.html")
    urls = extract_listing_urls(html, base_url="https://mogi.vn")

    assert urls == [
        "https://mogi.vn/quan-9/mua-dat-tho-cu/dat-fixture-mot-id10000001",
        "https://mogi.vn/quan-7/mua-dat-nen-du-an/dat-fixture-hai-id10000002",
    ]


def test_extract_listing_urls_empty_page_returns_empty_list():
    assert extract_listing_urls("<html><body>no listings</body></html>", "https://mogi.vn") == []


def test_listing_id_from_url_uses_numeric_id():
    assert (
        _listing_id_from_url("https://mogi.vn/quan-9/mua-dat-tho-cu/foo-id10000001")
        == "mogi_10000001"
    )


def test_listing_id_from_url_falls_back_to_hash_when_no_id_pattern():
    listing_id = _listing_id_from_url("https://mogi.vn/some/weird/url-without-an-id")
    assert listing_id.startswith("mogi_")
    suffix = listing_id.removeprefix("mogi_")
    assert len(suffix) == 16
    assert all(ch in "0123456789abcdef" for ch in suffix)

    # deterministic: the same URL always falls back to the same id
    assert _listing_id_from_url("https://mogi.vn/some/weird/url-without-an-id") == listing_id


def test_category_from_url_extracts_mua_or_thue_segment():
    assert (
        _category_from_url("https://mogi.vn/quan-2/mua-dat-tho-cu/ban-1300m2-id22751783")
        == "mua-dat-tho-cu"
    )
    assert (
        _category_from_url("https://mogi.vn/quan-1/mua-can-ho-chung-cu/ban-can-ho-id123")
        == "mua-can-ho-chung-cu"
    )
    assert _category_from_url("https://mogi.vn/quan-1/thue-can-ho/thue-can-ho-id123") == (
        "thue-can-ho"
    )


def test_category_from_url_none_when_no_category_segment():
    assert _category_from_url("https://mogi.vn/some/other/path-id123") is None


def test_parse_listing_html_extracts_all_fields():
    html = _read_fixture("mogi_detail_fixture.html")
    url = "https://mogi.vn/quan-9/mua-dat-tho-cu/dat-fixture-mot-id10000001"
    raw = parse_listing_html(html, source_url=url, source_name="mogi_vn")

    assert raw.listing_id == "mogi_10000001"
    assert raw.source == "mogi_vn"
    assert raw.source_url == url
    assert raw.source_category == "mua-dat-tho-cu"
    assert raw.title_raw == "Ban dat fixture mot mat tien duong lon"
    assert raw.price_text_raw == "3 ty"
    assert "90" in raw.area_text_raw
    assert raw.location_text_raw == "Duong Fixture, Phuong Fixture, Quan 9, TPHCM"
    assert "Dat fixture mot" in raw.description_raw


def test_parse_listing_html_leaves_missing_fields_null_not_guessed():
    html = _read_fixture("mogi_detail_fixture_sparse.html")
    url = "https://mogi.vn/some/sparse-listing-id99999999"
    raw = parse_listing_html(html, source_url=url, source_name="mogi_vn")

    assert raw.title_raw == "Dat fixture khong ro gia"
    assert raw.price_text_raw is None
    assert raw.area_text_raw is None
    assert raw.location_text_raw is None
    # description is still captured even when price/area/location are not
    assert "Gia thoa thuan" in raw.description_raw


_ONE_CATEGORY = ("/ho-chi-minh/mua-dat",)


def test_collect_listing_urls_paginates_until_limit_reached(tmp_path):
    config = CollectionConfig(html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY)
    fetcher = PoliteFetcher(config)
    search_html = _read_fixture("mogi_search_fixture.html")  # 2 listings per "page"

    with patch.object(fetcher, "fetch", return_value=search_html) as mock_fetch:
        urls = collect_listing_urls(fetcher, limit=2, max_pages_per_category=5)

    assert len(urls) == 2
    assert mock_fetch.call_count == 1  # one page was enough to reach the limit


def test_collect_listing_urls_stops_when_page_has_no_listings(tmp_path):
    config = CollectionConfig(html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY)
    fetcher = PoliteFetcher(config)

    with patch.object(fetcher, "fetch", return_value="<html>empty page</html>"):
        urls = collect_listing_urls(fetcher, limit=50, max_pages_per_category=5)

    assert urls == []


def test_collect_listing_urls_stops_on_fetch_error(tmp_path):
    config = CollectionConfig(html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY)
    fetcher = PoliteFetcher(config)

    with patch.object(fetcher, "fetch", side_effect=FetchError("robots.txt disallows")):
        urls = collect_listing_urls(fetcher, limit=50, max_pages_per_category=5)

    assert urls == []


def test_collect_listing_urls_splits_evenly_across_categories(tmp_path):
    config = CollectionConfig(
        html_cache_dir=str(tmp_path / "cache"),
        search_paths=("/ho-chi-minh/mua-dat", "/ho-chi-minh/mua-nha"),
    )
    fetcher = PoliteFetcher(config)
    # Two distinct fixtures: real categories never surface the same listing
    # URL, so the test must not accidentally rely on shared IDs either.
    land_html = _read_fixture("mogi_search_fixture.html")
    house_html = land_html.replace("id10000001", "id20000001").replace(
        "id10000002", "id20000002"
    )

    fetched_urls = []

    def fake_fetch(url: str) -> str:
        fetched_urls.append(url)
        return house_html if "mua-nha" in url else land_html

    with patch.object(fetcher, "fetch", side_effect=fake_fetch):
        urls = collect_listing_urls(fetcher, limit=4, max_pages_per_category=5)

    # one page from each category is enough (2 listings/page x 2 categories = 4)
    assert len(urls) == 4
    assert any("mua-dat" in u for u in fetched_urls)
    assert any("mua-nha" in u for u in fetched_urls)


def _search_page_with_n_listings(n: int, category_segment: str) -> str:
    links = "".join(
        f'<a class="link-overlay" href="/quan-9/{category_segment}/listing-{i}-id{1000000 + i}"></a>'
        for i in range(n)
    )
    return f"<html><body>{links}</body></html>"


def test_collect_listing_urls_does_not_let_one_category_overshoot_its_share(tmp_path):
    # A
    # category's search page can return MORE listings on a single fetch
    # than that category's per_category_limit share -- land returning 5
    # on one page when its share is 2 must not consume 5 slots and push
    # the total past `limit`, leaving the LAST category (apartment, in
    # the real pilot) with zero room after the final urls[:limit] slice.
    config = CollectionConfig(
        html_cache_dir=str(tmp_path / "cache"),
        search_paths=("/ho-chi-minh/mua-dat", "/ho-chi-minh/mua-can-ho-chung-cu"),
    )
    fetcher = PoliteFetcher(config)
    land_page = _search_page_with_n_listings(5, "mua-dat-tho-cu")  # more than its 2-URL share
    apartment_page = _search_page_with_n_listings(5, "mua-can-ho-chung-cu")

    def fake_fetch(url: str) -> str:
        return apartment_page if "mua-can-ho-chung-cu" in url else land_page

    with patch.object(fetcher, "fetch", side_effect=fake_fetch):
        urls = collect_listing_urls(fetcher, limit=4, max_pages_per_category=5)

    # limit=4 over 2 categories -> per_category_limit=2 each; land must
    # not take more than 2 even though its one page fetch offered 5,
    # leaving room for apartment's own 2 to actually be discovered.
    assert sum("mua-dat-tho-cu" in u for u in urls) == 2
    assert sum("mua-can-ho-chung-cu" in u for u in urls) == 2
    assert len(urls) == 4


def test_collect_listing_urls_stops_on_repeated_page(tmp_path):
    # A site re-serving its last page past the true end (rather
    # than returning an empty page) must not be paginated through all
    # the way to max_pages_per_category -- it should stop as soon as a
    # page contributes zero NEW urls.
    config = CollectionConfig(html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY)
    fetcher = PoliteFetcher(config)
    search_html = _read_fixture("mogi_search_fixture.html")  # always the same 2 listings

    with patch.object(fetcher, "fetch", return_value=search_html) as mock_fetch:
        urls = collect_listing_urls(fetcher, limit=50, max_pages_per_category=20)

    assert len(urls) == 2  # only the first page's 2 unique listings
    assert mock_fetch.call_count == 2  # page 1 (new) + page 2 (all repeated -> stop)


def test_collect_listing_urls_defaults_max_pages_from_config(tmp_path):
    # max_pages_per_category is config-driven when not explicitly
    # overridden by the caller.
    config = CollectionConfig(
        html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY, max_pages_per_category=1,
    )
    fetcher = PoliteFetcher(config)
    # Each "page" returns a distinct listing so the loop would keep
    # going past page 1 if the config's max_pages_per_category=1 ceiling
    # were not actually being applied.
    page_htmls = iter(
        [
            _read_fixture("mogi_search_fixture.html"),
            _read_fixture("mogi_search_fixture.html").replace("id10000001", "id30000001").replace(
                "id10000002", "id30000002"
            ),
        ]
    )

    with patch.object(fetcher, "fetch", side_effect=lambda url: next(page_htmls)) as mock_fetch:
        urls = collect_listing_urls(fetcher, limit=50)  # no explicit override

    assert mock_fetch.call_count == 1  # stopped after page 1, per config's max_pages_per_category
    assert len(urls) == 2


def test_collect_listing_urls_one_category_failing_does_not_block_others(tmp_path):
    config = CollectionConfig(
        html_cache_dir=str(tmp_path / "cache"),
        search_paths=("/ho-chi-minh/mua-dat", "/ho-chi-minh/mua-nha"),
    )
    fetcher = PoliteFetcher(config)
    search_html = _read_fixture("mogi_search_fixture.html")

    def fake_fetch(url: str) -> str:
        if "mua-dat" in url:
            raise FetchError("robots.txt disallows")
        return search_html

    with patch.object(fetcher, "fetch", side_effect=fake_fetch):
        urls = collect_listing_urls(fetcher, limit=4, max_pages_per_category=5)

    # mua-dat contributed nothing, but mua-nha's 2 listings still came through
    assert len(urls) == 2


def test_collect_listings_end_to_end_with_mocked_fetcher(tmp_path):
    config = CollectionConfig(html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY)
    search_page_url = f"{config.base_url}{config.search_paths[0]}"
    search_html = _read_fixture("mogi_search_fixture.html")
    detail_html = _read_fixture("mogi_detail_fixture.html")

    def fake_fetch(url: str) -> str:
        if url == search_page_url:
            return search_html
        return detail_html

    with patch("src.collection.mogi_vn.PoliteFetcher.fetch", side_effect=fake_fetch):
        records = list(collect_listings(limit=2, config=config))

    assert len(records) == 2
    assert all(r.source == "mogi_vn" for r in records)
    assert all(r.title_raw for r in records)


def test_collect_listings_skips_listing_that_quotes_a_rent_price(tmp_path):
    # Real pattern: a listing sitting in a "mua-*" (buy)
    # category page whose own text explicitly quotes a monthly rent
    # price as an alternative arrangement. Skipped at collection time
    # rather than collected and resolved downstream -- see module
    # docstring in src/collection/mogi_vn.py.
    config = CollectionConfig(html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY)
    search_page_url = f"{config.base_url}{config.search_paths[0]}"
    search_html = _read_fixture("mogi_search_fixture.html")  # 2 listings
    detail_html = _read_fixture("mogi_detail_fixture.html")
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

    with patch("src.collection.mogi_vn.PoliteFetcher.fetch", side_effect=fake_fetch):
        records = list(collect_listings(limit=2, config=config))

    # one of the two candidate listings quoted a rent price and was
    # skipped; the other, unambiguous one still comes through
    assert len(records) == 1


def test_collect_listings_skips_pages_that_fail_to_fetch(tmp_path):
    config = CollectionConfig(html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY)
    search_page_url = f"{config.base_url}{config.search_paths[0]}"
    search_html = _read_fixture("mogi_search_fixture.html")

    call_count = {"n": 0}

    def fake_fetch(url: str) -> str:
        if url == search_page_url:
            return search_html
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise FetchError("simulated network failure")
        return _read_fixture("mogi_detail_fixture.html")

    with patch("src.collection.mogi_vn.PoliteFetcher.fetch", side_effect=fake_fetch):
        records = list(collect_listings(limit=2, config=config))

    # one of the two listing URLs failed to fetch; the run continues anyway
    assert len(records) == 1
