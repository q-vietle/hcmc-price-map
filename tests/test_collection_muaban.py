"""Tests for the muaban.net collector: URL extraction and detail-page
parsing from embedded __NEXT_DATA__ JSON, against fixture HTML
(tests/fixtures/) rather than live network. The fixtures mirror the
real site's JSON structure (verified 2026-09-12) with synthetic
placeholder content.
"""

from pathlib import Path
from unittest.mock import patch

from src.collection.base import CollectionConfig, FetchError, PoliteFetcher
from src.collection.muaban_net import (
    _category_from_url,
    collect_listing_urls,
    collect_listings,
    extract_listing_urls,
    parse_listing_html,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
_ONE_CATEGORY = ("/bat-dong-san/ban-dat-ho-chi-minh",)


def _read_fixture(name: str) -> str:
    return (FIXTURES_DIR / name).read_text(encoding="utf-8")


def _muaban_config(**overrides) -> CollectionConfig:
    # CollectionConfig's dataclass defaults are mogi.vn's -- every test
    # here needs muaban.net's source_name/base_url explicitly, or
    # source/URL-joining silently uses the wrong site's values.
    defaults = dict(source_name="muaban_net", base_url="https://muaban.net")
    defaults.update(overrides)
    return CollectionConfig(**defaults)


def test_extract_listing_urls_reads_embedded_json():
    html = _read_fixture("muaban_search_fixture.html")
    urls = extract_listing_urls(html, base_url="https://muaban.net")

    assert urls == [
        "https://muaban.net/bat-dong-san/ban-dat-quan-9-ho-chi-minh/dat-fixture-mot-id90000001",
        "https://muaban.net/bat-dong-san/ban-dat-quan-7-ho-chi-minh/dat-fixture-hai-id90000002",
    ]


def test_extract_listing_urls_no_next_data_returns_empty_list():
    assert extract_listing_urls("<html><body>no next data</body></html>", "https://muaban.net") == []


def test_extract_listing_urls_malformed_next_data_returns_empty_list():
    html = '<script id="__NEXT_DATA__" type="application/json">not json{{{</script>'
    assert extract_listing_urls(html, "https://muaban.net") == []


def test_category_from_url_extracts_ban_or_cho_thue_segment():
    assert (
        _category_from_url("https://muaban.net/bat-dong-san/ban-dat-quan-9-ho-chi-minh/foo-id1")
        == "ban-dat-quan-9-ho-chi-minh"
    )
    assert (
        _category_from_url(
            "https://muaban.net/bat-dong-san/cho-thue-can-ho-quan-1-ho-chi-minh/foo-id1"
        )
        == "cho-thue-can-ho-quan-1-ho-chi-minh"
    )


def test_category_from_url_none_when_no_match():
    assert _category_from_url("https://muaban.net/some/other/path") is None


def test_parse_listing_html_extracts_all_fields():
    html = _read_fixture("muaban_detail_fixture.html")
    url = "https://muaban.net/bat-dong-san/ban-dat-quan-9-ho-chi-minh/dat-fixture-mot-id90000001"
    raw = parse_listing_html(html, source_url=url, source_name="muaban_net")

    assert raw.listing_id == "muaban_90000001"
    assert raw.source == "muaban_net"
    assert raw.source_url == url
    assert raw.source_category == "ban-dat-quan-9-ho-chi-minh"
    assert raw.title_raw == "Ban dat fixture mot mat tien duong lon"
    assert raw.price_text_raw == "3 ty"
    assert raw.area_text_raw == "90 m2"
    assert raw.location_text_raw == "Duong Fixture, Phuong Fixture, Quan 9, TPHCM"
    assert "Dat fixture mot" in raw.description_raw


def test_parse_listing_html_leaves_missing_fields_null_not_guessed():
    html = _read_fixture("muaban_detail_fixture_sparse.html")
    url = "https://muaban.net/bat-dong-san/ban-dat-quan-9-ho-chi-minh/sparse-id90000099"
    raw = parse_listing_html(html, source_url=url, source_name="muaban_net")

    assert raw.title_raw == "Dat fixture khong ro gia"
    assert raw.price_text_raw is None
    assert raw.area_text_raw is None
    assert raw.location_text_raw is None
    assert "Gia thoa thuan" in raw.description_raw


def test_parse_listing_html_raises_on_missing_next_data():
    import pytest

    with pytest.raises(ValueError):
        parse_listing_html("<html>no data here</html>", "https://muaban.net/x", "muaban_net")


def test_collect_listing_urls_paginates_until_limit_reached(tmp_path):
    config = _muaban_config(html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY)
    fetcher = PoliteFetcher(config)
    search_html = _read_fixture("muaban_search_fixture.html")  # 2 listings per "page"

    with patch.object(fetcher, "fetch", return_value=search_html) as mock_fetch:
        urls = collect_listing_urls(fetcher, limit=2, max_pages_per_category=5)

    assert len(urls) == 2
    assert mock_fetch.call_count == 1


def test_collect_listing_urls_stops_when_page_has_no_listings(tmp_path):
    config = _muaban_config(html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY)
    fetcher = PoliteFetcher(config)

    with patch.object(fetcher, "fetch", return_value="<html>empty page</html>"):
        urls = collect_listing_urls(fetcher, limit=50, max_pages_per_category=5)

    assert urls == []


def test_collect_listings_end_to_end_with_mocked_fetcher(tmp_path):
    config = _muaban_config(html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY)
    search_page_url = f"{config.base_url}{config.search_paths[0]}"
    search_html = _read_fixture("muaban_search_fixture.html")
    detail_html = _read_fixture("muaban_detail_fixture.html")

    def fake_fetch(url: str) -> str:
        if url == search_page_url:
            return search_html
        return detail_html

    with patch("src.collection.muaban_net.PoliteFetcher.fetch", side_effect=fake_fetch):
        records = list(collect_listings(limit=2, config=config))

    assert len(records) == 2
    assert all(r.source == "muaban_net" for r in records)
    assert all(r.title_raw for r in records)


def test_collect_listings_skips_listing_that_quotes_a_rent_price(tmp_path):
    config = _muaban_config(html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY)
    search_page_url = f"{config.base_url}{config.search_paths[0]}"
    search_html = _read_fixture("muaban_search_fixture.html")
    detail_html = _read_fixture("muaban_detail_fixture.html")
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

    with patch("src.collection.muaban_net.PoliteFetcher.fetch", side_effect=fake_fetch):
        records = list(collect_listings(limit=2, config=config))

    assert len(records) == 1


def test_collect_listings_skips_pages_that_fail_to_fetch(tmp_path):
    config = _muaban_config(html_cache_dir=str(tmp_path / "cache"), search_paths=_ONE_CATEGORY)
    search_page_url = f"{config.base_url}{config.search_paths[0]}"
    search_html = _read_fixture("muaban_search_fixture.html")

    call_count = {"n": 0}

    def fake_fetch(url: str) -> str:
        if url == search_page_url:
            return search_html
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise FetchError("simulated network failure")
        return _read_fixture("muaban_detail_fixture.html")

    with patch("src.collection.muaban_net.PoliteFetcher.fetch", side_effect=fake_fetch):
        records = list(collect_listings(limit=2, config=config))

    assert len(records) == 1
