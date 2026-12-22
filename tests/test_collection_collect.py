"""Tests for src/collection/collect.py: output path naming, JSONL
writing, the multi-source dispatch, and the manual-URL-import fallback
path. No live network.
"""

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from src.collection.base import CollectionConfig, FetchError, FetchStats
from src.collection.collect import (
    collect_from_sources,
    collect_from_urls_file,
    generate_run_id,
    output_path_for_run,
    write_jsonl,
    write_run_manifest,
)
from src.schemas import RawListing

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _read_fixture(name: str) -> str:
    return (FIXTURES_DIR / name).read_text(encoding="utf-8")


def test_generate_run_id_is_unique_per_call():
    now = datetime(2026, 3, 5, 14, 30, 22, tzinfo=timezone.utc)
    run_id_1 = generate_run_id(now=now)
    run_id_2 = generate_run_id(now=now)
    assert run_id_1.startswith("20260305T143022Z-")
    assert run_id_1 != run_id_2  # same second, still unique (random suffix)


def test_output_path_for_run_is_unique_not_just_per_day():
    # Two runs on the same calendar day must never collide --
    # the old output_path_for_today() named both identically and
    # write_jsonl()'s truncating "w" mode silently discarded the first.
    path_1 = output_path_for_run("20260305T090000Z-aaaaaaaa")
    path_2 = output_path_for_run("20260305T153000Z-bbbbbbbb")
    assert path_1 != path_2
    assert path_1 == Path("data/raw/listings_20260305T090000Z-aaaaaaaa.jsonl")


def test_write_run_manifest_reports_counts_and_stats(tmp_path, monkeypatch):
    monkeypatch.setattr("src.collection.collect.OUTPUT_DIR", tmp_path)
    records = [
        RawListing(
            listing_id="mogi_1", source="mogi_vn", source_url="https://mogi.vn/x",
            retrieved_at=datetime(2025, 1, 1), title_raw="t",
        ),
        RawListing(
            listing_id="muaban_1", source="muaban_net", source_url="https://muaban.net/x",
            retrieved_at=datetime(2025, 1, 1), title_raw="t",
        ),
    ]
    stats = FetchStats(cache_hits=3, network_fetches=5, parse_errors=1)
    started_at = datetime(2026, 3, 5, 9, 0, 0, tzinfo=timezone.utc)

    manifest_path = write_run_manifest(
        "run123", ["mogi_vn", "muaban_net"], records, stats, started_at, tmp_path / "out.jsonl"
    )

    import json
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["run_id"] == "run123"
    assert manifest["records_collected"] == 2
    assert manifest["records_by_source"] == {"mogi_vn": 1, "muaban_net": 1}
    assert manifest["fetch_stats"]["cache_hits"] == 3
    assert manifest["fetch_stats"]["parse_errors"] == 1


def test_write_jsonl_writes_one_record_per_line(tmp_path):
    records = [
        RawListing(
            listing_id="L1",
            source="synthetic",
            source_url="https://example.com/1",
            retrieved_at=datetime(2025, 1, 1),
            title_raw="Listing one",
        ),
        RawListing(
            listing_id="L2",
            source="synthetic",
            source_url="https://example.com/2",
            retrieved_at=datetime(2025, 1, 1),
            title_raw="Listing two",
        ),
    ]
    output_path = tmp_path / "out.jsonl"
    write_jsonl(records, output_path)

    lines = output_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "Listing one" in lines[0]
    assert "Listing two" in lines[1]


def test_collect_from_urls_file_reads_urls_and_fetches_each(tmp_path):
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "# a comment line, should be skipped\n"
        "https://mogi.vn/quan-9/mua-dat-tho-cu/dat-fixture-mot-id10000001\n"
        "\n"
        "https://mogi.vn/quan-7/mua-dat-nen-du-an/dat-fixture-hai-id10000002\n",
        encoding="utf-8",
    )
    config = CollectionConfig(html_cache_dir=str(tmp_path / "cache"))
    detail_html = _read_fixture("mogi_detail_fixture.html")

    with patch("src.collection.collect.PoliteFetcher.fetch", return_value=detail_html) as mock_fetch:
        records = collect_from_urls_file(urls_file, config=config)

    assert mock_fetch.call_count == 2
    assert len(records) == 2
    assert records[0].source == "mogi_vn"


def test_collect_from_urls_file_skips_urls_that_fail_to_fetch(tmp_path):
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "https://mogi.vn/quan-9/mua-dat-tho-cu/dat-fixture-mot-id10000001\n"
        "https://mogi.vn/quan-7/mua-dat-nen-du-an/dat-fixture-hai-id10000002\n",
        encoding="utf-8",
    )
    config = CollectionConfig(html_cache_dir=str(tmp_path / "cache"))
    detail_html = _read_fixture("mogi_detail_fixture.html")

    with patch(
        "src.collection.collect.PoliteFetcher.fetch",
        side_effect=[FetchError("robots.txt disallows"), detail_html],
    ):
        records = collect_from_urls_file(urls_file, config=config)

    assert len(records) == 1


def test_collect_from_urls_file_skips_listing_that_quotes_a_rent_price(tmp_path):
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "https://mogi.vn/quan-9/mua-dat-tho-cu/dat-fixture-mot-id10000001\n"
        "https://mogi.vn/quan-7/mua-dat-nen-du-an/dat-fixture-hai-id10000002\n",
        encoding="utf-8",
    )
    config = CollectionConfig(html_cache_dir=str(tmp_path / "cache"))
    detail_html = _read_fixture("mogi_detail_fixture.html")
    dual_offer_html = detail_html.replace(
        "Dat fixture mot, vi tri dep, gan truong hoc.",
        "Dat fixture mot, vi tri dep. Gia thue: 15 trieu/thang neu khong ban duoc.",
    )

    with patch(
        "src.collection.collect.PoliteFetcher.fetch",
        side_effect=[dual_offer_html, detail_html],
    ):
        records = collect_from_urls_file(urls_file, config=config)

    assert len(records) == 1


def test_collect_from_urls_file_dispatches_to_named_source(tmp_path):
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "https://muaban.net/bat-dong-san/ban-dat-quan-9-ho-chi-minh/dat-fixture-mot-id90000001\n",
        encoding="utf-8",
    )
    config = CollectionConfig(
        source_name="muaban_net", base_url="https://muaban.net", html_cache_dir=str(tmp_path / "cache")
    )
    detail_html = _read_fixture("muaban_detail_fixture.html")

    with patch("src.collection.collect.PoliteFetcher.fetch", return_value=detail_html):
        records = collect_from_urls_file(urls_file, source="muaban_net", config=config)

    assert len(records) == 1
    assert records[0].source == "muaban_net"
    assert records[0].listing_id == "muaban_90000001"


def test_collect_from_sources_splits_limit_and_tags_source(tmp_path):
    mogi_records = [
        RawListing(
            listing_id="mogi_1",
            source="mogi_vn",
            source_url="https://mogi.vn/x",
            retrieved_at=datetime(2025, 1, 1),
            title_raw="Mogi listing",
        )
    ]
    muaban_records = [
        RawListing(
            listing_id="muaban_1",
            source="muaban_net",
            source_url="https://muaban.net/x",
            retrieved_at=datetime(2025, 1, 1),
            title_raw="Muaban listing",
        )
    ]

    with patch("src.collection.mogi_vn.collect_listings", return_value=iter(mogi_records)) as mock_mogi, \
         patch("src.collection.muaban_net.collect_listings", return_value=iter(muaban_records)) as mock_muaban, \
         patch("src.collection.homedy.collect_listings", return_value=iter([])) as mock_homedy:
        records = collect_from_sources(limit=10)

    # limit split evenly (ceil) across all three registered sources
    mock_mogi.assert_called_once_with(4, stats=None)
    mock_muaban.assert_called_once_with(4, stats=None)
    mock_homedy.assert_called_once_with(4, stats=None)
    assert {r.listing_id for r in records} == {"mogi_1", "muaban_1"}


def test_collect_from_sources_shares_one_stats_object_across_sources():
    stats = FetchStats()
    with patch("src.collection.mogi_vn.collect_listings", return_value=iter([])) as mock_mogi, \
         patch("src.collection.muaban_net.collect_listings", return_value=iter([])) as mock_muaban, \
         patch("src.collection.homedy.collect_listings", return_value=iter([])) as mock_homedy:
        collect_from_sources(limit=10, stats=stats)

    mock_mogi.assert_called_once_with(4, stats=stats)
    mock_muaban.assert_called_once_with(4, stats=stats)
    mock_homedy.assert_called_once_with(4, stats=stats)


def test_collect_from_sources_one_source_failing_does_not_block_others(tmp_path):
    muaban_records = [
        RawListing(
            listing_id="muaban_1",
            source="muaban_net",
            source_url="https://muaban.net/x",
            retrieved_at=datetime(2025, 1, 1),
            title_raw="Muaban listing",
        )
    ]

    with patch("src.collection.mogi_vn.collect_listings", side_effect=FetchError("robots.txt down")), \
         patch("src.collection.muaban_net.collect_listings", return_value=iter(muaban_records)), \
         patch("src.collection.homedy.collect_listings", return_value=iter([])):
        records = collect_from_sources(limit=10)

    assert len(records) == 1
    assert records[0].listing_id == "muaban_1"


def test_collect_from_sources_can_restrict_to_one_source():
    muaban_records = [
        RawListing(
            listing_id="muaban_1",
            source="muaban_net",
            source_url="https://muaban.net/x",
            retrieved_at=datetime(2025, 1, 1),
            title_raw="Muaban listing",
        )
    ]

    with patch("src.collection.mogi_vn.collect_listings") as mock_mogi, \
         patch("src.collection.muaban_net.collect_listings", return_value=iter(muaban_records)):
        records = collect_from_sources(limit=10, sources=["muaban_net"])

    assert not mock_mogi.called
    assert len(records) == 1
