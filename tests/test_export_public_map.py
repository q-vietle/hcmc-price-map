"""Unit tests for the public (portfolio) map export (src/export_public_map.py).
No DB, no network -- app/data is replaced by small synthetic files in tmp_path.
"""

import json

import pytest

from src import export_public_map as public


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _listing(listing_id, source, ppm2):
    return {"listing_id": listing_id, "source": source, "total_price_vnd": ppm2 * 100, "price_per_m2_vnd": ppm2,
            "collected_at": "2026-09-17T00:00:00+00:00"}


@pytest.fixture
def app_data(tmp_path, monkeypatch):
    monkeypatch.setattr(public, "APP_DATA", tmp_path)
    _write(tmp_path / "properties_index.json", [
        {"property_id": "prop_a", "property_type": "land", "district": "Quận 7", "ward_full": "Phường Tân Phong, Quận 7",
         "geo_precision": "WARD", "area_m2": 100.0, "bedrooms": None, "price_per_m2_median": 50_000_000.4,
         "price_median": 5_000_000_000,
         "listings": [_listing("mogi_2", "mogi_vn", 60_000_000), _listing("mogi_1", "mogi_vn", 40_000_000),
                      _listing("other_1", "private_source", 10_000_000)]},
        {"property_id": "prop_b", "property_type": "house", "listings": []},
    ])
    _write(tmp_path / "estimates" / "prop_a.json", {
        "status": "estimated", "estimated_price_per_m2": 48_000_000.6, "estimated_total_price": 4_800_000_060,
        "comparables": [{"property_id": "prop_b"}], "model_version": "v"})
    _write(tmp_path / "estimates" / "prop_b.json", {"status": "abstained"})
    return tmp_path


def test_listings_are_sorted_by_price_and_limited_to_public_sources(app_data):
    rows, _ = public.build_properties({"mogi_1": "https://example.com/1"})
    listings = rows[0]["listings"]
    assert [l["ppm2"] for l in listings] == [40_000_000, 60_000_000]
    assert {l["src"] for l in listings} == {"mogi_vn"}
    assert listings[0]["url"] == "https://example.com/1"
    assert listings[1]["url"] is None


def test_estimate_keeps_only_the_two_values(app_data):
    rows, _ = public.build_properties({})
    assert rows[0]["estimate"] == {"ppm2": 48_000_001, "total": 4_800_000_060}
    assert rows[1]["estimate"] is None  # abstained: no number is shown


def test_public_rows_carry_no_internal_ids_or_timestamps(app_data):
    rows, index = public.build_properties({})
    text = json.dumps(rows)
    for internal in ("prop_a", "prop_b", "mogi_1", "collected_at", "comparables", "model_version", "private_source"):
        assert internal not in text
    assert index == {"prop_a": 0, "prop_b": 1}


def test_points_refer_to_properties_by_public_index(app_data):
    point = {"type": "Point", "coordinates": [106.7, 10.7]}
    _write(app_data / "observed_points.geojson", {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": point, "properties": {"property_id": "prop_b", "property_type": "house"}},
        {"type": "Feature", "geometry": point, "properties": {"property_id": "prop_unknown", "property_type": "house"}},
    ]})
    features = public.build_points({"prop_a": 0, "prop_b": 1})["features"]
    assert [f["properties"]["i"] for f in features] == [1]
    assert "property_id" not in features[0]["properties"]

def test_links_that_name_the_seller_or_a_house_number_are_dropped():
    site = "https://example.com/"
    for slug in ("ban-dat-lien-he-nam-id1", "ban-nha-lh-lan-id2", "ban-nha-nha-so-12-duong-a-id3", "ban-nha-hem-123-45-duong-a-id4"):
        assert public.public_url(site + slug) is None
    for slug in ("ban-nha-hem-6m-duong-a-id5", "ban-can-ho-2pn-gia-3-5-ty-id6"):
        assert public.public_url(site + slug) == site + slug
    assert public.public_url(None) is None
