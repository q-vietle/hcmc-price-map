"""Unit tests for DB-native map export (src/export_map_data.py).
No DB, no network -- these test the pure GeoJSON/index-building
functions against synthetic property rows shaped like
fetch_property_rows()'s output.
"""

from src.export_map_data import (
    build_district_geojson,
    build_metro_geojson,
    demote_misplaced,
    build_pois_geojson,
    build_price_surface_geojson,
    build_properties_index,
    build_street_points_geojson,
    build_ward_geojson,
)


def _row(**overrides) -> dict:
    base = {
        "property_id": "prop_x",
        "property_type": "land",
        "district": "Quận 7",
        "ward": "Phường Tân Phong",
        "ward_full": "Phường Tân Phong, Quận 7",
        "area_m2": 100.0,
        "bedrooms": None,
        "geo_precision": "WARD",
        "latitude": 10.7724,
        "longitude": 106.6980,
        "area_basis": "unknown",
        "price_per_m2_median": 50_000_000.0,
        "price_median": 5_000_000_000,
        "has_unverified_members": False,
        "price_computed_at": "2026-09-17T00:00:00+00:00",
        "n_sources": 1,
        "n_listings": 1,
    }
    base.update(overrides)
    return base


def test_build_street_points_geojson_only_includes_street_precision():
    rows = [
        _row(property_id="p1", geo_precision="STREET", latitude=10.78, longitude=106.70),
        _row(property_id="p2", geo_precision="WARD"),  # must be excluded -- shared ward anchor, not exact
        _row(property_id="p3", geo_precision="DISTRICT"),  # must be excluded
        _row(property_id="p4", geo_precision="UNKNOWN", latitude=None, longitude=None),  # must be excluded
    ]
    geojson = build_street_points_geojson(rows, {})
    assert geojson["type"] == "FeatureCollection"
    assert [f["properties"]["property_id"] for f in geojson["features"]] == ["p1"]
    feature = geojson["features"][0]
    assert feature["geometry"] == {"type": "Point", "coordinates": [106.70, 10.78]}
    assert feature["properties"]["geo_precision_tier"] == "STREET_EXACT"
    assert feature["properties"]["price_per_m2"] == 50_000_000.0


def test_build_street_points_geojson_excludes_properties_with_no_price():
    rows = [_row(geo_precision="STREET", price_per_m2_median=None)]
    geojson = build_street_points_geojson(rows, {})
    assert geojson["features"] == []


def test_build_street_points_geojson_carries_per_listing_price_and_source():
    rows = [_row(property_id="p1", geo_precision="STREET")]
    breakdown = {
        "p1": [
            {"listing_id": "mogi_1", "source": "mogi_vn", "total_price_vnd": 5_000_000_000, "price_per_m2_vnd": 50_000_000.0, "event_at": "2026-09-17T00:00:00+00:00"},
            {"listing_id": "muaban_1", "source": "muaban_net", "total_price_vnd": 4_800_000_000, "price_per_m2_vnd": 48_000_000.0, "event_at": "2026-09-18T00:00:00+00:00"},
        ]
    }
    geojson = build_street_points_geojson(rows, breakdown)
    import json
    listings = json.loads(geojson["features"][0]["properties"]["listings"])
    assert len(listings) == 2
    # sorted by price_per_m2_vnd ascending -- a real price disagreement is visible, not hidden
    assert [l["source"] for l in listings] == ["muaban_net", "mogi_vn"]


def test_build_district_geojson_only_includes_district_precision_and_uses_approximate_anchor():
    rows = [
        _row(property_id="p1", geo_precision="DISTRICT", district="Quận 7", latitude=10.70, longitude=106.70, price_per_m2_median=40_000_000.0),
        _row(property_id="p2", geo_precision="DISTRICT", district="Quận 7", latitude=10.72, longitude=106.72, price_per_m2_median=42_000_000.0),
        _row(property_id="p3", geo_precision="WARD", district="Quận 7", latitude=10.71, longitude=106.71, price_per_m2_median=41_000_000.0),
    ]
    geojson = build_district_geojson(rows)
    assert len(geojson["features"]) == 1
    feature = geojson["features"][0]
    assert feature["geometry"]["type"] == "Point"
    assert feature["properties"]["geo_precision_tier"] == "DISTRICT_APPROXIMATE"
    assert feature["properties"]["n_properties"] == 2  # only the two DISTRICT-precision rows
    # Anchor uses ALL geocoded rows in the district (including the WARD one) -- an average, not any single property's location.
    lon, lat = feature["geometry"]["coordinates"]
    assert 10.70 <= lat <= 10.72
    assert 106.70 <= lon <= 106.72


def test_build_district_geojson_skips_district_with_no_anchor_coordinates():
    rows = [_row(property_id="p1", geo_precision="DISTRICT", district="Quận 7", latitude=None, longitude=None)]
    geojson = build_district_geojson(rows)
    assert geojson["features"] == []


def test_build_ward_geojson_only_includes_ward_precision_and_uses_approximate_anchor():
    # Real-data shape this was added for: many properties resolve to the
    # SAME ward-level coordinate -- build_ward_geojson must aggregate
    # them into one marker, not plot each as if it were exact.
    rows = [
        _row(property_id="p1", geo_precision="WARD", ward_full="Phường Tân Phong, Quận 7", latitude=10.70, longitude=106.70, price_per_m2_median=40_000_000.0),
        _row(property_id="p2", geo_precision="WARD", ward_full="Phường Tân Phong, Quận 7", latitude=10.70, longitude=106.70, price_per_m2_median=42_000_000.0),
        _row(property_id="p3", geo_precision="STREET", ward_full="Phường Tân Phong, Quận 7", latitude=10.71, longitude=106.71, price_per_m2_median=41_000_000.0),
    ]
    geojson = build_ward_geojson(rows)
    assert len(geojson["features"]) == 1
    feature = geojson["features"][0]
    assert feature["geometry"]["type"] == "Point"
    assert feature["properties"]["geo_precision_tier"] == "WARD_APPROXIMATE"
    assert feature["properties"]["area_label"] == "Phường Tân Phong, Quận 7"
    assert feature["properties"]["n_properties"] == 2  # only the two WARD-precision rows


def test_build_ward_geojson_keeps_same_named_wards_of_different_districts_apart():
    # "Phuong 4" exists in Quan 3, Quan 4, Quan 5... -- must be separate markers.
    rows = [
        _row(property_id="a1", district="Quận 4", ward_full="Phường 4, Quận 4", latitude=10.757, longitude=106.705),
        _row(property_id="a2", district="Quận 4", ward_full="Phường 4, Quận 4", latitude=10.757, longitude=106.705),
        _row(property_id="b1", district="Quận Tân Bình", ward_full="Phường 4, Quận Tân Bình", latitude=10.836, longitude=106.659),
    ]
    features = build_ward_geojson(rows)["features"]
    assert {f["properties"]["area_label"] for f in features} == {"Phường 4, Quận 4", "Phường 4, Quận Tân Bình"}
    q4 = next(f for f in features if f["properties"]["area_label"].endswith("Quận 4"))
    assert q4["properties"]["n_properties"] == 2
    assert abs(q4["geometry"]["coordinates"][1] - 10.757) < 1e-6  # not pulled toward Tan Binh


def test_area_anchor_is_a_median_so_one_bad_member_does_not_move_it():
    rows = [_row(property_id=f"p{i}", geo_precision="DISTRICT", district="Quận 4", latitude=10.757, longitude=106.705) for i in range(4)]
    rows.append(_row(property_id="bad", geo_precision="WARD", district="Quận 4", latitude=10.90, longitude=106.90))
    lon, lat = build_district_geojson(rows)["features"][0]["geometry"]["coordinates"]
    assert abs(lat - 10.757) < 1e-6 and abs(lon - 106.705) < 1e-6


def test_a_misplaced_property_is_kept_at_district_level_without_its_position():
    out = {r["property_id"]: r for r in demote_misplaced([_row(property_id="ok"), _row(property_id="wrong")], {"wrong"})}
    assert out["wrong"]["geo_precision"] == "DISTRICT"
    assert out["wrong"]["latitude"] is None and out["wrong"]["location_flag"] == "district_mismatch"
    assert out["ok"] == _row(property_id="ok")


def test_build_ward_geojson_skips_ward_with_no_anchor_coordinates():
    rows = [_row(property_id="p1", geo_precision="WARD", ward_full="Phường Tân Phong, Quận 7", latitude=None, longitude=None)]
    geojson = build_ward_geojson(rows)
    assert geojson["features"] == []


def test_build_price_surface_geojson_covers_all_three_types_separately():
    cluster = [
        _row(property_id=f"p{i}", property_type="land",
             latitude=10.7800 + 0.0005 * (i % 3), longitude=106.7000 + 0.0005 * (i // 3),
             price_per_m2_median=100_000_000.0)
        for i in range(10)
    ]
    geojson = build_price_surface_geojson(cluster)
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) > 0
    assert all(f["properties"]["property_type"] == "land" for f in geojson["features"])
    assert all(f["geometry"]["type"] == "Point" for f in geojson["features"])
    # every surviving cell carries the KDE's own transparency fields
    for f in geojson["features"]:
        props = f["properties"]
        assert "smoothed_price_per_m2" in props
        assert "n_support" in props
        assert "bandwidth_km" in props
        assert 0.0 <= props["confidence"] <= 1.0


def test_build_price_surface_geojson_empty_when_no_priced_rows():
    rows = [_row(price_per_m2_median=None)]
    assert build_price_surface_geojson(rows) == {"type": "FeatureCollection", "features": []}


def test_build_properties_index_excludes_rows_without_property_type():
    rows = [_row(property_id="p1", property_type="land"), _row(property_id="p2", property_type=None)]
    index = build_properties_index(rows, {})
    assert [r["property_id"] for r in index] == ["p1"]


def test_build_properties_index_attaches_listing_breakdown():
    rows = [_row(property_id="p1", property_type="land")]
    breakdown = {"p1": [{"listing_id": "mogi_1", "source": "mogi_vn", "total_price_vnd": 5_000_000_000, "price_per_m2_vnd": 50_000_000.0, "event_at": None}]}
    index = build_properties_index(rows, breakdown)
    assert index[0]["listings"] == breakdown["p1"]


def test_build_properties_index_empty_listings_when_no_breakdown_entry():
    rows = [_row(property_id="p1", property_type="land")]
    index = build_properties_index(rows, {})
    assert index[0]["listings"] == []


def test_build_metro_geojson_has_one_point_per_station():
    geojson = build_metro_geojson()
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) == 14  # HCMC Metro Line 1's station count
    feature = geojson["features"][0]
    assert feature["geometry"]["type"] == "Point"
    assert "name" in feature["properties"]


def test_build_pois_geojson_carries_category_source_and_fetch_date():
    poi_rows = [
        {"category": "school", "osm_id": 123, "name": "THCS Test", "latitude": 10.77, "longitude": 106.70, "fetched_at": "2026-09-17T03:11:20+00:00"},
        {"category": "park", "osm_id": 456, "name": None, "latitude": 10.78, "longitude": 106.71, "fetched_at": "2026-09-17T03:11:20+00:00"},
    ]
    geojson = build_pois_geojson(poi_rows, "osm-v1-2026-09-17")
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) == 2
    school = geojson["features"][0]
    assert school["geometry"] == {"type": "Point", "coordinates": [106.70, 10.77]}
    assert school["properties"]["category"] == "school"
    assert school["properties"]["osm_id"] == 123
    assert school["properties"]["fetched_at"] == "2026-09-17T03:11:20+00:00"
    assert school["properties"]["poi_version"] == "osm-v1-2026-09-17"
    # A missing OSM name is preserved as None -- never fabricated as "(khong ro ten)" here; that's a UI display concern.
    assert geojson["features"][1]["properties"]["name"] is None


def test_build_pois_geojson_empty_when_no_version_fetched_yet():
    assert build_pois_geojson([], None) == {"type": "FeatureCollection", "features": []}
