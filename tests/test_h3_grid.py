from src.geospatial.h3_grid import aggregate_by_h3_cell, h3_cell_boundary, latlon_to_h3_cell


def test_latlon_to_h3_cell_returns_a_string():
    cell = latlon_to_h3_cell(10.7724, 106.6980)
    assert isinstance(cell, str)
    assert len(cell) > 0


def test_same_point_always_maps_to_same_cell():
    a = latlon_to_h3_cell(10.7724, 106.6980)
    b = latlon_to_h3_cell(10.7724, 106.6980)
    assert a == b


def test_h3_cell_boundary_returns_a_polygon():
    cell = latlon_to_h3_cell(10.7724, 106.6980)
    boundary = h3_cell_boundary(cell)
    assert len(boundary) >= 5  # hexagon (6) or pentagon (5, rare)
    for lat, lon in boundary:
        assert -90 <= lat <= 90
        assert -180 <= lon <= 180


def test_aggregate_by_h3_cell_groups_and_computes_stats():
    cell = latlon_to_h3_cell(10.7724, 106.6980)
    properties = [
        {"h3_cell": cell, "property_type": "land", "price_per_m2_median": 10.0},
        {"h3_cell": cell, "property_type": "land", "price_per_m2_median": 20.0},
        {"h3_cell": cell, "property_type": "land", "price_per_m2_median": 30.0},
    ]
    results = aggregate_by_h3_cell(properties)
    assert len(results) == 1
    agg = results[0]
    assert agg.property_type == "land"
    assert agg.n_properties == 3
    assert agg.median_price_per_m2 == 20.0
    assert agg.price_per_m2_q25 < agg.median_price_per_m2 < agg.price_per_m2_q75


def test_aggregate_by_h3_cell_never_mixes_property_types_in_one_cell():
    cell = latlon_to_h3_cell(10.7724, 106.6980)
    properties = [
        {"h3_cell": cell, "property_type": "land", "price_per_m2_median": 10.0},
        {"h3_cell": cell, "property_type": "land", "price_per_m2_median": 20.0},
        {"h3_cell": cell, "property_type": "apartment", "price_per_m2_median": 500.0},
        {"h3_cell": cell, "property_type": "apartment", "price_per_m2_median": 600.0},
    ]
    results = aggregate_by_h3_cell(properties)
    # Same cell, two property types -> two separate aggregates, never
    # blended into one median.
    by_type = {agg.property_type: agg for agg in results}
    assert set(by_type) == {"land", "apartment"}
    assert by_type["land"].median_price_per_m2 == 15.0
    assert by_type["apartment"].median_price_per_m2 == 550.0
    assert by_type["land"].n_properties == 2
    assert by_type["apartment"].n_properties == 2


def test_aggregate_by_h3_cell_skips_missing_location_price_or_type():
    cell = latlon_to_h3_cell(10.7724, 106.6980)
    properties = [
        {"h3_cell": cell, "property_type": "land", "price_per_m2_median": 10.0},
        {"h3_cell": None, "property_type": "land", "price_per_m2_median": 999.0},  # ungeocoded
        {"h3_cell": cell, "property_type": "land", "price_per_m2_median": None},  # no price
        {"h3_cell": cell, "property_type": None, "price_per_m2_median": 999.0},  # no type
    ]
    results = aggregate_by_h3_cell(properties)
    assert len(results) == 1
    assert results[0].n_properties == 1
    assert results[0].median_price_per_m2 == 10.0


def test_aggregate_by_h3_cell_single_property_collapses_quartiles_to_a_point():
    cell = latlon_to_h3_cell(10.7724, 106.6980)
    results = aggregate_by_h3_cell([{"h3_cell": cell, "property_type": "land", "price_per_m2_median": 42.0}])
    assert results[0].price_per_m2_q25 == results[0].price_per_m2_q75 == 42.0
