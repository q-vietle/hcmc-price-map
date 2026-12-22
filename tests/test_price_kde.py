"""Tests for the adaptive-bandwidth Gaussian KDE price surface
(src/geospatial/price_kde.py) -- pure computation, no DB, no network.
"""

import math

from src.geospatial.price_kde import (
    CONFIDENCE_SATURATION_SUPPORT,
    MIN_SUPPORT,
    build_price_surface,
)

# A tight cluster of 10 "land" properties within ~150m of each other
# (well under SUPPORT_RADIUS_KM=1.5), all priced 100M VND/m2 -- dense
# enough to clear MIN_SUPPORT everywhere near it.
_CLUSTER_CENTER = (10.7800, 106.7000)
_CLUSTER_PROPERTIES = [
    {
        "property_type": "land",
        "latitude": _CLUSTER_CENTER[0] + 0.0005 * (i % 3),
        "longitude": _CLUSTER_CENTER[1] + 0.0005 * (i // 3),
        "price_per_m2_median": 100_000_000.0,
    }
    for i in range(10)
]
# One isolated "land" property far (>10km) from the cluster and from
# every other point -- nothing else is anywhere near it.
_ISOLATED_PROPERTY = {
    "property_type": "land", "latitude": 10.60, "longitude": 106.55, "price_per_m2_median": 50_000_000.0,
}


def test_build_price_surface_empty_input_returns_empty():
    assert build_price_surface([], "land") == []


def test_build_price_surface_only_uses_the_requested_property_type():
    rows = _CLUSTER_PROPERTIES + [
        {"property_type": "apartment", "latitude": _CLUSTER_CENTER[0], "longitude": _CLUSTER_CENTER[1], "price_per_m2_median": 999_000_000.0}
    ]
    surface = build_price_surface(rows, "land")
    assert len(surface) > 0
    assert all(cell.property_type == "land" for cell in surface)
    # The apartment-only price never leaks into the land surface -- every
    # cell's smoothed value stays near the land cluster's own price.
    assert all(cell.smoothed_price_per_m2 < 200_000_000.0 for cell in surface)


def test_build_price_surface_skips_rows_missing_price_or_coordinates():
    rows = _CLUSTER_PROPERTIES + [
        {"property_type": "land", "latitude": None, "longitude": None, "price_per_m2_median": 999.0},
        {"property_type": "land", "latitude": 10.0, "longitude": 106.0, "price_per_m2_median": None},
        {"property_type": "land", "latitude": 10.0, "longitude": 106.0, "price_per_m2_median": 0},
    ]
    surface = build_price_surface(rows, "land")
    # None of the bad rows contributed -- surface still reflects only the real cluster.
    assert len(surface) > 0
    for cell in surface:
        assert 50_000_000.0 < cell.smoothed_price_per_m2 < 200_000_000.0


def test_build_price_surface_cell_at_cluster_center_recovers_the_cluster_price():
    surface = build_price_surface(_CLUSTER_PROPERTIES, "land")
    nearest = min(
        surface,
        key=lambda c: (c.latitude - _CLUSTER_CENTER[0]) ** 2 + (c.longitude - _CLUSTER_CENTER[1]) ** 2,
    )
    # All 10 inputs are exactly 100M -- the smoothed value at the cluster's
    # own center should recover that value almost exactly.
    assert math.isclose(nearest.smoothed_price_per_m2, 100_000_000.0, rel_tol=0.01)
    assert nearest.n_support >= MIN_SUPPORT


def test_build_price_surface_masks_out_cells_with_too_little_nearby_support():
    surface = build_price_surface(_CLUSTER_PROPERTIES + [_ISOLATED_PROPERTY], "land")
    # The isolated point has zero OTHER points within SUPPORT_RADIUS_KM of
    # it (n_support would be 1, itself only) -- no cell near it should
    # survive the minimum-support mask.
    near_isolated = [
        c for c in surface
        if abs(c.latitude - _ISOLATED_PROPERTY["latitude"]) < 0.05
        and abs(c.longitude - _ISOLATED_PROPERTY["longitude"]) < 0.05
    ]
    assert near_isolated == []
    for cell in surface:
        assert cell.n_support >= MIN_SUPPORT


def test_build_price_surface_confidence_is_bounded_and_saturates():
    surface = build_price_surface(_CLUSTER_PROPERTIES, "land")
    for cell in surface:
        assert 0.0 <= cell.confidence <= 1.0
        if cell.n_support >= CONFIDENCE_SATURATION_SUPPORT:
            assert cell.confidence == 1.0


def test_build_price_surface_bandwidth_is_positive_and_widens_with_sparser_data():
    # A second run with only 3 of the 10 cluster points (still >= MIN_SUPPORT
    # but sparser) should need a wider adaptive bandwidth at the same
    # center than the full 10-point cluster does.
    sparse = _CLUSTER_PROPERTIES[:3]
    dense_surface = build_price_surface(_CLUSTER_PROPERTIES, "land")
    sparse_surface = build_price_surface(sparse, "land")

    def _nearest(surface):
        return min(
            surface,
            key=lambda c: (c.latitude - _CLUSTER_CENTER[0]) ** 2 + (c.longitude - _CLUSTER_CENTER[1]) ** 2,
        )

    dense_cell = _nearest(dense_surface)
    sparse_cell = _nearest(sparse_surface)
    assert dense_cell.bandwidth_km > 0
    assert sparse_cell.bandwidth_km > 0
    assert sparse_cell.bandwidth_km >= dense_cell.bandwidth_km


def test_build_price_surface_log_and_exp_values_are_consistent():
    surface = build_price_surface(_CLUSTER_PROPERTIES, "land")
    for cell in surface:
        assert math.isclose(math.exp(cell.smoothed_log_price_per_m2), cell.smoothed_price_per_m2, rel_tol=1e-9)


def test_build_price_surface_every_cell_has_a_valid_h3_id():
    import h3
    surface = build_price_surface(_CLUSTER_PROPERTIES, "land")
    assert len(surface) > 0
    for cell in surface:
        assert h3.is_valid_cell(cell.h3_cell)
