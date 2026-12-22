"""Integration tests for the price estimates,
against hcmc_land_test -- seeds feature_snapshots/property_snapshots/
dataset_splits directly (this module only ever reads those, plus
`properties`), same approach as tests/test_dataset_split.py.
"""

from datetime import datetime, timezone

import pytest

try:
    import psycopg
    from psycopg.types.json import Jsonb

    from src.db.connection import DbConfig, connect
    from src.modeling.comparable_engine import MIN_COMPARABLES, find_comparables, fit_area_elasticity

    _TEST_DB = DbConfig(dbname="hcmc_land_test")
    _conn = connect(_TEST_DB)
    _conn.close()
    _DB_AVAILABLE = True
except Exception:
    _DB_AVAILABLE = False

pytestmark = pytest.mark.skipif(not _DB_AVAILABLE, reason="hcmc_land_test database not reachable")

_FEATURE_VERSION = "test-comp-feat-v1"
_AREA_BASIS = "unknown"


@pytest.fixture
def conn():
    connection = connect(DbConfig(dbname="hcmc_land_test"))
    yield connection
    connection.close()


def _cleanup(conn, property_ids: list[str], split_versions: list[str]) -> None:
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM comparable_estimates WHERE subject_property_id = ANY(%s)", (property_ids,))
        cur.execute("DELETE FROM dataset_splits WHERE split_version = ANY(%s)", (split_versions,))
        cur.execute("DELETE FROM property_snapshots WHERE property_id = ANY(%s)", (property_ids,))
        cur.execute("DELETE FROM feature_snapshots WHERE property_id = ANY(%s)", (property_ids,))
        cur.execute("DELETE FROM properties WHERE property_id = ANY(%s)", (property_ids,))
    conn.commit()


def _seed_property(
    conn, property_id: str, property_type: str, district: str | None, area_m2: float,
    price_per_m2: float | None, bedrooms: int | None = None, unverified: bool = False,
) -> None:
    import math

    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO properties (property_id, property_type, listing_ids, n_sources, resolution_version) "
            "VALUES (%s, %s, '{}', 1, 'test') ON CONFLICT (property_id) DO NOTHING",
            (property_id, property_type),
        )
        area_key = "PHY02" if property_type == "land" else "PHY03"
        values = {"PHY01": property_type, area_key: math.log(area_m2)}
        if district:
            values["LOC01"] = district
        if bedrooms is not None:
            values["PHY06"] = bedrooms
        cur.execute(
            "INSERT INTO feature_snapshots (property_id, t0, feature_set_version, values, missing_reasons, source_versions) "
            "VALUES (%s, %s, %s, %s, '{}', '{}')",
            (property_id, datetime.now(timezone.utc), _FEATURE_VERSION, Jsonb(values)),
        )
        if price_per_m2 is not None:
            total_price = round(price_per_m2 * area_m2)
            cur.execute(
                "INSERT INTO property_snapshots (property_id, resolution_version, window_start, window_end, "
                "area_basis, n_listings, n_sources, n_price_events, source_price_event_ids, price_median, "
                "price_per_m2_median, has_unverified_members) "
                "VALUES (%s, 'test', %s, %s, %s, 1, 1, 1, '{}', %s, %s, %s)",
                (
                    property_id, datetime(2020, 1, 1, tzinfo=timezone.utc), datetime(2027, 1, 1, tzinfo=timezone.utc),
                    _AREA_BASIS, total_price, price_per_m2, unverified,
                ),
            )
    conn.commit()


def _seed_split(conn, split_version: str, property_id: str, property_type: str, split_group: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO dataset_splits (split_version, property_id, property_type_segment, split_group) "
            "VALUES (%s, %s, %s, %s)",
            (split_version, property_id, property_type, split_group),
        )
    conn.commit()


def test_abstains_when_subject_has_no_feature_snapshot(conn):
    subject = "test_comp_nosnap"
    _cleanup(conn, [subject], [])
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO properties (property_id, property_type, listing_ids, n_sources, resolution_version) "
                "VALUES (%s, 'land', '{}', 1, 'test')",
                (subject,),
            )
        conn.commit()
        estimate = find_comparables(conn, subject, "sv-x", _FEATURE_VERSION, "t25-test")
        assert estimate.status == "abstained"
        assert estimate.abstain_reason == "subject_missing_property_type_or_area"
    finally:
        _cleanup(conn, [subject], [])


def test_abstains_when_fewer_than_min_comparables_exist(conn):
    subject = "test_comp_a_subj"
    others = ["test_comp_a_c1", "test_comp_a_c2"]  # only 2 -- below MIN_COMPARABLES
    ids = [subject] + others
    _cleanup(conn, ids, [])
    try:
        _seed_property(conn, subject, "land", "Quận 1", 100.0, None)
        _seed_property(conn, others[0], "land", "Quận 1", 95.0, 50_000_000)
        _seed_property(conn, others[1], "land", "Quận 1", 105.0, 52_000_000)

        estimate = find_comparables(conn, subject, "sv-x", _FEATURE_VERSION, "t25-test")
        assert estimate.status == "abstained"
        assert f"need >= {MIN_COMPARABLES}" in estimate.abstain_reason
    finally:
        _cleanup(conn, ids, [])


def test_estimates_from_same_district_comparables(conn):
    subject = "test_comp_b_subj"
    comps = [f"test_comp_b_c{i}" for i in range(4)]
    ids = [subject] + comps
    _cleanup(conn, ids, [])
    try:
        _seed_property(conn, subject, "land", "Quận 1", 100.0, None)
        prices = [40_000_000, 42_000_000, 44_000_000, 46_000_000]
        for cid, price in zip(comps, prices):
            _seed_property(conn, cid, "land", "Quận 1", 100.0, price)

        estimate = find_comparables(conn, subject, "sv-x", _FEATURE_VERSION, "t25-test")
        assert estimate.status == "estimated"
        assert estimate.tier_used == "same_district"
        assert estimate.n_comparables_used == 4
        assert estimate.estimated_price_per_m2 == pytest.approx(43_000_000, rel=0.01)  # median of 40/42/44/46
        assert estimate.estimated_total_price == pytest.approx(estimate.estimated_price_per_m2 * 100.0, rel=0.01)

        with conn.cursor() as cur:
            cur.execute("SELECT status FROM comparable_estimates WHERE subject_property_id = %s", (subject,))
            (persisted_status,) = cur.fetchone()
        assert persisted_status == "estimated"
    finally:
        _cleanup(conn, ids, [])


def test_falls_back_to_citywide_when_same_district_insufficient(conn):
    subject = "test_comp_c_subj"
    same_district = ["test_comp_c_d1"]
    other_district = [f"test_comp_c_o{i}" for i in range(4)]
    ids = [subject] + same_district + other_district
    _cleanup(conn, ids, [])
    try:
        _seed_property(conn, subject, "house", "Quận 1", 80.0, None)
        _seed_property(conn, same_district[0], "house", "Quận 1", 82.0, 60_000_000)
        for i, cid in enumerate(other_district):
            _seed_property(conn, cid, "house", "Quận 3", 80.0, 55_000_000)

        estimate = find_comparables(conn, subject, "sv-x", _FEATURE_VERSION, "t25-test")
        assert estimate.status == "estimated"
        assert estimate.tier_used == "citywide_fallback"
        assert estimate.n_comparables_same_district == 1
        assert estimate.n_comparables_used == 5  # 1 same-district + 4 other-district, pool widened
    finally:
        _cleanup(conn, ids, [])


def test_excludes_comparables_with_unverified_grouping(conn):
    subject = "test_comp_d_subj"
    good = [f"test_comp_d_g{i}" for i in range(3)]
    bad = "test_comp_d_bad"
    ids = [subject] + good + [bad]
    _cleanup(conn, ids, [])
    try:
        _seed_property(conn, subject, "apartment", "Quận 7", 70.0, None)
        for cid in good:
            _seed_property(conn, cid, "apartment", "Quận 7", 70.0, 45_000_000)
        _seed_property(conn, bad, "apartment", "Quận 7", 70.0, 200_000_000, unverified=True)  # outlier, must be excluded

        estimate = find_comparables(conn, subject, "sv-x", _FEATURE_VERSION, "t25-test")
        assert estimate.status == "estimated"
        assert estimate.n_comparables_used == 3  # bad one excluded
        assert estimate.estimated_price_per_m2 == pytest.approx(45_000_000, rel=0.01)
        used_ids = {c["property_id"] for c in estimate.displayed_comparables}
        assert bad not in used_ids
    finally:
        _cleanup(conn, ids, [])


def test_elasticity_fit_requires_minimum_training_observations(conn):
    ids = [f"test_comp_e_t{i}" for i in range(5)]  # below MIN_ELASTICITY_OBS
    split_version = "test-comp-split-e"
    _cleanup(conn, ids, [split_version])
    try:
        for i, pid in enumerate(ids):
            _seed_property(conn, pid, "land", "Quận 1", 80.0 + i * 5, 40_000_000 - i * 500_000)
            _seed_split(conn, split_version, pid, "land", "train")

        fit = fit_area_elasticity(conn, split_version, _FEATURE_VERSION, "land", _AREA_BASIS)
        assert fit is None  # too few observations -- no invented coefficient
    finally:
        _cleanup(conn, ids, [split_version])


def test_restrict_candidates_to_split_group_excludes_other_groups(conn):
    """Held-out evaluation (src/modeling/evaluate_comparable_baseline.py)
    must not let a `test`-split subject draw comparables from OTHER
    test-split properties -- that would leak test labels into the
    "evidence" instead of measuring generalization to unseen data.
    """
    subject = "test_comp_g_subj"
    train_comps = [f"test_comp_g_train{i}" for i in range(3)]
    test_comps = [f"test_comp_g_test{i}" for i in range(3)]
    ids = [subject] + train_comps + test_comps
    split_version = "test-comp-split-g"
    _cleanup(conn, ids, [split_version])
    try:
        _seed_property(conn, subject, "land", "Quận 1", 100.0, None)
        _seed_split(conn, split_version, subject, "land", "test")
        for cid in train_comps:
            _seed_property(conn, cid, "land", "Quận 1", 100.0, 40_000_000)
            _seed_split(conn, split_version, cid, "land", "train")
        for cid in test_comps:
            _seed_property(conn, cid, "land", "Quận 1", 100.0, 90_000_000)  # would skew the median if leaked in
            _seed_split(conn, split_version, cid, "land", "test")

        estimate = find_comparables(
            conn, subject, split_version, _FEATURE_VERSION, "t25-test", restrict_candidates_to_split_group="train",
        )
        assert estimate.status == "estimated"
        assert estimate.n_comparables_used == 3  # only the 3 train-split comps, none of the 3 test-split ones
        used_ids = {c["property_id"] for c in estimate.displayed_comparables}
        assert used_ids == set(train_comps)
        assert estimate.estimated_price_per_m2 == pytest.approx(40_000_000, rel=0.01)
    finally:
        _cleanup(conn, ids, [split_version])


def test_fit_area_elasticity_does_not_double_count_property_with_duplicate_snapshots(conn):
    """Real-data regression: 746 of 767 priced properties in the live DB
    have TWO property_snapshots rows at the same area_basis (T17a's
    periodic re-aggregation run froze a new row per property instead of
    editing the old one -- by design, T19 never overwrites). Without
    DISTINCT ON in fit_area_elasticity's join, each such property fans
    out into 2 identical (area, price) training points instead of 1,
    inflating n_obs and that property's effective weight.
    """
    ids = [f"test_comp_h_t{i}" for i in range(9)]  # 9 singly-snapshotted + 1 doubly-snapshotted = 10 == MIN_ELASTICITY_OBS
    dupe_id = "test_comp_h_dupe"
    all_ids = ids + [dupe_id]
    split_version = "test-comp-split-h"
    _cleanup(conn, all_ids, [split_version])
    try:
        for i, pid in enumerate(ids):
            _seed_property(conn, pid, "land", "Quận 1", 80.0 + i * 5, 40_000_000 - i * 500_000)
            _seed_split(conn, split_version, pid, "land", "train")
        _seed_property(conn, dupe_id, "land", "Quận 1", 120.0, 35_000_000)
        _seed_split(conn, split_version, dupe_id, "land", "train")
        # A second property_snapshots row for the SAME property_id/area_basis --
        # e.g. what a later re-aggregation run under a new resolution_version produces.
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO property_snapshots (property_id, resolution_version, window_start, window_end, "
                "area_basis, n_listings, n_sources, n_price_events, source_price_event_ids, price_median, "
                "price_per_m2_median, has_unverified_members) "
                "VALUES (%s, 'test-rerun', %s, %s, %s, 1, 1, 1, '{}', %s, %s, %s)",
                (dupe_id, datetime(2020, 1, 1, tzinfo=timezone.utc), datetime(2027, 1, 1, tzinfo=timezone.utc), _AREA_BASIS, round(35_000_000 * 120.0), 35_000_000, False),
            )
        conn.commit()

        fit = fit_area_elasticity(conn, split_version, _FEATURE_VERSION, "land", _AREA_BASIS)
        assert fit is not None
        assert fit.n_obs == 10  # 10 DISTINCT properties, not 11 rows
    finally:
        _cleanup(conn, all_ids, [split_version])


def test_reproducible_given_identical_inputs(conn):
    subject = "test_comp_f_subj"
    comps = [f"test_comp_f_c{i}" for i in range(4)]
    ids = [subject] + comps
    _cleanup(conn, ids, [])
    try:
        _seed_property(conn, subject, "land", "Quận 5", 90.0, None)
        for i, cid in enumerate(comps):
            _seed_property(conn, cid, "land", "Quận 5", 90.0, 30_000_000 + i * 1_000_000)

        e1 = find_comparables(conn, subject, "sv-x", _FEATURE_VERSION, "t25-test")
        e2 = find_comparables(conn, subject, "sv-x", _FEATURE_VERSION, "t25-test")
        assert e1.estimated_price_per_m2 == e2.estimated_price_per_m2
        assert e1.tier_used == e2.tier_used
        assert e1.n_comparables_used == e2.n_comparables_used
    finally:
        _cleanup(conn, ids, [])
