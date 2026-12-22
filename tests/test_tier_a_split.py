"""Tests for src/modeling/tier_a_split.py -- Tier-A diagnostic
split, built WITHIN each (district x property_type) cell instead of
whole-district assignment. Same seeding pattern as
tests/test_dataset_split.py; a pure unit test for the deterministic
assignment function, then DB integration tests for the full builder.
"""

from datetime import datetime, timezone

import pytest

from src.modeling.comparable_engine import MIN_COMPARABLES
from src.modeling.tier_a_split import MIN_CELL_SIZE, _assign_within_cell

try:
    import psycopg
    from psycopg.types.json import Jsonb

    from src.db.connection import DbConfig, connect
    from src.modeling.tier_a_split import build_tier_a_split

    _TEST_DB = DbConfig(dbname="hcmc_land_test")
    _conn = connect(_TEST_DB)
    _conn.close()
    _DB_AVAILABLE = True
except Exception:
    _DB_AVAILABLE = False


# ---- Pure unit tests: _assign_within_cell (no DB) ----

def test_assign_within_cell_is_deterministic():
    ids = [f"p{i}" for i in range(20)]
    a1 = _assign_within_cell(ids, 0.25)
    a2 = _assign_within_cell(ids, 0.25)
    assert a1 == a2


def test_assign_within_cell_every_property_assigned_exactly_once():
    ids = [f"p{i}" for i in range(17)]
    assignment = _assign_within_cell(ids, 0.25)
    assert set(assignment.keys()) == set(ids)
    assert set(assignment.values()) <= {"train", "test"}


def test_assign_within_cell_never_drops_train_below_min_comparables():
    # A tiny cell where the raw test_fraction would leave train < MIN_COMPARABLES.
    ids = [f"p{i}" for i in range(MIN_COMPARABLES + 1)]  # e.g. 4 properties
    assignment = _assign_within_cell(ids, test_fraction=0.5)  # naive 50% -> 2 test, 2 train would be fine, but push further
    n_train = sum(1 for g in assignment.values() if g == "train")
    assert n_train >= MIN_COMPARABLES


def test_assign_within_cell_holds_out_roughly_requested_fraction():
    ids = [f"p{i}" for i in range(40)]
    assignment = _assign_within_cell(ids, test_fraction=0.25)
    n_test = sum(1 for g in assignment.values() if g == "test")
    assert n_test == 10  # round(40 * 0.25), well clear of the MIN_COMPARABLES floor


pytestmark = pytest.mark.skipif(not _DB_AVAILABLE, reason="hcmc_land_test database not reachable")
_FEATURE_VERSION = "test-feat-tierA-v1"


@pytest.fixture
def conn():
    connection = connect(DbConfig(dbname="hcmc_land_test"))
    yield connection
    connection.close()


def _cleanup(conn, property_ids: list[str], split_versions: list[str]) -> None:
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM dataset_splits WHERE split_version = ANY(%s)", (split_versions,))
        cur.execute("DELETE FROM dataset_split_segments WHERE split_version = ANY(%s)", (split_versions,))
        cur.execute("DELETE FROM feature_snapshots WHERE property_id = ANY(%s)", (property_ids,))
        cur.execute("DELETE FROM properties WHERE property_id = ANY(%s)", (property_ids,))
    conn.commit()


def _seed_property(conn, property_id: str, property_type: str, district: str | None) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO properties (property_id, property_type, listing_ids, n_sources, resolution_version) "
            "VALUES (%s, %s, '{}', 1, 'test') ON CONFLICT (property_id) DO NOTHING",
            (property_id, property_type),
        )
        values = {"PHY01": property_type}
        missing = {}
        if district:
            values["LOC01"] = district
        else:
            missing["LOC01"] = "missing_district"
        cur.execute(
            "INSERT INTO feature_snapshots (property_id, t0, feature_set_version, values, missing_reasons, source_versions) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (property_id, datetime.now(timezone.utc), _FEATURE_VERSION, Jsonb(values), Jsonb(missing), Jsonb({})),
        )
    conn.commit()


def test_small_district_cell_is_excluded_not_split(conn):
    version = "test-tierA-a"
    ids = [f"test_tierA_a{i}" for i in range(MIN_CELL_SIZE - 1)]  # below MIN_CELL_SIZE
    _cleanup(conn, ids, [version])
    try:
        for pid in ids:
            _seed_property(conn, pid, "land", "Huyện Củ Chi")
        result = build_tier_a_split(conn, version, _FEATURE_VERSION)
        cell = next(c for c in result.cells if c.district == "Huyện Củ Chi")
        assert cell.status == "insufficient_data"
        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT split_group FROM dataset_splits WHERE split_version = %s AND property_id = ANY(%s)",
                (version, ids),
            )
            groups = {r[0] for r in cur.fetchall()}
        assert groups == {"excluded"}
    finally:
        _cleanup(conn, ids, [version])


def test_eligible_cell_splits_within_the_district_not_by_whole_district(conn):
    version = "test-tierA-b"
    ids = [f"test_tierA_b{i}" for i in range(20)]
    _cleanup(conn, ids, [version])
    try:
        for pid in ids:
            _seed_property(conn, pid, "house", "Quận 1")  # ONE district, split within it
        result = build_tier_a_split(conn, version, _FEATURE_VERSION)
        cell = next(c for c in result.cells if c.district == "Quận 1")
        assert cell.status == "eligible"
        assert cell.n_train >= MIN_COMPARABLES
        assert cell.n_test >= 1

        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT split_group FROM dataset_splits WHERE split_version = %s AND property_id = ANY(%s)",
                (version, ids),
            )
            groups = {r[0] for r in cur.fetchall()}
        # UNLIKE T24a, the SAME district legitimately contains BOTH train and test here.
        assert groups == {"train", "test"}
    finally:
        _cleanup(conn, ids, [version])


def test_no_property_appears_in_more_than_one_split_group(conn):
    version = "test-tierA-c"
    ids = [f"test_tierA_c{i}" for i in range(15)]
    _cleanup(conn, ids, [version])
    try:
        for pid in ids:
            _seed_property(conn, pid, "apartment", "Quận 7")
        build_tier_a_split(conn, version, _FEATURE_VERSION)
        with conn.cursor() as cur:
            cur.execute(
                "SELECT property_id, count(DISTINCT split_group) FROM dataset_splits "
                "WHERE split_version = %s AND property_id = ANY(%s) GROUP BY property_id HAVING count(DISTINCT split_group) > 1",
                (version, ids),
            )
            leaks = cur.fetchall()
        assert leaks == []
    finally:
        _cleanup(conn, ids, [version])


def test_rebuilding_the_same_split_version_is_refused(conn):
    version = "test-tierA-d"
    ids = [f"test_tierA_d{i}" for i in range(10)]
    _cleanup(conn, ids, [version])
    try:
        for pid in ids:
            _seed_property(conn, pid, "land", "Quận 3")
        build_tier_a_split(conn, version, _FEATURE_VERSION)
        with pytest.raises(ValueError, match="already exists"):
            build_tier_a_split(conn, version, _FEATURE_VERSION)
    finally:
        _cleanup(conn, ids, [version])
