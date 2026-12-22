"""Integration tests for the dataset split, against
hcmc_land_test -- same pattern as the other DB integration tests.
Seeds `feature_snapshots` directly (this module only ever reads
property_type/district off the latest snapshot per property -- see
src/modeling/dataset_split.py's fetch_latest_segment_inputs()), rather
than re-running the full collection->resolve->geocode->snapshot chain
for every synthetic property in every test.
"""

from datetime import datetime, timezone

import pytest

try:
    import psycopg
    from psycopg.types.json import Jsonb

    from src.db.connection import DbConfig, connect
    from src.modeling.dataset_split import (
        MIN_GEOGRAPHIC_UNITS_FOR_VAL,
        MIN_SEGMENT_SIZE,
        build_dataset_split,
    )

    _TEST_DB = DbConfig(dbname="hcmc_land_test")
    _conn = connect(_TEST_DB)
    _conn.close()
    _DB_AVAILABLE = True
except Exception:
    _DB_AVAILABLE = False

pytestmark = pytest.mark.skipif(not _DB_AVAILABLE, reason="hcmc_land_test database not reachable")

_FEATURE_VERSION = "test-feat-split-v1"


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


def test_segment_with_too_few_properties_is_insufficient_data(conn):
    ids = [f"test_split_a{i}" for i in range(5)]
    version = "test-split-a"
    _cleanup(conn, ids, [version])
    try:
        for i, pid in enumerate(ids):
            _seed_property(conn, pid, "other", f"Quận {i % 2 + 1}")

        result = build_dataset_split(conn, version, _FEATURE_VERSION)
        segment = next(s for s in result.segments if s.property_type_segment == "other")
        assert segment.status == "insufficient_data"
        assert "properties" in segment.reason

        with conn.cursor() as cur:
            cur.execute(
                "SELECT split_group FROM dataset_splits WHERE split_version = %s AND property_id = ANY(%s)",
                (version, ids),
            )
            groups = {r[0] for r in cur.fetchall()}
        assert groups == {"excluded"}  # tracked, not silently dropped
    finally:
        _cleanup(conn, ids, [version])


def test_segment_with_only_one_district_is_insufficient_data(conn):
    ids = [f"test_split_b{i}" for i in range(MIN_SEGMENT_SIZE + 5)]
    version = "test-split-b"
    _cleanup(conn, ids, [version])
    try:
        for pid in ids:
            _seed_property(conn, pid, "land", "Quận 7")  # all the SAME single district

        result = build_dataset_split(conn, version, _FEATURE_VERSION)
        segment = next(s for s in result.segments if s.property_type_segment == "land")
        assert segment.status == "insufficient_data"
        assert "geographic units" in segment.reason
    finally:
        _cleanup(conn, ids, [version])


def test_eligible_segment_keeps_each_district_entirely_in_one_split(conn):
    ids = []
    version = "test-split-c"
    districts = {"Quận 1": 30, "Quận 3": 20, "Quận 7": 15, "Huyện Củ Chi": 10}
    try:
        i = 0
        for district, count in districts.items():
            for _ in range(count):
                pid = f"test_split_c{i}"
                ids.append(pid)
                i += 1
        _cleanup(conn, ids, [version])
        i = 0
        for district, count in districts.items():
            for _ in range(count):
                _seed_property(conn, ids[i], "house", district)
                i += 1

        result = build_dataset_split(conn, version, _FEATURE_VERSION)
        segment = next(s for s in result.segments if s.property_type_segment == "house")
        assert segment.status == "eligible"
        assert segment.n_train + segment.n_val + segment.n_test == segment.n_properties

        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT geographic_unit, split_group FROM dataset_splits "
                "WHERE split_version = %s AND property_type_segment = 'house'",
                (version,),
            )
            rows = cur.fetchall()
        # Each district must map to EXACTLY one split_group across all its properties.
        by_district: dict[str, set[str]] = {}
        for district, split_group in rows:
            by_district.setdefault(district, set()).add(split_group)
        assert all(len(groups) == 1 for groups in by_district.values()), by_district
    finally:
        _cleanup(conn, ids, [version])


def test_no_property_appears_in_more_than_one_split_group(conn):
    ids = []
    version = "test-split-d"
    districts = {"Quận 1": 30, "Quận 3": 20, "Quận 7": 15}
    try:
        i = 0
        for district, count in districts.items():
            for _ in range(count):
                ids.append(f"test_split_d{i}")
                i += 1
        _cleanup(conn, ids, [version])
        i = 0
        for district, count in districts.items():
            for _ in range(count):
                _seed_property(conn, ids[i], "apartment", district)
                i += 1

        build_dataset_split(conn, version, _FEATURE_VERSION)

        with conn.cursor() as cur:
            cur.execute(
                "SELECT property_id, count(DISTINCT split_group) FROM dataset_splits "
                "WHERE split_version = %s AND property_id = ANY(%s) GROUP BY property_id HAVING count(DISTINCT split_group) > 1",
                (version, ids),
            )
            leaks = cur.fetchall()
        assert leaks == []  # automated leakage check
    finally:
        _cleanup(conn, ids, [version])


def test_rebuilding_the_same_split_version_is_refused(conn):
    ids = [f"test_split_e{i}" for i in range(5)]
    version = "test-split-e"
    _cleanup(conn, ids, [version])
    try:
        for pid in ids:
            _seed_property(conn, pid, "other", "Quận 1")
        build_dataset_split(conn, version, _FEATURE_VERSION)

        with pytest.raises(ValueError, match="already exists"):
            build_dataset_split(conn, version, _FEATURE_VERSION)
    finally:
        _cleanup(conn, ids, [version])


def test_property_missing_district_is_excluded_not_silently_dropped(conn):
    ids = [f"test_split_f{i}" for i in range(MIN_SEGMENT_SIZE + 5)]
    version = "test-split-f"
    _cleanup(conn, ids, [version])
    try:
        districts = ["Quận 1", "Quận 3", "Huyện Củ Chi"]
        for i, pid in enumerate(ids[:-1]):
            _seed_property(conn, pid, "land", districts[i % 3])
        _seed_property(conn, ids[-1], "land", None)  # no district at all

        build_dataset_split(conn, version, _FEATURE_VERSION)
        with conn.cursor() as cur:
            cur.execute(
                "SELECT split_group, exclusion_reason FROM dataset_splits WHERE split_version = %s AND property_id = %s",
                (version, ids[-1]),
            )
            split_group, reason = cur.fetchone()
        assert split_group == "excluded"
        assert reason == "missing_geographic_unit_for_this_property"
    finally:
        _cleanup(conn, ids, [version])


def test_segment_below_val_threshold_falls_back_to_train_test_only(conn):
    ids = []
    version = "test-split-g"
    districts = {"Quận 1": 15, "Quận 3": 15}  # exactly 2 -- eligible, but no val
    try:
        i = 0
        for district, count in districts.items():
            for _ in range(count):
                ids.append(f"test_split_g{i}")
                i += 1
        _cleanup(conn, ids, [version])
        i = 0
        for district, count in districts.items():
            for _ in range(count):
                _seed_property(conn, ids[i], "other", district)
                i += 1

        result = build_dataset_split(conn, version, _FEATURE_VERSION)
        segment = next(s for s in result.segments if s.property_type_segment == "other")
        assert segment.status == "eligible"
        assert segment.n_val == 0
        assert "val split skipped" in segment.reason
    finally:
        _cleanup(conn, ids, [version])
