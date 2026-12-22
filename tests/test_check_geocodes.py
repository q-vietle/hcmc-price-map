"""The PostGIS check of positions, and the migration script. Needs hcmc_land_test."""

import json

import pytest

try:
    from src.db.connection import DbConfig, connect

    connect(DbConfig(dbname="hcmc_land_test")).close()
    _DB_AVAILABLE = True
except Exception:
    _DB_AVAILABLE = False

from src.db.migrate import migrate
from src.geospatial.check_geocodes import POLYGONS, check, misplaced_properties

needs_db = pytest.mark.skipif(not _DB_AVAILABLE, reason="hcmc_land_test database not reachable")


@pytest.fixture
def conn():
    connection = connect(DbConfig(dbname="hcmc_land_test"))
    yield connection
    connection.rollback()  # nothing in this file is committed
    connection.close()


def _place(conn, name, district, lat, lon, precision="WARD"):
    conn.execute("INSERT INTO properties (property_id, property_type, listing_ids, n_sources, latitude, longitude, geo_precision) "
                 "VALUES (%s, 'land', '{}', 1, %s, %s, %s)", (name, lat, lon, precision))
    conn.execute("INSERT INTO feature_snapshots (property_id, t0, feature_set_version, values, missing_reasons, source_versions) "
                 "VALUES (%s, now(), 'test', %s, '{}', '{}')", (name, json.dumps({"PHY01": "land", "LOC01": district})))


@needs_db
def test_a_position_in_another_district_is_found(conn):
    _place(conn, "geo_ok", "Quận 1", 10.7757, 106.7004)          # city hall
    _place(conn, "geo_wrong", "Quận 4", 10.8018, 106.6525)       # a point in Tan Binh
    _place(conn, "geo_merged", "Thành phố Thủ Đức", 10.7870, 106.7490)  # former District 2
    assert {p for p in misplaced_properties(conn) if p.startswith("geo_")} == {"geo_wrong"}
    row = conn.execute("SELECT actual_district, metres_outside FROM checked WHERE property_id = 'geo_wrong'").fetchone()
    assert row[0] == "Quận Tân Bình" and 5000 < row[1] < 9000


@needs_db
def test_nearest_station_is_the_closest_one(conn):
    _place(conn, "geo_station", "Quận 1", 10.7724, 106.6980, "STREET")
    tables = check(conn)
    assert conn.execute("SELECT nearest_station, metres_to_station FROM checked WHERE property_id = 'geo_station'").fetchone() \
        == ("Ben Thanh", pytest.approx(0, abs=1))
    assert tables["metro_distance.csv"][0] == ("property_type", "street_level_positions", "within_1_km", "median_km")


@needs_db
def test_migrations_are_applied_once(conn):
    assert migrate(conn) == []


def test_polygons_cover_the_22_districts():
    districts = {f["properties"]["district"] for f in json.loads(POLYGONS.read_text(encoding="utf-8"))["features"]}
    assert len(districts) == 22 and "Thành phố Thủ Đức" in districts
