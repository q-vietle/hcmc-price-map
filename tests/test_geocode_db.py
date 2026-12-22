"""Integration tests for DB-native, versioned geocoding, against
hcmc_land_test -- same pattern as the other DB integration tests. Uses
a fake Nominatim client (no live network), same approach as
tests/test_geocode.py.
"""

from datetime import datetime, timezone

import pytest

try:
    import psycopg

    from src.db.connection import DbConfig, connect
    from src.db.pipeline import _persist_extracted, _persist_validated, extract_with_run_logging, ingest_raw_listing
    from src.geospatial.geocode_db import (
        fetch_properties_needing_geocode,
        geocode_one_property,
        geocode_properties,
        select_geocode_input,
    )
    from src.property_resolution.identity import run_resolution
    from src.schemas import RawListing

    _TEST_DB = DbConfig(dbname="hcmc_land_test")
    _conn = connect(_TEST_DB)
    _conn.close()
    _DB_AVAILABLE = True
except Exception:
    _DB_AVAILABLE = False

pytestmark = pytest.mark.skipif(not _DB_AVAILABLE, reason="hcmc_land_test database not reachable")


class _FakeClient:
    """Same shape as tests/test_geocode.py's _FakeClient -- canned
    results keyed by query prefix, no live network.
    """

    def __init__(self, responses: dict[str, dict]):
        self._responses = responses
        self.queries: list[str] = []

    def search(self, query: str):
        self.queries.append(query)
        for prefix, result in self._responses.items():
            if query.startswith(prefix):
                return result
        return None


@pytest.fixture
def conn():
    connection = connect(DbConfig(dbname="hcmc_land_test"))
    yield connection
    connection.close()


def _cleanup(conn, listing_ids: list[str]) -> None:
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT DISTINCT property_id FROM property_memberships WHERE listing_id = ANY(%s)", (listing_ids,)
        )
        property_ids = [r[0] for r in cur.fetchall()]
        cur.execute("DELETE FROM property_memberships WHERE listing_id = ANY(%s)", (listing_ids,))
        if property_ids:
            cur.execute("DELETE FROM property_geocodes WHERE property_id = ANY(%s)", (property_ids,))
            cur.execute("UPDATE properties SET merged_into = NULL WHERE merged_into = ANY(%s)", (property_ids,))
            cur.execute("DELETE FROM properties WHERE property_id = ANY(%s)", (property_ids,))
        cur.execute("DELETE FROM validation_errors WHERE listing_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM validated_listings WHERE listing_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM validation_runs WHERE listing_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM extracted_listings WHERE listing_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM extraction_runs WHERE source_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM listing_sightings WHERE listing_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM raw_listings WHERE listing_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM listing_observations WHERE listing_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM listings WHERE listing_id = ANY(%s)", (listing_ids,))
    conn.commit()


def _seed(
    conn, listing_id: str, title: str, description: str, price: str, area: str, ward: str, street: str,
    district_raw: str | None = None,
) -> None:
    raw = RawListing(
        listing_id=listing_id, source="mogi_vn", source_url=f"https://test.local/{listing_id}",
        retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        title_raw=title, description_raw=description, price_text_raw=price, area_text_raw=area,
        location_text_raw=f"{street}, {ward}",
    )
    ingest_raw_listing(conn, raw)
    extracted = extract_with_run_logging(conn, raw, use_llm=False)
    extracted = extracted.model_copy(update={"ward": ward, "street": street, "district_raw": district_raw})
    _persist_extracted(conn, raw, extracted)
    _persist_validated(conn, raw, extracted)


def test_select_geocode_input_picks_the_most_complete_member(conn):
    ids = ["test_geo_a1", "test_geo_a2"]
    _cleanup(conn, ids)
    try:
        # a2 has a street; a1 doesn't -- give them different enough text
        # that they resolve as two SEPARATE properties (own scope: this
        # test only exercises select_geocode_input() directly, not the
        # resolver), so we can control property_id membership by hand.
        _seed(conn, ids[0], "Ban dat mot minh a1", "Dat dep", "5 ty", "100m2", "Quận 7", "")
        _seed(conn, ids[1], "Ban dat mot minh a2", "Dat dep", "5 ty", "100m2", "Quận 7", "Duong Nguyen Van Linh")
        run_resolution(conn, resolution_version="test-geo-v1")

        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            prop_a1 = cur.fetchone()[0]
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[1],))
            prop_a2 = cur.fetchone()[0]

        geo_input = select_geocode_input(conn, prop_a2)
        assert geo_input.street == "Duong Nguyen Van Linh"
        assert geo_input.ward == "Quận 7"
    finally:
        _cleanup(conn, ids)


def test_geocode_one_property_persists_history_and_updates_current_projection(conn):
    ids = ["test_geo_b1"]
    _cleanup(conn, ids)
    try:
        _seed(conn, ids[0], "Ban dat rieng b1", "Dat dep", "5 ty", "100m2", "Phuong 1", "")
        run_resolution(conn, resolution_version="test-geo-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id = cur.fetchone()[0]

        client = _FakeClient({"Phuong 1": {"lat": "10.80", "lon": "106.65"}})
        result = geocode_one_property(conn, property_id, "test-geocode-v1", client=client)

        assert result.latitude == 10.80
        assert result.query_text.startswith("Phuong 1")

        with conn.cursor() as cur:
            cur.execute(
                "SELECT geocode_version, provider, query_text, latitude, longitude, geo_precision "
                "FROM property_geocodes WHERE property_id = %s",
                (property_id,),
            )
            row = cur.fetchone()
            cur.execute(
                "SELECT latitude, longitude, geo_precision, geocode_source FROM properties WHERE property_id = %s",
                (property_id,),
            )
            proj = cur.fetchone()

        assert row[0] == "test-geocode-v1"
        assert row[1] == "nominatim"
        assert row[3] == 10.80 and row[4] == 106.65
        assert proj == (10.80, 106.65, "WARD", "nominatim")
    finally:
        _cleanup(conn, ids)


def test_geocode_one_property_applies_crosswalk_normalization(conn):
    ids = ["test_geo_c1"]
    _cleanup(conn, ids)
    try:
        # A messy raw district variant -- normalize_district() should
        # fold it to "Quận 7" and that's what should appear in the
        # actual query sent, not the raw text.
        _seed(
            conn, ids[0], "Ban dat rieng c1", "Dat dep", "5 ty", "100m2", "", "",
            district_raw="Quận 7, TPHCM",
        )
        run_resolution(conn, resolution_version="test-geo-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id = cur.fetchone()[0]

        client = _FakeClient({"Quận 7": {"lat": "10.73", "lon": "106.72"}})
        geocode_one_property(conn, property_id, "test-geocode-v1", client=client)

        with conn.cursor() as cur:
            cur.execute(
                "SELECT query_text, crosswalk_version, evidence FROM property_geocodes WHERE property_id = %s",
                (property_id,),
            )
            query_text, crosswalk_version, evidence = cur.fetchone()

        assert query_text.startswith("Quận 7,")
        assert "TPHCM" not in query_text  # normalized, not the raw noisy text
        assert crosswalk_version is not None
        assert evidence["district_normalized"] == "Quận 7"
        assert evidence["district_raw"] == "Quận 7, TPHCM"  # raw fact preserved in evidence, never overwritten
    finally:
        _cleanup(conn, ids)


def test_fetch_properties_needing_geocode_is_incremental_by_default(conn):
    ids = ["test_geo_d1"]
    _cleanup(conn, ids)
    try:
        _seed(conn, ids[0], "Ban dat rieng d1", "Dat dep", "5 ty", "100m2", "Phuong 2", "")
        run_resolution(conn, resolution_version="test-geo-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id = cur.fetchone()[0]

        assert property_id in fetch_properties_needing_geocode(conn)

        client = _FakeClient({"Phuong 2": {"lat": "10.81", "lon": "106.66"}})
        geocode_one_property(conn, property_id, "test-geocode-v1", client=client)

        assert property_id not in fetch_properties_needing_geocode(conn)  # already has a result -- skipped by default
        assert property_id in fetch_properties_needing_geocode(conn, force=True)  # force re-includes it
    finally:
        _cleanup(conn, ids)


def test_unresolvable_property_gets_unknown_precision_and_null_coordinates(conn):
    ids = ["test_geo_e1"]
    _cleanup(conn, ids)
    try:
        _seed(conn, ids[0], "Ban dat rieng e1", "Dat dep", "5 ty", "100m2", "Phuong Khong Ton Tai", "")
        run_resolution(conn, resolution_version="test-geo-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id = cur.fetchone()[0]

        client = _FakeClient({})  # nothing ever resolves
        result = geocode_one_property(conn, property_id, "test-geocode-v1", client=client)
        assert result.latitude is None

        with conn.cursor() as cur:
            cur.execute(
                "SELECT latitude, longitude, geo_precision, geocode_source FROM properties WHERE property_id = %s",
                (property_id,),
            )
            proj = cur.fetchone()
        assert proj == (None, None, "UNKNOWN", None)  # never a fabricated geocode_source when nothing resolved
    finally:
        _cleanup(conn, ids)


def test_geocode_properties_batch_reports_precision_counts(conn):
    ids = ["test_geo_f1", "test_geo_f2"]
    _cleanup(conn, ids)
    try:
        _seed(conn, ids[0], "Ban dat rieng f1", "Dat dep", "5 ty", "100m2", "Phuong 3", "")
        _seed(conn, ids[1], "Ban dat rieng f2 khac han", "Dat khac", "6 ty", "90m2", "Phuong Khong Ton Tai 2", "")
        run_resolution(conn, resolution_version="test-geo-v1")

        client = _FakeClient({"Phuong 3": {"lat": "10.82", "lon": "106.67"}})
        result = geocode_properties(conn, "test-geocode-v1", client=client)

        assert result.n_attempted >= 2
        assert result.precision_counts.get("WARD", 0) >= 1
        assert result.precision_counts.get("UNKNOWN", 0) >= 1
    finally:
        _cleanup(conn, ids)
