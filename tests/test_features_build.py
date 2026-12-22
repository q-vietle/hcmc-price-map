"""Integration tests for as-of feature snapshot builder, against
hcmc_land_test -- same pattern as the other DB integration tests.
"""

from datetime import datetime, timedelta, timezone

import pytest

try:
    import psycopg

    from src.db.connection import DbConfig, connect
    from src.db.pipeline import _persist_extracted, _persist_validated, extract_with_run_logging, ingest_raw_listing
    from src.features.build import build_feature_snapshot
    from src.features.registry import FEATURE_IDS
    from src.property_resolution.identity import run_resolution
    from src.schemas import RawListing

    _TEST_DB = DbConfig(dbname="hcmc_land_test")
    _conn = connect(_TEST_DB)
    _conn.close()
    _DB_AVAILABLE = True
except Exception:
    _DB_AVAILABLE = False

pytestmark = pytest.mark.skipif(not _DB_AVAILABLE, reason="hcmc_land_test database not reachable")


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
            cur.execute("DELETE FROM feature_snapshots WHERE property_id = ANY(%s)", (property_ids,))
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
    # retrieved_at here is intentionally always "now" -- these tests control
    # AS-OF timing via _set_validated_at()/_set_membership_added_at() below,
    # not via the raw ingest timestamp.
    raw = RawListing(
        listing_id=listing_id, source="mogi_vn", source_url=f"https://test.local/{listing_id}",
        retrieved_at=datetime.now(timezone.utc), title_raw=title, description_raw=description,
        price_text_raw=price, area_text_raw=area, location_text_raw=f"{street}, {ward}",
    )
    ingest_raw_listing(conn, raw)
    extracted = extract_with_run_logging(conn, raw, use_llm=False)
    extracted = extracted.model_copy(update={"ward": ward, "street": street, "district_raw": district_raw})
    _persist_extracted(conn, raw, extracted)
    _persist_validated(conn, raw, extracted)


def _set_validated_at(conn, listing_id: str, when: datetime) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE validation_runs SET validated_at = %s WHERE listing_id = %s "
            "AND validation_run_id = (SELECT max(validation_run_id) FROM validation_runs WHERE listing_id = %s)",
            (when, listing_id, listing_id),
        )
    conn.commit()


def _set_membership_added_at(conn, property_id: str, when: datetime) -> None:
    with conn.cursor() as cur:
        cur.execute("UPDATE property_memberships SET added_at = %s WHERE property_id = %s", (when, property_id))
    conn.commit()


def test_snapshot_uses_only_evidence_valid_before_t0(conn):
    ids = ["test_feat_a1"]
    _cleanup(conn, ids)
    try:
        t_old = datetime(2020, 1, 1, tzinfo=timezone.utc)
        _seed(conn, ids[0], "Ban dat rieng feat a1", "Dat dep", "5 ty", "100m2", "Phuong 1", "")
        run_resolution(conn, resolution_version="test-feat-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id = cur.fetchone()[0]
        _set_validated_at(conn, ids[0], t_old)
        _set_membership_added_at(conn, property_id, t_old)

        t0_early = t_old + timedelta(days=60)
        snapshot_id_early = build_feature_snapshot(conn, property_id, t0_early)
        with conn.cursor() as cur:
            cur.execute("SELECT values FROM feature_snapshots WHERE snapshot_id = %s", (snapshot_id_early,))
            (values_early,) = cur.fetchone()
        assert values_early["PHY02"] == pytest.approx(4.605, abs=0.01)  # log(100)

        # A later re-validation with a DIFFERENT area, timestamped AFTER t0_early.
        t_new = t_old + timedelta(days=120)
        _seed(conn, ids[0], "Ban dat rieng feat a1 v2", "Dat dep hon", "5.5 ty", "200m2", "Phuong 1", "")
        _set_validated_at(conn, ids[0], t_new)

        # Same t0_early as before -- must STILL reflect the OLD area, not the new one.
        snapshot_id_early_2 = build_feature_snapshot(conn, property_id, t0_early)
        with conn.cursor() as cur:
            cur.execute("SELECT values FROM feature_snapshots WHERE snapshot_id = %s", (snapshot_id_early_2,))
            (values_early_2,) = cur.fetchone()
        assert values_early_2["PHY02"] == pytest.approx(4.605, abs=0.01)  # still log(100), NOT log(200)

        # A t0 AFTER the new validation must reflect the NEW area.
        t0_late = t_new + timedelta(days=1)
        snapshot_id_late = build_feature_snapshot(conn, property_id, t0_late)
        with conn.cursor() as cur:
            cur.execute("SELECT values FROM feature_snapshots WHERE snapshot_id = %s", (snapshot_id_late,))
            (values_late,) = cur.fetchone()
        assert values_late["PHY02"] == pytest.approx(5.298, abs=0.01)  # log(200)
    finally:
        _cleanup(conn, ids)


def test_recompute_never_alters_an_already_persisted_snapshot_row(conn):
    ids = ["test_feat_b1"]
    _cleanup(conn, ids)
    try:
        t_old = datetime(2021, 1, 1, tzinfo=timezone.utc)
        _seed(conn, ids[0], "Ban dat rieng feat b1", "Dat dep", "5 ty", "80m2", "Phuong 2", "")
        run_resolution(conn, resolution_version="test-feat-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id = cur.fetchone()[0]
        _set_validated_at(conn, ids[0], t_old)
        _set_membership_added_at(conn, property_id, t_old)

        t0 = t_old + timedelta(days=30)
        snapshot_id_1 = build_feature_snapshot(conn, property_id, t0)
        with conn.cursor() as cur:
            cur.execute("SELECT values, missing_reasons FROM feature_snapshots WHERE snapshot_id = %s", (snapshot_id_1,))
            original = cur.fetchone()

        # New, later evidence arrives -- must not touch the row already persisted above.
        t_new = t0 + timedelta(days=10)
        _seed(conn, ids[0], "Ban dat rieng feat b1 doi gia", "Dat dep", "6 ty", "999m2", "Phuong 2", "")
        _set_validated_at(conn, ids[0], t_new)
        build_feature_snapshot(conn, property_id, t0)  # recompute for the SAME t0

        with conn.cursor() as cur:
            cur.execute("SELECT values, missing_reasons FROM feature_snapshots WHERE snapshot_id = %s", (snapshot_id_1,))
            after = cur.fetchone()
        assert after == original  # the ORIGINAL row is byte-for-byte unchanged
    finally:
        _cleanup(conn, ids)


def test_property_without_price_still_gets_a_full_feature_snapshot(conn):
    # run_resolution() itself gates on is_valid (which requires a
    # price -- validate.py's "missing_price" flag), so a priceless
    # listing never becomes a property member via the NORMAL resolution
    # path today (that gate is own policy choice, out of this
    # test's scope). This test targets build_feature_snapshot() in
    # isolation: given a property that DOES have a resolved identity,
    # its feature computation must not require or depend on price at
    # all -- so a membership is created directly here rather than via
    # run_resolution(), to test that claim without being blocked by a
    # different module's unrelated gate.
    ids = ["test_feat_c1"]
    _cleanup(conn, ids)
    try:
        t0 = datetime(2022, 1, 1, tzinfo=timezone.utc)
        # Empty price text -> is_valid=False (missing_price flag), but
        # eligible_for_prediction=True (property_type + area present).
        _seed(conn, ids[0], "Ban dat rieng feat c1 chua co gia", "Dat dep", "", "150m2", "Phuong 3", "")
        _set_validated_at(conn, ids[0], t0 - timedelta(days=1))

        with conn.cursor() as cur:
            cur.execute("SELECT is_valid FROM validated_listings WHERE listing_id = %s", (ids[0],))
            (is_valid,) = cur.fetchone()
        assert is_valid is False  # confirms this really is testing the no-price path

        property_id = "test_feat_c1_property"
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO properties (property_id, property_type, listing_ids, n_sources, resolution_version) "
                "VALUES (%s, 'land', %s, 1, 'test-feat-v1')",
                (property_id, ids),
            )
            cur.execute(
                "INSERT INTO property_memberships (property_id, listing_id, resolution_version, match_confidence, added_at) "
                "VALUES (%s, %s, 'test-feat-v1', 'singleton', %s)",
                (property_id, ids[0], t0 - timedelta(days=1)),
            )
        conn.commit()

        snapshot_id = build_feature_snapshot(conn, property_id, t0)
        with conn.cursor() as cur:
            cur.execute("SELECT values, missing_reasons FROM feature_snapshots WHERE snapshot_id = %s", (snapshot_id,))
            values, missing = cur.fetchone()

        assert values["PHY01"] == "land"
        assert values["PHY02"] == pytest.approx(5.0106, abs=0.01)  # log(150)
        assert "PHY01" not in missing
    finally:
        _cleanup(conn, ids)


def test_every_feature_has_a_value_or_a_missing_reason_never_neither(conn):
    ids = ["test_feat_d1"]
    _cleanup(conn, ids)
    try:
        t0 = datetime(2022, 6, 1, tzinfo=timezone.utc)
        _seed(conn, ids[0], "Ban dat rieng feat d1", "Dat dep", "5 ty", "100m2", "Phuong 4", "")
        run_resolution(conn, resolution_version="test-feat-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id = cur.fetchone()[0]
        _set_validated_at(conn, ids[0], t0 - timedelta(days=1))
        _set_membership_added_at(conn, property_id, t0 - timedelta(days=1))

        snapshot_id = build_feature_snapshot(conn, property_id, t0)
        with conn.cursor() as cur:
            cur.execute("SELECT values, missing_reasons FROM feature_snapshots WHERE snapshot_id = %s", (snapshot_id,))
            values, missing = cur.fetchone()

        assert set(values) | set(missing) == set(FEATURE_IDS)
        assert not (set(values) & set(missing))
        # No geocode was ever computed for this property -- location features must be explicitly missing.
        assert missing["LOC02_LAT"] == "no_geocode_as_of_t0"
        assert missing["ACC03"] == "no_geocode_as_of_t0"
    finally:
        _cleanup(conn, ids)


def test_no_member_evidence_before_t0_still_produces_a_snapshot(conn):
    ids = ["test_feat_e1"]
    _cleanup(conn, ids)
    try:
        t_membership = datetime(2023, 1, 1, tzinfo=timezone.utc)
        _seed(conn, ids[0], "Ban dat rieng feat e1", "Dat dep", "5 ty", "100m2", "Phuong 5", "")
        run_resolution(conn, resolution_version="test-feat-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id = cur.fetchone()[0]
        _set_validated_at(conn, ids[0], t_membership)
        _set_membership_added_at(conn, property_id, t_membership)

        t0_before_membership = t_membership - timedelta(days=365)
        snapshot_id = build_feature_snapshot(conn, property_id, t0_before_membership)
        with conn.cursor() as cur:
            cur.execute("SELECT values, missing_reasons FROM feature_snapshots WHERE snapshot_id = %s", (snapshot_id,))
            values, missing = cur.fetchone()

        assert values == {}
        assert all(reason == "no_valid_member_evidence_as_of_t0" for reason in missing.values())
        assert set(missing) == set(FEATURE_IDS)
    finally:
        _cleanup(conn, ids)


def test_amenity_features_use_poi_data_when_poi_version_given(conn):
    ids = ["test_feat_g1"]
    _cleanup(conn, ids)
    try:
        t0 = datetime(2023, 7, 1, tzinfo=timezone.utc)
        _seed(conn, ids[0], "Ban dat rieng feat g1", "Dat dep", "5 ty", "100m2", "Phuong 8", "")
        run_resolution(conn, resolution_version="test-feat-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id = cur.fetchone()[0]
        _set_validated_at(conn, ids[0], t0 - timedelta(days=10))
        _set_membership_added_at(conn, property_id, t0 - timedelta(days=10))

        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO property_geocodes (property_id, geocode_version, provider, query_text, "
                "latitude, longitude, geo_precision, computed_at) VALUES (%s, 'test-geo', 'nominatim', 'q', "
                "10.75, 106.70, 'WARD', %s)",
                (property_id, t0 - timedelta(days=5)),
            )
            cur.execute(
                "INSERT INTO external_pois (poi_version, category, osm_id, name, latitude, longitude, fetched_at) "
                "VALUES ('test-poi-v1', 'school', 1, 'Test School', 10.751, 106.701, %s)",
                (t0 - timedelta(days=3),),
            )
        conn.commit()

        snapshot_id = build_feature_snapshot(conn, property_id, t0, poi_version="test-poi-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT values, missing_reasons FROM feature_snapshots WHERE snapshot_id = %s", (snapshot_id,))
            values, missing = cur.fetchone()

        assert "AMN01" in values  # school -- fetched POI present
        assert values["AMN01"] > 0
        assert missing["AMN02"] == "no_poi_data_fetched_for_this_version"  # no hospital POI seeded
    finally:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM external_pois WHERE poi_version = 'test-poi-v1'")
        conn.commit()
        _cleanup(conn, ids)


def test_amenity_features_missing_when_no_poi_version_given(conn):
    ids = ["test_feat_h1"]
    _cleanup(conn, ids)
    try:
        t0 = datetime(2023, 8, 1, tzinfo=timezone.utc)
        _seed(conn, ids[0], "Ban dat rieng feat h1", "Dat dep", "5 ty", "100m2", "Phuong 9", "")
        run_resolution(conn, resolution_version="test-feat-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id = cur.fetchone()[0]
        _set_validated_at(conn, ids[0], t0 - timedelta(days=10))
        _set_membership_added_at(conn, property_id, t0 - timedelta(days=10))

        snapshot_id = build_feature_snapshot(conn, property_id, t0)  # no poi_version passed
        with conn.cursor() as cur:
            cur.execute("SELECT missing_reasons FROM feature_snapshots WHERE snapshot_id = %s", (snapshot_id,))
            (missing,) = cur.fetchone()
        for feature_id in ("AMN01", "AMN02", "AMN03", "AMN04"):
            assert feature_id in missing
    finally:
        _cleanup(conn, ids)


def test_geocode_as_of_t0_uses_the_latest_geocode_available_by_then(conn):
    ids = ["test_feat_f1"]
    _cleanup(conn, ids)
    try:
        t0 = datetime(2023, 6, 1, tzinfo=timezone.utc)
        _seed(conn, ids[0], "Ban dat rieng feat f1", "Dat dep", "5 ty", "100m2", "Phuong 6", "")
        run_resolution(conn, resolution_version="test-feat-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id = cur.fetchone()[0]
        _set_validated_at(conn, ids[0], t0 - timedelta(days=10))
        _set_membership_added_at(conn, property_id, t0 - timedelta(days=10))

        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO property_geocodes (property_id, geocode_version, provider, query_text, "
                "latitude, longitude, geo_precision, computed_at) VALUES (%s, 'test-geo', 'nominatim', 'q', "
                "10.75, 106.70, 'WARD', %s)",
                (property_id, t0 - timedelta(days=5)),
            )
        conn.commit()

        snapshot_id = build_feature_snapshot(conn, property_id, t0)
        with conn.cursor() as cur:
            cur.execute("SELECT values FROM feature_snapshots WHERE snapshot_id = %s", (snapshot_id,))
            (values,) = cur.fetchone()

        assert values["LOC02_LAT"] == 10.75
        assert values["LOC02_PRECISION"] == "WARD"
        assert "ACC03" in values
    finally:
        _cleanup(conn, ids)
