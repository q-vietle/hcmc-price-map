"""Integration tests for DB -> Parquet snapshot export, against
a DEDICATED TEST DATABASE (hcmc_land_test), never the research database --
same pattern as tests/test_db_observations.py. Skipped automatically if
hcmc_land_test isn't reachable.
Requires migrations 001-011 applied to hcmc_land_test.
"""

from datetime import datetime, timezone

import pytest

try:
    import psycopg

    from src.db.connection import DbConfig, connect
    from src.db.export import EXPORT_COLUMNS, export_validated_snapshot
    from src.db.pipeline import _persist_extracted, _persist_validated, extract_with_run_logging, ingest_raw_listing
    from src.parquet_io import read_records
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


def _cleanup(conn, listing_id: str) -> None:
    with conn.cursor() as cur:
        cur.execute("DELETE FROM validation_errors WHERE listing_id = %s", (listing_id,))
        cur.execute("DELETE FROM validated_listings WHERE listing_id = %s", (listing_id,))
        cur.execute("DELETE FROM validation_runs WHERE listing_id = %s", (listing_id,))
        cur.execute("DELETE FROM extracted_listings WHERE listing_id = %s", (listing_id,))
        cur.execute("DELETE FROM raw_listings WHERE listing_id = %s", (listing_id,))
        cur.execute("DELETE FROM listing_sightings WHERE listing_id = %s", (listing_id,))
        cur.execute("DELETE FROM extraction_runs WHERE source_id = %s", (listing_id,))
        cur.execute("DELETE FROM listing_observations WHERE listing_id = %s", (listing_id,))
        cur.execute("DELETE FROM listings WHERE listing_id = %s", (listing_id,))
    conn.commit()


def _seed_listing(conn, listing_id: str, source: str) -> None:
    raw = RawListing(
        listing_id=listing_id, source=source, source_url=f"https://test.local/{listing_id}",
        retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        title_raw="Ban dat gia re", description_raw="Mo ta",
        price_text_raw="5 ty", area_text_raw="100m2",
    )
    ingest_raw_listing(conn, raw)
    extracted = extract_with_run_logging(conn, raw, use_llm=False)
    _persist_extracted(conn, raw, extracted)
    _persist_validated(conn, raw, extracted)


def test_export_excludes_non_real_cohort_and_writes_manifest(conn, tmp_path):
    real_id, demo_id = "test_export_real_001", "test_export_demo_001"
    _cleanup(conn, real_id)
    _cleanup(conn, demo_id)
    try:
        _seed_listing(conn, real_id, source="mogi_vn")
        _seed_listing(conn, demo_id, source="demo")

        manifest = export_validated_snapshot(tmp_path, conn=conn, snapshot_id="test_snap_001")

        rows = read_records(manifest["parquet_path"])
        listing_ids = {r["listing_id"] for r in rows}
        assert real_id in listing_ids
        assert demo_id not in listing_ids  # cohort filter applied by construction

        assert manifest["snapshot_id"] == "test_snap_001"
        assert manifest["cohort_filter"] == "cohort = 'real'"
        assert manifest["row_count"] == len(rows)
        assert set(EXPORT_COLUMNS).issubset(rows[0].keys())
    finally:
        _cleanup(conn, real_id)
        _cleanup(conn, demo_id)


def test_export_manifest_reports_eligibility_counts(conn, tmp_path):
    listing_id = "test_export_eligible_001"
    _cleanup(conn, listing_id)
    try:
        _seed_listing(conn, listing_id, source="mogi_vn")
        manifest = export_validated_snapshot(tmp_path, conn=conn, snapshot_id="test_snap_002")

        assert manifest["eligible_for_training_count"] >= 1
        assert manifest["eligible_for_prediction_count"] >= 1
    finally:
        _cleanup(conn, listing_id)
