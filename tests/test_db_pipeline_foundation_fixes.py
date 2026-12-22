"""Integration tests for the Đợt 1 "sửa nền tảng" fixes
against a DEDICATED TEST DATABASE (hcmc_land_test), never the research
database -- same pattern as tests/test_db_observations.py. Skipped
automatically if hcmc_land_test isn't reachable.

Requires migrations 001-010 applied to hcmc_land_test (see
docs/OPERATIONS_RUNBOOK.md).
"""

from datetime import datetime, timezone

import pytest

try:
    import psycopg

    from src.db.connection import DbConfig, connect
    from src.db.pipeline import (
        _current_observation_id,
        _persist_extracted,
        _persist_validated,
        extract_with_run_logging,
        ingest_raw_listing,
    )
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


def _raw(listing_id: str, price_text: str, retrieved_at: datetime) -> RawListing:
    return RawListing(
        listing_id=listing_id,
        source="test",
        source_url=f"https://test.local/{listing_id}",
        retrieved_at=retrieved_at,
        title_raw="Ban dat test",
        description_raw="Mo ta",
        price_text_raw=price_text,
        area_text_raw="100m2",
    )


def test_a_to_b_to_a_reversion_links_extraction_to_correct_observation(conn):
    """Reproduces the exact bug in
    docs/PROJECT_COMPLETION_TASKS.md#13.2 -- after A -> B -> A, extraction
    run against the reverted-to-A content must be linked to A's
    observation_id, not B's (B has the later fetched_at, which the old
    _latest_observation_id() incorrectly treated as "current").
    """
    listing_id = "test_pipeline_aba_001"
    _cleanup(conn, listing_id)
    try:
        t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        t2 = datetime(2026, 1, 8, tzinfo=timezone.utc)
        t3 = datetime(2026, 1, 15, tzinfo=timezone.utc)

        raw_a = _raw(listing_id, "5 ty", t1)
        raw_b = _raw(listing_id, "6 ty", t2)
        raw_a_again = _raw(listing_id, "5 ty", t3)

        assert ingest_raw_listing(conn, raw_a) is True
        extracted_a = extract_with_run_logging(conn, raw_a, use_llm=False)
        _persist_extracted(conn, raw_a, extracted_a)
        with conn.cursor() as cur:
            cur.execute("SELECT observation_id FROM extracted_listings WHERE listing_id = %s", (listing_id,))
            obs_id_a = cur.fetchone()[0]

        assert ingest_raw_listing(conn, raw_b) is True
        extracted_b = extract_with_run_logging(conn, raw_b, use_llm=False)
        _persist_extracted(conn, raw_b, extracted_b)
        with conn.cursor() as cur:
            cur.execute("SELECT observation_id FROM extracted_listings WHERE listing_id = %s", (listing_id,))
            obs_id_b = cur.fetchone()[0]
        assert obs_id_b != obs_id_a

        # Revert back to A's exact content.
        assert ingest_raw_listing(conn, raw_a_again) is True
        extracted_a_again = extract_with_run_logging(conn, raw_a_again, use_llm=False)
        _persist_extracted(conn, raw_a_again, extracted_a_again)

        with conn.cursor() as cur:
            cur.execute("SELECT observation_id FROM extracted_listings WHERE listing_id = %s", (listing_id,))
            obs_id_final = cur.fetchone()[0]
            cur.execute("SELECT current_observation_id FROM raw_listings WHERE listing_id = %s", (listing_id,))
            current_obs_id = cur.fetchone()[0]
            cur.execute("SELECT count(*) FROM listing_observations WHERE listing_id = %s", (listing_id,))
            n_observations = cur.fetchone()[0]

        # The reverted extraction must point back at A's ORIGINAL
        # observation_id, not B's (the bug this fix closes), and no
        # spurious third observation was minted for the reversion.
        assert obs_id_final == obs_id_a
        assert current_obs_id == obs_id_a
        assert n_observations == 2
        assert _current_observation_id(conn, listing_id) == obs_id_a
    finally:
        _cleanup(conn, listing_id)


def test_revalidation_refreshes_property_type_and_retrieved_at_not_just_price(conn):
    """validated_listings'/raw_listings' ON CONFLICT UPDATE SET
    clauses previously omitted several fields (property_type,
    transaction_type, street, ward, district_raw, frontage_m,
    road_width_m, legal_status, retrieved_at, extraction_source) -- a
    listing whose type or address changed on revalidation kept showing
    its FIRST-ever value forever in the current projection.
    """
    listing_id = "test_pipeline_refresh_001"
    _cleanup(conn, listing_id)
    try:
        t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        t2 = datetime(2026, 1, 8, tzinfo=timezone.utc)

        raw_land = RawListing(
            listing_id=listing_id, source="test", source_url=f"https://test.local/{listing_id}",
            retrieved_at=t1, title_raw="Ban dat gia re", description_raw="Mo ta",
            price_text_raw="5 ty", area_text_raw="100m2",
        )
        assert ingest_raw_listing(conn, raw_land) is True
        extracted = extract_with_run_logging(conn, raw_land, use_llm=False)
        _persist_extracted(conn, raw_land, extracted)
        _persist_validated(conn, raw_land, extracted)

        with conn.cursor() as cur:
            cur.execute(
                "SELECT property_type, retrieved_at FROM validated_listings WHERE listing_id = %s", (listing_id,)
            )
            property_type, retrieved_at = cur.fetchone()
        assert property_type == "land"
        assert retrieved_at == t1

        # Content genuinely changes: same listing_id, now an apartment.
        raw_apartment = RawListing(
            listing_id=listing_id, source="test", source_url=f"https://test.local/{listing_id}",
            retrieved_at=t2, title_raw="Ban can ho gia re", description_raw="Mo ta moi",
            price_text_raw="6 ty", area_text_raw="80m2",
        )
        assert ingest_raw_listing(conn, raw_apartment) is True
        extracted2 = extract_with_run_logging(conn, raw_apartment, use_llm=False)
        _persist_extracted(conn, raw_apartment, extracted2)
        _persist_validated(conn, raw_apartment, extracted2)

        with conn.cursor() as cur:
            cur.execute(
                "SELECT property_type, retrieved_at FROM validated_listings WHERE listing_id = %s", (listing_id,)
            )
            property_type2, retrieved_at2 = cur.fetchone()
            cur.execute("SELECT retrieved_at FROM raw_listings WHERE listing_id = %s", (listing_id,))
            raw_retrieved_at2 = cur.fetchone()[0]

        assert property_type2 == "apartment"
        assert retrieved_at2 == t2
        assert raw_retrieved_at2 == t2
    finally:
        _cleanup(conn, listing_id)


def test_new_content_resets_exhausted_retry_budget(conn):
    """A listing that used up its retry budget failing against
    OLD content must not have a genuinely NEW content version silently
    skipped as "max attempts reached" -- ingest_raw_listing() must reset
    extraction_attempt_count to 0 whenever the content actually changes.
    """
    listing_id = "test_pipeline_retry_reset_001"
    _cleanup(conn, listing_id)
    try:
        t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        t2 = datetime(2026, 1, 8, tzinfo=timezone.utc)

        assert ingest_raw_listing(conn, _raw(listing_id, "5 ty", t1)) is True
        # Simulate 3 exhausted failed attempts against this content
        # (what run_extraction_for_pending's failure path would have
        # produced over 3 runs).
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE raw_listings SET extraction_attempt_count = 3, ingestion_status = 'extraction_failed' "
                "WHERE listing_id = %s",
                (listing_id,),
            )
        conn.commit()

        # A genuinely new content version arrives.
        assert ingest_raw_listing(conn, _raw(listing_id, "6 ty", t2)) is True

        with conn.cursor() as cur:
            cur.execute(
                "SELECT extraction_attempt_count, ingestion_status FROM raw_listings WHERE listing_id = %s",
                (listing_id,),
            )
            attempt_count, ingestion_status = cur.fetchone()

        assert attempt_count == 0
        assert ingestion_status == "ingested"
    finally:
        _cleanup(conn, listing_id)
