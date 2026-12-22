"""Integration test for immutable observation history, against a
DEDICATED TEST DATABASE (hcmc_land_test), never the research database
(hcmc_land) -- per requirement to keep integration tests off the
research DB. Requires Docker Postgres running
(docker compose up -d) with migrations 001-003 applied to
hcmc_land_test; skipped automatically if that database isn't reachable,
so the rest of the suite stays network/DB-free.

Setup (one-time, see docs/OPERATIONS_RUNBOOK.md):
    docker exec hcmc_land_db psql -U hcmc_land -d postgres -c "CREATE DATABASE hcmc_land_test OWNER hcmc_land;"
    for f in src/db/migrations/*.sql; do docker exec -i hcmc_land_db psql -U hcmc_land -d hcmc_land_test < "$f"; done
"""

from datetime import datetime, timedelta, timezone

import pytest

try:
    import psycopg

    from src.db.connection import DbConfig, connect
    from src.db.observations import record_observation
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
        cur.execute("DELETE FROM listing_sightings WHERE listing_id = %s", (listing_id,))
        cur.execute("DELETE FROM extracted_listings WHERE listing_id = %s", (listing_id,))
        cur.execute("DELETE FROM listing_observations WHERE listing_id = %s", (listing_id,))
        cur.execute("DELETE FROM listings WHERE listing_id = %s", (listing_id,))
    conn.commit()


def _raw(listing_id: str, price_text: str) -> RawListing:
    return RawListing(
        listing_id=listing_id,
        source="test",
        source_url=f"https://test.local/{listing_id}",
        retrieved_at=datetime.now(timezone.utc),
        title_raw="Ban dat test",
        description_raw="Mo ta",
        price_text_raw=price_text,
        area_text_raw="100m2",
    )


def test_price_a_then_price_b_then_refetch_b_preserves_both_observations(conn):
    listing_id = "test_obs_scenario_001"
    _cleanup(conn, listing_id)
    try:
        t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        t2 = datetime(2026, 1, 8, tzinfo=timezone.utc)
        t3 = datetime(2026, 1, 15, tzinfo=timezone.utc)

        # Fetch 1: price A
        result_a = record_observation(conn, _raw(listing_id, "5 ty"), fetched_at=t1, was_cache_hit=False)
        assert result_a.is_new_observation is True

        # Fetch 2: price changed to B -- must be a NEW observation
        result_b1 = record_observation(conn, _raw(listing_id, "6 ty"), fetched_at=t2, was_cache_hit=False)
        assert result_b1.is_new_observation is True
        assert result_b1.observation_id != result_a.observation_id

        # Fetch 3: re-fetch, content identical to B -- must NOT create a
        # third observation, only a sighting.
        result_b2 = record_observation(conn, _raw(listing_id, "6 ty"), fetched_at=t3, was_cache_hit=False)
        assert result_b2.is_new_observation is False
        assert result_b2.observation_id == result_b1.observation_id

        with conn.cursor() as cur:
            cur.execute(
                "SELECT price_text_raw, fetched_at FROM listing_observations WHERE listing_id = %s ORDER BY fetched_at",
                (listing_id,),
            )
            observations = cur.fetchall()
            cur.execute("SELECT count(*) FROM listing_sightings WHERE listing_id = %s", (listing_id,))
            n_sightings = cur.fetchone()[0]

        # Exactly 2 independent observations (A and B), not 3 -- price B
        # was never double-counted despite being fetched twice.
        assert len(observations) == 2
        assert observations[0][0] == "5 ty"
        assert observations[0][1] == t1
        assert observations[1][0] == "6 ty"
        assert observations[1][1] == t2  # NOT t3 -- the refetch never touched fetched_at

        # 3 independent network checks were made, all recorded as sightings.
        assert n_sightings == 3
    finally:
        _cleanup(conn, listing_id)


def test_cache_hit_never_becomes_a_fresh_fetch_timestamp(conn):
    listing_id = "test_obs_cache_001"
    _cleanup(conn, listing_id)
    try:
        t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        t_cache_read = datetime(2026, 1, 2, tzinfo=timezone.utc)  # much later, but same content

        record_observation(conn, _raw(listing_id, "5 ty"), fetched_at=t1, was_cache_hit=False)
        result = record_observation(conn, _raw(listing_id, "5 ty"), fetched_at=t_cache_read, was_cache_hit=True)

        assert result.is_new_observation is False
        with conn.cursor() as cur:
            cur.execute(
                "SELECT fetched_at FROM listing_observations WHERE observation_id = %s", (result.observation_id,)
            )
            fetched_at = cur.fetchone()[0]
        # The observation's fetched_at stays t1 (the real original fetch),
        # never overwritten by the later cache-read time.
        assert fetched_at == t1
    finally:
        _cleanup(conn, listing_id)


def test_identical_refetch_does_not_duplicate_price_event_on_retry(conn):
    # "Retry" scenario: the same content gets recorded 5 times in a row
    # (simulating a retried ingest job) -- must still be exactly 1
    # observation, not 5.
    listing_id = "test_obs_retry_001"
    _cleanup(conn, listing_id)
    try:
        base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
        for i in range(5):
            record_observation(
                conn, _raw(listing_id, "5 ty"), fetched_at=base_time + timedelta(minutes=i), was_cache_hit=(i > 0)
            )
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM listing_observations WHERE listing_id = %s", (listing_id,))
            n_observations = cur.fetchone()[0]
            cur.execute("SELECT count(*) FROM listing_sightings WHERE listing_id = %s", (listing_id,))
            n_sightings = cur.fetchone()[0]
        assert n_observations == 1
        assert n_sightings == 5
    finally:
        _cleanup(conn, listing_id)
