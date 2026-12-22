"""Integration tests for periodic collection runs, their log and
missed-run detection, against hcmc_land_test -- same pattern as the
other DB integration tests.
"""

from datetime import datetime, timedelta, timezone

import pytest

try:
    import psycopg

    from src.db.connection import DbConfig, connect

    _TEST_DB = DbConfig(dbname="hcmc_land_test")
    _conn = connect(_TEST_DB)
    _conn.close()
    _DB_AVAILABLE = True
except Exception:
    _DB_AVAILABLE = False

pytestmark = pytest.mark.skipif(not _DB_AVAILABLE, reason="hcmc_land_test database not reachable")


@pytest.fixture
def conn():
    from src.db.connection import DbConfig, connect

    connection = connect(DbConfig(dbname="hcmc_land_test"))
    yield connection
    connection.close()


def _cleanup(conn, job_name: str) -> None:
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM collection_runs WHERE job_name = %s", (job_name,))
    conn.commit()


def test_persist_run_writes_a_queryable_row_including_a_failed_run(conn):
    from src.collection.periodic_run import _persist_run

    job_name = "test_job_persist"
    _cleanup(conn, job_name)
    try:
        started = datetime(2026, 1, 1, tzinfo=timezone.utc)
        finished = started + timedelta(minutes=5)
        _persist_run(
            conn, "test_run_1", job_name, ["mogi_vn"], started, finished, "success",
            42, {"cache_hits": 1, "network_fetches": 41}, {"steps": {}}, None,
        )
        _persist_run(
            conn, "test_run_2", job_name, ["muaban_net"], started, finished, "failed",
            None, {"other_errors": 3}, None, "boom",
        )

        with conn.cursor() as cur:
            cur.execute(
                "SELECT run_id, status, records_collected, error FROM collection_runs "
                "WHERE job_name = %s ORDER BY run_id",
                (job_name,),
            )
            rows = cur.fetchall()
        assert rows == [
            ("test_run_1", "success", 42, None),
            ("test_run_2", "failed", None, "boom"),
        ]
    finally:
        _cleanup(conn, job_name)


def test_persist_run_upserts_the_same_run_id_from_running_to_success(conn):
    # run_collection_cycle() writes a 'running' row first, then updates
    # it in place -- a crash between those two writes must still leave
    # the 'running' row visible (not silently vanish), never a duplicate.
    from src.collection.periodic_run import _persist_run

    job_name = "test_job_upsert"
    _cleanup(conn, job_name)
    try:
        started = datetime(2026, 1, 1, tzinfo=timezone.utc)
        _persist_run(conn, "test_run_upsert", job_name, ["mogi_vn"], started, None, "running", None, None, None, None)
        with conn.cursor() as cur:
            cur.execute("SELECT status, finished_at FROM collection_runs WHERE run_id = %s", ("test_run_upsert",))
            status, finished_at = cur.fetchone()
        assert status == "running"
        assert finished_at is None

        finished = started + timedelta(minutes=2)
        _persist_run(conn, "test_run_upsert", job_name, ["mogi_vn"], started, finished, "success", 5, {}, {}, None)
        with conn.cursor() as cur:
            cur.execute("SELECT count(*), status FROM collection_runs WHERE run_id = %s GROUP BY status", ("test_run_upsert",))
            (count, status) = cur.fetchone()
        assert count == 1  # same run_id, updated in place, not duplicated
        assert status == "success"
    finally:
        _cleanup(conn, job_name)


def test_detect_missed_runs_reports_no_history_as_overdue(conn):
    from src.collection.periodic_run import detect_missed_runs

    job_name = "test_job_never_run"
    _cleanup(conn, job_name)
    try:
        report = detect_missed_runs(conn, job_name, expected_interval_days=7)
        assert report.is_overdue is True
        assert report.last_run_id is None
        assert report.n_runs_total == 0
    finally:
        _cleanup(conn, job_name)


def test_detect_missed_runs_distinguishes_recent_from_overdue(conn):
    from src.collection.periodic_run import _persist_run, detect_missed_runs

    job_name = "test_job_recency"
    _cleanup(conn, job_name)
    try:
        recent = datetime.now(timezone.utc) - timedelta(days=1)
        _persist_run(conn, "test_recent_run", job_name, ["mogi_vn"], recent, recent, "success", 1, {}, {}, None)

        report = detect_missed_runs(conn, job_name, expected_interval_days=7, tolerance_days=1)
        assert report.is_overdue is False
        assert report.last_run_id == "test_recent_run"
        assert report.n_runs_total == 1
    finally:
        _cleanup(conn, job_name)


def test_detect_missed_runs_ignores_a_run_still_stuck_running(conn):
    # A 'running' row that never reached 'success' (crashed mid-flight)
    # must not count as evidence the job is healthy.
    from src.collection.periodic_run import _persist_run, detect_missed_runs

    job_name = "test_job_stuck"
    _cleanup(conn, job_name)
    try:
        recent = datetime.now(timezone.utc) - timedelta(days=1)
        _persist_run(conn, "test_stuck_run", job_name, ["mogi_vn"], recent, None, "running", None, None, None, None)

        report = detect_missed_runs(conn, job_name, expected_interval_days=7)
        assert report.is_overdue is True
        assert report.last_run_id is None
    finally:
        _cleanup(conn, job_name)


def test_detect_missed_runs_flags_a_stale_last_run(conn):
    from src.collection.periodic_run import _persist_run, detect_missed_runs

    job_name = "test_job_stale"
    _cleanup(conn, job_name)
    try:
        old = datetime.now(timezone.utc) - timedelta(days=20)
        _persist_run(conn, "test_stale_run", job_name, ["mogi_vn"], old, old, "success", 1, {}, {}, None)

        report = detect_missed_runs(conn, job_name, expected_interval_days=7, tolerance_days=1)
        assert report.is_overdue is True
        assert report.days_since_last_run > 8
    finally:
        _cleanup(conn, job_name)
