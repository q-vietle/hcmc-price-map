"""T07-R1 integration checks, only against hcmc_land_test (migrations 001-010)."""

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest

from src.db.connection import DbConfig, connect
from src.db.pipeline import VALIDATOR_VERSION, _persist_validated, ingest_raw_listing
from src.schemas import ExtractedListing, RawListing


def _database_available() -> bool:
    config = DbConfig(dbname="hcmc_land_test")
    try:
        with psycopg.connect(
            host=config.host, port=config.port, dbname=config.dbname,
            user=config.user, password=config.password, connect_timeout=3,
        ):
            return True
    except psycopg.OperationalError:
        return False


pytestmark = pytest.mark.skipif(not _database_available(), reason="hcmc_land_test database not reachable")


@pytest.fixture
def conn():
    connection = connect(DbConfig(dbname="hcmc_land_test"))
    yield connection
    connection.close()


@pytest.fixture
def raw(conn):
    listing_id = "test_validation_" + uuid4().hex
    record = RawListing(
        listing_id=listing_id, source="test", source_url=f"https://test.local/{listing_id}",
        retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        title_raw="Ban dat", description_raw="Missing price and area",
    )
    ingest_raw_listing(conn, record)
    yield record
    conn.rollback()
    with conn.cursor() as cur:
        for table in (
            "validation_errors", "validated_listings", "validation_runs", "extracted_listings",
            "raw_listings", "listing_sightings", "listing_observations", "listings",
        ):
            cur.execute(f"DELETE FROM {table} WHERE listing_id = %s", (listing_id,))
    conn.commit()


def _extracted(raw, **changes):
    return ExtractedListing(
        listing_id=raw.listing_id, extraction_source="deterministic",
        property_type="land", transaction_type="sale", **changes,
    )


def _errors(conn, listing_id):
    return conn.execute(
        "SELECT to_jsonb(e) FROM validation_errors e WHERE listing_id = %s ORDER BY error_id",
        (listing_id,),
    ).fetchall()


def _state(conn, listing_id):
    return {
        table: conn.execute(
            f"SELECT to_jsonb(t) FROM {table} t WHERE listing_id = %s ORDER BY {key}",
            (listing_id,),
        ).fetchall()
        for table, key in (
            ("raw_listings", "listing_id"), ("validated_listings", "listing_id"),
            ("validation_runs", "validation_run_id"), ("validation_errors", "error_id"),
        )
    }


def test_revalidation_retains_every_error_and_review_without_copying_decisions(conn, raw):
    extracted = _extracted(raw)
    _persist_validated(conn, raw, extracted)
    conn.execute(
        """UPDATE validation_errors SET reviewer_decision = 'keep_pending', reviewed_at = %s
           WHERE listing_id = %s AND rule_id = 'missing_price'""",
        (datetime(2026, 2, 1, tzinfo=timezone.utc), raw.listing_id),
    )
    conn.commit()
    old_errors = [row[0] for row in _errors(conn, raw.listing_id)]
    assert len(old_errors) == 2

    _persist_validated(conn, raw, extracted)
    errors = [row[0] for row in _errors(conn, raw.listing_id)]
    assert len(errors) == 4
    current_run = conn.execute(
        "SELECT validation_run_id FROM validated_listings WHERE listing_id = %s", (raw.listing_id,),
    ).fetchone()[0]
    for before, after in zip(old_errors, errors[:2]):
        assert after["superseded_at"] is not None
        assert after["superseded_by_run_id"] == current_run
        assert {key: after[key] for key in before if not key.startswith("superseded_")} == {
            key: value for key, value in before.items() if not key.startswith("superseded_")
        }
    assert all(error["superseded_at"] is None for error in errors[2:])
    assert all(error["reviewer_decision"] is None and error["reviewed_at"] is None for error in errors[2:])
    assert all(error["validation_run_id"] == current_run for error in errors[2:])


def test_changed_and_reverted_content_keep_observation_lineage_and_clean_results(conn, raw):
    _persist_validated(conn, raw, _extracted(raw))
    raw_b = raw.model_copy(update={"price_text_raw": "5 ty", "area_text_raw": "100m2"})
    ingest_raw_listing(conn, raw_b)
    _persist_validated(conn, raw_b, _extracted(raw_b, total_price_vnd=5_000_000_000, area_m2=100))
    assert conn.execute(
        "SELECT count(*) FROM validation_errors WHERE listing_id = %s AND superseded_at IS NULL",
        (raw.listing_id,),
    ).fetchone()[0] == 0
    superseded = _errors(conn, raw.listing_id)

    ingest_raw_listing(conn, raw)
    _persist_validated(conn, raw, _extracted(raw))
    runs = conn.execute(
        """SELECT validation_run_id, observation_id, validator_version, validation_result
           FROM validation_runs WHERE listing_id = %s ORDER BY validation_run_id""",
        (raw.listing_id,),
    ).fetchall()
    assert len(runs) == 3
    assert runs[0][1] == runs[2][1] != runs[1][1]
    assert all(run[2] == VALIDATOR_VERSION for run in runs)
    assert runs[0][3]["validation_flags"] == ["missing_price", "missing_area"]
    assert runs[1][3]["validation_flags"] == []
    assert runs[1][3]["total_price_vnd"] == 5_000_000_000
    assert _errors(conn, raw.listing_id)[:2] == superseded


def test_legacy_errors_keep_unknown_lineage_and_migration_is_repeatable(conn, raw):
    conn.execute(
        """INSERT INTO validation_errors (listing_id, rule_id, severity, reviewer_decision)
           VALUES (%s, 'legacy_flag', 'needs_review', 'legacy_decision')""",
        (raw.listing_id,),
    )
    conn.commit()
    before = _state(conn, raw.listing_id)
    migration = Path("src/db/migrations/010_validation_history.sql").read_text(encoding="utf-8")
    with conn.transaction():
        conn.execute(migration)
        conn.execute(migration)
    conn.commit()
    assert _state(conn, raw.listing_id) == before

    _persist_validated(conn, raw, _extracted(raw))
    legacy = _errors(conn, raw.listing_id)[0][0]
    assert legacy["validation_run_id"] is None
    assert legacy["reviewer_decision"] == "legacy_decision"
    assert legacy["superseded_at"] is not None
    assert legacy["superseded_by_run_id"] is not None


def test_failure_after_writing_first_error_rolls_back_entire_validation(conn, raw, monkeypatch):
    _persist_validated(conn, raw, _extracted(raw))
    raw_b = raw.model_copy(update={"description_raw": "Changed content, still missing price and area"})
    ingest_raw_listing(conn, raw_b)
    before = _state(conn, raw.listing_id)
    project_name = "Rollback validation project " + uuid4().hex

    class FailingCursor(psycopg.Cursor):
        def execute(self, query, params=None, **kwargs):
            result = super().execute(query, params, **kwargs)
            if isinstance(query, str) and "INSERT INTO validation_errors" in query:
                super().execute("SELECT 1 / 0")
            return result

    with monkeypatch.context() as patch:
        patch.setattr(conn, "cursor_factory", FailingCursor)
        with pytest.raises(psycopg.errors.DivisionByZero):
            _persist_validated(conn, raw_b, _extracted(raw_b, project_name=project_name))

    # No caller rollback is needed: the savepoint must already be restored.
    assert _state(conn, raw.listing_id) == before
    assert conn.execute("SELECT count(*) FROM projects WHERE canonical_name = %s", (project_name,)).fetchone()[0] == 0
    _persist_validated(conn, raw_b, _extracted(raw_b))
    assert conn.execute(
        "SELECT count(*) FROM validation_runs WHERE listing_id = %s", (raw.listing_id,),
    ).fetchone()[0] == 2


def test_stale_content_cannot_replace_current_validation(conn, raw):
    _persist_validated(conn, raw, _extracted(raw))
    raw_b = raw.model_copy(update={"description_raw": "A newer observation"})
    ingest_raw_listing(conn, raw_b)
    before = _state(conn, raw.listing_id)
    with pytest.raises(ValueError, match="content changed before validation"):
        _persist_validated(conn, raw, _extracted(raw))
    assert _state(conn, raw.listing_id) == before


@pytest.mark.parametrize("area", [float("nan"), float("inf")])
def test_nonfinite_area_is_recorded_with_its_validation_flag(conn, raw, area):
    _persist_validated(conn, raw, _extracted(raw, total_price_vnd=5_000_000_000, area_m2=area))
    result = conn.execute(
        "SELECT validation_result FROM validation_runs WHERE listing_id = %s", (raw.listing_id,),
    ).fetchone()[0]
    assert result["area_m2"] is None  # Nonfinite numbers are not JSON values.
    assert "non_finite_area" in result["validation_flags"]
