"""Durable T09 decisions, only against hcmc_land_test (migrations 001-011)."""

from datetime import datetime, timezone
from uuid import uuid4

import psycopg
import pytest

from src.db.connection import DbConfig, connect
from src.db.hashing import compute_content_hash
from src.db.pipeline import _persist_validated, _write_validation_result, ingest_raw_listing
from src.db.reviews import QUARANTINE_FLAG, active_quarantine, apply_quarantine, record_quarantine
from src.schemas import ExtractedListing, RawListing
from src.validation.validate import validate_listing


def _database_available():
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
def raw_factory(conn):
    records = []

    def create():
        listing_id = "test_quarantine_" + uuid4().hex
        raw = RawListing(
            listing_id=listing_id, source="mogi", source_url=f"https://test.local/{listing_id}",
            retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            title_raw="Ban dat", description_raw="Classification requiring review",
            price_text_raw="5 ty", area_text_raw="100m2",
        )
        ingest_raw_listing(conn, raw)
        records.append(raw)
        return raw

    yield create
    conn.rollback()
    for raw in records:
        for table in (
            "validation_errors", "validated_listings", "validation_runs", "qa_adjudications",
            "extracted_listings", "raw_listings", "listing_sightings", "listing_observations", "listings",
        ):
            conn.execute(f"DELETE FROM {table} WHERE listing_id = %s", (raw.listing_id,))
    conn.commit()


def _extracted(raw, **changes):
    return ExtractedListing(
        **{
            "listing_id": raw.listing_id, "extraction_source": "deterministic",
            "property_type": "land", "transaction_type": "sale",
            "total_price_vnd": 5_000_000_000, "area_m2": 100, **changes,
        }
    )


def _decision(raw, **changes):
    return {
        "annotation_version": "test-review-v1", "reviewer": "test-reviewer",
        "reviewed_at": "2026-09-16T12:00:00Z", "listing_id": raw.listing_id,
        "field": "property_type", "decision": "quarantine", "reason": "Classification disagreement",
        "gold_value": "house", "extracted_value": "land",
        "evidence": {"title_raw": "Ban dat", "source": "frozen test snapshot"},
        "resolution_notes": "Hold pending explicit release review", **changes,
    }


def _state(conn, listing_id):
    return {
        table: conn.execute(
            f"SELECT to_jsonb(t) FROM {table} t WHERE listing_id = %s ORDER BY {key}",
            (listing_id,),
        ).fetchall()
        for table, key in (
            ("raw_listings", "listing_id"), ("validated_listings", "listing_id"),
            ("validation_runs", "validation_run_id"), ("validation_errors", "error_id"),
            ("qa_adjudications", "adjudication_id"),
        )
    }


def _held_projection(conn, listing_id):
    row = conn.execute(
        "SELECT to_jsonb(v) FROM validated_listings v WHERE listing_id = %s", (listing_id,),
    ).fetchone()[0]
    assert row["is_valid"] is False
    assert row["validation_status"] == "needs_review"
    assert row["eligible_for_training"] is False
    assert row["eligible_for_prediction"] is False
    assert row["quarantine_adjudication_id"] is not None
    assert row["validation_flags"].count(QUARANTINE_FLAG) == 1
    run = conn.execute(
        "SELECT validation_result FROM validation_runs WHERE validation_run_id = %s", (row["validation_run_id"],),
    ).fetchone()[0]
    for field in (
        "is_valid", "validation_status", "eligible_for_training", "eligible_for_prediction",
        "validation_flags", "quarantine_adjudication_id",
    ):
        assert run[field] == row[field]
    return row


def test_record_is_idempotent_and_changed_payload_cannot_overwrite_review(conn, raw_factory):
    raw = raw_factory()
    decision = _decision(raw)
    review_id = record_quarantine(conn, decision, compute_content_hash(raw))
    assert record_quarantine(conn, decision, compute_content_hash(raw)) == review_id
    before = active_quarantine(conn, raw.listing_id)
    for changes in ({"reason": "Changed verdict"}, {"decision_key": "another-key"}):
        with pytest.raises(ValueError, match="conflicts with an immutable review"):
            record_quarantine(conn, {**decision, **changes}, compute_content_hash(raw))
    assert active_quarantine(conn, raw.listing_id) == before
    assert conn.execute("SELECT count(*) FROM qa_adjudications WHERE listing_id = %s", (raw.listing_id,)).fetchone()[0] == 1


def test_stale_content_cannot_receive_a_new_review(conn, raw_factory):
    raw = raw_factory()
    changed = raw.model_copy(update={"description_raw": "New listing content"})
    ingest_raw_listing(conn, changed)
    with pytest.raises(ValueError, match="content changed before quarantine"):
        record_quarantine(conn, _decision(raw), compute_content_hash(raw))
    assert active_quarantine(conn, raw.listing_id) is None


def test_revalidation_keeps_hold_and_records_review_in_every_snapshot(conn, raw_factory):
    raw = raw_factory()
    review_id = record_quarantine(conn, _decision(raw), compute_content_hash(raw))
    conn.commit()
    for _ in range(2):
        _persist_validated(conn, raw, _extracted(raw))
        row = _held_projection(conn, raw.listing_id)
        assert row["quarantine_adjudication_id"] == review_id
        apply_quarantine(conn, row)
        assert row["validation_flags"].count(QUARANTINE_FLAG) == 1
    errors = conn.execute(
        """SELECT to_jsonb(e) FROM validation_errors e
           WHERE listing_id = %s AND rule_id = %s ORDER BY error_id""", (raw.listing_id, QUARANTINE_FLAG),
    ).fetchall()
    assert len(errors) == 2
    assert errors[0][0]["superseded_at"] is not None
    assert errors[1][0]["superseded_at"] is None
    for (error,) in errors:
        assert error["severity"] == "needs_review"
        assert error["reviewer_decision"] == "quarantine"
        assert datetime.fromisoformat(error["reviewed_at"]) == datetime(2026, 9, 16, 12, tzinfo=timezone.utc)
        assert str(review_id) in error["message"]


def test_changed_content_cannot_release_hold_or_affect_unrelated_listing(conn, raw_factory):
    held, unrelated = raw_factory(), raw_factory()
    _persist_validated(conn, unrelated, _extracted(unrelated))
    unrelated_before = _state(conn, unrelated.listing_id)
    record_quarantine(conn, _decision(held), compute_content_hash(held))
    conn.commit()
    changed = held.model_copy(update={"description_raw": "Newer text seems unambiguous"})
    ingest_raw_listing(conn, changed)
    _persist_validated(conn, changed, _extracted(changed))
    _held_projection(conn, held.listing_id)
    assert active_quarantine(conn, held.listing_id)["reviewed_content_hash"] == compute_content_hash(held)
    assert _state(conn, unrelated.listing_id) == unrelated_before
    unrelated_row = unrelated_before["validated_listings"][0][0]
    assert unrelated_row["eligible_for_training"] is True
    assert unrelated_row["eligible_for_prediction"] is True
    assert unrelated_row["quarantine_adjudication_id"] is None


def test_new_hold_preserves_old_error_reviewer_decisions(conn, raw_factory):
    raw = raw_factory()
    _persist_validated(conn, raw, _extracted(raw, total_price_vnd=None))
    conn.execute(
        """UPDATE validation_errors SET reviewer_decision = 'old-review', reviewed_at = %s
           WHERE listing_id = %s""", (datetime(2026, 2, 1, tzinfo=timezone.utc), raw.listing_id),
    )
    conn.commit()
    old_error = _state(conn, raw.listing_id)["validation_errors"][0][0]
    record_quarantine(conn, _decision(raw), compute_content_hash(raw))
    conn.commit()
    _persist_validated(conn, raw, _extracted(raw))
    after = _state(conn, raw.listing_id)["validation_errors"][0][0]
    assert after["superseded_at"] is not None
    for field, value in old_error.items():
        if not field.startswith("superseded_"):
            assert after[field] == value


def test_failure_rolls_back_review_and_projection_together(conn, raw_factory, monkeypatch):
    raw = raw_factory()
    _persist_validated(conn, raw, _extracted(raw))
    before = _state(conn, raw.listing_id)
    row = validate_listing(raw, _extracted(raw)).model_dump(mode="json")
    row["cohort"] = "real"

    class FailingCursor(psycopg.Cursor):
        def execute(self, query, params=None, **kwargs):
            result = super().execute(query, params, **kwargs)
            if isinstance(query, str) and "INSERT INTO validation_errors" in query:
                super().execute("SELECT 1 / 0")
            return result

    with monkeypatch.context() as patch:
        patch.setattr(conn, "cursor_factory", FailingCursor)
        with pytest.raises(psycopg.errors.DivisionByZero):
            with conn.transaction():
                record_quarantine(conn, _decision(raw), compute_content_hash(raw))
                _write_validation_result(conn, raw, row)
    assert _state(conn, raw.listing_id) == before
