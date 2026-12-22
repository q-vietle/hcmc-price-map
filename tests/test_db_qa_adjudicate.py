"""Atomic disposition workflow against the dedicated local test database."""

from datetime import datetime, timezone
from uuid import uuid4

import psycopg
import pytest

from src.db.connection import DbConfig, connect
from src.db.pipeline import _persist_extracted, _persist_validated, ingest_raw_listing
from src.qa.adjudicate import AdjudicationBatch, process_batch
from src.schemas import ExtractedListing, RawListing


def _database_available():
    config = DbConfig(dbname="hcmc_land_test")
    try:
        with psycopg.connect(host=config.host, port=config.port, dbname=config.dbname,
                             user=config.user, password=config.password, connect_timeout=3):
            return True
    except psycopg.OperationalError:
        return False


pytestmark = pytest.mark.skipif(not _database_available(), reason="hcmc_land_test unavailable")


@pytest.fixture
def review_case():
    conn = connect(DbConfig(dbname="hcmc_land_test"))
    ids = [f"test_qa_batch_{uuid4().hex}_{number}" for number in range(2)]
    ids.sort()
    samples, records = {}, []
    for listing_id in ids:
        raw = RawListing(
            listing_id=listing_id, source="mogi_vn", source_url=f"https://test.local/{listing_id}",
            retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc), title_raw="For sale or rent",
            description_raw="One house", price_text_raw="5 ty", area_text_raw="100m2",
        )
        extracted = ExtractedListing(listing_id=listing_id, extraction_source="deterministic",
                                     property_type="house", transaction_type="sale", total_price_vnd=5_000_000_000, area_m2=100)
        ingest_raw_listing(conn, raw)
        _persist_extracted(conn, raw, extracted)
        _persist_validated(conn, raw, extracted)
        samples[listing_id] = {"_context": raw.model_dump(mode="json")}
        records.append({
            "listing_id": listing_id, "split": "audit", "field": "transaction_type",
            "gold_value": None, "extracted_value": "sale", "decision": "quarantine",
            "reason": "Mixed sale and rental offer", "resolution_notes": "Await separate supported offers",
            "evidence": [{"source_field": "title_raw", "quote": "For sale or rent"}],
        })
    batch = AdjudicationBatch.model_validate({
        "version": "test-v1", "reviewer": "test-reviewer", "reviewed_at": "2026-09-16T15:00:00Z", "records": records,
    })
    yield conn, batch, samples, ids
    conn.rollback()
    for table in ("validation_errors", "validated_listings", "validation_runs", "qa_adjudications",
                  "extracted_listings", "raw_listings", "listing_sightings", "extraction_runs",
                  "listing_observations", "listings"):
        key = "source_id" if table == "extraction_runs" else "listing_id"
        conn.execute(f"DELETE FROM {table} WHERE {key} = ANY(%s)", (ids,))
    conn.commit()
    conn.close()


def _count(conn, table, ids):
    return conn.execute(f"SELECT count(*) FROM {table} WHERE listing_id = ANY(%s)", (ids,)).fetchone()[0]


def test_batch_quarantine_is_verified_idempotent_and_preserves_predictions(review_case):
    conn, batch, samples, ids = review_case
    before = conn.execute("SELECT to_jsonb(e) FROM extracted_listings e WHERE listing_id = ANY(%s) ORDER BY listing_id", (ids,)).fetchall()
    assert process_batch(conn, batch, samples, "preview")["n_resolved"] == 0
    assert process_batch(conn, batch, samples, "verify")["n_unresolved"] == 2
    assert _count(conn, "qa_adjudications", ids) == 0
    result = process_batch(conn, batch, samples, "apply")
    assert result["n_resolved"] == 2
    assert all(row["current_validation_error_id"] is not None for row in result["records"])
    conn.commit()
    runs = _count(conn, "validation_runs", ids)
    assert process_batch(conn, batch, samples, "apply")["n_resolved"] == 2
    assert _count(conn, "qa_adjudications", ids) == 2
    assert _count(conn, "validation_runs", ids) == runs
    after = conn.execute("SELECT to_jsonb(e) FROM extracted_listings e WHERE listing_id = ANY(%s) ORDER BY listing_id", (ids,)).fetchall()
    assert before == after
    assert process_batch(conn, batch, samples, "verify")["n_audit_unresolved"] == 0


def test_second_record_source_drift_rolls_back_whole_batch(review_case):
    conn, batch, samples, ids = review_case
    conn.execute("UPDATE raw_listings SET title_raw = %s WHERE listing_id = %s", ("Changed source", ids[1]))
    conn.commit()
    before = _count(conn, "validation_runs", ids)
    with pytest.raises(ValueError, match="Source changed since annotation"):
        process_batch(conn, batch, samples, "apply")
    assert _count(conn, "qa_adjudications", ids) == 0
    assert _count(conn, "validation_runs", ids) == before
    assert conn.execute("SELECT eligible_for_training FROM validated_listings WHERE listing_id = %s", (ids[0],)).fetchone()[0] is True


def test_false_eligibility_alone_is_not_a_resolved_disposition(review_case):
    conn, batch, samples, ids = review_case
    conn.execute("UPDATE validated_listings SET eligible_for_training = false, eligible_for_prediction = false WHERE listing_id = ANY(%s)", (ids,))
    conn.commit()
    result = process_batch(conn, batch, samples, "verify")
    assert result["n_resolved"] == 0
    assert all(row["adjudication_id"] is None for row in result["records"])
