"""Apply source-backed quarantine decisions for a frozen QA sample locally.

Default mode validates inputs and previews current DB rows. --apply commits
the whole batch; --verify only checks persisted decisions and enforcement.
Neither mode changes gold labels, extraction values or the baseline report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import psycopg
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.db.connection import connect
from src.db.hashing import compute_content_hash
from src.db.pipeline import _write_validation_result
from src.db.reviews import QUARANTINE_FLAG, record_quarantine
from src.qa.gold_labels import load_gold_labels
from src.qa.redaction import matches_redacted
from src.qa.report import compute_qa_report
from src.schemas import RawListing

SOURCE_FIELDS = ("title_raw", "description_raw", "price_text_raw", "area_text_raw", "location_text_raw")


class EvidenceQuote(BaseModel):
    source_field: Literal["title_raw", "description_raw", "price_text_raw", "area_text_raw", "location_text_raw"]
    quote: str = Field(min_length=1)


class Adjudication(BaseModel):
    model_config = ConfigDict(extra="forbid")
    listing_id: str = Field(min_length=1)
    split: Literal["dev", "audit"]
    field: Literal["property_type", "transaction_type"]
    extracted_value: str | None
    gold_value: str | None
    decision: Literal["quarantine"]
    reason: str = Field(min_length=1)
    evidence: list[EvidenceQuote] = Field(min_length=1)
    resolution_notes: str = Field(min_length=1)


class AdjudicationBatch(BaseModel):
    version: str = Field(min_length=1)
    reviewer: str = Field(min_length=1)
    reviewed_at: datetime
    records: list[Adjudication] = Field(min_length=1)

    @field_validator("reviewed_at")
    @classmethod
    def timezone_required(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("reviewed_at must include a timezone")
        return value


def _read_jsonl(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = {row["listing_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate listing IDs: {path}")
    return result


def load_review_inputs(decisions: Path, gold: Path, snapshot: Path) -> tuple[AdjudicationBatch, dict]:
    batch = AdjudicationBatch.model_validate_json(decisions.read_text(encoding="utf-8"))
    samples = _read_jsonl(gold)
    extracted = _read_jsonl(snapshot)
    report = compute_qa_report(load_gold_labels(gold), extracted)
    if report.missing_extraction_ids:
        raise ValueError("Incomplete frozen extraction snapshot")
    severe = {(row["listing_id"], row["field"]): row for row in report.mismatches if row["severe"]}
    proposed = {(row.listing_id, row.field) for row in batch.records}
    if len(proposed) != len(batch.records) or proposed != set(severe):
        raise ValueError("Decisions must cover exactly every severe baseline disagreement, without duplicates")
    for record in batch.records:
        baseline = severe[(record.listing_id, record.field)]
        if any(getattr(record, key) != baseline[key] for key in ("split", "gold_value", "extracted_value")):
            raise ValueError(f"Decision does not match frozen baseline: {record.listing_id}")
        context = samples[record.listing_id]["_context"]
        for evidence in record.evidence:
            if evidence.quote not in (context.get(evidence.source_field) or ""):
                raise ValueError(f"Evidence quote absent from source: {record.listing_id}/{evidence.source_field}")
    return batch, samples


def _current_rows(conn: psycopg.Connection, listing_id: str) -> tuple[dict, dict]:
    # Same lock order as ingestion/validation; held through the full batch.
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM raw_listings WHERE listing_id = %s FOR UPDATE", (listing_id,))
        values = cur.fetchone()
        if values is None:
            raise ValueError(f"Missing raw listing: {listing_id}")
        raw = dict(zip((column.name for column in cur.description), values))
        cur.execute("SELECT * FROM validated_listings WHERE listing_id = %s FOR UPDATE", (listing_id,))
        values = cur.fetchone()
        if values is None:
            raise ValueError(f"Missing validated listing: {listing_id}")
        validated = dict(zip((column.name for column in cur.description), values))
    return raw, validated


def _enforced(row: dict, adjudication_id: int | None) -> bool:
    return bool(
        adjudication_id is not None
        and row.get("quarantine_adjudication_id") == adjudication_id
        and row.get("is_valid") is False
        and row.get("validation_status") == "needs_review"
        and row.get("eligible_for_training") is False
        and row.get("eligible_for_prediction") is False
        and QUARANTINE_FLAG in (row.get("validation_flags") or [])
    )


def process_batch(conn: psycopg.Connection, batch: AdjudicationBatch, samples: dict, mode: str = "preview") -> dict:
    if mode not in {"preview", "apply", "verify"}:
        raise ValueError(f"Unknown mode: {mode}")
    results = []
    with conn.transaction():
        for record in sorted(batch.records, key=lambda item: (item.listing_id, item.field)):
            raw_row, current = _current_rows(conn, record.listing_id)
            context = samples[record.listing_id]["_context"]
            # The committed sample hides contact details; the database keeps them.
            if any(not matches_redacted(raw_row.get(key), context.get(key)) for key in SOURCE_FIELDS):
                raise ValueError(f"Source changed since annotation; adjudicate current content first: {record.listing_id}")
            raw = RawListing.model_validate(raw_row)
            content_hash = compute_content_hash(raw)
            decision = record.model_dump(mode="json") | {
                "annotation_version": batch.version,
                "reviewer": batch.reviewer,
                "reviewed_at": batch.reviewed_at.isoformat(),
            }
            before = {key: current.get(key) for key in (
                "is_valid", "validation_status", "eligible_for_training", "eligible_for_prediction",
                "validation_flags", "validation_run_id", "quarantine_adjudication_id",
            )}
            adjudication_id = current.get("quarantine_adjudication_id")
            if mode == "apply":
                adjudication_id = record_quarantine(conn, decision, content_hash)
                if not _enforced(current, adjudication_id):
                    # Preserve existing facts; this is a disposition, not an
                    # extractor rerun or a silent correction against the audit set.
                    row = dict(current)
                    row["retrieved_at"] = current["retrieved_at"].isoformat()
                    row["validation_flags"] = current.get("validation_flags") or []
                    _write_validation_result(conn, raw, row)
                    _, current = _current_rows(conn, record.listing_id)
            recorded = None
            if adjudication_id is not None:
                recorded = conn.execute(
                    "SELECT to_jsonb(a) FROM qa_adjudications a WHERE adjudication_id = %s AND listing_id = %s",
                    (adjudication_id, record.listing_id),
                ).fetchone()
            # The verifier requires the actual review record, not only false
            # eligibility flags left over from an earlier migration.
            ledger = recorded[0] if recorded else {}
            ledger_matches = (
                ledger.get("reviewer") == batch.reviewer
                and ledger.get("annotation_version") == batch.version
                and ledger.get("reviewed_content_hash") == content_hash
                and ledger.get("decision") == record.decision
                and ledger.get("field_name") == record.field
                and ledger.get("gold_value") == record.gold_value
                and ledger.get("extracted_value") == record.extracted_value
                and ledger.get("reason") == record.reason
                and ledger.get("evidence") == decision["evidence"]
                and ledger.get("resolution_notes") == record.resolution_notes
                and datetime.fromisoformat(ledger["reviewed_at"]) == batch.reviewed_at
            )
            history = conn.execute(
                "SELECT r.validation_result, e.error_id FROM validation_runs r "
                "JOIN validation_errors e USING (validation_run_id) "
                "WHERE r.validation_run_id = %s AND r.listing_id = %s "
                "AND e.rule_id = %s AND e.superseded_at IS NULL "
                "AND e.reviewer_decision = 'quarantine' AND e.severity = 'needs_review'",
                (current.get("validation_run_id"), record.listing_id, QUARANTINE_FLAG),
            ).fetchone()
            history_matches = bool(history and _enforced(history[0], adjudication_id))
            resolved = _enforced(current, adjudication_id) and ledger_matches and history_matches
            if mode == "apply" and not resolved:
                raise ValueError(f"Quarantine verification failed: {record.listing_id}")
            results.append({
                "listing_id": record.listing_id, "split": record.split, "field": record.field,
                "decision": record.decision, "reason": record.reason,
                "adjudication_id": adjudication_id, "reviewed_content_hash": content_hash,
                "current_observation_id": raw_row.get("current_observation_id"),
                "current_validation_error_id": history[1] if history else None,
                "before": before,
                "after": {key: current.get(key) for key in before},
                "resolved": resolved,
            })
    return {
        "schema_version": "t09-disposition-receipt-v1", "mode": mode,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "annotation_version": batch.version, "reviewer": batch.reviewer,
        "n_severe_baseline": len(results), "n_resolved": sum(row["resolved"] for row in results),
        "n_unresolved": sum(not row["resolved"] for row in results),
        "n_audit_severe": sum(row["split"] == "audit" for row in results),
        "n_audit_unresolved": sum(row["split"] == "audit" and not row["resolved"] for row in results),
        "baseline_accuracy_changed": False,
        "scope": "Disposition of severe sample classification disagreements only; not acceptance or permission to expand collection.",
        "records": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("docs/qa/annotation_sample.jsonl"))
    parser.add_argument("--snapshot", type=Path, default=Path("docs/qa/extraction_snapshot.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--apply", action="store_true")
    modes.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.output.resolve() in {path.resolve() for path in (args.decisions, args.gold, args.snapshot)}:
        parser.error("Receipt must not overwrite input artifacts")
    batch, samples = load_review_inputs(args.decisions, args.gold, args.snapshot)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        result = process_batch(conn, batch, samples, "apply" if args.apply else "verify" if args.verify else "preview")
    result["input_sha256"] = {
        key: hashlib.sha256(path.read_bytes()).hexdigest()
        for key, path in (("decisions", args.decisions), ("gold", args.gold), ("extraction_snapshot", args.snapshot))
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"{result['mode']}: {result['n_resolved']}/{result['n_severe_baseline']} resolved; {result['n_audit_unresolved']} audit unresolved -> {args.output}")
    if args.verify and result["n_unresolved"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
