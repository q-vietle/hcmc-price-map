"""CLI: build the annotation sample, and (once an annotator has
filled it in) compute the accuracy report.

    python -m src.qa.cli sample --target-n 100 --output docs/qa/annotation_sample.jsonl
    python -m src.qa.cli report --gold docs/qa/annotation_sample.jsonl --output docs/qa/qa_report.json

`sample` reads real cohort listings straight from the database (never
synthetic/demo -- see fetch_candidate_rows()'s REAL_COHORT_SQL filter)
and writes them, empty-labeled, to --output for a human (or a future
annotation pass) to fill in `fields[...].gold_value` by hand.

`report` reads that same file back -- now with whichever fields have
actually been filled in -- and computes accuracy/evidence-support/
missing-rate per field, over annotated_only() records. Running `report`
on a sample no one has annotated yet correctly produces all-zero
counts, not an error and not a fabricated number.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import psycopg

from src.db.cohort import REAL_COHORT_SQL
from src.db.connection import connect
from src.qa.gold_labels import load_gold_labels, write_sample_for_annotation
from src.qa.report import compute_qa_report
from src.qa.sampling import select_stratified_sample

_CANDIDATE_COLUMNS = [
    "v.listing_id", "r.source", "v.property_type", "v.transaction_type",
    "v.total_price_vnd", "v.area_m2", "v.area_basis", "v.street", "v.ward",
    "v.district_raw", "v.legal_status", "v.project_name_raw AS project_name",
    "v.validation_flags", "r.title_raw", "r.description_raw", "r.price_text_raw",
    "r.area_text_raw", "r.location_text_raw",
]


def fetch_candidate_rows(conn: psycopg.Connection) -> list[dict]:
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT {', '.join(_CANDIDATE_COLUMNS)} FROM validated_listings v "
            f"JOIN raw_listings r ON r.listing_id = v.listing_id WHERE v.{REAL_COHORT_SQL}"
        )
        columns = [desc.name for desc in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]


def fetch_extracted_lookup(conn: psycopg.Connection, listing_ids: list[str]) -> dict:
    if not listing_ids:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            "SELECT listing_id, property_type, transaction_type, total_price_vnd, area_m2, "
            "area_basis, street, ward, district_raw, legal_status, project_name, evidence_verified, observation_id, extraction_source "
            "FROM extracted_listings WHERE listing_id = ANY(%s)",
            (listing_ids,),
        )
        columns = [desc.name for desc in cur.description]
        return {row[0]: dict(zip(columns, row)) for row in cur.fetchall()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    sample_parser = subparsers.add_parser("sample", help="Build a stratified annotation sample from real cohort data")
    sample_parser.add_argument("--target-n", type=int, default=100)
    sample_parser.add_argument("--audit-fraction", type=float, default=0.4)
    sample_parser.add_argument("--output", type=Path, required=True)

    report_parser = subparsers.add_parser("report", help="Compute the accuracy report from a filled-in sample file")
    report_parser.add_argument("--gold", type=Path, required=True)
    report_parser.add_argument("--output", type=Path, default=None)
    report_parser.add_argument("--extracted-jsonl", type=Path, help="Replay a frozen extraction snapshot without connecting to the database")
    report_parser.add_argument("--snapshot-output", type=Path, help="Freeze database extraction values used by this report")

    args = parser.parse_args()
    conn = None
    try:
        if args.command == "sample":
            conn = connect()
            rows = fetch_candidate_rows(conn)
            result = select_stratified_sample(rows, target_n=args.target_n, audit_fraction=args.audit_fraction)
            write_sample_for_annotation(result, args.output)
            print(f"Sample written: {result.total} rows ({len(result.dev)} dev / {len(result.audit)} audit) -> {args.output}")
            print("Phone numbers and emails are hidden. Names are not: check for them before sharing the file.")
            if result.shortfall_reason:
                print(f"SHORTFALL: {result.shortfall_reason}")
        elif args.command == "report":
            labels = load_gold_labels(args.gold)
            if args.extracted_jsonl:
                rows = [json.loads(line) for line in args.extracted_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
                extracted_lookup = {row["listing_id"]: row for row in rows}
                if len(extracted_lookup) != len(rows):
                    raise ValueError("Duplicate listing IDs in extraction snapshot")
            else:
                conn = connect()
                extracted_lookup = fetch_extracted_lookup(conn, [label.listing_id for label in labels])
            snapshot_text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for _, row in sorted(extracted_lookup.items()))
            if args.snapshot_output:
                args.snapshot_output.parent.mkdir(parents=True, exist_ok=True)
                args.snapshot_output.write_text(snapshot_text, encoding="utf-8", newline="\n")
            report = compute_qa_report(labels, extracted_lookup)
            result = report.as_dict()
            result.update({
                "schema_version": "t09-qa-v2",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "extraction_input": str(args.extracted_jsonl) if args.extracted_jsonl else "local PostgreSQL extracted_listings (existing predictions; no extractor rerun)",
                "snapshot_output": str(args.snapshot_output) if args.snapshot_output else None,
                "extractions_with_observation_id": sum(row.get("observation_id") is not None for row in extracted_lookup.values()),
                "gold_sha256": hashlib.sha256(args.gold.read_bytes()).hexdigest(),
                "extraction_sha256": hashlib.sha256(snapshot_text.encode("utf-8")).hexdigest(),
                "comparison_policy": "NFC, case and whitespace normalized; null area_basis equals unknown; no address aliases, fuzzy text or numeric tolerance.",
                "annotation_versions": sorted({label.annotation_version for label in labels if label.annotation_version}),
                "annotators": sorted({label.annotator for label in labels if label.annotator}),
                "splits": {split: compute_qa_report([label for label in labels if label.split == split], extracted_lookup).as_dict() for split in ("dev", "audit")},
                "review_queue": [{"listing_id": label.listing_id, "split": label.split, "flags": label.review_flags} for label in labels if label.review_flags],
            })
            output_json = json.dumps(result, indent=2, ensure_ascii=False)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(output_json, encoding="utf-8")
                print(f"Report written -> {args.output}")
            else:
                print(output_json)
    finally:
        if conn is not None:
            conn.close()


if __name__ == "__main__":
    main()
