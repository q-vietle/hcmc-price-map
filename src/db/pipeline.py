"""Store raw listings, extract their fields and validate them, all in PostgreSQL.

    python -m src.db.pipeline ingest --raw-jsonl listings.jsonl
    python -m src.db.pipeline extract [--limit N] [--no-llm]

Every attempt is logged, including failures, and earlier versions are kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone

import psycopg
from pydantic import TypeAdapter

from src.db.cohort import infer_cohort
from src.db.connection import connect
from src.db.hashing import compute_content_hash
from src.db.observations import record_observation
from src.db.reviews import QUARANTINE_FLAG, active_quarantine, apply_quarantine
from src.entity_resolution.project_resolution import resolve_project_name
from src.extraction import (
    apply_deterministic_area_basis,
    apply_deterministic_price_area,
    apply_source_category_override,
)
from src.extraction.deterministic import extract_deterministic
from src.extraction.evidence import verify_evidence_spans
from src.extraction.llm import (
    LLMExtractionError,
    PROMPT_VERSION,
    default_ollama_config,
    extract_llm,
    is_ollama_reachable,
)
from src.schemas import ExtractedListing, RawListing
from src.validation.validate import NEEDS_REVIEW_VALIDATION_FLAGS as _NEEDS_REVIEW_VALIDATION_FLAGS
from src.validation.validate import REJECTED_VALIDATION_FLAGS as _REJECTED_VALIDATION_FLAGS
from src.validation.validate import validate_listing

# Stored with every result. Raise it when a validation rule changes.
MAX_EXTRACTION_ATTEMPTS = 3
VALIDATOR_VERSION = "2"
_VALIDATION_RESULT_JSON = TypeAdapter(dict)


def ingest_raw_listing(conn: psycopg.Connection, raw: RawListing, was_cache_hit: bool = False) -> bool:
    """Store a listing and one observation of its content.

    raw_listings holds the latest state, listing_observations every version seen.
    The two are compared separately, because a price can change and change back:
    the old version is then not new, but the latest state still has to be updated.
    """
    content_hash = compute_content_hash(raw)
    # Capture the observation_id record_observation() actually
    # resolved to (reusing an existing one on a reversion, e.g. A -> B ->
    # A) so it can be stored on raw_listings explicitly below, rather
    # than re-derived later by a query that can't tell "created earliest"
    # from "current again" apart -- see migration 008.
    obs_result = record_observation(conn, raw, fetched_at=raw.retrieved_at, was_cache_hit=was_cache_hit)

    with conn.cursor() as cur:
        cur.execute("SELECT content_hash FROM raw_listings WHERE listing_id = %s", (raw.listing_id,))
        current = cur.fetchone()
        if current is not None and current[0] == content_hash:
            return False

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO raw_listings
                (listing_id, source, source_url, retrieved_at, source_category,
                 title_raw, description_raw, price_text_raw, area_text_raw, location_text_raw,
                 content_hash, ingestion_status, cohort, current_observation_id, extraction_attempt_count)
            VALUES (%(listing_id)s, %(source)s, %(source_url)s, %(retrieved_at)s, %(source_category)s,
                    %(title_raw)s, %(description_raw)s, %(price_text_raw)s, %(area_text_raw)s,
                    %(location_text_raw)s, %(content_hash)s, 'ingested', %(cohort)s,
                    %(current_observation_id)s, 0)
            ON CONFLICT (listing_id) DO UPDATE SET
                -- retrieved_at was missing from this list --
                -- raw_listings (the CURRENT PROJECTION) kept showing the
                -- very FIRST fetch time forever, even after the content
                -- (and current_observation_id) had moved on to a later
                -- one. Only reached when content_hash actually changed
                -- (see the early-return above), so this is genuinely the
                -- time the CURRENT content was retrieved, not just "last
                -- time this function ran".
                retrieved_at = EXCLUDED.retrieved_at,
                source_category = EXCLUDED.source_category,
                title_raw = EXCLUDED.title_raw,
                description_raw = EXCLUDED.description_raw,
                price_text_raw = EXCLUDED.price_text_raw,
                area_text_raw = EXCLUDED.area_text_raw,
                location_text_raw = EXCLUDED.location_text_raw,
                content_hash = EXCLUDED.content_hash,
                ingestion_status = 'ingested',
                cohort = EXCLUDED.cohort,
                current_observation_id = EXCLUDED.current_observation_id,
                -- New/changed content gets its own retry budget --
                -- a listing that failed extraction 3 times on old content
                -- must not have a genuinely new version skipped as
                -- "max attempts reached" before extraction is even tried
                -- against it. Only reachable when content_hash actually
                -- changed (the early return above skips this UPDATE for
                -- an unchanged re-fetch), so a retried ingest of the SAME
                -- content never resets an in-progress failure count.
                extraction_attempt_count = 0
            """,
            {
                **raw.model_dump(mode="json"),
                "content_hash": content_hash,
                "cohort": infer_cohort(raw).value,
                "current_observation_id": obs_result.observation_id,
            },
        )
    conn.commit()
    return True


def _log_extraction_run(
    conn: psycopg.Connection,
    source_id: str,
    extraction_model: str,
    prompt_version: str,
    status: str,
    error_message: str | None,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO extraction_runs
                (source_table, source_id, extraction_model, prompt_version, status, error_message)
            VALUES ('raw_listings', %s, %s, %s, %s, %s)
            """,
            (source_id, extraction_model, prompt_version, status, error_message),
        )
    conn.commit()


def extract_with_run_logging(conn: psycopg.Connection, raw: RawListing, use_llm: bool = True) -> ExtractedListing:
    """Extract fields for one listing, logging every attempt (success or
    failure) to extraction_runs -- this is the retry/auditability
    mechanism from section 9: a failed LLM call never crashes the
    pipeline or disappears silently, and the record's ingestion_status
    stays such that a later rerun will try it again.
    """
    config = default_ollama_config()
    extracted: ExtractedListing

    if use_llm and is_ollama_reachable(config):
        try:
            extracted = extract_llm(raw, config)
            _log_extraction_run(conn, raw.listing_id, config.model, PROMPT_VERSION, "success", None)
        except LLMExtractionError as exc:
            _log_extraction_run(conn, raw.listing_id, config.model, PROMPT_VERSION, "failed", str(exc)[:2000])
            extracted = extract_deterministic(raw)
            _log_extraction_run(conn, raw.listing_id, "deterministic", "n/a", "success", None)
    else:
        extracted = extract_deterministic(raw)
        _log_extraction_run(conn, raw.listing_id, "deterministic", "n/a", "success", None)

    # Same unconditional overrides extract_listing() applies -- price/area
    # always derived from raw text regardless of extractor; source_category
    # (if present) overrides a genuinely ambiguous/wrong text classification.
    extracted = apply_source_category_override(raw, extracted)
    extracted = apply_deterministic_price_area(raw, extracted)
    extracted = apply_deterministic_area_basis(raw, extracted)
    return extracted


def _current_observation_id(conn: psycopg.Connection, listing_id: str) -> int | None:
    """Read the observation_id raw_listings was explicitly told
    it currently holds (set by ingest_raw_listing(), see migration 008)
    instead of re-deriving it from listing_observations.fetched_at --
    that ordering breaks on a content reversion (A -> B -> A), where A's
    observation_id is the correct current answer despite having the
    OLDER fetched_at of the two.
    """
    with conn.cursor() as cur:
        cur.execute("SELECT current_observation_id FROM raw_listings WHERE listing_id = %s", (listing_id,))
        result = cur.fetchone()
        return result[0] if result else None


def _persist_extracted(conn: psycopg.Connection, raw: RawListing, extracted: ExtractedListing) -> None:
    row = extracted.model_dump(mode="json")
    row["observation_id"] = _current_observation_id(conn, raw.listing_id)
    evidence_verified = verify_evidence_spans(extracted, raw)

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO extracted_listings
                (listing_id, extraction_source, property_type, transaction_type,
                 transaction_type_overridden_by_category, total_price_vnd, price_per_m2_quoted_vnd,
                 area_m2, area_basis, street, ward, district_raw, frontage_m, road_width_m, legal_status,
                 address_raw, project_name, bedrooms, bathrooms, floor, orientation, view,
                 listing_date, developer, handover_date, evidence, evidence_verified, observation_id)
            VALUES (%(listing_id)s, %(extraction_source)s, %(property_type)s, %(transaction_type)s,
                    %(transaction_type_overridden_by_category)s, %(total_price_vnd)s,
                    %(price_per_m2_quoted_vnd)s, %(area_m2)s, %(area_basis)s, %(street)s, %(ward)s,
                    %(district_raw)s, %(frontage_m)s, %(road_width_m)s, %(legal_status)s, %(address_raw)s,
                    %(project_name)s, %(bedrooms)s, %(bathrooms)s, %(floor)s, %(orientation)s,
                    %(view)s, %(listing_date)s, %(developer)s, %(handover_date)s, %(evidence)s,
                    %(evidence_verified)s, %(observation_id)s)
            ON CONFLICT (listing_id) DO UPDATE SET
                extraction_source = EXCLUDED.extraction_source,
                property_type = EXCLUDED.property_type,
                transaction_type = EXCLUDED.transaction_type,
                total_price_vnd = EXCLUDED.total_price_vnd,
                price_per_m2_quoted_vnd = EXCLUDED.price_per_m2_quoted_vnd,
                area_m2 = EXCLUDED.area_m2,
                area_basis = EXCLUDED.area_basis,
                street = EXCLUDED.street,
                ward = EXCLUDED.ward,
                district_raw = EXCLUDED.district_raw,
                frontage_m = EXCLUDED.frontage_m,
                road_width_m = EXCLUDED.road_width_m,
                legal_status = EXCLUDED.legal_status,
                address_raw = EXCLUDED.address_raw,
                project_name = EXCLUDED.project_name,
                bedrooms = EXCLUDED.bedrooms,
                bathrooms = EXCLUDED.bathrooms,
                floor = EXCLUDED.floor,
                orientation = EXCLUDED.orientation,
                view = EXCLUDED.view,
                listing_date = EXCLUDED.listing_date,
                developer = EXCLUDED.developer,
                handover_date = EXCLUDED.handover_date,
                evidence = EXCLUDED.evidence,
                evidence_verified = EXCLUDED.evidence_verified,
                observation_id = EXCLUDED.observation_id
            """,
            {
                **row,
                "evidence": json.dumps(row.get("evidence")) if row.get("evidence") else None,
                "evidence_verified": json.dumps(evidence_verified) if evidence_verified else None,
            },
        )
    conn.commit()


def resolve_and_link_project(conn: psycopg.Connection, project_name_raw: str | None) -> str | None:
    """Resolve a listing's raw project name to a project_id, per
    src.entity_resolution.project_resolution's conservative rule
    (exact -> alias -> careful fuzzy -> needs_review, never an
    automatic merge between two confidently-different names).

    Every accepted spelling becomes its own project_aliases row (even
    when it resolves to an existing project) -- this is what lets
    "The Prive"/"THE PRIVE"/"Prive Q2" all be looked up later without
    destroying which exact source text used which spelling.
    The caller commits these writes together with its validation result.
    """
    if not project_name_raw:
        return None

    with conn.cursor() as cur:
        cur.execute("SELECT alias_normalized, project_id FROM project_aliases")
        existing_aliases = cur.fetchall()

    resolution = resolve_project_name(project_name_raw, existing_aliases)
    if resolution is None:
        return None

    project_id = resolution.matched_project_id
    if project_id is None:
        project_id = "proj_" + hashlib.sha256(resolution.normalized_name.encode("utf-8")).hexdigest()[:12]
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO projects (project_id, canonical_name) VALUES (%s, %s) ON CONFLICT (project_id) DO NOTHING",
                (project_id, project_name_raw),
            )

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO project_aliases (project_id, alias_text, alias_normalized, confidence)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (alias_normalized, project_id) DO NOTHING
            """,
            (project_id, project_name_raw, resolution.normalized_name, resolution.confidence),
        )
    return project_id


def _persist_validated(conn: psycopg.Connection, raw: RawListing, extracted: ExtractedListing) -> None:
    validated = validate_listing(raw, extracted)
    row = validated.model_dump(mode="json")
    row["cohort"] = infer_cohort(raw).value

    # The savepoint also rolls back project resolution and the current
    # projection if recording any rule firing fails partway through.
    with conn.transaction():
        _write_validation_result(conn, raw, row)
    conn.commit()


def _write_validation_result(conn: psycopg.Connection, raw: RawListing, row: dict) -> None:
    with conn.cursor() as cur:
        # Serialize validations for this listing and do not attach an older
        # extraction to an observation ingested while it was running.
        cur.execute(
            "SELECT current_observation_id, content_hash FROM raw_listings WHERE listing_id = %s FOR UPDATE",
            (raw.listing_id,),
        )
        current = cur.fetchone()
        if current is None:
            raise ValueError(f"Listing has not been ingested: {raw.listing_id}")
        observation_id, content_hash = current
        if content_hash is not None and content_hash != compute_content_hash(raw):
            raise ValueError(f"Listing content changed before validation: {raw.listing_id}")

        apply_quarantine(conn, row)
        row["project_id"] = resolve_and_link_project(conn, row["project_name_raw"])
        cur.execute(
            """
            INSERT INTO validation_runs
                (listing_id, observation_id, validator_version, validation_result)
            VALUES (%s, %s, %s, %s)
            RETURNING validation_run_id, validated_at
            """,
            (raw.listing_id, observation_id, VALIDATOR_VERSION,
             _VALIDATION_RESULT_JSON.dump_json(row).decode("utf-8")),
        )
        validation_run_id, validated_at = cur.fetchone()
        row["validation_run_id"] = validation_run_id
        cur.execute(
            """
            INSERT INTO validated_listings
                (listing_id, source_url, retrieved_at, extraction_source, property_type, transaction_type,
                 price_type, total_price_vnd, area_m2, area_basis, price_per_m2_vnd, street, ward,
                 district_raw, frontage_m, road_width_m, legal_status, project_name_raw, project_id,
                 bedrooms, bathrooms, floor, is_valid, validation_flags, validation_status, cohort,
                 eligible_for_training, eligible_for_prediction, validation_run_id,
                 quarantine_adjudication_id)
            VALUES (%(listing_id)s, %(source_url)s, %(retrieved_at)s, %(extraction_source)s,
                    %(property_type)s, %(transaction_type)s, %(price_type)s, %(total_price_vnd)s,
                    %(area_m2)s, %(area_basis)s, %(price_per_m2_vnd)s, %(street)s, %(ward)s,
                    %(district_raw)s, %(frontage_m)s, %(road_width_m)s, %(legal_status)s,
                    %(project_name_raw)s, %(project_id)s, %(bedrooms)s, %(bathrooms)s, %(floor)s,
                    %(is_valid)s, %(validation_flags)s, %(validation_status)s, %(cohort)s,
                    %(eligible_for_training)s, %(eligible_for_prediction)s, %(validation_run_id)s,
                    %(quarantine_adjudication_id)s)
            ON CONFLICT (listing_id) DO UPDATE SET
                -- This list previously omitted retrieved_at,
                -- extraction_source, property_type, transaction_type,
                -- street, ward, district_raw, frontage_m, road_width_m
                -- and legal_status -- a listing whose type/address/legal
                -- status changed on revalidation kept showing its FIRST-
                -- ever value forever in the current projection, even
                -- though extracted_listings and the underlying
                -- observation had the new one.
                retrieved_at = EXCLUDED.retrieved_at,
                extraction_source = EXCLUDED.extraction_source,
                property_type = EXCLUDED.property_type,
                transaction_type = EXCLUDED.transaction_type,
                street = EXCLUDED.street,
                ward = EXCLUDED.ward,
                district_raw = EXCLUDED.district_raw,
                frontage_m = EXCLUDED.frontage_m,
                road_width_m = EXCLUDED.road_width_m,
                legal_status = EXCLUDED.legal_status,
                cohort = EXCLUDED.cohort,
                price_type = EXCLUDED.price_type,
                total_price_vnd = EXCLUDED.total_price_vnd,
                area_m2 = EXCLUDED.area_m2,
                area_basis = EXCLUDED.area_basis,
                price_per_m2_vnd = EXCLUDED.price_per_m2_vnd,
                project_name_raw = EXCLUDED.project_name_raw,
                project_id = EXCLUDED.project_id,
                bedrooms = EXCLUDED.bedrooms,
                bathrooms = EXCLUDED.bathrooms,
                floor = EXCLUDED.floor,
                is_valid = EXCLUDED.is_valid,
                validation_flags = EXCLUDED.validation_flags,
                validation_status = EXCLUDED.validation_status,
                eligible_for_training = EXCLUDED.eligible_for_training,
                eligible_for_prediction = EXCLUDED.eligible_for_prediction,
                validation_run_id = EXCLUDED.validation_run_id,
                quarantine_adjudication_id = EXCLUDED.quarantine_adjudication_id
            """,
            row,
        )
        cur.execute(
            "UPDATE raw_listings SET ingestion_status = 'extracted' WHERE listing_id = %s",
            (raw.listing_id,),
        )
        cur.execute(
            """
            UPDATE validation_errors
            SET superseded_at = %s, superseded_by_run_id = %s
            WHERE listing_id = %s AND superseded_at IS NULL
            """,
            (validated_at, validation_run_id, raw.listing_id),
        )
        for flag in row["validation_flags"]:
            severity = (
                "rejected" if flag in _REJECTED_VALIDATION_FLAGS
                else "needs_review" if flag in _NEEDS_REVIEW_VALIDATION_FLAGS or flag == QUARANTINE_FLAG
                else "info"
            )
            message = f"validate_listing: {flag}"
            reviewer_decision = reviewed_at = None
            if flag == QUARANTINE_FLAG:
                hold = active_quarantine(conn, raw.listing_id)
                if hold is None:
                    raise ValueError(f"Quarantine flag has no review decision: {raw.listing_id}")
                message = f"qa_adjudication {hold['adjudication_id']}: {hold['reason']}"
                reviewer_decision = hold["decision"]
                reviewed_at = hold["reviewed_at"]
            cur.execute(
                """
                INSERT INTO validation_errors
                    (listing_id, rule_id, rule_version, severity, message, validation_run_id, created_at,
                     reviewer_decision, reviewed_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (raw.listing_id, flag, VALIDATOR_VERSION, severity, message,
                 validation_run_id, validated_at, reviewer_decision, reviewed_at),
            )


def run_extraction_for_pending(use_llm: bool = True, limit: int | None = None) -> dict:
    """Extract + validate every raw_listings row not yet successfully
    extracted (ingestion_status != 'extracted'), or previously failed --
    this is the retry path: a row stuck at 'extraction_failed' is picked
    up again next time this runs, not abandoned. Bounded: a row that
    has already failed MAX_EXTRACTION_ATTEMPTS times is skipped rather
    than retried forever -- see extraction_attempt_count.
    """
    conn = connect()
    counts = {"processed": 0, "llm": 0, "deterministic": 0, "failed": 0, "skipped_max_attempts": 0}
    try:
        with conn.cursor() as cur:
            query = (
                "SELECT * FROM raw_listings "
                "WHERE ingestion_status != 'extracted' AND extraction_attempt_count < %s"
            )
            if limit:
                query += f" LIMIT {int(limit)}"
            cur.execute(query, (MAX_EXTRACTION_ATTEMPTS,))
            columns = [desc.name for desc in cur.description]
            rows = [dict(zip(columns, r)) for r in cur.fetchall()]

            cur.execute(
                "SELECT count(*) FROM raw_listings WHERE ingestion_status != 'extracted' AND extraction_attempt_count >= %s",
                (MAX_EXTRACTION_ATTEMPTS,),
            )
            counts["skipped_max_attempts"] = cur.fetchone()[0]

        for row in rows:
            raw = RawListing(
                listing_id=row["listing_id"],
                source=row["source"],
                source_url=row["source_url"],
                retrieved_at=row["retrieved_at"],
                source_category=row["source_category"],
                title_raw=row["title_raw"],
                description_raw=row["description_raw"] or "",
                price_text_raw=row["price_text_raw"],
                area_text_raw=row["area_text_raw"],
                location_text_raw=row["location_text_raw"],
            )
            try:
                extracted = extract_with_run_logging(conn, raw, use_llm=use_llm)
                _persist_extracted(conn, raw, extracted)
                _persist_validated(conn, raw, extracted)
                counts["processed"] += 1
                counts[extracted.extraction_source.value] = counts.get(extracted.extraction_source.value, 0) + 1
            except Exception as exc:  # noqa: BLE001 -- a bad record must not kill the batch
                conn.rollback()  # clear the aborted transaction before the next statement
                with conn.cursor() as cur:
                    # The attempt counter increments ONLY here, on
                    # an actual failure -- previously it incremented
                    # unconditionally before every attempt (success
                    # included) and was never reset, so 3 SUCCESSFUL
                    # extractions across 3 content versions of the same
                    # listing silently used up the whole retry budget,
                    # and a 4th genuinely new version was then skipped as
                    # "max attempts reached" without ever being tried.
                    # Counting failures only (content changes reset this
                    # to 0 in ingest_raw_listing) makes the budget mean
                    # "3 failed attempts against the SAME content", not
                    # "3 extraction runs ever, pass or fail".
                    cur.execute(
                        """
                        UPDATE raw_listings
                        SET ingestion_status = 'extraction_failed',
                            extraction_attempt_count = extraction_attempt_count + 1
                        WHERE listing_id = %s
                        """,
                        (raw.listing_id,),
                    )
                conn.commit()
                counts["failed"] += 1
                print(f"  FAILED {raw.listing_id}: {exc}")
    finally:
        conn.close()
    return counts


def ingest_raw_jsonl(path: str) -> dict:
    conn = connect()
    counts = {"new_or_changed": 0, "unchanged_skipped": 0}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                raw = RawListing.model_validate_json(line)
                if ingest_raw_listing(conn, raw):
                    counts["new_or_changed"] += 1
                else:
                    counts["unchanged_skipped"] += 1
    finally:
        conn.close()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Load a raw JSONL file into raw_listings, idempotently")
    ingest_parser.add_argument("--raw-jsonl", required=True)

    extract_parser = subparsers.add_parser("extract", help="Run extraction+validation for pending raw_listings rows")
    extract_parser.add_argument("--limit", type=int, default=None)
    extract_parser.add_argument("--no-llm", action="store_true")

    args = parser.parse_args()

    if args.command == "ingest":
        counts = ingest_raw_jsonl(args.raw_jsonl)
        print(f"Ingested: {counts['new_or_changed']} new/changed, {counts['unchanged_skipped']} unchanged (skipped)")
    elif args.command == "extract":
        counts = run_extraction_for_pending(use_llm=not args.no_llm, limit=args.limit)
        print(f"Processed: {counts}")


if __name__ == "__main__":
    main()
