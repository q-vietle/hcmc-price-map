"""Append-only QA quarantine decisions, applied to every later validation."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import psycopg
from psycopg.types.json import Jsonb

from src.db.hashing import compute_content_hash
from src.schemas import RawListing

QUARANTINE_FLAG = "qa_classification_quarantine"


def _decision_payload(decision: dict, reviewed_content_hash: str) -> dict:
    version = decision.get("annotation_version", decision.get("version"))
    field_name = decision.get("field_name", decision.get("field"))
    reviewed_at = decision.get("reviewed_at")
    if isinstance(reviewed_at, str):
        reviewed_at = datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
    if not isinstance(reviewed_at, datetime) or reviewed_at.utcoffset() is None:
        raise ValueError("Quarantine reviewed_at must be a timezone-aware timestamp")
    if decision.get("decision") != "quarantine":
        raise ValueError("Only quarantine decisions are supported; release must be explicit")
    payload = {
        "listing_id": decision.get("listing_id"),
        "reviewed_content_hash": reviewed_content_hash,
        "annotation_version": version,
        "field_name": field_name,
        "decision": "quarantine",
        "reason": decision.get("reason"),
        "reviewer": decision.get("reviewer"),
        "reviewed_at": reviewed_at.astimezone(timezone.utc),
        "gold_value": decision.get("gold_value"),
        "extracted_value": decision.get("extracted_value"),
        "evidence": decision.get("evidence"),
        "resolution_notes": decision.get("resolution_notes"),
    }
    for key in (
        "listing_id", "reviewed_content_hash", "annotation_version", "field_name",
        "reason", "reviewer", "resolution_notes",
    ):
        if not isinstance(payload[key], str) or not payload[key].strip():
            raise ValueError(f"Quarantine requires nonempty {key}")
    if payload["evidence"] is None:
        raise ValueError("Quarantine requires evidence")
    identity = json.dumps([version, payload["listing_id"], field_name], ensure_ascii=True)
    payload["decision_key"] = decision.get("decision_key") or (
        "qa_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()
    )
    return payload


def record_quarantine(conn: psycopg.Connection, decision: dict, reviewed_content_hash: str) -> int:
    """Insert or verify an identical decision, under the current raw-row lock.

    The caller owns the transaction and must persist the held validation in
    the same transaction. Neither this function nor apply_quarantine commits.
    """
    payload = _decision_payload(decision, reviewed_content_hash)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT to_jsonb(r) FROM raw_listings r WHERE listing_id = %s FOR UPDATE",
            (payload["listing_id"],),
        )
        result = cur.fetchone()
        if result is None:
            raise ValueError(f"Listing has not been ingested: {payload['listing_id']}")
        current_raw = RawListing.model_validate(result[0])
        if compute_content_hash(current_raw) != reviewed_content_hash:
            raise ValueError(f"Listing content changed before quarantine: {payload['listing_id']}")
        columns = tuple(payload)
        parameters = {
            key: Jsonb(value) if key in {"gold_value", "extracted_value", "evidence"} and value is not None else value
            for key, value in payload.items()
        }
        cur.execute(
            f"""INSERT INTO qa_adjudications ({', '.join(columns)})
                VALUES ({', '.join('%(' + column + ')s' for column in columns)})
                ON CONFLICT DO NOTHING RETURNING adjudication_id""",
            parameters,
        )
        inserted = cur.fetchone()
        if inserted is not None:
            return inserted[0]
        cur.execute(
            f"""SELECT adjudication_id, {', '.join(columns)} FROM qa_adjudications
                WHERE decision_key = %s OR
                    (annotation_version = %s AND listing_id = %s AND field_name = %s)""",
            (payload["decision_key"], payload["annotation_version"], payload["listing_id"], payload["field_name"]),
        )
        matches = cur.fetchall()
        if len(matches) != 1 or dict(zip(columns, matches[0][1:])) != payload:
            raise ValueError(f"Quarantine decision conflicts with an immutable review: {payload['decision_key']}")
        return matches[0][0]


def active_quarantine(conn: psycopg.Connection, listing_id: str) -> dict | None:
    """Return the listing-wide hold; content changes never imply release."""
    with conn.cursor() as cur:
        cur.execute(
            """SELECT to_jsonb(q) FROM qa_adjudications q
               WHERE listing_id = %s ORDER BY adjudication_id DESC LIMIT 1""",
            (listing_id,),
        )
        result = cur.fetchone()
    return result[0] if result else None


def apply_quarantine(conn: psycopg.Connection, row: dict) -> None:
    """Apply the durable hold before recording the validation snapshot."""
    hold = active_quarantine(conn, row["listing_id"])
    row["quarantine_adjudication_id"] = hold["adjudication_id"] if hold else None
    if hold is None:
        return
    row["is_valid"] = False
    row["validation_status"] = "needs_review"
    row["eligible_for_training"] = False
    row["eligible_for_prediction"] = False
    row["validation_flags"] = list(dict.fromkeys([*row["validation_flags"], QUARANTINE_FLAG]))
