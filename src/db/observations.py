"""Immutable listing observation history.

record_observation() is the one place that decides "is this new
content, or the same content seen again?" -- everything else (ingest,
backfill) calls through it rather than touching listing_observations/
listing_sightings directly, so the content-hash dedup rule lives in
exactly one place.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import psycopg

from src.db.cohort import infer_cohort
from src.db.hashing import compute_content_hash
from src.schemas import Cohort, RawListing


@dataclass(frozen=True)
class ObservationResult:
    observation_id: int
    is_new_observation: bool  # False = identical content already existed; this was a sighting only


def record_observation(
    conn: psycopg.Connection,
    raw: RawListing,
    fetched_at: datetime,
    was_cache_hit: bool,
    fetch_source: str | None = None,
    payload_version: str = "1",
) -> ObservationResult:
    """Record one fetch/check event for a listing.

    - Ensures a `listings` identity row exists (creates it on first
      sight; otherwise just advances last_seen_at).
    - Creates a NEW `listing_observations` row only if this content
      (by content_hash) has never been seen for this listing_id before
      -- fetched_at is only ever set on that new-observation path, so a
      cache hit or an unchanged re-fetch can never masquerade as a
      fresh network fetch.
    - ALWAYS creates a `listing_sightings` row, whether the content was
      new or not -- this is what lets "checked at time T, content
      unchanged" be recorded without inflating the observation count.
    """
    content_hash = compute_content_hash(raw)

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO listings (listing_id, source, source_url, first_seen_at, last_seen_at, is_demo)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (listing_id) DO UPDATE SET last_seen_at = GREATEST(listings.last_seen_at, EXCLUDED.last_seen_at)
            """,
            (raw.listing_id, raw.source, raw.source_url, fetched_at, fetched_at, infer_cohort(raw) != Cohort.REAL),
        )

        cur.execute(
            "SELECT observation_id FROM listing_observations WHERE listing_id = %s AND content_hash = %s",
            (raw.listing_id, content_hash),
        )
        existing = cur.fetchone()

        if existing is not None:
            observation_id = existing[0]
            is_new = False
        else:
            cur.execute(
                """
                INSERT INTO listing_observations
                    (listing_id, content_hash, source_category, title_raw, description_raw,
                     price_text_raw, area_text_raw, location_text_raw, fetched_at, available_at, payload_version)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING observation_id
                """,
                (
                    raw.listing_id, content_hash, raw.source_category, raw.title_raw, raw.description_raw,
                    raw.price_text_raw, raw.area_text_raw, raw.location_text_raw, fetched_at, fetched_at,
                    payload_version,
                ),
            )
            observation_id = cur.fetchone()[0]
            is_new = True

        cur.execute(
            """
            INSERT INTO listing_sightings (listing_id, observation_id, checked_at, was_cache_hit, fetch_source)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (raw.listing_id, observation_id, fetched_at, was_cache_hit, fetch_source),
        )

    conn.commit()
    return ObservationResult(observation_id=observation_id, is_new_observation=is_new)
