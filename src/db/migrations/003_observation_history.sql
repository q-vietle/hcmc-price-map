-- Migration 003 (T03): immutable listing observation history.
--
-- Problem this fixes: ingest_raw_listing() (src/db/pipeline.py) upserts
-- raw_listings directly -- if a listing's price changes between two
-- collection runs, the old price is silently OVERWRITTEN and lost.
-- There has never been a way to see "price A -> price B" for the same
-- listing_id. This migration adds the missing layer without removing
-- raw_listings, which keeps its role as the CURRENT/latest projection
-- (per docs/ARCHITECTURE_DECISIONS.md's distinction between immutable
-- history and an updated current projection -- also the exact
-- distinction T12 will need).
--
-- Three concepts, kept separate on purpose (per the task spec):
--   listings              stable identity, never rewrites content
--   listing_observations  one row per DISTINCT CONTENT VERSION,
--                         immutable once inserted (new content hash =
--                         new row; identical content is NEVER
--                         reinserted)
--   listing_sightings     one row per fetch/check EVENT (cache hit or
--                         real network fetch), always inserted,
--                         pointing at whichever observation matched --
--                         this is what lets "checked at time T, still
--                         showed content X" be recorded without
--                         inflating the observation count
--
-- fetched_at on listing_observations is set ONLY when a genuinely new
-- observation is created (i.e. real new content) -- a cache hit with
-- unchanged content never touches it, satisfying "khong gan thoi diem
-- doc cache la thoi diem vua lay du lieu moi".

CREATE TABLE IF NOT EXISTS listings (
    listing_id      TEXT PRIMARY KEY,
    source          TEXT NOT NULL,
    source_url      TEXT NOT NULL,
    first_seen_at   TIMESTAMPTZ NOT NULL,
    last_seen_at    TIMESTAMPTZ NOT NULL,
    is_demo         BOOLEAN NOT NULL DEFAULT FALSE  -- prepares T06's cohort flag
);

CREATE TABLE IF NOT EXISTS listing_observations (
    observation_id      BIGSERIAL PRIMARY KEY,
    listing_id          TEXT NOT NULL REFERENCES listings(listing_id),
    content_hash         TEXT NOT NULL,
    source_category       TEXT,
    title_raw             TEXT NOT NULL,
    description_raw       TEXT NOT NULL DEFAULT '',
    price_text_raw         TEXT,
    area_text_raw           TEXT,
    location_text_raw       TEXT,
    -- Real network fetch time -- see module docstring above for why
    -- this must never be a cache-read timestamp.
    fetched_at               TIMESTAMPTZ NOT NULL,
    parsed_at                 TIMESTAMPTZ NOT NULL DEFAULT now(),
    published_date              TIMESTAMPTZ,  -- site-stated publish date, if any
    available_at                 TIMESTAMPTZ NOT NULL,
    payload_version                TEXT NOT NULL DEFAULT '1',
    -- 'backfilled_approximate': this observation was reconstructed from
    -- a single legacy snapshot with no real multi-version history --
    -- honestly labeled, never presented as if it were a genuine
    -- multi-observation timeline. See migration data section below.
    time_certainty                   TEXT NOT NULL DEFAULT 'exact'
        CHECK (time_certainty IN ('exact', 'backfilled_approximate')),
    UNIQUE (listing_id, content_hash)
);
CREATE INDEX IF NOT EXISTS idx_listing_observations_listing_id ON listing_observations (listing_id, fetched_at);

CREATE TABLE IF NOT EXISTS listing_sightings (
    sighting_id      BIGSERIAL PRIMARY KEY,
    listing_id        TEXT NOT NULL REFERENCES listings(listing_id),
    observation_id      BIGINT NOT NULL REFERENCES listing_observations(observation_id),
    checked_at            TIMESTAMPTZ NOT NULL,
    was_cache_hit           BOOLEAN NOT NULL,
    fetch_source              TEXT
);
CREATE INDEX IF NOT EXISTS idx_listing_sightings_listing_id ON listing_sightings (listing_id, checked_at);

-- Link extraction to the specific observation it was run against
-- (T08's "extraction result gan voi observation/run" requirement).
-- Nullable: legacy rows extracted before this migration have no
-- observation to point to and are left null, not backfilled with a
-- guess.
ALTER TABLE extracted_listings ADD COLUMN IF NOT EXISTS observation_id BIGINT REFERENCES listing_observations(observation_id);
