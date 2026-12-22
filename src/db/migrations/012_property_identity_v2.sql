-- Migration 012 (T18/T19): persistent property identity + membership
-- history, and property-level price-event/snapshot lineage.
--
-- Bug this design fixes in the Day 4 file-based resolver
-- (src/entity_resolution/resolve.py's group_properties()): property_id
-- was derived as "prop_" + min(listing_ids in the group) -- if a NEW
-- listing later joins an existing group and sorts alphabetically before
-- the previous minimum, the property_id CHANGES. That is the opposite
-- of "duy tri persistent property ID qua cac lan thu" (T18's explicit
-- requirement). generate_property_id() (src/property_resolution/) never
-- derives an ID from a listing_id -- it's a random, permanent token
-- assigned once and never recomputed.
--
-- Three concepts, same "current projection vs immutable history" split
-- already used for listings/listing_observations/listing_sightings (T03):
--   properties             stable identity (this migration only ADDS
--                           columns to the existing Day-4 table -- its
--                           listing_ids/aggregates stay a CURRENT
--                           projection, refreshed by
--                           src/property_resolution/aggregate.py)
--   property_memberships   one row per (property, listing) assignment
--                           EVER made -- removed_at set (not deleted)
--                           when a review splits a listing back out,
--                           so "was this listing ever grouped here" is
--                           always answerable
--   property_price_events  one row per (property, observation) price
--                           fact -- T19's "giu cac price observations
--                           cau thanh" requirement; property_snapshots
--                           aggregates these over a declared time window
--                           without collapsing the underlying events

ALTER TABLE properties ADD COLUMN IF NOT EXISTS resolution_version TEXT;
ALTER TABLE properties ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT now();
ALTER TABLE properties ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'active'
    CHECK (status IN ('active', 'merged', 'split_away'));
-- A merged-away property's identity must still resolve somewhere --
-- never silently dead-ended for a consumer that cached the old ID.
ALTER TABLE properties ADD COLUMN IF NOT EXISTS merged_into TEXT REFERENCES properties(property_id);

CREATE TABLE IF NOT EXISTS property_memberships (
    membership_id       BIGSERIAL PRIMARY KEY,
    property_id         TEXT NOT NULL REFERENCES properties(property_id),
    listing_id           TEXT NOT NULL REFERENCES raw_listings(listing_id),
    resolution_version    TEXT NOT NULL,
    -- 'high' = matched an existing/new group by score_pair's high-confidence
    -- threshold; 'singleton' = no candidate pair cleared even medium
    -- confidence, resolved alone (not an ambiguous merge -- there was
    -- nothing to merge with); 'manual' = a human/reviewer split or
    -- reassignment, not the automated scorer.
    match_confidence       TEXT NOT NULL CHECK (match_confidence IN ('high', 'singleton', 'manual')),
    evidence                JSONB,
    added_at                TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- NULL = current membership. Set (never deleted) when a review
    -- splits this listing back out -- "co lich su" (T18's requirement),
    -- not a silent removal.
    removed_at               TIMESTAMPTZ,
    removed_reason            TEXT
);
-- A listing can only be a member of ONE property at a time (current
-- memberships only -- a listing that was split out and later reassigned
-- gets a NEW row instead of resurrecting a removed one).
CREATE UNIQUE INDEX IF NOT EXISTS idx_property_memberships_current_listing
    ON property_memberships (listing_id) WHERE removed_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_property_memberships_property
    ON property_memberships (property_id) WHERE removed_at IS NULL;

ALTER TABLE entity_resolution_pairs ADD COLUMN IF NOT EXISTS resolution_version TEXT;
ALTER TABLE entity_resolution_pairs ADD COLUMN IF NOT EXISTS computed_at TIMESTAMPTZ NOT NULL DEFAULT now();

-- T19: one row per (property, observation) price fact -- never
-- collapsed/overwritten, so a time-windowed aggregate can always be
-- recomputed from the observation IDs that fed it.
CREATE TABLE IF NOT EXISTS property_price_events (
    price_event_id       BIGSERIAL PRIMARY KEY,
    property_id           TEXT NOT NULL REFERENCES properties(property_id),
    listing_id             TEXT NOT NULL REFERENCES raw_listings(listing_id),
    observation_id          BIGINT REFERENCES listing_observations(observation_id),
    total_price_vnd           BIGINT,
    area_m2                    DOUBLE PRECISION,
    area_basis                  TEXT NOT NULL DEFAULT 'unknown',
    price_per_m2_vnd              DOUBLE PRECISION,
    event_at                       TIMESTAMPTZ NOT NULL,
    created_at                      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (property_id, listing_id, observation_id)
);
CREATE INDEX IF NOT EXISTS idx_property_price_events_property
    ON property_price_events (property_id, event_at);

-- One row per (property, time window, resolution_version) aggregate --
-- never overwritten; a later recompute with a new version adds a new
-- row rather than replacing history.
CREATE TABLE IF NOT EXISTS property_snapshots (
    snapshot_id       BIGSERIAL PRIMARY KEY,
    property_id        TEXT NOT NULL REFERENCES properties(property_id),
    resolution_version   TEXT NOT NULL,
    window_start          TIMESTAMPTZ NOT NULL,
    window_end             TIMESTAMPTZ NOT NULL,
    -- T19: "giu chung denominator duoc chap nhan; khong tron usable/
    -- gross/parcel de tinh trung vi" -- a snapshot commits to exactly
    -- one area_basis; price events with a different (known) basis are
    -- excluded from ITS aggregate, not silently averaged in. 'unknown'
    -- is itself a valid, distinct basis to aggregate within, never
    -- merged with a known one.
    area_basis              TEXT NOT NULL,
    n_listings                INTEGER NOT NULL,
    n_sources                  INTEGER NOT NULL,
    n_price_events                INTEGER NOT NULL,
    source_price_event_ids          BIGINT[] NOT NULL,
    price_min BIGINT, price_q25 BIGINT, price_median BIGINT, price_q75 BIGINT, price_max BIGINT,
    price_per_m2_median               DOUBLE PRECISION,
    computed_at                         TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_property_snapshots_property
    ON property_snapshots (property_id, window_end);
