-- Migration 017 (T21): feature snapshots -- one immutable row per
-- (property, as-of time t0, feature_set_version).
--
-- Same "never overwritten" principle as property_snapshots (T19) and
-- property_geocodes (T20): a feature snapshot is a FACT about what was
-- computable as of t0, frozen at insert time. Recomputing under a new
-- feature_set_version, or for a different t0, adds a new row -- it
-- never edits or replaces an existing one, so "did changing a source
-- version after t0 alter a past snapshot" is always answerable as "no"
-- by construction (T21's own acceptance criterion).
CREATE TABLE IF NOT EXISTS feature_snapshots (
    snapshot_id           BIGSERIAL PRIMARY KEY,
    property_id           TEXT NOT NULL REFERENCES properties(property_id),
    t0                    TIMESTAMPTZ NOT NULL,
    feature_set_version   TEXT NOT NULL,
    -- feature_id -> value, ONLY for features that resolved. A feature
    -- absent here MUST have a matching key in missing_reasons -- never
    -- silently absent from both (src/features/build.py enforces this).
    values                JSONB NOT NULL,
    -- feature_id -> reason string (e.g. 'missing_area',
    -- 'not_applicable_for_property_type', 'no_geocode_as_of_t0') for
    -- every feature that did NOT resolve.
    missing_reasons       JSONB NOT NULL,
    -- Which underlying versions/evidence fed this snapshot: member
    -- listing_ids as of t0, the validation_run chosen per listing, the
    -- geocode_version used -- lets a snapshot be audited or
    -- reconstructed without re-deriving "what did as-of t0 mean".
    source_versions       JSONB NOT NULL,
    computed_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_feature_snapshots_property
    ON feature_snapshots (property_id, t0 DESC);
