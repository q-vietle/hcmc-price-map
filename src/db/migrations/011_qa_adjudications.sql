-- T09: durable, append-only review decisions. No implicit release on a
-- newer observation or validation; a release workflow requires a new design.
CREATE TABLE IF NOT EXISTS qa_adjudications (
    adjudication_id BIGSERIAL PRIMARY KEY,
    decision_key TEXT NOT NULL UNIQUE,
    listing_id TEXT NOT NULL REFERENCES raw_listings(listing_id),
    reviewed_content_hash TEXT NOT NULL,
    annotation_version TEXT NOT NULL,
    field_name TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision = 'quarantine'),
    reason TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    reviewed_at TIMESTAMPTZ NOT NULL,
    gold_value JSONB,
    extracted_value JSONB,
    evidence JSONB NOT NULL,
    resolution_notes TEXT NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (annotation_version, listing_id, field_name)
);

CREATE INDEX IF NOT EXISTS idx_qa_adjudications_listing
    ON qa_adjudications (listing_id, adjudication_id);

ALTER TABLE validated_listings ADD COLUMN IF NOT EXISTS quarantine_adjudication_id BIGINT
    REFERENCES qa_adjudications(adjudication_id);

-- The application only inserts decisions and rejects changed payloads for
-- an existing decision key. Old validation_errors remain superseded history.
