-- Migration 010 (T07-R1): retain validation results and every rule firing.
-- Additive and repeatable. Legacy rows have unknown run/observation lineage;
-- leave their new links NULL rather than assigning today's observation.

CREATE TABLE IF NOT EXISTS validation_runs (
    validation_run_id BIGSERIAL PRIMARY KEY,
    listing_id TEXT NOT NULL REFERENCES raw_listings(listing_id),
    observation_id BIGINT REFERENCES listing_observations(observation_id),
    validator_version TEXT NOT NULL,
    validated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    validation_result JSONB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_validation_runs_listing_id
    ON validation_runs (listing_id, validation_run_id);
CREATE INDEX IF NOT EXISTS idx_validation_runs_observation_id
    ON validation_runs (observation_id);

ALTER TABLE validated_listings ADD COLUMN IF NOT EXISTS validation_run_id BIGINT
    REFERENCES validation_runs(validation_run_id);
ALTER TABLE validation_errors ADD COLUMN IF NOT EXISTS validation_run_id BIGINT
    REFERENCES validation_runs(validation_run_id);
ALTER TABLE validation_errors ADD COLUMN IF NOT EXISTS superseded_at TIMESTAMPTZ;
ALTER TABLE validation_errors ADD COLUMN IF NOT EXISTS superseded_by_run_id BIGINT
    REFERENCES validation_runs(validation_run_id);

CREATE INDEX IF NOT EXISTS idx_validation_errors_current
    ON validation_errors (listing_id) WHERE superseded_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_validation_errors_run_id
    ON validation_errors (validation_run_id);

-- Current errors: superseded_at IS NULL. NULL reviewer_decision alone is
-- insufficient because superseded errors can remain unreviewed forever.
-- Existing errors are retained as-is until the next successful validation
-- supersedes them together; their original run cannot be reconstructed.
