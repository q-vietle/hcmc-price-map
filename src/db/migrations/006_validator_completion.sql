-- Migration 006 (T07): training/prediction eligibility + rule-level
-- validation audit trail.
--
-- eligible_for_training / eligible_for_prediction: two DIFFERENT gates
-- computed by src/validation/validate.py, distinct from the existing
-- is_valid/validation_status. Prediction deliberately does not require
-- a price (Agents-plan.md's prediction interface must work for a
-- subject with no ask price at all).
--
-- validation_errors: rule-level audit trail with rule_id/severity,
-- richer than the flat validation_flags text[] array -- each row is one
-- rule firing on one listing, at one point in time, so a later
-- re-validation run under a new rule version doesn't erase the
-- earlier record of what fired before (T07's "cho phep sua co lich su"
-- -- allow edits with history).

ALTER TABLE validated_listings ADD COLUMN IF NOT EXISTS eligible_for_training BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE validated_listings ADD COLUMN IF NOT EXISTS eligible_for_prediction BOOLEAN NOT NULL DEFAULT FALSE;

CREATE TABLE IF NOT EXISTS validation_errors (
    error_id      BIGSERIAL PRIMARY KEY,
    listing_id     TEXT NOT NULL REFERENCES raw_listings(listing_id),
    rule_id         TEXT NOT NULL,
    rule_version      TEXT NOT NULL DEFAULT '1',
    severity           TEXT NOT NULL CHECK (severity IN ('info', 'needs_review', 'rejected')),
    message              TEXT,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    reviewer_decision       TEXT,   -- null until a human reviews it
    reviewed_at               TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_validation_errors_listing_id ON validation_errors (listing_id);
