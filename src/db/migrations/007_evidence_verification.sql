-- Migration 007 (T08): evidence span verification results.
ALTER TABLE extracted_listings ADD COLUMN IF NOT EXISTS evidence_verified JSONB;
ALTER TABLE raw_listings ADD COLUMN IF NOT EXISTS extraction_attempt_count INTEGER NOT NULL DEFAULT 0;
