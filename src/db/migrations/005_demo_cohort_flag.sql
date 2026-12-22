-- Migration 005 (T06): explicit real/demo/synthetic/test cohort flag.
--
-- Before this: the 3 "demo" rows created while building src/db/pipeline.py
-- were only identifiable by convention (listing_id LIKE 'demo_%' or
-- source = 'demo') -- no queryable column said so. listings.is_demo
-- (T03, migration 003) already exists for the identity table; this
-- extends the same flag to raw_listings and validated_listings so any
-- query against those tables (training, comparables, market stats, map
-- export) can filter it in one place.

ALTER TABLE raw_listings ADD COLUMN IF NOT EXISTS cohort TEXT
    NOT NULL DEFAULT 'real' CHECK (cohort IN ('real', 'demo', 'synthetic', 'test'));
ALTER TABLE validated_listings ADD COLUMN IF NOT EXISTS cohort TEXT
    NOT NULL DEFAULT 'real' CHECK (cohort IN ('real', 'demo', 'synthetic', 'test'));

-- Backfill: anything already flagged is_demo in `listings`, or matching
-- the naming convention used before this migration existed, is 'demo'.
UPDATE raw_listings SET cohort = 'demo'
WHERE listing_id LIKE 'demo_%' OR source IN ('demo', 'test');
UPDATE validated_listings SET cohort = 'demo'
WHERE listing_id LIKE 'demo_%'
   OR listing_id IN (SELECT listing_id FROM raw_listings WHERE cohort = 'demo');

CREATE INDEX IF NOT EXISTS idx_raw_listings_cohort ON raw_listings (cohort);
CREATE INDEX IF NOT EXISTS idx_validated_listings_cohort ON validated_listings (cohort);
