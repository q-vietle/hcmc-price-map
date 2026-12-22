-- Migration 004 (T04): explicit price/area semantics.
--
-- price_type: what KIND of price this is. Every row is 'asking' today
-- (this project has never collected a transaction or official price) --
-- the column exists so that never silently changes if a different kind
-- of price source is added later.
--
-- area_basis: what area_m2 actually measures (parcel/usable/gross_floor/
-- footprint/unknown). Set from a fixed default per property_type (see
-- src/validation/validate.py) -- a real, documented simplification, not
-- a per-listing extraction, since no source text collected so far
-- states its area type explicitly.

ALTER TABLE validated_listings ADD COLUMN IF NOT EXISTS price_type TEXT
    NOT NULL DEFAULT 'asking' CHECK (price_type IN ('asking', 'transaction', 'official', 'unknown'));
ALTER TABLE validated_listings ADD COLUMN IF NOT EXISTS area_basis TEXT
    NOT NULL DEFAULT 'unknown' CHECK (area_basis IN ('parcel', 'usable', 'gross_floor', 'footprint', 'unknown'));

-- Backfill existing rows using the same default-by-property_type rule
-- as src/validation/validate.py's _area_basis_for() -- kept in sync by
-- hand; if that function's mapping ever changes, this one-time backfill
-- does not retroactively change (documented here, not a live trigger).
UPDATE validated_listings SET area_basis = CASE property_type
    WHEN 'land' THEN 'parcel'
    WHEN 'house' THEN 'gross_floor'
    WHEN 'apartment' THEN 'usable'
    ELSE 'unknown'
END
WHERE area_basis = 'unknown';
