-- Migration 009 (T04-R1): area_basis moves from a validated_listings-only
-- default (migration 004, keyed purely off property_type) to a real
-- per-listing fact captured at the EXTRACTED layer, evidence-backed by
-- a phrase match in the listing's own text (see
-- src/extraction/deterministic.py's classify_area_basis(), applied as
-- an unconditional override -- src/extraction/__init__.py's
-- apply_deterministic_area_basis()). NULL here means "the text never
-- stated its area type" -- validate_listing() resolves that to
-- AreaBasis.UNKNOWN, never back-filled with a property_type guess.
--
-- Deliberately NO 'unknown' value in the CHECK below: at the EXTRACTED
-- layer, "not stated" is NULL (consistent with every other optional
-- extracted field), not the string 'unknown' -- 'unknown' is a
-- validated_listings-only resolved value (see migration 004).
ALTER TABLE extracted_listings ADD COLUMN IF NOT EXISTS area_basis TEXT
    CHECK (area_basis IN ('parcel', 'usable', 'gross_floor', 'footprint'));
