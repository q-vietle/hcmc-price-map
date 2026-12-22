-- Migration 016 (T20): DB-native, versioned geocode history.
--
-- Bug this fixes: src/run_geocoding.py (Day 5) is file-based
-- (data/interim/property_level.parquet), one-shot, and its
-- _canonical_listing_id() assumes property_id = "prop_" + a listing_id
-- -- the EXACT unstable-ID scheme T18 (migration 012) replaced with a
-- random permanent token. That script cannot run correctly against the
-- current property_memberships-based identity at all. Nor does the
-- file-based path persist ANY history -- `properties.latitude/
-- longitude/geo_precision/geocode_source` (migration 001) is a
-- CURRENT-projection-only set of columns, so T20's own requirement
-- ("luu query, provider, ket qua, thoi diem, precision, uncertainty va
-- evidence matching") has nowhere to live.
--
-- Same "current projection vs immutable history" split as
-- listings/listing_observations (T03) and properties/property_memberships
-- (T18): `properties`'s lat/lon/precision columns stay the CURRENT
-- projection (refreshed by src/geospatial/geocode_db.py after every
-- geocode), `property_geocodes` is the never-overwritten history of
-- every attempt.
CREATE TABLE IF NOT EXISTS property_geocodes (
    geocode_id          BIGSERIAL PRIMARY KEY,
    property_id         TEXT NOT NULL REFERENCES properties(property_id),
    geocode_version     TEXT NOT NULL,
    provider            TEXT NOT NULL,
    -- The exact text sent to the provider -- lets a result be
    -- reproduced or disputed later without guessing what was queried.
    query_text          TEXT NOT NULL,
    -- Which crosswalk (src/geospatial/address_crosswalk.py) produced
    -- the district text folded into query_text, if any -- NULL when the
    -- query didn't need normalization (e.g. district_raw already
    -- matched a known unit, or the query only used street/ward).
    crosswalk_version   TEXT,
    latitude            DOUBLE PRECISION,
    longitude           DOUBLE PRECISION,
    -- 'EXACT' intentionally never produced by this pipeline -- see
    -- src/geospatial/geocode.py's module docstring; kept in the same
    -- CHECK as `properties.geo_precision` (migration 001) only so a
    -- future manual-coordinate entry (T20's own requirement: "toa do
    -- nhan thu cong cung can nguon va do chinh xac") has somewhere
    -- valid to record EXACT with its own source noted in `evidence`.
    geo_precision       TEXT NOT NULL CHECK (geo_precision IN ('EXACT', 'STREET', 'WARD', 'DISTRICT', 'UNKNOWN')),
    -- Raw provider response fields kept for audit -- display_name,
    -- osm_type/osm_id, importance, bounding box, etc. Never trusted as
    -- a precision signal (geo_precision is decided by which QUERY TIER
    -- resolved, not by anything in here) -- see geocode.py's docstring.
    evidence            JSONB,
    computed_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_property_geocodes_property
    ON property_geocodes (property_id, computed_at DESC);
