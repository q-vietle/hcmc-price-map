-- Migration 020 (T22b): real amenity/POI data from OpenStreetMap
-- (Overpass API) -- schools, hospitals, markets, parks.
--
-- Versioned, immutable snapshot per fetch -- same discipline as
-- property_geocodes (T20): a POI's coordinates/name are frozen at the
-- `poi_version` they were fetched under; a later re-fetch (OSM data
-- changes over time) adds a NEW version rather than overwriting, so
-- "what did AMN01 see as of feature_snapshot X" stays reconstructible.
CREATE TABLE IF NOT EXISTS external_pois (
    poi_id           BIGSERIAL PRIMARY KEY,
    poi_version      TEXT NOT NULL,
    category         TEXT NOT NULL CHECK (category IN ('school', 'hospital', 'market', 'park')),
    osm_id           BIGINT NOT NULL,
    name             TEXT,
    latitude         DOUBLE PRECISION NOT NULL,
    longitude        DOUBLE PRECISION NOT NULL,
    fetched_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_external_pois_version_category
    ON external_pois (poi_version, category);
