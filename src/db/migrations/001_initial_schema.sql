-- HCMC Land Value Intelligence -- PostgreSQL + PostGIS schema.
--
-- Mirrors the existing Pydantic layers (src/schemas.py) and pipeline
-- outputs (parquet/JSONL) as tables -- this is a migration target for
-- data the Python pipeline already produces, not a redesign of it.
-- The pipeline's own validation/derivation logic (deterministic
-- price/area, never trusting an LLM with arithmetic, "never mix
-- property types") is unchanged; only the storage layer is new.
--
-- New in this schema (not in the file-based pipeline before this):
-- `documents`, for reports/PDFs/project websites -- a genuinely
-- different shape of source than a listing (arbitrary length, no fixed
-- field set), given its own table rather than forced into the listing
-- schema. No chunking/embedding columns -- retrieval/RAG was explicitly
-- ruled out; this table exists to store and structurally extract from
-- documents, the same discipline already applied to listings, not to
-- serve similarity search.

CREATE EXTENSION IF NOT EXISTS postgis;

-- ---------------------------------------------------------------
-- Listing pipeline (Days 1-4)
-- ---------------------------------------------------------------

CREATE TABLE IF NOT EXISTS raw_listings (
    listing_id          TEXT PRIMARY KEY,
    source              TEXT NOT NULL,
    source_url          TEXT NOT NULL,
    retrieved_at        TIMESTAMPTZ NOT NULL,
    source_category     TEXT,
    title_raw           TEXT NOT NULL,
    description_raw     TEXT NOT NULL DEFAULT '',
    price_text_raw      TEXT,
    area_text_raw       TEXT,
    location_text_raw   TEXT
);

CREATE TABLE IF NOT EXISTS extracted_listings (
    listing_id                              TEXT PRIMARY KEY REFERENCES raw_listings(listing_id),
    extraction_source                       TEXT NOT NULL CHECK (extraction_source IN ('deterministic', 'llm', 'manual')),
    property_type                           TEXT CHECK (property_type IN ('land', 'house', 'apartment', 'other')),
    transaction_type                        TEXT CHECK (transaction_type IN ('sale', 'rent')),
    transaction_type_overridden_by_category BOOLEAN NOT NULL DEFAULT FALSE,
    total_price_vnd                         BIGINT,
    price_per_m2_quoted_vnd                 BIGINT,
    area_m2                                 DOUBLE PRECISION,
    street                                  TEXT,
    ward                                    TEXT,
    district_raw                            TEXT,
    frontage_m                              DOUBLE PRECISION,
    road_width_m                            DOUBLE PRECISION,
    legal_status                            TEXT,
    address_raw                             TEXT
);

CREATE TABLE IF NOT EXISTS validated_listings (
    listing_id          TEXT PRIMARY KEY REFERENCES raw_listings(listing_id),
    source_url          TEXT NOT NULL,
    retrieved_at        TIMESTAMPTZ NOT NULL,
    extraction_source   TEXT NOT NULL,
    property_type       TEXT,
    transaction_type    TEXT,
    total_price_vnd     BIGINT,
    area_m2             DOUBLE PRECISION,
    price_per_m2_vnd    DOUBLE PRECISION,
    street              TEXT,
    ward                TEXT,
    district_raw        TEXT,
    frontage_m          DOUBLE PRECISION,
    road_width_m        DOUBLE PRECISION,
    legal_status        TEXT,
    is_valid            BOOLEAN NOT NULL,
    validation_flags    TEXT[] NOT NULL DEFAULT '{}',
    property_id         TEXT  -- FK to properties.property_id, added below (nullable: not every listing resolves)
);

CREATE TABLE IF NOT EXISTS entity_resolution_pairs (
    id                  BIGSERIAL PRIMARY KEY,
    listing_id_a        TEXT NOT NULL REFERENCES raw_listings(listing_id),
    listing_id_b        TEXT NOT NULL REFERENCES raw_listings(listing_id),
    location_agreement  DOUBLE PRECISION NOT NULL,
    area_similarity     DOUBLE PRECISION NOT NULL,
    price_similarity    DOUBLE PRECISION NOT NULL,
    text_similarity     DOUBLE PRECISION NOT NULL,
    score               DOUBLE PRECISION NOT NULL,
    confidence          TEXT NOT NULL CHECK (confidence IN ('high', 'medium', 'low')),
    merged              BOOLEAN NOT NULL
);

-- ---------------------------------------------------------------
-- Property-level (Day 4 aggregation + Day 5 geocoding)
-- ---------------------------------------------------------------

CREATE TABLE IF NOT EXISTS properties (
    property_id              TEXT PRIMARY KEY,
    property_type            TEXT CHECK (property_type IN ('land', 'house', 'apartment', 'other')),
    listing_ids               TEXT[] NOT NULL DEFAULT '{}',
    n_sources                 INTEGER NOT NULL CHECK (n_sources >= 0),
    ward                       TEXT,
    street                     TEXT,
    district_raw               TEXT,
    area_m2                    DOUBLE PRECISION,
    price_min                  DOUBLE PRECISION,
    price_q25                  DOUBLE PRECISION,
    price_median                DOUBLE PRECISION,
    price_q75                  DOUBLE PRECISION,
    price_max                  DOUBLE PRECISION,
    price_per_m2_median         DOUBLE PRECISION,
    latitude                   DOUBLE PRECISION,
    longitude                  DOUBLE PRECISION,
    -- Generated from lat/lon (nullable: only populated once geocoded).
    -- Geography, not geometry -- distances in meters via ST_Distance
    -- without a manual projection, matching src/geospatial/metro.py's
    -- haversine great-circle distance already used in Python.
    geom                       GEOGRAPHY(POINT, 4326)
        GENERATED ALWAYS AS (
            CASE WHEN latitude IS NOT NULL AND longitude IS NOT NULL
                 THEN ST_SetSRID(ST_MakePoint(longitude, latitude), 4326)::geography
                 ELSE NULL END
        ) STORED,
    geo_precision              TEXT CHECK (geo_precision IN ('EXACT', 'STREET', 'WARD', 'DISTRICT', 'UNKNOWN')),
    geocode_source              TEXT,
    nearest_metro_station        TEXT,
    distance_to_metro_km         DOUBLE PRECISION,
    h3_cell                     TEXT
);

ALTER TABLE validated_listings
    DROP CONSTRAINT IF EXISTS validated_listings_property_id_fkey;
ALTER TABLE validated_listings
    ADD CONSTRAINT validated_listings_property_id_fkey
    FOREIGN KEY (property_id) REFERENCES properties(property_id);

CREATE INDEX IF NOT EXISTS idx_properties_geom ON properties USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_properties_type ON properties (property_type);
CREATE INDEX IF NOT EXISTS idx_properties_h3_cell ON properties (h3_cell);

-- ---------------------------------------------------------------
-- Aggregation / modeling outputs (Day 5-6)
-- ---------------------------------------------------------------

-- property_type is part of the primary key deliberately -- never mixed
-- (see src/geospatial/h3_grid.py's module docstring for the real bug
-- this guards against: an earlier version blended property types into
-- one median per cell before this was caught).
CREATE TABLE IF NOT EXISTS h3_cell_aggregates (
    h3_cell               TEXT NOT NULL,
    property_type         TEXT NOT NULL CHECK (property_type IN ('land', 'house', 'apartment', 'other')),
    median_price_per_m2   DOUBLE PRECISION NOT NULL,
    price_per_m2_q25      DOUBLE PRECISION NOT NULL,
    price_per_m2_q75      DOUBLE PRECISION NOT NULL,
    n_properties          INTEGER NOT NULL,
    PRIMARY KEY (h3_cell, property_type)
);

CREATE TABLE IF NOT EXISTS spatial_surface (
    h3_cell                    TEXT NOT NULL,
    property_type              TEXT NOT NULL CHECK (property_type IN ('land', 'house', 'apartment', 'other')),
    fair_median_price_per_m2    DOUBLE PRECISION NOT NULL,
    fair_price_per_m2_q25       DOUBLE PRECISION NOT NULL,
    fair_price_per_m2_q75       DOUBLE PRECISION NOT NULL,
    n_properties                INTEGER NOT NULL,
    PRIMARY KEY (h3_cell, property_type)
);

CREATE TABLE IF NOT EXISTS model_predictions (
    property_id                    TEXT PRIMARY KEY REFERENCES properties(property_id),
    property_type                   TEXT NOT NULL,
    district                        TEXT,
    latitude                        DOUBLE PRECISION,
    longitude                       DOUBLE PRECISION,
    h3_cell                         TEXT,
    observed_log_price_per_m2        DOUBLE PRECISION NOT NULL,
    structured_log_price_per_m2      DOUBLE PRECISION NOT NULL,
    spatial_residual_adjustment      DOUBLE PRECISION NOT NULL,
    fair_log_price_per_m2            DOUBLE PRECISION NOT NULL,
    observed_price_per_m2            DOUBLE PRECISION NOT NULL,
    structured_price_per_m2          DOUBLE PRECISION NOT NULL,
    fair_price_per_m2                DOUBLE PRECISION NOT NULL,
    model_used                       TEXT NOT NULL
);

-- ---------------------------------------------------------------
-- Documents: reports, PDFs, project websites -- NEW, not in the
-- file-based pipeline. Deliberately its own table, not shoehorned
-- into the listing schema: a document has no fixed field set the way
-- a listing does (property_type/price/area), so extracted_fields is
-- JSONB rather than a rigid set of columns. Still governed by the same
-- rule as everything else in this project: an extractor may only
-- populate what's explicitly stated in the source text, never invent.
-- ---------------------------------------------------------------

CREATE TABLE IF NOT EXISTS documents (
    document_id         TEXT PRIMARY KEY,
    source_type         TEXT NOT NULL CHECK (source_type IN ('report', 'pdf', 'project_website')),
    source_url          TEXT,
    file_path            TEXT,
    title                TEXT,
    retrieved_at         TIMESTAMPTZ NOT NULL,
    raw_text             TEXT NOT NULL,
    extraction_source    TEXT CHECK (extraction_source IN ('deterministic', 'llm', 'manual')),
    extracted_fields     JSONB,
    -- Optional link to a property this document describes (e.g. a
    -- project brochure for a specific development) -- nullable, since
    -- most documents (general market reports) describe no single
    -- property.
    property_id          TEXT REFERENCES properties(property_id)
);

CREATE INDEX IF NOT EXISTS idx_documents_source_type ON documents (source_type);
CREATE INDEX IF NOT EXISTS idx_documents_property_id ON documents (property_id);
CREATE INDEX IF NOT EXISTS idx_documents_extracted_fields ON documents USING GIN (extracted_fields);
