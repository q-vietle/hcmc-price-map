-- Migration 021 (T23): real official-document ingestion.
--
-- First document: HCMC's official land price table, Nghị quyết số
-- 87/2025/NQ-HĐND (HCMC People's Council, 2025-12-26, effective
-- 2026-01-01) -- a legal/administrative document, NOT subject to
-- copyright under Vietnamese IP law (Luật Sở hữu trí tuệ, Điều 15
-- excludes "văn bản quy phạm pháp luật, văn bản hành chính" from
-- copyright protection), fetched from the official Government Portal
-- CDN (xdcs.cdnchinhphu.vn) -- see docs/T23_DOCUMENT_INGESTION_REPORT.md
-- for the full usage-rights basis and scope decision.
--
-- Same "immutable, versioned, never silently guessed" discipline as
-- every other *_snapshots/external_* table in this project: a page's
-- raw text is stored once per document_id and never edited; a
-- re-fetch of a revised document gets a NEW document_id, never an
-- overwrite of an existing one's pages/rows.
CREATE TABLE IF NOT EXISTS reference_documents (
    document_id         TEXT PRIMARY KEY,
    document_type        TEXT NOT NULL CHECK (document_type IN ('official_land_price_table')),
    title                  TEXT NOT NULL,
    source_url              TEXT NOT NULL,
    file_sha256               TEXT NOT NULL,
    n_pages                    INTEGER NOT NULL,
    published_at                DATE,
    effective_at                 DATE,
    retrieved_at                  TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- Why this document is usable as project data without a separate
    -- license grant -- e.g. 'official_government_legal_document_not_copyrightable'.
    verification_level              TEXT NOT NULL,
    license_basis                     TEXT NOT NULL
);

-- One row per PDF page, T23's own explicit requirement ("loai bo viec
-- coi 8.000 ky tu dau la toan bo tai lieu; ghi trang/phan da xu ly") --
-- every page of the source document gets a row and an honest
-- processing_status, never silently skipped.
CREATE TABLE IF NOT EXISTS reference_document_pages (
    document_id      TEXT NOT NULL REFERENCES reference_documents(document_id),
    page_number        INTEGER NOT NULL,
    section_label        TEXT,
    -- 'processed'    -- a row-level parser ran on this page (see official_land_prices)
    -- 'out_of_scope' -- readable, but outside this project's own established
    --                   geographic scope (traditional pre-2025-merger HCMC only --
    --                   same boundary already used by src/geospatial/osm_pois.py)
    -- 'unprocessed'  -- in scope, but no parser has run on it yet (never silently
    --                   treated as "document contains no information here")
    processing_status     TEXT NOT NULL CHECK (processing_status IN ('processed', 'out_of_scope', 'unprocessed')),
    raw_text                 TEXT NOT NULL,
    PRIMARY KEY (document_id, page_number)
);
CREATE INDEX IF NOT EXISTS idx_reference_document_pages_status
    ON reference_document_pages (document_id, processing_status);

-- Parsed rows from the street-level land price tables (Phụ lục II of
-- the land price table document -- see report for why III/IV are out
-- of scope). location_raw is intentionally NOT decomposed into
-- separate street/segment-from/segment-to fields -- the source PDF's
-- table layout wraps long street names across multiple physical text
-- lines in a way that cannot be split reliably without guessing (see
-- report section 2); keeping the combined raw text is honest evidence,
-- a wrong 3-way split would not be.
CREATE TABLE IF NOT EXISTS official_land_prices (
    price_id                   BIGSERIAL PRIMARY KEY,
    document_id                  TEXT NOT NULL,
    page_number                    INTEGER NOT NULL,
    row_stt                          INTEGER,
    ward_raw                          TEXT NOT NULL,
    location_raw                       TEXT NOT NULL,
    price_residential_thousand_vnd_per_m2   BIGINT,
    price_commercial_thousand_vnd_per_m2      BIGINT,
    price_production_thousand_vnd_per_m2        BIGINT,
    extracted_at                                   TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (document_id, page_number) REFERENCES reference_document_pages(document_id, page_number)
);
CREATE INDEX IF NOT EXISTS idx_official_land_prices_ward
    ON official_land_prices (document_id, ward_raw);
