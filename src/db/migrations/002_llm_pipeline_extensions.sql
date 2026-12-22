-- Migration 002: raw -> LLM extraction -> validated -> analytics
-- pipeline upgrades. Purely additive (ADD COLUMN IF NOT EXISTS / CREATE
-- TABLE IF NOT EXISTS) -- safe to run against the live database created
-- by 001_initial_schema.sql without dropping or losing anything already
-- migrated.
--
-- What this adds, and why (see docs/METHODOLOGY.md's pipeline-upgrade
-- section for the full account):
--   1. content_hash + ingestion_status on raw_listings/documents --
--      idempotent re-ingestion (a re-scraped page with unchanged
--      content shouldn't trigger a new extraction run) and retryable
--      failure tracking.
--   2. extraction_runs -- one row per extraction ATTEMPT (not just
--      successes), recording which model/prompt version ran when, so
--      results are reproducible/auditable and failures are retryable
--      rather than silently lost.
--   3. evidence JSONB on extracted_listings -- per-field evidence
--      snippet from the source text, alongside the existing flat
--      columns (a relational schema stays cleaner than fully nesting
--      every field as {value, evidence}, per the task's own allowance).
--   4. validation_status on validated_listings -- valid/needs_review/
--      rejected, richer than the existing boolean is_valid (kept
--      as-is; validation_flags stays the detailed reason list).
--   5. projects + project_aliases -- a NEW entity-resolution axis for
--      project NAMES ("The Prive" / "THE PRIVE" / "Prive Q2"), distinct
--      from src/entity_resolution/'s existing listing-duplicate
--      resolution, which merges listings believed to describe the same
--      PHYSICAL property, not the same named development. Both can be
--      true at once for a listing (it belongs to one property AND one
--      project), so both are kept.

-- ---------------------------------------------------------------
-- 1. Idempotent ingestion + retry tracking
-- ---------------------------------------------------------------

ALTER TABLE raw_listings ADD COLUMN IF NOT EXISTS content_hash TEXT;
ALTER TABLE raw_listings ADD COLUMN IF NOT EXISTS ingestion_status TEXT
    NOT NULL DEFAULT 'ingested'
    CHECK (ingestion_status IN ('ingested', 'extraction_pending', 'extraction_failed', 'extracted'));

ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash TEXT;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS ingestion_status TEXT
    NOT NULL DEFAULT 'ingested'
    CHECK (ingestion_status IN ('ingested', 'extraction_pending', 'extraction_failed', 'extracted'));

CREATE INDEX IF NOT EXISTS idx_raw_listings_content_hash ON raw_listings (content_hash);
CREATE INDEX IF NOT EXISTS idx_documents_content_hash ON documents (content_hash);

-- ---------------------------------------------------------------
-- 2. Extraction run tracking (auditability + retry)
-- ---------------------------------------------------------------

CREATE TABLE IF NOT EXISTS extraction_runs (
    run_id              BIGSERIAL PRIMARY KEY,
    source_table        TEXT NOT NULL CHECK (source_table IN ('raw_listings', 'documents')),
    source_id           TEXT NOT NULL,  -- listing_id or document_id, depending on source_table
    extraction_model    TEXT NOT NULL,
    prompt_version      TEXT NOT NULL,
    extracted_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    status              TEXT NOT NULL CHECK (status IN ('success', 'failed')),
    error_message       TEXT
);

CREATE INDEX IF NOT EXISTS idx_extraction_runs_source ON extraction_runs (source_table, source_id);

-- ---------------------------------------------------------------
-- 3. Evidence for extracted fields
-- ---------------------------------------------------------------

ALTER TABLE extracted_listings ADD COLUMN IF NOT EXISTS evidence JSONB;
ALTER TABLE extracted_listings ADD COLUMN IF NOT EXISTS project_name TEXT;
ALTER TABLE extracted_listings ADD COLUMN IF NOT EXISTS bedrooms INTEGER;
ALTER TABLE extracted_listings ADD COLUMN IF NOT EXISTS bathrooms INTEGER;
ALTER TABLE extracted_listings ADD COLUMN IF NOT EXISTS floor TEXT;
ALTER TABLE extracted_listings ADD COLUMN IF NOT EXISTS orientation TEXT;
ALTER TABLE extracted_listings ADD COLUMN IF NOT EXISTS view TEXT;
ALTER TABLE extracted_listings ADD COLUMN IF NOT EXISTS listing_date TEXT;
ALTER TABLE extracted_listings ADD COLUMN IF NOT EXISTS developer TEXT;
ALTER TABLE extracted_listings ADD COLUMN IF NOT EXISTS handover_date TEXT;

-- ---------------------------------------------------------------
-- 4. Richer validation status
-- ---------------------------------------------------------------

ALTER TABLE validated_listings ADD COLUMN IF NOT EXISTS validation_status TEXT
    CHECK (validation_status IN ('valid', 'needs_review', 'rejected'));

-- New fields from the extended extraction schema (section 2's field
-- list) that flow through validate_listing() unchanged (no
-- normalization needed -- project_name_raw is resolved to a project_id
-- separately, see projects/project_aliases below; bedrooms/bathrooms/
-- floor are passed through as-is).
ALTER TABLE validated_listings ADD COLUMN IF NOT EXISTS project_name_raw TEXT;
ALTER TABLE validated_listings ADD COLUMN IF NOT EXISTS bedrooms INTEGER;
ALTER TABLE validated_listings ADD COLUMN IF NOT EXISTS bathrooms INTEGER;
ALTER TABLE validated_listings ADD COLUMN IF NOT EXISTS floor TEXT;

-- ---------------------------------------------------------------
-- 5. Project-name entity resolution (new axis, separate from
--    listing-duplicate resolution in entity_resolution_pairs)
-- ---------------------------------------------------------------

CREATE TABLE IF NOT EXISTS projects (
    project_id          TEXT PRIMARY KEY,
    canonical_name       TEXT NOT NULL,
    developer            TEXT,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS project_aliases (
    alias_id             BIGSERIAL PRIMARY KEY,
    project_id            TEXT NOT NULL REFERENCES projects(project_id),
    alias_text            TEXT NOT NULL,
    alias_normalized       TEXT NOT NULL,
    source_table           TEXT CHECK (source_table IN ('raw_listings', 'documents')),
    source_id              TEXT,
    confidence             TEXT NOT NULL CHECK (confidence IN ('exact', 'alias', 'fuzzy', 'needs_review')),
    UNIQUE (alias_normalized, project_id)
);

CREATE INDEX IF NOT EXISTS idx_project_aliases_normalized ON project_aliases (alias_normalized);

ALTER TABLE properties ADD COLUMN IF NOT EXISTS project_id TEXT REFERENCES projects(project_id);
ALTER TABLE validated_listings ADD COLUMN IF NOT EXISTS project_id TEXT REFERENCES projects(project_id);
