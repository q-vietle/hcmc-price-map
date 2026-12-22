-- Migration 015 (T17a): persist one row per periodic collection cycle.
--
-- Two gaps this closes:
-- 1. T16's own report (docs/COLLECTION_EXPANSION_REPORT.md mục 1b) found
--    that its 5 collection batches could NOT be reconciled after the
--    fact -- neither `raw_listings.retrieved_at` (a rolling current-
--    projection field, overwritten on every re-ingest) nor
--    `listings.first_seen_at` (immutable per-listing, but doesn't carry
--    a run/batch identifier) let you answer "how many listings did RUN
--    X actually add". This table gives every future collection cycle an
--    explicit, permanent run_id or, so that question is always
--    answerable without forensic timestamp reconstruction again.
-- 2. T17a's own acceptance ("co it nhat hai lan chay doc lap duoc kiem
--    tra va co che phat hien missed run") needs a queryable run history
--    -- src/collection/collect.py already writes a per-run manifest, but
--    only to a JSON file on disk (data/raw/run_manifest_*.json), which
--    is fine for one-off debugging but not for "was last week's run
--    ever attempted at all" after enough runs have piled up.
CREATE TABLE IF NOT EXISTS collection_runs (
    run_id             TEXT PRIMARY KEY,
    job_name           TEXT NOT NULL DEFAULT 'manual',
    sources            TEXT[] NOT NULL,
    started_at         TIMESTAMPTZ NOT NULL,
    finished_at        TIMESTAMPTZ,
    -- 'running' if the process crashed before reaching finished_at --
    -- distinguishable from a clean 'success'/'failed' outcome, same
    -- "written after every step, not just held in memory" principle as
    -- src/db/run_pipeline.py's RunState.
    status             TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'success', 'failed')),
    records_collected  INTEGER,
    fetch_stats        JSONB,   -- FetchStats.as_dict() -- cache_hits/network_fetches/robots_blocked/retries/errors
    pipeline_state     JSONB,   -- ingest/extract counts from run_pipeline.run_pipeline()
    error              TEXT
);
CREATE INDEX IF NOT EXISTS idx_collection_runs_job_started
    ON collection_runs (job_name, started_at DESC);
