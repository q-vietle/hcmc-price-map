-- Migration 019 (T25): comparable-based valuation ledger -- one
-- immutable row per estimate attempt (never overwritten, same
-- discipline as every other *_snapshots table in this project).
CREATE TABLE IF NOT EXISTS comparable_estimates (
    estimate_id             BIGSERIAL PRIMARY KEY,
    subject_property_id     TEXT NOT NULL REFERENCES properties(property_id),
    model_version           TEXT NOT NULL,
    split_version           TEXT,
    feature_set_version     TEXT NOT NULL,
    area_basis              TEXT NOT NULL,
    -- 'estimated' or 'abstained' -- T25's own acceptance: "khong du 3
    -- comparable phu hop thi abstain", never a forced number.
    status                  TEXT NOT NULL CHECK (status IN ('estimated', 'abstained')),
    abstain_reason          TEXT,
    tier_used               TEXT,  -- 'same_district' or 'citywide_fallback' -- see comparable_engine.py's docstring
    n_comparables_same_district  INTEGER NOT NULL DEFAULT 0,
    n_comparables_used           INTEGER NOT NULL DEFAULT 0,
    elasticity_slope             DOUBLE PRECISION,
    elasticity_n_obs             INTEGER,
    elasticity_train_split_version TEXT,
    estimated_price_per_m2         DOUBLE PRECISION,
    estimated_total_price            BIGINT,
    -- Spread of the (adjusted) comparable prices actually used -- a
    -- DESCRIPTIVE range of what similar properties asked, NEVER a
    -- calibrated prediction interval (no coverage guarantee has been
    -- measured -- that is out of scope until a real evaluation, T25's
    -- "bao cao held-out", exists). The UI must label this distinctly.
    comparable_price_per_m2_low      DOUBLE PRECISION,
    comparable_price_per_m2_high       DOUBLE PRECISION,
    -- Full ledger: comparable property_ids, raw/adjusted price, tier,
    -- similarity rank, area/bedroom used -- reproducible audit trail,
    -- not just the final number.
    ledger                                JSONB NOT NULL,
    computed_at                             TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_comparable_estimates_subject
    ON comparable_estimates (subject_property_id, computed_at DESC);
