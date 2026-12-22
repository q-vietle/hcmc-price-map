-- Migration 018 (T24a): dataset split manifest -- frozen, versioned
-- train/val/test assignment per property, plus a segment-level
-- eligibility summary.
--
-- "Frozen before tuning" (T24's own requirement) means the same
-- never-overwritten discipline as every other *_snapshots/*_geocodes
-- table in this project: a given split_version's assignments are
-- written once and never edited in place. A protocol change gets a NEW
-- split_version, so "which split was model run X evaluated against" is
-- always answerable, and nobody can silently reshuffle an existing
-- test set after seeing results.
CREATE TABLE IF NOT EXISTS dataset_splits (
    split_id               BIGSERIAL PRIMARY KEY,
    split_version           TEXT NOT NULL,
    property_id              TEXT NOT NULL REFERENCES properties(property_id),
    property_type_segment     TEXT NOT NULL,
    -- The spatial grouping unit (T20's normalized district) this
    -- property's split assignment was decided BY -- an entire district
    -- is assigned to one split_group together (T24: "split theo khong
    -- gian/project"), never individual properties inside it, so two
    -- neighboring properties in the same submarket can't end up split
    -- across train and test.
    geographic_unit           TEXT,
    split_group                TEXT NOT NULL CHECK (split_group IN ('train', 'val', 'test', 'excluded')),
    -- Set only when split_group='excluded' -- e.g. the property's
    -- segment didn't have enough distinct properties/geographic units
    -- to responsibly split at all. Never silently dropped.
    exclusion_reason             TEXT,
    assigned_at                    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_dataset_splits_version_property
    ON dataset_splits (split_version, property_id);
-- A property must appear at most ONCE per split_version -- the exact
-- "khong trung property giua tap" (no property duplicated across
-- splits) guarantee T24 asks be automatically checkable, enforced
-- here at the schema level rather than only by application discipline.
CREATE UNIQUE INDEX IF NOT EXISTS idx_dataset_splits_version_property_unique
    ON dataset_splits (split_version, property_id);

-- T24's required output: "danh sach phan khuc du dieu kien" (eligible
-- segment list) -- one row per (split_version, property_type_segment).
CREATE TABLE IF NOT EXISTS dataset_split_segments (
    segment_id            BIGSERIAL PRIMARY KEY,
    split_version          TEXT NOT NULL,
    property_type_segment   TEXT NOT NULL,
    status                    TEXT NOT NULL CHECK (status IN ('eligible', 'insufficient_data')),
    reason                     TEXT,
    n_properties                 INTEGER NOT NULL,
    n_geographic_units             INTEGER NOT NULL,
    n_train INTEGER NOT NULL DEFAULT 0, n_val INTEGER NOT NULL DEFAULT 0, n_test INTEGER NOT NULL DEFAULT 0,
    -- T24: "split theo thoi gian khi du lich su" -- T17b (multi-week
    -- real periodic collection) has not run yet, so a genuine temporal
    -- split has no real data to build from. Explicitly BLOCKED_DATA,
    -- never a fabricated split from a single collection snapshot.
    temporal_split_status       TEXT NOT NULL DEFAULT 'BLOCKED_DATA' CHECK (temporal_split_status IN ('BLOCKED_DATA', 'available')),
    computed_at                    TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (split_version, property_type_segment)
);
