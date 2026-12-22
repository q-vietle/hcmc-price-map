-- Migration 013 (T18): a real precision gap found running run_resolution()
-- at Đợt 2 scale, DEEPER than the project_name/bedrooms/area disqualifiers
-- added earlier the same day (docs/PROJECT_COMPLETION_TASKS.md#13.16):
-- when project_name_raw is NOT extracted for either listing in a pair AND
-- their areas happen to be close by coincidence (a very common apartment
-- size like 64-65 m2), score_pair's location+text similarity alone can
-- still cross the "high" threshold for two DIFFERENT projects (found for
-- real: "8x Plus" merged with "Prosper Plaza" listings). No further
-- disqualifier rule closes this cleanly without real project-name
-- extraction upstream -- so instead of a fourth silent point-fix, this
-- makes the uncertainty VISIBLE: a multi-member group where at least one
-- member has no project_name_raw at all is recorded as 'high_unverified'
-- rather than 'high', so a reviewer/audit pass can target exactly these.
ALTER TABLE property_memberships DROP CONSTRAINT property_memberships_match_confidence_check;
ALTER TABLE property_memberships ADD CONSTRAINT property_memberships_match_confidence_check
    CHECK (match_confidence IN ('high', 'high_unverified', 'singleton', 'manual'));
