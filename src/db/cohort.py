"""The one rule that separates real listings from demo and test rows.

Every query on market data uses REAL_COHORT_SQL or is_real().
"""

from __future__ import annotations

from src.schemas import Cohort, RawListing

# Demo/test sources used while developing src/db/pipeline.py -- kept as
# a small, explicit set rather than a fuzzy heuristic (e.g. "starts with
# demo_") so a real source accidentally named similarly is never
# misclassified.
_DEMO_SOURCES = {"demo", "test"}

# `data/samples/synthetic_listings.jsonl` (and any sibling
# fixture) uses source="synthetic"/"synthetic_secondary" -- before this
# fix neither matched _DEMO_SOURCES, so infer_cohort() silently returned
# REAL for fabricated data. "synthetic" is matched by exact name AND by
# a "synthetic_" prefix (e.g. "synthetic_secondary"), a narrow,
# documented exception to the no-fuzzy-heuristic rule above: unlike
# "demo_", no real collector source is ever plausibly named this way,
# so the prefix cannot misclassify genuine market data.
_SYNTHETIC_SOURCE = "synthetic"
_SYNTHETIC_SOURCE_PREFIX = "synthetic_"


def infer_cohort(raw: RawListing) -> Cohort:
    """The cohort of a listing, decided by the name of its source."""
    if raw.source in _DEMO_SOURCES:
        return Cohort.DEMO
    if raw.source == _SYNTHETIC_SOURCE or raw.source.startswith(_SYNTHETIC_SOURCE_PREFIX):
        return Cohort.SYNTHETIC
    return Cohort.REAL


# The single shared exclusion condition.
# Use as: f"SELECT ... FROM validated_listings WHERE {REAL_COHORT_SQL}"
REAL_COHORT_SQL = "cohort = 'real'"
