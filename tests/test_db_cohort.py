from datetime import datetime

from src.db.cohort import REAL_COHORT_SQL, infer_cohort
from src.schemas import Cohort, RawListing


def _raw(source: str) -> RawListing:
    return RawListing(
        listing_id="L1", source=source, source_url="https://x.local/1",
        retrieved_at=datetime(2026, 1, 1), title_raw="t",
    )


def test_infer_cohort_flags_demo_and_test_sources():
    assert infer_cohort(_raw("demo")) == Cohort.DEMO
    assert infer_cohort(_raw("test")) == Cohort.DEMO


def test_infer_cohort_defaults_real_sources_to_real():
    assert infer_cohort(_raw("mogi_vn")) == Cohort.REAL
    assert infer_cohort(_raw("muaban_net")) == Cohort.REAL


def test_infer_cohort_flags_synthetic_sources_not_real():
    # Data/samples/synthetic_listings.jsonl uses source=
    # "synthetic"/"synthetic_secondary" -- before this fix neither
    # matched the demo/test set, so fabricated data was silently
    # counted as REAL market data.
    assert infer_cohort(_raw("synthetic")) == Cohort.SYNTHETIC
    assert infer_cohort(_raw("synthetic_secondary")) == Cohort.SYNTHETIC


def test_infer_cohort_does_not_misclassify_a_real_looking_source():
    # The "synthetic_" prefix match must not catch an unrelated real
    # source that merely mentions synthetic data in its name.
    assert infer_cohort(_raw("synthetics_market_watch")) == Cohort.REAL


def test_real_cohort_sql_is_the_documented_shared_condition():
    assert REAL_COHORT_SQL == "cohort = 'real'"
    # Synthetic must actually be excluded by the shared condition, not
    # just correctly labeled -- REAL_COHORT_SQL is a raw SQL fragment,
    # so assert on the value it filters against instead of executing it.
    assert Cohort.SYNTHETIC.value != "real"
