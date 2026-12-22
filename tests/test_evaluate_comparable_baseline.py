"""Unit tests for the pure aggregation half of held-out spatial
evaluation (src/modeling/evaluate_comparable_baseline.py) -- no DB,
same approach as tests/test_export_map_data.py: build SubjectEvalResult
rows by hand and check summarize()/_slice_by()'s arithmetic and
never-fabricate-on-empty behavior.
"""

from src.modeling.evaluate_comparable_baseline import MIN_SLICE_SIZE, SubjectEvalResult, _slice_by, summarize


def _estimated(pid, actual, predicted, district="Quận 1", geo_precision="WARD", tier="same_district"):
    signed = (predicted - actual) / actual
    return SubjectEvalResult(
        property_id=pid, property_type="land", district=district, geo_precision=geo_precision,
        status="estimated", tier_used=tier, actual_price_per_m2=actual, estimated_price_per_m2=predicted,
        signed_pct_error=signed, abs_pct_error=abs(signed),
    )


def _abstained(pid, reason="only 1 eligible comparable(s) found city-wide (need >= 3)", district="Quận 1"):
    return SubjectEvalResult(
        property_id=pid, property_type="land", district=district, geo_precision="WARD",
        status="abstained", abstain_reason=reason,
    )


def test_summarize_computes_coverage_and_error_metrics():
    results = [
        _estimated("p1", actual=100_000_000, predicted=110_000_000),  # +10%
        _estimated("p2", actual=100_000_000, predicted=90_000_000),  # -10%
        _abstained("p3"),
    ]
    summary = summarize(results)
    assert summary["n_test"] == 3
    assert summary["n_estimated"] == 2
    assert summary["n_abstained"] == 1
    assert summary["coverage_rate"] == round(2 / 3, 4)
    assert summary["medape_pct"] == 10.0
    assert summary["mae_vnd_per_m2"] == 10_000_000
    # +10% and -10% should net to ~0 bias, not a fabricated one-sided number.
    assert summary["signed_bias_pct_median"] == 0.0
    assert summary["abstain_reasons"] == {"only 1 eligible comparable(s) found city-wide (need >= 3)": 1}


def test_summarize_never_fabricates_error_metrics_when_all_abstained():
    results = [_abstained("p1"), _abstained("p2")]
    summary = summarize(results)
    assert summary["n_estimated"] == 0
    assert summary["coverage_rate"] == 0.0
    assert "medape_pct" not in summary  # no fabricated 0% error when nothing was estimated


def test_summarize_empty_list_does_not_divide_by_zero():
    summary = summarize([])
    assert summary["n_test"] == 0
    assert summary["coverage_rate"] is None


def test_slice_by_drops_groups_below_min_slice_size():
    # 4 in "Quận 1" (below MIN_SLICE_SIZE=5), 5 in "Quận 2" (meets it).
    results = [_estimated(f"q1_{i}", 100, 100, district="Quận 1") for i in range(4)]
    results += [_estimated(f"q2_{i}", 100, 100, district="Quận 2") for i in range(5)]
    assert len(results) == 9
    sliced = _slice_by(results, "district")
    assert "Quận 2" in sliced
    assert "Quận 1" not in sliced  # below MIN_SLICE_SIZE, excluded as noise


def test_slice_by_groups_missing_key_under_literal_none_bucket():
    results = [_estimated(f"p{i}", 100, 100, district=None) for i in range(MIN_SLICE_SIZE)]
    sliced = _slice_by(results, "district")
    assert "(none)" in sliced
    assert sliced["(none)"]["n_test"] == MIN_SLICE_SIZE
