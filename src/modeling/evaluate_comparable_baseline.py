"""Error summaries, and a command that saves a new held-out test.

    python -m src.modeling.evaluate_comparable_baseline --protocol within_district --split-version NAME
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from typing import Optional

from src.features.registry import FEATURE_SET_VERSION

EVAL_MODEL_VERSION = "t25-eval-heldout-v1"
MIN_SLICE_SIZE = 5  # below this, a per-district/per-precision MedAPE is noise, not a finding


@dataclass
class SubjectEvalResult:
    property_id: str
    property_type: str
    district: Optional[str]
    geo_precision: Optional[str]
    status: str
    abstain_reason: Optional[str] = None
    tier_used: Optional[str] = None
    actual_price_per_m2: Optional[float] = None
    estimated_price_per_m2: Optional[float] = None
    signed_pct_error: Optional[float] = None
    abs_pct_error: Optional[float] = None


def summarize(results: list[SubjectEvalResult]) -> dict:
    """Coverage + error metrics over `results` -- callers pass the full
    segment, or any slice (by district/geo_precision/tier_used) they
    want a breakdown for. Returns error fields as None when nothing was
    estimated in the slice, never a fabricated 0.
    """
    n_test = len(results)
    estimated = [r for r in results if r.status == "estimated"]
    abstain_reasons: dict[str, int] = {}
    for r in results:
        if r.status == "abstained":
            abstain_reasons[r.abstain_reason] = abstain_reasons.get(r.abstain_reason, 0) + 1

    summary = {
        "n_test": n_test,
        "n_estimated": len(estimated),
        "n_abstained": n_test - len(estimated),
        "coverage_rate": round(len(estimated) / n_test, 4) if n_test else None,
        "abstain_reasons": abstain_reasons,
    }
    if estimated:
        abs_pct_errors = [r.abs_pct_error for r in estimated]
        signed_pct_errors = [r.signed_pct_error for r in estimated]
        abs_vnd_errors = [abs(r.estimated_price_per_m2 - r.actual_price_per_m2) for r in estimated]
        tier_counts: dict[str, int] = {}
        for r in estimated:
            tier_counts[r.tier_used] = tier_counts.get(r.tier_used, 0) + 1
        summary.update({
            "medae_vnd_per_m2": round(statistics.median(abs_vnd_errors)),
            "mae_vnd_per_m2": round(statistics.mean(abs_vnd_errors)),
            "medape_pct": round(statistics.median(abs_pct_errors) * 100, 2),
            "mape_pct": round(statistics.mean(abs_pct_errors) * 100, 2),
            "signed_bias_pct_median": round(statistics.median(signed_pct_errors) * 100, 2),
            "tier_used_counts": tier_counts,
        })
    return summary


def _slice_by(results: list[SubjectEvalResult], key: str) -> dict[str, dict]:
    groups: dict[str, list[SubjectEvalResult]] = {}
    for r in results:
        k = getattr(r, key) or "(none)"
        groups.setdefault(k, []).append(r)
    return {k: summarize(v) for k, v in groups.items() if len(v) >= MIN_SLICE_SIZE}


def run(split_version: str, feature_set_version: str = FEATURE_SET_VERSION,
        area_basis: str = "unknown", *, protocol: str, run_id: str | None = None,
        qa_review_path=None, run_root=None) -> dict:
    """Freeze and persist a NEW run; old run directories are never overwritten."""
    from datetime import datetime, timezone
    from pathlib import Path
    from uuid import uuid4

    from src.db.connection import connect
    from src.modeling.frozen_evaluation import (
        DEFAULT_REVIEW, RUN_ROOT, _load_review, capture_inputs, evaluate_inputs, write_run,
    )

    run_id = run_id or (protocol + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                        + "-" + uuid4().hex[:8])
    review_path = Path(qa_review_path) if qa_review_path is not None else DEFAULT_REVIEW
    conn = connect()
    try:
        inputs = capture_inputs(conn, run_id, protocol, split_version,
                                feature_set_version, area_basis, _load_review(review_path))
    finally:
        conn.close()
    directory = write_run(inputs, Path(run_root) if run_root is not None else RUN_ROOT)
    results = evaluate_inputs(inputs)
    return {"run_id": run_id, "run_directory": str(directory), "protocol": protocol,
            "input_sha256": results["input_sha256"], **results["summary"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-version", required=True)
    parser.add_argument("--feature-version", default=FEATURE_SET_VERSION)
    parser.add_argument("--area-basis", default="unknown")
    parser.add_argument("--protocol", choices=("district_holdout", "within_district"), required=True)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    report = run(args.split_version, args.feature_version, args.area_basis,
                 protocol=args.protocol, run_id=args.run_id)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
