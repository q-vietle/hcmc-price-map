"""CLI: find comparables and an estimate for one subject property.

    python -m src.modeling.comparable_cli estimate --property-id prop_xxx \\
        --split-version t24a-v1-2026-09-17 --feature-version t21-v1-core --model-version t25-v1
"""

from __future__ import annotations

import argparse
import json

from src.db.connection import connect
from src.features.registry import FEATURE_SET_VERSION
from src.modeling.comparable_engine import find_comparables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--property-id", required=True)
    parser.add_argument("--split-version", required=True)
    parser.add_argument("--feature-version", default=FEATURE_SET_VERSION)
    parser.add_argument("--model-version", default="t25-v1")
    parser.add_argument("--area-basis", default="unknown")
    args = parser.parse_args()

    conn = connect()
    try:
        estimate = find_comparables(
            conn, args.property_id, args.split_version, args.feature_version, args.model_version, args.area_basis,
        )
        print(json.dumps(
            {
                "subject_property_id": estimate.subject_property_id,
                "status": estimate.status,
                "abstain_reason": estimate.abstain_reason,
                "tier_used": estimate.tier_used,
                "n_comparables_used": estimate.n_comparables_used,
                "estimated_price_per_m2": estimate.estimated_price_per_m2,
                "estimated_total_price": estimate.estimated_total_price,
                "comparable_price_per_m2_low": estimate.comparable_price_per_m2_low,
                "comparable_price_per_m2_high": estimate.comparable_price_per_m2_high,
                "displayed_comparables": estimate.displayed_comparables,
            },
            indent=2, ensure_ascii=False,
        ))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
