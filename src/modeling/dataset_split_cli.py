"""Build a saved split of the properties.

    python -m src.modeling.dataset_split_cli build --version v1 --feature-version t21-v1-core
"""

from __future__ import annotations

import argparse
import json

from src.db.connection import connect
from src.features.registry import FEATURE_SET_VERSION
from src.modeling.dataset_split import build_dataset_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Build a new, frozen split manifest")
    build_parser.add_argument("--version", required=True, help="split_version tag for this manifest")
    build_parser.add_argument("--feature-version", default=FEATURE_SET_VERSION)
    build_parser.add_argument("--test-fraction", type=float, default=0.2)
    build_parser.add_argument("--val-fraction", type=float, default=0.1)

    args = parser.parse_args()
    conn = connect()
    try:
        if args.command == "build":
            result = build_dataset_split(
                conn, args.version, args.feature_version, args.test_fraction, args.val_fraction,
            )
            print(json.dumps(
                {
                    "split_version": result.split_version,
                    "n_excluded_missing_segment_key": result.n_excluded_missing_segment_key,
                    "segments": [
                        {
                            "property_type_segment": s.property_type_segment, "status": s.status, "reason": s.reason,
                            "n_properties": s.n_properties, "n_geographic_units": s.n_geographic_units,
                            "n_train": s.n_train, "n_val": s.n_val, "n_test": s.n_test,
                        }
                        for s in result.segments
                    ],
                },
                indent=2, ensure_ascii=False,
            ))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
