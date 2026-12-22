"""Split properties into training and test sets inside each district.

    python -m src.modeling.tier_a_split build --version NAME --feature-version t21-v2-amenities

Used to test estimates that can draw on listings from the same district.
src/modeling/dataset_split.py holds out whole districts instead.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field

import psycopg

from src.db.connection import connect
from src.features.registry import FEATURE_SET_VERSION
from src.modeling.comparable_engine import MIN_COMPARABLES
from src.modeling.dataset_split import fetch_latest_segment_inputs

DEFAULT_TEST_FRACTION = 0.25
# A cell needs enough properties that, AFTER holding out test_fraction,
# train still clears MIN_COMPARABLES -- otherwise Tier A would abstain
# by construction for every test subject in that district anyway, and
# splitting it at all would just manufacture noise.
MIN_CELL_SIZE = MIN_COMPARABLES + 3


@dataclass
class CellResult:
    property_type: str
    district: str
    status: str  # 'eligible' | 'insufficient_data'
    n_properties: int
    n_train: int = 0
    n_test: int = 0


@dataclass
class TierASplitResult:
    split_version: str
    cells: list[CellResult] = field(default_factory=list)
    n_excluded_missing_segment_key: int = 0


def _assign_within_cell(property_ids: list[str], test_fraction: float) -> dict[str, str]:
    """Deterministic, reproducible systematic sampling -- sorted property
    IDs, every ~Nth one held out as test -- never random, never hand-
    picked. Capped so train never drops below MIN_COMPARABLES, since a
    test split that leaves Tier A unable to reach MIN_COMPARABLES in its
    OWN district defeats this module's entire purpose.
    """
    ordered = sorted(property_ids)
    n = len(ordered)
    target_test = round(n * test_fraction)
    max_test = max(0, n - MIN_COMPARABLES)
    n_test = min(target_test, max_test)
    if n_test <= 0:
        return {pid: "train" for pid in ordered}
    step = n / n_test
    test_indices = {int(i * step) for i in range(n_test)}
    return {pid: ("test" if i in test_indices else "train") for i, pid in enumerate(ordered)}


def build_tier_a_split(
    conn: psycopg.Connection, split_version: str, feature_set_version: str,
    test_fraction: float = DEFAULT_TEST_FRACTION,
) -> TierASplitResult:
    """Never overwrites a prior split_version -- same frozen-before-use
    discipline as build_dataset_split().
    """
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM dataset_split_segments WHERE split_version = %s LIMIT 1", (split_version,))
        if cur.fetchone() is not None:
            raise ValueError(
                f"split_version {split_version!r} already exists -- a frozen split is never reassigned; "
                f"use a new split_version instead"
            )

    rows = fetch_latest_segment_inputs(conn, feature_set_version)
    by_cell: dict[tuple[str, str], list[str]] = {}
    n_excluded_missing_key = 0
    for r in rows:
        if not r.property_type or not r.district:
            n_excluded_missing_key += 1
            continue
        by_cell.setdefault((r.property_type, r.district), []).append(r.property_id)

    result = TierASplitResult(split_version=split_version, n_excluded_missing_segment_key=n_excluded_missing_key)
    # property_type -> running totals across all its eligible district cells
    segment_totals: dict[str, dict[str, int]] = {}

    with conn.cursor() as cur:
        for (property_type, district), pids in sorted(by_cell.items()):
            totals = segment_totals.setdefault(property_type, {"n_properties": 0, "n_train": 0, "n_test": 0, "n_cells_eligible": 0})
            n = len(pids)
            if n < MIN_CELL_SIZE:
                for pid in pids:
                    cur.execute(
                        "INSERT INTO dataset_splits (split_version, property_id, property_type_segment, "
                        "geographic_unit, split_group, exclusion_reason) VALUES (%s, %s, %s, %s, 'excluded', %s)",
                        (split_version, pid, property_type, district, f"cell_insufficient_data: only {n} properties (need >= {MIN_CELL_SIZE})"),
                    )
                result.cells.append(CellResult(property_type, district, "insufficient_data", n))
                continue

            assignment = _assign_within_cell(pids, test_fraction)
            n_train = sum(1 for g in assignment.values() if g == "train")
            n_test = sum(1 for g in assignment.values() if g == "test")
            for pid, group in assignment.items():
                cur.execute(
                    "INSERT INTO dataset_splits (split_version, property_id, property_type_segment, "
                    "geographic_unit, split_group) VALUES (%s, %s, %s, %s, %s)",
                    (split_version, pid, property_type, district, group),
                )
            result.cells.append(CellResult(property_type, district, "eligible", n, n_train, n_test))
            totals["n_properties"] += n
            totals["n_train"] += n_train
            totals["n_test"] += n_test
            totals["n_cells_eligible"] += 1

        for property_type, totals in sorted(segment_totals.items()):
            status = "eligible" if totals["n_cells_eligible"] > 0 else "insufficient_data"
            reason = None if status == "eligible" else f"no district cell met MIN_CELL_SIZE={MIN_CELL_SIZE}"
            cur.execute(
                "INSERT INTO dataset_split_segments (split_version, property_type_segment, status, reason, "
                "n_properties, n_geographic_units, n_train, n_val, n_test) VALUES (%s, %s, %s, %s, %s, %s, %s, 0, %s)",
                (
                    split_version, property_type, status, reason,
                    totals["n_properties"], totals["n_cells_eligible"], totals["n_train"], totals["n_test"],
                ),
            )
    conn.commit()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Build a new, frozen within-district Tier-A split")
    build_parser.add_argument("--version", required=True, help="split_version tag for this manifest")
    build_parser.add_argument("--feature-version", default=FEATURE_SET_VERSION)
    build_parser.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION)

    args = parser.parse_args()
    conn = connect()
    try:
        if args.command == "build":
            result = build_tier_a_split(conn, args.version, args.feature_version, args.test_fraction)
            print(json.dumps(
                {
                    "split_version": result.split_version,
                    "n_excluded_missing_segment_key": result.n_excluded_missing_segment_key,
                    "cells": [
                        {
                            "property_type": c.property_type, "district": c.district, "status": c.status,
                            "n_properties": c.n_properties, "n_train": c.n_train, "n_test": c.n_test,
                        }
                        for c in result.cells
                    ],
                },
                indent=2, ensure_ascii=False,
            ))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
