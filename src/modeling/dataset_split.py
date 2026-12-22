"""Split properties into training, validation and test sets by whole district.

Used to test estimates in districts without any training data. A saved split is
never changed. There is no split over time, because all listings come from one
week.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import psycopg

# A property type needs enough properties and districts, or it is not split.
MIN_SEGMENT_SIZE = 20
MIN_GEOGRAPHIC_UNITS = 2
# Below this, a 3-way split would leave val with too few whole
# districts to mean anything -- fall back to train/test only, recorded
# explicitly (never silently absorbed into train).
MIN_GEOGRAPHIC_UNITS_FOR_VAL = 3


@dataclass(frozen=True)
class PropertySegmentRow:
    property_id: str
    property_type: Optional[str]
    district: Optional[str]


def fetch_latest_segment_inputs(conn: psycopg.Connection, feature_set_version: str) -> list[PropertySegmentRow]:
    """One row per active property, using its LATEST feature_snapshot for PHY01 (property_type) and LOC01 (normalized district) --
    reuses already-computed, versioned values rather than
    re-deriving property_type/district a third way.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT ON (fs.property_id) fs.property_id, fs.values
            FROM feature_snapshots fs
            JOIN properties p ON p.property_id = fs.property_id
            WHERE fs.feature_set_version = %s AND p.status = 'active'
            ORDER BY fs.property_id, fs.snapshot_id DESC
            """,
            (feature_set_version,),
        )
        rows = cur.fetchall()
    return [
        PropertySegmentRow(property_id=pid, property_type=values.get("PHY01"), district=values.get("LOC01"))
        for pid, values in rows
    ]


def _assign_districts_to_splits(
    district_counts: dict[str, int], test_fraction: float, val_fraction: float, include_val: bool,
) -> dict[str, str]:
    """Deterministic greedy bin-pack: largest district first (ties
    broken by name for full reproducibility regardless of dict
    iteration order), always placed into whichever split is currently
    furthest BELOW its target proportion. Never random, never
    hand-picked -- the same district_counts + fractions always produce
    the same assignment.
    """
    total = sum(district_counts.values())
    if include_val:
        target = {"train": total * (1 - test_fraction - val_fraction), "val": total * val_fraction, "test": total * test_fraction}
    else:
        target = {"train": total * (1 - test_fraction), "test": total * test_fraction}
    filled = {split: 0 for split in target}

    assignment: dict[str, str] = {}
    for district, count in sorted(district_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        best_split = max(target, key=lambda s: target[s] - filled[s])
        assignment[district] = best_split
        filled[best_split] += count
    return assignment


@dataclass
class SegmentResult:
    property_type_segment: str
    status: str  # 'eligible' | 'insufficient_data'
    reason: Optional[str]
    n_properties: int
    n_geographic_units: int
    n_train: int = 0
    n_val: int = 0
    n_test: int = 0


@dataclass
class DatasetSplitResult:
    split_version: str
    segments: list[SegmentResult] = field(default_factory=list)
    n_excluded_missing_segment_key: int = 0


def build_dataset_split(
    conn: psycopg.Connection, split_version: str, feature_set_version: str,
    test_fraction: float = 0.2, val_fraction: float = 0.1,
) -> DatasetSplitResult:
    """Assign whole districts to train, val or test and save the result.

    Raises if the version already exists, so a test set cannot change later.
    """
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM dataset_split_segments WHERE split_version = %s LIMIT 1", (split_version,))
        if cur.fetchone() is not None:
            raise ValueError(
                f"split_version {split_version!r} already exists -- a frozen split is never reassigned; "
                f"use a new split_version instead"
            )

    rows = fetch_latest_segment_inputs(conn, feature_set_version)

    by_segment: dict[str, list[PropertySegmentRow]] = {}
    n_excluded_missing_key = 0
    for row in rows:
        if not row.property_type:
            n_excluded_missing_key += 1
            continue
        by_segment.setdefault(row.property_type, []).append(row)

    result = DatasetSplitResult(split_version=split_version, n_excluded_missing_segment_key=n_excluded_missing_key)

    with conn.cursor() as cur:
        for segment_name, segment_rows in sorted(by_segment.items()):
            with_district = [r for r in segment_rows if r.district]
            without_district = [r for r in segment_rows if not r.district]
            district_counts: dict[str, int] = {}
            for r in with_district:
                district_counts[r.district] = district_counts.get(r.district, 0) + 1

            n_properties = len(segment_rows)
            n_units = len(district_counts)

            if n_properties < MIN_SEGMENT_SIZE or n_units < MIN_GEOGRAPHIC_UNITS:
                reason = (
                    f"only {n_properties} properties (need >= {MIN_SEGMENT_SIZE})"
                    if n_properties < MIN_SEGMENT_SIZE
                    else f"only {n_units} distinct geographic units (need >= {MIN_GEOGRAPHIC_UNITS})"
                )
                for r in segment_rows:
                    cur.execute(
                        "INSERT INTO dataset_splits (split_version, property_id, property_type_segment, "
                        "geographic_unit, split_group, exclusion_reason) VALUES (%s, %s, %s, %s, 'excluded', %s)",
                        (split_version, r.property_id, segment_name, r.district, f"segment_insufficient_data: {reason}"),
                    )
                cur.execute(
                    "INSERT INTO dataset_split_segments (split_version, property_type_segment, status, reason, "
                    "n_properties, n_geographic_units) VALUES (%s, %s, 'insufficient_data', %s, %s, %s)",
                    (split_version, segment_name, reason, n_properties, n_units),
                )
                result.segments.append(SegmentResult(segment_name, "insufficient_data", reason, n_properties, n_units))
                continue

            include_val = n_units >= MIN_GEOGRAPHIC_UNITS_FOR_VAL
            assignment = _assign_districts_to_splits(district_counts, test_fraction, val_fraction, include_val)

            counts = {"train": 0, "val": 0, "test": 0}
            for r in with_district:
                split_group = assignment[r.district]
                counts[split_group] += 1
                cur.execute(
                    "INSERT INTO dataset_splits (split_version, property_id, property_type_segment, "
                    "geographic_unit, split_group) VALUES (%s, %s, %s, %s, %s)",
                    (split_version, r.property_id, segment_name, r.district, split_group),
                )
            for r in without_district:
                cur.execute(
                    "INSERT INTO dataset_splits (split_version, property_id, property_type_segment, "
                    "geographic_unit, split_group, exclusion_reason) VALUES (%s, %s, %s, NULL, 'excluded', %s)",
                    (split_version, r.property_id, segment_name, "missing_geographic_unit_for_this_property"),
                )

            reason = None if include_val else "fewer than 3 geographic units -- val split skipped, train/test only"
            cur.execute(
                "INSERT INTO dataset_split_segments (split_version, property_type_segment, status, reason, "
                "n_properties, n_geographic_units, n_train, n_val, n_test) VALUES (%s, %s, 'eligible', %s, %s, %s, %s, %s, %s)",
                (split_version, segment_name, reason, n_properties, n_units, counts["train"], counts["val"], counts["test"]),
            )
            result.segments.append(
                SegmentResult(segment_name, "eligible", reason, n_properties, n_units, counts["train"], counts["val"], counts["test"])
            )
    conn.commit()
    return result
