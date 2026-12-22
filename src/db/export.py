"""Export validated listings to Parquet, with a manifest of counts and versions.

    python -m src.db.export --output-dir data/processed/db_snapshots

Demo and test rows are always left out.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import psycopg

from src.db.cohort import REAL_COHORT_SQL
from src.db.connection import connect
from src.parquet_io import write_records

SCHEMA_VERSION = "2"

# All columns needed to trace and filter a row.
EXPORT_COLUMNS = [
    "listing_id", "source_url", "retrieved_at", "extraction_source",
    "property_type", "transaction_type", "price_type", "total_price_vnd",
    "area_m2", "area_basis", "price_per_m2_vnd", "street", "ward",
    "district_raw", "frontage_m", "road_width_m", "legal_status",
    "project_name_raw", "project_id", "bedrooms", "bathrooms", "floor",
    "is_valid", "validation_flags", "validation_status", "cohort",
    "eligible_for_training", "eligible_for_prediction", "property_id",
    "validation_run_id", "quarantine_adjudication_id",
]


def generate_snapshot_id(now: Optional[datetime] = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"{now:%Y%m%dT%H%M%S}Z"


def export_validated_snapshot(
    output_dir: Path,
    conn: Optional[psycopg.Connection] = None,
    snapshot_id: Optional[str] = None,
) -> dict:
    """Export validated_listings (REAL cohort only) to Parquet + a JSON
    manifest under output_dir. Returns the manifest dict (also written
    to disk alongside the Parquet file).
    """
    own_conn = conn is None
    conn = conn or connect()
    snapshot_id = snapshot_id or generate_snapshot_id()
    cutoff = datetime.now(timezone.utc)

    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT {', '.join(EXPORT_COLUMNS)} FROM validated_listings WHERE {REAL_COHORT_SQL}")
            columns = [desc.name for desc in cur.description]
            rows = [dict(zip(columns, r)) for r in cur.fetchall()]
    finally:
        if own_conn:
            conn.close()

    for row in rows:
        if row.get("retrieved_at") is not None:
            row["retrieved_at"] = row["retrieved_at"].isoformat()
        # pyarrow needs a consistent type per column across every row;
        # Postgres returns NULL validation_flags as None, not [].
        if row.get("validation_flags") is None:
            row["validation_flags"] = []

    output_dir = Path(output_dir)
    parquet_path = output_dir / f"validated_listings_{snapshot_id}.parquet"
    write_records(rows, parquet_path)

    manifest = {
        "snapshot_id": snapshot_id,
        "cutoff": cutoff.isoformat(),
        "schema_version": SCHEMA_VERSION,
        "source_table": "validated_listings",
        "cohort_filter": REAL_COHORT_SQL,
        "row_count": len(rows),
        "eligible_for_training_count": sum(1 for r in rows if r.get("eligible_for_training")),
        "eligible_for_prediction_count": sum(1 for r in rows if r.get("eligible_for_prediction")),
        "parquet_path": str(parquet_path),
    }
    manifest_path = output_dir / f"validated_listings_{snapshot_id}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/db_snapshots"))
    args = parser.parse_args()
    manifest = export_validated_snapshot(args.output_dir)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
