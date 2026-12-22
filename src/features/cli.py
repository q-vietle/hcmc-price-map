"""CLI: build an as-of feature snapshot for one property, or every
active property at once.

    python -m src.features.cli snapshot --property-id prop_xxx --t0 2026-09-17
    python -m src.features.cli snapshot-all --t0 2026-09-17 [--limit N]

--t0 defaults to now (UTC) if omitted.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

from src.db.connection import connect
from src.features.build import build_feature_snapshot
from src.features.registry import FEATURE_SET_VERSION


def _parse_t0(value: str | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    one_parser = subparsers.add_parser("snapshot", help="Build a snapshot for one property")
    one_parser.add_argument("--property-id", required=True)
    one_parser.add_argument("--t0", default=None, help="YYYY-MM-DD, UTC (default: now)")
    one_parser.add_argument("--version", default=FEATURE_SET_VERSION)
    one_parser.add_argument("--poi-version", default=None, help="OSM POI fetch version, for AMN01-04")

    all_parser = subparsers.add_parser("snapshot-all", help="Build a snapshot for every active property")
    all_parser.add_argument("--t0", default=None, help="YYYY-MM-DD, UTC (default: now)")
    all_parser.add_argument("--version", default=FEATURE_SET_VERSION)
    all_parser.add_argument("--poi-version", default=None, help="OSM POI fetch version, for AMN01-04")
    all_parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()
    conn = connect()
    try:
        t0 = _parse_t0(args.t0)
        if args.command == "snapshot":
            snapshot_id = build_feature_snapshot(conn, args.property_id, t0, args.version, args.poi_version)
            print(json.dumps({"snapshot_id": snapshot_id, "property_id": args.property_id, "t0": t0.isoformat()}))
        elif args.command == "snapshot-all":
            with conn.cursor() as cur:
                cur.execute("SELECT property_id FROM properties WHERE status = 'active' ORDER BY property_id")
                property_ids = [r[0] for r in cur.fetchall()]
            if args.limit is not None:
                property_ids = property_ids[: args.limit]
            n_built = 0
            for property_id in property_ids:
                build_feature_snapshot(conn, property_id, t0, args.version, args.poi_version)
                n_built += 1
            print(json.dumps({"n_properties": len(property_ids), "n_snapshots_built": n_built, "t0": t0.isoformat()}))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
