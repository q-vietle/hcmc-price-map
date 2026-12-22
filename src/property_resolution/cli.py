"""Match listings into properties and summarize their prices.

    python -m src.property_resolution.cli resolve --version v1
    python -m src.property_resolution.cli recheck --version v2 [--apply] [--summary results/recheck.json]
    python -m src.property_resolution.cli snapshot --version v1 --window-start 2020-01-01 --window-end 2027-01-01

`resolve` places new listings. `recheck` lists existing properties whose
listings fail the current rules, and splits them with --apply. `snapshot`
records prices and computes the summary of every property.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from src.db.connection import connect
from src.property_resolution.identity import recheck_properties, run_resolution
from src.property_resolution.snapshots import sync_and_snapshot_all_properties


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    resolve_parser = subparsers.add_parser("resolve", help="Resolve unmembered listings into properties")
    resolve_parser.add_argument("--version", required=True, help="resolution_version tag for this run")

    recheck_parser = subparsers.add_parser(
        "recheck", help="take apart existing properties whose adverts fail the current matching rules"
    )
    recheck_parser.add_argument("--version", required=True, help="resolution_version tag for the split records")
    recheck_parser.add_argument("--summary", type=Path, help="also save the counts to this file")
    recheck_parser.add_argument("--apply", action="store_true", help="write the splits (default: only list them)")

    snapshot_parser = subparsers.add_parser("snapshot", help="Sync price events and compute window snapshots")
    snapshot_parser.add_argument("--version", required=True)
    snapshot_parser.add_argument("--window-start", required=True, help="YYYY-MM-DD, UTC")
    snapshot_parser.add_argument("--window-end", required=True, help="YYYY-MM-DD, UTC")

    args = parser.parse_args()
    conn = connect()
    try:
        if args.command == "resolve":
            result = run_resolution(conn, resolution_version=args.version)
            print(json.dumps(
                {
                    "resolution_version": result.resolution_version,
                    "n_candidates": result.n_candidates,
                    "n_new_properties": result.n_new_properties,
                    "n_joined_existing": result.n_joined_existing,
                    "n_singletons": result.n_singletons,
                    "n_ambiguous_skipped": result.n_ambiguous_skipped,
                    "ambiguous_listing_ids": result.ambiguous_listing_ids,
                    "n_high_unverified_listings": result.n_high_unverified_listings,
                    "n_group_conflict_blocked": result.n_group_conflict_blocked,
                },
                indent=2, ensure_ascii=False,
            ))
        elif args.command == "recheck":
            changes, n_groups = recheck_properties(conn, resolution_version=args.version, apply=args.apply)
            counts = {"properties_with_several_listings": n_groups, "split": len(changes),
                      "new_properties": sum(len(c["groups"]) - 1 for c in changes), "applied": args.apply}
            print(json.dumps({**counts, "changes": changes}, indent=2))
            if args.summary:
                args.summary.write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
        elif args.command == "snapshot":
            window_start = datetime.strptime(args.window_start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            window_end = datetime.strptime(args.window_end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            report = sync_and_snapshot_all_properties(conn, args.version, window_start, window_end)
            print(json.dumps(report, indent=2, ensure_ascii=False))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
