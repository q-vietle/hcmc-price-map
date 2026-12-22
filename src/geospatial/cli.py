"""Geocode the properties in the database.

    python -m src.geospatial.cli geocode --version v1 [--force] [--limit N]

--force re-geocodes every active property under the new version
(use after a crosswalk fix that should apply retroactively); without
it, only properties with no geocode result yet are processed.
"""

from __future__ import annotations

import argparse
import json

from src.db.connection import connect
from src.geospatial.geocode_db import geocode_properties


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    geocode_parser = subparsers.add_parser("geocode", help="Geocode properties needing it")
    geocode_parser.add_argument("--version", required=True, help="geocode_version tag for this run")
    geocode_parser.add_argument("--force", action="store_true", help="Re-geocode every active property")
    geocode_parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()
    conn = connect()
    try:
        if args.command == "geocode":
            result = geocode_properties(conn, args.version, force=args.force, limit=args.limit)
            print(json.dumps(
                {
                    "geocode_version": result.geocode_version,
                    "n_attempted": result.n_attempted,
                    "precision_counts": result.precision_counts,
                },
                indent=2, ensure_ascii=False,
            ))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
