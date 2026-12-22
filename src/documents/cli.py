"""CLI: ingest a real official document.

    python -m src.documents.cli ingest --pdf data/raw/documents/nq87-2025-bang-gia-dat.pdf \\
        --document-id nq87-2025-nq-hdnd --title "Bang gia dat TP.HCM (Nghi quyet 87/2025/NQ-HDND)" \\
        --source-url https://xdcs.cdnchinhphu.vn/... \\
        --published-at 2025-12-26 --effective-at 2026-01-01
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime
from pathlib import Path

from src.db.connection import connect
from src.documents.land_price_table import ingest


def _parse_date(value: str | None) -> date | None:
    return datetime.strptime(value, "%Y-%m-%d").date() if value else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest one official document PDF")
    ingest_parser.add_argument("--pdf", required=True, type=Path)
    ingest_parser.add_argument("--document-id", required=True)
    ingest_parser.add_argument("--title", required=True)
    ingest_parser.add_argument("--source-url", required=True)
    ingest_parser.add_argument("--published-at", default=None, help="YYYY-MM-DD")
    ingest_parser.add_argument("--effective-at", default=None, help="YYYY-MM-DD")

    args = parser.parse_args()
    conn = connect()
    try:
        if args.command == "ingest":
            summary = ingest(
                conn, args.pdf, args.document_id, args.title, args.source_url,
                _parse_date(args.published_at), _parse_date(args.effective_at),
            )
            print(json.dumps(
                {
                    "document_id": summary.document_id, "n_pages": summary.n_pages,
                    "n_pages_processed": summary.n_pages_processed,
                    "n_pages_out_of_scope": summary.n_pages_out_of_scope,
                    "n_pages_unprocessed": summary.n_pages_unprocessed,
                    "n_rows_extracted": summary.n_rows_extracted,
                    "n_row_start_lines_in_scope": summary.n_row_start_lines_in_scope,
                    "n_rows_matched_in_scope": summary.n_rows_matched_in_scope,
                    "row_coverage_pct": round(100 * summary.n_rows_matched_in_scope / summary.n_row_start_lines_in_scope, 2)
                    if summary.n_row_start_lines_in_scope else None,
                },
                indent=2, ensure_ascii=False,
            ))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
