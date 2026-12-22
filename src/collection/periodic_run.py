"""One collection cycle: collect, store, extract, and record the outcome.

    python -m src.collection.periodic_run run --limit 400
    python -m src.collection.periodic_run run --limit 400 --source mogi_vn
    python -m src.collection.periodic_run check-schedule --interval-days 7

Every run is saved in collection_runs. A listing that does not appear again is
not assumed to be sold. Nothing here schedules itself.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import psycopg
from psycopg.types.json import Jsonb

from src.collection.base import FetchStats
from src.collection.collect import collect_from_sources, generate_run_id, output_path_for_run, write_jsonl, _COLLECTORS
from src.db.connection import connect
from src.db.run_pipeline import RUN_STATE_DIR, run_pipeline


@dataclass
class CollectionRunResult:
    run_id: str
    status: str
    records_collected: int
    fetch_stats: dict
    pipeline_state: dict
    error: Optional[str] = None


def _persist_run(
    conn: psycopg.Connection, run_id: str, job_name: str, sources: list[str],
    started_at: datetime, finished_at: Optional[datetime], status: str,
    records_collected: Optional[int], fetch_stats: Optional[dict],
    pipeline_state: Optional[dict], error: Optional[str],
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO collection_runs
                (run_id, job_name, sources, started_at, finished_at, status,
                 records_collected, fetch_stats, pipeline_state, error)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (run_id) DO UPDATE SET
                finished_at = EXCLUDED.finished_at,
                status = EXCLUDED.status,
                records_collected = EXCLUDED.records_collected,
                fetch_stats = EXCLUDED.fetch_stats,
                pipeline_state = EXCLUDED.pipeline_state,
                error = EXCLUDED.error
            """,
            (
                run_id, job_name, sources, started_at, finished_at, status,
                records_collected, Jsonb(fetch_stats) if fetch_stats is not None else None,
                Jsonb(pipeline_state) if pipeline_state is not None else None, error,
            ),
        )
    conn.commit()


def run_collection_cycle(
    limit: int, sources: Optional[list[str]] = None, job_name: str = "manual",
    use_llm: bool = True, conn: Optional[psycopg.Connection] = None,
) -> CollectionRunResult:
    """One full cycle: crawl (respecting each source's own robots.txt/
    rate limit/cache, unchanged from src/collection/collect.py) -> write
    JSONL -> ingest+extract+validate via src/db/run_pipeline.py's SAME
    step functions (no separate DB-write path invented here) -> record
    the outcome in `collection_runs`, success or failure either way (a
    failed run is still a row, not a silent gap in the job history).
    """
    sources = sources or list(_COLLECTORS)
    run_id = generate_run_id()
    started_at = datetime.now(timezone.utc)
    stats = FetchStats()
    owns_conn = conn is None
    conn = conn or connect()

    _persist_run(
        conn, run_id, job_name, sources, started_at, None, "running",
        None, None, None, None,
    )

    try:
        records = collect_from_sources(limit, sources=sources, stats=stats)
        output_path = output_path_for_run(run_id)
        write_jsonl(records, output_path)

        state = run_pipeline(
            run_id=f"periodic-{run_id}", raw_jsonl=output_path, export_dir=None, use_llm=use_llm,
        )
        pipeline_state = state.as_dict()
        failed_step = next((s for s in pipeline_state["steps"].values() if s["status"] == "failed"), None)
        status = "failed" if failed_step else "success"
        error = failed_step["error"] if failed_step else None

        finished_at = datetime.now(timezone.utc)
        _persist_run(
            conn, run_id, job_name, sources, started_at, finished_at, status,
            len(records), stats.as_dict(), pipeline_state, error,
        )
        return CollectionRunResult(
            run_id=run_id, status=status, records_collected=len(records),
            fetch_stats=stats.as_dict(), pipeline_state=pipeline_state, error=error,
        )
    except Exception as exc:  # noqa: BLE001 -- a crash mid-cycle must still leave a 'failed' row, not nothing
        finished_at = datetime.now(timezone.utc)
        _persist_run(
            conn, run_id, job_name, sources, started_at, finished_at, "failed",
            None, stats.as_dict(), None, str(exc)[:2000],
        )
        return CollectionRunResult(
            run_id=run_id, status="failed", records_collected=0,
            fetch_stats=stats.as_dict(), pipeline_state={}, error=str(exc)[:2000],
        )
    finally:
        if owns_conn:
            conn.close()


@dataclass
class MissedRunReport:
    job_name: str
    expected_interval_days: int
    last_run_id: Optional[str]
    last_run_finished_at: Optional[datetime]
    days_since_last_run: Optional[float]
    is_overdue: bool
    n_runs_total: int


def detect_missed_runs(
    conn: psycopg.Connection, job_name: str, expected_interval_days: int = 7, tolerance_days: int = 1,
) -> MissedRunReport:
    """Whether the last successful run is older than the interval."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT run_id, finished_at FROM collection_runs "
            "WHERE job_name = %s AND status = 'success' AND finished_at IS NOT NULL "
            "ORDER BY finished_at DESC LIMIT 1",
            (job_name,),
        )
        row = cur.fetchone()
        cur.execute("SELECT count(*) FROM collection_runs WHERE job_name = %s", (job_name,))
        (n_total,) = cur.fetchone()

    if row is None:
        return MissedRunReport(
            job_name=job_name, expected_interval_days=expected_interval_days,
            last_run_id=None, last_run_finished_at=None, days_since_last_run=None,
            is_overdue=True, n_runs_total=n_total,
        )

    last_run_id, last_finished_at = row
    days_since = (datetime.now(timezone.utc) - last_finished_at).total_seconds() / 86400
    is_overdue = days_since > (expected_interval_days + tolerance_days)
    return MissedRunReport(
        job_name=job_name, expected_interval_days=expected_interval_days,
        last_run_id=last_run_id, last_run_finished_at=last_finished_at,
        days_since_last_run=round(days_since, 2), is_overdue=is_overdue, n_runs_total=n_total,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run one collection cycle now")
    run_parser.add_argument("--limit", type=int, default=400)
    run_parser.add_argument("--source", choices=[*sorted(_COLLECTORS), "all"], default="all")
    run_parser.add_argument("--job-name", default="manual")
    run_parser.add_argument("--no-llm", action="store_true")

    check_parser = subparsers.add_parser("check-schedule", help="Report whether a job is overdue")
    check_parser.add_argument("--job-name", default="manual")
    check_parser.add_argument("--interval-days", type=int, default=7)
    check_parser.add_argument("--tolerance-days", type=int, default=1)

    args = parser.parse_args()
    conn = connect()
    try:
        if args.command == "run":
            sources = None if args.source == "all" else [args.source]
            result = run_collection_cycle(
                args.limit, sources=sources, job_name=args.job_name, use_llm=not args.no_llm, conn=conn,
            )
            print(json.dumps(
                {
                    "run_id": result.run_id, "status": result.status,
                    "records_collected": result.records_collected,
                    "fetch_stats": result.fetch_stats, "error": result.error,
                },
                indent=2, ensure_ascii=False,
            ))
        elif args.command == "check-schedule":
            report = detect_missed_runs(conn, args.job_name, args.interval_days, args.tolerance_days)
            print(json.dumps(
                {
                    "job_name": report.job_name, "expected_interval_days": report.expected_interval_days,
                    "last_run_id": report.last_run_id,
                    "last_run_finished_at": report.last_run_finished_at.isoformat() if report.last_run_finished_at else None,
                    "days_since_last_run": report.days_since_last_run, "is_overdue": report.is_overdue,
                    "n_runs_total": report.n_runs_total,
                },
                indent=2, ensure_ascii=False,
            ))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
