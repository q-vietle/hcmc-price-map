"""Price history and price summary of each property.

sync_price_events() records one price per listing and visit and never changes
it. compute_snapshot_windows() summarizes the latest price of each listing in a
time window, separately for each kind of area (parcel, usable, ...).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import psycopg


def sync_price_events(conn: psycopg.Connection, property_id: str) -> int:
    """Record one price for every valid visit to every current listing of a property.

    The price is read from the validation run of that visit, not from the latest
    state of the listing, so that a price and its date always belong together.
    Listings without a recorded visit are skipped. Existing rows never change.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT m.listing_id, vr.observation_id, lo.fetched_at, vr.validation_result
            FROM property_memberships m
            JOIN validation_runs vr ON vr.listing_id = m.listing_id
            JOIN listing_observations lo ON lo.observation_id = vr.observation_id
            WHERE m.property_id = %s AND m.removed_at IS NULL
              AND vr.observation_id IS NOT NULL
              AND (vr.validation_result ->> 'is_valid')::boolean IS TRUE
              AND vr.validation_result ->> 'cohort' = 'real'
            """,
            (property_id,),
        )
        rows = cur.fetchall()

        n_inserted = 0
        for listing_id, obs_id, fetched_at, validation_result in rows:
            cur.execute(
                """
                INSERT INTO property_price_events
                    (property_id, listing_id, observation_id, total_price_vnd, area_m2,
                     area_basis, price_per_m2_vnd, event_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (property_id, listing_id, observation_id) DO NOTHING
                """,
                (
                    property_id, listing_id, obs_id,
                    validation_result.get("total_price_vnd"),
                    validation_result.get("area_m2"),
                    validation_result.get("area_basis") or "unknown",
                    validation_result.get("price_per_m2_vnd"),
                    fetched_at,
                ),
            )
            n_inserted += cur.rowcount
    conn.commit()  # standalone-callable (see tests) -- must not rely on a caller's ambient transaction
    return n_inserted


def _quartiles(values: list[int]) -> tuple:
    if not values:
        return (None, None, None, None, None)
    if len(values) == 1:
        v = values[0]
        return (v, v, v, v, v)
    q25, median, q75 = statistics.quantiles(values, n=4, method="inclusive")
    return (min(values), round(q25), round(median), round(q75), max(values))


@dataclass(frozen=True)
class SnapshotWindow:
    area_basis: str
    n_listings: int
    # Websites, not sellers: one agent often posts on several sites.
    n_sources: int
    n_price_events: int
    source_price_event_ids: list[int]
    price_min: Optional[int]
    price_q25: Optional[int]
    price_median: Optional[int]
    price_q75: Optional[int]
    price_max: Optional[int]
    price_per_m2_median: Optional[float]
    # True if a listing may belong to another property (see run_resolution). Such properties are left out of the estimates.
    has_unverified_members: bool


def compute_snapshot_windows(
    conn: psycopg.Connection, property_id: str, window_start: datetime, window_end: datetime
) -> list[SnapshotWindow]:
    """One price summary per kind of area for the listings seen in the time window."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT ON (e.listing_id, e.area_basis)
                   e.price_event_id, e.listing_id, e.total_price_vnd, e.area_basis, e.price_per_m2_vnd,
                   r.source, m.match_confidence
            FROM property_price_events e
            JOIN raw_listings r ON r.listing_id = e.listing_id
            LEFT JOIN property_memberships m ON m.listing_id = e.listing_id AND m.removed_at IS NULL
            WHERE e.property_id = %s AND e.event_at >= %s AND e.event_at < %s
            -- an advert edited between two visits counts once, with its latest price
            ORDER BY e.listing_id, e.area_basis, e.event_at DESC
            """,
            (property_id, window_start, window_end),
        )
        rows = cur.fetchall()
        cur.execute("SELECT count(*) FROM property_memberships WHERE property_id = %s AND removed_at IS NULL", (property_id,))
        (n_members,) = cur.fetchone()

    by_basis: dict[str, list] = {}
    for row in rows:
        by_basis.setdefault(row[3], []).append(row)

    windows = []
    for basis, basis_rows in by_basis.items():
        prices = [r[2] for r in basis_rows if r[2] is not None]
        per_m2 = [r[4] for r in basis_rows if r[4] is not None]
        price_min, price_q25, price_median, price_q75, price_max = _quartiles(prices)
        windows.append(
            SnapshotWindow(
                area_basis=basis,
                n_listings=len({r[1] for r in basis_rows}),
                n_sources=len({r[5] for r in basis_rows}),
                n_price_events=len(basis_rows),
                source_price_event_ids=sorted(r[0] for r in basis_rows),
                price_min=price_min, price_q25=price_q25, price_median=price_median,
                price_q75=price_q75, price_max=price_max,
                price_per_m2_median=statistics.median(per_m2) if per_m2 else None,
                # A property left with one listing after a split has no grouping to doubt.
                has_unverified_members=n_members > 1 and any(r[6] == "high_unverified" for r in basis_rows),
            )
        )
    return windows


def persist_snapshot(
    conn: psycopg.Connection, property_id: str, resolution_version: str,
    window_start: datetime, window_end: datetime, window: SnapshotWindow,
) -> int:
    """Add a summary. Earlier ones are kept."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO property_snapshots
                (property_id, resolution_version, window_start, window_end, area_basis,
                 n_listings, n_sources, n_price_events, source_price_event_ids,
                 price_min, price_q25, price_median, price_q75, price_max, price_per_m2_median,
                 has_unverified_members)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING snapshot_id
            """,
            (
                property_id, resolution_version, window_start, window_end, window.area_basis,
                window.n_listings, window.n_sources, window.n_price_events, window.source_price_event_ids,
                window.price_min, window.price_q25, window.price_median, window.price_q75, window.price_max,
                window.price_per_m2_median, window.has_unverified_members,
            ),
        )
        (snapshot_id,) = cur.fetchone()
    conn.commit()  # standalone-callable (see sync_price_events()'s comment) -- must self-commit
    return snapshot_id


def sync_and_snapshot_all_properties(
    conn: psycopg.Connection, resolution_version: str, window_start: datetime, window_end: datetime
) -> dict:
    """Convenience entry point: sync price events for every active
    property, then compute+persist a snapshot per (property, area_basis)
    combination found in the window. Returns counts for a run report.
    """
    with conn.cursor() as cur:
        cur.execute("SELECT property_id FROM properties WHERE status = 'active'")
        property_ids = [r[0] for r in cur.fetchall()]

    # sync_price_events()/persist_snapshot() each self-commit (see their
    # own docstrings) -- no outer transaction wrapper needed here.
    n_events_synced = 0
    n_snapshots = 0
    for property_id in property_ids:
        n_events_synced += sync_price_events(conn, property_id)
        for window in compute_snapshot_windows(conn, property_id, window_start, window_end):
            persist_snapshot(conn, property_id, resolution_version, window_start, window_end, window)
            n_snapshots += 1

    return {
        "n_properties": len(property_ids),
        "n_events_synced": n_events_synced,
        "n_snapshots": n_snapshots,
    }
