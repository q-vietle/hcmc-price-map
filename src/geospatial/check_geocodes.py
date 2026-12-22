"""Check geocoded positions against district polygons in PostGIS.

    python -m src.geospatial.check_geocodes

Runs sql/check_geocodes.sql and saves counts to results/:

    geocode_check.csv    positions inside and outside the stated district
    metro_distance.csv   distance to the nearest station, street-level positions only
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import psycopg

from src.db.connection import connect
from src.geospatial.metro import METRO_LINE_1_STATIONS

ROOT = Path(__file__).resolve().parents[2]
POLYGONS = ROOT / "data/reference/hcmc_districts_2020.geojson"
QUERY = ROOT / "sql/check_geocodes.sql"
TOLERANCE_M = 250  # the polygons are generalized, so positions on a boundary can fall just outside

SUMMARIES = {
    "geocode_check.csv": """
        SELECT geo_precision,
               count(*) AS positions,
               count(*) FILTER (WHERE inside_stated) AS inside,
               count(*) FILTER (WHERE metres_outside > %(tolerance)s) AS outside,
               round(100.0 * count(*) FILTER (WHERE metres_outside > %(tolerance)s) / count(*), 1) AS outside_pct,
               round((percentile_cont(0.5) WITHIN GROUP (ORDER BY metres_outside)
                      FILTER (WHERE metres_outside > %(tolerance)s))::numeric / 1000, 1) AS median_km_outside
        FROM checked GROUP BY geo_precision ORDER BY positions DESC""",
    "metro_distance.csv": """
        SELECT property_type,
               count(*) AS street_level_positions,
               count(*) FILTER (WHERE metres_to_station <= 1000) AS within_1_km,
               round((percentile_cont(0.5) WITHIN GROUP (ORDER BY metres_to_station))::numeric / 1000, 1) AS median_km
        FROM checked WHERE geo_precision = 'STREET' AND property_type <> 'other'
        GROUP BY property_type ORDER BY property_type""",
}


def load_areas(conn: psycopg.Connection) -> None:
    conn.execute("CREATE TEMP TABLE district_part (district TEXT, geom GEOMETRY(Geometry, 4326))")
    conn.execute("CREATE TEMP TABLE metro_station (name TEXT, geom GEOMETRY(Point, 4326))")
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO district_part VALUES (%s, ST_MakeValid(ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326)))",
            [(f["properties"]["district"], json.dumps(f["geometry"]))
             for f in json.loads(POLYGONS.read_text(encoding="utf-8"))["features"]])
        cur.executemany("INSERT INTO metro_station VALUES (%s, ST_SetSRID(ST_MakePoint(%s, %s), 4326))",
                        [(s.name, s.longitude, s.latitude) for s in METRO_LINE_1_STATIONS])


def run_query(conn: psycopg.Connection) -> None:
    load_areas(conn)
    conn.execute(QUERY.read_text(encoding="utf-8"))


def misplaced_properties(conn: psycopg.Connection) -> set[str]:
    """Properties whose position lies outside the district named in the listing."""
    run_query(conn)
    return {pid for (pid,) in conn.execute("SELECT property_id FROM checked WHERE metres_outside > %s", (TOLERANCE_M,))}


def check(conn: psycopg.Connection) -> dict[str, list[tuple]]:
    """Header and rows of each summary. The temporary tables stay until the connection closes."""
    run_query(conn)
    out = {}
    for name, query in SUMMARIES.items():
        cursor = conn.execute(query, {"tolerance": TOLERANCE_M})
        out[name] = [tuple(c.name for c in cursor.description), *cursor.fetchall()]
    return out


def main() -> None:
    conn = connect()
    try:
        tables = check(conn)
    finally:
        conn.close()
    for name, rows in tables.items():
        with (ROOT / "results" / name).open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle, lineterminator="\n").writerows(rows)
        print(name, *rows, sep="\n  ")


if __name__ == "__main__":
    main()
