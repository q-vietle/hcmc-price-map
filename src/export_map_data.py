"""Write the files that the map in app/index.html reads.

    python -m src.export_map_data --split-version t24a-v2-amenities

Reads the database and replaces app/data/. Run src.export_verification_data
afterwards, because this step also removes the test results stored there.

    observed_points.geojson    properties whose street is known, one point each
    observed_ward.geojson      ward medians at an approximate position
    observed_district.geojson  district medians at an approximate position
    price_surface.geojson      smoothed prices on H3 cells
    metro_stations.geojson, pois.geojson
    properties_index.json      every property with the price of each listing
    estimates/<id>.json        the estimate and its comparables
    manifest.json              versions and counts

A ward or district position is shared by many properties, so those properties
are only shown together. Properties without a position appear only in the list.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.db.connection import connect
from src.features.registry import FEATURE_SET_VERSION
from src.geospatial.check_geocodes import misplaced_properties
from src.geospatial.metro import METRO_LINE_1_STATIONS
from src.geospatial.price_kde import build_price_surface
from src.modeling.comparable_engine import MODEL_VERSION, find_comparables

OUTPUT_DIR = Path("app/data")
DEFAULT_AREA_BASIS = "unknown"
DEFAULT_MODEL_VERSION = MODEL_VERSION


def fetch_property_rows(conn, feature_set_version: str, area_basis: str) -> list[dict]:
    """One row per active property: latest features, latest price and latest position."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT ON (p.property_id)
                p.property_id, p.geo_precision, p.latitude, p.longitude,
                fs.values, ps.price_per_m2_median, ps.price_median, ps.has_unverified_members, ps.computed_at,
                ps.n_sources, ps.n_listings, pg.evidence ->> 'ward'
            FROM properties p
            LEFT JOIN feature_snapshots fs ON fs.property_id = p.property_id AND fs.feature_set_version = %s
            LEFT JOIN property_snapshots ps ON ps.property_id = p.property_id AND ps.area_basis = %s
            LEFT JOIN property_geocodes pg ON pg.property_id = p.property_id
            WHERE p.status = 'active'
            ORDER BY p.property_id, fs.snapshot_id DESC NULLS LAST, ps.computed_at DESC NULLS LAST,
                     pg.computed_at DESC NULLS LAST
            """,
            (feature_set_version, area_basis),
        )
        rows = cur.fetchall()

    result = []
    for pid, precision, lat, lon, values, ppm2, price, unverified, price_at, n_sources, n_listings, ward in rows:
        values = values or {}
        property_type = values.get("PHY01")
        area_key = "PHY02" if property_type == "land" else "PHY03"
        log_area = values.get(area_key)
        district = values.get("LOC01")
        result.append({
            "property_id": pid,
            "property_type": property_type,
            "district": district,
            "ward": ward,
            # "Phuong 4" exists in many districts
            "ward_full": f"{ward}, {district}" if ward and district else ward,
            "area_m2": round(math.exp(log_area), 1) if log_area is not None else None,
            "bedrooms": values.get("PHY06"),
            "geo_precision": precision,
            "latitude": lat,
            "longitude": lon,
            "area_basis": area_basis if ppm2 is not None else None,
            "price_per_m2_median": ppm2,
            "price_median": price,
            "has_unverified_members": bool(unverified) if unverified is not None else False,
            "price_computed_at": price_at.isoformat() if price_at else None,
            "n_sources": n_sources,
            "n_listings": n_listings,
        })
    return result


def fetch_listing_price_breakdown(conn, area_basis: str) -> dict[str, list[dict]]:
    """The latest price of every listing, grouped by property."""
    rows = conn.execute(
        """
        SELECT property_id, listing_id, source, total_price_vnd, price_per_m2_vnd, event_at
        FROM (
            SELECT DISTINCT ON (ppe.listing_id)
                ppe.property_id, ppe.listing_id, l.source, ppe.total_price_vnd, ppe.price_per_m2_vnd, ppe.event_at
            FROM property_price_events ppe
            JOIN listings l ON l.listing_id = ppe.listing_id
            WHERE ppe.area_basis = %s
            ORDER BY ppe.listing_id, ppe.event_at DESC
        ) latest
        ORDER BY property_id, price_per_m2_vnd, listing_id
        """,
        (area_basis,),
    ).fetchall()
    result: dict[str, list[dict]] = {}
    for property_id, listing_id, source, total_price, price_per_m2, event_at in rows:
        result.setdefault(property_id, []).append({
            "listing_id": listing_id,
            "source": source,
            "total_price_vnd": total_price,
            "price_per_m2_vnd": price_per_m2,
            "event_at": event_at.isoformat() if event_at else None,
        })
    return result


def demote_misplaced(rows: list[dict], misplaced: set[str]) -> list[dict]:
    """Drop positions that lie outside the district named in the listing.

    The geocoder sometimes returns a ward with the same number in another
    district. The listing still names the district, so the property is kept and
    shown at district level.
    """
    return [
        {**r, "geo_precision": "DISTRICT", "latitude": None, "longitude": None, "location_flag": "district_mismatch"}
        if r["property_id"] in misplaced else r
        for r in rows
    ]


def build_street_points_geojson(rows: list[dict], listing_breakdown: dict[str, list[dict]]) -> dict:
    """One point per property whose street is known. `listings` is JSON text because MapLibre flattens feature properties."""
    features = []
    for r in rows:
        if r["geo_precision"] != "STREET" or r["price_per_m2_median"] is None:
            continue
        if r["latitude"] is None or r["longitude"] is None:
            continue
        listings = sorted(
            listing_breakdown.get(r["property_id"], []), key=lambda l: l["price_per_m2_vnd"] or 0
        )
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [r["longitude"], r["latitude"]]},
            "properties": {
                "property_id": r["property_id"],
                "property_type": r["property_type"],
                "district": r["district"],
                "ward": r["ward"],
                "area_m2": r["area_m2"],
                "bedrooms": r["bedrooms"],
                "price_per_m2": r["price_per_m2_median"],
                "price_total": r["price_median"],
                "n_listings": r["n_listings"],
                "n_sources": r["n_sources"],
                "listings": json.dumps(listings, ensure_ascii=False),
                "geo_precision_tier": "STREET_EXACT",
            },
        })
    return {"type": "FeatureCollection", "features": features}


def build_area_markers_geojson(rows: list[dict], precision: str, group_field: str, tier_label: str) -> dict:
    """One marker per area and property type, for properties known only to that level.

    The marker sits at the median position of the properties in the area, so one
    bad position cannot move it far. It is not the place of any property.
    """
    by_anchor: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        key = r.get(group_field)
        if key and r["latitude"] is not None and r["longitude"] is not None:
            by_anchor.setdefault(key, []).append((r["latitude"], r["longitude"]))

    in_tier = [r for r in rows if r["geo_precision"] == precision and r["price_per_m2_median"] is not None]
    by_key: dict[tuple[str, str], list[float]] = {}
    for r in in_tier:
        key = (r["property_type"], r.get(group_field))
        if not r["property_type"] or not r.get(group_field):
            continue
        by_key.setdefault(key, []).append(r["price_per_m2_median"])

    features = []
    for (property_type, group_key), prices in by_key.items():
        anchors = by_anchor.get(group_key)
        if not anchors:
            continue
        lat = statistics.median(a[0] for a in anchors)
        lon = statistics.median(a[1] for a in anchors)
        sorted_prices = sorted(prices)
        q25 = sorted_prices[len(sorted_prices) // 4]
        q75 = sorted_prices[(len(sorted_prices) * 3) // 4]
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {
                "area_label": group_key,
                "property_type": property_type,
                "median_price_per_m2": statistics.median(prices),
                "price_per_m2_q25": q25,
                "price_per_m2_q75": q75,
                "n_properties": len(prices),
                "geo_precision_tier": tier_label,
            },
        })
    return {"type": "FeatureCollection", "features": features}


def build_district_geojson(rows: list[dict]) -> dict:
    """Markers for properties known only to the district."""
    return build_area_markers_geojson(rows, "DISTRICT", "district", "DISTRICT_APPROXIMATE")


def build_ward_geojson(rows: list[dict]) -> dict:
    """Markers for properties known only to the ward. A ward is identified together with its district."""
    return build_area_markers_geojson(rows, "WARD", "ward_full", "WARD_APPROXIMATE")


def build_price_surface_geojson(rows: list[dict]) -> dict:
    """Smoothed price per m2 on H3 cells, one layer per property type (src/geospatial/price_kde.py)."""
    features = []
    for property_type in ("land", "house", "apartment"):
        for cell in build_price_surface(rows, property_type):
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [cell.longitude, cell.latitude]},
                "properties": {
                    "h3_cell": cell.h3_cell,
                    "property_type": cell.property_type,
                    "smoothed_price_per_m2": cell.smoothed_price_per_m2,
                    "smoothed_log_price_per_m2": cell.smoothed_log_price_per_m2,
                    "n_support": cell.n_support,
                    "bandwidth_km": cell.bandwidth_km,
                    "confidence": cell.confidence,
                },
            })
    return {"type": "FeatureCollection", "features": features}


def build_metro_geojson() -> dict:
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [s.longitude, s.latitude]},
                "properties": {"name": s.name},
            }
            for s in METRO_LINE_1_STATIONS
        ],
    }


def resolve_poi_version(conn, poi_version: Optional[str]) -> Optional[str]:
    """The requested version, or the most recent one, or None."""
    if poi_version:
        return poi_version
    with conn.cursor() as cur:
        cur.execute("SELECT poi_version FROM external_pois ORDER BY fetched_at DESC LIMIT 1")
        row = cur.fetchone()
    return row[0] if row else None


def fetch_poi_rows(conn, poi_version: str) -> list[dict]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT category, osm_id, name, latitude, longitude, fetched_at "
            "FROM external_pois WHERE poi_version = %s",
            (poi_version,),
        )
        rows = cur.fetchall()
    return [
        {
            "category": category, "osm_id": osm_id, "name": name,
            "latitude": lat, "longitude": lon, "fetched_at": fetched_at.isoformat(),
        }
        for category, osm_id, name, lat, lon, fetched_at in rows
    ]


def build_pois_geojson(poi_rows: list[dict], poi_version: Optional[str]) -> dict:
    """Schools, hospitals, markets and parks as points."""
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [r["longitude"], r["latitude"]]},
                "properties": {
                    "category": r["category"],
                    "name": r["name"],
                    "osm_id": r["osm_id"],
                    "fetched_at": r["fetched_at"],
                    "poi_version": poi_version,
                },
            }
            for r in poi_rows
        ],
    }


def build_properties_index(rows: list[dict], listing_breakdown: dict[str, list[dict]]) -> list[dict]:
    """Every property with a known type, with the price of each of its listings."""
    return [
        {**r, "listings": listing_breakdown.get(r["property_id"], [])}
        for r in rows if r["property_type"] is not None
    ]


def export_estimates(conn, rows: list[dict], split_version: str, feature_set_version: str, model_version: str, area_basis: str, estimates_dir: Path) -> tuple[dict, dict]:
    estimates_dir.mkdir(parents=True, exist_ok=True)
    n_estimated = n_abstained = 0
    fits: dict = {}  # slopes and K, fitted once per property type
    for r in rows:
        if r["property_type"] is None:
            continue
        estimate = find_comparables(conn, r["property_id"], split_version, feature_set_version, model_version, area_basis, fits=fits)
        payload = {
            "subject_property_id": estimate.subject_property_id,
            "status": estimate.status,
            "abstain_reason": estimate.abstain_reason,
            "tier_used": estimate.tier_used,
            "n_comparables_used": estimate.n_comparables_used,
            "estimated_price_per_m2": estimate.estimated_price_per_m2,
            "estimated_total_price": estimate.estimated_total_price,
            "comparable_price_per_m2_low": estimate.comparable_price_per_m2_low,
            "comparable_price_per_m2_high": estimate.comparable_price_per_m2_high,
            "displayed_comparables": estimate.displayed_comparables,
        }
        (estimates_dir / f"{r['property_id']}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        if estimate.status == "estimated":
            n_estimated += 1
        else:
            n_abstained += 1
    return {"n_estimated": n_estimated, "n_abstained": n_abstained}, fits


def run(
    split_version: str, feature_set_version: str = FEATURE_SET_VERSION, area_basis: str = DEFAULT_AREA_BASIS,
    model_version: str = DEFAULT_MODEL_VERSION, poi_version: Optional[str] = None,
) -> None:
    conn = connect()
    try:
        with connect() as geo:
            misplaced = misplaced_properties(geo)
        rows = demote_misplaced(fetch_property_rows(conn, feature_set_version, area_basis), misplaced)
        listing_breakdown = fetch_listing_price_breakdown(conn, area_basis)
        resolved_poi_version = resolve_poi_version(conn, poi_version)
        poi_rows = fetch_poi_rows(conn, resolved_poi_version) if resolved_poi_version else []

        # Build in a temporary folder and replace app/data only if every step succeeds.
        tmp_dir = OUTPUT_DIR.parent / ".map_export_tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True)

        street_points_geojson = build_street_points_geojson(rows, listing_breakdown)
        ward_geojson = build_ward_geojson(rows)
        district_geojson = build_district_geojson(rows)
        price_surface_geojson = build_price_surface_geojson(rows)
        metro_geojson = build_metro_geojson()
        pois_geojson = build_pois_geojson(poi_rows, resolved_poi_version)
        properties_index = build_properties_index(rows, listing_breakdown)

        (tmp_dir / "observed_points.geojson").write_text(json.dumps(street_points_geojson, ensure_ascii=False), encoding="utf-8")
        (tmp_dir / "observed_ward.geojson").write_text(json.dumps(ward_geojson), encoding="utf-8")
        (tmp_dir / "observed_district.geojson").write_text(json.dumps(district_geojson), encoding="utf-8")
        (tmp_dir / "price_surface.geojson").write_text(json.dumps(price_surface_geojson), encoding="utf-8")
        (tmp_dir / "metro_stations.geojson").write_text(json.dumps(metro_geojson), encoding="utf-8")
        (tmp_dir / "pois.geojson").write_text(json.dumps(pois_geojson, ensure_ascii=False), encoding="utf-8")
        (tmp_dir / "properties_index.json").write_text(json.dumps(properties_index, ensure_ascii=False), encoding="utf-8")

        estimate_counts, fits = export_estimates(conn, rows, split_version, feature_set_version, model_version, area_basis, tmp_dir / "estimates")

        precision_counts: dict[str, int] = {}
        for r in rows:
            key = r["geo_precision"] or "none"
            precision_counts[key] = precision_counts.get(key, 0) + 1
        type_counts: dict[str, int] = {}
        for r in rows:
            if r["property_type"]:
                type_counts[r["property_type"]] = type_counts.get(r["property_type"], 0) + 1
        poi_category_counts: dict[str, int] = {}
        for r in poi_rows:
            poi_category_counts[r["category"]] = poi_category_counts.get(r["category"], 0) + 1

        manifest = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "feature_set_version": feature_set_version,
            "split_version": split_version,
            "model_version": model_version,
            "area_basis": area_basis,
            "n_properties_total": len(rows),
            "n_properties_with_price": sum(1 for r in rows if r["price_per_m2_median"] is not None),
            "precision_counts": precision_counts,
            "property_type_counts": type_counts,
            "n_misplaced": len(misplaced),
            "n_street_points": len(street_points_geojson["features"]),
            "n_ward_markers": len(ward_geojson["features"]),
            "n_district_markers": len(district_geojson["features"]),
            "n_price_surface_cells": len(price_surface_geojson["features"]),
            "estimate_counts": estimate_counts,
            "poi_version": resolved_poi_version,
            "poi_category_counts": poi_category_counts,
            "comparables_per_estimate": {ptype: fit.k for ptype, fit in fits.items() if fit},
            "notes": [
                "All prices are asking prices.",
                "Ward and district markers use the median position of their properties, not the place of any one of them.",
                "A position outside the district named in the listing (sql/check_geocodes.sql) is dropped, and the property is shown at district level (location_flag = district_mismatch).",
                "comparable_price_per_m2_low and _high hold the middle half of the comparables. They are not a prediction interval.",
                "Places of interest are OpenStreetMap points inside a bounding box and do not affect the estimates.",
            ],
        }
        (tmp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        # Publish: move the old dir aside, promote tmp, then remove the old one.
        backup_dir = OUTPUT_DIR.parent / ".map_data_previous"
        if OUTPUT_DIR.exists():
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            OUTPUT_DIR.rename(backup_dir)
        tmp_dir.rename(OUTPUT_DIR)
        if backup_dir.exists():
            shutil.rmtree(backup_dir)

        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-version", required=True)
    parser.add_argument("--feature-version", default=FEATURE_SET_VERSION)
    parser.add_argument("--area-basis", default=DEFAULT_AREA_BASIS)
    parser.add_argument("--model-version", default=DEFAULT_MODEL_VERSION)
    parser.add_argument("--poi-version", default=None, help="version of the places of interest; default: the latest")
    args = parser.parse_args()
    run(args.split_version, args.feature_version, args.area_basis, args.model_version, args.poi_version)


if __name__ == "__main__":
    main()
