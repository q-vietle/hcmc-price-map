"""Compute the features of a property as they were known at a given time.

Reads the dated history tables, so a later correction does not change an
earlier result. Every run adds a row. Prices are never read here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import psycopg
from psycopg.types.json import Jsonb

from src.features.registry import FEATURE_IDS, FEATURE_SET_VERSION
from src.geospatial.address_crosswalk import CROSSWALK_VERSION, normalize_district
from src.geospatial.metro import nearest_station
from src.geospatial.osm_pois import Poi, nearest_poi_km

_AMN_CATEGORY_BY_FEATURE = {"AMN01": "school", "AMN02": "hospital", "AMN03": "market", "AMN04": "park"}


def _select_as_of_pois(conn: psycopg.Connection, poi_version: Optional[str], t0: datetime) -> list[Poi]:
    """POIs fetched under `poi_version` (src/geospatial/osm_pois.py)
    that existed as of t0. No poi_version given -> empty list, meaning
    every AMN feature is simply missing (not an error) -- a caller that
    has not fetched them yet still gets a valid snapshot for every
    other feature.
    """
    if poi_version is None:
        return []
    with conn.cursor() as cur:
        cur.execute(
            "SELECT category, name, latitude, longitude, osm_id FROM external_pois "
            "WHERE poi_version = %s AND fetched_at <= %s",
            (poi_version, t0),
        )
        rows = cur.fetchall()
    return [Poi(category=r[0], name=r[1], latitude=r[2], longitude=r[3], osm_id=r[4]) for r in rows]

_COMPLETENESS_FIELDS = ("area_m2", "bedrooms", "frontage_m", "district_raw")


@dataclass(frozen=True)
class AsOfRepresentative:
    listing_id: str
    validation_run_id: int
    validated_at: datetime
    fields: dict


def _select_as_of_representative(
    conn: psycopg.Connection, property_id: str, t0: datetime
) -> Optional[AsOfRepresentative]:
    """Among listings that were CURRENT members of this property at t0
    (added_at <= t0 < removed_at-or-still-current), find each one's
    latest validation as of t0 that is `eligible_for_prediction`, then
    pick the most COMPLETE one -- same "most complete member" principle
    as select_geocode_input(), just also as-of-time-aware.

    Filters on `eligible_for_prediction`, NOT `is_valid` -- `is_valid`
    requires a price (validate.py's "missing_price" flag alone makes
    is_valid=False), which would silently exclude every priceless
    subject from EVERY feature, not just a price feature. This project
    already has the exactly-right field for this
    (validate.py: "Prediction must work for a subject with NO
    ask price -- only property_type and area are required").
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT ON (m.listing_id)
                m.listing_id, vr.validation_run_id, vr.validated_at, vr.validation_result
            FROM property_memberships m
            JOIN validation_runs vr ON vr.listing_id = m.listing_id
            WHERE m.property_id = %s
              AND m.added_at <= %s
              AND (m.removed_at IS NULL OR m.removed_at > %s)
              AND vr.validated_at <= %s
              AND (vr.validation_result ->> 'eligible_for_prediction')::boolean IS TRUE
              AND vr.validation_result ->> 'cohort' = 'real'
            ORDER BY m.listing_id, vr.validated_at DESC
            """,
            (property_id, t0, t0, t0),
        )
        rows = cur.fetchall()

    if not rows:
        return None

    def _completeness(fields: dict) -> int:
        return sum(1 for f in _COMPLETENESS_FIELDS if fields.get(f) is not None)

    best = max(rows, key=lambda r: _completeness(r[3]))
    listing_id, validation_run_id, validated_at, fields = best
    return AsOfRepresentative(
        listing_id=listing_id, validation_run_id=validation_run_id, validated_at=validated_at, fields=fields,
    )


@dataclass(frozen=True)
class AsOfGeocode:
    geocode_id: int
    geocode_version: str
    latitude: Optional[float]
    longitude: Optional[float]
    geo_precision: str


def _select_as_of_geocode(conn: psycopg.Connection, property_id: str, t0: datetime) -> Optional[AsOfGeocode]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT geocode_id, geocode_version, latitude, longitude, geo_precision
            FROM property_geocodes
            WHERE property_id = %s AND computed_at <= %s
            ORDER BY computed_at DESC LIMIT 1
            """,
            (property_id, t0),
        )
        row = cur.fetchone()
    if row is None:
        return None
    return AsOfGeocode(geocode_id=row[0], geocode_version=row[1], latitude=row[2], longitude=row[3], geo_precision=row[4])


def _compute_features(
    rep: Optional[AsOfRepresentative], geo: Optional[AsOfGeocode], pois: list[Poi],
) -> tuple[dict, dict]:
    """Returns (values, missing_reasons) -- every id in FEATURE_IDS
    lands in EXACTLY ONE of the two dicts, never both, never neither
    (build_feature_snapshot() asserts this before persisting).
    """
    values: dict = {}
    missing: dict = {}

    if rep is None:
        # No member had a valid, real-cohort validation as of t0 at
        # all -- every feature is missing for the same reason, not a
        # per-field guess about what it would have been.
        for feature_id in FEATURE_IDS:
            missing[feature_id] = "no_valid_member_evidence_as_of_t0"
        return values, missing

    fields = rep.fields
    property_type = fields.get("property_type")

    if property_type:
        values["PHY01"] = property_type
    else:
        missing["PHY01"] = "missing_property_type"

    area_m2 = fields.get("area_m2")
    if property_type == "land":
        if area_m2 is not None and area_m2 > 0:
            values["PHY02"] = math.log(area_m2)
        else:
            missing["PHY02"] = "missing_area"
        missing["PHY03"] = "not_applicable_for_property_type"
    elif property_type in ("house", "apartment"):
        if area_m2 is not None and area_m2 > 0:
            values["PHY03"] = math.log(area_m2)
        else:
            missing["PHY03"] = "missing_area"
        missing["PHY02"] = "not_applicable_for_property_type"
    else:
        missing["PHY02"] = "unknown_property_type"
        missing["PHY03"] = "unknown_property_type"

    frontage_m = fields.get("frontage_m")
    if frontage_m is not None and frontage_m > 0:
        values["PHY04"] = math.log1p(frontage_m)
    else:
        missing["PHY04"] = "missing_frontage"

    bedrooms = fields.get("bedrooms")
    if property_type in ("house", "apartment"):
        if bedrooms is not None:
            values["PHY06"] = bedrooms
        else:
            missing["PHY06"] = "missing_bedrooms"
    else:
        missing["PHY06"] = "not_applicable_for_property_type"

    district_raw = fields.get("district_raw")
    district_normalized = normalize_district(district_raw) if district_raw else None
    if district_normalized is not None:
        values["LOC01"] = district_normalized
    else:
        missing["LOC01"] = "missing_district" if not district_raw else "unrecognized_district_text"

    if geo is not None and geo.geo_precision != "UNKNOWN" and geo.latitude is not None:
        values["LOC02_LAT"] = geo.latitude
        values["LOC02_LON"] = geo.longitude
        values["LOC02_PRECISION"] = geo.geo_precision
        _, distance_km = nearest_station(geo.latitude, geo.longitude)
        values["ACC03"] = math.log1p(distance_km)
    else:
        reason = "no_geocode_as_of_t0" if geo is None else "geocode_unresolved_as_of_t0"
        missing["LOC02_LAT"] = reason
        missing["LOC02_LON"] = reason
        missing["LOC02_PRECISION"] = reason
        missing["ACC03"] = reason

    geo_ok = geo is not None and geo.geo_precision != "UNKNOWN" and geo.latitude is not None
    for feature_id, category in _AMN_CATEGORY_BY_FEATURE.items():
        if not geo_ok:
            missing[feature_id] = "no_geocode_as_of_t0" if geo is None else "geocode_unresolved_as_of_t0"
            continue
        distance_km = nearest_poi_km(geo.latitude, geo.longitude, pois, category)
        if distance_km is None:
            missing[feature_id] = "no_poi_data_fetched_for_this_version"
        else:
            values[feature_id] = math.log1p(distance_km)

    return values, missing


def build_feature_snapshot(
    conn: psycopg.Connection, property_id: str, t0: datetime, feature_set_version: str = FEATURE_SET_VERSION,
    poi_version: Optional[str] = None,
) -> int:
    """Compute and persist ONE new, immutable feature_snapshots row.
    Never updates a prior row -- recomputing later (e.g. after new
    source data arrives, or under a bumped feature_set_version) always
    INSERTs, so an already-persisted snapshot for a given t0 can never
    change out from under a consumer that already read it.

    poi_version: which OSM POI fetch to use for AMN01-04. None
    is a valid, explicit choice (every AMN feature simply reports
    missing) -- not an error, since fetching them is optional
    infrastructure a caller may not have run yet.
    """
    rep = _select_as_of_representative(conn, property_id, t0)
    geo = _select_as_of_geocode(conn, property_id, t0)
    pois = _select_as_of_pois(conn, poi_version, t0)
    values, missing = _compute_features(rep, geo, pois)

    covered = set(values) | set(missing)
    if covered != set(FEATURE_IDS) or set(values) & set(missing):
        raise AssertionError(
            f"Every feature must land in exactly one of values/missing_reasons -- got "
            f"values={sorted(values)} missing={sorted(missing)} expected={sorted(FEATURE_IDS)}"
        )

    source_versions = {
        "feature_set_version": feature_set_version,
        "crosswalk_version": CROSSWALK_VERSION if "LOC01" in values else None,
        "representative_listing_id": rep.listing_id if rep else None,
        "representative_validation_run_id": rep.validation_run_id if rep else None,
        "geocode_id": geo.geocode_id if geo else None,
        "geocode_version": geo.geocode_version if geo else None,
        "poi_version": poi_version,
    }

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO feature_snapshots (property_id, t0, feature_set_version, values, missing_reasons, source_versions)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING snapshot_id
            """,
            (property_id, t0, feature_set_version, Jsonb(values), Jsonb(missing), Jsonb(source_versions)),
        )
        (snapshot_id,) = cur.fetchone()
    conn.commit()  # standalone-callable, same self-commit discipline as the other writers
    return snapshot_id
