"""Geocode the properties in the database and keep every version of the result.

    python -m src.geospatial.cli geocode --version VERSION
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import psycopg
from psycopg.types.json import Jsonb

from src.geospatial.address_crosswalk import CROSSWALK_VERSION, normalize_district
from src.geospatial.geocode import GeocodeConfig, GeocodeResult, NominatimClient, geocode_property

logger = logging.getLogger(__name__)

# Large batches take long at one request per second, so give a warning.
_MAX_UNCACHED_WARNING_THRESHOLD = 2000


@dataclass(frozen=True)
class GeoInput:
    property_id: str
    street: Optional[str]
    ward: Optional[str]
    district_raw: Optional[str]


def select_geocode_input(conn: psycopg.Connection, property_id: str) -> Optional[GeoInput]:
    """Every CURRENT member of a resolved property is asserted (by
    construction of the resolver -- see src/property_resolution/identity.py)
    to describe the same physical location, so any one of them can
    supply the address text. Picks the member with the most COMPLETE
    address (street present, then ward, then district) so one
    incompletely-extracted sibling never degrades the query when a
    better one exists in the same group.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT v.street, v.ward, v.district_raw
            FROM property_memberships m
            JOIN validated_listings v ON v.listing_id = m.listing_id
            WHERE m.property_id = %s AND m.removed_at IS NULL
            ORDER BY (NULLIF(v.street, '') IS NOT NULL) DESC,
                     (NULLIF(v.ward, '') IS NOT NULL) DESC,
                     (NULLIF(v.district_raw, '') IS NOT NULL) DESC
            LIMIT 1
            """,
            (property_id,),
        )
        row = cur.fetchone()
    if row is None:
        return None
    return GeoInput(property_id=property_id, street=row[0], ward=row[1], district_raw=row[2])


def fetch_properties_needing_geocode(conn: psycopg.Connection, force: bool = False) -> list[str]:
    """Active properties with no geocode result at all (force=False,
    the default incremental behavior) -- or, with force=True, EVERY
    active property regardless of current state, for a deliberate full
    re-run under a new geocode_version (e.g. after a crosswalk fix that
    should be applied retroactively).
    """
    where = "status = 'active'" if force else "status = 'active' AND latitude IS NULL"
    with conn.cursor() as cur:
        cur.execute(f"SELECT property_id FROM properties WHERE {where} ORDER BY property_id")
        return [r[0] for r in cur.fetchall()]


def _persist_geocode(
    conn: psycopg.Connection, property_id: str, geocode_version: str, result: GeocodeResult,
    crosswalk_version: Optional[str], evidence: Optional[dict],
) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO property_geocodes
                (property_id, geocode_version, provider, query_text, crosswalk_version,
                 latitude, longitude, geo_precision, evidence)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING geocode_id
            """,
            (
                property_id, geocode_version, result.geocode_source, result.query_text or "", crosswalk_version,
                result.latitude, result.longitude, result.geo_precision.value,
                Jsonb(evidence) if evidence is not None else None,
            ),
        )
        (geocode_id,) = cur.fetchone()
        cur.execute(
            "UPDATE properties SET latitude = %s, longitude = %s, geo_precision = %s, geocode_source = %s "
            "WHERE property_id = %s",
            (
                result.latitude, result.longitude, result.geo_precision.value,
                result.geocode_source if result.latitude is not None else None, property_id,
            ),
        )
    conn.commit()  # standalone-callable, same self-commit discipline as sync_price_events()
    return geocode_id


def geocode_one_property(
    conn: psycopg.Connection, property_id: str, geocode_version: str,
    client: Optional[NominatimClient] = None, config: Optional[GeocodeConfig] = None,
) -> Optional[GeocodeResult]:
    """Geocode a single property and persist the result (history row +
    refreshed current projection). Returns None (writes nothing) if the
    property has zero current members -- an active property should
    always have at least one, but this must never fabricate coordinates
    for one that doesn't.
    """
    geo_input = select_geocode_input(conn, property_id)
    if geo_input is None:
        logger.warning("Property %s has no current members -- skipping, not geocoding blind", property_id)
        return None

    district_normalized = normalize_district(geo_input.district_raw)
    query_district = district_normalized or geo_input.district_raw
    crosswalk_version_used = CROSSWALK_VERSION if district_normalized is not None else None

    result = geocode_property(
        street=geo_input.street, ward=geo_input.ward, district_raw=query_district,
        client=client, config=config,
    )
    evidence = {
        "district_raw": geo_input.district_raw,
        "district_normalized": district_normalized,
        "street": geo_input.street,
        "ward": geo_input.ward,
    }
    _persist_geocode(conn, property_id, geocode_version, result, crosswalk_version_used, evidence)
    return result


@dataclass
class GeocodeRunResult:
    geocode_version: str
    n_attempted: int
    precision_counts: dict


def geocode_properties(
    conn: psycopg.Connection, geocode_version: str, force: bool = False, limit: Optional[int] = None,
    client: Optional[NominatimClient] = None, config: Optional[GeocodeConfig] = None,
) -> GeocodeRunResult:
    """Geocode every property returned by fetch_properties_needing_geocode()
    (or up to `limit` of them), one at a time, each self-committing --
    matches src/property_resolution/snapshots.py's sync_and_snapshot_all_properties()
    pattern: no outer transaction wrapper, each unit of work durable on
    its own so a crash partway through never rolls back already-completed
    geocodes.
    """
    property_ids = fetch_properties_needing_geocode(conn, force=force)
    if limit is not None:
        property_ids = property_ids[:limit]

    if len(property_ids) > _MAX_UNCACHED_WARNING_THRESHOLD:
        logger.warning(
            "Geocoding %d properties with no pre-existing cache guarantee -- Nominatim's usage "
            "policy expects ~1 req/s for bulk use; this could take over %d minutes if cache "
            "misses are common. Proceeding, but consider --limit for a smaller batch.",
            len(property_ids), len(property_ids) // 60,
        )

    client = client or NominatimClient(config or GeocodeConfig())
    precision_counts: dict = {}
    for property_id in property_ids:
        result = geocode_one_property(conn, property_id, geocode_version, client=client, config=config)
        if result is not None:
            precision_counts[result.geo_precision.value] = precision_counts.get(result.geo_precision.value, 0) + 1

    return GeocodeRunResult(
        geocode_version=geocode_version, n_attempted=len(property_ids), precision_counts=precision_counts,
    )
