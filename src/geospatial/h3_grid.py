"""H3 cells of resolution 8 (about 0.7 km2), used for the price surface."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Optional

import h3

H3_RESOLUTION = 8


def latlon_to_h3_cell(latitude: float, longitude: float) -> str:
    return h3.latlng_to_cell(latitude, longitude, H3_RESOLUTION)


def h3_cell_boundary(cell: str) -> list[tuple[float, float]]:
    """Return the cell's polygon boundary as (lat, lon) pairs."""
    return list(h3.cell_to_boundary(cell))


@dataclass(frozen=True)
class H3CellAggregate:
    h3_cell: str
    property_type: str
    median_price_per_m2: float
    price_per_m2_q25: float
    price_per_m2_q75: float
    n_properties: int


def _quartile_pair(values: list[float]) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], values[0]
    q25, _, q75 = statistics.quantiles(values, n=4, method="inclusive")
    return q25, q75


def aggregate_by_h3_cell(
    properties: list[dict],
    *,
    h3_cell_field: str = "h3_cell",
    price_per_m2_field: str = "price_per_m2_median",
    property_type_field: str = "property_type",
) -> list[H3CellAggregate]:
    """Group properties by (property_type, h3_cell) and compute
    median/q25/q75 price per m2.

    Grouping includes property_type IN THE KEY, not as a filter callers
    are trusted to apply beforehand -- land, house, and apartment prices
    per m2 are not comparable (a house/apartment figure embeds
    construction value; raw land doesn't), and mixing them into one
    cell median would silently violate this project's "never mix
    property types" principle, the same way
    src/entity_resolution/resolve.py's blocking key makes cross-type
    duplicate merging structurally impossible rather than relying on a
    filter. A property with no property_type is skipped -- there is no
    safe bucket to put it in.

    Properties with no h3_cell (ungeocoded) or no price_per_m2 are also
    skipped -- an H3 cell's stats must only reflect properties that
    actually have both a location and a price, never a cell padded out
    with placeholder values.
    """
    by_key: dict[tuple[str, str], list[float]] = {}
    for prop in properties:
        cell = prop.get(h3_cell_field)
        price = prop.get(price_per_m2_field)
        property_type = prop.get(property_type_field)
        if not cell or price is None or not property_type:
            continue
        by_key.setdefault((property_type, cell), []).append(price)

    results = []
    for (property_type, cell), prices in by_key.items():
        q25, q75 = _quartile_pair(prices)
        results.append(
            H3CellAggregate(
                h3_cell=cell,
                property_type=property_type,
                median_price_per_m2=statistics.median(prices),
                price_per_m2_q25=q25,
                price_per_m2_q75=q75,
                n_properties=len(prices),
            )
        )
    return results
