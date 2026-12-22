"""Smoothed price surface for the map.

A Gaussian kernel average of log price per m2 at the center of each H3 cell,
one surface per property type. The bandwidth is the distance to the 8th
nearest priced property. Cells with too few properties nearby are left out,
and `confidence` controls how strongly a cell is drawn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import h3

from src.geospatial.h3_grid import H3_RESOLUTION
from src.geospatial.metro import haversine_km

KNN_K = 8                            # adaptive bandwidth = distance to the K-th nearest property
MIN_SUPPORT = 3                      # mask the cell entirely below this many nearby properties
SUPPORT_RADIUS_KM = 1.5              # "nearby" for the mask/confidence count -- fixed, NOT the adaptive bandwidth
CONFIDENCE_SATURATION_SUPPORT = 15   # confidence reaches 1.0 at/above this many nearby properties
NEIGHBOR_RING = 2                    # extra k-ring of empty H3 cells around the data extent, so the surface fades out
_MIN_BANDWIDTH_KM = 0.05             # floor so a query point sitting on top of data never divides by ~0


@dataclass(frozen=True)
class SurfaceCell:
    h3_cell: str
    latitude: float
    longitude: float
    property_type: str
    smoothed_log_price_per_m2: float
    smoothed_price_per_m2: float
    n_support: int
    bandwidth_km: float
    confidence: float


def _query_cells(data_cells: set[str]) -> set[str]:
    """Every H3 cell with data, plus a NEIGHBOR_RING margin -- gives the
    surface somewhere to fade out into rather than stopping dead at the
    boundary of the data extent.
    """
    expanded: set[str] = set()
    for cell in data_cells:
        expanded.update(h3.grid_disk(cell, NEIGHBOR_RING))
    return expanded


def build_price_surface(properties: list[dict], property_type: str) -> list[SurfaceCell]:
    """`properties` shaped like fetch_property_rows()'s output
    (src/export_map_data.py) -- any geo_precision with a coordinate is
    used (a KDE surface is inherently smoothed/approximate, same
    reasoning src/export_map_data.py's heatmapFeatureCollection-style
    inputs already relied on for the map's earlier heat-cloud layer).
    """
    points = [
        (p["latitude"], p["longitude"], math.log(p["price_per_m2_median"]))
        for p in properties
        if p["property_type"] == property_type
        and p["price_per_m2_median"] is not None
        and p["price_per_m2_median"] > 0
        and p["latitude"] is not None
        and p["longitude"] is not None
    ]
    if not points:
        return []

    data_cells = {h3.latlng_to_cell(lat, lon, H3_RESOLUTION) for lat, lon, _ in points}
    query_cells = _query_cells(data_cells)

    results: list[SurfaceCell] = []
    for cell in query_cells:
        lat, lon = h3.cell_to_latlng(cell)
        distances_km = sorted(haversine_km(lat, lon, plat, plon) for plat, plon, _ in points)

        n_support = sum(1 for d in distances_km if d <= SUPPORT_RADIUS_KM)
        if n_support < MIN_SUPPORT:
            continue  # minimum-support mask: not enough real nearby evidence -- never rendered

        k = min(KNN_K, len(distances_km))
        bandwidth_km = max(distances_km[k - 1], _MIN_BANDWIDTH_KM)

        weight_sum = 0.0
        value_sum = 0.0
        for plat, plon, log_price in points:
            d = haversine_km(lat, lon, plat, plon)
            if d > bandwidth_km * 3:  # negligible weight past 3 SD -- skip for speed
                continue
            w = math.exp(-0.5 * (d / bandwidth_km) ** 2)
            weight_sum += w
            value_sum += w * log_price
        if weight_sum <= 0:
            continue
        smoothed_log = value_sum / weight_sum
        confidence = min(n_support / CONFIDENCE_SATURATION_SUPPORT, 1.0)

        results.append(SurfaceCell(
            h3_cell=cell, latitude=lat, longitude=lon, property_type=property_type,
            smoothed_log_price_per_m2=smoothed_log, smoothed_price_per_m2=math.exp(smoothed_log),
            n_support=n_support, bandwidth_km=round(bandwidth_km, 3), confidence=round(confidence, 3),
        ))
    return results
