"""Schools, hospitals, markets and parks from OpenStreetMap (Overpass API).

Points inside a bounding box around the city, not a complete list. Distances
are straight lines. They are shown on the map and not used for the estimates.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from time import sleep
from typing import Optional

import psycopg

from src.collection.base import PageCache
from src.geospatial.metro import haversine_km

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "HCMCLandIntelligenceBot/0.1 (portfolio research project)"
CACHE_DIR = Path("data/raw/osm_poi_cache")
# The city before the merger of 2025.
BBOX = (10.34, 106.36, 11.05, 107.03)  # (south, west, north, east)
REQUEST_DELAY_SECONDS = 5.0
MAX_RETRIES = 3

# OSM amenity/leisure tag -> our own category name.
POI_QUERIES = {
    "school": ('node["amenity"="school"]', ),
    "hospital": ('node["amenity"="hospital"]', ),
    "market": ('node["amenity"="marketplace"]', 'node["shop"="supermarket"]'),
    "park": ('node["leisure"="park"]', ),
}


@dataclass(frozen=True)
class Poi:
    category: str
    name: Optional[str]
    latitude: float
    longitude: float
    osm_id: int


def _build_query(selectors: tuple[str, ...], bbox: tuple[float, float, float, float]) -> str:
    bbox_str = f"({bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]})"
    body = "".join(f"{sel}{bbox_str};" for sel in selectors)
    return f"[out:json][timeout:60];({body});out body;"


class OverpassClient:
    def __init__(self, cache_dir: Path = CACHE_DIR, delay_seconds: float = REQUEST_DELAY_SECONDS):
        self._cache = PageCache(cache_dir)
        self._delay = delay_seconds

    def query(self, query_text: str) -> Optional[dict]:
        cache_key = OVERPASS_URL + "?" + urllib.parse.quote(query_text)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return json.loads(cached)

        body = urllib.parse.urlencode({"data": query_text}).encode("utf-8")
        request = urllib.request.Request(
            OVERPASS_URL, data=body, headers={"User-Agent": USER_AGENT, "Content-Type": "application/x-www-form-urlencoded"},
        )
        for attempt in range(MAX_RETRIES):
            sleep(self._delay)
            try:
                with urllib.request.urlopen(request, timeout=70) as response:
                    text = response.read().decode("utf-8", errors="replace")
            except (urllib.error.URLError, TimeoutError, OSError):
                continue
            if "rate_limited" in text or "runtime error" in text:
                continue  # Overpass returns HTTP 200 with an error BODY on rate-limit -- not a network exception
            self._cache.put(cache_key, text)
            return json.loads(text)
        return None


def fetch_pois(client: Optional[OverpassClient] = None, bbox: tuple[float, float, float, float] = BBOX) -> list[Poi]:
    """Fetch every configured POI category within `bbox`. Returns
    whatever categories succeeded -- a category that fails after
    MAX_RETRIES is SKIPPED (logged by its absence), never silently
    replaced with an empty/fabricated result presented as complete.
    """
    client = client or OverpassClient()
    pois: list[Poi] = []
    for category, selectors in POI_QUERIES.items():
        result = client.query(_build_query(selectors, bbox))
        if result is None:
            continue
        for el in result.get("elements", []):
            if el.get("type") != "node":
                continue
            pois.append(
                Poi(
                    category=category, name=(el.get("tags") or {}).get("name"),
                    latitude=el["lat"], longitude=el["lon"], osm_id=el["id"],
                )
            )
    return pois


def persist_pois(conn: psycopg.Connection, poi_version: str, pois: list[Poi]) -> int:
    """Insert this fetch's POIs under `poi_version` -- never called
    twice for the same version (no upsert/ON CONFLICT here on purpose:
    a version is a frozen snapshot, re-running the same version would
    just duplicate rows, so callers pick a NEW version per real fetch).
    """
    with conn.cursor() as cur:
        for poi in pois:
            cur.execute(
                "INSERT INTO external_pois (poi_version, category, osm_id, name, latitude, longitude) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (poi_version, poi.category, poi.osm_id, poi.name, poi.latitude, poi.longitude),
            )
    conn.commit()
    return len(pois)


def nearest_poi_km(latitude: float, longitude: float, pois: list[Poi], category: str) -> Optional[float]:
    """Great-circle distance in km to the nearest POI of `category` --
    same "legacy proxy, not walking-network distance" caveat as
    src/geospatial/metro.py's nearest_station(). None if no POI of that
    category was fetched at all (never a fabricated infinite/zero).
    """
    candidates = [p for p in pois if p.category == category]
    if not candidates:
        return None
    return min(haversine_km(latitude, longitude, p.latitude, p.longitude) for p in candidates)
