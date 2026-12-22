"""Geocoding with Nominatim (OpenStreetMap), at most one request per second.

The query goes from "street, ward, district" to "ward, district" to
"district". The first level that returns a result sets the precision. A ward
or district result is never treated as an address.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.collection.base import PageCache, RateLimiter
from src.schemas import GeoPrecision


@dataclass(frozen=True)
class GeocodeConfig:
    base_url: str = "https://nominatim.openstreetmap.org"
    # Nominatim's usage policy requires a real identifying User-Agent
    # (not a generic default) and asks that bulk users not exceed 1
    # request/second -- both honored here the same way collection's
    # PoliteFetcher honors mogi.vn/muaban.net's own request.
    user_agent: str = "HCMCLandIntelligenceBot/0.1 (portfolio research project)"
    request_delay_seconds: float = 1.1
    cache_dir: str = "data/raw/geocode_cache"
    timeout_seconds: float = 15.0


@dataclass(frozen=True)
class GeocodeResult:
    latitude: Optional[float]
    longitude: Optional[float]
    geo_precision: GeoPrecision
    geocode_source: str = "nominatim"
    # The text sent to the geocoder, kept with the result.
    query_text: Optional[str] = None


class NominatimClient:
    """Thin wrapper around Nominatim's /search endpoint: cached, rate-limited."""

    def __init__(self, config: GeocodeConfig):
        self._config = config
        self._cache = PageCache(Path(config.cache_dir))
        self._rate_limiter = RateLimiter(config.request_delay_seconds)

    def search(self, query: str) -> Optional[dict]:
        """Return the top result dict for query, or None if nothing matched.

        audit finding: a landmark-audit
        run against "Nguyen Huu Canh, ... Binh Thanh, Ho Chi Minh City,
        Vietnam" (a real HCMC street) returned a coordinate 13.8km away,
        in Binh Duong province -- the SAME street name exists there too,
        and countrycodes=vn alone doesn't disambiguate within one
        country. `viewbox` + `bounded=1` restrict results to actually
        fall inside HCMC's bounding box (including its outer districts
        like Can Gio/Cu Chi) rather than merely being biased toward it,
        closing that class of wrong-city false match.
        """
        params = urllib.parse.urlencode(
            {
                "q": query,
                "format": "jsonv2",
                "limit": 1,
                "countrycodes": "vn",
                # HCMC bounding box: lon_min,lat_max,lon_max,lat_min --
                # generous enough to include Can Gio/Cu Chi's outer edges.
                "viewbox": "106.36,11.16,107.03,10.34",
                "bounded": 1,
            }
        )
        url = f"{self._config.base_url}/search?{params}"

        cached = self._cache.get(url)
        if cached is not None:
            body = cached
        else:
            self._rate_limiter.wait()
            request = urllib.request.Request(url, headers={"User-Agent": self._config.user_agent})
            try:
                with urllib.request.urlopen(request, timeout=self._config.timeout_seconds) as response:
                    body = response.read().decode("utf-8", errors="replace")
            except (urllib.error.URLError, TimeoutError, OSError):
                return None
            self._cache.put(url, body)

        try:
            results = json.loads(body)
        except json.JSONDecodeError:
            return None
        if not results:
            return None
        return results[0]


def _to_latlon(result: dict) -> Optional[tuple[float, float]]:
    try:
        return float(result["lat"]), float(result["lon"])
    except (KeyError, TypeError, ValueError):
        return None


def geocode_property(
    *,
    street: Optional[str],
    ward: Optional[str],
    district_raw: Optional[str],
    client: Optional[NominatimClient] = None,
    config: Optional[GeocodeConfig] = None,
) -> GeocodeResult:
    """Geocode one property from its free-text location components.

    Tries progressively coarser queries -- street+ward+district, then
    ward+district, then district alone -- and stops at the first tier
    that resolves. Every property is anchored with ", Ho Chi Minh City,
    Vietnam" so a bare street/ward name isn't ambiguous against the rest
    of the country.
    """
    client = client or NominatimClient(config or GeocodeConfig())
    suffix = "Ho Chi Minh City, Vietnam"

    # Each tier is gated on its OWN defining field being present, not
    # merely on "some component survives" -- otherwise a missing street
    # would silently collapse the STREET tier's query into the same text
    # as the WARD/DISTRICT tier and still claim STREET-level precision
    # for what was actually only a ward or district match.
    tiers: list[tuple[Optional[str], list[Optional[str]], GeoPrecision]] = [
        (street, [street, ward, district_raw], GeoPrecision.STREET),
        (ward, [ward, district_raw], GeoPrecision.WARD),
        (district_raw, [district_raw], GeoPrecision.DISTRICT),
    ]

    for defining_field, parts, precision in tiers:
        if not defining_field or not defining_field.strip():
            continue
        components = [p.strip() for p in parts if p and p.strip()]
        query = ", ".join(components + [suffix])
        result = client.search(query)
        if result is None:
            continue
        latlon = _to_latlon(result)
        if latlon is None:
            continue
        lat, lon = latlon
        return GeocodeResult(latitude=lat, longitude=lon, geo_precision=precision, query_text=query)

    return GeocodeResult(latitude=None, longitude=None, geo_precision=GeoPrecision.UNKNOWN)
