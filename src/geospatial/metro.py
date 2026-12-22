"""Basic metro station dataset and nearest-station distance.

HCMC Metro Line 1 (Ben Thanh - Suoi Tien) is the only line with a fixed,
known station alignment at the time this project was built. Station
coordinates below are approximate reference points from general
knowledge of the line's route (it runs along Xa lo Ha Noi/Mai Chi Tho),
NOT surveyed or scraped from an authoritative source -- good enough for
an illustrative "distance to nearest metro" feature in a model that
already treats every input as an imprecise asking-price signal, not
good enough to be trusted as exact station-entrance coordinates. If
this project is extended with more lines, add them here rather than
building a second dataset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class MetroStation:
    name: str
    latitude: float
    longitude: float


METRO_LINE_1_STATIONS: tuple[MetroStation, ...] = (
    MetroStation("Ben Thanh", 10.7724, 106.6980),
    MetroStation("Nha Hat Thanh Pho", 10.7765, 106.7030),
    MetroStation("Ba Son", 10.7838, 106.7080),
    MetroStation("Van Thanh", 10.7955, 106.7150),
    MetroStation("Tan Cang", 10.8010, 106.7205),
    MetroStation("Thao Dien", 10.8047, 106.7370),
    MetroStation("An Phu", 10.8020, 106.7460),
    MetroStation("Rach Chiec", 10.8090, 106.7550),
    MetroStation("Phuoc Long", 10.8230, 106.7650),
    MetroStation("Binh Thai", 10.8370, 106.7720),
    MetroStation("Thu Duc", 10.8500, 106.7710),
    MetroStation("Khu Cong Nghe Cao", 10.8620, 106.7890),
    MetroStation("Dai Hoc Quoc Gia", 10.8700, 106.8020),
    MetroStation("Ben Xe Suoi Tien", 10.8770, 106.8060),
)

_EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two lat/lon points."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * _EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def nearest_station(
    latitude: float, longitude: float, stations: tuple[MetroStation, ...] = METRO_LINE_1_STATIONS
) -> tuple[MetroStation, float]:
    """Return (nearest MetroStation, distance in km)."""
    best_station = None
    best_distance = math.inf
    for station in stations:
        distance = haversine_km(latitude, longitude, station.latitude, station.longitude)
        if distance < best_distance:
            best_distance = distance
            best_station = station
    return best_station, best_distance
