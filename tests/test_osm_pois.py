"""Unit tests for OSM POI helpers. No live network -- fetch_pois()
is exercised via a fake OverpassClient (same dependency-injection
pattern as tests/test_geocode.py's _FakeClient).
"""

from src.geospatial.osm_pois import Poi, fetch_pois, nearest_poi_km


class _FakeOverpassClient:
    def __init__(self, responses_by_category_order):
        self._responses = responses_by_category_order
        self._call_index = 0

    def query(self, query_text):
        result = self._responses[self._call_index]
        self._call_index += 1
        return result


def _element(osm_id, lat, lon, name=None):
    return {"type": "node", "id": osm_id, "lat": lat, "lon": lon, "tags": ({"name": name} if name else {})}


def test_fetch_pois_tags_each_result_with_its_configured_category():
    responses = [
        {"elements": [_element(1, 10.75, 106.70, "School A")]},  # school
        {"elements": [_element(2, 10.76, 106.71)]},  # hospital
        {"elements": [_element(3, 10.77, 106.72)]},  # market
        {"elements": [_element(4, 10.78, 106.73)]},  # park
    ]
    client = _FakeOverpassClient(responses)
    pois = fetch_pois(client=client)
    categories = {p.category for p in pois}
    assert categories == {"school", "hospital", "market", "park"}
    school = next(p for p in pois if p.category == "school")
    assert school.name == "School A"
    assert school.osm_id == 1


def test_fetch_pois_skips_a_category_that_failed_after_retries():
    responses = [
        None,  # school failed
        {"elements": [_element(2, 10.76, 106.71)]},
        {"elements": []},
        {"elements": []},
    ]
    client = _FakeOverpassClient(responses)
    pois = fetch_pois(client=client)
    assert all(p.category != "school" for p in pois)  # skipped, not fabricated as empty-but-present
    assert any(p.category == "hospital" for p in pois)


def test_nearest_poi_km_returns_none_when_category_absent():
    pois = [Poi(category="school", name=None, latitude=10.75, longitude=106.70, osm_id=1)]
    assert nearest_poi_km(10.75, 106.70, pois, "hospital") is None


def test_nearest_poi_km_picks_the_closest_of_several():
    pois = [
        Poi(category="school", name="Far", latitude=10.90, longitude=106.90, osm_id=1),
        Poi(category="school", name="Near", latitude=10.7501, longitude=106.7001, osm_id=2),
    ]
    distance = nearest_poi_km(10.75, 106.70, pois, "school")
    assert distance is not None
    assert distance < 1.0  # the "Near" point is a few hundred meters away
