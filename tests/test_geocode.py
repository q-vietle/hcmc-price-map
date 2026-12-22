"""Tests for src/geospatial/geocode.py: tiered precision fallback.

Uses a fake Nominatim client (no live network) so tests are fast and
deterministic -- see src/geospatial/geocode.py's module docstring for
why precision is determined by which tier resolved, not by trusting
the geocoder's own confidence/type field.
"""

from src.geospatial.geocode import GeocodeResult, geocode_property
from src.schemas import GeoPrecision


class _FakeClient:
    """Returns canned results keyed by a query PREFIX, in the order
    given -- lets a test control exactly which tier "succeeds". Prefix
    (not substring) matching matters here: every tier's query includes
    district_raw and the country suffix, so a coarser tier's expected
    text is always a substring of a finer tier's full query too --
    matching on the start of the query is what actually isolates one
    tier from another.
    """

    def __init__(self, responses: dict[str, dict]):
        self._responses = responses
        self.queries: list[str] = []

    def search(self, query: str):
        self.queries.append(query)
        for prefix, result in self._responses.items():
            if query.startswith(prefix):
                return result
        return None


def test_geocode_property_resolves_at_street_tier():
    client = _FakeClient({"Nguyen Van Linh": {"lat": "10.75", "lon": "106.70"}})
    result = geocode_property(
        street="Nguyen Van Linh", ward="Phuong 1", district_raw="Quan 7", client=client
    )
    assert result == GeocodeResult(
        latitude=10.75, longitude=106.70, geo_precision=GeoPrecision.STREET,
        query_text="Nguyen Van Linh, Phuong 1, Quan 7, Ho Chi Minh City, Vietnam",
    )
    assert len(client.queries) == 1  # street tier succeeded first try, no fallback needed


def test_geocode_property_falls_back_to_ward_tier():
    # Street tier query contains the street name and won't match "Phuong 1" alone
    client = _FakeClient({"Phuong 1, Quan 7": {"lat": "10.75", "lon": "106.70"}})
    result = geocode_property(
        street="Some Unresolvable Street", ward="Phuong 1", district_raw="Quan 7", client=client
    )
    assert result.geo_precision == GeoPrecision.WARD
    assert result.latitude == 10.75
    assert len(client.queries) == 2  # street tier tried and failed, then ward tier


def test_geocode_property_falls_back_to_district_tier():
    client = _FakeClient({"Quan 7, Ho Chi Minh": {"lat": "10.73", "lon": "106.72"}})
    result = geocode_property(
        street="Unresolvable Street", ward="Unresolvable Ward", district_raw="Quan 7", client=client
    )
    assert result.geo_precision == GeoPrecision.DISTRICT
    assert result.latitude == 10.73


def test_geocode_property_returns_unknown_when_nothing_resolves():
    client = _FakeClient({})  # never matches anything
    result = geocode_property(street="X", ward="Y", district_raw="Z", client=client)
    assert result == GeocodeResult(latitude=None, longitude=None, geo_precision=GeoPrecision.UNKNOWN)


def test_geocode_property_skips_tiers_with_no_components():
    client = _FakeClient({"Quan 7": {"lat": "10.73", "lon": "106.72"}})
    result = geocode_property(street=None, ward=None, district_raw="Quan 7", client=client)
    assert result.geo_precision == GeoPrecision.DISTRICT
    assert len(client.queries) == 1  # street/ward tiers skipped entirely, no empty query sent


def test_geocode_property_all_none_returns_unknown_without_querying():
    client = _FakeClient({"anything": {"lat": "1", "lon": "1"}})
    result = geocode_property(street=None, ward=None, district_raw=None, client=client)
    assert result.geo_precision == GeoPrecision.UNKNOWN
    assert len(client.queries) == 0
