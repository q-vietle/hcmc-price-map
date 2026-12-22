from src.geospatial.metro import MetroStation, haversine_km, nearest_station


def test_haversine_km_same_point_is_zero():
    assert haversine_km(10.77, 106.70, 10.77, 106.70) == 0.0


def test_haversine_km_known_distance_is_reasonable():
    # Ben Thanh to Ba Son is roughly 1-2km apart in reality.
    distance = haversine_km(10.7724, 106.6980, 10.7838, 106.7080)
    assert 0.5 < distance < 3.0


def test_nearest_station_returns_closest_of_a_small_set():
    stations = (
        MetroStation("Near", 10.000, 106.000),
        MetroStation("Far", 20.000, 116.000),
    )
    station, distance = nearest_station(10.001, 106.001, stations)
    assert station.name == "Near"
    assert distance < 1.0
