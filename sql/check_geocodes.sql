-- Are the geocoded positions inside the district named in the listing, and
-- how far are they from the nearest metro station?
--
-- Run with: python -m src.geospatial.check_geocodes
-- The runner loads two temporary tables first:
--   district_part (district, geom)   2020 district polygons
--   metro_station (name, geom)       stations of metro line 1

-- Thu Duc City was formed in 2021 from three of the 2020 districts.
CREATE TEMP TABLE district_area AS
SELECT district, ST_Union(geom) AS geom
FROM district_part
GROUP BY district;

CREATE INDEX ON district_area USING gist (geom);
CREATE INDEX ON metro_station USING gist (geom);

CREATE TEMP TABLE checked AS
WITH latest AS (
    SELECT DISTINCT ON (p.property_id)
           p.property_id,
           p.geo_precision,
           fs.values ->> 'PHY01' AS property_type,
           fs.values ->> 'LOC01' AS stated_district,
           ST_SetSRID(ST_MakePoint(p.longitude, p.latitude), 4326) AS geom
    FROM properties p
    JOIN feature_snapshots fs USING (property_id)
    WHERE p.status = 'active' AND p.latitude IS NOT NULL
    ORDER BY p.property_id, fs.snapshot_id DESC
)
SELECT l.*,
       ST_Contains(stated.geom, l.geom) AS inside_stated,
       ST_Distance(stated.geom::geography, l.geom::geography) AS metres_outside,
       found.district AS actual_district,
       metro.name AS nearest_station,
       ST_Distance(metro.geom::geography, l.geom::geography) AS metres_to_station
FROM latest l
JOIN district_area stated ON stated.district = l.stated_district
LEFT JOIN district_area found ON ST_Contains(found.geom, l.geom)
CROSS JOIN LATERAL (
    SELECT name, geom FROM metro_station m ORDER BY m.geom <-> l.geom LIMIT 1
) metro;
