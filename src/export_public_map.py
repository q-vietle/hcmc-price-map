"""Write the reduced copy of the map data for the public website.

    python -m src.export_public_map --out <dir>

Keeps asking prices with a link to each listing, one estimate per property,
area medians, the price surface and the test errors. Leaves out internal ids,
collection times, comparables and versions. The links come from the database.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from src.db.connection import connect

APP_DATA = Path(__file__).resolve().parent.parent / "app" / "data"
PUBLIC_SOURCES = {"mogi_vn", "muaban_net", "homedy"}


def load(name: str):
    with open(APP_DATA / name, encoding="utf-8") as fh:
        return json.load(fh)


def rnd(value, digits=0):
    return None if value is None else round(float(value), digits)


def listing_urls() -> dict[str, str]:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT listing_id, source_url FROM raw_listings WHERE source = ANY(%s)", (list(PUBLIC_SOURCES),))
        return dict(cur.fetchall())


def public_estimate(property_id: str) -> dict | None:
    path = APP_DATA / "estimates" / f"{property_id}.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        est = json.load(fh)
    if est.get("status") != "estimated":
        return None
    return {"ppm2": rnd(est.get("estimated_price_per_m2")), "total": rnd(est.get("estimated_total_price"))}


# Links are dropped when their text names the seller ("lien-he-<name>", "lh-<name>")
# or gives a house number ("nha-so-12", or "hem-123-45-<street>": house 45 in alley 123).
_PERSONAL = re.compile(r"-(?:lien-he|lh)-[a-z]+|(?:so-nha|nha-so)-\d|hem-\d+(?:-\d+)+-[a-z]")


def public_url(url: str | None) -> str | None:
    return None if url and _PERSONAL.search(url) else url


def build_properties(urls: dict[str, str]):
    """Public property list; returns (rows, property_id -> public index)."""
    rows, index = [], {}
    for p in load("properties_index.json"):
        listings = []
        for l in sorted(p.get("listings") or [], key=lambda l: l.get("price_per_m2_vnd") or 0):
            if l["source"] not in PUBLIC_SOURCES:
                continue
            listings.append({
                "src": l["source"],
                "url": public_url(urls.get(l["listing_id"])),
                "total": rnd(l.get("total_price_vnd")),
                "ppm2": rnd(l.get("price_per_m2_vnd")),
            })
        index[p["property_id"]] = len(rows)
        rows.append({
            "type": p["property_type"],
            "district": p.get("district"),
            "ward": p.get("ward_full"),
            "precision": p.get("geo_precision"),
            "area": p.get("area_m2"),
            "bedrooms": p.get("bedrooms"),
            "ppm2": rnd(p.get("price_per_m2_median")),
            "total": rnd(p.get("price_median")),
            "estimate": public_estimate(p["property_id"]),
            "listings": listings,
        })
    return rows, index


def build_points(index: dict[str, int]):
    feats = []
    for f in load("observed_points.geojson")["features"]:
        q = f["properties"]
        if q["property_id"] not in index:
            continue
        feats.append({"type": "Feature", "geometry": f["geometry"], "properties": {
            "i": index[q["property_id"]], "property_type": q["property_type"], "price_per_m2": rnd(q.get("price_per_m2")),
            "price_total": rnd(q.get("price_total")), "area_m2": q.get("area_m2"),
            "ward": q.get("ward"), "district": q.get("district"), "n_listings": q.get("n_listings"),
        }})
    return {"type": "FeatureCollection", "features": feats}


def build_areas(name: str):
    keep = ("area_label", "property_type", "median_price_per_m2", "price_per_m2_q25", "price_per_m2_q75", "n_properties", "geo_precision_tier")
    feats = [{"type": "Feature", "geometry": f["geometry"], "properties": {k: f["properties"].get(k) for k in keep}}
             for f in load(name)["features"]]
    return {"type": "FeatureCollection", "features": feats}


def build_surface():
    feats = [{"type": "Feature", "geometry": f["geometry"], "properties": {
        "property_type": f["properties"]["property_type"],
        "smoothed_log_price_per_m2": rnd(f["properties"]["smoothed_log_price_per_m2"], 4),
        "confidence": rnd(f["properties"]["confidence"], 3),
    }} for f in load("price_surface.geojson")["features"]]
    return {"type": "FeatureCollection", "features": feats}


def build_pois():
    feats = [{"type": "Feature", "geometry": f["geometry"], "properties": {
        "category": f["properties"]["category"], "name": f["properties"].get("name"), "osm_id": f["properties"].get("osm_id"),
    }} for f in load("pois.geojson")["features"]]
    return {"type": "FeatureCollection", "features": feats}


def verification_case(detail_path: str) -> dict:
    with open(APP_DATA / detail_path, encoding="utf-8") as fh:
        d = json.load(fh)
    return {
        "status": d.get("status"), "district": d.get("district"), "property_type": d.get("property_type"),
        "geo_precision": d.get("geo_precision"),
        "actual": rnd(d.get("actual_price_per_m2")), "estimated": rnd(d.get("estimated_price_per_m2")),
        "abs_pct_error": rnd(d.get("abs_pct_error"), 4), "signed_pct_error": rnd(d.get("signed_pct_error"), 4),
    }


def parse_listish(value):
    if isinstance(value, list):
        return value
    import ast
    return ast.literal_eval(value) if value else []


def build_verification():
    counts = ("n_total", "n_scored", "n_abstained", "n_excluded", "n_map_subjects", "n_unplotted")
    feats = []
    for f in load("verification.geojson")["features"]:
        q = f["properties"]
        base = {"kind": q["kind"], "protocol": q["protocol"], "property_type": q["property_type"],
                "district": q.get("district"), "geo_precision": q.get("geo_precision")}
        if q["kind"] == "point":
            base.update(verification_case(q["detail_path"]))
        else:
            base.update({k: int(q[k]) for k in counts})
            base["medape_pct"] = None if q.get("medape_pct") in (None, "None", "") else float(q["medape_pct"])
            base["cases"] = [verification_case(s["detail_path"]) for s in parse_listish(q.get("subjects"))]
        feats.append({"type": "Feature", "geometry": f["geometry"], "properties": base})
    m = load("verification_manifest.json")
    manifest = {"protocols": {name: {
        "medape_pct": p.get("medape_pct"), **{k: p.get(k) for k in counts},
        "segments": {t: {"medape_pct": s.get("medape_pct"), **{k: s.get(k) for k in counts}} for t, s in p["segments"].items()},
    } for name, p in m["protocols"].items()}}
    return {"type": "FeatureCollection", "features": feats}, manifest


def write(out: Path, name: str, obj) -> None:
    with open(out / name, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, separators=(",", ":"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    out = args.out / "data"
    out.mkdir(parents=True, exist_ok=True)

    urls = listing_urls()
    properties, index = build_properties(urls)
    missing = sum(1 for p in properties for l in p["listings"] if not l["url"])
    write(out, "properties.json", properties)
    write(out, "points.geojson", build_points(index))
    write(out, "ward.geojson", build_areas("observed_ward.geojson"))
    write(out, "district.geojson", build_areas("observed_district.geojson"))
    write(out, "surface.geojson", build_surface())
    write(out, "metro.geojson", load("metro_stations.geojson"))
    write(out, "pois.geojson", build_pois())
    verification, vmanifest = build_verification()
    write(out, "verification.geojson", verification)
    write(out, "verification_summary.json", vmanifest)
    n_est = sum(1 for p in properties if p["estimate"])
    print(f"{len(properties)} properties ({n_est} with an estimate), {missing} listings without a URL -> {out}")


if __name__ == "__main__":
    main()
