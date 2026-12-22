"""Export the results of the held-out tests as map layers.

    python -m src.export_verification_data \\
        --within-district-run data/evaluation_runs/within-district-20260918/results.json \\
        --district-holdout-run data/evaluation_runs/district-holdout-20260918/results.json

Reads only the saved results. District markers use the positions written by
src.export_map_data, so run that first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

OUTPUT_DIR = Path("app/data")
PROTOCOLS = ("within_district", "district_holdout")
PUBLIC_SUBJECT_FIELDS = (
    "property_id", "property_type", "district", "geo_precision", "latitude", "longitude",
    "status", "abstain_reason", "exclusion_reason", "actual_price_per_m2",
    "estimated_price_per_m2", "estimated_total_price", "signed_pct_error", "abs_pct_error",
    "tier_used", "n_comparables_used", "displayed_comparables", "feature_snapshot_id",
    "price_snapshot_id", "qa_flags",
)


def _safe_component(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Unsafe artifact identifier: {value!r}")
    return value


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _scored(row: dict) -> bool:
    return row["status"] == "estimated" and _finite(row.get("abs_pct_error"))


def _has_coords(row: dict) -> bool:
    lat, lon = row.get("latitude"), row.get("longitude")
    return _finite(lat) and _finite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180


def _plottable(row: dict) -> bool:
    return _has_coords(row) and (
        row.get("geo_precision") in ("STREET", "EXACT")
        or (row.get("geo_precision") in ("WARD", "DISTRICT") and bool(row.get("district")))
    )


def counts(rows: list[dict]) -> dict:
    scored = [r for r in rows if _scored(r)]
    return {
        "n_total": len(rows), "n_scored": len(scored),
        "n_abstained": sum(r["status"] == "abstained" for r in rows),
        "n_excluded": sum(r["status"] == "unscored" for r in rows),
        "n_qa_flagged": sum(bool(r.get("qa_flags")) for r in rows),
        "n_map_subjects": sum(_plottable(r) for r in rows),
        "n_unplotted": sum(not _plottable(r) for r in rows),
        "medape_pct": round(statistics.median(r["abs_pct_error"] for r in scored) * 100, 2) if scored else None,
    }


def build_verification_rows(runs: list[dict]) -> list[dict]:
    """Keep each protocol/run/property result, including unscored subjects."""
    rows = []
    seen_protocols = set()
    for run in runs:
        if run.get("schema_version") != 1 or run.get("protocol") not in PROTOCOLS:
            raise ValueError("Expected frozen evaluation schema_version=1 and an explicit protocol")
        protocol, run_id = run["protocol"], _safe_component(run["run_id"])
        if protocol in seen_protocols:
            raise ValueError(f"More than one run supplied for protocol {protocol}")
        seen_protocols.add(protocol)
        seen_ids = set()
        for subject in run["subjects"]:
            missing = set(PUBLIC_SUBJECT_FIELDS) - subject.keys()
            if missing:
                raise ValueError(f"Frozen subject missing fields: {sorted(missing)}")
            pid = _safe_component(subject["property_id"])
            if pid in seen_ids:
                raise ValueError(f"Duplicate subject {pid} in {run_id}")
            seen_ids.add(pid)
            if subject["status"] not in ("estimated", "abstained", "unscored"):
                raise ValueError(f"Invalid subject status for {pid}")
            # Allow-list public result fields; never export private frozen inputs.
            row = {key: subject[key] for key in PUBLIC_SUBJECT_FIELDS}
            row.update({
                "protocol": protocol, "run_id": run_id,
                "eval_split_version": run["split_version"],
                "feature_set_version": run["feature_set_version"], "model_version": run["model_version"],
                "frozen_at": run["frozen_at"], "input_sha256": run["input_sha256"],
                "detail_path": f"verification/{protocol}/{run_id}/{pid}.json",
            })
            # Preserve saved errors exactly. Do not manufacture error=0 for an
            # abstention or compute a new error from a later asking-price label.
            if subject["status"] != "estimated":
                row["signed_pct_error"] = row["abs_pct_error"] = None
            rows.append(row)
    return sorted(rows, key=lambda r: (r["protocol"], r["run_id"], r["property_id"]))


def build_verification_geojson(rows: list[dict], anchors: dict | None = None) -> dict:
    """`anchors`: district -> [lon, lat]. Without it a marker sits at the mean of its properties."""
    features = []
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        if not _plottable(row):
            continue
        if row["geo_precision"] in ("WARD", "DISTRICT"):
            # The saved results hold no ward name, so these are shown by district.
            key = (row["protocol"], row["run_id"], row["property_type"], row["district"], row["geo_precision"])
            groups.setdefault(key, []).append(row)
            continue
        features.append({
            "type": "Feature", "geometry": {"type": "Point", "coordinates": [row["longitude"], row["latitude"]]},
            "properties": {key: row[key] for key in (
                "property_id", "property_type", "district", "geo_precision", "status", "tier_used",
                "eval_split_version", "protocol", "run_id", "detail_path", "abs_pct_error", "signed_pct_error", "qa_flags",
            )} | {"kind": "point"},
        })
    for (protocol, run_id, property_type, district, precision), group in sorted(groups.items()):
        lat = statistics.mean(r["latitude"] for r in group)
        lon = statistics.mean(r["longitude"] for r in group)
        features.append({
            "type": "Feature", "geometry": {"type": "Point", "coordinates": (anchors or {}).get(district, [lon, lat])},
            "properties": {
                "kind": "district_aggregate", "protocol": protocol, "run_id": run_id,
                "property_type": property_type, "district": district, "geo_precision": precision,
                "eval_split_version": group[0]["eval_split_version"], **counts(group),
                "property_ids": [r["property_id"] for r in group],
                "subjects": [{key: r[key] for key in (
                    "property_id", "detail_path", "status", "abs_pct_error", "qa_flags",
                )} for r in group],
            },
        })
    return {"type": "FeatureCollection", "features": features}


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp_path.replace(path)


def write_detail_files(rows: list[dict], out_dir: Path) -> None:
    for row in rows:
        path = out_dir / row["detail_path"]
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != row:
                raise ValueError(f"Refusing to replace a frozen detail under the same run ID: {path}")
        else:
            _write_json(path, row)


def run(within_district_run: Path, district_holdout_run: Path, output_dir: Path = OUTPUT_DIR) -> dict:
    runs, result_hashes = [], {}
    for expected, source in zip(PROTOCOLS, (within_district_run, district_holdout_run)):
        raw = Path(source).read_bytes()
        payload = json.loads(raw)
        if payload.get("protocol") != expected:
            raise ValueError(f"Expected {expected} results in {source}")
        runs.append(payload)
        result_hashes[expected] = hashlib.sha256(raw).hexdigest()
    rows = build_verification_rows(runs)
    districts = Path(output_dir) / "observed_district.geojson"
    anchors = {f["properties"]["area_label"]: f["geometry"]["coordinates"]
               for f in json.loads(districts.read_text(encoding="utf-8"))["features"]} if districts.exists() else {}
    geojson = build_verification_geojson(rows, anchors)
    manifest = {"schema_version": 1, "label_kind": "observed_asking_price", "protocols": {}}
    for frozen in runs:
        protocol = frozen["protocol"]
        group = [r for r in rows if r["protocol"] == protocol]
        manifest["protocols"][protocol] = {
            key: frozen[key] for key in (
                "run_id", "split_version", "feature_set_version", "model_version", "area_basis", "frozen_at", "input_sha256",
            )
        } | {
            "results_sha256": result_hashes[protocol], **counts(group),
            "segments": {ptype: counts([r for r in group if r["property_type"] == ptype]) for ptype in ("land", "house", "apartment")},
        }
    write_detail_files(rows, Path(output_dir))
    _write_json(Path(output_dir) / "verification.geojson", geojson)
    _write_json(Path(output_dir) / "verification_manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--within-district-run", required=True, type=Path)
    parser.add_argument("--district-holdout-run", required=True, type=Path)
    parser.add_argument("--output-dir", default=OUTPUT_DIR, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.within_district_run, args.district_holdout_run, args.output_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
