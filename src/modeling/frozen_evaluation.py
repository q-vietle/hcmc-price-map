"""Freeze the inputs of a held-out test, evaluate them, and replay the result.

    python -m src.modeling.frozen_evaluation replay data/evaluation_runs/NAME
    python -m src.modeling.frozen_evaluation capture --run-id NAME \\
        --protocol within_district --split-version SPLIT --feature-version FEATURES

`replay` needs no database. It checks that the saved files are unchanged, runs
the evaluation again and compares every number with a small tolerance. Only
`capture` reads the database. The target is the asking price, and all listings
come from one week, so this is not a test over time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.db.connection import connect
from src.modeling.comparable_engine import (
    MIN_COMPARABLES, MODEL_VERSION, PriceInfo, PropertyAttributes, estimate_from_pool,
    fit_training_rows, to_rows,
)
from src.modeling.evaluate_comparable_baseline import MIN_SLICE_SIZE, SubjectEvalResult, summarize

PROTOCOLS = ("within_district", "district_holdout")
RUN_ROOT = Path("data/evaluation_runs")
DEFAULT_REVIEW = Path("docs/qa/land_price_review.json")
TOLERANCE = 1e-9  # relative; floating-point sums differ in the last digits between machines


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def content_hash(value: object) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _environment() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__}


def _load_review(path: Path | None) -> dict:
    if path is None:
        return {"version": None, "property_flags": {}, "suspected_duplicate_groups": []}
    review = json.loads(path.read_text(encoding="utf-8"))
    # Private evidence stays in the review queue, not the evaluation payload.
    return {"version": review.get("queue_version", review.get("version")),
            "review_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "property_flags": review.get("property_flags", {}),
            "suspected_duplicate_groups": review.get("suspected_duplicate_groups", [])}


def capture_inputs(conn, run_id: str, protocol: str, split_version: str,
                   feature_set_version: str, area_basis: str = "unknown",
                   qa_review: dict | None = None) -> dict:
    """Read a consistent, read-only DB snapshot; select newest FIRST, then gate.

    In particular, a newest unverified or missing-price snapshot must not cause
    an older eligible snapshot to be resurrected by a WHERE clause.
    Caller must supply a fresh/idle connection.
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown evaluation protocol: {protocol}")
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            cur.execute("SELECT transaction_timestamp()")
            frozen_at = cur.fetchone()[0]
            cur.execute(
                "SELECT property_type_segment, status, reason, n_properties, n_train, n_val, n_test "
                "FROM dataset_split_segments WHERE split_version = %s ORDER BY property_type_segment",
                (split_version,),
            )
            segments = [dict(zip([c.name for c in cur.description], row)) for row in cur.fetchall()]
            if not segments:
                raise ValueError(f"Unknown or incomplete split: {split_version}")
            cur.execute(
                """
                SELECT ds.property_id, ds.split_group, ds.property_type_segment,
                       ds.geographic_unit, ds.exclusion_reason, ds.assigned_at,
                       p.status, to_jsonb(fs), to_jsonb(ps)
                FROM dataset_splits ds
                JOIN properties p ON p.property_id = ds.property_id
                LEFT JOIN LATERAL (
                    SELECT * FROM feature_snapshots f
                    WHERE f.property_id = ds.property_id AND f.feature_set_version = %s
                      AND f.computed_at <= %s AND f.t0 <= %s
                    ORDER BY f.snapshot_id DESC LIMIT 1
                ) fs ON TRUE
                LEFT JOIN LATERAL (
                    SELECT * FROM property_snapshots s
                    WHERE s.property_id = ds.property_id AND s.area_basis = %s
                      AND s.computed_at <= %s
                    ORDER BY s.computed_at DESC, s.snapshot_id DESC LIMIT 1
                ) ps ON TRUE
                WHERE ds.split_version = %s
                ORDER BY ds.property_id
                """,
                (feature_set_version, frozen_at, frozen_at, area_basis, frozen_at, split_version),
            )
            records = []
            for pid, group, ptype, district, reason, assigned_at, status, features, price in cur.fetchall():
                records.append({
                    "property_id": pid, "split_group": group, "property_type_segment": ptype,
                    "split_district": district, "split_exclusion_reason": reason,
                    "split_assigned_at": assigned_at.isoformat(), "property_status": status,
                    "feature_snapshot": features, "price_snapshot": price, "memberships": [],
                })
            if len({r["property_id"] for r in records}) != len(records):
                raise ValueError("A property occurs more than once in the split")
            lookup = {r["property_id"]: r for r in records}
            cur.execute(
                """SELECT membership_id, property_id, listing_id, resolution_version,
                          match_confidence, added_at
                   FROM property_memberships
                   WHERE property_id = ANY(%s) AND added_at <= %s
                     AND (removed_at IS NULL OR removed_at > %s)
                   ORDER BY property_id, membership_id""",
                (list(lookup), frozen_at, frozen_at),
            )
            for mid, pid, lid, version, confidence, added_at in cur.fetchall():
                lookup[pid]["memberships"].append({
                    "membership_id": mid, "listing_id": lid, "resolution_version": version,
                    "match_confidence": confidence, "added_at": added_at.isoformat(),
                })
            event_ids = sorted({eid for r in records for eid in
                                (r["price_snapshot"] or {}).get("source_price_event_ids", [])})
            cur.execute(
                "SELECT price_event_id, property_id, listing_id, observation_id "
                "FROM property_price_events WHERE price_event_id = ANY(%s) ORDER BY price_event_id",
                (event_ids,),
            )
            event_lineage = [dict(zip([c.name for c in cur.description], row)) for row in cur.fetchall()]
    return {
        "schema_version": 1, "run_id": run_id, "protocol": protocol,
        "split_version": split_version, "feature_set_version": feature_set_version,
        "model_version": MODEL_VERSION, "area_basis": area_basis,
        "frozen_at": frozen_at.isoformat(), "segments": segments, "records": records,
        "price_event_lineage": event_lineage,
        "qa_review": qa_review or {"version": None, "property_flags": {}, "suspected_duplicate_groups": []},
        "environment": _environment(),
        "policy": {
            "candidate_split": "train", "elasticity_split": "train",
            "qa_disposition": "annotate_only_keep_original_labels_and_pool",
            "target": "observed_asking_price_per_m2", "temporal_validation": False,
        },
    }


def attributes(record: dict) -> PropertyAttributes:
    values = (record.get("feature_snapshot") or {}).get("values") or {}
    ptype = values.get("PHY01")
    return PropertyAttributes(record["property_id"], ptype, values.get("LOC01"),
                              values.get("PHY02" if ptype == "land" else "PHY03"), values.get("PHY06"),
                              values.get("PHY04"))


def exclusion_reason(record: dict) -> str | None:
    if record.get("property_status") != "active":
        return "property_not_active_at_freeze"
    attrs = attributes(record)
    if not attrs.property_type or attrs.log_area is None or not math.isfinite(attrs.log_area):
        return "missing_property_type_or_area"
    if attrs.property_type != record["property_type_segment"]:
        return "property_type_changed_since_split"
    if attrs.district != record["split_district"]:
        return "district_changed_since_split"
    price = record.get("price_snapshot")
    if price is None:
        return "missing_price_snapshot"
    if price.get("has_unverified_members") is not False or any(
        member.get("match_confidence") == "high_unverified" for member in record.get("memberships", [])
    ):
        return "property_grouping_unverified"
    ppm2 = price.get("price_per_m2_median")
    if ppm2 is None or not math.isfinite(ppm2) or ppm2 <= 0:
        return "missing_or_invalid_observed_price"
    return None


def price_info(record: dict) -> PriceInfo:
    price = record["price_snapshot"]
    return PriceInfo(price["price_per_m2_median"], price.get("price_median"),
                     price["area_basis"], price["has_unverified_members"])


def _summarize_rows(rows: list[dict]) -> dict:
    fields = set(SubjectEvalResult.__dataclass_fields__)
    eligible = [SubjectEvalResult(**{k: v for k, v in r.items() if k in fields})
                for r in rows if r["status"] != "unscored"]
    result = summarize(eligible)
    result.update({
        "eligible_coverage_rate": result["coverage_rate"],
        "coverage_rate": round(result["n_estimated"] / len(rows), 4) if rows else None,
        "n_test": len(rows), "n_test_total": len(rows), "n_eligible": len(eligible),
        "n_excluded": len(rows) - len(eligible),
        "excluded_reasons": dict(Counter(r["exclusion_reason"] for r in rows if r["status"] == "unscored")),
    })
    return result


def _summary(subjects: list[dict]) -> dict:
    segments = {}
    for ptype in sorted({r["property_type"] for r in subjects}):
        all_rows = [r for r in subjects if r["property_type"] == ptype]
        segments[ptype] = {"overall": _summarize_rows(all_rows)}
        for field in ("geo_precision", "tier_used", "district"):
            groups = {}
            for row in all_rows:
                groups.setdefault(row.get(field) or "(none)", []).append(row)
            segments[ptype]["by_" + field] = {key: _summarize_rows(rows) for key, rows in sorted(groups.items())
                                              if len(rows) >= MIN_SLICE_SIZE}
    return {"segments": segments, "n_test_total": len(subjects),
            "n_estimated": sum(r["status"] == "estimated" for r in subjects),
            "n_abstained": sum(r["status"] == "abstained" for r in subjects),
            "n_excluded": sum(r["status"] == "unscored" for r in subjects)}


def evaluate_inputs(inputs: dict) -> dict:
    """Pure, deterministic evaluation. No connection and no queries for latest data."""
    records = sorted(inputs["records"], key=lambda r: r["property_id"])
    if len({r["property_id"] for r in records}) != len(records):
        raise ValueError("Duplicate property in frozen inputs")
    if inputs["protocol"] not in PROTOCOLS:
        raise ValueError("Unknown evaluation protocol")
    if inputs["protocol"] == "district_holdout":
        cell_groups = {}
        for r in records:
            if r["split_group"] in ("train", "val", "test"):
                key = (r["property_type_segment"], r["split_district"])
                cell_groups.setdefault(key, set()).add(r["split_group"])
        if any(len(groups) > 1 for groups in cell_groups.values()):
            raise ValueError("district_holdout requires disjoint districts within each segment")
    # Proven shared listing IDs are not safe even if different property IDs exist.
    listing_splits: dict[str, set[str]] = {}
    for r in records:
        for m in r.get("memberships", []):
            listing_splits.setdefault(m["listing_id"], set()).add(r["split_group"])
    if any("train" in groups and "test" in groups for groups in listing_splits.values()):
        raise ValueError("Confirmed listing membership crosses train/test")
    # Snapshot provenance may predate today's membership assignment. A stale
    # train aggregate must not consume a listing/observation now in the test set.
    events = {e["price_event_id"]: e for e in inputs.get("price_event_lineage", [])}
    observation_splits = {}
    for r in records:
        for event_id in (r.get("price_snapshot") or {}).get("source_price_event_ids", []):
            if event_id not in events:
                raise ValueError("Missing price event provenance in frozen inputs")
            event = events[event_id]
            listing_splits.setdefault(event["listing_id"], set()).add(r["split_group"])
            if event.get("observation_id") is not None:
                observation_splits.setdefault(event["observation_id"], set()).add(r["split_group"])
    if any("train" in groups and "test" in groups
           for groups in [*listing_splits.values(), *observation_splits.values()]):
        raise ValueError("Snapshot provenance crosses train/test")
    training = [r for r in records if r["split_group"] == "train" and exclusion_reason(r) is None]
    types = {r["property_type_segment"] for r in records if r["split_group"] == "test"}
    fits = {}
    for ptype in types:
        rows = [r for r in training if attributes(r).property_type == ptype]
        fits[ptype] = fit_training_rows(to_rows([(attributes(r), price_info(r)) for r in rows]),
                                        np.array([attributes(r).district for r in rows]), inputs["split_version"])
    qa_flags = inputs.get("qa_review", {}).get("property_flags", {})
    subjects = []
    for record in records:
        if record["split_group"] != "test":
            continue
        attrs = attributes(record)
        features = record.get("feature_snapshot") or {}
        price = record.get("price_snapshot") or {}
        values = features.get("values") or {}
        reason = exclusion_reason(record)
        result = {
            "property_id": attrs.property_id, "property_type": record["property_type_segment"],
            "district": attrs.district or record["split_district"],
            "geo_precision": values.get("LOC02_PRECISION"), "latitude": values.get("LOC02_LAT"),
            "longitude": values.get("LOC02_LON"), "status": "unscored", "abstain_reason": None,
            "exclusion_reason": reason, "actual_price_per_m2": price.get("price_per_m2_median"),
            "estimated_price_per_m2": None, "estimated_total_price": None,
            "signed_pct_error": None, "abs_pct_error": None, "tier_used": None,
            "n_comparables_used": 0, "displayed_comparables": [], "candidate_property_ids": [],
            "feature_snapshot_id": features.get("snapshot_id"), "price_snapshot_id": price.get("snapshot_id"),
            "geocode_id": (features.get("source_versions") or {}).get("geocode_id"),
            "qa_flags": list(qa_flags.get(attrs.property_id, [])), "qa_comparable_property_ids": [],
        }
        if reason is None:
            candidate_rows = [r for r in training if r["property_id"] != attrs.property_id
                              and attributes(r).property_type == attrs.property_type]
            same_district = [r for r in candidate_rows if attrs.district is not None
                             and attributes(r).district == attrs.district]
            tier = "same_district" if len(same_district) >= MIN_COMPARABLES else "citywide_fallback"
            selected = same_district if tier == "same_district" else candidate_rows
            estimate = estimate_from_pool(attrs, [(attributes(r), price_info(r)) for r in selected],
                                          fits[attrs.property_type], tier, len(same_district))
            result.update({
                "status": estimate.status, "abstain_reason": estimate.abstain_reason,
                "tier_used": estimate.tier_used, "n_comparables_used": estimate.n_comparables_used,
                "estimated_price_per_m2": estimate.estimated_price_per_m2,
                "estimated_total_price": estimate.estimated_total_price,
                "displayed_comparables": estimate.displayed_comparables,
                "candidate_property_ids": [r["property_id"] for r in selected],
                "qa_comparable_property_ids": [r["property_id"] for r in selected if qa_flags.get(r["property_id"])],
                "ledger": estimate.ledger,
            })
            if result["qa_comparable_property_ids"]:
                result["qa_flags"] = sorted(set([*result["qa_flags"], "contains_comparables_under_review"]))
            if estimate.status == "estimated":
                signed = (estimate.estimated_price_per_m2 - result["actual_price_per_m2"]) / result["actual_price_per_m2"]
                result["signed_pct_error"] = signed
                result["abs_pct_error"] = abs(signed)
        subjects.append(result)
    summary = _summary(subjects)
    summary["elasticity"] = {
        ptype: ({key: value for key, value in asdict(fit).items() if key != "train_split_version"} if fit else None)
        for ptype, fit in sorted(fits.items())
    }
    groups = []
    by_id = {r["property_id"]: r for r in records}
    for group in inputs.get("qa_review", {}).get("suspected_duplicate_groups", []):
        assignments = {pid: by_id[pid]["split_group"] for pid in group["property_ids"] if pid in by_id}
        groups.append({"group_id": group["group_id"], "assignments": assignments,
                       "crosses_train_test": "train" in assignments.values() and "test" in assignments.values(),
                       "status": "needs_review"})
    summary["suspected_duplicate_groups"] = groups
    return {
        **{key: inputs[key] for key in ("schema_version", "run_id", "protocol", "split_version",
                                       "feature_set_version", "model_version", "area_basis", "frozen_at")},
        "input_sha256": content_hash(inputs), "qa_review_version": inputs.get("qa_review", {}).get("version"),
        "subjects": subjects, "summary": summary,
        "interpretation": "Cross-sectional diagnostics against observed asking prices; protocols have different cohorts.",
    }


def write_run(inputs: dict, run_root: Path = RUN_ROOT) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", inputs["run_id"]):
        raise ValueError("run_id must be a safe directory name")
    results = evaluate_inputs(inputs)
    directory = run_root / inputs["run_id"]
    directory.mkdir(parents=True, exist_ok=False)
    payloads = {"inputs.json": inputs, "results.json": results, "summary.json": results["summary"]}
    for filename, payload in payloads.items():
        with (directory / filename).open("xb") as handle:
            handle.write(_json_bytes(payload))
    manifest = {"schema_version": 1, "run_id": inputs["run_id"],
                "content_sha256": {name: content_hash(payload) for name, payload in payloads.items()}}
    with (directory / "manifest.json").open("xb") as handle:
        handle.write(_json_bytes(manifest))
    return directory


def differences(new: object, saved: object, where: str = "") -> list[str]:
    """Paths at which two JSON values disagree, allowing for rounding in the last digits."""
    if isinstance(new, dict) and isinstance(saved, dict):
        return [d for key in sorted(set(new) | set(saved)) for d in differences(new.get(key), saved.get(key), f"{where}/{key}")]
    if isinstance(new, list) and isinstance(saved, list) and len(new) == len(saved):
        return [d for i, pair in enumerate(zip(new, saved)) for d in differences(*pair, f"{where}/{i}")]
    if isinstance(new, float) and isinstance(saved, (int, float)):
        return [] if math.isclose(new, saved, rel_tol=TOLERANCE, abs_tol=TOLERANCE) else [where]
    return [] if new == saved else [where]


def replay_run(directory: Path) -> dict:
    read = lambda name: json.loads((directory / name).read_text(encoding="utf-8"))  # noqa: E731
    for name, expected in read("manifest.json")["content_sha256"].items():
        if content_hash(read(name)) != expected:
            raise ValueError(f"Frozen artifact changed: {name}")
    inputs, saved = read("inputs.json"), read("results.json")
    if inputs["environment"] != _environment():
        print(f"Note: saved with {inputs['environment']}, now running {_environment()}")
    different = differences(json.loads(_json_bytes(evaluate_inputs(inputs))), saved)
    if different:
        raise ValueError(f"{len(different)} values differ from the saved results, first at {different[0]}")
    return {"run_id": inputs["run_id"], "replay": "same results", "median_error_pct": {
        ptype: parts["overall"].get("medape_pct") for ptype, parts in saved["summary"]["segments"].items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture")
    capture.add_argument("--run-id", required=True)
    capture.add_argument("--protocol", choices=PROTOCOLS, required=True)
    capture.add_argument("--split-version", required=True)
    capture.add_argument("--feature-version", required=True)
    capture.add_argument("--area-basis", default="unknown")
    capture.add_argument("--qa-review", type=Path, default=DEFAULT_REVIEW)
    capture.add_argument("--run-root", type=Path, default=RUN_ROOT)
    replay = commands.add_parser("replay")
    replay.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    if args.command == "replay":
        print(json.dumps(replay_run(args.run_directory), ensure_ascii=False, indent=2))
    else:
        conn = connect()
        try:
            inputs = capture_inputs(conn, args.run_id, args.protocol, args.split_version,
                                    args.feature_version, args.area_basis, _load_review(args.qa_review))
        finally:
            conn.close()
        directory = write_run(inputs, args.run_root)
        print(json.dumps({"run_directory": str(directory), "summary": evaluate_inputs(inputs)["summary"]},
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
