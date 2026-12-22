"""Frozen-run export regressions: no database or latest mutable labels."""

import copy
import json

import pytest

from src.export_verification_data import build_verification_geojson, build_verification_rows, run


def _subject(pid="p1", *, actual=100_000_000, prediction=110_000_000, precision="DISTRICT", **changes):
    signed = (prediction - actual) / actual if prediction is not None and actual else None
    return {
        "property_id": pid, "property_type": "land", "district": "Quận 7",
        "geo_precision": precision, "latitude": 10.7, "longitude": 106.7,
        "status": "estimated", "abstain_reason": None, "exclusion_reason": None,
        "actual_price_per_m2": actual, "estimated_price_per_m2": prediction,
        "estimated_total_price": prediction * 80 if prediction else None,
        "signed_pct_error": signed, "abs_pct_error": abs(signed) if signed is not None else None,
        "tier_used": "same_district", "n_comparables_used": 5, "displayed_comparables": [],
        "feature_snapshot_id": 11, "price_snapshot_id": 22, "qa_flags": [], **changes,
    }


def _run(*subjects, protocol="within_district", run_id=None):
    return {
        "schema_version": 1, "protocol": protocol, "run_id": run_id or f"run-{protocol}",
        "split_version": f"split-{protocol}", "feature_set_version": "t21-v2-amenities",
        "model_version": "t25-frozen-v2", "area_basis": "unknown",
        "frozen_at": "2026-09-16T12:00:00+00:00", "input_sha256": "a" * 64,
        "subjects": list(subjects),
    }


def test_same_property_preserves_both_protocol_results_and_qualified_paths():
    rows = build_verification_rows([
        _run(_subject(prediction=110_000_000)),
        _run(_subject(prediction=160_000_000), protocol="district_holdout"),
    ])
    assert len(rows) == 2
    assert {r["protocol"] for r in rows} == {"within_district", "district_holdout"}
    assert len({r["detail_path"] for r in rows}) == 2
    assert {r["abs_pct_error"] for r in rows} == {0.1, 0.6}


def test_district_aggregate_never_mixes_protocol_run_type_or_precision():
    runs = [
        _run(_subject(), _subject("p2", prediction=130_000_000),
             _subject("house", property_type="house"), _subject("ward", precision="WARD")),
        _run(_subject(prediction=200_000_000), protocol="district_holdout"),
    ]
    features = build_verification_geojson(build_verification_rows(runs))["features"]
    assert len(features) == 4
    land_district = [f["properties"] for f in features if f["properties"]["property_type"] == "land" and f["properties"]["geo_precision"] == "DISTRICT"]
    assert {p["protocol"]: p["medape_pct"] for p in land_district} == {"within_district": 20.0, "district_holdout": 100.0}
    assert {p["protocol"]: p["n_total"] for p in land_district} == {"within_district": 2, "district_holdout": 1}


@pytest.mark.parametrize("precision", ["WARD", "DISTRICT"])
def test_ward_and_district_are_aggregate_markers_even_for_a_single_subject(precision):
    feature = build_verification_geojson(build_verification_rows([_run(_subject(precision=precision))]))["features"][0]
    assert feature["properties"]["kind"] == "district_aggregate"
    assert "property_id" not in feature["properties"]
    assert feature["properties"]["geo_precision"] == precision


def test_street_point_retains_approximate_precision_and_frozen_location():
    subject = _subject(precision="STREET", latitude=10.77, longitude=106.72)
    feature = build_verification_geojson(build_verification_rows([_run(subject)]))["features"][0]
    assert feature["geometry"]["coordinates"] == [106.72, 10.77]
    assert feature["properties"]["kind"] == "point"
    assert feature["properties"]["geo_precision"] == "STREET"


def test_abstained_and_excluded_remain_in_denominator_without_an_error():
    rows = build_verification_rows([_run(
        _subject(),
        _subject("p2", status="abstained", prediction=None, abstain_reason="too few comparables"),
        _subject("p3", status="unscored", actual=None, prediction=None, exclusion_reason="no observed asking price"),
    )])
    props = build_verification_geojson(rows)["features"][0]["properties"]
    assert props["n_total"] == 3
    assert props["n_scored"] == props["n_abstained"] == props["n_excluded"] == 1
    assert props["medape_pct"] == 10.0
    assert rows[1]["abs_pct_error"] is rows[2]["abs_pct_error"] is None


def test_unscored_only_group_is_null_error_for_grey_rendering():
    rows = build_verification_rows([_run(_subject(status="unscored", actual=None, prediction=None))])
    props = build_verification_geojson(rows)["features"][0]["properties"]
    assert props["n_total"] == props["n_excluded"] == 1
    assert props["medape_pct"] is None


def test_unknown_precision_is_not_plotted_but_subject_is_kept():
    rows = build_verification_rows([_run(_subject(precision="UNKNOWN", latitude=None, longitude=None))])
    assert len(rows) == 1
    assert build_verification_geojson(rows)["features"] == []


def test_qa_flags_preserved_without_silently_changing_label_or_metric():
    subject = _subject(actual=100_000, prediction=10_000_000, qa_flags=["land_price_needs_review"])
    rows = build_verification_rows([_run(subject)])
    props = build_verification_geojson(rows)["features"][0]["properties"]
    assert rows[0]["actual_price_per_m2"] == 100_000
    assert props["medape_pct"] == 9900.0
    assert props["n_qa_flagged"] == 1


def test_export_uses_saved_errors_and_public_fields_only():
    subject = _subject(abs_pct_error=0.12345, signed_pct_error=0.12345, private_raw_html="private")
    rows = build_verification_rows([_run(subject)])
    assert rows[0]["abs_pct_error"] == 0.12345
    assert rows[0]["feature_snapshot_id"] == 11
    assert rows[0]["price_snapshot_id"] == 22
    assert "private_raw_html" not in rows[0]


def test_export_writes_immutable_details_from_two_runs_and_keeps_legacy_files(tmp_path):
    input_a = tmp_path / "within.json"
    input_b = tmp_path / "holdout.json"
    input_a.write_text(json.dumps(_run(_subject(), _subject("unknown", precision="UNKNOWN", latitude=None, longitude=None))), encoding="utf-8")
    input_b.write_text(json.dumps(_run(_subject(prediction=150_000_000), protocol="district_holdout")), encoding="utf-8")
    output = tmp_path / "public"
    legacy = output / "verification" / "p1.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("historical artifact", encoding="utf-8")
    manifest = run(input_a, input_b, output)
    assert legacy.read_text(encoding="utf-8") == "historical artifact"
    assert manifest["protocols"]["within_district"]["n_total"] == 2
    assert manifest["protocols"]["within_district"]["n_unplotted"] == 1
    assert manifest["protocols"]["within_district"]["results_sha256"] != manifest["protocols"]["district_holdout"]["results_sha256"]
    for protocol in ("within_district", "district_holdout"):
        detail = json.loads((output / f"verification/{protocol}/run-{protocol}/p1.json").read_text(encoding="utf-8"))
        assert detail["protocol"] == protocol
    first = (output / "verification.geojson").read_bytes()
    run(input_a, input_b, output)
    assert (output / "verification.geojson").read_bytes() == first
    input_a.write_text(json.dumps(_run(_subject(prediction=999_000_000))), encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to replace a frozen detail"):
        run(input_a, input_b, output)
    assert (output / "verification.geojson").read_bytes() == first


def test_rejects_duplicate_subjects_and_ambiguous_protocol():
    with pytest.raises(ValueError, match="Duplicate subject"):
        build_verification_rows([_run(_subject(), _subject())])
    with pytest.raises(ValueError, match="More than one run"):
        build_verification_rows([_run(_subject()), _run(_subject(), run_id="another")])


def test_rejects_invalid_contract_or_unsafe_output_paths():
    frozen = _run(_subject())
    bad = copy.deepcopy(frozen)
    bad["subjects"][0].pop("price_snapshot_id")
    with pytest.raises(ValueError, match="missing fields"):
        build_verification_rows([bad])
    bad = copy.deepcopy(frozen)
    bad["run_id"] = "../elsewhere"
    with pytest.raises(ValueError, match="Unsafe artifact identifier"):
        build_verification_rows([bad])
