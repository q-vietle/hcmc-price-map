"""Regression checks for immutable T25 evaluation inputs and replay.

Pure tests require no database. The one integration test writes only fresh,
uniquely named fixtures in hcmc_land_test and removes those exact fixtures.
"""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import shutil
from uuid import uuid4

import pytest

from src.modeling import frozen_evaluation as frozen


@pytest.fixture
def artifact_dir():
    # pytest's Windows mode-0700 tmp directory is unreadable in this workspace
    # sandbox. Ordinary mkdir inherits the workspace ACL without changing it.
    root = (Path(__file__).resolve().parents[1] / "scratch").resolve()
    directory = root / f"frozen_test_artifacts_{uuid4().hex}"
    directory.mkdir(parents=True)
    try:
        yield directory
    finally:
        resolved = directory.resolve()
        assert root in resolved.parents and resolved.name.startswith("frozen_test_artifacts_")
        shutil.rmtree(resolved)


def _record(pid, group="train", area=100.0, price=20_000_000.0):
    return {
        "property_id": pid,
        "split_group": group,
        "property_type_segment": "land",
        "split_district": "District QA",
        "split_exclusion_reason": None,
        "split_assigned_at": "2026-01-01T00:00:00+00:00",
        "property_status": "active",
        "memberships": [{"listing_id": f"listing_{pid}"}],
        "feature_snapshot": {
            "snapshot_id": f"feature_{pid}",
            "values": {"PHY01": "land", "PHY02": math.log(area), "LOC01": "District QA",
                       "LOC02_PRECISION": "WARD", "LOC02_LAT": 10.8, "LOC02_LON": 106.7},
            "source_versions": {"geocode_id": f"geo_{pid}"},
        },
        "price_snapshot": {
            "snapshot_id": f"price_{pid}", "price_per_m2_median": price,
            "price_median": round(area * price) if price is not None else None,
            "area_basis": "unknown", "has_unverified_members": False,
            "source_price_event_ids": [],
        },
    }


def _inputs():
    # A real nonzero elasticity can be fit; leakage into the fit is observable.
    training = [_record(f"train_{i:02}", area=50.0 + i * 10,
                        price=20_000_000 * ((50.0 + i * 10) / 100) ** -0.5)
                for i in range(12)]
    return {
        "schema_version": 1, "run_id": "test-frozen-run", "protocol": "within_district",
        "split_version": "test-frozen-split", "feature_set_version": "test-frozen-features",
        "model_version": frozen.MODEL_VERSION, "area_basis": "unknown",
        "frozen_at": "2026-01-02T00:00:00+00:00",
        "records": [*training, _record("test_first", "test", area=120),
                    _record("test_second", "test", area=400),
                    _record("val_extreme", "val", area=500, price=1e15),
                    _record("excluded_extreme", "excluded", area=900, price=1)],
        "segments": [{"property_type_segment": "land", "n_test": 2}],
        "price_event_lineage": [],
        "qa_review": {"version": "qa-test-v1", "property_flags": {}, "suspected_duplicate_groups": []},
        "environment": frozen._environment(),
    }


def _subjects(result):
    return {r["property_id"]: r for r in result["subjects"]}


def _deny_db(*args, **kwargs):
    raise AssertionError("Evaluation/replay must not read a live database")


def test_train_only_fit_and_candidates_ignore_other_test_labels(monkeypatch):
    monkeypatch.setattr(frozen, "connect", _deny_db)
    inputs = _inputs()
    baseline = frozen.evaluate_inputs(inputs)
    first = _subjects(baseline)["test_first"]
    assert first["status"] == "estimated"
    assert set(first["candidate_property_ids"]) == {f"train_{i:02}" for i in range(12)}
    assert baseline["summary"]["elasticity"]["land"]["n_obs"] == 12
    assert baseline["summary"]["elasticity"]["land"]["slope"] == pytest.approx(-0.5)

    mutated = deepcopy(inputs)
    other_test = next(r for r in mutated["records"] if r["property_id"] == "test_second")
    other_test["price_snapshot"].update(price_per_m2_median=1e17, price_median=4e19)
    result = frozen.evaluate_inputs(mutated)
    assert _subjects(result)["test_first"] == first
    assert result["summary"]["elasticity"] == baseline["summary"]["elasticity"]
    assert _subjects(result)["test_second"]["estimated_price_per_m2"] == _subjects(baseline)["test_second"]["estimated_price_per_m2"]
    assert _subjects(result)["test_second"]["abs_pct_error"] != _subjects(baseline)["test_second"]["abs_pct_error"]


def test_qa_flags_annotate_without_changing_labels_or_candidate_pool():
    inputs = _inputs()
    baseline = frozen.evaluate_inputs(inputs)
    inputs["qa_review"] = {
        "version": "qa-review-v2",
        "property_flags": {"test_first": ["source_price_conflict"],
                           "train_00": ["possible_duplicate_across_split"]},
        "suspected_duplicate_groups": [{"group_id": "suspect-1", "status": "needs_review",
                                        "property_ids": ["test_first", "train_00"]}],
    }
    annotated = frozen.evaluate_inputs(inputs)
    assert annotated["qa_review_version"] == "qa-review-v2"
    for pid, row in _subjects(annotated).items():
        original = _subjects(baseline)[pid]
        for key in ("actual_price_per_m2", "estimated_price_per_m2", "candidate_property_ids", "abs_pct_error"):
            assert row[key] == original[key]
        assert "train_00" in row["candidate_property_ids"]
        assert row["qa_comparable_property_ids"] == ["train_00"]
        assert "contains_comparables_under_review" in row["qa_flags"]
    assert "source_price_conflict" in _subjects(annotated)["test_first"]["qa_flags"]
    assert annotated["summary"]["suspected_duplicate_groups"][0]["crosses_train_test"] is True
    assert annotated["summary"]["n_test_total"] == baseline["summary"]["n_test_total"]


def test_full_test_denominator_keeps_unscored_manifest_members(artifact_dir):
    inputs = _inputs()
    missing = _record("test_no_price", "test", price=None)
    unverified = _record("test_unverified", "test")
    unverified["price_snapshot"]["has_unverified_members"] = True
    inputs["records"].extend([missing, unverified])
    inputs["segments"][0]["n_test"] = 4
    directory = frozen.write_run(inputs, artifact_dir)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_test_total"] == 4
    assert summary["n_estimated"] == 2
    assert summary["n_excluded"] == 2
    overall = summary["segments"]["land"]["overall"]
    assert overall["n_test_total"] == 4
    assert overall["n_test"] == 4
    assert overall["coverage_rate"] == 0.5
    assert overall["eligible_coverage_rate"] == 1.0
    assert overall["n_eligible"] == 2
    assert overall["excluded_reasons"] == {"missing_or_invalid_observed_price": 1, "property_grouping_unverified": 1}
    subjects = _subjects(json.loads((directory / "results.json").read_text(encoding="utf-8")))
    assert set(subjects) == {"test_first", "test_second", "test_no_price", "test_unverified"}
    assert subjects["test_no_price"]["status"] == "unscored"


def test_replay_gives_the_saved_results_without_a_database(artifact_dir, monkeypatch):
    directory = frozen.write_run(_inputs(), artifact_dir)
    monkeypatch.setattr(frozen, "connect", _deny_db)
    assert frozen.replay_run(directory)["replay"] == "same results"


def test_replay_ignores_rounding_and_line_endings_but_not_a_changed_result(artifact_dir, monkeypatch):
    directory = frozen.write_run(_inputs(), artifact_dir)
    path = directory / "results.json"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))  # a Windows checkout
    evaluate = frozen.evaluate_inputs

    def shifted(factor):
        def run(inputs):
            result = evaluate(inputs)
            result["subjects"][0]["estimated_price_per_m2"] *= factor
            return result
        return run

    monkeypatch.setattr(frozen, "evaluate_inputs", shifted(1 + 1e-13))
    assert frozen.replay_run(directory)["replay"] == "same results"
    monkeypatch.setattr(frozen, "evaluate_inputs", shifted(1.001))
    with pytest.raises(ValueError, match="1 values differ from the saved results, first at /subjects/0/estimated_price_per_m2"):
        frozen.replay_run(directory)


def test_run_overwrite_is_refused_without_changing_artifacts(artifact_dir):
    inputs = _inputs()
    directory = frozen.write_run(inputs, artifact_dir)
    original = {p.name: p.read_bytes() for p in directory.iterdir()}
    inputs["records"][0]["price_snapshot"]["price_per_m2_median"] = 1
    with pytest.raises(FileExistsError):
        frozen.write_run(inputs, artifact_dir)
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == original


@pytest.mark.parametrize("filename", ["inputs.json", "results.json", "summary.json"])
def test_replay_rejects_tampered_artifact(artifact_dir, filename):
    directory = frozen.write_run(_inputs(), artifact_dir)
    artifact = directory / filename
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    payload["added"] = 1
    artifact.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=f"Frozen artifact changed: {filename}"):
        frozen.replay_run(directory)


def test_proven_listing_overlap_across_train_test_is_refused():
    inputs = _inputs()
    subject = next(r for r in inputs["records"] if r["property_id"] == "test_first")
    subject["memberships"] = deepcopy(inputs["records"][0]["memberships"])
    with pytest.raises(ValueError, match="Confirmed listing membership crosses train/test"):
        frozen.evaluate_inputs(inputs)


def test_district_holdout_refuses_same_segment_district_in_train_and_test():
    inputs = _inputs()
    inputs["protocol"] = "district_holdout"
    # The cohort is still an intentional within-district split; changing its
    # label cannot turn it into evidence for generalization to unseen districts.
    with pytest.raises(ValueError, match="district_holdout"):
        frozen.evaluate_inputs(inputs)


def test_district_holdout_accepts_disjoint_districts_and_uses_citywide_pool():
    inputs = _inputs()
    inputs["protocol"] = "district_holdout"
    for record in inputs["records"]:
        district = f"District {record['split_group']}"
        record["split_district"] = district
        record["feature_snapshot"]["values"]["LOC01"] = district
    result = frozen.evaluate_inputs(inputs)
    assert all(r["status"] == "estimated" for r in result["subjects"])
    assert all(r["tier_used"] == "citywide_fallback" for r in result["subjects"])


def test_stale_train_price_event_cannot_reference_test_listing_provenance():
    inputs = _inputs()
    train = inputs["records"][0]
    subject = next(r for r in inputs["records"] if r["property_id"] == "test_first")
    assert train["memberships"] != subject["memberships"]
    train["price_snapshot"]["source_price_event_ids"] = [101]
    inputs["price_event_lineage"] = [{
        "price_event_id": 101, "property_id": train["property_id"],
        "listing_id": subject["memberships"][0]["listing_id"], "observation_id": 501,
    }]
    with pytest.raises(ValueError, match="provenance"):
        frozen.evaluate_inputs(inputs)


def test_shared_observation_cannot_cross_splits_under_distinct_event_and_listing_ids():
    inputs = _inputs()
    train = inputs["records"][0]
    subject = next(r for r in inputs["records"] if r["property_id"] == "test_first")
    train["price_snapshot"]["source_price_event_ids"] = [101]
    subject["price_snapshot"]["source_price_event_ids"] = [202]
    inputs["price_event_lineage"] = [
        {"price_event_id": 101, "property_id": train["property_id"],
         "listing_id": train["memberships"][0]["listing_id"], "observation_id": 501},
        {"price_event_id": 202, "property_id": subject["property_id"],
         "listing_id": subject["memberships"][0]["listing_id"], "observation_id": 502},
    ]
    # Distinct provenance remains valid; only reusing the observation leaks.
    assert _subjects(frozen.evaluate_inputs(inputs))["test_first"]["status"] == "estimated"
    inputs["price_event_lineage"][1]["observation_id"] = 501
    with pytest.raises(ValueError, match="provenance"):
        frozen.evaluate_inputs(inputs)


def test_referenced_price_event_missing_from_frozen_lineage_is_refused():
    inputs = _inputs()
    inputs["records"][0]["price_snapshot"]["source_price_event_ids"] = [404]
    assert inputs["price_event_lineage"] == []
    with pytest.raises(ValueError, match="provenance"):
        frozen.evaluate_inputs(inputs)


def test_unverified_current_membership_overrides_stale_verified_price_flag():
    inputs = _inputs()
    train = inputs["records"][0]
    subject = next(r for r in inputs["records"] if r["property_id"] == "test_first")
    for record in (train, subject):
        assert record["price_snapshot"]["has_unverified_members"] is False
        record["memberships"][0]["match_confidence"] = "high_unverified"
    results = frozen.evaluate_inputs(inputs)
    subjects = _subjects(results)
    assert subjects["test_first"]["status"] == "unscored"
    assert "unverified" in subjects["test_first"]["exclusion_reason"]
    assert subjects["test_second"]["status"] == "estimated"
    assert train["property_id"] not in subjects["test_second"]["candidate_property_ids"]
    assert results["summary"]["elasticity"]["land"]["n_obs"] == 11


def test_review_loader_preserves_version_and_omits_private_source_evidence(artifact_dir):
    path = artifact_dir / "queue.json"
    path.write_text(json.dumps({"schema_version": "land-price-review-v1", "queue_version": "qa-locked-v7",
                               "property_flags": {"test_first": ["source_price_conflict"]},
                               "suspected_duplicate_groups": [], "sources": {"private": "do not export"}}), encoding="utf-8")
    review = frozen._load_review(path)
    assert review["version"] == "qa-locked-v7"
    assert review["property_flags"]["test_first"] == ["source_price_conflict"]
    assert "sources" not in review


def test_capture_pins_latest_rows_and_replays_after_new_db_snapshots(artifact_dir, monkeypatch):
    """Exercise selection order and immutable replay on the test DB only."""
    from psycopg import OperationalError
    from psycopg.types.json import Jsonb
    from src.db.connection import DbConfig, connect

    config = DbConfig(dbname="hcmc_land_test")
    try:
        setup = connect(config)
    except OperationalError as exc:
        pytest.skip(f"hcmc_land_test unavailable: {type(exc).__name__}")
    assert setup.info.dbname == "hcmc_land_test"
    prefix = f"test_frozen_{uuid4().hex[:12]}"
    split_version, feature_version = f"{prefix}_split", f"{prefix}_features"
    good_train = [f"{prefix}_train{i}" for i in range(3)]
    bad_train = f"{prefix}_train_unverified"
    test_ids = [f"{prefix}_test{i}" for i in range(4)]
    property_ids = good_train + [bad_train] + test_ids
    old = datetime.now(timezone.utc) - timedelta(hours=2)
    newer = old + timedelta(hours=1)

    def add_feature(conn, pid, when, area=100, district="District QA"):
        values = {"PHY01": "land", "PHY02": math.log(area), "LOC01": district,
                  "LOC02_PRECISION": "WARD", "LOC02_LAT": 10.8, "LOC02_LON": 106.7}
        return conn.execute(
            "INSERT INTO feature_snapshots (property_id,t0,feature_set_version,values,missing_reasons,source_versions,computed_at) "
            "VALUES (%s,%s,%s,%s,'{}','{}',%s) RETURNING snapshot_id",
            (pid, when, feature_version, Jsonb(values), when),
        ).fetchone()[0]

    def add_price(conn, pid, when, price=20_000_000, unverified=False):
        return conn.execute(
            "INSERT INTO property_snapshots (property_id,resolution_version,window_start,window_end,area_basis,"
            "n_listings,n_sources,n_price_events,source_price_event_ids,price_median,price_per_m2_median,has_unverified_members,computed_at) "
            "VALUES (%s,%s,%s,%s,'unknown',1,1,0,'{}',%s,%s,%s,%s) RETURNING snapshot_id",
            (pid, prefix, old, newer, int(price * 100) if price is not None else None, price, unverified, when),
        ).fetchone()[0]

    try:
        for pid in property_ids:
            setup.execute("INSERT INTO properties (property_id,property_type,listing_ids,n_sources,resolution_version) "
                          "VALUES (%s,'land','{}',1,%s)", (pid, prefix))
            add_feature(setup, pid, old)
            add_price(setup, pid, old)
            setup.execute("INSERT INTO dataset_splits (split_version,property_id,property_type_segment,geographic_unit,split_group) "
                          "VALUES (%s,%s,'land','District QA',%s)",
                          (split_version, pid, "test" if pid in test_ids else "train"))
        setup.execute("INSERT INTO dataset_split_segments (split_version,property_type_segment,status,n_properties,n_geographic_units,n_train,n_test) "
                      "VALUES (%s,'land','eligible',8,1,4,4)", (split_version,))
        new_bad_train = add_price(setup, bad_train, newer, unverified=True)
        new_unverified = add_price(setup, test_ids[2], newer, unverified=True)
        new_null = add_price(setup, test_ids[3], newer, price=None)
        setup.commit()

        # capture_inputs needs its own idle connection: no surrounding fixture transaction.
        with connect(config) as fresh:
            inputs = frozen.capture_inputs(fresh, prefix, "within_district", split_version, feature_version)
        records = {r["property_id"]: r for r in inputs["records"]}
        assert records[bad_train]["price_snapshot"]["snapshot_id"] == new_bad_train
        assert records[test_ids[2]]["price_snapshot"]["snapshot_id"] == new_unverified
        assert records[test_ids[3]]["price_snapshot"]["snapshot_id"] == new_null
        results = frozen.evaluate_inputs(inputs)
        subjects = _subjects(results)
        assert subjects[test_ids[2]]["exclusion_reason"] == "property_grouping_unverified"
        assert subjects[test_ids[3]]["exclusion_reason"] == "missing_or_invalid_observed_price"
        assert subjects[test_ids[0]]["status"] == "estimated"
        assert set(subjects[test_ids[0]]["candidate_property_ids"]) == set(good_train)
        assert results["summary"]["n_test_total"] == 4
        assert results["summary"]["n_estimated"] == 2
        assert results["summary"]["n_excluded"] == 2
        directory = frozen.write_run(inputs, artifact_dir)
        saved = {p.name: p.read_bytes() for p in directory.iterdir()}

        # Append conflicting latest values and change a split in isolated test fixtures.
        later = datetime.now(timezone.utc)
        latest_price = add_price(setup, test_ids[0], later, price=1)
        latest_feature = add_feature(setup, test_ids[0], later, area=10000, district="Other District")
        setup.execute("UPDATE dataset_splits SET split_group='train' WHERE split_version=%s AND property_id=%s",
                      (split_version, test_ids[1]))
        setup.commit()
        with connect(config) as fresh:
            changed = frozen.capture_inputs(fresh, f"{prefix}_later", "within_district", split_version, feature_version)
        changed_records = {r["property_id"]: r for r in changed["records"]}
        assert changed_records[test_ids[0]]["price_snapshot"]["snapshot_id"] == latest_price
        assert changed_records[test_ids[0]]["feature_snapshot"]["snapshot_id"] == latest_feature
        assert changed_records[test_ids[1]]["split_group"] == "train"

        monkeypatch.setattr(frozen, "connect", _deny_db)
        assert frozen.evaluate_inputs(inputs) == results
        assert frozen.replay_run(directory)["replay"] == "same results"
        assert {p.name: p.read_bytes() for p in directory.iterdir()} == saved
    finally:
        setup.rollback()
        for table in ("dataset_splits", "dataset_split_segments"):
            setup.execute(f"DELETE FROM {table} WHERE split_version=%s", (split_version,))
        for table in ("feature_snapshots", "property_snapshots", "properties"):
            setup.execute(f"DELETE FROM {table} WHERE property_id=ANY(%s)", (property_ids,))
        setup.commit()
        setup.close()
