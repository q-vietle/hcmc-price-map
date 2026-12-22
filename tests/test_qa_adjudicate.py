import json
from copy import deepcopy

import pytest

from src.qa.adjudicate import AdjudicationBatch, load_review_inputs


def _inputs(tmp_path):
    gold = tmp_path / "gold.jsonl"
    snapshot = tmp_path / "snapshot.jsonl"
    decisions = tmp_path / "decisions.json"
    gold.write_text(json.dumps({
        "listing_id": "A1", "split": "audit", "annotator": "reviewer",
        "fields": {"transaction_type": {"reviewed": True, "gold_value": None}},
        "_context": {"title_raw": "For sale or rent"},
    }) + "\n", encoding="utf-8")
    snapshot.write_text(json.dumps({"listing_id": "A1", "transaction_type": "sale"}) + "\n", encoding="utf-8")
    payload = {
        "version": "v1", "reviewer": "reviewer", "reviewed_at": "2026-09-16T15:00:00Z",
        "records": [{
            "listing_id": "A1", "split": "audit", "field": "transaction_type",
            "extracted_value": "sale", "gold_value": None, "decision": "quarantine",
            "reason": "Mixed offer", "resolution_notes": "Hold until source clarified",
            "evidence": [{"source_field": "title_raw", "quote": "sale or rent"}],
        }],
    }
    decisions.write_text(json.dumps(payload), encoding="utf-8")
    return decisions, gold, snapshot, payload


def test_reviewed_null_classification_requires_disposition_without_changing_baseline(tmp_path):
    decisions, gold, snapshot, _ = _inputs(tmp_path)
    before = (gold.read_bytes(), snapshot.read_bytes())
    batch, samples = load_review_inputs(decisions, gold, snapshot)
    assert batch.records[0].gold_value is None
    assert samples["A1"]["fields"]["transaction_type"]["reviewed"] is True
    assert (gold.read_bytes(), snapshot.read_bytes()) == before


@pytest.mark.parametrize("problem", ["wrong_quote", "wrong_gold", "wrong_split", "duplicate", "extra_listing"])
def test_review_input_rejects_unsupported_or_incomplete_disposition(tmp_path, problem):
    decisions, gold, snapshot, payload = _inputs(tmp_path)
    record = payload["records"][0]
    if problem == "wrong_quote":
        record["evidence"][0]["quote"] = "sale only"
    elif problem == "wrong_gold":
        record["gold_value"] = "rent"
    elif problem == "wrong_split":
        record["split"] = "dev"
    elif problem == "duplicate":
        payload["records"].append(deepcopy(record))
    else:
        record["listing_id"] = "not-in-baseline"
    decisions.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_review_inputs(decisions, gold, snapshot)


def test_review_rejects_missing_snapshot_row(tmp_path):
    decisions, gold, snapshot, _ = _inputs(tmp_path)
    snapshot.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete"):
        load_review_inputs(decisions, gold, snapshot)


def test_review_timestamp_must_be_unambiguous(tmp_path):
    _, _, _, payload = _inputs(tmp_path)
    payload["reviewed_at"] = "2026-09-16T15:00:00"
    with pytest.raises(ValueError, match="timezone"):
        AdjudicationBatch.model_validate(payload)
