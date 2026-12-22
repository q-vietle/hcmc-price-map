import hashlib
import json
import sys

from src.qa import cli


def test_report_replays_frozen_snapshot_without_database_and_separates_splits(tmp_path, monkeypatch):
    gold = tmp_path / "gold.jsonl"
    gold.write_text("\n".join(json.dumps({
        "listing_id": listing_id, "split": split, "annotator": "reviewer",
        "fields": {"property_type": {"gold_value": "land", "reviewed": True}},
    }) for listing_id, split in [("D1", "dev"), ("A1", "audit")]), encoding="utf-8")
    snapshot = tmp_path / "extraction.jsonl"
    snapshot.write_text('\n'.join([
        '{"listing_id":"D1","property_type":"land"}',
        '{"listing_id":"A1","property_type":"house"}',
    ]), encoding="utf-8")
    output = tmp_path / "report.json"
    frozen = tmp_path / "frozen.jsonl"
    monkeypatch.setattr(sys, "argv", ["qa", "report", "--gold", str(gold), "--extracted-jsonl", str(snapshot), "--snapshot-output", str(frozen), "--output", str(output)])
    monkeypatch.setattr(cli, "connect", lambda: (_ for _ in ()).throw(AssertionError("DB must not be contacted")))
    cli.main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["splits"]["dev"]["fields"]["property_type"]["accuracy"] == 1.0
    assert result["splits"]["audit"]["fields"]["property_type"]["n_severe_mismatch"] == 1
    assert len(result["gold_sha256"]) == len(result["extraction_sha256"]) == 64
    assert result["extraction_sha256"] == hashlib.sha256(frozen.read_bytes()).hexdigest()
