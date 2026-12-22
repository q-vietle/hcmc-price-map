import json

import pytest

from src.qa.gold_labels import ANNOTATABLE_FIELDS, FieldLabel, GoldLabel, annotated_only, load_gold_labels, write_sample_for_annotation
from src.qa.sampling import SampleResult


def _row(listing_id: str) -> dict:
    return dict(
        listing_id=listing_id, source="mogi_vn", property_type="land", transaction_type="sale",
        total_price_vnd=5_000_000_000, area_m2=100.0, area_basis="parcel", street=None, ward=None,
        district_raw="Quan 1", legal_status=None, project_name=None,
        title_raw="Ban dat", description_raw="Mo ta", price_text_raw="5 ty",
        area_text_raw="100m2", location_text_raw="Quan 1", validation_flags=[],
    )


def test_write_sample_for_annotation_writes_empty_gold_fields(tmp_path):
    sample = SampleResult(dev=[_row("L1")], audit=[_row("L2")], requested_n=2)
    output_path = tmp_path / "sample.jsonl"

    write_sample_for_annotation(sample, output_path)
    lines = output_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    records = [json.loads(line) for line in lines]
    splits = {r["listing_id"]: r["split"] for r in records}
    assert splits == {"L1": "dev", "L2": "audit"}
    for record in records:
        assert set(record["fields"].keys()) == set(ANNOTATABLE_FIELDS)
        assert all(f["gold_value"] is None for f in record["fields"].values())  # never pre-filled
        assert record["annotator"] is None
        assert "_context" in record
        assert record["_context"]["current_extraction"]["property_type"] == "land"


def test_load_gold_labels_round_trips(tmp_path):
    sample = SampleResult(dev=[_row("L1")], audit=[], requested_n=1)
    path = tmp_path / "sample.jsonl"
    write_sample_for_annotation(sample, path)

    labels = load_gold_labels(path)
    assert len(labels) == 1
    assert labels[0].listing_id == "L1"
    assert labels[0].split == "dev"


def test_annotated_only_excludes_untouched_placeholders(tmp_path):
    sample = SampleResult(dev=[_row("L1"), _row("L2")], audit=[], requested_n=2)
    path = tmp_path / "sample.jsonl"
    write_sample_for_annotation(sample, path)
    labels = load_gold_labels(path)

    # simulate an annotator filling in only L1
    labels[0].annotator = "reviewer_a"
    labels[0].fields["property_type"].gold_value = "land"

    assert annotated_only(labels) == [labels[0]]


def test_gold_label_disagreement_notes_field_exists():
    label = GoldLabel(listing_id="L1", split="audit", disagreement_notes="Annotator A said land, B said other; A's read of the source text was more literal, kept A's value.")
    assert label.disagreement_notes is not None


def test_explicitly_reviewed_null_is_not_an_untouched_placeholder():
    judged = GoldLabel(listing_id="L1", split="audit", annotator="reviewer_a", fields={"project_name": FieldLabel(reviewed=True)})
    untouched = GoldLabel(listing_id="L2", split="audit", annotator="reviewer_a", fields={"project_name": FieldLabel()})
    assert annotated_only([judged, untouched]) == [judged]


def test_duplicate_listing_ids_cannot_inflate_gold_counts(tmp_path):
    label = GoldLabel(listing_id="L1", split="audit").model_dump_json()
    path = tmp_path / "duplicate.jsonl"
    path.write_text(label + "\n" + label + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate listing IDs"):
        load_gold_labels(path)
