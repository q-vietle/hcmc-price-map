from src.qa.gold_labels import FieldLabel, GoldLabel
from src.qa.report import compute_qa_report


def _label(listing_id: str, split: str = "audit", annotator: str | None = "reviewer_a", **field_values) -> GoldLabel:
    return GoldLabel(
        listing_id=listing_id, split=split, annotator=annotator,
        fields={name: FieldLabel(gold_value=value) for name, value in field_values.items()},
    )


def test_report_counts_only_annotated_labels():
    labels = [
        _label("L1", property_type="land"),
        _label("L2", annotator=None, property_type="land"),  # never actually annotated
    ]
    extracted = {"L1": {"property_type": "land"}, "L2": {"property_type": "land"}}

    report = compute_qa_report(labels, extracted)
    assert report.n_sample_total == 2
    assert report.n_annotated == 1
    assert report.fields["property_type"].n_judged == 1


def test_report_computes_per_field_accuracy():
    labels = [
        _label("L1", property_type="land", total_price_vnd=5_000_000_000),
        _label("L2", property_type="house", total_price_vnd=6_000_000_000),
    ]
    extracted = {
        "L1": {"property_type": "land", "total_price_vnd": 5_000_000_000},
        "L2": {"property_type": "apartment", "total_price_vnd": 6_000_000_000},  # wrong
    }

    report = compute_qa_report(labels, extracted)
    assert report.fields["property_type"].n_judged == 2
    assert report.fields["property_type"].n_match == 1
    assert report.fields["property_type"].accuracy == 0.5
    assert report.fields["total_price_vnd"].accuracy == 1.0


def test_report_flags_severe_mismatch_for_property_type_and_transaction_type():
    labels = [_label("L1", property_type="land", legal_status="so hong rieng")]
    extracted = {"L1": {"property_type": "apartment", "legal_status": "so hong rieng"}}

    report = compute_qa_report(labels, extracted)
    assert report.fields["property_type"].n_severe_mismatch == 1
    assert report.fields["legal_status"].n_severe_mismatch == 0  # not a severe-tracked field


def test_report_tracks_gold_present_but_extracted_missing():
    labels = [_label("L1", legal_status="so hong rieng")]
    extracted = {"L1": {"legal_status": None}}

    report = compute_qa_report(labels, extracted)
    assert report.fields["legal_status"].n_gold_present_but_extracted_missing == 1
    assert report.fields["legal_status"].n_match == 0


def test_report_computes_evidence_support_rate():
    labels = [_label("L1", project_name="The Prive")]
    extracted = {"L1": {"project_name": "The Prive", "evidence_verified": {"project_name": True}}}

    report = compute_qa_report(labels, extracted)
    assert report.evidence_checked == 1
    assert report.evidence_supported == 1
    assert report.evidence_support_rate == 1.0


def test_report_handles_empty_gold_labels_without_error():
    report = compute_qa_report([], {})
    assert report.n_sample_total == 0
    assert report.n_annotated == 0
    assert report.evidence_support_rate is None
    for field_report in report.fields.values():
        assert field_report.accuracy is None


def test_reviewed_null_detects_unsupported_extraction_and_counts_true_absence():
    label = _label("L1")
    label.fields = {
        "project_name": FieldLabel(reviewed=True, notes="Nearby project only"),
        "street": FieldLabel(reviewed=True, notes="Not stated"),
        "legal_status": FieldLabel(),
    }
    report = compute_qa_report([label], {"L1": {"project_name": "Nearby tower", "street": None}})
    assert report.fields["project_name"].n_gold_null_but_extracted_present == 1
    assert report.fields["street"].n_match == 1
    assert report.fields["legal_status"].n_judged == 0
    assert report.mismatches[0]["field"] == "project_name"


def test_reviewed_unknown_classifications_are_severe_when_extractor_claims_a_type():
    label = _label("L1")
    label.fields = {
        "property_type": FieldLabel(reviewed=True, notes="Property type cannot be determined"),
        "transaction_type": FieldLabel(reviewed=True, notes="Sale and rent are both offered"),
    }
    report = compute_qa_report([label], {"L1": {"property_type": "land", "transaction_type": "sale"}})
    assert report.fields["property_type"].n_severe_mismatch == 1
    assert report.fields["transaction_type"].n_severe_mismatch == 1
    assert len(report.mismatches) == 2
    assert all(mismatch["severe"] for mismatch in report.mismatches)


def test_missing_extraction_row_cannot_match_reviewed_nulls():
    label = _label("L1")
    label.fields = {"project_name": FieldLabel(reviewed=True)}
    report = compute_qa_report([label], {})
    assert report.missing_extraction_ids == ["L1"]
    assert report.fields["project_name"].n_judged == 0


def test_unknown_basis_matches_extraction_null_but_known_basis_counts_missing():
    labels = [_label("L1", area_basis="unknown"), _label("L2", area_basis="parcel")]
    report = compute_qa_report(labels, {"L1": {"area_basis": None}, "L2": {"area_basis": None}})
    assert report.fields["area_basis"].n_match == 1
    assert report.fields["area_basis"].n_gold_present_but_extracted_missing == 1


def test_text_comparison_ignores_case_and_spacing_but_keeps_address_differences():
    labels = [_label("L1", street="Le  Loi", district_raw="Quan 1")]
    report = compute_qa_report(labels, {"L1": {"street": " LE loi ", "district_raw": "Quan 1, TPHCM"}})
    assert report.fields["street"].n_match == 1
    assert report.fields["district_raw"].n_match == 0
