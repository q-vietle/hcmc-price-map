"""Tests for src/entity_resolution: standardization, pair scoring,
blocking/grouping, and price-interval aggregation.
"""

from src.entity_resolution.similarity import score_pair
from src.entity_resolution.standardize import (
    standardize_district,
    standardize_street,
    standardize_text_blob,
    standardize_ward,
)


def test_standardize_ward_folds_prefix_and_accents():
    assert standardize_ward("Phường 12") == "12"
    assert standardize_ward("P.12") == "12"
    assert standardize_ward("P 12") == "12"
    assert standardize_ward(None) is None
    assert standardize_ward("") is None


def test_standardize_street_folds_prefix_and_accents():
    assert standardize_street("Đường Nguyễn Văn Linh") == "nguyen van linh"
    assert standardize_street("Duong Nguyen Van Linh") == "nguyen van linh"
    assert standardize_street(None) is None


def test_standardize_district_folds_numeric_district_variants():
    assert standardize_district("Quận 7") == "7"
    assert standardize_district("Quận 7, TPHCM") == "7"
    assert standardize_district("quận 7, TP.HCM") == "7"
    assert standardize_district("Q7") == "7"
    assert standardize_district("Q.7") == "7"


def test_standardize_district_folds_named_district_variants():
    assert standardize_district("Quận Bình Thạnh") == "binh thanh"
    assert standardize_district("Quận Bình Thạnh, TPHCM") == "binh thanh"


def test_standardize_district_strips_old_name_marker():
    assert standardize_district("Quận 12 cũ") == "12"
    assert standardize_district("Quận Tân Bình cũ") == "tan binh"


def test_standardize_district_handles_dash_separated_alt_naming():
    assert standardize_district("TP. Thủ Đức - Quận 9, TP.HCM") == "9"
    assert standardize_district("Quận 9 (TP. Thủ Đức)") == "9"


def test_standardize_district_falls_back_to_first_segment_when_no_prefix():
    # A real pattern in the collected data: some listings give a bare
    # district name with no "Quan"/"Huyen" prefix at all.
    assert standardize_district("Tân Phú") == standardize_district("Quận Tân Phú") == "tan phu"


def test_standardize_district_none_and_empty():
    assert standardize_district(None) is None
    assert standardize_district("") is None


def test_standardize_text_blob_joins_and_normalizes():
    blob = standardize_text_blob("Bán Đất", "Vị trí đẹp")
    assert blob == "ban dat vi tri dep"
    assert standardize_text_blob(None, None) == ""


def _make_record(listing_id, source="mogi_vn", property_type="land", ward="Phuong 12",
                  street="Nguyen Van Linh", district="Quan 7", area_m2=100.0,
                  total_price=5_000_000_000.0,
                  price_per_m2=50_000_000.0, text="dat nen gia tot vi tri dep"):
    return ListingRecord(
        listing_id=listing_id,
        source=source,
        property_type=property_type,
        area_m2=area_m2,
        total_price_vnd=total_price,
        price_per_m2_vnd=price_per_m2,
        ward_raw=ward,
        street_raw=street,
        district_raw=district,
        text=text,
    )


def test_score_pair_identical_listings_scores_high_confidence():
    result = score_pair(
        "a", "b",
        ward_a="12", ward_b="12",
        street_a="nguyen van linh", street_b="nguyen van linh",
        area_a=100.0, area_b=100.0,
        price_a=50_000_000.0, price_b=50_000_000.0,
        text_a="dat nen gia tot", text_b="dat nen gia tot",
    )
    assert result.confidence == "high"
    assert result.score > 0.9


def test_score_pair_unrelated_listings_scores_low_confidence():
    result = score_pair(
        "a", "b",
        ward_a="1", ward_b="15",
        street_a="le loi", street_b="tran hung dao",
        area_a=50.0, area_b=500.0,
        price_a=20_000_000.0, price_b=90_000_000.0,
        text_a="ban dat quan 1", text_b="ban can ho quan 9",
    )
    assert result.confidence == "low"


def test_score_pair_missing_fields_never_crashes_and_scores_low():
    result = score_pair(
        "a", "b",
        ward_a=None, ward_b=None,
        street_a=None, street_b=None,
        area_a=None, area_b=None,
        price_a=None, price_b=None,
        text_a="", text_b="",
    )
    assert result.score == 0.0
    assert result.confidence == "low"
