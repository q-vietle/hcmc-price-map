from datetime import datetime

from src.extraction.deterministic import extract_deterministic
from src.schemas import AreaBasis, ExtractedListing, ExtractionSource, PriceType, PropertyType, RawListing, TransactionType
from src.validation.validate import validate_listing


def _raw(**overrides) -> RawListing:
    defaults = dict(
        listing_id="L001",
        source="synthetic",
        source_url="https://synthetic.local/land/L001",
        retrieved_at=datetime(2025, 1, 10, 9, 0, 0),
        title_raw="Ban dat",
        description_raw="",
        price_text_raw=None,
        area_text_raw=None,
        location_text_raw=None,
    )
    defaults.update(overrides)
    return RawListing(**defaults)


def test_normal_listing_is_valid():
    raw = _raw(price_text_raw="5 tỷ", area_text_raw="100m2")
    extracted = extract_deterministic(raw)
    validated = validate_listing(raw, extracted)

    assert validated.is_valid is True
    assert validated.total_price_vnd == 5_000_000_000
    assert validated.area_m2 == 100.0
    assert validated.price_per_m2_vnd == 50_000_000
    assert validated.validation_flags == []
    # Every price this project collects is an asking price.
    assert validated.price_type == PriceType.ASKING
    # T04-R1: "Ban dat"/"100m2" states no area TYPE explicitly (no "dien
    # tich dat"/"dien tich su dung"/... phrase), and extract_deterministic()
    # alone (no override applied) never guesses one from property_type
    # anymore -- UNKNOWN, not a silently-assumed PARCEL.
    assert validated.area_basis == AreaBasis.UNKNOWN


def test_area_basis_is_unknown_without_evidence_regardless_of_property_type():
    # The old per-property_type default (land->PARCEL,
    # house->GROSS_FLOOR, apartment->USABLE) is removed -- absent a real
    # phrase match in the text, area_basis is UNKNOWN for every
    # property_type, never guessed.
    raw = _raw(price_text_raw="5 ty", area_text_raw="80m2")
    for property_type in (PropertyType.LAND, PropertyType.HOUSE, PropertyType.APARTMENT, PropertyType.OTHER, None):
        extracted = ExtractedListing(
            listing_id="L001", extraction_source=ExtractionSource.DETERMINISTIC,
            property_type=property_type, total_price_vnd=5_000_000_000, area_m2=80.0,
        )
        validated = validate_listing(raw, extracted)
        assert validated.area_basis == AreaBasis.UNKNOWN, f"property_type={property_type}"


def test_area_basis_resolves_from_extracted_evidence_not_property_type():
    # When ExtractedListing.area_basis was set (by
    # apply_deterministic_area_basis, from a real phrase match), that
    # wins outright -- even for a property_type/basis combination that
    # wouldn't match the old default (a house listing that explicitly
    # states its LAND area, not floor area).
    raw = _raw(price_text_raw="5 ty", area_text_raw="80m2")
    extracted = ExtractedListing(
        listing_id="L001", extraction_source=ExtractionSource.DETERMINISTIC,
        property_type=PropertyType.HOUSE, total_price_vnd=5_000_000_000, area_m2=80.0,
        area_basis=AreaBasis.PARCEL,
    )
    validated = validate_listing(raw, extracted)
    assert validated.area_basis == AreaBasis.PARCEL


def test_eligible_for_training_requires_price_area_type_and_real_cohort():
    raw = _raw(price_text_raw="5 ty", area_text_raw="100m2", source="mogi_vn")
    extracted = extract_deterministic(raw)
    validated = validate_listing(raw, extracted)
    assert validated.eligible_for_training is True


def test_eligible_for_training_false_for_demo_cohort_even_if_otherwise_valid():
    raw = _raw(price_text_raw="5 ty", area_text_raw="100m2", source="demo")
    extracted = extract_deterministic(raw)
    validated = validate_listing(raw, extracted)
    assert validated.is_valid is True  # structurally fine
    assert validated.eligible_for_training is False  # but not real data


def test_eligible_for_prediction_does_not_require_a_price():
    # The prediction interface must work for a subject with no
    # ask price at all -- eligible_for_prediction must not gate on price.
    raw = _raw(price_text_raw=None, area_text_raw="100m2", source="mogi_vn")
    extracted = ExtractedListing(
        listing_id=raw.listing_id, extraction_source=ExtractionSource.DETERMINISTIC,
        property_type=PropertyType.LAND, area_m2=100.0,
    )
    validated = validate_listing(raw, extracted)
    assert validated.total_price_vnd is None
    assert validated.eligible_for_prediction is True
    assert validated.eligible_for_training is False  # training DOES need a price


def test_eligible_for_prediction_false_without_area_or_type():
    raw = _raw(price_text_raw=None, area_text_raw=None, source="mogi_vn")
    extracted = ExtractedListing(listing_id=raw.listing_id, extraction_source=ExtractionSource.DETERMINISTIC)
    validated = validate_listing(raw, extracted)
    assert validated.eligible_for_prediction is False


def test_negative_price_needs_review_and_is_excluded_from_training():
    # A negative/zero price used to pass through as
    # is_valid=True and eligible_for_training=True unflagged.
    raw = _raw(source="mogi_vn")
    extracted = ExtractedListing(
        listing_id="L001", extraction_source=ExtractionSource.DETERMINISTIC,
        property_type=PropertyType.LAND, transaction_type=TransactionType.SALE,
        total_price_vnd=-1, area_m2=100.0,
    )
    validated = validate_listing(raw, extracted)
    assert "non_positive_price" in validated.validation_flags
    assert validated.is_valid is False
    assert validated.eligible_for_training is False


def test_non_finite_area_needs_review_not_silently_accepted():
    # NaN fails every ordering comparison in Python (NaN <= 0 is False),
    # so the old `area_m2 <= 0` check alone let a NaN area through as a
    # confident positive value.
    raw = _raw(source="mogi_vn")
    extracted = ExtractedListing(
        listing_id="L001", extraction_source=ExtractionSource.DETERMINISTIC,
        property_type=PropertyType.LAND, transaction_type=TransactionType.SALE,
        total_price_vnd=5_000_000_000, area_m2=float("nan"),
    )
    validated = validate_listing(raw, extracted)
    assert "non_finite_area" in validated.validation_flags
    assert "non_positive_area" not in validated.validation_flags
    assert validated.is_valid is False
    assert validated.eligible_for_training is False


def test_quoted_rate_mismatch_is_flagged_not_silently_stored():
    # 4 ty / 80 m2 implies 50 trieu/m2, but the listing quotes 60
    # trieu/m2 -- a 20% gap. Previously the quoted rate was stored as
    # price_per_m2_vnd with no flag at all.
    raw = _raw(source="mogi_vn")
    extracted = ExtractedListing(
        listing_id="L001", extraction_source=ExtractionSource.DETERMINISTIC,
        property_type=PropertyType.LAND, transaction_type=TransactionType.SALE,
        total_price_vnd=4_000_000_000, area_m2=80.0, price_per_m2_quoted_vnd=60_000_000,
    )
    validated = validate_listing(raw, extracted)
    assert "quoted_rate_mismatch" in validated.validation_flags
    assert validated.price_per_m2_vnd == 60_000_000  # quote kept as-written, not overwritten
    assert validated.is_valid is False
    assert validated.eligible_for_training is False


def test_quoted_rate_within_tolerance_is_not_flagged():
    # 4 ty / 80 m2 = exactly 50 trieu/m2 -- consistent, no flag.
    raw = _raw(source="mogi_vn")
    extracted = ExtractedListing(
        listing_id="L001", extraction_source=ExtractionSource.DETERMINISTIC,
        property_type=PropertyType.LAND, transaction_type=TransactionType.SALE,
        total_price_vnd=4_000_000_000, area_m2=80.0, price_per_m2_quoted_vnd=50_000_000,
    )
    validated = validate_listing(raw, extracted)
    assert "quoted_rate_mismatch" not in validated.validation_flags
    assert validated.is_valid is True


def test_transaction_type_unknown_needs_review_and_excluded_from_training():
    # A listing whose sale/rent status was never determined
    # used to still be counted eligible_for_training.
    raw = _raw(source="mogi_vn")
    extracted = ExtractedListing(
        listing_id="L001", extraction_source=ExtractionSource.DETERMINISTIC,
        property_type=PropertyType.LAND, total_price_vnd=5_000_000_000, area_m2=100.0,
        transaction_type=None,
    )
    validated = validate_listing(raw, extracted)
    assert "transaction_type_unknown" in validated.validation_flags
    assert validated.is_valid is False
    assert validated.eligible_for_training is False


def test_missing_area_is_flagged_but_not_dropped():
    raw = _raw(price_text_raw="2.1 tỷ", area_text_raw=None)
    extracted = extract_deterministic(raw)
    validated = validate_listing(raw, extracted)

    assert validated.is_valid is False
    assert "missing_area" in validated.validation_flags
    assert validated.price_per_m2_vnd is None
    # total price is still preserved even though the record is invalid
    assert validated.total_price_vnd == 2_100_000_000


def test_missing_price_is_flagged():
    raw = _raw(price_text_raw="Thỏa thuận", area_text_raw="70m2")
    extracted = extract_deterministic(raw)
    validated = validate_listing(raw, extracted)

    assert validated.is_valid is False
    assert "missing_price" in validated.validation_flags


def test_per_m2_price_is_converted_to_total_and_kept_as_rate():
    raw = _raw(price_text_raw="120 triệu/m2", area_text_raw="80m2")
    extracted = extract_deterministic(raw)
    validated = validate_listing(raw, extracted)

    assert extracted.price_per_m2_quoted_vnd == 120_000_000
    assert validated.total_price_vnd == 120_000_000 * 80
    assert validated.price_per_m2_vnd == 120_000_000
    assert "total_price_derived_from_per_m2_quote" in validated.validation_flags
    assert validated.is_valid is True


def test_malformed_record_yields_all_nulls_not_an_exception():
    raw = _raw(price_text_raw="???", area_text_raw="dang cap nhat")
    extracted = extract_deterministic(raw)
    validated = validate_listing(raw, extracted)

    assert validated.total_price_vnd is None
    assert validated.area_m2 is None
    assert validated.is_valid is False
    assert set(validated.validation_flags) == {"missing_price", "missing_area"}


def test_classifies_land_house_apartment_from_title():
    land = extract_deterministic(_raw(title_raw="Ban dat nen du an quan 9"))
    assert land.property_type == PropertyType.LAND

    house = extract_deterministic(_raw(title_raw="Ban nha pho mat tien quan 1"))
    assert house.property_type == PropertyType.HOUSE

    apartment = extract_deterministic(_raw(title_raw="Ban can ho chung cu D1 Mension"))
    assert apartment.property_type == PropertyType.APARTMENT


def test_property_type_is_null_when_genuinely_ambiguous():
    # no land/house/apartment phrase present at all
    extracted = extract_deterministic(_raw(title_raw="Co hoi dau tu hap dan", description_raw=""))
    assert extracted.property_type is None


def test_classifies_sale_vs_rent_from_title():
    sale = extract_deterministic(_raw(title_raw="Can ban gap nha mat tien"))
    assert sale.transaction_type == TransactionType.SALE

    rent = extract_deterministic(_raw(title_raw="Cho thue can ho gia re"))
    assert rent.transaction_type == TransactionType.RENT


def test_transaction_type_is_null_when_both_or_neither_mentioned():
    both = extract_deterministic(
        _raw(title_raw="Can ban hoac cho thue can ho Sailing Tower")
    )
    assert both.transaction_type is None

    neither = extract_deterministic(_raw(title_raw="Can ho view dep gia tot"))
    assert neither.transaction_type is None


def test_known_false_positive_sale_listing_mentioning_rental_potential():
    # Documented, known limitation (see deterministic.py's comment above
    # _RENT_PHRASES): a for-SALE listing that mentions the property could
    # be rented out gets misclassified as a rental, because there's no
    # counteracting sale phrase in this exact wording. This is real Day 1
    # sample data (L008), not a hypothetical -- pinned here so the
    # behavior is visible and intentional, not a silent regression.
    raw = _raw(
        title_raw="Dat hem oto quay dau, kinh doanh nho",
        description_raw="Hem 4m, cach mat tien duong lon 60m, phu hop o hoac cho thue.",
    )
    extracted = extract_deterministic(raw)
    assert extracted.transaction_type == TransactionType.RENT  # known false positive


def test_rent_listing_is_excluded_even_with_complete_price_and_area():
    raw = _raw(
        title_raw="Cho thue can ho gia re",
        price_text_raw="15 trieu",
        area_text_raw="70m2",
    )
    extracted = extract_deterministic(raw)
    validated = validate_listing(raw, extracted)

    # price/area are both present and would otherwise be valid...
    assert validated.total_price_vnd == 15_000_000
    assert validated.area_m2 == 70.0
    # ...but a rent listing is out of scope for the sale-price dataset
    assert validated.transaction_type == TransactionType.RENT
    assert "excluded_transaction_type_rent" in validated.validation_flags
    assert validated.is_valid is False


def test_sale_listing_with_complete_data_is_valid_and_not_excluded():
    raw = _raw(
        title_raw="Can ban gap nha pho mat tien",
        price_text_raw="20 ty",
        area_text_raw="100m2",
    )
    extracted = extract_deterministic(raw)
    validated = validate_listing(raw, extracted)

    assert validated.transaction_type == TransactionType.SALE
    assert "excluded_transaction_type_rent" not in validated.validation_flags
    assert validated.is_valid is True
