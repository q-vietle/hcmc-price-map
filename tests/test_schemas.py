from datetime import datetime

import pytest
from pydantic import ValidationError

from src.schemas import (
    ExtractedListing,
    ExtractionSource,
    PropertyAggregate,
    PropertyType,
    RawListing,
    TransactionType,
    ValidatedListing,
)


def test_raw_listing_requires_core_fields():
    raw = RawListing(
        listing_id="L001",
        source="synthetic",
        source_url="https://synthetic.local/land/L001",
        retrieved_at=datetime(2025, 1, 10, 9, 0, 0),
        title_raw="Ban dat mat tien",
    )
    assert raw.description_raw == ""
    assert raw.price_text_raw is None


def test_raw_listing_missing_required_field_raises():
    with pytest.raises(ValidationError):
        RawListing(source="synthetic", source_url="https://synthetic.local/land/L001")


def test_extracted_listing_allows_all_nulls_except_id_and_source():
    extracted = ExtractedListing(listing_id="L001", extraction_source=ExtractionSource.DETERMINISTIC)
    assert extracted.total_price_vnd is None
    assert extracted.area_m2 is None
    assert extracted.property_type is None


def test_validated_listing_tracks_flags():
    validated = ValidatedListing(
        listing_id="L001",
        source_url="https://synthetic.local/land/L001",
        retrieved_at=datetime(2025, 1, 10, 9, 0, 0),
        extraction_source=ExtractionSource.DETERMINISTIC,
        total_price_vnd=None,
        area_m2=100.0,
        price_per_m2_vnd=None,
        is_valid=False,
        validation_flags=["missing_price"],
    )
    assert validated.is_valid is False
    assert "missing_price" in validated.validation_flags


def test_property_aggregate_defaults():
    agg = PropertyAggregate(property_id="P001", n_sources=2)
    assert agg.listing_ids == []
    assert agg.price_median is None


def test_extracted_listing_accepts_string_value_for_enum_fields():
    # a plain string matching an enum value should coerce cleanly, since
    # extractors build these from plain str literals
    extracted = ExtractedListing(
        listing_id="L001",
        extraction_source=ExtractionSource.DETERMINISTIC,
        property_type="house",
        transaction_type="sale",
    )
    assert extracted.property_type == PropertyType.HOUSE
    assert extracted.transaction_type == TransactionType.SALE


def test_extracted_listing_rejects_unknown_property_type_value():
    with pytest.raises(ValidationError):
        ExtractedListing(
            listing_id="L001",
            extraction_source=ExtractionSource.DETERMINISTIC,
            property_type="villa",  # not a valid PropertyType
        )


def test_extracted_listing_rejects_unknown_transaction_type_value():
    with pytest.raises(ValidationError):
        ExtractedListing(
            listing_id="L001",
            extraction_source=ExtractionSource.DETERMINISTIC,
            transaction_type="lease",  # not a valid TransactionType
        )
