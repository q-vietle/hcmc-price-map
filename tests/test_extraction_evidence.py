from datetime import datetime

from src.extraction.evidence import verify_evidence_spans
from src.schemas import ExtractedListing, ExtractionSource, RawListing


def _raw(**overrides) -> RawListing:
    defaults = dict(
        listing_id="L1", source="test", source_url="https://test.local/1",
        retrieved_at=datetime(2026, 1, 1),
        title_raw="Can ho The Prive, 2PN, 75m2, gia 5.2 ty.",
        description_raw="So hong rieng, gan truong hoc.",
        price_text_raw="5.2 ty", area_text_raw="75m2", location_text_raw="Quan 7",
    )
    defaults.update(overrides)
    return RawListing(**defaults)


def test_verify_evidence_spans_true_for_genuine_quotes():
    raw = _raw()
    extracted = ExtractedListing(
        listing_id="L1", extraction_source=ExtractionSource.LLM,
        evidence={"project_name": "The Prive", "bedrooms": "2PN", "legal_status": "So hong rieng"},
    )
    result = verify_evidence_spans(extracted, raw)
    assert result == {"project_name": True, "bedrooms": True, "legal_status": True}


def test_verify_evidence_spans_false_for_hallucinated_quote():
    raw = _raw()
    extracted = ExtractedListing(
        listing_id="L1", extraction_source=ExtractionSource.LLM,
        evidence={"developer": "Vingroup Corporation"},  # not anywhere in the source text
    )
    result = verify_evidence_spans(extracted, raw)
    assert result == {"developer": False}


def test_verify_evidence_spans_tolerates_accent_and_case_differences():
    raw = _raw(description_raw="Sổ hồng riêng, gần trường học.")  # with real diacritics
    extracted = ExtractedListing(
        listing_id="L1", extraction_source=ExtractionSource.LLM,
        evidence={"legal_status": "SO HONG RIENG"},  # ASCII, different case
    )
    result = verify_evidence_spans(extracted, raw)
    assert result == {"legal_status": True}


def test_verify_evidence_spans_empty_when_no_evidence():
    raw = _raw()
    extracted = ExtractedListing(listing_id="L1", extraction_source=ExtractionSource.LLM, evidence=None)
    assert verify_evidence_spans(extracted, raw) == {}


def test_null_evidence_entry_is_dropped_not_a_validation_error():
    # A raw LLM response with {"street": null} used to raise
    # a Pydantic ValidationError on the whole ExtractedListing, silently
    # discarding every other correctly-extracted field too (see
    # docs/BASELINE_AUDIT.md's ~14.8% evidence-failure rate).
    extracted = ExtractedListing(
        listing_id="L1", extraction_source=ExtractionSource.LLM,
        evidence={"street": None, "bedrooms": "2PN"},
    )
    assert extracted.evidence == {"bedrooms": "2PN"}


def test_object_evidence_entry_is_dropped_not_stringified():
    # A nested object is not a quote and must not be coerced with
    # str(value) into a fake "quote" -- it's dropped, same as null.
    extracted = ExtractedListing(
        listing_id="L1", extraction_source=ExtractionSource.LLM,
        evidence={"legal_status": {"raw": "so hong"}, "bedrooms": "2PN"},
    )
    assert extracted.evidence == {"bedrooms": "2PN"}


def test_evidence_with_only_invalid_entries_becomes_none():
    extracted = ExtractedListing(
        listing_id="L1", extraction_source=ExtractionSource.LLM,
        evidence={"street": None, "ward": ""},
    )
    assert extracted.evidence is None


def test_evidence_wrapped_in_literal_double_quotes_is_unwrapped():
    # regression: qwen2.5:7b sometimes emits an
    # evidence value with an extra LITERAL pair of quote marks inside the
    # JSON string -- '"Chinh chu ban can ho"', not the plain text. Left
    # as-is, verify_evidence_spans() correctly reports False since the
    # source text never contains literal quote characters -- a true
    # negative on the wrapped value, but a false negative on the real one.
    extracted = ExtractedListing(
        listing_id="L1", extraction_source=ExtractionSource.LLM,
        evidence={"property_type": '"Chinh chu ban can ho An Khanh"'},
    )
    assert extracted.evidence == {"property_type": "Chinh chu ban can ho An Khanh"}


def test_evidence_wrapped_in_single_or_curly_quotes_is_unwrapped():
    extracted = ExtractedListing(
        listing_id="L1", extraction_source=ExtractionSource.LLM,
        evidence={"a": "'Ban dat gia re'", "b": "“Ban dat gia re”"},
    )
    assert extracted.evidence == {"a": "Ban dat gia re", "b": "Ban dat gia re"}


def test_evidence_with_genuine_internal_quote_is_not_over_stripped():
    # Only a MATCHING pair at both ends is unwrapped -- a quote appearing
    # once (e.g. quoting a nickname mid-phrase) is left alone rather than
    # risking truncation of real content.
    extracted = ExtractedListing(
        listing_id="L1", extraction_source=ExtractionSource.LLM,
        evidence={"project_name": 'Chung cu "Golden" Tower'},
    )
    assert extracted.evidence == {"project_name": 'Chung cu "Golden" Tower'}
