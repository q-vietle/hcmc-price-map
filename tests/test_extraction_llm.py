"""Tests for the LLM extractor. No network/Ollama dependency: the HTTP
call (call_ollama) is mocked so these stay fast and reproducible, per
the project's zero-cost / reproducible-tests requirement.
"""

from datetime import datetime
from unittest.mock import patch

import pytest

from src.extraction.llm import LLMExtractionError, OllamaConfig, extract_llm, is_ollama_reachable
from src.schemas import ExtractionSource, PropertyType, RawListing, TransactionType


def _raw(**overrides) -> RawListing:
    defaults = dict(
        listing_id="L001",
        source="synthetic",
        source_url="https://synthetic.local/land/L001",
        retrieved_at=datetime(2025, 1, 10, 9, 0, 0),
        title_raw="Ban dat mat tien duong Nguyen Van Linh",
        description_raw="So hong rieng, duong truoc nha 8m.",
        price_text_raw="5 ty",
        area_text_raw="100m2",
        location_text_raw="Duong Nguyen Van Linh, Phuong Tan Phong, Quan 7",
    )
    defaults.update(overrides)
    return RawListing(**defaults)


def _config() -> OllamaConfig:
    return OllamaConfig(host="http://fake-ollama:11434", model="fake-model", timeout_s=5.0)


def test_extract_llm_success():
    # total_price_vnd/price_per_m2_quoted_vnd/area_m2 are deliberately
    # NOT requested from the model anymore (see module docstring in
    # src/extraction/llm.py and src/extraction/__init__.py for why) --
    # extract_llm() in isolation never fills them, regardless of what
    # the model outputs. That derivation is extract_listing()'s job
    # (tests/test_extraction_orchestration.py).
    model_json = (
        '{"property_type": "land", "transaction_type": "sale", '
        '"street": "Nguyen Van Linh", "ward": "Tan Phong", '
        '"district_raw": "Quan 7", "frontage_m": null, "road_width_m": 8, '
        '"legal_status": "so hong rieng", "address_raw": "Duong Nguyen Van Linh, Phuong Tan Phong, Quan 7"}'
    )
    with patch("src.extraction.llm.call_ollama", return_value=model_json) as mock_call:
        result = extract_llm(_raw(), _config())

    assert mock_call.called
    assert result.extraction_source == ExtractionSource.LLM
    assert result.property_type == PropertyType.LAND
    assert result.transaction_type == TransactionType.SALE
    assert result.street == "Nguyen Van Linh"
    assert result.ward == "Tan Phong"
    assert result.road_width_m == 8


def test_extract_llm_classifies_house_and_apartment():
    house_json = '{"property_type": "house", "transaction_type": "sale"}'
    with patch("src.extraction.llm.call_ollama", return_value=house_json):
        result = extract_llm(_raw(), _config())
    assert result.property_type == PropertyType.HOUSE

    apartment_json = '{"property_type": "apartment", "transaction_type": "sale"}'
    with patch("src.extraction.llm.call_ollama", return_value=apartment_json):
        result = extract_llm(_raw(), _config())
    assert result.property_type == PropertyType.APARTMENT


def test_extract_llm_flags_rent_transaction_type():
    model_json = '{"property_type": "apartment", "transaction_type": "rent"}'
    with patch("src.extraction.llm.call_ollama", return_value=model_json):
        result = extract_llm(_raw(), _config())

    assert result.transaction_type == TransactionType.RENT


def test_extract_llm_leaves_ambiguous_classification_null():
    # e.g. a listing offering both sale and rent, or with no clear signal
    model_json = '{"property_type": "other", "transaction_type": null}'
    with patch("src.extraction.llm.call_ollama", return_value=model_json):
        result = extract_llm(_raw(), _config())

    assert result.property_type == PropertyType.OTHER
    assert result.transaction_type is None


def test_extract_llm_rejects_invalid_property_type_enum_value():
    # the model returning something outside the allowed set is a schema
    # violation, not a value we should silently accept
    model_json = '{"property_type": "villa", "transaction_type": "sale"}'
    with patch("src.extraction.llm.call_ollama", return_value=model_json):
        with pytest.raises(LLMExtractionError):
            extract_llm(_raw(), _config())


def test_extract_llm_ignores_price_and_area_even_if_model_produces_them():
    # Defense in depth: total_price_vnd/price_per_m2_quoted_vnd/area_m2
    # aren't in the requested schema, but if the model outputs them out
    # of habit anyway, they must still never reach ExtractedListing --
    # those fields are always derived deterministically instead (see
    # extract_listing() in src/extraction/__init__.py).
    model_json = (
        '{"property_type": "land", "total_price_vnd": 600000000000, '
        '"price_per_m2_quoted_vnd": 40192.31, "area_m2": 100, '
        '"price_reasoning": "60 ty = 600,000,000,000"}'
    )
    with patch("src.extraction.llm.call_ollama", return_value=model_json):
        result = extract_llm(_raw(), _config())

    assert result.total_price_vnd is None
    assert result.price_per_m2_quoted_vnd is None
    assert result.area_m2 is None
    assert not hasattr(result, "price_reasoning")


def test_extract_llm_malformed_json_raises_cleanly():
    with patch("src.extraction.llm.call_ollama", return_value="not valid json {{{"):
        with pytest.raises(LLMExtractionError):
            extract_llm(_raw(), _config())


def test_extract_llm_non_object_json_raises():
    with patch("src.extraction.llm.call_ollama", return_value="[1, 2, 3]"):
        with pytest.raises(LLMExtractionError):
            extract_llm(_raw(), _config())


def test_extract_llm_schema_violation_raises():
    # frontage_m as a non-numeric string should fail Pydantic validation.
    # (area_m2 can't be used for this anymore -- it's filtered out before
    # validation ever sees it, by design; see the test above.)
    model_json = '{"property_type": "land", "frontage_m": "very wide"}'
    with patch("src.extraction.llm.call_ollama", return_value=model_json):
        with pytest.raises(LLMExtractionError):
            extract_llm(_raw(), _config())


def test_extract_llm_ignores_unexpected_keys():
    model_json = '{"legal_status": "so hong rieng", "some_other_field": "ignored"}'
    with patch("src.extraction.llm.call_ollama", return_value=model_json):
        result = extract_llm(_raw(), _config())

    assert result.legal_status == "so hong rieng"
    assert not hasattr(result, "some_other_field")


def test_extract_llm_all_nulls_when_nothing_stated():
    model_json = "{}"
    with patch("src.extraction.llm.call_ollama", return_value=model_json):
        result = extract_llm(_raw(), _config())

    assert result.total_price_vnd is None
    assert result.area_m2 is None
    assert result.street is None


def testcall_ollama_connection_error_raises_llm_extraction_error():
    import urllib.error

    from src.extraction.llm import call_ollama

    # call_ollama uses a dedicated no-proxy opener (see llm.py) rather than
    # the module-level urlopen, so that's what needs mocking here.
    with patch(
        "src.extraction.llm._NO_PROXY_OPENER.open",
        side_effect=urllib.error.URLError("connection refused"),
    ):
        with pytest.raises(LLMExtractionError):
            call_ollama("system", "user", _config())


def test_is_ollama_reachable_true_on_200():
    class _FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    with patch("src.extraction.llm._NO_PROXY_OPENER.open", return_value=_FakeResponse()):
        assert is_ollama_reachable(_config()) is True


def test_is_ollama_reachable_false_when_unreachable():
    import urllib.error

    with patch(
        "src.extraction.llm._NO_PROXY_OPENER.open",
        side_effect=urllib.error.URLError("connection refused"),
    ):
        assert is_ollama_reachable(_config()) is False
