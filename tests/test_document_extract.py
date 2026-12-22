"""Tests for src/documents/extract.py. No network/Ollama dependency --
call_ollama is mocked, same pattern as tests/test_extraction_llm.py.
"""

import json
from unittest.mock import patch

import pytest

from src.documents.extract import DocumentExtractionError, extract_document_fields


def test_extract_document_fields_computes_price_and_area_deterministically():
    model_json = json.dumps(
        {
            "document_title": "BAO CAO GIOI THIEU DU AN",
            "project_name": "Sunrise Riverside Residence",
            "developer_name": "Cong ty Minh Long",
            "property_types_mentioned": ["apartment", "house"],
            "location_mentioned": "Duong Nguyen Van Linh, Quan 7, TP.HCM",
            "price_text_mentioned": "3.5 ty",
            "area_text_mentioned": "68 m2",
            "legal_status_mentioned": "So hong rieng",
        }
    )
    with patch("src.documents.extract.call_ollama", return_value=model_json):
        fields = extract_document_fields("some raw document text")

    # The LLM's own verbatim text spans pass through unchanged...
    assert fields["project_name"] == "Sunrise Riverside Residence"
    assert fields["price_text_mentioned"] == "3.5 ty"
    # ...but the numeric values are computed deterministically, never
    # trusted from the model (there is no such key in model_json at all).
    assert fields["total_price_vnd_computed"] == 3_500_000_000
    assert fields["price_per_m2_quoted_vnd_computed"] is None
    assert fields["area_m2_computed"] == 68.0


def test_extract_document_fields_handles_per_sqm_price():
    model_json = json.dumps({"price_text_mentioned": "120 trieu/m2", "area_text_mentioned": None})
    with patch("src.documents.extract.call_ollama", return_value=model_json):
        fields = extract_document_fields("text")

    assert fields["total_price_vnd_computed"] is None
    assert fields["price_per_m2_quoted_vnd_computed"] == 120_000_000


def test_extract_document_fields_drops_unrequested_keys():
    # A model that outputs a price/area number anyway (against
    # instructions) must never have it pass through -- same defense as
    # src/extraction/llm.py's _ALLOWED_FIELDS filter for listings.
    model_json = json.dumps(
        {
            "project_name": "X",
            "total_price_vnd": 999_999_999,  # not in the schema, must be dropped
            "some_other_field": "ignored",
        }
    )
    with patch("src.documents.extract.call_ollama", return_value=model_json):
        fields = extract_document_fields("text")

    assert "total_price_vnd" not in fields
    assert "some_other_field" not in fields
    assert fields["project_name"] == "X"


def test_extract_document_fields_raises_on_invalid_json():
    with patch("src.documents.extract.call_ollama", return_value="not json"):
        with pytest.raises(DocumentExtractionError):
            extract_document_fields("text")


def test_extract_document_fields_raises_on_non_object_json():
    with patch("src.documents.extract.call_ollama", return_value="[1, 2, 3]"):
        with pytest.raises(DocumentExtractionError):
            extract_document_fields("text")


def test_extract_document_fields_truncates_very_long_text():
    long_text = "a" * 50_000
    seen_prompt = {}

    def fake_call(system_prompt, user_prompt, config):
        seen_prompt["text"] = user_prompt
        return json.dumps({})

    with patch("src.documents.extract.call_ollama", side_effect=fake_call):
        extract_document_fields(long_text)

    assert len(seen_prompt["text"]) <= 8000
