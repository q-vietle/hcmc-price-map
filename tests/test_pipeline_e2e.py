"""End-to-end tests for the raw -> LLM extraction -> extracted ->
validation -> validated pipeline, covering the 5 required scenarios.
call_ollama is mocked (same pattern as tests/test_extraction_llm.py) so
these stay fast, reproducible, and don't need a live Ollama instance --
consistent with every other test in this project. Scenario D (duplicate
source / idempotent ingestion) is instead verified live against the
real Postgres instance since it's inherently a database-state
test, the same category of test as src/db/migrate.py, which this
project already doesn't unit-test in isolation.
"""

import json
from datetime import datetime
from unittest.mock import patch

from src.extraction import extract_listing
from src.schemas import ValidationStatus
from src.validation.validate import validate_listing
from src.schemas import RawListing


def _raw(**overrides) -> RawListing:
    defaults = dict(
        listing_id="e2e_test",
        source="test",
        source_url="https://test.local/1",
        retrieved_at=datetime(2026, 1, 1),
        source_category="ban-can-ho-chung-cu",
        title_raw="",
        description_raw="",
        price_text_raw=None,
        area_text_raw=None,
    )
    defaults.update(overrides)
    return RawListing(**defaults)


def _mock_llm_json(**fields) -> str:
    base = {
        "property_type": None, "transaction_type": None, "street": None, "ward": None,
        "district_raw": None, "frontage_m": None, "road_width_m": None, "legal_status": None,
        "address_raw": None, "project_name": None, "bedrooms": None, "bathrooms": None,
        "floor": None, "orientation": None, "view": None, "listing_date": None,
        "developer": None, "handover_date": None, "evidence": {},
    }
    base.update(fields)
    return json.dumps(base)


# --- A. clean listing ---

def test_scenario_a_clean_listing():
    raw = _raw(
        title_raw="Can ho The Prive, 2PN, 75m2, gia 5.2 ty.",
        description_raw="Can ho The Prive, 2PN, 75m2, gia 5.2 ty.",
        price_text_raw="5.2 ty",
        area_text_raw="75m2",
    )
    mock_json = _mock_llm_json(
        property_type="apartment",
        transaction_type="sale",
        project_name="The Prive",
        bedrooms=2,
        evidence={"project_name": "The Prive", "bedrooms": "2PN"},
    )
    with patch("src.extraction.llm.call_ollama", return_value=mock_json):
        extracted = extract_listing(raw)
        validated = validate_listing(raw, extracted)

    assert validated.total_price_vnd == 5_200_000_000
    assert validated.area_m2 == 75.0
    assert round(validated.price_per_m2_vnd) == 69_333_333
    assert validated.project_name_raw == "The Prive"
    assert validated.bedrooms == 2
    assert validated.validation_status == ValidationStatus.VALID


# --- B. missing price ---

def test_scenario_b_missing_price_is_never_guessed():
    raw = _raw(
        title_raw="Can ho The Prive 2PN 75m2. Lien he de biet gia.",
        description_raw="Can ho The Prive 2PN 75m2. Lien he de biet gia.",
        price_text_raw="Lien he",  # "contact us" -- no unit-anchored number at all
        area_text_raw="75m2",
    )
    mock_json = _mock_llm_json(property_type="apartment", project_name="The Prive", bedrooms=2)
    with patch("src.extraction.llm.call_ollama", return_value=mock_json):
        extracted = extract_listing(raw)
        validated = validate_listing(raw, extracted)

    assert validated.total_price_vnd is None
    assert "missing_price" in validated.validation_flags
    assert validated.validation_status == ValidationStatus.NEEDS_REVIEW


# --- C. malformed values ---

def test_scenario_c_malformed_area_never_silently_enters_validated_table():
    raw = _raw(
        title_raw="Can ho 2PN, dien tich abc m2.",
        description_raw="Can ho 2PN, dien tich abc m2.",
        price_text_raw=None,
        area_text_raw="abc m2",  # not a number -- must not become a bogus value
    )
    mock_json = _mock_llm_json(property_type="apartment", bedrooms=2)
    with patch("src.extraction.llm.call_ollama", return_value=mock_json):
        extracted = extract_listing(raw)
        validated = validate_listing(raw, extracted)

    assert validated.area_m2 is None  # never a bad number like 0 or a parse artifact
    assert "missing_area" in validated.validation_flags
    assert validated.validation_status == ValidationStatus.NEEDS_REVIEW


# --- E. evidence preservation ---

def test_scenario_e_evidence_preserved_for_extracted_fields():
    raw = _raw(
        title_raw="Can ho The Prive, 2PN, 75m2, gia 5.2 ty.",
        description_raw="Can ho The Prive, 2PN, 75m2, gia 5.2 ty.",
        price_text_raw="5.2 ty",
        area_text_raw="75m2",
    )
    mock_json = _mock_llm_json(
        project_name="The Prive",
        bedrooms=2,
        evidence={
            "project_name": "Can ho The Prive",
            "bedrooms": "2PN",
        },
    )
    with patch("src.extraction.llm.call_ollama", return_value=mock_json):
        extracted = extract_listing(raw)

    assert extracted.evidence is not None
    assert extracted.evidence["project_name"] == "Can ho The Prive"
    assert extracted.evidence["bedrooms"] == "2PN"


def test_scenario_e_evidence_is_optional_not_required():
    # A model that omits evidence entirely must not crash extraction --
    # evidence is best-effort, not a hard requirement of the schema.
    raw = _raw(title_raw="Ban dat", description_raw="Dep", price_text_raw="5 ty", area_text_raw="100m2")
    mock_json = _mock_llm_json(property_type="land")
    with patch("src.extraction.llm.call_ollama", return_value=mock_json):
        extracted = extract_listing(raw)
    assert extracted.property_type is not None
