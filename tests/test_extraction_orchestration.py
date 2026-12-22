"""Tests for src.extraction.extract_listing: the LLM-first, deterministic-
fallback orchestration. The pipeline must produce a result whether or not
an LLM is reachable -- these tests verify the fallback without needing a
live Ollama instance.
"""

from datetime import datetime
from unittest.mock import patch

from src.extraction import extract_listing
from src.extraction.llm import LLMExtractionError
from src.schemas import AreaBasis, ExtractedListing, ExtractionSource, RawListing, TransactionType
from src.validation.validate import validate_listing


def _raw(**overrides) -> RawListing:
    defaults = dict(
        listing_id="L001",
        source="synthetic",
        source_url="https://synthetic.local/land/L001",
        retrieved_at=datetime(2025, 1, 10, 9, 0, 0),
        title_raw="Ban dat mat tien",
        description_raw="",
        price_text_raw="5 ty",
        area_text_raw="100m2",
        location_text_raw=None,
    )
    defaults.update(overrides)
    return RawListing(**defaults)


def test_uses_llm_result_when_available():
    # total_price_vnd/area_m2 here happen to equal what raw.price_text_raw
    # /area_text_raw would derive anyway (see the dedicated override tests
    # below for a case where the LLM's own value would differ) -- this
    # test is about property_type/qualitative fields coming from the LLM
    # path, not about price/area specifically.
    llm_result = ExtractedListing(
        listing_id="L001",
        extraction_source=ExtractionSource.LLM,
        property_type="land",
        total_price_vnd=5_000_000_000,
        area_m2=100.0,
    )
    with patch("src.extraction.extract_llm", return_value=llm_result) as mock_llm, patch(
        "src.extraction.extract_deterministic"
    ) as mock_det:
        result = extract_listing(_raw(), use_llm=True)

    assert mock_llm.called
    assert not mock_det.called
    assert result.extraction_source == ExtractionSource.LLM
    assert result.property_type == "land"
    assert result.total_price_vnd == 5_000_000_000


def test_falls_back_to_deterministic_when_llm_unavailable():
    with patch("src.extraction.extract_llm", side_effect=LLMExtractionError("no ollama")):
        result = extract_listing(_raw(), use_llm=True)

    assert result.extraction_source == ExtractionSource.DETERMINISTIC
    assert result.total_price_vnd == 5_000_000_000  # deterministic parser still works
    assert result.area_m2 == 100.0


def test_skips_llm_entirely_when_use_llm_false():
    with patch("src.extraction.extract_llm") as mock_llm:
        result = extract_listing(_raw(), use_llm=False)

    assert not mock_llm.called
    assert result.extraction_source == ExtractionSource.DETERMINISTIC


def test_pipeline_never_raises_when_llm_unreachable():
    # The whole point of the fallback: a listing must still get processed
    # even with no model running anywhere.
    with patch("src.extraction.extract_llm", side_effect=LLMExtractionError("connection refused")):
        result = extract_listing(_raw(price_text_raw="Thoa thuan", area_text_raw=None))

    assert result.extraction_source == ExtractionSource.DETERMINISTIC
    assert result.total_price_vnd is None
    assert result.area_m2 is None


def test_source_category_overrides_text_misclassified_as_rent():
    # The exact real-world pattern this override exists for: a for-sale
    # listing mentioning rental income potential, which text-only
    # classification misreads as an actual rental listing.
    raw = _raw(
        source_category="mua-can-ho-chung-cu",
        title_raw="Ban can ho dep",
        description_raw="Thiet ke hien dai, phu hop o hoac dau tu cho thue.",
    )
    result = extract_listing(raw, use_llm=False)

    assert result.transaction_type == TransactionType.SALE
    # the override actually changed something here -- must stay auditable
    assert result.transaction_type_overridden_by_category is True


def test_source_category_overrides_llm_output_too():
    llm_result = ExtractedListing(
        listing_id="L001",
        extraction_source=ExtractionSource.LLM,
        transaction_type=TransactionType.RENT,  # model got it wrong
    )
    with patch("src.extraction.extract_llm", return_value=llm_result):
        result = extract_listing(_raw(source_category="mua-dat"), use_llm=True)

    assert result.transaction_type == TransactionType.SALE
    assert result.transaction_type_overridden_by_category is True


def test_source_category_rent_prefix_overrides_to_rent():
    raw = _raw(source_category="thue-can-ho", title_raw="Cho thue can ho")
    result = extract_listing(raw, use_llm=False)
    assert result.transaction_type == TransactionType.RENT


def test_no_source_category_leaves_text_classification_untouched():
    # Day 1 synthetic samples have no source_category -- behavior must be
    # unchanged from before this override existed.
    raw = _raw(source_category=None, title_raw="Cho thue can ho gia re")
    result = extract_listing(raw, use_llm=False)
    assert result.transaction_type == TransactionType.RENT
    assert result.transaction_type_overridden_by_category is False


def test_override_flag_stays_false_when_text_already_agrees():
    # No tie-break happened here -- text and source_category already
    # agree, so nothing was overridden and the flag must not fire.
    raw = _raw(source_category="mua-dat", title_raw="Can ban gap dat mat tien")
    result = extract_listing(raw, use_llm=False)

    assert result.transaction_type == TransactionType.SALE
    assert result.transaction_type_overridden_by_category is False


def test_real_dual_offer_listing_stays_auditable():
    # Real data, not hypothetical: a listing that
    # explicitly offers BOTH sale and rent in its own text. The text
    # classifier correctly refuses to guess (null); source_category
    # resolves it to sale, and that resolution must be visible, not
    # silently indistinguishable from an unambiguous sale listing.
    raw = _raw(
        source_category="mua-can-ho-chung-cu",
        title_raw="Can ban hoac cho thue can ho Sailing Tower Q.1",
        description_raw="Chinh chu cho thue hoac ban can ho cao cap. Gia ban: 20 ty. Gia thue: 2000 USD/thang.",
    )
    result = extract_listing(raw, use_llm=False)

    assert result.transaction_type == TransactionType.SALE
    assert result.transaction_type_overridden_by_category is True

    validated = validate_listing(raw, result)
    assert "transaction_type_resolved_by_source_category" in validated.validation_flags
    assert validated.is_valid is True  # flagged for audit, not treated as a defect


def test_unrecognized_source_category_is_ignored():
    raw = _raw(source_category="some-other-category", title_raw="Cho thue can ho")
    result = extract_listing(raw, use_llm=False)
    assert result.transaction_type == TransactionType.RENT  # falls through to text


# --- price/area override: always derived from raw text, never trusted
# from either extractor -- see src/extraction/__init__.py's module
# docstring for the three separate real hallucinations that led here.


def test_price_area_override_replaces_wrong_llm_output():
    # The exact real-world failure this override exists for: the model
    # hallucinated 600B for "60 ty" (treating "ty" as ten billion). The
    # override must replace it with the value raw text actually implies,
    # regardless of what either extractor produced.
    llm_result = ExtractedListing(
        listing_id="L001",
        extraction_source=ExtractionSource.LLM,
        total_price_vnd=600_000_000_000,  # the model's wrong answer
        area_m2=999.0,  # also wrong, to prove area is overridden too
    )
    with patch("src.extraction.extract_llm", return_value=llm_result):
        result = extract_listing(_raw(price_text_raw="60 ty", area_text_raw="100m2"), use_llm=True)

    assert result.total_price_vnd == 60_000_000_000
    assert result.area_m2 == 100.0


def test_price_area_override_fills_in_when_llm_provides_none():
    # This is the normal case now: extract_llm() no longer even attempts
    # these fields (see src/extraction/llm.py), so they arrive as None
    # and the override is what actually populates them.
    llm_result = ExtractedListing(listing_id="L001", extraction_source=ExtractionSource.LLM)
    with patch("src.extraction.extract_llm", return_value=llm_result):
        result = extract_listing(_raw(price_text_raw="5 ty", area_text_raw="100m2"), use_llm=True)

    assert result.total_price_vnd == 5_000_000_000
    assert result.area_m2 == 100.0


def test_price_area_override_handles_per_m2_quote():
    llm_result = ExtractedListing(listing_id="L001", extraction_source=ExtractionSource.LLM)
    with patch("src.extraction.extract_llm", return_value=llm_result):
        result = extract_listing(
            _raw(price_text_raw="120 trieu/m2", area_text_raw="80m2"), use_llm=True
        )

    assert result.price_per_m2_quoted_vnd == 120_000_000
    assert result.total_price_vnd is None  # not a total price -- see validate.py for derivation


def test_price_area_override_null_when_raw_text_unparseable():
    llm_result = ExtractedListing(
        listing_id="L001", extraction_source=ExtractionSource.LLM, total_price_vnd=999
    )
    with patch("src.extraction.extract_llm", return_value=llm_result):
        result = extract_listing(_raw(price_text_raw="Thoa thuan", area_text_raw=None), use_llm=True)

    assert result.total_price_vnd is None
    assert result.area_m2 is None


def test_price_area_override_applies_on_deterministic_path_too():
    # Idempotent: extract_deterministic() already derives these fields
    # itself, so the override should reproduce the same values, not
    # change them.
    result = extract_listing(_raw(price_text_raw="5 ty", area_text_raw="100m2"), use_llm=False)
    assert result.total_price_vnd == 5_000_000_000
    assert result.area_m2 == 100.0


# --- area_basis override ---

def test_area_basis_override_detects_usable_area_phrase():
    raw = _raw(
        title_raw="Ban can ho gia re",
        description_raw="Dien tich su dung 75m2, so hong rieng.",
        area_text_raw="75m2",
    )
    result = extract_listing(raw, use_llm=False)
    assert result.area_basis == AreaBasis.USABLE
    assert result.evidence is not None
    assert result.evidence["area_basis"] == "dien tich su dung"


def test_area_basis_override_detects_parcel_area_phrase():
    raw = _raw(description_raw="Dien tich dat 100m2, tho cu 100%.")
    result = extract_listing(raw, use_llm=False)
    assert result.area_basis == AreaBasis.PARCEL


def test_area_basis_override_null_when_text_states_no_area_type():
    raw = _raw(description_raw="Nha dep, gia tot, lien he ngay.")
    result = extract_listing(raw, use_llm=False)
    assert result.area_basis is None


def test_area_basis_override_resolves_to_the_phrase_bound_to_the_captured_number():
    # The text quotes BOTH a land area and a floor area, but only ONE
    # (100, matching the explicit area_text_raw="100m2") is what this
    # system actually captured as area_m2 -- the OTHER number (180) is
    # never stored anywhere, so its phrase must not create a false
    # conflict. The captured number is unambiguously bound to "dien tich
    # dat", so that basis is correct, not "unresolved". The two phrases
    # are kept far enough apart (unlike a terse listing) that neither
    # phrase's number-search window reaches the other's number, or the
    # appended area_text_raw suffix -- a real collision this fix's
    # window search must not manufacture on its own.
    raw = _raw(
        description_raw=(
            "Dien tich dat 100m2, so hong rieng, vi tri dep, gan truong hoc va cho, "
            "khu dan cu hien huu, duong truoc nha rong rai xe hoi ra vao thoai mai. "
            "Ngoai ra ben canh la mot can nha cap 4 co tong dien tich san 180m2 xay tam."
        ),
        area_text_raw="100m2",
    )
    result = extract_listing(raw, use_llm=False)
    assert result.area_basis == AreaBasis.PARCEL


def test_area_basis_override_null_when_captured_number_matches_no_phrase():
    # Both phrases are present, but NEITHER number they qualify (200,
    # 180) matches the captured area_m2 (100) -- a genuine case where no
    # basis can be bound to the number this system actually stored.
    raw = _raw(
        description_raw=(
            "Dien tich dat 200m2, so hong rieng, vi tri dep, gan truong hoc va cho, "
            "khu dan cu hien huu, duong truoc nha rong rai xe hoi ra vao thoai mai. "
            "Ngoai ra ben canh la mot can nha cap 4 co tong dien tich san 180m2 xay tam."
        ),
        area_text_raw="100m2",
    )
    result = extract_listing(raw, use_llm=False)
    assert result.area_basis is None


def test_area_basis_override_finds_target_number_past_a_dimension_expression():
    # Regression: "dien tich dat 40x43~1700m2" has 40/43 (side lengths)
    # BEFORE the actual total 1700 -- taking only the first number after
    # the phrase would wrongly reject a real match (found on real Đợt 2
    # data, mogi_22716877, while fixing the muaban_71177835 case below).
    raw = _raw(description_raw="Dien tich dat 40x43~1700m2, kho xuong.", area_text_raw="1700m2")
    result = extract_listing(raw, use_llm=False)
    assert result.area_basis == AreaBasis.PARCEL


def test_area_basis_override_null_when_phrase_present_but_no_nearby_number():
    # regression: the basis-indicating phrase describes a DIFFERENT
    # number (484) than the one this system captured as area_m2 (88, from
    # the area_text_raw widget) -- must not attach "usable" to 88 just
    # because "dien tich su dung" appears somewhere in the text.
    raw = _raw(
        title_raw="Ban khach san Ly Ly",
        description_raw="Tong dien tich su dung 484 met vuong, khach san 17 phong.",
        area_text_raw="88 m2",
    )
    result = extract_listing(raw, use_llm=False)
    assert result.area_basis is None
    assert result.area_m2 == 88.0  # the captured number itself is untouched by this fix


def test_area_basis_override_replaces_llm_guess_with_none_when_no_text_evidence():
    # The override is unconditional -- even if the LLM guessed a basis,
    # it's discarded unless the raw text itself actually states one.
    llm_result = ExtractedListing(
        listing_id="L001", extraction_source=ExtractionSource.LLM, area_basis=AreaBasis.USABLE
    )
    with patch("src.extraction.extract_llm", return_value=llm_result):
        result = extract_listing(_raw(description_raw="Nha dep gia tot."), use_llm=True)
    assert result.area_basis is None
