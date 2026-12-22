"""Turn a raw listing into structured fields.

extract_listing() uses the language model and falls back to the rule-based
parser. Price and area always come from src/normalization.py, whichever
extractor ran. The section of the website decides between sale and rent when
the text mentions both.
"""

from __future__ import annotations

import logging
from typing import Optional

from src.extraction.deterministic import PHRASE_NUMBER_WINDOW, classify_area_basis, extract_deterministic
from src.extraction.llm import LLMExtractionError, OllamaConfig, extract_llm
from src.normalization import parse_area_m2, parse_price_text
from src.schemas import ExtractedListing, RawListing, TransactionType

logger = logging.getLogger(__name__)

# Different sites name their sale/rent categories differently -- mogi.vn
# uses "mua-*"/"thue-*" (buyer's-action naming), muaban.net uses
# "ban-*"/"cho-thue-*" (seller's-action naming). Both mean the same thing
# from a listings perspective; a collector just needs to record whichever
# slug the site actually uses in RawListing.source_category, and this
# checks against every known convention rather than one site's spelling.
_SALE_CATEGORY_PREFIXES = ("mua-", "ban-")
_RENT_CATEGORY_PREFIXES = ("thue-", "cho-thue-")


def apply_source_category_override(
    raw: RawListing, extracted: ExtractedListing
) -> ExtractedListing:
    category = raw.source_category
    if category is None:
        return extracted

    if category.startswith(_SALE_CATEGORY_PREFIXES):
        override = TransactionType.SALE
    elif category.startswith(_RENT_CATEGORY_PREFIXES):
        override = TransactionType.RENT
    else:
        return extracted

    if extracted.transaction_type == override:
        return extracted
    return extracted.model_copy(
        update={
            "transaction_type": override,
            "transaction_type_overridden_by_category": True,
        }
    )


def apply_deterministic_price_area(
    raw: RawListing, extracted: ExtractedListing
) -> ExtractedListing:
    """Unconditionally overwrite price/area with values derived from raw
    text -- see module docstring for why this is not merely a fallback.
    """
    parsed_price = parse_price_text(raw.price_text_raw)
    total_price_vnd = None if parsed_price.is_per_sqm else parsed_price.amount_vnd
    price_per_m2_quoted_vnd = parsed_price.amount_vnd if parsed_price.is_per_sqm else None
    area_m2 = parse_area_m2(raw.area_text_raw)

    update = {}
    if extracted.total_price_vnd != total_price_vnd:
        update["total_price_vnd"] = total_price_vnd
    if extracted.price_per_m2_quoted_vnd != price_per_m2_quoted_vnd:
        update["price_per_m2_quoted_vnd"] = price_per_m2_quoted_vnd
    if extracted.area_m2 != area_m2:
        update["area_m2"] = area_m2

    if not update:
        return extracted
    return extracted.model_copy(update=update)


def apply_deterministic_area_basis(
    raw: RawListing, extracted: ExtractedListing
) -> ExtractedListing:
    """Unconditionally set area_basis from a phrase match in the
    raw text, regardless of extractor -- the same override pattern as
    apply_deterministic_price_area above, and for the same reason: this
    is literal phrase-matching, not semantic judgment, so a regex-grade
    classifier is both sufficient and more auditable than trusting an
    LLM to self-report where its own area figure came from. Never
    overwrites an evidence entry the extractor already produced for a
    field OTHER than area_basis.

    Passes extracted.area_m2 (already set by apply_deterministic_price_area,
    which must run before this) as classify_area_basis()'s target_area_m2 --
    a basis phrase is only accepted when it actually qualifies THIS
    number, not merely present somewhere else in the listing's text. See
    classify_area_basis()'s docstring for the real bug this closes.

    title/description/area_text_raw are joined with padding wider than
    PHRASE_NUMBER_WINDOW rather than a single space -- otherwise a
    phrase near the end of a SHORT description could have area_text_raw's
    own number fall inside its number-search window (e.g. a description
    ending "...tong dien tich san 180m2." immediately followed by a
    distinct area_text_raw="100m2" would let classify_area_basis() see
    100 as if it were near "dien tich san", a false match this padding
    prevents without narrowing the window itself).
    """
    field_gap = " " * (PHRASE_NUMBER_WINDOW + 1)
    classification_text = field_gap.join(
        filter(None, [raw.title_raw, raw.description_raw, raw.area_text_raw])
    )
    basis, phrase = classify_area_basis(classification_text, target_area_m2=extracted.area_m2)
    if basis is None:
        if extracted.area_basis is None:
            return extracted
        return extracted.model_copy(update={"area_basis": None})

    update: dict = {"area_basis": basis}
    if phrase:
        evidence = dict(extracted.evidence or {})
        evidence["area_basis"] = phrase
        update["evidence"] = evidence
    return extracted.model_copy(update=update)


def extract_listing(
    raw: RawListing,
    use_llm: bool = True,
    ollama_config: Optional[OllamaConfig] = None,
) -> ExtractedListing:
    """Extract structured fields from a RawListing.

    Tries the LLM extractor first (unless use_llm=False). On any failure
    -- Ollama unreachable, malformed output, output that fails schema
    validation -- falls back to the deterministic regex extractor so the
    pipeline always produces a result. This is required, not optional:
    the project must run with or without a local model available.
    """
    if use_llm:
        try:
            extracted = extract_llm(raw, ollama_config)
        except LLMExtractionError as exc:
            logger.warning(
                "LLM extraction failed for %s (%s); falling back to deterministic parser",
                raw.listing_id,
                exc,
            )
            extracted = extract_deterministic(raw)
    else:
        extracted = extract_deterministic(raw)

    extracted = apply_source_category_override(raw, extracted)
    extracted = apply_deterministic_price_area(raw, extracted)
    extracted = apply_deterministic_area_basis(raw, extracted)
    return extracted
