"""Rule-based extraction, used when the language model is not available.

Only clear phrases are matched, because Vietnamese words collide once accents
are removed ("dat" is both "land" and "achieve"). Anything else stays empty.
"""

from __future__ import annotations

import re
from typing import Optional

from src.normalization import parse_area_m2, parse_price_text, strip_accents
from src.schemas import (
    AreaBasis,
    ExtractedListing,
    ExtractionSource,
    PropertyType,
    RawListing,
    TransactionType,
)

_APARTMENT_PHRASES = ("can ho", "chung cu")
_LAND_PHRASES = (
    "dat nen",
    "dat tho cu",
    "dat nong nghiep",
    "ban dat",
    "lo dat",
    "mieng dat",
    "thua dat",
    "nen dat",
)
_HOUSE_PHRASES = ("nha pho", "biet thu", "ban nha", "can nha", "nha rieng")

# Known false-positive pattern, observed in practice (not hypothetical):
# a for-SALE listing mentioning "cho thue" as a usage suggestion --
# "suitable to live in or rent out" -- or noting the property is
# currently tenanted, gets misread as a rental listing by this bare
# phrase match, because there's no accompanying sale phrase nearby to
# offset it. Both a synthetic Day 1 sample (L008: "phu hop o hoac cho
# thue") and a real mogi.vn house listing ("...dang cho thue 10tr")
# exhibit exactly this. Fixing it would mean chasing one phrasing at a
# time with diminishing returns -- this is precisely the kind of
# context-dependent judgment the LLM extractor (src/extraction/llm.py)
# is meant to handle instead. Left as a documented, known limitation of
# the deterministic fallback rather than patched piecemeal.
_RENT_PHRASES = ("cho thue",)
_SALE_PHRASES = (
    "can ban",
    "chinh chu ban",
    "ban gap",
    "ban nha",
    "ban dat",
    "ban can ho",
    "sang nhuong",
)


def _classify_property_type(text: str) -> Optional[PropertyType]:
    normalized = strip_accents(text).lower()
    if any(phrase in normalized for phrase in _APARTMENT_PHRASES):
        return PropertyType.APARTMENT
    if any(phrase in normalized for phrase in _LAND_PHRASES):
        return PropertyType.LAND
    if any(phrase in normalized for phrase in _HOUSE_PHRASES):
        return PropertyType.HOUSE
    return None


# Phrase evidence for what an area_m2 figure measures. Kept to
# fairly specific, unambiguous multi-word phrases -- same discipline as
# _SALE_PHRASES/_RENT_PHRASES above -- rather than guessed from
# property_type (the behavior this replaces; see AreaBasis' docstring
# in src/schemas.py). "dien tich xay dung" (construction/footprint
# area) is a real, if less common, Vietnamese listing phrase distinct
# from "dien tich san" (floor area across levels); kept separate rather
# than folded into GROSS_FLOOR since conflating them would repeat
# exactly the kind of denominator error this task exists to prevent.
_USABLE_AREA_PHRASES = ("dien tich su dung", "dien tich thong thuy", "dtsd")
_PARCEL_AREA_PHRASES = ("dien tich dat", "dien tich lo dat", "dien tich khuon vien dat")
_GROSS_FLOOR_AREA_PHRASES = ("tong dien tich san", "dien tich san su dung", "dien tich san")
_FOOTPRINT_AREA_PHRASES = ("dien tich xay dung", "dien tich chiem dat")


_NUMBER_RE = re.compile(r"(\d+(?:[.,]\d+)?)")
# How far past a matched phrase to look for the number it's actually
# qualifying -- e.g. "Tong dien tich su dung 484 met vuong" has the
# number 13 characters after the phrase ends.
PHRASE_NUMBER_WINDOW = 40


def _numbers_agree(a: float, b: float, rel_tol: float = 0.02) -> bool:
    return abs(a - b) <= max(1.0, rel_tol * max(abs(a), abs(b)))


def _target_number_near_phrase(normalized_text: str, phrase: str, target: float) -> bool:
    """Whether `target` is among the numbers shortly after `phrase`.

    All numbers in the window count: in "40x43~1700m2" the area comes last.
    """
    idx = normalized_text.find(phrase)
    if idx == -1:
        return False
    window = normalized_text[idx + len(phrase): idx + len(phrase) + PHRASE_NUMBER_WINDOW]
    for match in _NUMBER_RE.finditer(window):
        try:
            candidate = float(match.group(1).replace(",", "."))
        except ValueError:
            continue
        if _numbers_agree(candidate, target):
            return True
    return False


def classify_area_basis(
    text: str, target_area_m2: Optional[float] = None
) -> tuple[Optional[AreaBasis], Optional[str]]:
    """Returns (basis, matched phrase) if the text states its area type
    unambiguously AND that statement is actually about target_area_m2
    (the number already captured as area_m2), else (None, None).

    Bug this guards against, found in real Đợt 2 pilot data: a listing
    whose captured area_m2 came from an 88 m2 summary widget, while its
    description separately stated "Tong dien tich su dung 484 met
    vuong" -- a phrase match on "dien tich su dung" alone would label
    the unrelated 88 m2 figure as USABLE, when the phrase actually
    qualifies the different number 484. When target_area_m2 is given, a
    candidate is accepted only if target_area_m2 itself appears among
    the numbers within PHRASE_NUMBER_WINDOW characters after the
    phrase (2% relative tolerance, for rounding/formatting differences)
    -- not merely present somewhere in the combined text. Checking
    every number in the window, not just the first, matters for a
    dimension expression like "dien tich dat 40x43~1700m2": the first
    number after the phrase is 40 (a side length), not the 1700 total
    that was actually captured as area_m2. A phrase with no agreeing
    number nearby is discarded rather than guessed.

    Also returns (None, None) when it mentions MORE THAN ONE basis
    (e.g. a house listing quoting both land area and floor area):
    recording that as a single area_basis would silently conflate two
    distinct facts, so it's left unresolved (a genuine per-listing
    dual-area-fact model is a larger, separate change, not built here)
    rather than guessed.
    """
    normalized = strip_accents(text).lower()
    candidates = (
        (AreaBasis.USABLE, _USABLE_AREA_PHRASES),
        (AreaBasis.PARCEL, _PARCEL_AREA_PHRASES),
        (AreaBasis.GROSS_FLOOR, _GROSS_FLOOR_AREA_PHRASES),
        (AreaBasis.FOOTPRINT, _FOOTPRINT_AREA_PHRASES),
    )
    matches: dict[AreaBasis, str] = {}
    for basis, phrases in candidates:
        for phrase in phrases:
            if phrase not in normalized:
                continue
            if target_area_m2 is not None and not _target_number_near_phrase(normalized, phrase, target_area_m2):
                continue
            matches[basis] = phrase
            break
    if len(matches) != 1:
        return None, None
    ((basis, phrase),) = matches.items()
    return basis, phrase


def _classify_transaction_type(text: str) -> Optional[TransactionType]:
    normalized = strip_accents(text).lower()
    has_rent = any(phrase in normalized for phrase in _RENT_PHRASES)
    has_sale = any(phrase in normalized for phrase in _SALE_PHRASES)
    if has_rent and not has_sale:
        return TransactionType.RENT
    if has_sale and not has_rent:
        return TransactionType.SALE
    return None  # ambiguous (both phrased, or neither) -- never guess


def extract_deterministic(raw: RawListing) -> ExtractedListing:
    """Build an ExtractedListing using only deterministic parsers."""
    parsed_price = parse_price_text(raw.price_text_raw)
    total_price_vnd = None if parsed_price.is_per_sqm else parsed_price.amount_vnd
    price_per_m2_quoted_vnd = parsed_price.amount_vnd if parsed_price.is_per_sqm else None

    classification_text = f"{raw.title_raw} {raw.description_raw}"

    return ExtractedListing(
        listing_id=raw.listing_id,
        extraction_source=ExtractionSource.DETERMINISTIC,
        property_type=_classify_property_type(classification_text),
        transaction_type=_classify_transaction_type(classification_text),
        total_price_vnd=total_price_vnd,
        price_per_m2_quoted_vnd=price_per_m2_quoted_vnd,
        area_m2=parse_area_m2(raw.area_text_raw),
        street=None,
        ward=None,
        district_raw=None,
        frontage_m=None,
        road_width_m=None,
        legal_status=None,
        address_raw=raw.location_text_raw,
    )
