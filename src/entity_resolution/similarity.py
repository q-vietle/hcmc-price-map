"""Score how likely two listings describe the same property.

A fixed weighted sum of four similarities between 0 and 1: location, text,
size and price. The weights and thresholds were set by hand. They have not
been checked against pairs labelled by a person.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Optional

# Price has the lowest weight, because the same property is often posted at different prices.
_WEIGHT_LOCATION = 0.35
_WEIGHT_TEXT = 0.30
_WEIGHT_AREA = 0.20
_WEIGHT_PRICE = 0.15

HIGH_CONFIDENCE_THRESHOLD = 0.75
MEDIUM_CONFIDENCE_THRESHOLD = 0.55


@dataclass(frozen=True)
class PairScore:
    listing_id_a: str
    listing_id_b: str
    location_agreement: float
    area_similarity: float
    price_similarity: float
    text_similarity: float
    score: float
    confidence: str  # "high" | "medium" | "low"


def _ratio_similarity(a: Optional[float], b: Optional[float]) -> float:
    """1.0 for identical values, decaying to 0.0 as the relative gap
    grows; 0.0 (not a guess) when either value is missing.
    """
    if a is None or b is None or a <= 0 or b <= 0:
        return 0.0
    diff_pct = abs(a - b) / max(a, b)
    return max(0.0, 1.0 - diff_pct)


def _location_agreement(
    ward_a: Optional[str], ward_b: Optional[str], street_a: Optional[str], street_b: Optional[str]
) -> float:
    """1.0 when ward and street both agree, 0.6 when only ward agrees,
    0.3 when only street agrees, 0.0 when nothing is comparable or they
    disagree. Standardized (already-folded) ward/street strings expected.
    """
    ward_match = ward_a is not None and ward_a == ward_b
    street_match = street_a is not None and street_a == street_b
    if ward_match and street_match:
        return 1.0
    if ward_match:
        return 0.6
    if street_match:
        return 0.3
    return 0.0


def _text_similarity(text_a: str, text_b: str) -> float:
    if not text_a or not text_b:
        return 0.0
    return SequenceMatcher(None, text_a, text_b).ratio()


def score_pair(
    listing_id_a: str,
    listing_id_b: str,
    *,
    ward_a: Optional[str],
    ward_b: Optional[str],
    street_a: Optional[str],
    street_b: Optional[str],
    area_a: Optional[float],
    area_b: Optional[float],
    price_a: Optional[float],
    price_b: Optional[float],
    text_a: str,
    text_b: str,
) -> PairScore:
    location = _location_agreement(ward_a, ward_b, street_a, street_b)
    area_sim = _ratio_similarity(area_a, area_b)
    price_sim = _ratio_similarity(price_a, price_b)
    text_sim = _text_similarity(text_a, text_b)

    score = (
        _WEIGHT_LOCATION * location
        + _WEIGHT_AREA * area_sim
        + _WEIGHT_PRICE * price_sim
        + _WEIGHT_TEXT * text_sim
    )

    if score >= HIGH_CONFIDENCE_THRESHOLD:
        confidence = "high"
    elif score >= MEDIUM_CONFIDENCE_THRESHOLD:
        confidence = "medium"
    else:
        confidence = "low"

    return PairScore(
        listing_id_a=listing_id_a,
        listing_id_b=listing_id_b,
        location_agreement=location,
        area_similarity=area_sim,
        price_similarity=price_sim,
        text_similarity=text_sim,
        score=score,
        confidence=confidence,
    )
