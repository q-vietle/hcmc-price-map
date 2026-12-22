"""Deterministic validation of an ExtractedListing.

Computes price_per_m2 (never trusted from an extractor) and flags
records that are missing fields required for downstream modeling.
Nothing is dropped here -- invalid records are kept with is_valid=False
and explanatory flags so they remain inspectable.

Rent listings are handled the same way: this project only wants sale
prices, so transaction_type == "rent" is flagged and excluded from
is_valid rather than silently dropped from the dataset -- the record
stays inspectable, it just isn't part of the priced dataset.

A resolved sale/rent tie-break also stays visible rather than looking
like confident agreement: when RawListing.source_category overrode the
extractor's own text-based transaction_type (see
src/extraction/__init__.py's apply_source_category_override -- e.g. a
listing that explicitly offers both sale and rent in its own text),
that record is flagged, not silently normalized. It's still counted
valid; the flag is for audit, not a data-quality problem.
"""

from __future__ import annotations

import math

from src.db.cohort import infer_cohort
from src.normalization import compute_price_per_m2
from src.schemas import (
    AreaBasis,
    Cohort,
    ExtractedListing,
    PriceType,
    RawListing,
    TransactionType,
    ValidatedListing,
    ValidationStatus,
)

# area_basis is resolved from ExtractedListing.area_basis --
# set ONLY when the listing's own text stated its area type explicitly
# (src/extraction/deterministic.py's classify_area_basis(), applied
# unconditionally in src/extraction/__init__.py) -- never guessed from
# property_type. A prior version of this function defaulted purely by
# property_type (land->PARCEL, apartment->USABLE, house->GROSS_FLOOR);
# that default is REMOVED because no source text collected so far
# states its area type, so it was presenting a guess as a confirmed
# fact on effectively every record.
def _resolve_area_basis(extracted: ExtractedListing) -> AreaBasis:
    if extracted.area_basis is not None:
        return extracted.area_basis
    return AreaBasis.UNKNOWN

# REJECTED: structurally out of scope, not a recoverable data gap -- a
# rental listing was never going to be part of the priced dataset no
# matter what else is filled in, so there's nothing to "review" toward.
# NEEDS_REVIEW: usable data is missing (price/area), but the record
# could still be recovered by checking the original source text -- kept
# visible for a human to look at, not silently dropped or treated as
# clean. Anything with neither kind of flag is VALID. Audit-only flags
# (total_price_derived_from_per_m2_quote, transaction_type_resolved_by_
# source_category) never affect this -- they mark a resolved ambiguity,
# not a problem.
REJECTED_VALIDATION_FLAGS = {"excluded_transaction_type_rent"}
# non_positive_price/non_finite_area close the "giá âm
# hoặc giá/m² mâu thuẫn vẫn đủ điều kiện training" gap -- these numbers
# were previously accepted as valid (a NaN area even passed the old
# `area_m2 <= 0` check silently, since any comparison against NaN is
# False in Python). quoted_rate_mismatch catches a quoted per-m2 rate
# that disagrees with total_price/area by more than the tolerance below
# instead of storing it as an unflagged fact. transaction_type_unknown
# closes "giao dịch chưa rõ vẫn vào training" -- a record whose sale/
# rent status was never determined is not yet a confirmed sale record.
NEEDS_REVIEW_VALIDATION_FLAGS = {
    "missing_price",
    "missing_area",
    "non_positive_area",
    "non_positive_price",
    "non_finite_area",
    "quoted_rate_mismatch",
    "transaction_type_unknown",
}

# The quoted price per m2 should agree with price / area, up to rounding in the advert.
QUOTED_RATE_MISMATCH_TOLERANCE = 0.20


def _validation_status(flags: list[str]) -> ValidationStatus:
    if any(flag in REJECTED_VALIDATION_FLAGS for flag in flags):
        return ValidationStatus.REJECTED
    if any(flag in NEEDS_REVIEW_VALIDATION_FLAGS for flag in flags):
        return ValidationStatus.NEEDS_REVIEW
    return ValidationStatus.VALID


def validate_listing(raw: RawListing, extracted: ExtractedListing) -> ValidatedListing:
    flags: list[str] = []

    total_price_vnd = extracted.total_price_vnd
    area_m2 = extracted.area_m2
    quoted_per_m2 = extracted.price_per_m2_quoted_vnd

    # A per-m2 quote plus a known area lets us derive a total price. This is
    # arithmetic on already-extracted facts, not an invented value.
    if total_price_vnd is None and quoted_per_m2 is not None and area_m2 is not None and area_m2 > 0:
        total_price_vnd = round(quoted_per_m2 * area_m2)
        flags.append("total_price_derived_from_per_m2_quote")

    if total_price_vnd is None:
        flags.append("missing_price")
    elif total_price_vnd <= 0:
        flags.append("non_positive_price")

    if area_m2 is None:
        flags.append("missing_area")
    elif not math.isfinite(area_m2):
        # Checked BEFORE the <= 0 comparison: NaN fails every ordering
        # comparison (NaN <= 0 is False), so the old area_m2 <= 0 check
        # alone let a NaN area through as if it were a valid positive one.
        flags.append("non_finite_area")
    elif area_m2 <= 0:
        flags.append("non_positive_area")

    if extracted.transaction_type == TransactionType.RENT:
        flags.append("excluded_transaction_type_rent")
    elif extracted.transaction_type is None:
        flags.append("transaction_type_unknown")
    if extracted.transaction_type_overridden_by_category:
        flags.append("transaction_type_resolved_by_source_category")
    if extracted.property_type is None:
        flags.append("missing_property_type")

    if quoted_per_m2 is not None:
        price_per_m2 = quoted_per_m2
        # The quoted rate is kept as-written (never silently replaced),
        # but checked against what the listing's own total_price/area
        # imply -- a mismatch means at least one of the three numbers is
        # wrong and the record needs a human look, not a confident store.
        if (
            "total_price_derived_from_per_m2_quote" not in flags
            and total_price_vnd is not None
            and total_price_vnd > 0
            and area_m2 is not None
            and math.isfinite(area_m2)
            and area_m2 > 0
            and quoted_per_m2 > 0
        ):
            implied_rate = total_price_vnd / area_m2
            if abs(implied_rate - quoted_per_m2) / implied_rate >= QUOTED_RATE_MISMATCH_TOLERANCE:
                flags.append("quoted_rate_mismatch")
    else:
        price_per_m2 = compute_price_per_m2(total_price_vnd, area_m2)

    is_valid = not any(
        flag in REJECTED_VALIDATION_FLAGS or flag in NEEDS_REVIEW_VALIDATION_FLAGS for flag in flags
    )

    cohort = infer_cohort(raw)
    # Training needs everything a price model needs (price/area/type)
    # AND real (non-demo/synthetic) data -- stricter than is_valid alone.
    eligible_for_training = is_valid and extracted.property_type is not None and cohort == Cohort.REAL
    # Prediction must work for a subject with NO ask price --
    # only property_type and area are required, price is never a gate.
    eligible_for_prediction = (
        extracted.property_type is not None
        and area_m2 is not None
        and area_m2 > 0
        and extracted.transaction_type != TransactionType.RENT
        and cohort == Cohort.REAL
    )

    return ValidatedListing(
        listing_id=raw.listing_id,
        source_url=raw.source_url,
        retrieved_at=raw.retrieved_at,
        extraction_source=extracted.extraction_source,
        property_type=extracted.property_type,
        transaction_type=extracted.transaction_type,
        price_type=PriceType.ASKING,
        total_price_vnd=total_price_vnd,
        area_m2=area_m2,
        area_basis=_resolve_area_basis(extracted),
        price_per_m2_vnd=price_per_m2,
        street=extracted.street,
        ward=extracted.ward,
        district_raw=extracted.district_raw,
        frontage_m=extracted.frontage_m,
        road_width_m=extracted.road_width_m,
        legal_status=extracted.legal_status,
        project_name_raw=extracted.project_name,
        bedrooms=extracted.bedrooms,
        bathrooms=extracted.bathrooms,
        floor=extracted.floor,
        is_valid=is_valid,
        validation_flags=flags,
        validation_status=_validation_status(flags),
        eligible_for_training=eligible_for_training,
        eligible_for_prediction=eligible_for_prediction,
    )
