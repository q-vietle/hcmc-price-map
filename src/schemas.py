"""Data contracts: RawListing -> ExtractedListing -> ValidatedListing.

Land, houses and apartments for sale. The raw text is kept, and every record
points back to its listing.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator

# Qwen2.5:7b sometimes wraps an evidence value in a
# LITERAL extra pair of quote marks inside the JSON string itself --
# e.g. the stored value is the 2-character-longer string
# '"Chinh chu ban can ho An Khanh"', quote characters included, not the
# plain quoted text. src/extraction/evidence.py's verify_evidence_spans()
# then correctly reports False, since the source text never contains
# literal quote marks around that phrase -- a true negative on the
# WRAPPED value, but a false negative on the genuine evidence. Stripping
# one matching pair of wrapping quote marks here removes a formatting
# artifact the model added, not genuine quoted content -- unlike
# _drop_unsupported_evidence_entries's non-string values below, this
# never invents or alters what the model actually asserted as the quote.
_WRAPPING_QUOTE_PAIRS = ('"', "'", "“”", "‘’")


def _strip_wrapping_quotes(value: str) -> str:
    for pair in _WRAPPING_QUOTE_PAIRS:
        opening, closing = (pair[0], pair[1]) if len(pair) == 2 else (pair, pair)
        if len(value) >= 2 and value[0] == opening and value[-1] == closing:
            return value[1:-1].strip()
    return value


class GeoPrecision(str, Enum):
    """How precisely a position is known."""

    EXACT = "EXACT"
    STREET = "STREET"
    WARD = "WARD"
    DISTRICT = "DISTRICT"
    UNKNOWN = "UNKNOWN"


class ValidationStatus(str, Enum):
    """Outcome of deterministic validation -- richer than a bare pass/fail
    boolean so a record that's suspicious but not clearly wrong (e.g. an
    unusual but not impossible price) stays visible for human review
    rather than being silently bucketed with clean records or dropped.
    """

    VALID = "valid"
    NEEDS_REVIEW = "needs_review"
    REJECTED = "rejected"


class ExtractionSource(str, Enum):
    """Which mechanism produced an ExtractedListing's field values."""

    DETERMINISTIC = "deterministic"
    LLM = "llm"
    MANUAL = "manual"


class PropertyType(str, Enum):
    """What is for sale. Types are never mixed in one price statistic, because their areas mean different things."""

    LAND = "land"
    HOUSE = "house"
    APARTMENT = "apartment"
    OTHER = "other"


class TransactionType(str, Enum):
    """Whether a listing is for sale or for rent.

    This project only wants sale prices. A "rent" record is still kept
    (never silently dropped) but excluded from the valid/priced dataset
    -- see ValidatedListing.validation_flags.
    """

    SALE = "sale"
    RENT = "rent"


class PriceType(str, Enum):
    """What kind of price this is. The listings only give asking prices."""

    ASKING = "asking"
    TRANSACTION = "transaction"
    OFFICIAL = "official"
    UNKNOWN = "unknown"


class AreaBasis(str, Enum):
    """What the area measures. Set only when the listing says so, otherwise `unknown`."""

    PARCEL = "parcel"
    USABLE = "usable"
    GROSS_FLOOR = "gross_floor"
    FOOTPRINT = "footprint"
    UNKNOWN = "unknown"


class Cohort(str, Enum):
    """Real listings, or demo and test rows, which never enter a statistic."""

    REAL = "real"
    DEMO = "demo"
    SYNTHETIC = "synthetic"
    TEST = "test"


class RawListing(BaseModel):
    """A single scraped or manually imported listing, verbatim.

    This is the only layer allowed to hold unparsed, unvalidated text.
    Nothing here may be silently dropped or rewritten by later stages.
    """

    listing_id: str = Field(..., description="Stable identifier for this raw record")
    source: str = Field(..., description="Name of the site or import channel")
    source_url: str = Field(..., description="Original listing URL")
    retrieved_at: datetime = Field(..., description="When this record was fetched")
    source_category: Optional[str] = Field(
        default=None,
        description="Raw provenance, not a classification: the site's own category "
        "slug this listing was found under, if known (e.g. mogi.vn's 'mua-dat' or "
        "muaban.net's 'ban-dat' -- both 'buy'/'sell' categories, verified never to "
        "include rentals). Extractors may treat this as a stronger signal than "
        "text-based sale/rent classification -- see "
        "src.extraction.apply_source_category_override for the recognized "
        "sale ('mua-'/'ban-') and rent ('thue-'/'cho-thue-') prefixes.",
    )

    title_raw: str
    description_raw: str = ""
    price_text_raw: Optional[str] = None
    area_text_raw: Optional[str] = None
    location_text_raw: Optional[str] = None


class ExtractedListing(BaseModel):
    """Structured fields pulled out of a RawListing's text.

    Every field is optional: an extractor (deterministic or LLM) must
    return null rather than guess. No derived quantities (e.g.
    price_per_m2) belong here -- those are computed later in Python.
    """

    listing_id: str = Field(..., description="Matches the source RawListing.listing_id")
    extraction_source: ExtractionSource

    property_type: Optional[PropertyType] = Field(
        default=None, description="What is being sold: land, house, apartment, or other"
    )
    transaction_type: Optional[TransactionType] = Field(
        default=None,
        description="Sale or rent, based on the listing text -- null (never guessed) "
        "when genuinely ambiguous, e.g. a listing offering both",
    )
    transaction_type_overridden_by_category: bool = Field(
        default=False,
        description="True when RawListing.source_category (the site's own category, "
        "not this extractor's text reading) determined transaction_type -- e.g. the "
        "text was genuinely ambiguous (a listing offering both sale and rent) or the "
        "extractor read it wrong. Not itself a data-quality problem, but kept so a "
        "resolved tie-break stays auditable rather than looking like confident "
        "agreement.",
    )
    total_price_vnd: Optional[int] = Field(
        default=None, description="Total asking price in VND, not per m2"
    )
    price_per_m2_quoted_vnd: Optional[int] = Field(
        default=None,
        description="Set only when the source text itself quotes a per-m2 rate "
        "(e.g. '120 trieu/m2'), as opposed to a total price",
    )
    area_m2: Optional[float] = None
    area_basis: Optional[AreaBasis] = Field(
        default=None,
        description="What area_m2 measures, set ONLY when the listing's own text states it "
        "explicitly (see src/extraction/deterministic.py's phrase detector, applied as an unconditional "
        "override regardless of extractor -- the same treatment as price/area). Null means no such "
        "statement was found -- src/validation/validate.py resolves that to AreaBasis.UNKNOWN, never to "
        "a property_type-based guess.",
    )
    street: Optional[str] = None
    ward: Optional[str] = None
    district_raw: Optional[str] = None
    frontage_m: Optional[float] = None
    road_width_m: Optional[float] = None
    legal_status: Optional[str] = None
    address_raw: Optional[str] = None

    project_name: Optional[str] = Field(
        default=None, description="The named development/project, if the listing states one, exactly as written"
    )
    bedrooms: Optional[int] = None
    bathrooms: Optional[int] = None
    floor: Optional[str] = Field(
        default=None, description="Floor/level as written -- kept as text, not parsed (e.g. 'tang 5', 'penthouse')"
    )
    orientation: Optional[str] = Field(default=None, description="Facing direction, e.g. 'Dong Nam' (Southeast)")
    view: Optional[str] = Field(default=None, description="View description, e.g. 'view song' (river view)")
    listing_date: Optional[str] = Field(
        default=None, description="Date the listing states it was posted/updated, as written -- not parsed to a date type here"
    )
    developer: Optional[str] = Field(default=None, description="Developer name, only if explicitly stated")
    handover_date: Optional[str] = Field(default=None, description="Handover/completion date, only if explicitly stated, as written")

    evidence: Optional[dict[str, str]] = Field(
        default=None,
        description="Maps a field name to a short verbatim quote from the source text supporting it. "
        "Best-effort, populated by the LLM extractor only -- not verified character-for-character "
        "against the source; absence of an entry does not mean the field is unsupported.",
    )

    @field_validator("evidence", mode="before")
    @classmethod
    def _drop_unsupported_evidence_entries(cls, value: object) -> Optional[dict[str, str]]:
        """A raw LLM response sometimes puts null or a nested
        object in `evidence` for a field it has no real quote for (e.g.
        {"street": null}), which used to raise a ValidationError and
        discard the ENTIRE extraction (falling back to deterministic,
        silently losing every other correctly-extracted field too -- the
        14.8%-of-attempts failure rate in docs/BASELINE_AUDIT.md).
        Non-string/empty entries are dropped here rather than coerced
        with str(value): a null or object is "no evidence", not a quote
        that merely needs reformatting, so turning it into text would
        manufacture a false quote instead of honestly recording absence.
        """
        if value is None:
            return None
        if not isinstance(value, dict):
            return None
        cleaned = {}
        for k, v in value.items():
            if not isinstance(v, str):
                continue
            v = _strip_wrapping_quotes(v.strip())
            if v:
                cleaned[k] = v
        return cleaned or None


class ValidatedListing(BaseModel):
    """An ExtractedListing after deterministic validation/derivation.

    ``price_per_m2_vnd`` is always computed in Python from
    total_price_vnd / area_m2 -- never taken from an LLM, regardless of
    which extractor produced the inputs to that division.
    """

    listing_id: str
    source_url: str
    retrieved_at: datetime
    extraction_source: ExtractionSource = Field(
        ..., description="Which extractor produced this record's fields, for QA/audit"
    )

    property_type: Optional[PropertyType] = None
    transaction_type: Optional[TransactionType] = None
    price_type: PriceType = Field(
        default=PriceType.ASKING,
        description="What kind of price total_price_vnd is -- ASKING for every source this project "
        "currently collects (public listings, never a closed-sale record or official price table). "
        "Explicit so a future TRANSACTION/OFFICIAL source can never be silently pooled with asking "
        "prices just because both land in the same total_price_vnd column.",
    )
    total_price_vnd: Optional[int] = None
    area_m2: Optional[float] = None
    area_basis: AreaBasis = Field(
        default=AreaBasis.UNKNOWN,
        description="What area_m2 measures (parcel/usable/gross_floor/footprint), taken from "
        "ExtractedListing.area_basis when the listing's own text stated it explicitly, else UNKNOWN "
        "(see AreaBasis' docstring; no longer a property_type-based guess). "
        "price_per_m2_vnd from two listings with different area_basis -- or either one UNKNOWN -- "
        "must not be compared or averaged together without a documented research assumption.",
    )
    price_per_m2_vnd: Optional[float] = Field(
        default=None, description="Computed as total_price_vnd / area_m2, same area_basis only"
    )
    street: Optional[str] = None
    ward: Optional[str] = None
    district_raw: Optional[str] = None
    frontage_m: Optional[float] = None
    road_width_m: Optional[float] = None
    legal_status: Optional[str] = None

    project_name_raw: Optional[str] = Field(
        default=None, description="Project name exactly as extracted, before any project-identity resolution"
    )
    bedrooms: Optional[int] = None
    bathrooms: Optional[int] = None
    floor: Optional[str] = None

    is_valid: bool = Field(..., description="False if required fields are missing/inconsistent")
    validation_flags: list[str] = Field(
        default_factory=list, description="Machine-readable reasons, e.g. 'missing_area'"
    )
    validation_status: ValidationStatus = Field(
        default=ValidationStatus.NEEDS_REVIEW,
        description="valid / needs_review / rejected -- see src/validation/validate.py for the rule "
        "that sets this. Distinct from is_valid, which only says whether the record has what a price "
        "model needs; validation_status also surfaces records that are usable but suspicious.",
    )
    eligible_for_training: bool = Field(
        default=False,
        description="A stricter gate than is_valid -- valid status AND a real (non-demo/synthetic) "
        "cohort AND both price and property_type present. A record can be is_valid=True (has what it "
        "needs structurally) but still ineligible for training (e.g. it's a demo record).",
    )
    eligible_for_prediction: bool = Field(
        default=False,
        description="Does not need a price: "
        "interface must work for a subject with no ask price at all. Requires only property_type and "
        "area (the minimum a structured model needs to run), and a real cohort.",
    )


class PropertyAggregate(BaseModel):
    """Property-level record produced by grouping listings believed to
    refer to the same property (entity resolution, Day 4) and geocoded
    for mapping (Day 5).

    Day 1 defined this as an interface only; Day 4 (src/entity_resolution/)
    and Day 5 (src/geospatial/) filled it in.
    """

    property_id: str
    listing_ids: list[str] = Field(default_factory=list)
    n_sources: int = Field(..., ge=0)

    property_type: Optional[PropertyType] = Field(
        default=None,
        description="Carried over from the grouped listings -- entity resolution "
        "must only ever group listings that agree on property_type, since "
        "land/house/apartment are never mixed into one price aggregate.",
    )
    ward: Optional[str] = None
    street: Optional[str] = None
    district_raw: Optional[str] = None
    area_m2: Optional[float] = None

    price_min: Optional[float] = None
    price_q25: Optional[float] = None
    price_median: Optional[float] = None
    price_q75: Optional[float] = None
    price_max: Optional[float] = None

    price_per_m2_median: Optional[float] = None

    # Day 5 -- geocoding (src/geospatial/geocode.py). All four are set
    # together: latitude/longitude are None exactly when geo_precision is
    # UNKNOWN (nothing resolved), never a guessed pair with a confident-
    # looking precision label.
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    geo_precision: Optional[GeoPrecision] = Field(
        default=None,
        description="How precisely latitude/longitude are known. Set by which "
        "geocoding query tier actually resolved -- never inferred from the "
        "geocoder's own confidence score, which src/geospatial/geocode.py "
        "does not trust. A ward-level match is always labeled WARD, never "
        "upgraded to look like a rooftop-accurate STREET/EXACT match.",
    )
    geocode_source: Optional[str] = Field(
        default=None, description="Which geocoder produced this result, e.g. 'nominatim'"
    )
    nearest_metro_station: Optional[str] = None
    distance_to_metro_km: Optional[float] = None
    h3_cell: Optional[str] = Field(
        default=None, description="H3 cell index (resolution documented in src/geospatial/h3_grid.py)"
    )
