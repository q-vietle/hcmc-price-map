"""Verify that an extractor's claimed evidence actually appears in
the source payload it was supposedly quoted from.

ExtractedListing.evidence is explicitly documented as "best-effort,
not verified character-for-character" at extraction time (the LLM
could hallucinate a quote that isn't really there). This module is
that verification step, run separately/after extraction -- it doesn't
change what's stored in `evidence`, it produces a parallel
"was this actually checked, and did it pass" record.
"""

from __future__ import annotations

from src.normalization import strip_accents
from src.schemas import ExtractedListing, RawListing


def _normalize_for_matching(text: str) -> str:
    return strip_accents(text).lower()


def verify_evidence_spans(extracted: ExtractedListing, raw: RawListing) -> dict[str, bool]:
    """Returns {field_name: True/False} for every field extracted.evidence
    claims support for -- True if that quoted text is genuinely a
    substring of the raw listing's own text (accent/case-folded, to
    tolerate normalization differences, not literal exact-byte match),
    False if it can't be found anywhere in the payload (a hallucinated
    or paraphrased "quote"). Empty dict if there's no evidence to check.
    """
    if not extracted.evidence:
        return {}

    haystack = _normalize_for_matching(
        " ".join(
            filter(
                None,
                [raw.title_raw, raw.description_raw, raw.price_text_raw, raw.area_text_raw, raw.location_text_raw],
            )
        )
    )

    return {
        field: _normalize_for_matching(quote) in haystack
        for field, quote in extracted.evidence.items()
        if isinstance(quote, str) and quote.strip()
    }
