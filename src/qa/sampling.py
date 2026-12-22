"""Stratified sampling for manual gold-label annotation.

select_stratified_sample() is a pure function over a list of already-
fetched rows (source/property_type/raw text/current extraction) -- kept
separate from the DB query itself (fetch_candidate_rows()) so the
stratification/difficulty-tagging logic is unit-testable without a live
database, matching this project's usual split between "get data" and
"decide something from data".

Difficulty tags are heuristic PROXIES for the case types explicitly
requires be represented in the sample (landmark address confusion, a
listing quoted alongside rental terms, a deposit price, an ambiguous
legal status, an area whose basis couldn't be determined) -- a proxy
flags a CANDIDATE for human review, it does not itself claim the case
is confirmed difficult. Never used to skip or auto-resolve anything.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from src.normalization import strip_accents

# Vietnamese phrases suggesting the listing's own text points at a
# landmark rather than (or alongside) a street address -- a common real
# geocoding failure mode ("gan truong hoc", "canh cho", ...), not
# something src/geospatial/geocode.py can resolve from a street name.
# Matched with a leading word boundary (see _contains_phrase) rather
# than plain substring search -- a naive `"gan " in text` check also
# fires inside unrelated words like "ngan hang" (bank), which contains
# "gan " as a literal substring; a first pass over real data caught
# this inflating the tag to ~60% of the sample.
_LANDMARK_PHRASES = ("gan ", "canh ", "sat ", "ke ben ", "doi dien ", "gan nga tu")
_DEPOSIT_PHRASES = ("dat coc", "tien coc", "coc truoc")
_LEGAL_AMBIGUOUS_PHRASES = (
    "dang cho so", "chua co so", "so chung", "dang lam so", "quy hoach mot phan", "vuong quy hoach",
)


def _normalize(text: str) -> str:
    return strip_accents(text or "").lower()


def _contains_phrase(text: str, phrase: str) -> bool:
    """Word-boundary-aware substring check -- a plain `phrase in text`
    also matches the phrase appearing mid-word (e.g. "gan " inside
    "ngan hang"), which a Vietnamese reader would never read as the same
    word since accent-stripped Vietnamese still respects word
    boundaries. \\b in Python's re only understands ASCII word
    characters, which is exactly right here since strip_accents()
    already reduced everything to ASCII.
    """
    return re.search(r"\b" + re.escape(phrase.strip()) + r"\b", text) is not None


def difficulty_tags(row: dict) -> list[str]:
    """row must carry: title_raw, description_raw, price_text_raw,
    location_text_raw, property_type, transaction_type, total_price_vnd,
    area_m2, area_basis, legal_status, validation_flags (list[str]).
    """
    tags: list[str] = []
    text = _normalize(f"{row.get('title_raw', '')} {row.get('description_raw', '')}")
    location_text = _normalize(row.get("location_text_raw") or "")
    flags = row.get("validation_flags") or []

    if "missing_price" in flags:
        tags.append("missing_price")
    if "missing_area" in flags or "non_positive_area" in flags or "non_finite_area" in flags:
        tags.append("missing_or_invalid_area")
    if row.get("transaction_type") is None or _contains_phrase(text, "cho thue"):
        tags.append("rent_adjacent_or_ambiguous_transaction")
    if any(_contains_phrase(text, phrase) for phrase in _DEPOSIT_PHRASES):
        tags.append("deposit_price_mentioned")
    if any(_contains_phrase(location_text, phrase) for phrase in _LANDMARK_PHRASES) or any(
        _contains_phrase(text, phrase) for phrase in _LANDMARK_PHRASES
    ):
        tags.append("landmark_address")
    legal_status = _normalize(row.get("legal_status") or "")
    if any(_contains_phrase(text, phrase) for phrase in _LEGAL_AMBIGUOUS_PHRASES) or (
        row.get("legal_status") is not None
        and any(_contains_phrase(legal_status, phrase) for phrase in _LEGAL_AMBIGUOUS_PHRASES)
    ):
        tags.append("legal_status_ambiguous")
    if row.get("area_basis") in (None, "unknown"):
        tags.append("area_basis_unknown")
    if row.get("quoted_rate_mismatch"):
        tags.append("quoted_rate_mismatch")
    return tags


@dataclass
class SampleResult:
    dev: list[dict] = field(default_factory=list)
    audit: list[dict] = field(default_factory=list)
    requested_n: int = 0
    shortfall_reason: str | None = None

    @property
    def total(self) -> int:
        return len(self.dev) + len(self.audit)


def select_stratified_sample(
    rows: list[dict], target_n: int = 100, audit_fraction: float = 0.4, seed: int = 42
) -> SampleResult:
    """Stratify by (source, property_type), then split into dev/audit.

    Never pads a shortfall: if fewer than target_n real rows exist (or
    are eligible), the sample is just smaller, and shortfall_reason
    records why  ("neu thieu thi ghi so
    thuc, khong tao them synthetic de du quota").

    Every difficulty-tagged row (difficulty_tags() returns non-empty) is
    prioritized into the sample first, before filling the rest of each
    stratum by even split -- so the required "hard case" categories are
    actually represented, not left to chance in a plain random draw.
    """
    rng = random.Random(seed)
    strata: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row.get("source"), row.get("property_type"))
        strata.setdefault(key, []).append(row)

    n_strata = max(len(strata), 1)
    per_stratum_target = -(-target_n // n_strata)  # ceil division

    selected: list[dict] = []
    for key, stratum_rows in strata.items():
        tagged = [r for r in stratum_rows if difficulty_tags(r)]
        untagged = [r for r in stratum_rows if not difficulty_tags(r)]
        rng.shuffle(tagged)
        rng.shuffle(untagged)
        take = tagged + untagged
        selected.extend(take[:per_stratum_target])

    selected = selected[:target_n]
    rng.shuffle(selected)

    n_audit = round(len(selected) * audit_fraction)
    audit = selected[:n_audit]
    dev = selected[n_audit:]

    shortfall_reason = None
    if len(selected) < target_n:
        shortfall_reason = (
            f"Only {len(rows)} eligible real rows available across {n_strata} (source, property_type) "
            f"strata; selected {len(selected)} of the requested {target_n} -- not padded with synthetic data."
        )

    return SampleResult(dev=dev, audit=audit, requested_n=target_n, shortfall_reason=shortfall_reason)
