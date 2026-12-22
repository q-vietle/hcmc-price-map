"""Deterministic standardization of free-text address fields for
blocking/matching. Never invents a canonical ward/street name --
this only folds spelling/casing/administrative-prefix variation so
"Phuong 12" and "P.12" (or their accented originals) compare equal.
"""

from __future__ import annotations

import re
from typing import Optional

from src.normalization import strip_accents

# Administrative-unit prefixes that vary a lot across sites/listings but
# carry no matching information once the ward/street itself is compared --
# e.g. "Phuong 12" / "P.12" / "P 12" should all standardize to "12".
_WARD_PREFIX_RE = re.compile(r"^\s*(?:phuong|p\.?)\s*", re.IGNORECASE)
_STREET_PREFIX_RE = re.compile(r"^\s*(?:duong|dg\.?|d\.?)\s+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

# district_raw is far noisier than ward/street: the LLM extractor writes
# it inconsistently ("Quan 7", "Quan 7, TPHCM", "quan 6", "Quan 12 cu",
# "Q2 (TP. Thu Duc)", "TP. Thu Duc - Quan 9, TP.HCM"), and never gets a
# post-hoc source_category-style override the way transaction_type does.
# Found empirically: the raw values produce 49 "distinct" districts
# across 115 real properties, when HCMC has ~24 -- almost entirely
# formatting noise, not real district diversity. This regex finds a
# "quan <name>" / "huyen <name>" pattern ANYWHERE in the string (not
# just a prefix -- "TP. Thu Duc - Quan 9" needs the match after the
# dash), capturing the fewest words that reach a delimiter (comma,
# parenthesis, dash, or end of string) so "Quan 9 (TP. Thu Duc)" and
# "TP. Thu Duc - Quan 9, TP.HCM" both resolve to "9".
_DISTRICT_RE = re.compile(
    r"(?:quan|huyen)\s+([a-z0-9]+(?:\s+[a-z]+){0,3}?)(?=\s*[,(-]|\s*$)", re.IGNORECASE
)
# Common shorthand for a numbered district: "Q2", "Q.7", "Q 12".
_DISTRICT_ABBREV_RE = re.compile(r"(?:^|[\s,(-])q\.?\s*(\d{1,2})\b", re.IGNORECASE)
_TRAILING_OLD_RE = re.compile(r"\s+cu$", re.IGNORECASE)  # "cu" ("cũ" folded) = "former"


def _clean(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    normalized = strip_accents(text).lower().strip()
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return normalized or None


def standardize_ward(ward: Optional[str]) -> Optional[str]:
    """Fold a free-text ward field to a comparable key.

    "Phuong 12", "P.12", "P 12", "phường 12" all standardize to "12".
    Returns None (not guessed) when the input is empty/None.
    """
    cleaned = _clean(ward)
    if cleaned is None:
        return None
    return _WARD_PREFIX_RE.sub("", cleaned).strip() or None


def standardize_street(street: Optional[str]) -> Optional[str]:
    """Fold a free-text street field to a comparable key.

    "Duong Nguyen Van Linh", "Đường Nguyễn Văn Linh" both standardize to
    "nguyen van linh". Returns None (not guessed) when input is empty.
    """
    cleaned = _clean(street)
    if cleaned is None:
        return None
    return _STREET_PREFIX_RE.sub("", cleaned).strip() or None


def standardize_district(district: Optional[str]) -> Optional[str]:
    """Fold a free-text district field to a comparable key.

    "Quan 7", "Quan 7, TPHCM", "quan 7" all standardize to "7". A bare
    name with no "Quan"/"Huyen" prefix at all (a real pattern in this
    dataset -- some listings just say "Tan Phu") falls back to the
    first comma-separated segment, so it still matches "Quan Tan Phu"'s
    standardized "tan phu". Not foolproof against every extraction
    error (a district field that's actually a misplaced street/ward
    name won't be rescued by this), but resolves the overwhelming
    majority of real formatting variance found in the collected data.
    """
    cleaned = _clean(district)
    if cleaned is None:
        return None

    match = _DISTRICT_RE.search(cleaned)
    if match:
        return _TRAILING_OLD_RE.sub("", match.group(1)).strip() or None

    abbrev_match = _DISTRICT_ABBREV_RE.search(cleaned)
    if abbrev_match:
        return abbrev_match.group(1)

    first_segment = cleaned.split(",")[0].strip()
    return _TRAILING_OLD_RE.sub("", first_segment).strip() or None


def standardize_text_blob(*parts: Optional[str]) -> str:
    """Fold arbitrary free text (title/description/address) into one
    normalized, whitespace-collapsed lowercase string for text-similarity
    comparison. Never returns None -- an empty blob just has no similarity
    to anything, which is the correct behavior for missing text.
    """
    joined = " ".join(p for p in parts if p)
    return _clean(joined) or ""
