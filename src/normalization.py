"""Deterministic parsers for Vietnamese land-listing text.

These functions must never depend on an LLM or a translator: price and
area are the two fields the rest of the pipeline trusts most, so their
parsing has to be reproducible and auditable. If a value cannot be
confidently parsed, the functions return ``None`` rather than guess.

Rather than translate Vietnamese to English (which risks a generative
model silently corrupting a number) or hand-listing every accented/unaccented
spelling in each regex, every parser here first runs text through
:func:`strip_accents`, a purely mechanical Unicode fold. That turns
"5 tỷ", "5 ty", and any other diacritic variant into the same ASCII
string before a single set of ASCII-only regexes runs against it.

Supported money formats include (accented or not, both fold the same):

    "5 ty" / "5 tỷ"        -> 5_000_000_000
    "5.2 ty" / "5,2 tỷ"    -> 5_200_000_000
    "850 trieu" / "850 triệu" -> 850_000_000
    "5 ty 200 trieu"       -> 5_200_000_000
    "120 trieu/m2"         -> 120_000_000, flagged as per-m2
    "3.500.000.000 dong"   -> 3_500_000_000

A bare number with no currency unit attached ("ty"/"trieu"/"dong"/"vnd")
is deliberately treated as unparseable, not as a price -- see
:func:`parse_vnd_amount`.

Supported area formats include:

    "100m2", "100 m2", "100.5 m2", "100 m²", "5x20m" (width x length)
    "2.000 m2"      -> 2000.0 ("." is a thousands separator here, not a
                       decimal point -- see _to_float_area)
    "3.554,3 m2"    -> 3554.3 (thousands-grouped with a decimal comma)
"""
 
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional

_TY_VND = 1_000_000_000
_TRIEU_VND = 1_000_000

# 'đ'/'Đ' are distinct Unicode letters, not base+combining-mark sequences,
# so NFKD decomposition alone won't fold them -- map by hand first.
_DJ_MAP = str.maketrans({"đ": "d", "Đ": "D"})


def strip_accents(text: str) -> str:
    """Fold Vietnamese diacritics to plain ASCII, deterministically.

    Pure Unicode normalization -- no LLM, no network, no translation, and
    therefore no risk of altering a digit. NFKD also folds compatibility
    characters such as the superscript "m²" into "m2".
    """
    text = text.translate(_DJ_MAP)
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _normalize(text: str) -> str:
    return strip_accents(text).lower().strip()


_NUM = r"\d+(?:[.,]\d+)?"

# --- Money: a number only counts as a price if a currency unit sits next
# to it -- "ty" (billion), "trieu" (million), or an explicit "dong"/"vnd"
# suffix. Deliberately no unanchored-digit fallback: a bare number with no
# unit word is indistinguishable from a phone number, listing ID, or other
# stray figure, so it is always treated as "no price" (None) rather than
# guessed. This also makes an explicit no-price keyword list unnecessary --
# text like "Thoa thuan" has no unit-anchored number, so it already falls
# through to None on its own.
#
# parse_vnd_amount() tries these patterns in a fixed priority order (ty
# combo, then trieu-only, then dong/vnd-suffixed) and returns on the first
# one that matches anywhere in the text. If a listing's price text names
# more than one figure (e.g. a deposit and a total price), the winner is
# whichever pattern ranks highest -- NOT whichever figure appears first in
# the string. "Coc 50 trieu, gia 3.5 ty" returns the 3.5 ty total, because
# the ty pattern is checked first, even though "50 trieu" reads first.
# That's an acceptable trade-off for a short, dedicated price_text_raw
# field -- it would need revisiting if these parsers were ever pointed at
# a full free-text description.
_COMBO_RE = re.compile(
    rf"(?P<ty>{_NUM})\s*ty(?:\s*(?:(?P<trieu>{_NUM})\s*trieu))?",
    re.IGNORECASE,
)
_TRIEU_ONLY_RE = re.compile(rf"(?P<trieu>{_NUM})\s*trieu", re.IGNORECASE)
# Digit run (possibly with '.'/',' thousands separators) immediately
# followed by an explicit currency word -- covers "3.500.000.000 dong" /
# "3,500,000,000 vnd", the plain-digit style some listings use instead of
# "ty"/"trieu".
_CURRENCY_SUFFIXED_RE = re.compile(r"(\d[\d.,]*\d|\d{4,})\s*(?:dong|vnd)\b", re.IGNORECASE)

# Sanity bounds for a plausible single land-parcel asking price in VND.
# Applied to all three patterns below -- a confirmed real case
# had its own page's dedicated price widget read "650
# ty" while the same page's title and description both said "65 ty";
# the collector faithfully scraped what the site's own .price element
# displayed (verified against the cached HTML -- not a scraper bug),
# so this is a genuine site-side data-entry inconsistency, not
# something a smarter parser could infer its way around. Against every
# other real total_price_vnd collected so far, 500 ty is a safe upper
# bound (next-highest confirmed-legitimate price: 280 ty) -- exceeding
# it is treated as unparseable (None), the same as no price at all,
# rather than accepted at face value or silently "corrected" by
# guessing which of two conflicting numbers on the same page is right.
_MIN_PLAUSIBLE_VND = 10_000_000  # 10 trieu
_MAX_PLAUSIBLE_VND = 500_000_000_000  # 500 ty

# --- Per-m2 rate detection (e.g. "120 trieu/m2") ---
_PER_SQM_RE = re.compile(r"/\s*m\s*2|tren\s*m\s*2|moi\s*m\s*2", re.IGNORECASE)

# --- Per-month rate detection (e.g. "2.000 USD/thang", "15 trieu/thang") ---
# Deliberately narrower than a general "cho thue" (rent) keyword match,
# which also fires on investment-potential language in a for-sale listing
# ("phu hop cho thue" -- "suitable to rent out") -- see
# src/extraction/deterministic.py's _RENT_PHRASES comment for that known
# false positive. A price quoted per MONTH is a much more specific,
# reliable signal that an actual rental price is being offered, since
# sale prices are never expressed this way. Used at collection time
# (src/collection/) to skip listings that quote a rent price outright,
# rather than collecting them and resolving the ambiguity downstream.
_PER_MONTH_RE = re.compile(r"/\s*thang|moi\s*thang", re.IGNORECASE)

# --- Area ---
# Unlike _NUM (money), an area figure's capture group must allow more
# than one '.'/',' -separated segment -- "3.554,3" is one number
# (thousands-grouped, decimal comma), but _NUM's single-separator
# pattern would only capture the trailing "554,3", silently dropping
# the leading thousands digit. _to_float_area (above) does the actual
# thousands-vs-decimal interpretation once the full token is captured.
_NUM_AREA = r"\d+(?:[.,]\d+)*"
_DIMENSION_RE = re.compile(rf"({_NUM_AREA})\s*[x×]\s*({_NUM_AREA})")
_AREA_M2_RE = re.compile(rf"({_NUM_AREA})\s*m\s*2")


def _to_float(num_str: str) -> float:
    """Vietnamese listings use both '.' and ',' as the decimal mark."""
    return float(num_str.replace(",", "."))


# A '.' immediately followed by exactly three digits (and no more) is a
# thousands-group separator, not a decimal point -- e.g. "2.000 m2" means
# 2000 m2, "3.554,3 m2" means 3554.3 m2. Only used for area, not the
# money parser's _to_float above: money's ty/trieu components are always
# small (single/double digit, e.g. "5.2 ty"), where a lone '.' really is
# a decimal point -- real listings never write a thousands-grouped "ty"
# figure. Area figures for land parcels routinely run into the
# thousands, and this dataset has confirmed real cases (muaban.net)
# where an ungrouped read silently divided the true area by 1000.
_THOUSANDS_GROUP_RE = re.compile(r"\.(\d{3})(?!\d)")


def _to_float_area(num_str: str) -> float:
    degrouped = _THOUSANDS_GROUP_RE.sub(r"\1", num_str)
    return _to_float(degrouped)


@dataclass(frozen=True)
class ParsedPrice:
    amount_vnd: Optional[int]
    is_per_sqm: bool


def is_price_per_sqm(text: str) -> bool:
    """Whether the price text expresses a per-square-meter rate."""
    return bool(_PER_SQM_RE.search(_normalize(text)))


def mentions_monthly_rent_price(text: Optional[str]) -> bool:
    """Whether text explicitly quotes a per-month rate (e.g. "USD/thang").

    Meant to run over a listing's full text (title + description), not
    just a price field -- a listing can be structurally a "for sale"
    record and still quote a separate rental rate somewhere in its copy
    (a real, observed pattern: a for-sale apartment listing that also
    states "Gia thue: 2.000 USD/thang" as an alternative arrangement).
    Deliberately anchored to the "/thang" (per month) unit rather than a
    bare "cho thue" keyword match, which also fires on investment-
    potential language that isn't an actual price quote.
    """
    if not text:
        return False
    return bool(_PER_MONTH_RE.search(_normalize(text)))


def parse_vnd_amount(text: Optional[str]) -> Optional[int]:
    """Parse a Vietnamese price string into a whole-VND integer.

    Only recognizes a number that sits next to an explicit currency unit
    ("ty", "trieu", or "dong"/"vnd"). A bare number with no unit is
    returned as None rather than guessed -- see the module docstring.
    Does not interpret "/m2" -- see :func:`is_price_per_sqm` for that.
    """
    if not text:
        return None
    normalized = _normalize(text)
    if not normalized:
        return None

    combo = _COMBO_RE.search(normalized)
    if combo:
        amount = _to_float(combo.group("ty")) * _TY_VND
        if combo.group("trieu"):
            amount += _to_float(combo.group("trieu")) * _TRIEU_VND
        amount = int(round(amount))
        if _MIN_PLAUSIBLE_VND <= amount <= _MAX_PLAUSIBLE_VND:
            return amount
        return None

    trieu_only = _TRIEU_ONLY_RE.search(normalized)
    if trieu_only:
        amount = int(round(_to_float(trieu_only.group("trieu")) * _TRIEU_VND))
        if _MIN_PLAUSIBLE_VND <= amount <= _MAX_PLAUSIBLE_VND:
            return amount
        return None

    currency_suffixed = _CURRENCY_SUFFIXED_RE.search(normalized)
    if currency_suffixed:
        digits_only = re.sub(r"[.,]", "", currency_suffixed.group(1))
        if digits_only.isdigit():
            amount = int(digits_only)
            if _MIN_PLAUSIBLE_VND <= amount <= _MAX_PLAUSIBLE_VND:
                return amount

    return None


def parse_price_text(text: Optional[str]) -> ParsedPrice:
    """Parse both the amount and whether it is a per-m2 rate."""
    if not text:
        return ParsedPrice(amount_vnd=None, is_per_sqm=False)
    return ParsedPrice(amount_vnd=parse_vnd_amount(text), is_per_sqm=is_price_per_sqm(text))


def parse_area_m2(text: Optional[str]) -> Optional[float]:
    """Parse an area string (in m2) from listing text.

    Handles an explicit "<number> m2" figure and, failing that, a
    "<width>x<length>" dimension pair (e.g. "5x20m").
    """
    if not text:
        return None
    normalized = _normalize(text)
    if not normalized:
        return None

    direct = _AREA_M2_RE.search(normalized)
    if direct:
        return _to_float_area(direct.group(1))

    dims = _DIMENSION_RE.search(normalized)
    if dims:
        width = _to_float_area(dims.group(1))
        length = _to_float_area(dims.group(2))
        return round(width * length, 2)

    return None


def compute_price_per_m2(
    total_price_vnd: Optional[int], area_m2: Optional[float]
) -> Optional[float]:
    """Compute asking price per m2. Never invents a value from missing inputs."""
    if total_price_vnd is None or area_m2 is None or area_m2 <= 0:
        return None
    return total_price_vnd / area_m2
