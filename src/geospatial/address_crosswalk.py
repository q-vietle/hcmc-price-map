"""One standard name for each district.

Listings spell the districts in many ways. This maps the text to 22 names and
returns None when nothing matches. Districts 2, 9 and Thu Duc became Thu Duc
City in 2021, so all three map to that name. The original text is kept.
"""

from __future__ import annotations

import re
from typing import Optional

from src.normalization import strip_accents

CROSSWALK_VERSION = "hcmc-district-v2-post-2021-merger"

_KNOWN_NUMBERED = {"1", "3", "4", "5", "6", "7", "8", "10", "11", "12"}

_NAMED_QUAN = {
    "binh tan": "Bình Tân",
    "binh thanh": "Bình Thạnh",
    "go vap": "Gò Vấp",
    "phu nhuan": "Phú Nhuận",
    "tan binh": "Tân Bình",
    "tan phu": "Tân Phú",
}
_HUYEN = {
    "binh chanh": "Bình Chánh",
    "can gio": "Cần Giờ",
    "cu chi": "Củ Chi",
    "hoc mon": "Hóc Môn",
    "nha be": "Nhà Bè",
}

_THU_DUC_PATTERNS = [
    re.compile(r"\bquan\s*0?2\b"),
    re.compile(r"\bq\.?\s*0?2\b"),
    re.compile(r"\bquan\s*0?9\b"),
    re.compile(r"\bq\.?\s*0?9\b"),
    re.compile(r"\bquan\s*thu\s*duc\b"),
    re.compile(r"\bthu\s*duc\b"),
]
_NUMBERED_QUAN_RE = re.compile(r"\bq(?:uan)?\.?\s*0?(\d{1,2})\b")


def normalize_district(district_raw: Optional[str]) -> Optional[str]:
    """The standard name of the district in a text, or None if there is none.

    The text is often a longer address, so names are searched anywhere in it.
    A name after "huyen" wins: Tan Phu Trung is a commune in Cu Chi and has
    nothing to do with Tan Phu District.
    """
    if not district_raw or not district_raw.strip():
        return None
    text = strip_accents(district_raw).lower()
    for token, name in _HUYEN.items():
        if re.search(rf"\bhuyen\s+{token}\b", text):
            return f"Huyện {name}"
    if any(p.search(text) for p in _THU_DUC_PATTERNS):
        return "Thành phố Thủ Đức"
    match = _NUMBERED_QUAN_RE.search(text)
    if match and match.group(1) in _KNOWN_NUMBERED:
        return f"Quận {match.group(1)}"
    for names, kind in ((_NAMED_QUAN, "Quận"), (_HUYEN, "Huyện")):
        for token, name in names.items():
            if token in text:
                return f"{kind} {name}"
    return None
