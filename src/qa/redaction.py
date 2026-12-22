"""Hides sellers' contact details before listing text is written to a
file that leaves the database.

Listing descriptions routinely contain the seller's phone number or
email. The database and data/raw/ keep the original text; the QA sample
under docs/qa/ may be shared, so it must not.

People's names are NOT detected: in this data they look the same as
street and ward names. Check a new sample for them by eye.
"""

from __future__ import annotations

import re
from typing import Optional

PHONE_MARK = "[phone removed]"
EMAIL_MARK = "[email removed]"

# Separators sellers put between digits: "0909.123.456", "(0909) 123 456", keycap emoji.
_SEP = r"[ .\-()_\u00a0\u00b7\u2022\u200b\ufe0f\u20e3]{0,4}"
_DIGIT = r"[\dOo]"  # the letter O typed in place of a zero
_START = r"(?<!\d)(?<!\d[.,])"

_PATTERNS = (
    # muaban.net keeps an encrypted copy of the number in this attribute.
    (re.compile(r'(?<=data-phone-enc=")[^"]+(?=")'), PHONE_MARK),
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), EMAIL_MARK),
    (re.compile(r"(?<=zalo\.me/)\+?\d{9,12}"), PHONE_MARK),
    # Partly hidden: "090912****", "0909 123 xxx"
    (re.compile(rf"{_START}(?:\+84|0){_SEP}[2-9]{_SEP}(?:\d{_SEP}){{3,7}}(?:[xX*][ .\-]?){{2,6}}[xX*]"), PHONE_MARK),
    # Vietnamese mobile (10 digits) and landline (11 digits), or +84 in place of the first 0
    (re.compile(rf"(?:{_START}(?:\((?=[+\d]{{2,5}}\)))?(?:\+84|0)|(?<!\w)[Oo]){_SEP}[2-9]{_SEP}(?:{_DIGIT}{_SEP}){{7}}{_DIGIT}(?:{_SEP}\d)?(?!\d)"), PHONE_MARK),
    # Foreign numbers: "+1 555 010 0199", "(1) 555 010 0199"
    (re.compile(r"\+\d{1,3}[ .\-]?(?:\(?\d{1,4}\)?[ .\-]?){2,4}\d{3,4}(?!\d)"), PHONE_MARK),
    (re.compile(r"\(\d{1,3}\)[ .\-]?\d{3}[ .\-]?\d{3}[ .\-]?\d{4}(?!\d)"), PHONE_MARK),
)

# Every mark that can stand for hidden text. The bare "removed" forms and
# "[name removed]" come from the by-hand clean-up of the first sample.
_MARKS = re.compile(r'\[(?:phone|email|name) removed\]|(?<=data-phone-enc=")removed(?=")|(?<=#)removed(?=_)')
_MAX_HIDDEN = 300


def redact_contacts(text: Optional[str]) -> Optional[str]:
    """Replaces phone numbers and email addresses with a mark."""
    if not text:
        return text
    for pattern, mark in _PATTERNS:
        text = pattern.sub(mark, text)
    return text


def matches_redacted(original: Optional[str], redacted: Optional[str]) -> bool:
    """True if `redacted` is `original` with some contact details hidden.

    Everything outside the marks must be identical, so an edited listing
    is still noticed. Text without marks must match exactly.
    """
    original, redacted = original or "", redacted or ""
    if original == redacted:
        return True
    parts = _MARKS.split(redacted)
    if len(parts) == 1:
        return False
    pattern = rf"[\s\S]{{1,{_MAX_HIDDEN}}}?".join(re.escape(part) for part in parts)
    return re.fullmatch(pattern, original) is not None
