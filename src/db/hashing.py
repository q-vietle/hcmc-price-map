"""Content hashing for idempotent ingestion.

Deliberately hashes only the fields that represent the listing's actual
content (title/description/price/area/location text) -- NOT
retrieved_at or listing_id, so re-scraping the same, unchanged page on
a later run produces the same hash and is recognized as "nothing
changed" rather than treated as new content needing re-extraction.
"""

from __future__ import annotations

import hashlib

from src.schemas import RawListing


def compute_content_hash(raw: RawListing) -> str:
    parts = [
        raw.title_raw or "",
        raw.description_raw or "",
        raw.price_text_raw or "",
        raw.area_text_raw or "",
        raw.location_text_raw or "",
    ]
    canonical = "\x1f".join(parts)  # unit separator: won't collide with real listing text
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
