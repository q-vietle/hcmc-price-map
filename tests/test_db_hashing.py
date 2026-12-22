from datetime import datetime

from src.db.hashing import compute_content_hash
from src.schemas import RawListing


def _raw(**overrides) -> RawListing:
    defaults = dict(
        listing_id="L1",
        source="test",
        source_url="https://test.local/1",
        retrieved_at=datetime(2026, 1, 1),
        title_raw="Ban dat",
        description_raw="Dep",
        price_text_raw="5 ty",
        area_text_raw="100m2",
    )
    defaults.update(overrides)
    return RawListing(**defaults)


def test_same_content_produces_same_hash_even_with_different_retrieved_at():
    a = _raw(retrieved_at=datetime(2026, 1, 1))
    b = _raw(retrieved_at=datetime(2026, 6, 1))
    assert compute_content_hash(a) == compute_content_hash(b)


def test_same_content_produces_same_hash_even_with_different_listing_id():
    # listing_id is identity, not content -- a re-scrape under a
    # slightly different ID with identical text should still hash the same.
    a = _raw(listing_id="L1")
    b = _raw(listing_id="L2")
    assert compute_content_hash(a) == compute_content_hash(b)


def test_changed_content_produces_a_different_hash():
    a = _raw(price_text_raw="5 ty")
    b = _raw(price_text_raw="6 ty")
    assert compute_content_hash(a) != compute_content_hash(b)


def test_hash_is_a_hex_sha256_digest():
    h = compute_content_hash(_raw())
    assert len(h) == 64
    int(h, 16)  # raises if not valid hex
