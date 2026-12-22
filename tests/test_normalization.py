import pytest

from src.normalization import (
    compute_price_per_m2,
    is_price_per_sqm,
    mentions_monthly_rent_price,
    parse_area_m2,
    parse_price_text,
    parse_vnd_amount,
    strip_accents,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("tỷ", "ty"),
        ("triệu", "trieu"),
        ("Phường", "Phuong"),
        ("Quận", "Quan"),
        ("Đường", "Duong"),
        ("m²", "m2"),
        ("plain ascii", "plain ascii"),
    ],
)
def test_strip_accents(text, expected):
    assert strip_accents(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("5 tỷ", 5_000_000_000),
        ("5.2 tỷ", 5_200_000_000),
        ("5,2 tỷ", 5_200_000_000),
        ("850 triệu", 850_000_000),
        ("5 tỷ 200 triệu", 5_200_000_000),
        ("1,5 tỷ", 1_500_000_000),
        (" 2 ty ", 2_000_000_000),  # ASCII fallback (no diacritics)
        ("3500000000 dong", 3_500_000_000),  # bare digits need a currency word
        ("3.500.000.000 dong", 3_500_000_000),
        ("3,500,000,000 VND", 3_500_000_000),
    ],
)
def test_parse_vnd_amount_valid(text, expected):
    assert parse_vnd_amount(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Da coc 50 trieu, gia ban 3.5 ty",
        "Gia ban 3.5 ty, da coc 50 trieu",
    ],
)
def test_parse_vnd_amount_priority_beats_text_position(text):
    # Documented, intentional behavior: when a price text names more than
    # one currency figure, the pattern with the highest priority (ty combo
    # > trieu-only > dong/vnd-suffixed) wins -- regardless of which figure
    # appears first in the string. Both orderings here resolve to the "ty"
    # figure, not whichever number reads first.
    assert parse_vnd_amount(text) == 3_500_000_000


@pytest.mark.parametrize(
    "text",
    [
        "Thỏa thuận",
        "Thương lượng",
        "Liên hệ",
        "",
        None,
        "xin chao",
        "abc123",
        # no currency unit attached -> never treated as a price, no matter
        # how price-like the number looks
        "3500000000",
        "3.500.000.000",
        # a phone number should never be misread as a price
        "Gọi 0909123456 để biết thêm chi tiết",
        "0987654321",
        # unlisted "no price" phrasing: there's simply no unit-anchored
        # number here, so no keyword list is needed to catch it
        "Giá đang cập nhật, ID tin 123456",
        # implausibly large for a single land parcel, even with a currency
        # word attached -- likely a data entry error, not a real price
        "9999999999999 dong",
        # the plausibility bound also applies to "ty"/"trieu" word
        # patterns, not just the digit-suffixed dong/vnd pattern -- a
        # real case had a page's own price widget read
        # "650 ty" while the same page's title/description both said
        # "65 ty" (confirmed a site-side data-entry error via the cached
        # HTML, not a scraper bug). 650 ty exceeds the 500 ty bound.
        "650 ty",
        "999999 trieu",
    ],
)
def test_parse_vnd_amount_none(text):
    assert parse_vnd_amount(text) is None


def test_parse_price_text_per_sqm_flag():
    parsed = parse_price_text("120 triệu/m2")
    assert parsed.amount_vnd == 120_000_000
    assert parsed.is_per_sqm is True


def test_parse_price_text_total_price():
    parsed = parse_price_text("5 tỷ")
    assert parsed.amount_vnd == 5_000_000_000
    assert parsed.is_per_sqm is False


def test_is_price_per_sqm():
    assert is_price_per_sqm("120 triệu/m2") is True
    assert is_price_per_sqm("5 tỷ") is False


@pytest.mark.parametrize(
    "text,expected",
    [
        ("100m2", 100.0),
        ("100 m2", 100.0),
        ("100.5 m2", 100.5),
        ("100 m²", 100.0),
        ("5x20m", 100.0),
        ("5 x 20", 100.0),
        ("5,5x20m", 110.0),
        # '.' as a thousands separator, not a decimal point -- a real bug
        # found against muaban.net listings, where "2.000 m²" (2000 m2)
        # was silently parsed as 2.0 m2, producing a 1000x-inflated
        # price/m2. Confirmed real cases: muaban_70893367 ("2.000 m²"),
        # muaban_70933035 ("1.700 m²").
        ("2.000 m²", 2000.0),
        ("1.700 m2", 1700.0),
        ("1.917 m²", 1917.0),
        # Thousands-grouped with a genuine decimal comma.
        ("3.554,3 m²", 3554.3),
    ],
)
def test_parse_area_m2_valid(text, expected):
    assert parse_area_m2(text) == expected


@pytest.mark.parametrize("text", ["", None, "dang cap nhat", "lien he"])
def test_parse_area_m2_none(text):
    assert parse_area_m2(text) is None


def test_compute_price_per_m2():
    assert compute_price_per_m2(5_000_000_000, 100) == 50_000_000
    assert compute_price_per_m2(None, 100) is None
    assert compute_price_per_m2(5_000_000_000, None) is None
    assert compute_price_per_m2(5_000_000_000, 0) is None
    assert compute_price_per_m2(5_000_000_000, -10) is None


@pytest.mark.parametrize(
    "text",
    [
        "Gia thue: 2.000 USD/thang (Net)",  # real case: mogi_22728673
        "Cho thue can ho 15 trieu/thang",
        "Gia 15trieu/thang, lien he ngay",
        "10 trieu moi thang",
    ],
)
def test_mentions_monthly_rent_price_true(text):
    assert mentions_monthly_rent_price(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Ban dat mat tien 5 ty",
        "phu hop o hoac dau tu cho thue",  # mentions renting out, no rate quoted
        "gia 3 ty, dien tich 100m2",
        "120 trieu/m2",  # per-m2, not per-month
        "",
        None,
    ],
)
def test_mentions_monthly_rent_price_false(text):
    assert mentions_monthly_rent_price(text) is False
