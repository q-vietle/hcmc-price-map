"""Unit tests for the standard district names. No DB,
no network -- see src/geospatial/address_crosswalk.py's docstring for
why this is a text crosswalk, not a GIS polygon crosswalk.
"""

import pytest

from src.geospatial.address_crosswalk import normalize_district


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Quận 7", "Quận 7"),
        ("Quận 7, TPHCM", "Quận 7"),
        ("Quận 7, TP.HCM", "Quận 7"),
        ("Quận 07", "Quận 7"),
        ("Q.7", "Quận 7"),
        ("Quận 12 (cũ)", "Quận 12"),
        ("Quận 12 cũ", "Quận 12"),
        ("quận 10", "Quận 10"),
        ("Quận 1, Tp Hồ Chí Minh", "Quận 1"),
    ],
)
def test_normalize_numbered_district(raw, expected):
    assert normalize_district(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Quận Bình Thạnh", "Quận Bình Thạnh"),
        ("Quận Bình Thạnh, TPHCM", "Quận Bình Thạnh"),
        ("Bình Thạnh", "Quận Bình Thạnh"),
        ("Q.Tân Phú", "Quận Tân Phú"),
        ("Tân Phú", "Quận Tân Phú"),
        ("Quận Tân Bình (cũ)", "Quận Tân Bình"),
        ("Q.Bình Tân", "Quận Bình Tân"),
    ],
)
def test_normalize_named_quan(raw, expected):
    assert normalize_district(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Huyện Củ Chi", "Huyện Củ Chi"),
        ("Huyện Củ Chi, TP.HCM", "Huyện Củ Chi"),
        ("Xã An Phú, Huyện Củ Chi, TP.HCM", "Huyện Củ Chi"),
        ("Thị trấn Củ Chi, Huyện Củ Chi", "Huyện Củ Chi"),
        ("Huyện Bình Chánh, Tp Hồ Chí Minh", "Huyện Bình Chánh"),
        ("Xã Bình Khánh, Huyện Cần Giờ, TP.HCM", "Huyện Cần Giờ"),
        ("Xã Vĩnh Lộc A, Huyện Bình Chánh, Tp Hồ Chí Minh", "Huyện Bình Chánh"),
    ],
)
def test_normalize_huyen(raw, expected):
    assert normalize_district(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "Quận 2",
        "Q2 (TP. Thủ Đức)",
        "Q.2 cũ",
        "Quận 9, TP.HCM",
        "Quận Thủ Đức (TP. Thủ Đức)",
        "thủ đức",
        "TP. Thủ Đức - Quận 2, TP.HCM",
        "TP. Thủ Đức - Quận 9",
        "Phường An Phú, TP. Thủ Đức - Quận 2, TP.HCM",
    ],
)
def test_pre_merger_units_all_map_to_thu_duc(raw):
    # 2021 administrative merger (Nghi quyet 1111/NQ-UBTVQH14) folded
    # Quan 2, Quan 9 and Quan Thu Duc into one unit -- see module
    # docstring for why this crosswalk version always unifies them.
    assert normalize_district(raw) == "Thành phố Thủ Đức"


@pytest.mark.parametrize(
    "raw",
    [None, "", "   ", "TP.HCM", "P Cát Lái mới", "phường Tam Bình, TP.HCM", "Xã Vĩnh Lộc B"],
)
def test_returns_none_rather_than_guess_when_no_district_token_present(raw):
    # These genuinely contain no district-level information at all --
    # returning None (not a guess) is the correct, honest outcome.
    assert normalize_district(raw) is None


def test_invalid_numbered_district_is_not_guessed():
    assert normalize_district("Quận 99") is None


def test_a_commune_named_like_a_district_does_not_change_the_district():
    assert normalize_district("Xã Tân Phú Trung, Huyện Củ Chi, TP.HCM") == "Huyện Củ Chi"
    assert normalize_district("Quận Tân Phú, TPHCM") == "Quận Tân Phú"
