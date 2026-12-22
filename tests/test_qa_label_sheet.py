import json

import pytest

pytest.importorskip("openpyxl")
from openpyxl import load_workbook

from src.qa.label_sheet import ANSWERS, SHEET, agrees, clean, draw, interval, make, score


def _row(i, **changes):
    return {
        "listing_id": f"test_{i}", "title_raw": f"Bán đất {i}", "description_raw": "Liên hệ: Anh Nam 0909 123 456",
        "price_text_raw": "5,35 tỷ", "area_text_raw": "100 m2", "location_text_raw": "Quận 12", "property_type": "land",
        "total_price_vnd": 5_350_000_000, "area_m2": 100.0, "street": "Đường Nguyễn Văn Quá", "ward": None, **changes,
    }


def test_text_shown_to_the_person_has_no_contact_details():
    shown = clean("Liên hệ: Anh Nam 0909 123 456 để xem nhà")
    assert "Nam" not in shown and "0909" not in shown and shown.endswith("để xem nhà")
    assert "Tùng" not in clean("LH: 0909 123 456 - Tùng/Zalo") and "Bon" not in clean("Mr Bon để xem nhà")
    assert clean("=1+1").startswith("'")


def test_draw_is_repeatable_and_leaves_out_earlier_labels():
    rows = [_row(i) for i in range(50)]
    a = draw(rows, 10, frozenset({"test_3"}))
    assert a == draw(rows[::-1], 10, frozenset({"test_3"}))
    assert len(a) == 10 and "test_3" not in {r["listing_id"] for r in a}


@pytest.mark.parametrize("field, person, system, expected", [
    ("total_price_vnd", 5.35, 5_350_000_000, True),
    ("total_price_vnd", "5,35", 5_350_000_000, True),
    ("total_price_vnd", 5.9, 5_350_000_000, False),
    ("area_m2", "100 m2", 100.0, True),
    ("street", "nguyen van qua", "Đường Nguyễn Văn Quá", True),
    ("ward", "Đa Phước", "Xã Đa Phước", True),
    ("ward", "Not stated", None, True),
    ("ward", "not stated", "Phường 5", False),
    ("ward", "5", None, False),
    ("property_type", "land", "land", True),
])
def test_agreement(field, person, system, expected):
    assert agrees(field, person, system) is expected


def test_interval_contains_the_share():
    low, high = interval(90, 100)
    assert low < 0.9 < high and high - low < 0.13


def test_make_fill_in_and_score(tmp_path):
    make([_row(1), _row(2, area_m2=80.0), _row(3)], tmp_path)
    with pytest.raises(SystemExit):  # a filled-in sheet is never overwritten
        make([_row(1)], tmp_path)
    book = load_workbook(tmp_path / SHEET)
    ws = book["Listings"]
    head = [c.value for c in ws[1]]
    for r in (2, 3):
        ws.cell(r, head.index("Area (m2)") + 1, 100)
        ws.cell(r, head.index("Ward") + 1, "not stated")
    book.save(tmp_path / SHEET)

    result = score(tmp_path)
    assert result["fields"]["area_m2"]["right"] == 1 and result["fields"]["area_m2"]["labelled"] == 2
    assert result["fields"]["ward"]["share"] == 1.0
    assert "street" not in result["fields"]  # nothing filled in, so nothing reported
    assert [w["no"] for w in result["wrong"]] == [2]
    assert json.loads((tmp_path / ANSWERS).read_text(encoding="utf-8"))[0]["listing_id"] == "test_1"
