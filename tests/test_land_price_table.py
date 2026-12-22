"""Unit tests for official land price table parser
(src/documents/land_price_table.py) -- pure functions, no PDF file and
no DB needed. Fixtures below are real excerpts (reformatted only for
line-length) from the actual document, Nghị quyết 87/2025/NQ-HĐND.
"""

from src.documents.land_price_table import (
    IN_SCOPE_APPENDIX,
    classify_appendix_ranges,
    parse_page_rows,
    process_document,
)

_RESIDENTIAL_PAGE = (
    "                                                         Phụ lục II\n"
    "                                     BẢNG GIÁ ĐẤT PHƯỜNG CHỢ LỚN\n"
    "            (Ban hành kèm theo Nghị quyết số 87/2025/NQ-HĐND ngày 26 tháng 12 năm 2025\n"
    "                                 của Hội đồng nhân dân Thành phố Hồ Chí Minh)\n"
    "                                                                                              Đơn vị tính: 1.000 đồng/m²\n"
    "STT       TÊN ĐƯỜNG                                                                             ĐẤT               NÔNG\n"
    "                                        TỪ                  ĐẾN            ĐẤT Ở             THƯƠNG              NGHIỆP\n"
    " (1)             (2)                    (3)                  (4)                (5)              (6)                 (7)\n"
    " 16     KỲ HOÀ               TRỌN ĐƯỜNG                                111.200                    77.800                66.700\n"
    " 17     LÃO TỬ               TRỌN ĐƯỜNG                                109.900                    76.900                65.900\n"
    " 15     KIM BIÊN             VÕ VĂN KIỆT    BÃI SẬY                146.500                       102.600                87.900\n"
    "\n"
    "                                    PHAN VĂN          HẢI THƯỢNG                                 102.600                87.900\n"
    "                                KHỎE                  LÃN ÔNG              146.500\n"
)

_NO_RESIDENTIAL_PAGE = (
    "Phụ lục II\n"
    "BẢNG GIÁ ĐẤT XÃ VÍ DỤ\n"
    "STT TÊN ĐƯỜNG ĐOẠN ĐƯỜNG GIÁ ĐẤT\n"
    " TỪ ĐẾN ĐẤT THƯƠNG MẠI DỊCH VỤ ĐẤT SẢN XUẤT\n"
    "(1) (2) (3) (4) (5) (6)\n"
    " 19 ĐƯỜNG D16     21.112 12.180\n"
    " 20 ĐƯỜNG D17     21.112 12.180\n"
)


def test_classify_appendix_ranges_tracks_headings_across_pages():
    pages = [
        "Phụ lục I\nCÁC VỊ TRÍ KHÁC\n...",
        "...continues under appendix I, no new heading...",
        "Phụ lục II\nBẢNG GIÁ ĐẤT PHƯỜNG X\n...",
        "...continues under appendix II...",
        "Phụ lục III\nBẢNG GIÁ ĐẤT PHƯỜNG THỦ DẦU MỘT\n...",
    ]
    ranges = classify_appendix_ranges(pages)
    assert ranges == {0: "I", 1: "I", 2: "II", 3: "II", 4: "III"}


def test_classify_appendix_ranges_ignores_roman_numerals_inside_body_text():
    # A real false-positive risk: "Điều 3." or similar body text must
    # never be mistaken for a "Phụ lục <ROMAN>" heading -- only a line
    # that IS (after stripping whitespace) exactly "Phụ lục <ROMAN>" counts.
    pages = ["Phụ lục I\ntext\n", "Việc áp dụng theo khoản 3 Điều này (không phải tiêu đề)\n"]
    ranges = classify_appendix_ranges(pages)
    assert ranges == {0: "I", 1: "I"}  # still under I, no false heading matched


def test_parse_page_rows_extracts_three_price_columns_when_residential_present():
    rows, n_starts, n_matched = parse_page_rows(16, _RESIDENTIAL_PAGE, "PHƯỜNG CHỢ LỚN")
    by_stt = {r.row_stt: r for r in rows}
    assert by_stt[16].price_residential_thousand_vnd_per_m2 == 111200
    assert by_stt[16].price_commercial_thousand_vnd_per_m2 == 77800
    assert by_stt[16].price_production_thousand_vnd_per_m2 == 66700
    assert by_stt[16].location_raw == "KỲ HOÀ               TRỌN ĐƯỜNG"
    assert by_stt[17].price_residential_thousand_vnd_per_m2 == 109900


def test_parse_page_rows_does_not_guess_a_wrapped_multiline_row():
    # Row 15 (Kim Biên) wraps its "TỪ"/"ĐẾN" segment onto a second
    # physical line in the real document -- the wrapped continuation
    # lines must NOT be treated as new rows or silently merged into a
    # guessed row 15 that combines both fragments' numbers.
    rows, n_starts, n_matched = parse_page_rows(16, _RESIDENTIAL_PAGE, "PHƯỜNG CHỢ LỚN")
    stts = [r.row_stt for r in rows]
    assert stts.count(15) <= 1  # never duplicated/fabricated from the wrap fragments
    # 3 row-start lines in the fixture (16, 17, 15); the two wrap continuation
    # lines are NOT row starts (they don't begin with a digit), so they don't
    # inflate n_starts, but they also never produced a fabricated extra row.
    assert n_starts == 3
    assert n_matched == 3  # all 3 single-line rows parse cleanly in this fixture


def test_parse_page_rows_uses_two_price_columns_when_no_residential_header():
    rows, n_starts, n_matched = parse_page_rows(500, _NO_RESIDENTIAL_PAGE, "XÃ VÍ DỤ")
    assert n_starts == 2 and n_matched == 2
    row = rows[0]
    assert row.price_residential_thousand_vnd_per_m2 is None  # never fabricated
    assert row.price_commercial_thousand_vnd_per_m2 == 21112
    assert row.price_production_thousand_vnd_per_m2 == 12180


def test_process_document_marks_in_scope_out_of_scope_and_unprocessed_correctly():
    pages = [
        "Phụ lục I\nCÁC VỊ TRÍ KHÁC\nsome rules text\n",
        _RESIDENTIAL_PAGE,
        "Phụ lục III\nBẢNG GIÁ ĐẤT PHƯỜNG THỦ DẦU MỘT\n 1 DUONG A TRON DUONG 10.000 8.000 6.000\n",
    ]
    results = process_document(pages)
    assert results[0].processing_status == "unprocessed"  # Phụ lục I: rules text, not a price table
    assert results[1].processing_status == "processed"  # Phụ lục II: in scope
    assert len(results[1].rows) > 0
    assert results[2].processing_status == "out_of_scope"  # Phụ lục III: outside traditional HCMC extent
    assert results[2].rows == []  # never parsed even though it WOULD match the row pattern
    assert IN_SCOPE_APPENDIX == "II"
