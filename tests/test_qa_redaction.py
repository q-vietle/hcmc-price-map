"""Contact details must not reach the committed QA sample. All numbers here are made up."""

import json

import pytest

from src.qa.gold_labels import write_sample_for_annotation
from src.qa.redaction import EMAIL_MARK, PHONE_MARK, matches_redacted, redact_contacts
from src.qa.sampling import SampleResult


@pytest.mark.parametrize("number", [
    "0912345678", "0912 345 678", "0912.345.678", "0912. 345. 678", "091-234-5678", "(0912) 345 678",
    "+84912345678", "+84 912 345 678", "028 3812 3456", "O9O.123.4O56", "0912 34 56 78",
    "091234****", "0912 345 xxx", "+1 555 010 0199", "(1) 555 010 0199",
])
def test_phone_formats_are_hidden(number):
    assert redact_contacts(f"Liên hệ: {number} gặp chủ nhà") == f"Liên hệ: {PHONE_MARK} gặp chủ nhà"


def test_number_glued_to_text_link_and_encrypted_copy_are_hidden():
    assert redact_contacts("LH0912345678") == f"LH{PHONE_MARK}"
    assert redact_contacts("https://zalo.me/84912345678") == f"https://zalo.me/{PHONE_MARK}"
    assert redact_contacts('<span data-phone-enc="aB3+x/9Z"><span>091234****</span>') == (
        f'<span data-phone-enc="{PHONE_MARK}"><span>{PHONE_MARK}</span>')


def test_email_is_hidden():
    assert redact_contacts("Email: seller.name@example.com.vn") == f"Email: {EMAIL_MARK}"


@pytest.mark.parametrize("text", [
    "Giá 5.350.000.000 đồng", "Giá: 9,7 tỷ/ 153 m2", "DT 5x20m, 100 m2, hẻm 0.5m", "Sổ hồng 2026-09-17",
    "Đường số 10, Quận 9", "10.7724, 106.6980", "Nhà 3PN 2WC 60m2", "38.600.000.000", None, "",
])
def test_prices_areas_dates_and_coordinates_are_kept(text):
    assert redact_contacts(text) == text


def test_matches_redacted_accepts_only_hidden_contacts():
    original = "Bán đất 100 m2. Liên hệ Anh An: 0912345678 để xem"
    assert matches_redacted(original, original)
    assert matches_redacted(original, redact_contacts(original))
    assert matches_redacted(original, "Bán đất 100 m2. Liên hệ Anh [name removed]: [phone removed] để xem")
    assert not matches_redacted(original.replace("100 m2", "120 m2"), redact_contacts(original))
    assert not matches_redacted(original + " gấp", redact_contacts(original))
    assert not matches_redacted("5 tỷ", "6 tỷ")
    assert matches_redacted(None, None) and not matches_redacted("có mô tả", None)


def test_written_sample_hides_contacts_and_keeps_the_rest(tmp_path):
    row = dict(listing_id="L1", source="mogi_vn", title_raw="Bán nhà LH 0912345678",
               description_raw="Giá 5 tỷ, seller@example.com", price_text_raw="5 tỷ", validation_flags=[])
    path = tmp_path / "sample.jsonl"
    write_sample_for_annotation(SampleResult(dev=[row], audit=[], requested_n=1), path)
    context = json.loads(path.read_text(encoding="utf-8"))["_context"]
    assert context["title_raw"] == f"Bán nhà LH {PHONE_MARK}"
    assert context["description_raw"] == f"Giá 5 tỷ, {EMAIL_MARK}"
    assert context["price_text_raw"] == "5 tỷ"
    assert row["title_raw"] == "Bán nhà LH 0912345678"  # the source row itself is not changed
