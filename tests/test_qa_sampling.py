from src.qa.sampling import difficulty_tags, select_stratified_sample


def _row(**overrides) -> dict:
    defaults = dict(
        listing_id="L1", source="mogi_vn", property_type="land", transaction_type="sale",
        total_price_vnd=5_000_000_000, area_m2=100.0, area_basis="parcel", legal_status=None,
        title_raw="Ban dat gia re", description_raw="Mo ta binh thuong",
        price_text_raw="5 ty", location_text_raw="Duong ABC, Quan 1",
        validation_flags=[],
    )
    defaults.update(overrides)
    return defaults


def test_difficulty_tags_flags_missing_price():
    assert "missing_price" in difficulty_tags(_row(validation_flags=["missing_price"]))


def test_difficulty_tags_flags_rent_adjacent_text():
    row = _row(description_raw="Ban gap, phu hop o hoac cho thue lai.")
    assert "rent_adjacent_or_ambiguous_transaction" in difficulty_tags(row)


def test_difficulty_tags_flags_ambiguous_transaction_type():
    assert "rent_adjacent_or_ambiguous_transaction" in difficulty_tags(_row(transaction_type=None))


def test_difficulty_tags_flags_deposit_price():
    row = _row(description_raw="Can ban gap, dat coc truoc 500 trieu.")
    assert "deposit_price_mentioned" in difficulty_tags(row)


def test_difficulty_tags_flags_landmark_address():
    row = _row(location_text_raw="Gan truong hoc, Quan 9")
    assert "landmark_address" in difficulty_tags(row)


def test_difficulty_tags_flags_legal_status_ambiguous():
    row = _row(description_raw="Dat dang cho so, chua co so rieng.")
    assert "legal_status_ambiguous" in difficulty_tags(row)


def test_difficulty_tags_flags_unknown_area_basis():
    assert "area_basis_unknown" in difficulty_tags(_row(area_basis=None))
    assert "area_basis_unknown" in difficulty_tags(_row(area_basis="unknown"))


def test_difficulty_tags_empty_for_clean_listing():
    assert difficulty_tags(_row()) == []


def test_select_stratified_sample_never_pads_with_synthetic_when_short():
    rows = [_row(listing_id=f"L{i}") for i in range(5)]
    result = select_stratified_sample(rows, target_n=100)

    assert result.total == 5  # not padded up to 100
    assert result.shortfall_reason is not None
    assert "5" in result.shortfall_reason


def test_select_stratified_sample_splits_dev_and_audit():
    rows = [_row(listing_id=f"L{i}") for i in range(20)]
    result = select_stratified_sample(rows, target_n=20, audit_fraction=0.4)

    assert result.total == 20
    assert len(result.audit) == 8  # round(20 * 0.4)
    assert len(result.dev) == 12
    # no listing appears in both splits
    dev_ids = {r["listing_id"] for r in result.dev}
    audit_ids = {r["listing_id"] for r in result.audit}
    assert dev_ids.isdisjoint(audit_ids)


def test_select_stratified_sample_prioritizes_difficulty_tagged_rows():
    # One stratum, 10 rows: only 2 are difficulty-tagged. Requesting a
    # smaller sample than the stratum size must still surface both
    # tagged rows rather than risk losing them to a plain random draw.
    clean_rows = [_row(listing_id=f"clean{i}") for i in range(8)]
    hard_rows = [
        _row(listing_id="hard1", validation_flags=["missing_price"]),
        _row(listing_id="hard2", transaction_type=None),
    ]
    result = select_stratified_sample(clean_rows + hard_rows, target_n=3)

    selected_ids = {r["listing_id"] for r in result.dev + result.audit}
    assert "hard1" in selected_ids
    assert "hard2" in selected_ids


def test_select_stratified_sample_covers_multiple_strata():
    land_rows = [_row(listing_id=f"land{i}", property_type="land") for i in range(10)]
    apartment_rows = [_row(listing_id=f"apt{i}", property_type="apartment", source="muaban_net") for i in range(10)]
    result = select_stratified_sample(land_rows + apartment_rows, target_n=10)

    selected = result.dev + result.audit
    assert any(r["property_type"] == "land" for r in selected)
    assert any(r["property_type"] == "apartment" for r in selected)
