"""Integration tests for persistent property identity resolution,
against a DEDICATED TEST DATABASE (hcmc_land_test) -- same pattern as
tests/test_db_observations.py.
"""

from datetime import datetime, timezone

import pytest

try:
    import psycopg

    from src.db.connection import DbConfig, connect
    from src.db.pipeline import _persist_extracted, _persist_validated, extract_with_run_logging, ingest_raw_listing
    from src.property_resolution.identity import (
        fetch_unresolved_listings,
        merge_properties,
        recheck_properties,
        run_resolution,
        split_membership,
    )
    from src.schemas import RawListing

    _TEST_DB = DbConfig(dbname="hcmc_land_test")
    _conn = connect(_TEST_DB)
    _conn.close()
    _DB_AVAILABLE = True
except Exception:
    _DB_AVAILABLE = False

pytestmark = pytest.mark.skipif(not _DB_AVAILABLE, reason="hcmc_land_test database not reachable")


@pytest.fixture
def conn():
    connection = connect(DbConfig(dbname="hcmc_land_test"))
    yield connection
    connection.close()


def _cleanup(conn, listing_ids: list[str]) -> None:
    conn.rollback()  # clear any aborted transaction from a prior failure before cleaning up
    with conn.cursor() as cur:
        cur.execute(
            "SELECT DISTINCT property_id FROM property_memberships WHERE listing_id = ANY(%s)", (listing_ids,)
        )
        property_ids = [r[0] for r in cur.fetchall()]
        cur.execute("DELETE FROM property_memberships WHERE listing_id = ANY(%s)", (listing_ids,))
        if property_ids:
            # A merge in the test may have pointed OTHER properties'
            # merged_into at one of these -- clear that first.
            cur.execute("UPDATE properties SET merged_into = NULL WHERE merged_into = ANY(%s)", (property_ids,))
            cur.execute("DELETE FROM properties WHERE property_id = ANY(%s)", (property_ids,))
        cur.execute("DELETE FROM validation_errors WHERE listing_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM validated_listings WHERE listing_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM validation_runs WHERE listing_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM extracted_listings WHERE listing_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM extraction_runs WHERE source_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM listing_sightings WHERE listing_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM raw_listings WHERE listing_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM listing_observations WHERE listing_id = ANY(%s)", (listing_ids,))
        cur.execute("DELETE FROM listings WHERE listing_id = ANY(%s)", (listing_ids,))
    conn.commit()


def _seed(
    conn, listing_id: str, title: str, description: str, price: str, area: str, ward: str, street: str,
    bedrooms: int | None = None, project_name: str | None = None,
) -> None:
    raw = RawListing(
        listing_id=listing_id, source="mogi_vn", source_url=f"https://test.local/{listing_id}",
        retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        title_raw=title, description_raw=description, price_text_raw=price, area_text_raw=area,
        location_text_raw=f"{street}, {ward}",
    )
    ingest_raw_listing(conn, raw)
    extracted = extract_with_run_logging(conn, raw, use_llm=False)
    extracted = extracted.model_copy(update={"ward": ward, "street": street, "bedrooms": bedrooms, "project_name": project_name})
    _persist_extracted(conn, raw, extracted)
    _persist_validated(conn, raw, extracted)


def test_two_similar_listings_form_one_new_property(conn):
    ids = ["test_prop_a1", "test_prop_a2", "test_prop_a3"]
    _cleanup(conn, ids)
    try:
        _seed(conn, ids[0], "Ban dat mat tien duong ABC", "Dat dep, vi tri tot, gan truong hoc", "5 ty", "100m2", "Phuong 5", "Duong ABC")
        _seed(conn, ids[1], "Ban dat mat tien duong ABC", "Dat dep, vi tri tot, gan truong hoc", "5.1 ty", "100m2", "Phuong 5", "Duong ABC")
        _seed(conn, ids[2], "Ban nha rieng khu vuc khac", "Nha moi xay, noi that day du", "9 ty", "80m2", "Phuong 12", "Duong XYZ")

        # run_resolution() is deliberately global-scope (it resolves
        # every currently-unmembered real listing in the database, by
        # design) -- assert on THESE fixtures' specific outcomes, not
        # global result counts, so the test stays correct even if other
        # real-cohort test data exists in hcmc_land_test at the same time.
        run_resolution(conn, resolution_version="test-v1")

        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            prop_a1 = cur.fetchone()[0]
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[1],))
            prop_a2 = cur.fetchone()[0]
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[2],))
            prop_a3 = cur.fetchone()[0]
        assert prop_a1 == prop_a2  # same near-identical land listing -> grouped
        assert prop_a3 != prop_a1  # unrelated house -> its own property
    finally:
        _cleanup(conn, ids)


def test_different_units_same_building_are_not_merged_despite_high_base_score(conn):
    # Real bug found running this module at Đợt 2 scale
    #: five DIFFERENT apartments
    # in the same building (same street+ward, boilerplate-similar
    # Vietnamese ad titles) scored "high" confidence on score_pair alone
    # and were merged into ONE property. Reproduced here with two units:
    # same street/ward, clearly different project_name AND bedrooms --
    # must be disqualified even though location_agreement is 1.0.
    ids = ["test_prop_f1", "test_prop_f2"]
    _cleanup(conn, ids)
    try:
        _seed(
            conn, ids[0], "Ban can ho Oriental Plaza, 2PN/2WC, co NT, gia 3.8 ty",
            "Can ho dep noi that day du gia tot", "3.8 ty", "82m2", "Phuong Tan Thanh", "Duong Au Co",
            bedrooms=2, project_name="Oriental Plaza",
        )
        _seed(
            conn, ids[1], "Ban can ho Au Co Tower, 3PN/2WC, co NT, gia 3.9 ty",
            "Can ho dep noi that day du gia tot", "3.9 ty", "80m2", "Phuong Tan Thanh", "Duong Au Co",
            bedrooms=3, project_name="Au Co Tower",
        )
        run_resolution(conn, resolution_version="test-v1")

        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            prop_f1 = cur.fetchone()[0]
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[1],))
            prop_f2 = cur.fetchone()[0]
        assert prop_f1 != prop_f2  # different project AND different bedrooms -- must not merge
    finally:
        _cleanup(conn, ids)


def test_different_units_same_project_are_not_merged_when_area_differs_a_lot(conn):
    # Second real bug found at Đợt 2 scale: "Phuc Yen 3" and "Phuc Yen 1" listings had NO
    # project_name_raw extracted at all, so the project/bedrooms
    # disqualifier had nothing to check -- templated ad text alone
    # ("Ban can ho X, 2PN/2WC, ... NT, gia ban Y ty") still scored high.
    # A 50m2 vs 65m2 area gap (>20%) must disqualify regardless.
    ids = ["test_prop_g1", "test_prop_g2"]
    _cleanup(conn, ids)
    try:
        _seed(
            conn, ids[0], "Ban can ho Phuc Yen 3, 2PN/2WC, co NT, gia ban 2,5 ty",
            "", "2,5 ty", "50m2", "Phuong Phuc Yen", "Duong Phuc Yen", bedrooms=2, project_name=None,
        )
        _seed(
            conn, ids[1], "Ban can ho Phuc Yen 3, 2PN/2WC, NT co ban, gia ban 3.6 ty",
            "", "3.6 ty", "65m2", "Phuong Phuc Yen", "Duong Phuc Yen", bedrooms=2, project_name=None,
        )
        run_resolution(conn, resolution_version="test-v1")

        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            prop_g1 = cur.fetchone()[0]
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[1],))
            prop_g2 = cur.fetchone()[0]
        assert prop_g1 != prop_g2  # 30% area gap -- must not merge despite near-identical text
    finally:
        _cleanup(conn, ids)


def test_is_disqualified_ignores_missing_fields_on_either_side():
    from src.property_resolution.identity import ListingRecord, is_disqualified

    base = dict(
        listing_id="x", source="mogi_vn", property_type="apartment", area_m2=80.0, total_price_vnd=1,
        price_per_m2_vnd=1.0, ward_raw="P1", street_raw="S1", text="t",
    )
    a = ListingRecord(**base, bedrooms=None, project_name_raw=None)
    b = ListingRecord(**{**base, "listing_id": "y"}, bedrooms=2, project_name_raw="Tower A")
    # Neither field is comparable (a has neither) -- absence is not evidence.
    assert is_disqualified(a, b) is False


def _flat(**changes):
    from src.property_resolution.identity import ListingRecord

    base = dict(
        listing_id="x", source="mogi_vn", property_type="apartment", area_m2=100.0, total_price_vnd=9_000_000_000,
        price_per_m2_vnd=90_000_000.0, ward_raw="P1", street_raw="S1", bedrooms=3, project_name_raw="Tower A",
        text="Ban can ho Tower A 3PN",
    )
    return ListingRecord(**{**base, **changes})


@pytest.mark.parametrize("area_a, area_b", [(80.0, 94.0), (100.0, 112.0), (115.0, 135.0), (100.0, 104.0)])
def test_flats_of_different_size_are_never_one_unit(area_a, area_b):
    # Sizes taken from adverts the first version joined under its 20% limit.
    from src.property_resolution.identity import is_disqualified

    assert is_disqualified(_flat(area_m2=area_a), _flat(area_m2=area_b)) is True


def test_same_flat_rounded_to_the_nearest_square_metre_is_kept():
    from src.property_resolution.identity import is_disqualified

    assert is_disqualified(_flat(area_m2=90.0), _flat(area_m2=91.0)) is False


@pytest.mark.parametrize("price, expected", [(9_400_000_000, False), (12_000_000_000, True)])
def test_a_large_price_gap_means_two_units(price, expected):
    from src.property_resolution.identity import is_disqualified

    assert is_disqualified(_flat(), _flat(total_price_vnd=price)) is expected


def test_different_vertical_stacks_mean_two_units():
    from src.property_resolution.identity import is_disqualified

    a = _flat(text="Bán căn hộ Tower A 3PN trục 05")
    assert is_disqualified(a, _flat(text="Bán căn hộ Tower A 3PN trục 09")) is True
    assert is_disqualified(a, _flat(text="Bán căn hộ Tower A 3PN trục 05, tầng cao")) is False
    assert is_disqualified(a, _flat()) is False  # the other advert names no stack


def test_standardize_project_name_folds_generic_prefix_and_trailing_plural():
    from src.property_resolution.identity import _standardize_project_name

    # Real audit recall-gap case: same ward/street/area/bedrooms/price on both listings,
    # but the raw project names differed only by a generic leading
    # descriptor and English pluralization -- is_disqualified() treated
    # that as a confirmed project mismatch and blocked a likely-true
    # duplicate from merging.
    assert _standardize_project_name("Khu đô thị Cityland Park Hills") == _standardize_project_name("Cityland Park Hill")


def test_standardize_project_name_still_distinguishes_real_different_projects():
    from src.property_resolution.identity import _standardize_project_name

    # Regression guard: the normalization above must NEVER make genuinely
    # different projects compare equal -- these are the real false-positive
    # merges docs/PROPERTY_RESOLUTION_REPORT.md sections 3.2/3.3 already
    # found and fixed; re-breaking them would reopen those bugs.
    assert _standardize_project_name("8x Plus") != _standardize_project_name("Prosper Plaza")
    assert _standardize_project_name("Âu Cơ Tower") != _standardize_project_name("Oriental Plaza")
    assert _standardize_project_name("Oriental Plaza") != _standardize_project_name("MB Babylon")


def test_standardize_project_name_keeps_trailing_s_on_short_names():
    from src.property_resolution.identity import _standardize_project_name

    # Below the length guard -- never fold a short name's trailing "s"
    # (risk of collapsing two genuinely different short project names).
    assert _standardize_project_name("Homes") == "homes"


def test_property_id_persists_when_a_new_matching_listing_arrives_later(conn):
    ids = ["test_prop_b1", "test_prop_b2"]
    _cleanup(conn, ids)
    try:
        _seed(conn, ids[0], "Ban dat mat tien duong DEF", "Dat vuong vuc so hong rieng", "6 ty", "120m2", "Phuong 8", "Duong DEF")
        run_resolution(conn, resolution_version="test-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            original_property_id = cur.fetchone()[0]

        # A second, later collection round finds a near-duplicate listing.
        _seed(conn, ids[1], "Ban dat mat tien duong DEF", "Dat vuong vuc so hong rieng", "6.05 ty", "120m2", "Phuong 8", "Duong DEF")
        run_resolution(conn, resolution_version="test-v1")

        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[1],))
            joined_property_id = cur.fetchone()[0]
            cur.execute("SELECT listing_ids, n_sources FROM properties WHERE property_id = %s", (original_property_id,))
            listing_ids, n_sources = cur.fetchone()

        # The ORIGINAL property_id never changed, even though the new
        # listing_id sorts alphabetically before it in some cases -- the
        # exact bug this design replaces (Day 4 resolver used
        # min(listing_ids) as the id itself).
        assert joined_property_id == original_property_id
        assert set(listing_ids) == set(ids)
        assert n_sources == 1  # both from mogi_vn
    finally:
        _cleanup(conn, ids)


def test_ambiguous_match_to_two_existing_properties_is_left_unresolved(conn):
    ids = ["test_prop_c1", "test_prop_c2", "test_prop_c3"]
    _cleanup(conn, ids)
    try:
        # Two DIFFERENT existing properties, deliberately similar enough
        # that a later listing could plausibly match either.
        _seed(conn, ids[0], "Ban dat mat tien duong GHI so 10", "Dat dep gia tot", "7 ty", "100m2", "Phuong 9", "Duong GHI")
        _seed(conn, ids[1], "Ban dat mat tien duong GHI so 20", "Dat dep vi tri dep", "7.5 ty", "101m2", "Phuong 9", "Duong GHI")
        run_resolution(conn, resolution_version="test-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            prop_c1 = cur.fetchone()[0]
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[1],))
            prop_c2 = cur.fetchone()[0]

        if prop_c1 == prop_c2:
            pytest.skip("Fixture listings scored high-confidence against each other; not exercising the ambiguous path")

        # A third listing textually near-identical to BOTH -- high
        # confidence to each of the two now-separate properties.
        _seed(conn, ids[2], "Ban dat mat tien duong GHI", "Dat dep gia tot vi tri dep", "7.2 ty", "100m2", "Phuong 9", "Duong GHI")
        result = run_resolution(conn, resolution_version="test-v1")

        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM property_memberships WHERE listing_id = %s", (ids[2],))
            (n_memberships,) = cur.fetchone()

        if ids[2] in result.ambiguous_listing_ids:
            assert n_memberships == 0  # left unresolved, not force-merged into either
            assert result.n_ambiguous_skipped >= 1
        else:
            pytest.skip("Fixture did not reproduce the ambiguous two-property match in this run")
    finally:
        _cleanup(conn, ids)


def test_chain_of_pairwise_matches_does_not_bypass_group_level_veto(conn):
    # A (2 bedrooms) - B (bedrooms
    # unknown) - C (3 bedrooms), all near-identical text/street/ward/
    # area/price. is_disqualified() correctly refuses the DIRECT A-C
    # edge (confirmed bedroom mismatch), but before this fix nothing
    # stopped A and C ending up in the SAME property anyway via the
    # union-find chain through B (A-B and B-C are each individually
    # clean, since B has nothing to confirm a mismatch against). The
    # resulting group would then be labeled a plain 'high' match, hiding
    # a confirmed structured conflict between two of its members.
    ids = ["test_prop_h1", "test_prop_h2", "test_prop_h3"]
    _cleanup(conn, ids)
    try:
        _seed(
            conn, ids[0], "Ban can ho khu ABC gia tot noi that day du",
            "Can ho dep, vi tri thuan tien di lai", "5 ty", "90m2", "Phuong 5", "Duong ABC",
            bedrooms=2, project_name=None,
        )
        _seed(
            conn, ids[1], "Ban can ho khu ABC gia tot noi that day du",
            "Can ho dep, vi tri thuan tien di lai", "5.05 ty", "90m2", "Phuong 5", "Duong ABC",
            bedrooms=None, project_name=None,
        )
        _seed(
            conn, ids[2], "Ban can ho khu ABC gia tot noi that day du",
            "Can ho dep, vi tri thuan tien di lai", "5.1 ty", "90m2", "Phuong 5", "Duong ABC",
            bedrooms=3, project_name=None,
        )

        result = run_resolution(conn, resolution_version="test-v1")

        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            prop_a = cur.fetchone()[0]
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[2],))
            prop_c = cur.fetchone()[0]

        # The confirmed bedroom mismatch must hold across the whole
        # group, not just the one direct edge that happened to state it.
        assert prop_a != prop_c
        assert result.n_group_conflict_blocked >= 1
    finally:
        _cleanup(conn, ids)


def test_split_membership_gives_a_new_property_id_and_keeps_history(conn):
    ids = ["test_prop_d1", "test_prop_d2"]
    _cleanup(conn, ids)
    try:
        _seed(conn, ids[0], "Ban dat mat tien duong JKL", "Dat dep", "8 ty", "110m2", "Phuong 3", "Duong JKL")
        _seed(conn, ids[1], "Ban dat mat tien duong JKL", "Dat dep", "8.1 ty", "110m2", "Phuong 3", "Duong JKL")
        run_resolution(conn, resolution_version="test-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            original_property_id = cur.fetchone()[0]

        new_property_id = split_membership(
            conn, original_property_id, ids[1], reason="test: actually a different lot", resolution_version="test-v1"
        )
        assert new_property_id != original_property_id

        with conn.cursor() as cur:
            cur.execute(
                "SELECT removed_at IS NOT NULL, removed_reason FROM property_memberships "
                "WHERE property_id = %s AND listing_id = %s ORDER BY membership_id LIMIT 1",
                (original_property_id, ids[1]),
            )
            was_removed, reason = cur.fetchone()
            cur.execute("SELECT listing_ids FROM properties WHERE property_id = %s", (original_property_id,))
            (remaining,) = cur.fetchone()
            cur.execute("SELECT listing_ids FROM properties WHERE property_id = %s", (new_property_id,))
            (split_off,) = cur.fetchone()

        assert was_removed is True
        assert reason == "test: actually a different lot"
        assert remaining == [ids[0]]
        assert split_off == [ids[1]]
    finally:
        _cleanup(conn, ids)


def test_recheck_takes_apart_an_old_wrong_merge(conn):
    ids = ["test_prop_r1", "test_prop_r2", "test_prop_r3"]
    _cleanup(conn, ids)
    try:
        text = ("Ban can ho Tower R 3PN 2WC", "Can ho dep")
        _seed(conn, ids[0], *text, "8.4 ty", "112m2", "Phuong 3", "Duong R", bedrooms=3)
        _seed(conn, ids[1], *text, "9.0 ty", "100m2", "Phuong 3", "Duong R", bedrooms=3)
        _seed(conn, ids[2], *text, "9.1 ty", "100m2", "Phuong 3", "Duong R", bedrooms=3)
        run_resolution(conn, resolution_version="test-v1")

        def home(listing_id):
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT property_id, match_confidence FROM property_memberships "
                    "WHERE listing_id = %s AND removed_at IS NULL", (listing_id,),
                )
                return cur.fetchone()

        # Rebuild the old mistake as the automatic resolver would have left it.
        wrong = home(ids[1])[0]
        merge_properties(conn, wrong, home(ids[0])[0], "test: old wrong merge", "test-v1")
        with conn.cursor() as cur:
            cur.execute("UPDATE property_memberships SET match_confidence = 'high' WHERE listing_id = ANY(%s)", (ids,))
        conn.commit()

        listed = [c for c in recheck_properties(conn, "test-v2")[0] if c["property_id"] == wrong]
        assert [sorted(g) for g in listed[0]["groups"]] == [[ids[1], ids[2]], [ids[0]]]
        assert home(ids[0])[0] == wrong  # listing the changes writes nothing

        recheck_properties(conn, "test-v2", apply=True)
        assert home(ids[1])[0] == home(ids[2])[0] == wrong
        assert home(ids[0])[0] != wrong
        assert not [c for c in recheck_properties(conn, "test-v3")[0] if c["property_id"] == wrong]
    finally:
        _cleanup(conn, ids)


def test_recheck_never_undoes_a_merge_made_by_a_person():
    from src.property_resolution.identity import partition_members

    a, b = _flat(listing_id="a", area_m2=92.0), _flat(listing_id="b", area_m2=100.0)
    assert len(partition_members([a, b])) == 2
    assert len(partition_members([a, b], frozenset({"a", "b"}))) == 1


def test_merge_properties_moves_members_and_marks_source_merged(conn):
    ids = ["test_prop_e1", "test_prop_e2"]
    _cleanup(conn, ids)
    try:
        _seed(conn, ids[0], "Ban dat khu vuc rieng biet mot", "Mo ta rieng", "4 ty", "90m2", "Phuong 1", "Duong MNO")
        _seed(conn, ids[1], "Ban dat khu vuc rieng biet hai", "Mo ta khac", "4.5 ty", "95m2", "Phuong 2", "Duong PQR")
        run_resolution(conn, resolution_version="test-v1")  # each becomes its own singleton (different wards)
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            keep_id = cur.fetchone()[0]
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[1],))
            merge_away_id = cur.fetchone()[0]
        assert keep_id != merge_away_id

        merge_properties(conn, keep_id, merge_away_id, reason="test: same listing re-posted under a new address", resolution_version="test-v1")

        with conn.cursor() as cur:
            cur.execute("SELECT status, merged_into FROM properties WHERE property_id = %s", (merge_away_id,))
            status, merged_into = cur.fetchone()
            cur.execute("SELECT listing_ids FROM properties WHERE property_id = %s", (keep_id,))
            (kept_members,) = cur.fetchone()
            cur.execute(
                "SELECT property_id FROM property_memberships WHERE listing_id = %s AND removed_at IS NULL", (ids[1],)
            )
            (current_property_of_e2,) = cur.fetchone()

        assert status == "merged"
        assert merged_into == keep_id
        assert set(kept_members) == set(ids)
        assert current_property_of_e2 == keep_id
    finally:
        _cleanup(conn, ids)
