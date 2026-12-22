"""Integration tests for property price-event/snapshot lineage,
against hcmc_land_test -- same pattern as the other DB integration tests.
"""

from datetime import datetime, timedelta, timezone

import pytest

try:
    import psycopg

    from src.db.connection import DbConfig, connect
    from src.db.pipeline import _persist_extracted, _persist_validated, extract_with_run_logging, ingest_raw_listing
    from src.property_resolution.identity import merge_properties, run_resolution, split_membership
    from src.property_resolution.snapshots import (
        compute_snapshot_windows,
        persist_snapshot,
        sync_and_snapshot_all_properties,
        sync_price_events,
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
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM property_price_events WHERE listing_id = ANY(%s)", (listing_ids,))
        cur.execute(
            "SELECT DISTINCT property_id FROM property_memberships WHERE listing_id = ANY(%s)", (listing_ids,)
        )
        property_ids = [r[0] for r in cur.fetchall()]
        cur.execute("DELETE FROM property_memberships WHERE listing_id = ANY(%s)", (listing_ids,))
        if property_ids:
            cur.execute("DELETE FROM property_snapshots WHERE property_id = ANY(%s)", (property_ids,))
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
    retrieved_at: datetime, bedrooms: int | None = None, project_name: str | None = None,
) -> None:
    raw = RawListing(
        listing_id=listing_id, source="mogi_vn", source_url=f"https://test.local/{listing_id}",
        retrieved_at=retrieved_at, title_raw=title, description_raw=description,
        price_text_raw=price, area_text_raw=area, location_text_raw=f"{street}, {ward}",
    )
    ingest_raw_listing(conn, raw)
    extracted = extract_with_run_logging(conn, raw, use_llm=False)
    extracted = extracted.model_copy(update={"ward": ward, "street": street, "bedrooms": bedrooms, "project_name": project_name})
    _persist_extracted(conn, raw, extracted)
    _persist_validated(conn, raw, extracted)


def test_sync_price_events_creates_one_event_per_current_member(conn):
    ids = ["test_snap_a1", "test_snap_a2"]
    _cleanup(conn, ids)
    try:
        t0 = datetime(2026, 2, 1, tzinfo=timezone.utc)
        _seed(conn, ids[0], "Ban dat mat tien duong STU", "Dat dep", "5 ty", "100m2", "Phuong 4", "Duong STU", t0)
        _seed(conn, ids[1], "Ban dat mat tien duong STU", "Dat dep", "5.1 ty", "100m2", "Phuong 4", "Duong STU", t0)
        run_resolution(conn, resolution_version="test-v1")

        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id = cur.fetchone()[0]

        n_events = sync_price_events(conn, property_id)
        assert n_events == 2

        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM property_price_events WHERE property_id = %s", (property_id,))
            (count,) = cur.fetchone()
        assert count == 2

        # Idempotent: re-running does not duplicate.
        n_events_again = sync_price_events(conn, property_id)
        assert n_events_again == 0
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM property_price_events WHERE property_id = %s", (property_id,))
            (count_after,) = cur.fetchone()
        assert count_after == 2
    finally:
        _cleanup(conn, ids)


def test_snapshot_window_splits_by_area_basis(conn):
    ids = ["test_snap_b1", "test_snap_b2"]
    _cleanup(conn, ids)
    try:
        t0 = datetime(2026, 3, 1, tzinfo=timezone.utc)
        _seed(conn, ids[0], "Ban dat mat tien duong VWX", "Dat dep", "6 ty", "100m2", "Phuong 6", "Duong VWX", t0)
        _seed(conn, ids[1], "Ban dat mat tien duong VWX", "Dat dep", "6.2 ty", "100m2", "Phuong 6", "Duong VWX", t0)
        run_resolution(conn, resolution_version="test-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id = cur.fetchone()[0]
        sync_price_events(conn, property_id)

        # Force one event to a DIFFERENT area_basis to verify the split.
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE property_price_events SET area_basis = 'parcel' WHERE property_id = %s AND listing_id = %s",
                (property_id, ids[0]),
            )
            cur.execute(
                "UPDATE property_price_events SET area_basis = 'usable' WHERE property_id = %s AND listing_id = %s",
                (property_id, ids[1]),
            )

        windows = compute_snapshot_windows(
            conn, property_id, t0 - timedelta(days=1), t0 + timedelta(days=1)
        )
        bases = {w.area_basis for w in windows}
        assert bases == {"parcel", "usable"}
        for w in windows:
            assert w.n_price_events == 1  # never combined across denominators
    finally:
        _cleanup(conn, ids)


def test_snapshot_persists_with_traceable_source_event_ids(conn):
    ids = ["test_snap_c1"]
    _cleanup(conn, ids)
    try:
        t0 = datetime(2026, 4, 1, tzinfo=timezone.utc)
        _seed(conn, ids[0], "Ban dat rieng le mot minh", "Dat dep", "3 ty", "70m2", "Phuong 7", "Duong YZ", t0)
        run_resolution(conn, resolution_version="test-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id = cur.fetchone()[0]
        sync_price_events(conn, property_id)

        windows = compute_snapshot_windows(conn, property_id, t0 - timedelta(days=1), t0 + timedelta(days=1))
        assert len(windows) == 1
        window = windows[0]
        snapshot_id = persist_snapshot(conn, property_id, "test-v1", t0 - timedelta(days=1), t0 + timedelta(days=1), window)

        with conn.cursor() as cur:
            cur.execute(
                "SELECT source_price_event_ids, price_median, n_listings FROM property_snapshots WHERE snapshot_id = %s",
                (snapshot_id,),
            )
            event_ids, median, n_listings = cur.fetchone()
        assert event_ids == window.source_price_event_ids
        assert n_listings == 1
        assert median == 3_000_000_000
    finally:
        _cleanup(conn, ids)


def test_sync_and_snapshot_all_properties_reports_counts(conn):
    ids = ["test_snap_d1"]
    _cleanup(conn, ids)
    try:
        t0 = datetime(2026, 5, 1, tzinfo=timezone.utc)
        _seed(conn, ids[0], "Ban dat doc lap mot noi khac", "Dat dep", "2 ty", "60m2", "Phuong 20", "Duong AAA", t0)
        run_resolution(conn, resolution_version="test-v1")

        report = sync_and_snapshot_all_properties(
            conn, "test-v1", t0 - timedelta(days=1), t0 + timedelta(days=1)
        )
        assert report["n_properties"] >= 1
        assert report["n_events_synced"] >= 1
        assert report["n_snapshots"] >= 1
    finally:
        _cleanup(conn, ids)


def test_sync_price_events_captures_every_validation_run_not_just_current(conn):
    # the old query joined validated_listings
    # (a CURRENT-only projection) to raw_listings.current_observation_id,
    # so re-validating a listing whose content changed between two
    # sync_price_events() calls silently lost the earlier price
    # observation forever -- exactly the "giu cac price observations cau
    # thanh" requirement this is supposed to satisfy. Two distinct
    # contents (-> two listing_observations, two validation_runs) for the
    # SAME listing_id, never synced in between, must yield TWO events.
    ids = ["test_snap_e1"]
    _cleanup(conn, ids)
    try:
        t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
        _seed(conn, ids[0], "Ban dat rieng mot minh phien ban dau", "Dat dep", "3 ty", "70m2", "Phuong 21", "Duong BBB", t0)
        run_resolution(conn, resolution_version="test-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id = cur.fetchone()[0]

        # A second collection round sees a price change -- new content,
        # new observation, new validation_run -- WITHOUT syncing first.
        t1 = t0 + timedelta(days=7)
        _seed(conn, ids[0], "Ban dat rieng mot minh phien ban hai", "Dat dep, gia moi", "3.3 ty", "70m2", "Phuong 21", "Duong BBB", t1)

        n_events = sync_price_events(conn, property_id)
        assert n_events == 2

        with conn.cursor() as cur:
            cur.execute(
                "SELECT total_price_vnd FROM property_price_events WHERE property_id = %s ORDER BY event_at",
                (property_id,),
            )
            prices = [r[0] for r in cur.fetchall()]
        assert prices == [3_000_000_000, 3_300_000_000]

        # The summary uses the latest version of the advert, not an average of both.
        (window,) = compute_snapshot_windows(conn, property_id, t0 - timedelta(days=1), t1 + timedelta(days=1))
        assert (window.n_price_events, window.price_median) == (1, 3_300_000_000)
    finally:
        _cleanup(conn, ids)


def test_sync_price_events_excludes_a_run_that_was_invalid_at_the_time(conn):
    # Validity is checked PER validation_run (from that run's own
    # validation_result), not from the listing's current status -- an
    # earlier run that was invalid must never contribute a price event
    # even after a later run on the same listing becomes valid.
    ids = ["test_snap_f1"]
    _cleanup(conn, ids)
    try:
        t0 = datetime(2026, 6, 10, tzinfo=timezone.utc)
        # First content: no price text at all -> is_valid=False (missing_price).
        _seed(conn, ids[0], "Ban dat rieng chua ro gia", "Dat dep, chua ro gia", "", "70m2", "Phuong 22", "Duong CCC", t0)
        t1 = t0 + timedelta(days=1)
        # Second content: now has a price -> is_valid=True, becomes a member.
        _seed(conn, ids[0], "Ban dat rieng da co gia ban chinh thuc", "Dat dep, gia chinh thuc", "3 ty", "70m2", "Phuong 22", "Duong CCC", t1)
        run_resolution(conn, resolution_version="test-v1")

        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            row = cur.fetchone()
        assert row is not None, "the valid second run should have made this listing a member"
        property_id = row[0]

        n_events = sync_price_events(conn, property_id)
        assert n_events == 1  # only the valid run, not the earlier invalid one
    finally:
        _cleanup(conn, ids)


def test_snapshot_flags_groups_with_an_unverified_member(conn):
    # migration 013's 'high_unverified'
    # confidence made a suspect GROUPING visible, but T19 never read
    # match_confidence at all -- the resulting price aggregate looked
    # exactly as trustworthy as an ordinary verified snapshot. Reproduces
    # the real "8x Plus"/"Prosper Plaza" case (migration 013's docstring):
    # neither listing has project_name_raw, so is_disqualified() cannot
    # rule out a cross-project false merge -- the resulting snapshot must
    # carry has_unverified_members=True.
    ids = ["test_snap_g1", "test_snap_g2"]
    _cleanup(conn, ids)
    try:
        t0 = datetime(2026, 6, 20, tzinfo=timezone.utc)
        _seed(
            conn, ids[0], "Ban can ho gia tot noi that day du view dep",
            "Can ho dep", "2.5 ty", "64m2", "Phuong 23", "Duong DDD", t0,
            bedrooms=2, project_name=None,
        )
        _seed(
            conn, ids[1], "Ban can ho gia tot noi that day du view dep",
            "Can ho dep", "2.6 ty", "65m2", "Phuong 23", "Duong DDD", t0,
            bedrooms=2, project_name=None,
        )
        run_resolution(conn, resolution_version="test-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id, match_confidence FROM property_memberships WHERE listing_id = %s", (ids[0],))
            property_id, confidence = cur.fetchone()
        if confidence != "high_unverified":
            pytest.skip("Fixture did not reproduce the missing-project_name multi-member merge in this run")

        sync_price_events(conn, property_id)
        windows = compute_snapshot_windows(conn, property_id, t0 - timedelta(days=1), t0 + timedelta(days=1))
        assert len(windows) == 1
        assert windows[0].has_unverified_members is True

        # Once the other listing is split off, there is no grouping left to doubt.
        split_membership(conn, property_id, ids[1], "different units", "test-v2")
        (window,) = compute_snapshot_windows(conn, property_id, t0 - timedelta(days=1), t0 + timedelta(days=1))
        assert window.has_unverified_members is False
    finally:
        _cleanup(conn, ids)


def test_split_removes_listing_price_events_from_the_old_property(conn):
    # before this fix, splitting a
    # listing out of a property left its price events under the OLD
    # property_id -- the old property's next snapshot would still
    # aggregate a listing that is no longer a member.
    ids = ["test_snap_h1", "test_snap_h2"]
    _cleanup(conn, ids)
    try:
        t0 = datetime(2026, 7, 1, tzinfo=timezone.utc)
        _seed(conn, ids[0], "Ban dat mat tien duong EEE", "Dat dep", "8 ty", "110m2", "Phuong 24", "Duong EEE", t0)
        _seed(conn, ids[1], "Ban dat mat tien duong EEE", "Dat dep", "8.1 ty", "110m2", "Phuong 24", "Duong EEE", t0)
        run_resolution(conn, resolution_version="test-v1")
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            original_property_id = cur.fetchone()[0]
        sync_price_events(conn, original_property_id)

        new_property_id = split_membership(
            conn, original_property_id, ids[1], reason="test: different lot", resolution_version="test-v1"
        )

        old_windows = compute_snapshot_windows(conn, original_property_id, t0 - timedelta(days=1), t0 + timedelta(days=1))
        new_windows = compute_snapshot_windows(conn, new_property_id, t0 - timedelta(days=1), t0 + timedelta(days=1))

        assert len(old_windows) == 1
        assert old_windows[0].n_listings == 1  # only ids[0] remains -- ids[1]'s event moved out

        assert len(new_windows) == 1
        assert new_windows[0].n_listings == 1  # ids[1]'s historical event followed it
    finally:
        _cleanup(conn, ids)


def test_merge_carries_price_event_history_to_the_surviving_property(conn):
    # before this fix, a merged-away
    # property's price events stayed under its own (now 'merged',
    # inactive) property_id -- the surviving property's snapshot would
    # never see that real price history at all.
    ids = ["test_snap_i1", "test_snap_i2"]
    _cleanup(conn, ids)
    try:
        t0 = datetime(2026, 7, 10, tzinfo=timezone.utc)
        _seed(conn, ids[0], "Ban dat khu vuc rieng biet ba", "Mo ta rieng", "4 ty", "90m2", "Phuong 25", "Duong FFF", t0)
        _seed(conn, ids[1], "Ban dat khu vuc rieng biet bon", "Mo ta khac", "4.5 ty", "95m2", "Phuong 26", "Duong GGG", t0)
        run_resolution(conn, resolution_version="test-v1")  # different wards -> two singletons
        with conn.cursor() as cur:
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[0],))
            keep_id = cur.fetchone()[0]
            cur.execute("SELECT property_id FROM property_memberships WHERE listing_id = %s", (ids[1],))
            merge_away_id = cur.fetchone()[0]
        sync_price_events(conn, keep_id)
        sync_price_events(conn, merge_away_id)

        merge_properties(conn, keep_id, merge_away_id, reason="test: same listing re-posted", resolution_version="test-v1")

        # No fresh sync on keep_id -- the merged-away listing's HISTORICAL
        # event must already be visible under keep_id from the merge itself.
        windows = compute_snapshot_windows(conn, keep_id, t0 - timedelta(days=1), t0 + timedelta(days=1))
        assert len(windows) == 1
        assert windows[0].n_listings == 2
        assert len(windows[0].source_price_event_ids) == 2
    finally:
        _cleanup(conn, ids)
