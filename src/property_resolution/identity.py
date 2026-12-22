"""Group listings of the same property, and keep each property's ID for good.

run_resolution() places listings that have no property yet:
1. Compare listings of the same type in the same ward (score_pair).
2. Join a pair if its score is high and is_disqualified() finds no conflict
   between any two members of the two groups.
3. Give new groups a random ID. Existing properties are never renamed, split
   or merged here.

recheck_properties() applies tighter rules to properties built earlier.
split_membership() and merge_properties() record decisions made by a person.
Memberships are closed with a date and never deleted.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
from typing import Optional

import psycopg
from psycopg.types.json import Jsonb

from src.db.cohort import REAL_COHORT_SQL
from src.entity_resolution.similarity import PairScore, score_pair
from src.entity_resolution.standardize import standardize_street, standardize_text_blob, standardize_ward
from src.normalization import strip_accents


@dataclass(frozen=True)
class ListingRecord:
    listing_id: str
    source: str
    property_type: str
    area_m2: Optional[float]
    total_price_vnd: Optional[int]
    price_per_m2_vnd: Optional[float]
    ward_raw: Optional[str]
    street_raw: Optional[str]
    bedrooms: Optional[int]
    project_name_raw: Optional[str]
    text: str


# Words such as "khu do thi" (urban area) or "chung cu" (apartment block) before a project name.
_GENERIC_PROJECT_PREFIX_RE = re.compile(
    r"^\s*(?:khu do thi|khu dan cu|chung cu|du an|toa nha|cao oc|block)\s+", re.IGNORECASE
)


def _standardize_project_name(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    cleaned = strip_accents(name).lower().strip()
    cleaned = _GENERIC_PROJECT_PREFIX_RE.sub("", cleaned).strip()
    # "Park Hills" and "Park Hill" are the same project.
    if len(cleaned) > 6 and cleaned.endswith("s"):
        cleaned = cleaned[:-1]
    return cleaned or None


# Apartments in one tower share street, ward and most of the text, so size and
# price are what tells them apart. The limits come from reading the 39 groups
# formed with a 20% limit on size and none on price. They are tight because a
# wrong merge invents a price range for a home that does not exist, while a
# missed match only counts one home twice.
_AREA_MISMATCH_DISQUALIFY_RATIO = 0.025
_PRICE_MISMATCH_DISQUALIFY_RATIO = 0.10

# Apartment adverts often name the vertical stack: "trục 05", "WH-05".
_UNIT_STACK_RE = re.compile(r"\b(?:truc|wh|sh)[\s.\-]*(\d{2})\b", re.IGNORECASE)


def _unit_stacks(record: ListingRecord) -> set[str]:
    if record.property_type != "apartment" or not record.text:
        return set()
    return set(_UNIT_STACK_RE.findall(strip_accents(record.text)))


def _relative_gap(x: Optional[float], y: Optional[float]) -> Optional[float]:
    if x is None or y is None or x <= 0 or y <= 0:
        return None
    return abs(x - y) / max(x, y)


def is_disqualified(a: ListingRecord, b: ListingRecord) -> bool:
    """Whether two listings contradict each other on project, bedrooms, size, price or unit.

    A missing value is no contradiction.
    """
    project_a = _standardize_project_name(a.project_name_raw)
    project_b = _standardize_project_name(b.project_name_raw)
    if project_a is not None and project_b is not None and project_a != project_b:
        return True
    if a.bedrooms is not None and b.bedrooms is not None and a.bedrooms != b.bedrooms:
        return True
    area_gap = _relative_gap(a.area_m2, b.area_m2)
    if area_gap is not None and area_gap > _AREA_MISMATCH_DISQUALIFY_RATIO:
        return True
    price_gap = _relative_gap(a.total_price_vnd, b.total_price_vnd)
    if price_gap is not None and price_gap > _PRICE_MISMATCH_DISQUALIFY_RATIO:
        return True
    stacks_a, stacks_b = _unit_stacks(a), _unit_stacks(b)
    return bool(stacks_a and stacks_b and not stacks_a & stacks_b)


def generate_property_id() -> str:
    """A random ID. It does not depend on the listings, so it never changes when listings are added."""
    return "prop_" + uuid.uuid4().hex[:20]


def _block_key(record: ListingRecord) -> tuple[str, str]:
    ward = standardize_ward(record.ward_raw)
    return (record.property_type, ward if ward is not None else "unknown")


class _UnionFind:
    def __init__(self, keys: list[str]):
        self._parent = {k: k for k in keys}

    def find(self, key: str) -> str:
        while self._parent[key] != key:
            self._parent[key] = self._parent[self._parent[key]]
            key = self._parent[key]
        return key

    def union(self, a: str, b: str) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self._parent[root_a] = root_b


def fetch_unresolved_listings(conn: psycopg.Connection) -> list[ListingRecord]:
    """Valid listings with a known type that do not belong to a property yet."""
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT v.listing_id, r.source, v.property_type, v.area_m2, v.total_price_vnd,
                   v.price_per_m2_vnd, v.ward, v.street, v.bedrooms, v.project_name_raw,
                   r.title_raw, r.description_raw
            FROM validated_listings v
            JOIN raw_listings r ON r.listing_id = v.listing_id
            WHERE v.{REAL_COHORT_SQL} AND v.is_valid AND v.property_type IS NOT NULL
              AND NOT EXISTS (
                  SELECT 1 FROM property_memberships m
                  WHERE m.listing_id = v.listing_id AND m.removed_at IS NULL
              )
            """
        )
        rows = cur.fetchall()
    return [
        ListingRecord(
            listing_id=r[0], source=r[1], property_type=r[2], area_m2=r[3], total_price_vnd=r[4],
            price_per_m2_vnd=r[5], ward_raw=r[6], street_raw=r[7], bedrooms=r[8], project_name_raw=r[9],
            text=standardize_text_blob(r[10], r[11]),
        )
        for r in rows
    ]


def fetch_existing_members_by_block(
    conn: psycopg.Connection, blocks: set[tuple[str, str]]
) -> dict[str, list[ListingRecord]]:
    """Current members of existing properties in the given (type, ward) blocks."""
    if not blocks:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT m.property_id, v.listing_id, r.source, v.property_type, v.area_m2, v.total_price_vnd,
                   v.price_per_m2_vnd, v.ward, v.street, v.bedrooms, v.project_name_raw,
                   r.title_raw, r.description_raw
            FROM property_memberships m
            JOIN validated_listings v ON v.listing_id = m.listing_id
            JOIN raw_listings r ON r.listing_id = m.listing_id
            WHERE m.removed_at IS NULL
            """
        )
        rows = cur.fetchall()

    by_property: dict[str, list[ListingRecord]] = {}
    for row in rows:
        property_id = row[0]
        record = ListingRecord(
            listing_id=row[1], source=row[2], property_type=row[3], area_m2=row[4], total_price_vnd=row[5],
            price_per_m2_vnd=row[6], ward_raw=row[7], street_raw=row[8], bedrooms=row[9], project_name_raw=row[10],
            text=standardize_text_blob(row[11], row[12]),
        )
        if _block_key(record) in blocks:
            by_property.setdefault(property_id, []).append(record)
    return by_property


def _score(a: ListingRecord, b: ListingRecord) -> PairScore:
    return score_pair(
        a.listing_id, b.listing_id,
        ward_a=standardize_ward(a.ward_raw), ward_b=standardize_ward(b.ward_raw),
        street_a=standardize_street(a.street_raw), street_b=standardize_street(b.street_raw),
        area_a=a.area_m2, area_b=b.area_m2,
        price_a=a.price_per_m2_vnd, price_b=b.price_per_m2_vnd,
        text_a=a.text, text_b=b.text,
    )


def refresh_property_projection(conn: psycopg.Connection, property_id: str) -> None:
    """Recompute listing_ids and n_sources of a property from its current memberships."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT m.listing_id, r.source FROM property_memberships m
            JOIN raw_listings r ON r.listing_id = m.listing_id
            WHERE m.property_id = %s AND m.removed_at IS NULL
            """,
            (property_id,),
        )
        rows = cur.fetchall()
        listing_ids = sorted(r[0] for r in rows)
        n_sources = len({r[1] for r in rows})
        cur.execute(
            "UPDATE properties SET listing_ids = %s, n_sources = %s WHERE property_id = %s",
            (listing_ids, n_sources, property_id),
        )


def split_membership(
    conn: psycopg.Connection, property_id: str, listing_id: str, reason: str, resolution_version: str
) -> str:
    """Move one listing out of a property into a new property, together with its price history."""
    new_property_id = generate_property_id()
    now = datetime.now(timezone.utc)
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute(
                "SELECT property_type FROM validated_listings WHERE listing_id = %s",
                (listing_id,),
            )
            (property_type,) = cur.fetchone()
            cur.execute(
                "UPDATE property_memberships SET removed_at = %s, removed_reason = %s "
                "WHERE property_id = %s AND listing_id = %s AND removed_at IS NULL",
                (now, reason, property_id, listing_id),
            )
            if cur.rowcount != 1:
                raise ValueError(f"No current membership to split: {listing_id} in {property_id}")
            cur.execute(
                "INSERT INTO properties (property_id, property_type, listing_ids, n_sources, resolution_version) "
                "VALUES (%s, %s, '{}', 0, %s)",
                (new_property_id, property_type, resolution_version),
            )
            cur.execute(
                """
                INSERT INTO property_memberships
                    (property_id, listing_id, resolution_version, match_confidence, evidence, added_at)
                VALUES (%s, %s, %s, 'manual', %s, %s)
                """,
                (new_property_id, listing_id, resolution_version, Jsonb({"split_from": property_id, "reason": reason}), now),
            )
            # The listing's price history moves with it. Saved snapshots stay as they are.
            cur.execute(
                "UPDATE property_price_events SET property_id = %s WHERE property_id = %s AND listing_id = %s",
                (new_property_id, property_id, listing_id),
            )
        refresh_property_projection(conn, property_id)
        refresh_property_projection(conn, new_property_id)
    # connect() opens a transaction, so the block above only released a savepoint.
    conn.commit()
    return new_property_id


def merge_properties(
    conn: psycopg.Connection, keep_property_id: str, merge_away_property_id: str, reason: str, resolution_version: str
) -> None:
    """Move all listings of one property into another, together with their price history."""
    if keep_property_id == merge_away_property_id:
        raise ValueError("Cannot merge a property into itself")
    now = datetime.now(timezone.utc)
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute(
                "SELECT listing_id FROM property_memberships WHERE property_id = %s AND removed_at IS NULL",
                (merge_away_property_id,),
            )
            listing_ids = [r[0] for r in cur.fetchall()]
            for listing_id in listing_ids:
                cur.execute(
                    "UPDATE property_memberships SET removed_at = %s, removed_reason = %s "
                    "WHERE property_id = %s AND listing_id = %s AND removed_at IS NULL",
                    (now, f"merged_into:{keep_property_id}:{reason}", merge_away_property_id, listing_id),
                )
                cur.execute(
                    """
                    INSERT INTO property_memberships
                        (property_id, listing_id, resolution_version, match_confidence, evidence, added_at)
                    VALUES (%s, %s, %s, 'manual', %s, %s)
                    """,
                    (keep_property_id, listing_id, resolution_version,
                     Jsonb({"merged_from": merge_away_property_id, "reason": reason}), now),
                )
                # Price history moves with the listings.
                cur.execute(
                    "UPDATE property_price_events SET property_id = %s WHERE property_id = %s AND listing_id = %s",
                    (keep_property_id, merge_away_property_id, listing_id),
                )
            cur.execute(
                "UPDATE properties SET status = 'merged', merged_into = %s WHERE property_id = %s",
                (keep_property_id, merge_away_property_id),
            )
        refresh_property_projection(conn, keep_property_id)
        refresh_property_projection(conn, merge_away_property_id)
    conn.commit()


def partition_members(
    records: list[ListingRecord], keep_together: frozenset[str] = frozenset()
) -> list[list[ListingRecord]]:
    """Regroup one property's adverts under the current rules, largest group
    first. Adverts named in `keep_together` were joined by a person and are
    never taken apart.
    """
    groups = [[r for r in records if r.listing_id in keep_together]]
    groups += [[r] for r in records if r.listing_id not in keep_together]
    groups = [g for g in groups if g]
    by_id = {r.listing_id: g for g in groups for r in g}
    pairs = sorted(combinations(records, 2), key=lambda p: (-_score(*p).score, p[0].listing_id, p[1].listing_id))
    for a, b in pairs:
        group_a, group_b = by_id[a.listing_id], by_id[b.listing_id]
        if group_a is group_b or any(is_disqualified(x, y) for x in group_a for y in group_b):
            continue
        group_a.extend(group_b)
        for r in group_b:
            by_id[r.listing_id] = group_a
        groups = [g for g in groups if g is not group_b]
    return sorted(groups, key=len, reverse=True)


def recheck_properties(conn: psycopg.Connection, resolution_version: str, apply: bool = False) -> tuple[list[dict], int]:
    """Take apart existing properties whose adverts no longer pass
    is_disqualified(). run_resolution() never revisits a property it has
    already built, so a tighter rule needs this step to reach old data.

    The largest group keeps the property_id. Reports only, unless `apply`.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT m.property_id, m.match_confidence, v.listing_id, r.source, v.property_type, v.area_m2,
                   v.total_price_vnd, v.price_per_m2_vnd, v.ward, v.street, v.bedrooms, v.project_name_raw,
                   r.title_raw, r.description_raw
            FROM property_memberships m
            JOIN validated_listings v ON v.listing_id = m.listing_id
            JOIN raw_listings r ON r.listing_id = m.listing_id
            WHERE m.removed_at IS NULL
            ORDER BY m.property_id, v.listing_id
            """
        )
        rows = cur.fetchall()
    members: dict[str, list[ListingRecord]] = {}
    manual: dict[str, set[str]] = {}
    for row in rows:
        members.setdefault(row[0], []).append(ListingRecord(*row[2:12], text=standardize_text_blob(row[12], row[13])))
        if row[1] == "manual":
            manual.setdefault(row[0], set()).add(row[2])

    changes = []
    for property_id, records in members.items():
        groups = partition_members(records, frozenset(manual.get(property_id, ())))
        if len(groups) == 1:
            continue
        changes.append({"property_id": property_id, "groups": [[r.listing_id for r in g] for g in groups]})
        if not apply:
            continue
        reason = "adverts disagree on size, price or unit"
        for group in groups[1:]:
            new_ids = [split_membership(conn, property_id, r.listing_id, reason, resolution_version) for r in group]
            for other in new_ids[1:]:
                merge_properties(conn, new_ids[0], other, "same unit after recheck", resolution_version)
    return changes, sum(len(records) > 1 for records in members.values())


@dataclass
class ResolutionResult:
    resolution_version: str
    n_candidates: int
    n_new_properties: int
    n_joined_existing: int
    n_singletons: int
    n_ambiguous_skipped: int  # touched >1 existing property -- needs manual merge review, not auto-resolved
    ambiguous_listing_ids: list[str]
    n_high_unverified_listings: int  # merged listings whose group has no project_name_raw on at least one member -- targets for review
    n_group_conflict_blocked: int  # edges that passed pairwise scoring/disqualification but were refused because they'd introduce a disqualified pair somewhere in the resulting group


def run_resolution(conn: psycopg.Connection, resolution_version: str) -> ResolutionResult:
    """Place every valid listing that has no property yet.

    A listing that matches more than one existing property is left out and
    reported, because joining those properties is a decision for a person.
    """
    new_records = fetch_unresolved_listings(conn)
    blocks = {_block_key(r) for r in new_records}
    existing_by_property = fetch_existing_members_by_block(conn, blocks)

    # One node per new listing and one per existing property.
    node_ids = [r.listing_id for r in new_records] + [f"existing:{pid}" for pid in existing_by_property]
    uf = _UnionFind(node_ids)

    # All members of each group, by its current root.
    component_records: dict[str, list[ListingRecord]] = {
        r.listing_id: [r] for r in new_records
    }
    for pid, members in existing_by_property.items():
        component_records[f"existing:{pid}"] = list(members)

    by_block: dict[tuple[str, str], list[tuple[str, ListingRecord]]] = {}
    for r in new_records:
        by_block.setdefault(_block_key(r), []).append((r.listing_id, r))
    for pid, members in existing_by_property.items():
        for m in members:
            by_block.setdefault(_block_key(m), []).append((f"existing:{pid}", m))

    pair_evidence: dict[tuple[str, str], PairScore] = {}
    n_group_conflict_blocked = 0

    def _try_union(key_a: str, key_b: str, pair: PairScore) -> bool:
        """Join two groups unless any member of one contradicts any member of the other.

        Checking only the pair is not enough: a listing without a bedroom count
        could otherwise link a two-bedroom and a three-bedroom apartment.
        """
        nonlocal n_group_conflict_blocked
        root_a, root_b = uf.find(key_a), uf.find(key_b)
        if root_a == root_b:
            pair_evidence[(key_a, key_b)] = pair
            return True
        members_a = component_records[root_a]
        members_b = component_records[root_b]
        for rec_a in members_a:
            for rec_b in members_b:
                if is_disqualified(rec_a, rec_b):
                    n_group_conflict_blocked += 1
                    return False
        uf.union(root_a, root_b)
        new_root = uf.find(root_a)
        merged = members_a + members_b
        component_records.pop(root_a, None)
        component_records.pop(root_b, None)
        component_records[new_root] = merged
        pair_evidence[(key_a, key_b)] = pair
        return True

    candidates: list[tuple[str, str, PairScore]] = []
    for block_items in by_block.values():
        for (key_a, rec_a), (key_b, rec_b) in combinations(block_items, 2):
            if key_a.startswith("existing:") and key_b.startswith("existing:"):
                continue  # never auto-merge two existing properties
            pair = _score(rec_a, rec_b)
            # The check of whole groups is in _try_union().
            if pair.confidence == "high" and not is_disqualified(rec_a, rec_b):
                candidates.append((key_a, key_b, pair))
    # Best matches first, so a borderline advert cannot take the place of a
    # closer one in a group that then refuses it.
    for key_a, key_b, pair in sorted(candidates, key=lambda c: (-c[2].score, c[0], c[1])):
        _try_union(key_a, key_b, pair)

    groups: dict[str, list[str]] = {}
    for node in node_ids:
        groups.setdefault(uf.find(node), []).append(node)

    # Without a project name on every listing, a match between two towers cannot be ruled out,
    # so such a group is marked 'high_unverified' and left out of the estimates.
    record_lookup = {r.listing_id: r for r in new_records}
    existing_project_name_complete = {
        pid: all(_standardize_project_name(m.project_name_raw) is not None for m in members)
        for pid, members in existing_by_property.items()
    }

    def _group_project_name_verified(members: list[str]) -> bool:
        for node in members:
            if node.startswith("existing:"):
                if not existing_project_name_complete.get(node.removeprefix("existing:"), True):
                    return False
            elif _standardize_project_name(record_lookup[node].project_name_raw) is None:
                return False
        return True

    now = datetime.now(timezone.utc)
    n_new_properties = n_joined_existing = n_singletons = n_ambiguous_skipped = 0
    n_high_unverified_listings = 0
    ambiguous_listing_ids: list[str] = []

    with conn.transaction():
        for members in groups.values():
            existing_pids = {m.removeprefix("existing:") for m in members if m.startswith("existing:")}
            new_listing_ids = [m for m in members if not m.startswith("existing:")]
            if not new_listing_ids:
                continue  # an existing property with no new joiners this run

            if len(existing_pids) > 1:
                ambiguous_listing_ids.extend(new_listing_ids)
                n_ambiguous_skipped += len(new_listing_ids)
                continue

            verified = _group_project_name_verified(members)
            if len(existing_pids) == 1:
                property_id = next(iter(existing_pids))
                confidence = "high" if verified else "high_unverified"
                n_joined_existing += len(new_listing_ids)
                if not verified:
                    n_high_unverified_listings += len(new_listing_ids)
            else:
                property_id = generate_property_id()
                property_type = next(r.property_type for r in new_records if r.listing_id in new_listing_ids)
                with conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO properties (property_id, property_type, listing_ids, n_sources, resolution_version) "
                        "VALUES (%s, %s, '{}', 0, %s)",
                        (property_id, property_type, resolution_version),
                    )
                if len(new_listing_ids) == 1:
                    confidence = "singleton"
                    n_singletons += 1
                else:
                    confidence = "high" if verified else "high_unverified"
                    n_new_properties += 1
                    if not verified:
                        n_high_unverified_listings += len(new_listing_ids)

            for listing_id in new_listing_ids:
                evidence = [
                    {
                        "listing_id_a": a, "listing_id_b": b, "score": p.score,
                        "location_agreement": p.location_agreement, "area_similarity": p.area_similarity,
                        "price_similarity": p.price_similarity, "text_similarity": p.text_similarity,
                    }
                    for (a, b), p in pair_evidence.items()
                    if listing_id in (a, b)
                ]
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO property_memberships
                            (property_id, listing_id, resolution_version, match_confidence, evidence, added_at)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (property_id, listing_id, resolution_version, confidence,
                         Jsonb(evidence) if evidence else None, now),
                    )
            refresh_property_projection(conn, property_id)
    conn.commit()

    return ResolutionResult(
        resolution_version=resolution_version,
        n_candidates=len(new_records),
        n_new_properties=n_new_properties,
        n_joined_existing=n_joined_existing,
        n_singletons=n_singletons,
        n_ambiguous_skipped=n_ambiguous_skipped,
        ambiguous_listing_ids=ambiguous_listing_ids,
        n_high_unverified_listings=n_high_unverified_listings,
        n_group_conflict_blocked=n_group_conflict_blocked,
    )
