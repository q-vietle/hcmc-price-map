"""Estimate a property's price per m2 from the most similar listings.

1. Pool: other properties of the same type in the same district. With fewer
   than MIN_COMPARABLES of them, every property of that type in the city.
2. Similarity: difference in log area, plus 0.3 if the bedroom counts differ,
   plus the difference in log frontage where both are known. The price of the
   subject is never used.
3. Adjustment: each comparable's price is moved to the subject's size with a
   slope from log(price per m2) ~ log(area), fitted on training rows. If both
   have a known frontage, both slopes come from the two-variable fit.
4. Estimate: median adjusted price of the K most similar comparables. K is
   chosen by cross-validation on training rows (choose_k). The city-wide pool
   is used whole.

The range shown is the middle half of the adjusted prices behind the estimate.
It describes the comparables and is not a prediction interval.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import NamedTuple, Optional

import numpy as np
import psycopg
from psycopg.types.json import Jsonb

MODEL_VERSION = "nearest-k-v1"
MIN_COMPARABLES = 3
MIN_ELASTICITY_OBS = 10  # training rows needed before any slope is fitted
BEDROOM_PENALTY = 0.3    # set by hand, the same as a 35% difference in area
K_GRID = (3, 5, 8, 12, 20, None)  # None keeps the whole district
K_FOLDS, K_REPEATS = 5, 10
DEFAULT_AREA_BASIS = "unknown"
MAX_DISPLAYED_COMPARABLES = 8


@dataclass(frozen=True)
class PropertyAttributes:
    property_id: str
    property_type: Optional[str]
    district: Optional[str]
    log_area: Optional[float]
    bedrooms: Optional[int]
    log1p_frontage: Optional[float] = None  # None when the listing gives no frontage


@dataclass(frozen=True)
class PriceInfo:
    price_per_m2_median: Optional[float]
    price_median: Optional[int]
    area_basis: str
    has_unverified_members: bool


@dataclass(frozen=True)
class ElasticityFit:
    slope: float
    n_obs: int
    train_split_version: str
    # From the two-variable fit on rows with a known frontage; None without enough of them.
    slope_with_frontage: Optional[float] = None
    frontage_slope: Optional[float] = None
    frontage_n_obs: Optional[int] = None
    k: Optional[int] = None  # comparables per estimate; None = the whole district


@dataclass
class ComparableEstimate:
    subject_property_id: str
    status: str  # 'estimated' | 'abstained'
    abstain_reason: Optional[str] = None
    tier_used: Optional[str] = None
    n_comparables_same_district: int = 0
    n_comparables_used: int = 0
    elasticity: Optional[ElasticityFit] = None
    estimated_price_per_m2: Optional[float] = None
    estimated_total_price: Optional[int] = None
    comparable_price_per_m2_low: Optional[float] = None
    comparable_price_per_m2_high: Optional[float] = None
    displayed_comparables: list[dict] = field(default_factory=list)
    ledger: dict = field(default_factory=dict)


# ---------- calculations, no database ----------

class Rows(NamedTuple):
    """Properties as arrays. Unknown bedrooms or frontage are NaN."""
    log_area: np.ndarray
    bedrooms: np.ndarray
    frontage: np.ndarray
    price: np.ndarray

    def take(self, index) -> "Rows":
        return Rows(*(column[index] for column in self))


def _number(value) -> float:
    return math.nan if value is None else float(value)


def to_rows(pool: list[tuple[PropertyAttributes, PriceInfo]]) -> Rows:
    table = [(a.log_area, _number(a.bedrooms), _number(a.log1p_frontage), p.price_per_m2_median) for a, p in pool]
    return Rows(*np.array(table, dtype=float).reshape(-1, 4).T)


def fit_rows(rows: Rows, split_version: str = "") -> Optional[ElasticityFit]:
    if len(rows.price) < MIN_ELASTICITY_OBS:
        return None
    y = np.log(rows.price)

    def ols(columns, keep=slice(None)):
        X = np.column_stack([np.ones(len(y[keep]))] + [c[keep] for c in columns])
        return np.linalg.lstsq(X, y[keep], rcond=None)[0]

    fit = ElasticityFit(slope=float(ols([rows.log_area])[1]), n_obs=len(y), train_split_version=split_version)
    known = ~np.isnan(rows.frontage)
    if known.sum() >= MIN_ELASTICITY_OBS:
        _, size, frontage = ols([rows.log_area, rows.frontage], known)
        fit = replace(fit, slope_with_frontage=float(size), frontage_slope=float(frontage), frontage_n_obs=int(known.sum()))
    return fit


def distances(subject: Rows, pool: Rows) -> np.ndarray:
    """One row per subject, one column per pool member. Smaller is more similar."""
    d = np.abs(subject.log_area[:, None] - pool.log_area)
    beds, other = subject.bedrooms[:, None], pool.bedrooms
    d += BEDROOM_PENALTY * (~np.isnan(beds) & ~np.isnan(other) & (beds != other))
    return d + np.nan_to_num(np.abs(subject.frontage[:, None] - pool.frontage))


def adjusted_prices(subject: Rows, pool: Rows, fit: Optional[ElasticityFit]) -> np.ndarray:
    """Pool prices moved to the size (and frontage) of each subject, in the same layout."""
    size = subject.log_area[:, None] - pool.log_area
    if fit is None:
        return np.broadcast_to(pool.price, size.shape)
    exponent = fit.slope * size
    if fit.frontage_slope is not None:
        both = fit.slope_with_frontage * size + fit.frontage_slope * (subject.frontage[:, None] - pool.frontage)
        exponent = np.where(np.isnan(both), exponent, both)
    return pool.price * np.exp(exponent)


def nearest_medians(prices: np.ndarray, distance: np.ndarray, ks: tuple) -> np.ndarray:
    """Median price of the k nearest pool members, one column per k.

    An infinite distance marks a property outside the pool of that subject.
    """
    order = np.argsort(distance, axis=1, kind="stable")
    prices = np.take_along_axis(np.where(np.isinf(distance), np.inf, prices), order, axis=1)
    size = np.isfinite(distance).sum(axis=1)
    out = []
    for k in ks:
        n = size if k is None else np.minimum(size, k)
        nearest = np.sort(prices[:, :k], axis=1)
        middle = [np.take_along_axis(nearest, i[:, None], axis=1)[:, 0] for i in ((n - 1) // 2, n // 2)]
        out.append(sum(middle) / 2)
    return np.column_stack(out)


def choose_k(rows: Rows, district: np.ndarray, seed: int = 0) -> Optional[int]:
    """K with the smallest mean absolute log error in repeated cross-validation.

    Call it with training rows only. Slopes are refitted in every fold, and the
    folds are drawn K_REPEATS times because a single draw gives an unstable K.
    """
    n = len(rows.price)
    if n < K_FOLDS * MIN_ELASTICITY_OBS:
        return None
    rng, errors = np.random.default_rng(seed), []
    for _ in range(K_REPEATS):
        fold = rng.permutation(n) % K_FOLDS
        for f in range(K_FOLDS):
            held, train = fold == f, fold != f
            same = district[held][:, None] == district[train]
            enough = same.sum(axis=1) >= MIN_COMPARABLES  # K is only used inside a district
            subject, pool = rows.take(np.flatnonzero(held)[enough]), rows.take(train)
            if not enough.any():
                continue
            distance = np.where(same[enough], distances(subject, pool), np.inf)
            guess = nearest_medians(adjusted_prices(subject, pool, fit_rows(pool)), distance, K_GRID)
            errors.append(np.abs(np.log(guess / subject.price[:, None])))
    return K_GRID[int(np.argmin(np.concatenate(errors).mean(axis=0)))] if errors else None


def fit_training_rows(rows: Rows, district: np.ndarray, split_version: str) -> Optional[ElasticityFit]:
    fit = fit_rows(rows, split_version)
    return None if fit is None else replace(fit, k=choose_k(rows, district))


def estimate_from_pool(
    subject: PropertyAttributes, pool: list[tuple[PropertyAttributes, PriceInfo]],
    elasticity: Optional[ElasticityFit], tier_used: str, n_same_district: int,
) -> ComparableEstimate:
    """Estimate one property from candidates that already share its type and pool."""
    if len(pool) < MIN_COMPARABLES:
        reason = f"only {len(pool)} eligible comparable(s) found city-wide (need >= {MIN_COMPARABLES})"
        return ComparableEstimate(
            subject_property_id=subject.property_id, status="abstained", abstain_reason=reason,
            n_comparables_same_district=n_same_district, ledger={"abstain_reason": reason},
        )
    rows = to_rows(pool)
    one = to_rows([(subject, PriceInfo(math.nan, None, "", False))])
    distance, adjusted = distances(one, rows)[0], adjusted_prices(one, rows, elasticity)[0]
    k = elasticity.k if elasticity and tier_used == "same_district" else None
    used = np.argsort(distance, kind="stable")[:k]

    price = float(np.median(adjusted[used]))
    low, high = np.quantile(adjusted[used], [0.25, 0.75])
    area = math.exp(subject.log_area)
    displayed = [
        {
            "property_id": pool[i][0].property_id, "district": pool[i][0].district,
            "area_m2": round(math.exp(pool[i][0].log_area), 1), "bedrooms": pool[i][0].bedrooms,
            "raw_price_per_m2": pool[i][1].price_per_m2_median,
            "adjusted_price_per_m2": round(float(adjusted[i]), 0), "similarity_score": round(float(distance[i]), 4),
        }
        for i in used[:MAX_DISPLAYED_COMPARABLES]
    ]
    ledger = {
        "subject": {"property_id": subject.property_id, "property_type": subject.property_type,
                    "district": subject.district, "area_m2": round(area, 1)},
        "tier_used": tier_used, "n_same_district": n_same_district, "n_pool": len(pool), "n_used": len(used),
        "elasticity": None if elasticity is None else {
            "slope": elasticity.slope, "n_obs": elasticity.n_obs, "slope_with_frontage": elasticity.slope_with_frontage,
            "frontage_slope": elasticity.frontage_slope, "frontage_n_obs": elasticity.frontage_n_obs, "k": elasticity.k,
        },
        "comparables_displayed": displayed,
    }
    return ComparableEstimate(
        subject_property_id=subject.property_id, status="estimated", tier_used=tier_used,
        n_comparables_same_district=n_same_district, n_comparables_used=len(used), elasticity=elasticity,
        estimated_price_per_m2=price, estimated_total_price=round(price * area),
        comparable_price_per_m2_low=float(low), comparable_price_per_m2_high=float(high),
        displayed_comparables=displayed, ledger=ledger,
    )


# ---------- database ----------

def _attributes(property_id: str, values: dict) -> PropertyAttributes:
    property_type = values.get("PHY01")
    return PropertyAttributes(
        property_id=property_id, property_type=property_type, district=values.get("LOC01"),
        log_area=values.get("PHY02" if property_type == "land" else "PHY03"),
        bedrooms=values.get("PHY06"), log1p_frontage=values.get("PHY04"),
    )


def _fetch_latest_attributes(
    conn: psycopg.Connection, feature_set_version: str, property_id: str
) -> Optional[PropertyAttributes]:
    row = conn.execute(
        "SELECT values FROM feature_snapshots WHERE feature_set_version = %s AND property_id = %s "
        "ORDER BY snapshot_id DESC LIMIT 1",
        (feature_set_version, property_id),
    ).fetchone()
    return None if row is None else _attributes(property_id, row[0])


def _fetch_latest_price(conn: psycopg.Connection, property_id: str, area_basis: str) -> Optional[PriceInfo]:
    row = conn.execute(
        "SELECT price_per_m2_median, price_median, area_basis, has_unverified_members FROM property_snapshots "
        "WHERE property_id = %s AND area_basis = %s ORDER BY computed_at DESC LIMIT 1",
        (property_id, area_basis),
    ).fetchone()
    return None if row is None else PriceInfo(*row)


def _fetch_candidate_pool(
    conn: psycopg.Connection, feature_set_version: str, property_type: str, area_basis: str,
    exclude_property_id: Optional[str], district: Optional[str],
    restrict_to_split: Optional[tuple[str, str]] = None,
) -> list[tuple[PropertyAttributes, PriceInfo]]:
    """Latest features and price of every priced property of this type.

    `restrict_to_split=(split_version, group)` keeps one group of a saved
    split. DISTINCT ON matters: a property has one row per snapshot, and
    without it properties that were re-aggregated often would count more.
    """
    rows = conn.execute(
        """
        SELECT DISTINCT ON (fs.property_id)
            fs.property_id, fs.values, ps.price_per_m2_median, ps.price_median, ps.has_unverified_members
        FROM feature_snapshots fs
        JOIN property_snapshots ps ON ps.property_id = fs.property_id AND ps.area_basis = %(basis)s
        WHERE fs.feature_set_version = %(features)s AND fs.values ->> 'PHY01' = %(type)s
          AND (%(district)s::text IS NULL OR fs.values ->> 'LOC01' = %(district)s)
          AND fs.property_id IS DISTINCT FROM %(exclude)s::text
          AND ps.has_unverified_members IS NOT TRUE AND ps.price_per_m2_median > 0
          AND (%(split)s::text IS NULL OR EXISTS (
              SELECT 1 FROM dataset_splits ds
              WHERE ds.property_id = fs.property_id AND ds.split_version = %(split)s AND ds.split_group = %(group)s))
        ORDER BY fs.property_id, fs.snapshot_id DESC, ps.computed_at DESC
        """,
        {"basis": area_basis, "features": feature_set_version, "type": property_type, "district": district,
         "exclude": exclude_property_id, "split": restrict_to_split and restrict_to_split[0],
         "group": restrict_to_split and restrict_to_split[1]},
    ).fetchall()
    pool = [(_attributes(pid, values), PriceInfo(ppm2, price, area_basis, unverified))
            for pid, values, ppm2, price, unverified in rows]
    return [(a, p) for a, p in pool if a.log_area is not None]


def fit_area_elasticity(
    conn: psycopg.Connection, split_version: str, feature_set_version: str, property_type: str, area_basis: str,
) -> Optional[ElasticityFit]:
    """Slopes and K from the training rows of a saved split."""
    training = _fetch_candidate_pool(conn, feature_set_version, property_type, area_basis, None, None,
                                     restrict_to_split=(split_version, "train"))
    return fit_training_rows(to_rows(training), np.array([a.district for a, _ in training]), split_version)


def find_comparables(
    conn: psycopg.Connection, subject_property_id: str, split_version: str, feature_set_version: str,
    model_version: str, area_basis: str = DEFAULT_AREA_BASIS,
    restrict_candidates_to_split_group: Optional[str] = None, fits: Optional[dict] = None,
) -> ComparableEstimate:
    """Estimate one property from the database and save the result.

    The live map uses every priced property as a candidate. A test on held-out
    properties must pass restrict_candidates_to_split_group="train". `fits` is
    an optional cache, so that an export fits each property type once.
    """
    subject = _fetch_latest_attributes(conn, feature_set_version, subject_property_id)
    price = _fetch_latest_price(conn, subject_property_id, area_basis)
    reason = None
    if subject is None or not subject.property_type or subject.log_area is None:
        reason = "subject_missing_property_type_or_area"
    elif price is not None and price.has_unverified_members:
        reason = "subject_property_grouping_unverified"
    if reason:
        estimate = ComparableEstimate(subject_property_id=subject_property_id, status="abstained",
                                      abstain_reason=reason, ledger={"abstain_reason": reason})
        _persist(conn, model_version, split_version, feature_set_version, area_basis, estimate)
        return estimate

    split = (split_version, restrict_candidates_to_split_group) if restrict_candidates_to_split_group else None
    tier = "same_district"
    pool = [] if subject.district is None else _fetch_candidate_pool(
        conn, feature_set_version, subject.property_type, area_basis, subject_property_id, subject.district,
        restrict_to_split=split)
    n_same_district = len(pool)
    if len(pool) < MIN_COMPARABLES:
        tier = "citywide_fallback"
        pool = _fetch_candidate_pool(conn, feature_set_version, subject.property_type, area_basis,
                                     subject_property_id, None, restrict_to_split=split)
    fit = None
    if len(pool) >= MIN_COMPARABLES:
        fits = {} if fits is None else fits
        if subject.property_type not in fits:
            fits[subject.property_type] = fit_area_elasticity(conn, split_version, feature_set_version,
                                                              subject.property_type, area_basis)
        fit = fits[subject.property_type]
    estimate = estimate_from_pool(subject, pool, fit, tier, n_same_district)
    _persist(conn, model_version, split_version, feature_set_version, area_basis, estimate)
    return estimate


def _persist(
    conn: psycopg.Connection, model_version: str, split_version: str, feature_set_version: str, area_basis: str,
    estimate: ComparableEstimate,
) -> None:
    fit = estimate.elasticity
    conn.execute(
        """
        INSERT INTO comparable_estimates
            (subject_property_id, model_version, split_version, feature_set_version, area_basis, status,
             abstain_reason, tier_used, n_comparables_same_district, n_comparables_used,
             elasticity_slope, elasticity_n_obs, elasticity_train_split_version,
             estimated_price_per_m2, estimated_total_price,
             comparable_price_per_m2_low, comparable_price_per_m2_high, ledger)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            estimate.subject_property_id, model_version, split_version, feature_set_version, area_basis,
            estimate.status, estimate.abstain_reason, estimate.tier_used,
            estimate.n_comparables_same_district, estimate.n_comparables_used,
            fit.slope if fit else None, fit.n_obs if fit else None, fit.train_split_version if fit else None,
            estimate.estimated_price_per_m2, estimate.estimated_total_price,
            estimate.comparable_price_per_m2_low, estimate.comparable_price_per_m2_high, Jsonb(estimate.ledger),
        ),
    )
    conn.commit()
