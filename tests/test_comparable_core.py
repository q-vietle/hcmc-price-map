"""The estimate itself, without a database."""

import copy
import math

import numpy as np
import pytest

from src.modeling import comparable_engine as engine
from src.modeling.comparable_engine import (
    ElasticityFit, PriceInfo, PropertyAttributes, Rows, choose_k, estimate_from_pool, fit_rows,
)


def _attrs(property_id, area=100.0, bedrooms=2, frontage=None):
    return PropertyAttributes(property_id, "apartment", "D1", math.log(area), bedrooms,
                              math.log1p(frontage) if frontage is not None else None)


def _candidate(property_id, ppm2, area=100.0, bedrooms=2, frontage=None):
    return _attrs(property_id, area, bedrooms, frontage), PriceInfo(ppm2, round(ppm2 * area), "usable", False)


def _rows(area, price, frontage=None, bedrooms=None):
    n = len(area)
    return Rows(np.log(np.asarray(area, float)), np.full(n, np.nan) if bedrooms is None else np.asarray(bedrooms, float),
                np.full(n, np.nan) if frontage is None else np.log1p(np.asarray(frontage, float)), np.asarray(price, float))


def test_slope_needs_ten_rows():
    area = np.arange(10, 20)
    price = 5e7 * area ** -0.35
    assert fit_rows(_rows(area[:9], price[:9])) is None
    fit = fit_rows(_rows(area, price), "v1")
    assert (fit.slope, fit.n_obs, fit.train_split_version) == (pytest.approx(-0.35), 10, "v1")
    assert fit.frontage_slope is None and fit.slope_with_frontage is None


def test_both_slopes_come_from_the_two_variable_fit():
    rng = np.random.default_rng(0)
    area = rng.uniform(40, 400, 30)
    frontage = area ** 0.5 * rng.uniform(0.3, 0.7, 30)  # wide plots are large plots
    price = 5e7 * area ** -0.4 * (1 + frontage) ** 0.8
    fit = fit_rows(_rows(area, price, frontage))
    assert (fit.slope_with_frontage, fit.frontage_slope) == (pytest.approx(-0.4), pytest.approx(0.8))
    assert fit.slope > -0.3  # alone, size also picks up the effect of frontage

    subject = _attrs("subject", area=100.0, frontage=5.0)
    pool = [_candidate("known", 100.0, area=200.0, frontage=10.0)] + [_candidate(f"unknown{i}", 100.0, area=200.0) for i in range(2)]
    shown = {c["property_id"]: c["adjusted_price_per_m2"] for c in
             estimate_from_pool(subject, pool, fit, "same_district", 3).displayed_comparables}
    assert shown["known"] == round(100 * math.exp(-0.4 * math.log(0.5) + 0.8 * (math.log1p(5) - math.log1p(10))))
    assert shown["unknown0"] == round(100 * math.exp(fit.slope * math.log(0.5)))


def test_only_the_k_most_similar_listings_count():
    pool = [_candidate(f"near-{i}", i * 10.0) for i in range(1, 6)] + [_candidate(f"far-{i}", 1000.0, area=300.0) for i in range(7)]
    fit = ElasticityFit(slope=0.0, n_obs=20, train_split_version="v1", k=5)
    estimate = estimate_from_pool(_attrs("subject"), pool, fit, "same_district", 12)
    assert estimate.estimated_price_per_m2 == 30.0
    assert estimate.estimated_total_price == 3000
    assert estimate.n_comparables_used == 5
    assert [c["property_id"] for c in estimate.displayed_comparables] == [f"near-{i}" for i in range(1, 6)]
    whole = estimate_from_pool(_attrs("subject"), pool, ElasticityFit(0.0, 20, "v1"), "same_district", 12)
    assert whole.n_comparables_used == 12 and whole.estimated_price_per_m2 == 1000.0
    assert estimate_from_pool(_attrs("subject"), pool, fit, "citywide_fallback", 0).n_comparables_used == 12


def test_similarity_uses_size_and_bedrooms_and_never_price():
    pool = [_candidate("other-bedrooms", 1.0, bedrooms=3), _candidate("same", 1000.0), _candidate("larger", 10.0, area=110.0)]
    estimate = estimate_from_pool(_attrs("subject"), pool, None, "same_district", 3)
    assert [c["property_id"] for c in estimate.displayed_comparables] == ["same", "larger", "other-bedrooms"]
    assert estimate.estimated_price_per_m2 == 10.0


def test_range_is_the_middle_half_of_the_adjusted_prices():
    pool = [_candidate(f"comp-{i}", i * 10.0, area=200.0) for i in range(1, 6)]
    estimate = estimate_from_pool(_attrs("subject"), pool, ElasticityFit(-1.0, 10, "v1"), "same_district", 5)
    assert [estimate.comparable_price_per_m2_low, estimate.estimated_price_per_m2, estimate.comparable_price_per_m2_high] \
        == pytest.approx([40.0, 60.0, 80.0])


def _market(seed, noise, n=120):
    """Prices follow a curve in size that one slope cannot describe."""
    rng = np.random.default_rng(seed)
    area = np.exp(rng.uniform(3, 7, n))
    price = 5e7 * np.exp(0.5 * (np.log(area) - 5) ** 2 + rng.normal(0, noise, n))
    return _rows(area, price), np.array([f"D{i % 3}" for i in range(n)])


def test_k_is_small_when_only_similar_sizes_are_informative_and_large_when_prices_are_noise():
    assert choose_k(*_market(1, 0.01)) in (3, 5)
    rows, district = _market(1, 0.01)
    flat = rows._replace(price=5e7 * np.exp(np.random.default_rng(2).normal(0, 1, len(district))))
    assert choose_k(flat, district) in (20, None)


def test_choosing_k_gives_the_same_answer_as_estimating_one_property_at_a_time():
    rows, district = _market(3, 0.3, n=60)
    one, others = rows.take([0]), rows.take(np.arange(1, 60))
    same = district[1:] == district[0]
    fit = fit_rows(others)
    distance = np.where(same, engine.distances(one, others), np.inf)
    fast = engine.nearest_medians(engine.adjusted_prices(one, others, fit), distance, (3, 8, None))[0]
    pool = [(PropertyAttributes(str(i), "land", "D", others.log_area[i], None), PriceInfo(others.price[i], None, "unknown", False))
            for i in np.flatnonzero(same)]
    subject = PropertyAttributes("s", "land", "D", one.log_area[0], None)
    for k, value in zip((3, 8, None), fast):
        slow = estimate_from_pool(subject, pool, ElasticityFit(fit.slope, 59, "", k=k), "same_district", len(pool))
        assert slow.estimated_price_per_m2 == pytest.approx(value)


@pytest.mark.parametrize("n_candidates", [0, 1, 2])
def test_too_few_candidates_give_no_estimate(n_candidates):
    pool = [_candidate(f"comp-{i}", 10.0) for i in range(n_candidates)]
    estimate = estimate_from_pool(_attrs("subject"), pool, None, "citywide_fallback", 0)
    assert estimate.status == "abstained" and estimate.estimated_price_per_m2 is None
    assert estimate.abstain_reason == f"only {n_candidates} eligible comparable(s) found city-wide (need >= 3)"


def test_same_inputs_give_the_same_estimate_and_are_not_changed():
    pool = [_candidate(f"comp-{i}", 10.0 + i, area=80.0 + i) for i in range(10)]
    before = copy.deepcopy(pool)
    fit = ElasticityFit(-0.2, 10, "v1", k=5)
    assert estimate_from_pool(_attrs("s"), pool, fit, "same_district", 1) == estimate_from_pool(_attrs("s"), pool, fit, "same_district", 1)
    assert pool == before


@pytest.mark.parametrize("n_candidates", [2, 3])
def test_database_wrapper_falls_back_to_the_city_and_fits_only_when_needed(monkeypatch, n_candidates):
    subject = _attrs("subject")
    pool = [_candidate(f"comp-{i}", 10.0 + i) for i in range(n_candidates)]
    fit = ElasticityFit(-0.2, 10, "train-v1", k=3)
    districts, saved = [], []
    monkeypatch.setattr(engine, "_fetch_latest_attributes", lambda *args: subject)
    monkeypatch.setattr(engine, "_fetch_latest_price", lambda *args: None)

    def fetch_pool(*args, restrict_to_split):
        assert restrict_to_split == ("train-v1", "train")
        districts.append(args[-1])
        return pool

    def fit_from_database(*args):
        assert n_candidates >= 3, "nothing to adjust, so nothing to fit"
        return fit

    monkeypatch.setattr(engine, "_fetch_candidate_pool", fetch_pool)
    monkeypatch.setattr(engine, "fit_area_elasticity", fit_from_database)
    monkeypatch.setattr(engine, "_persist", lambda *args: saved.append(args[-1]))
    estimate = engine.find_comparables(object(), "subject", "train-v1", "features-v1", "model-v1", "usable",
                                       restrict_candidates_to_split_group="train")
    assert saved == [estimate]
    if n_candidates == 3:
        assert districts == ["D1"] and estimate == estimate_from_pool(subject, pool, fit, "same_district", 3)
    else:
        assert districts == ["D1", None] and estimate.status == "abstained"
