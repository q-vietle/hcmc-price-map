"""Error of five price estimates over 500 random train/test splits.

    python analysis/evaluate_splits.py

Needs no database. Reads the frozen evaluation set of September 2026 and
analysis/data/website_section.csv, and writes to results/:

    errors.csv         median error by method, with 95% intervals
    comparisons.csv    paired differences between methods, with 95% intervals
    chosen_k.csv       how often each K was chosen
    split_errors.csv   the median error of every method in every split
    duplicates.csv     the same test when probable repeats of an ad are left out

Each split holds out a quarter of the properties in every district. All fitting,
including the choice of K, uses the training rows of that split only. The
intervals come from resampling whole districts, because prices inside one
district move together. They do not cover the choice of training rows.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.modeling.comparable_engine import (  # noqa: E402
    MIN_COMPARABLES, Rows, adjusted_prices, distances, fit_training_rows, nearest_medians, to_rows)
from src.modeling.frozen_evaluation import attributes, exclusion_reason, price_info  # noqa: E402

INPUTS = ROOT / "data/evaluation_runs/within-district-20260918/inputs.json"
SECTIONS = ROOT / "analysis/data/website_section.csv"
RESULTS = ROOT / "results"
SPLITS, BOOTSTRAPS, SEED = 500, 2000, 3
NEAREST, DISTRICT, MEDIAN, SIZE, SECTION = METHODS = (
    "K most similar listings", "All listings in the district", "District median",
    "Regression: size, district", "Regression: size, district, website section")
REPEATS = ", without probable repeats"  # same size and same total price within 1%
PAIRS = ((NEAREST, DISTRICT), (NEAREST, MEDIAN), (NEAREST, SECTION), (SECTION, SIZE), (DISTRICT, MEDIAN))


def load() -> tuple[pd.DataFrame, list[tuple[np.ndarray, int]]]:
    """Usable properties, and for every type and district the IDs with the number to hold out."""
    records = [r for r in json.loads(INPUTS.read_text(encoding="utf-8"))["records"] if r["split_group"] in ("train", "test")]
    everyone = pd.DataFrame([(r["property_id"], r["property_type_segment"], r["split_district"], r["split_group"] == "test")
                             for r in records], columns=["id", "type", "district", "test"])
    cells = [(c.id.to_numpy(), int(c.test.sum())) for _, c in everyone.groupby(["type", "district"])]
    usable = [r for r in records if exclusion_reason(r) is None]
    frame = pd.DataFrame(to_rows([(attributes(r), price_info(r)) for r in usable])._asdict())
    frame["id"] = [r["property_id"] for r in usable]
    frame = frame.merge(everyone, on="id").merge(
        pd.read_csv(SECTIONS).rename(columns={"property_id": "id"}), on="id", how="left")
    return frame, cells


def regression(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> np.ndarray:
    levels = {c: sorted(train[c].dropna().unique()) for c in columns}
    table = lambda f: np.column_stack([f.log_area] + [(f[c] == v).astype(float) for c in columns for v in levels[c]])  # noqa: E731
    return np.exp(Ridge(alpha=1).fit(table(train), np.log(train.price)).predict(table(test)))


def estimates(train: pd.DataFrame, test: pd.DataFrame, fit) -> pd.DataFrame:
    """Estimates for the test rows. The last three columns leave out probable repeats of the same ad."""
    pool, subject = (Rows(*(f[c].to_numpy() for c in Rows._fields)) for f in (train, test))
    distance, prices = distances(subject, pool), adjusted_prices(subject, pool, fit)
    total = lambda r: (np.log(r.price) + r.log_area)  # noqa: E731
    repeat = ((np.abs(subject.log_area[:, None] - pool.log_area) < .01) & (np.abs(total(subject)[:, None] - total(pool)) < .01))
    same = test.district.to_numpy()[:, None] == train.district.to_numpy()
    out = {}
    for suffix, allowed in (("", np.ones_like(same)), (REPEATS, ~repeat)):
        inside = same & allowed
        enough = inside.sum(axis=1) >= MIN_COMPARABLES
        usable = np.where(np.where(enough[:, None], inside, allowed), distance, np.inf)
        nearest, everyone = nearest_medians(prices, usable, (fit.k, None)).T
        out[NEAREST + suffix] = np.where(enough, nearest, everyone)  # K is only used inside a district
        out[DISTRICT + suffix] = everyone
        out[MEDIAN + suffix] = nearest_medians(np.broadcast_to(pool.price, distance.shape), usable, (None,))[:, 0]
    result = pd.DataFrame(out, index=test.index)
    result.insert(3, SIZE, regression(train, test, ["district"]))
    result.insert(4, SECTION, regression(train, test, ["district", "section"]))
    return result


def weighted_medians(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Median of `values` for each row of whole-number weights, as if values were repeated."""
    order = np.argsort(values)
    values, total = values[order], np.cumsum(weights[:, order], axis=1)
    n = total[:, -1:]
    return (values[(total <= (n - 1) // 2).sum(1)] + values[(total <= n // 2).sum(1)]) / 2


def run(frame: pd.DataFrame, cells: list, splits: int = SPLITS):
    """Median error per split, the chosen K, bootstrap averages by type, and districts by type."""
    pick, resample = np.random.default_rng(SEED), np.random.default_rng(SEED)
    places = {t: np.array(sorted(g.district.unique())) for t, g in frame.groupby("type")}
    draws = {t: resample.multinomial(len(p), np.full(len(p), 1 / len(p)), size=BOOTSTRAPS) for t, p in places.items()}
    split_errors, chosen, boot = [], [], {}
    for number in range(splits):
        held = {i for ids, n in cells for i in pick.choice(ids, n, replace=False)}
        test_row = frame.id.isin(held)
        for kind, rows in frame.groupby("type"):
            train, test = rows[~test_row[rows.index]], rows[test_row[rows.index]]
            fit = fit_training_rows(Rows(*(train[c].to_numpy() for c in Rows._fields)), train.district.to_numpy(), "")
            errors = 100 * estimates(train, test, fit).div(test.price, axis=0).sub(1).abs()
            split_errors.append({"split": number, "type": kind, "n_test": len(test), **errors.median()})
            chosen.append((kind, "whole district" if fit.k is None else fit.k))
            weights = draws[kind][:, np.searchsorted(places[kind], test.district)]
            for m in errors:
                boot[kind, m] = boot.get((kind, m), 0) + weighted_medians(errors[m].to_numpy(), weights) / splits
    return pd.DataFrame(split_errors), chosen, boot, {t: len(p) for t, p in places.items()}


def interval(values: np.ndarray) -> tuple[float, float]:
    return tuple(np.nanpercentile(values, [2.5, 97.5]))


def error_table(splits: pd.DataFrame, boot: dict, districts: dict, methods: tuple) -> pd.DataFrame:
    rows = [(kind, m, g[m].mean(), *interval(boot[kind, m]), g.n_test.mean(), districts[kind])
            for kind, g in splits.groupby("type") for m in methods]
    return pd.DataFrame(rows, columns=["type", "method", "median_error_pct", "low", "high", "tested_per_split", "districts"])


def comparison_table(splits: pd.DataFrame, boot: dict) -> pd.DataFrame:
    rows = [(kind, a, b, (g[a] - g[b]).mean(), *interval(boot[kind, a] - boot[kind, b]), (g[a] < g[b]).mean())
            for kind, g in splits.groupby("type") for a, b in PAIRS]
    return pd.DataFrame(rows, columns=["type", "method", "compared_with", "difference_points", "low", "high", "share_of_splits_better"])


def save(table: pd.DataFrame, name: str, digits: int = 2) -> None:
    table.round(digits).to_csv(RESULTS / name, index=False, lineterminator="\n")


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    frame, cells = load()
    splits, chosen, boot, districts = run(frame, cells)
    save(splits[["split", "type", "n_test", *METHODS]], "split_errors.csv")
    save(error_table(splits, boot, districts, METHODS), "errors.csv")
    save(comparison_table(splits, boot), "comparisons.csv")
    k = pd.DataFrame(chosen, columns=["type", "k"]).groupby("type").k.value_counts(normalize=True)
    save(k.rename("share_of_splits").reset_index(), "chosen_k.csv", 3)
    save(error_table(splits, boot, districts, tuple(m + REPEATS for m in METHODS[:3])), "duplicates.csv")
    for name in ("errors", "comparisons", "chosen_k", "duplicates"):
        print(f"\n{name}\n" + pd.read_csv(RESULTS / f"{name}.csv").to_string(index=False))


if __name__ == "__main__":
    main()
