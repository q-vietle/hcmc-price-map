"""Figures and numbers for the README.

    python analysis/figures.py

Run analysis/evaluate_splits.py first. Reads its tables, the frozen evaluation
set, analysis/data/ and the exported map data. Writes docs/figures/ and
results/readme_numbers.json. Needs no database.
"""

from __future__ import annotations

import csv
import json

import matplotlib
import numpy as np
import pandas as pd

import evaluate_splits as evaluation
from evaluate_splits import attributes

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

ROOT, RESULTS = evaluation.ROOT, evaluation.RESULTS
FIGURES = ROOT / "docs/figures"
BLUE, ORANGE, PALE, GREY, INK = "#257de0", "#f47230", "#b9cfe8", "#9a9a9a", "#191919"
plt.rcParams.update({
    "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 11})

SECTIONS = [("land", "farmland", "farmland"), ("land", "warehouse land", "warehouse land"),
            ("land", "residential plot", "residential plot"), ("land", "plot in a project", "plot in a project"),
            ("land", "on a main street", "land on a main street"), ("house", "villa", "villa"),
            ("house", "house in an alley", "house in an alley"), ("house", "on a main street", "house on a main street"),
            ("apartment", "flat", "apartment")]
TYPING_ERROR = 0.5  # million dong per m2; the next cheapest plot asks more than twice this


def priced_homes() -> pd.DataFrame:
    """Every priced property in the frozen set, also in districts too small for the test."""
    records = json.loads(evaluation.INPUTS.read_text(encoding="utf-8"))["records"]
    rows = [(r["property_id"], r["property_type_segment"], r["split_district"], attributes(r).log_area, r["price_snapshot"]["price_per_m2_median"])
            for r in records if r["price_snapshot"] and r["price_snapshot"]["price_per_m2_median"] and attributes(r).log_area]
    homes = pd.DataFrame(rows, columns=["property_id", "type", "district", "log_area", "price"])
    homes = homes[homes.type.isin(["apartment", "house", "land"])].merge(pd.read_csv(evaluation.SECTIONS), on="property_id", how="left")
    return homes.assign(area=np.exp(homes.log_area), million=homes.price / 1e6)


def map_figure(places: list[dict]) -> None:
    """Median asking price by district. Drawn from polygons, so it needs no map server."""
    shapes = json.loads((ROOT / "data/reference/hcmc_districts_2020.geojson").read_text(encoding="utf-8"))["features"]
    priced = pd.DataFrame([(p["property_type"], p["district"], p["price_per_m2_median"] / 1e6) for p in places if p["price_per_m2_median"]],
                          columns=["type", "district", "million"])
    scale = LogNorm(20, 300)
    colours = LinearSegmentedColormap.from_list("price", ["#eaf1fa", PALE, BLUE, "#0b3f7d"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.6), layout="constrained")
    for ax, (kind, title) in zip(axes, (("apartment", "Apartments"), ("house", "Houses"), ("land", "Land"))):
        table = priced[priced.type == kind].groupby("district").million.agg(["size", "median"])
        table = table[table["size"] >= 5]["median"]
        for shape in shapes:
            name = shape["properties"]["district"]
            parts = shape["geometry"]["coordinates"]
            parts = parts if shape["geometry"]["type"] == "MultiPolygon" else [parts]
            merged = name == "Thành phố Thủ Đức"  # three districts became one in 2021
            fill = colours(scale(table[name])) if name in table else "#ececec"
            for part in parts:
                ax.fill(*np.array(part[0]).T, lw=.6, edgecolor=fill if merged else "white", facecolor=fill)
        ax.set(xlim=(106.54, 106.89), ylim=(10.68, 10.905), title=title, aspect=1 / np.cos(np.radians(10.8)))
        ax.set_axis_off()
    bar = fig.colorbar(ScalarMappable(scale, colours), ax=axes, shrink=.9, pad=.01, ticks=[20, 50, 100, 200, 300], format="%d")
    bar.set_label("Median asking price\n(million dong per m²)", color="#666666")
    bar.outline.set_visible(False)
    bar.ax.minorticks_off()
    fig.savefig(FIGURES / "districts.png")


def section_figure(homes: pd.DataFrame) -> dict:
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8.6, 4))
    medians = {}
    for i, (kind, section, label) in enumerate(SECTIONS[::-1]):
        price = homes[(homes.type == kind) & (homes.section == section) & (homes.million > TYPING_ERROR)].million
        medians[label] = price.median()
        strong = label in ("house in an alley", "house on a main street")
        ax.scatter(price, i + rng.uniform(-.18, .18, len(price)), s=13, color=BLUE if strong else PALE, lw=0, alpha=.75)
        ax.plot([price.median()] * 2, [i - .33, i + .33], color=INK, lw=2)
        ax.text(1900, i, f"{price.median():.0f}", va="center", ha="right", color=INK)
    ax.text(1900, len(SECTIONS) - .35, "median", ha="right", color="#666666")
    ax.set(xscale="log", xlim=(.8, 1200), xlabel="Asking price, million dong per m²")
    ax.set_yticks(range(len(SECTIONS)), [s[2] for s in SECTIONS[::-1]])
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.tick_params(axis="y", length=0)
    ax.set_title("Asking price by section of the website", pad=14)
    fig.savefig(FIGURES / "sections.png")
    return medians


def land_figure(homes: pd.DataFrame) -> dict:
    land = homes[homes.type == "land"]
    farm, wrong = land.section == "farmland", land.million < TYPING_ERROR
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    ax.scatter(land.area[~farm], land.million[~farm], s=22, color=PALE, edgecolor="white", lw=.5, label="Other land")
    ax.scatter(land.area[farm], land.million[farm], s=34, color=ORANGE, edgecolor="white", lw=.5, label="Listed as farmland")
    ax.set(xscale="log", yscale="log", xlabel="Plot size (m²)", ylabel="Million dong per m²")
    ax.set_xticks([30, 100, 300, 1000, 3000, 10000], ["30", "100", "300", "1,000", "3,000", "10,000"])
    ax.set_yticks([.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1,000"])
    ax.annotate(f"{wrong.sum()} plots, probably priced\nin the wrong unit", (3400, .1), (420, .16), color=INK,
                arrowprops=dict(arrowstyle="-", color=GREY))
    ax.set_title("Land listings by plot size and asking price", pad=24)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.01, 1), ncols=2, handletextpad=.2)
    fig.savefig(FIGURES / "land.png")
    odd = land[wrong]
    usual = land[~wrong & land.district.isin(odd.district)].million.median()
    return {"plots": int(wrong.sum()), "size_m2": round(odd.area.median()), "million_per_m2": round(odd.million.median(), 1),
            "district_median_million": round(usual), "times_too_low": round(usual / odd.million.median(), -2)}


def error_figure(errors: pd.DataFrame) -> None:
    shown = [(evaluation.NEAREST, "Most similar listings (used on the map)", BLUE), (evaluation.DISTRICT, "All listings in the district", PALE),
             (evaluation.MEDIAN, "District median", GREY), (evaluation.SECTION, "Regression with website section", ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.7), sharex=True, sharey=True)
    for ax, (kind, title) in zip(axes, (("apartment", "Apartments"), ("house", "Houses"), ("land", "Land"))):
        table = errors[errors.type == kind].set_index("method")
        for i, (method, _, colour) in enumerate(shown[::-1]):
            r = table.loc[method]
            ax.plot([r.low, r.high], [i, i], color=colour, lw=3, alpha=.55, solid_capstyle="round")
            ax.scatter(r.median_error_pct, i, s=55, color=colour, zorder=3)
            ax.text(r.median_error_pct, i + .2, f"{r.median_error_pct:.0f}%", ha="center", color=INK, fontsize=9)
        ax.set(xlim=(0, 60), ylim=(-.5, 3.6), title=title)
        ax.set_yticks(range(4), [s[1] for s in shown[::-1]])
        ax.tick_params(axis="y", length=0)
    axes[1].set_xlabel("Median error on held-out listings (%), with 95% intervals")
    fig.savefig(FIGURES / "errors.png")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    homes = priced_homes()
    medians = section_figure(homes)
    odd = land_figure(homes)
    errors = pd.read_csv(RESULTS / "errors.csv")
    error_figure(errors)

    places = json.loads((ROOT / "app/data/properties_index.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "app/data/manifest.json").read_text(encoding="utf-8"))
    map_figure(places)
    listings = [l for p in places for l in p["listings"]]
    days = pd.to_datetime([l["event_at"] for l in listings], utc=True)
    held_out = json.loads((ROOT / "data/evaluation_runs/district-holdout-20260918/summary.json").read_text(encoding="utf-8"))
    with (RESULTS / "geocode_check.csv").open(encoding="utf-8") as handle:
        positions = {r["geo_precision"]: r for r in csv.DictReader(handle)}
    farm = homes[(homes.type == "land") & (homes.million < 10) & (homes.million > TYPING_ERROR)]
    numbers = {
        "map": {
            "listings_with_a_price": len(listings), "websites": len({l["source"] for l in listings}),
            "properties": len(places), "with_asking_price": manifest["n_properties_with_price"],
            "with_estimate": manifest["estimate_counts"]["n_estimated"],
            "collection_dates_utc": sorted({d.date().isoformat() for d in days}),
            "comparables_per_estimate": manifest["comparables_per_estimate"],
            "positions_dropped": manifest["n_misplaced"],
        },
        "matching": json.loads((RESULTS / "recheck.json").read_text(encoding="utf-8")),
        "positions_outside_the_stated_district_pct": {k: float(r["outside_pct"]) for k, r in positions.items()},
        "priced_properties_in_the_frozen_set": homes.type.value_counts().to_dict(),
        "usable_in_the_test": evaluation.load()[0].type.value_counts().to_dict(),
        "median_million_per_m2_by_section": {k: round(v) for k, v in medians.items()},
        "land_below_10_million": {"plots": len(farm), "listed_as_farmland": int((farm.section == "farmland").sum())},
        "plots_in_the_wrong_unit": odd,
        "median_error_pct_without_listings_in_the_district": {
            k: round(v["overall"]["medape_pct"]) for k, v in held_out["segments"].items()},
    }
    (RESULTS / "readme_numbers.json").write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(numbers, indent=2))


if __name__ == "__main__":
    main()
