# Methods

How the price map is built and tested. The [README](../README.md) has the results.

## Scope

- Land, houses and apartments offered for sale. Rentals are excluded by the section of the website and by the text of the ad.
- Ho Chi Minh City within its boundary before the merger of 2025: 22 districts, with Districts 2 and 9 and Thu Duc combined into
  Thu Duc City.
- Listings collected from September 12 to 18, 2026. A test over time would need several months of data.

## Data flow

| Step | Code | Reads | Writes |
|---|---|---|---|
| Collection | `src/collection/` | public listing pages | raw listings (JSONL, not in git) |
| Storage, extraction, checks | `src/db/pipeline.py`, `src/extraction/`, `src/validation/` | raw listings | `raw_listings`, `extracted_listings`, `validated_listings` |
| Matching | `src/property_resolution/` | validated listings | `properties`, `property_memberships`, `property_snapshots` |
| Position | `src/geospatial/` | ward, district, street | `property_geocodes` |
| Features | `src/features/` | the tables above | `feature_snapshots` |
| Estimates | `src/modeling/comparable_engine.py` | features, prices | `comparable_estimates` |
| Map files | `src/export_map_data.py` | the database | `app/data/` |

PostgreSQL is the only source for every step after collection. History tables are append-only: a correction adds a dated row,
so an earlier result can be traced to its inputs. The map page has no server. It reads the files in `app/data/`.

## Collection

All requests go through `PoliteFetcher` (`src/collection/base.py`): robots.txt is checked, requests are at least 1.5 seconds
apart, and each page is kept on disk so that it is requested once. A 403 or 429 answer is never retried. Sites that block
automated access, exclude AI crawlers or forbid storing content in their terms are not used (`config/settings.yaml` lists them).

## Extraction

The language model returns the property type, sale or rent, street, ward, district, legal status, frontage and similar fields as
JSON, each with a quote from the ad. A quote that does not occur in the ad is flagged. If the model is unreachable or its answer
is invalid, a rule-based parser takes over.

Price and area always come from `src/normalization.py`. Prices outside 10 million to 500 billion dong are treated as missing.
Ads that describe several properties, or offer sale and rent at two prices, are set aside for a person to decide.

**Accuracy is not established yet.** The only check so far compares 74 ads with labels made by an AI model
([extraction_accuracy.json](extraction_accuracy.json)). They agree on 95% of property types and districts, 92% of prices, 72% of
areas and 66% of wards. Two automated readings can share the same mistakes, so these shares say little about true accuracy. They do
suggest that areas and wards need the closest look. For a proper check:

```bash
python -m src.qa.label_sheet make --n 150   # an Excel sheet to fill in by hand (stays out of git)
python -m src.qa.label_sheet score          # share correct by field, with 95% intervals
```

## Matching

Listings of the same type in the same ward are compared in pairs. The score is a weighted sum of location (0.35), text (0.30),
size (0.20) and price (0.15). A pair with a score of 0.75 or more is joined unless the two listings contradict each other:

- different project names or numbers of bedrooms,
- sizes more than 2.5% apart or total prices more than 10% apart,
- different vertical stacks in the same building ("trục 05" and "trục 09").

The contradiction check covers all members of both groups, so a listing without a bedroom count cannot link a two-bedroom and a
three-bedroom apartment. A group in which a project name is missing is marked as unverified and is left out of the estimates.

The weights and limits were set by hand. The size and price limits come from reading the 39 groups formed with a 20% size limit
and no price limit; 20 of them were split into 42 properties ([recheck.json](../results/recheck.json)). Precision and recall on
new listings are unknown. Measuring them needs a sample of pairs from all score levels, labeled by a person.

## Position

Nominatim is asked for "street, ward, district", then "ward, district", then "district". The first level that returns a result
sets the precision. No position is treated as an address.

`sql/check_geocodes.sql` compares each position with 2020 district polygons (`ST_Contains`, `ST_Distance`) and finds the nearest
metro station (`<->` with a GiST index). Positions more than 250 m outside the district named in the ad are dropped from the map.

| Level | Positions | Outside the stated district |
|---|---:|---:|
| Ward | 456 | 101 (22%) |
| District | 436 | 53 (12%) |
| Street | 97 | 1 (1%) |

The district outliers are all Thu Duc City and Cu Chi, where the search returned one wrong point for every property. A ward
position can also be wrong inside the right district, which this check cannot see. The estimates use the district from the ad and
do not depend on positions.

## Estimates

1. Pool: priced properties of the same type in the same district. With fewer than 3, all of that type in the city.
2. Distance: |difference in log size| + 0.3 if the bedroom counts differ + |difference in log frontage| where both are known.
3. Adjustment: a regression of log price per m² on log size, fitted on training data, moves each price to the size of the subject.
   If both properties have a known frontage, both slopes come from the regression with size and frontage.
4. Estimate: the median adjusted price of the K nearest properties. The range shown is the middle half of the same prices. It
   describes the comparables and is not a prediction interval.

K comes from five-fold cross-validation, repeated ten times, on the training data of each property type. The candidates are 3, 5,
8, 12, 20 and the whole district, and the criterion is the mean absolute log error. The city-wide pool is always used whole.

## Evaluation

The evaluation set was frozen on September 18, 2026 (`data/evaluation_runs/`). It holds 727 priced properties, of which 673 are in
districts with enough listings for the test and pass the checks above. It predates the split of the 20 groups and has three plots
in Cu Chi filed under Tan Phu District because of a similar commune name. Both affect only a few properties.

- **Within districts.** 500 random splits, each holding out a quarter of the properties in every district. All fitting uses the
  training part of the split. `analysis/evaluate_splits.py` writes the tables in `results/`.
- **New districts.** One split with whole districts held out, so every estimate uses the city-wide pool.
- **Intervals.** Districts are drawn with replacement 2,000 times and the median error is recomputed for each draw, because prices
  within a district are related. The intervals do not include the variation from the choice of training data.
- **Repeated ads.** An unmatched repeat in the training part would make a test too easy. Leaving out training listings with the
  same size and total price (within 1%) changes the errors by at most 0.3 points ([duplicates.csv](../results/duplicates.csv)).
- **Chosen K.** Over the 500 splits K was mostly 8 or 12 ([chosen_k.csv](../results/chosen_k.csv)).

`python -m src.modeling.frozen_evaluation replay data/evaluation_runs/<name>` repeats a saved test and compares every number with a
tolerance of one part in a billion.

## Running the pipeline

```bash
pip install -e ".[dev]"
docker compose up -d
python -m src.db.migrate                               # creates the tables
python -m src.db.migrate --database hcmc_land_test     # only for the database tests

python -m src.collection.periodic_run run --limit 100
python -m src.property_resolution.cli resolve --version NAME
python -m src.property_resolution.cli snapshot --version NAME --window-start 2026-01-01 --window-end 2027-01-01
python -m src.geospatial.cli geocode --version NAME
python -m src.features.cli snapshot-all
python -m src.modeling.dataset_split_cli build --version SPLIT
python -m src.geospatial.check_geocodes

python -m src.export_map_data --split-version SPLIT
python -m src.export_verification_data \
    --within-district-run data/evaluation_runs/within-district-20260918/results.json \
    --district-holdout-run data/evaluation_runs/district-holdout-20260918/results.json
python -m src.export_public_map --out DIR              # the reduced copy for the website
```

The model runs in Ollama (`ollama pull qwen2.5:7b`). Without it, extraction uses the rules only.

## Sources

- Listings: mogi.vn, muaban.net, homedy.com.
- District polygons: geoBoundaries, Viet Nam ADM2 2020, from OCHA ROAP and the Government of Viet Nam, CC BY 3.0 IGO.
- Schools, hospitals, markets, parks and geocoding: OpenStreetMap contributors, ODbL.
