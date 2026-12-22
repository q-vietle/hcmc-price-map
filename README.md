# Ho Chi Minh City price map

A map of asking prices for homes and land in Ho Chi Minh City, built from 971 public listings on three websites.
A Python pipeline collects the listings, extracts their fields with a local language model and a rule-based parser, joins
repeated ads, checks positions in PostGIS, and estimates each price from the most similar listings in the district.
On held-out listings the median error is 20% for apartments, 26% for houses and 34% for land.

**[Open the map](https://q-vietle.github.io/projects/hcmc-map/)** · [Methods](docs/IMPLEMENTATION.md) · [Results as CSV](results/)

<p align="center"><img src="docs/figures/districts.png" width="860" alt="Median asking price by district for apartments, houses and land. Prices are highest in the center"></p>

Median asking price by district, in million dong per m². Gray districts have fewer than five prices.

## From a listing to the map

```
listing page → fields → checks → matching → position → estimate → map files
```

**Fields.** A local model (qwen2.5:7b) reads the street, ward, district and property type and quotes the text it used.
Prices and areas are parsed by rules from the site's own price and area fields, because the model sometimes misread the
Vietnamese words for million and billion.

**Matching.** The same home is often posted more than once. Two listings are joined when location, text, size and price are
similar and nothing contradicts it: sizes may differ by 2.5% and prices by 10%. These limits come from a review of 39 groups
formed with a wider size limit of 20%. Twenty of the groups contained different homes by the new limits, often neighboring
apartments in one building, and were split.

**Position.** Most ads name a ward or a district and no street. Ward numbers repeat across the city, so a geocoder can return
the right number in the wrong district. A PostGIS query ([sql/check_geocodes.sql](sql/check_geocodes.sql)) compares every
position with the boundary of the district named in the ad. At ward level 22% of the positions fell outside it, typically by
4 km. The map drops those positions and shows the properties at district level.

## What the listings contain

The cheapest land is a useful first check. Three plots of about 3,500 m² ask 0.1 million dong per m², while other land in the
same district has a median of 86 million. A gap of about 900 times suggests a total typed in millions instead of billions.

<p align="center"><img src="docs/figures/land.png" width="780" alt="Plot size against asking price per square meter. Farmland is far cheaper than other land, and three plots sit at 0.1 million dong"></p>

Another 40 plots ask less than 10 million, too many to be typing errors. Thirteen of them are listed as farmland. The websites
keep farmland, building plots, alley houses and main-street houses in separate sections, and prices follow those sections:

<p align="center"><img src="docs/figures/sections.png" width="820" alt="Asking price by website section. Main-street houses have a median of 194 million dong per square meter, alley houses 110 million, farmland 4 million"></p>

A house on a main street has a median of 194 million dong per m², compared with 110 million in an alley. An estimate that only
knows "house" and "land" mixes these groups, which makes the choice of comparable listings important.

## How a price is estimated

For each property the pipeline takes listings of the same type in the same district and ranks them by similarity in size,
bedrooms and frontage. It keeps the K most similar, adjusts their prices for the difference in size, and reports the median.
Cross-validation on training data sets K, currently 8 for apartments and 12 for houses and land. With fewer than three
listings in the district, the estimate uses the whole city.

## How well it works

Each of 500 random splits holds out a quarter of the listings in every district. K and the size adjustment are chosen from the
training listings of that split only, so held-out listings never influence K.

| Median error (95% interval) | Apartments | Houses | Land |
|---|---:|---:|---:|
| Most similar listings (used on the map) | 20% (16–27) | 26% (21–39) | 34% (25–42) |
| All listings in the district, adjusted for size | 21% (17–27) | 30% (24–42) | 45% (32–55) |
| District median | 22% (16–33) | 30% (24–41) | 38% (28–50) |
| Regression on size and district | 21% (18–26) | 31% (24–42) | 41% (28–50) |
| Regression on size, district and website section | 20% (17–26) | 27% (22–36) | 37% (26–47) |
| Listings tested per split | 56 | 40 | 73 |

<p align="center"><img src="docs/figures/errors.png" width="860" alt="Median error of four methods for apartments, houses and land with 95 percent intervals. The intervals overlap"></p>

The intervals come from resampling whole districts, 16 for apartments and 12 for houses and land.

Keeping only the similar listings matters most for land, where it lowers the error by 12 points (interval 2 to 16) compared with
using the whole district. Compared with the plain district median, the method is ahead by 2 points for apartments, 4 for houses
and 5 for land, but all three intervals include zero. This sample is too small to show a reliable gain over the median.

The website section lowers the error of a regression by 4 points for houses (0.3 to 9) and 3 points for land (1 to 6). The
similarity ranking does not use the section yet.

In a district without any listings of its own, the errors rise to 30%, 38% and 70%.

## Limits

- These are asking prices from September 12 to 18, 2026. Sale prices are not public.
- For a single plot of land the error is too large to rely on. The map is better suited to comparing districts and to finding the
  listings behind a price.
- The accuracy of the extracted fields and of the matching has not been measured against labels made by a person. Compared with
  labels made by another AI model on 74 ads, 92% of prices and 72% of areas agree, so areas need the closest look.
  `src/qa/label_sheet.py` prepares the sheet for that check.
- The method was developed on the same listings that it is tested on. New listings would be a stricter test.

## Data and permission

The collectors read public pages of mogi.vn, muaban.net and homedy.com, check robots.txt and wait between requests. The project
is not commercial. The repository holds prices, sizes and districts with the ID of each ad. It holds no ad text, names, phone
numbers or addresses. robots.txt allows the pages used here. The sites' terms of use have not been reviewed in detail, and I will remove
data at the request of a site or a seller.

## Run it

No database is needed for the map, the test or the figures:

```bash
pip install -e ".[dev]"
python -m http.server 8000 --directory app     # the map, at http://localhost:8000
python -m src.modeling.frozen_evaluation replay data/evaluation_runs/within-district-20260918
python analysis/evaluate_splits.py             # the table above, about one minute
python analysis/figures.py                     # charts and results/readme_numbers.json
pytest
```

The full pipeline needs PostgreSQL with PostGIS, and Ollama for the language model. The steps are in
[docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md#running-the-pipeline).

```
analysis/   evaluation over 500 splits, figures        sql/    position check in PostGIS
src/        collection, extraction, matching, model    app/    map page and its data
results/    every number in this README                tests/  tests, about 100 of them with a database
```
