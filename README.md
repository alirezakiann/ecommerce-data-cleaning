# E-Commerce Catalog Data Cleaning & Standardization Pipeline

End-to-end, reproducible pipeline that cleans the Kaggle dataset **Dirty E-Commerce Data [80,000+ Products]**
(scraped SHEIN catalog, 21 raw CSV files, 82,105 rows) with Python and pandas.
Untrustworthy records are **quarantined with a reason, never silently deleted**, and automated data-quality
assertions make the pipeline fail if the output is not standard.

## What was wrong with the data (found in `notebooks/01_eda_profiling.ipynb`)
- **Schema drift:** 18 of 21 files have a different column layout; columns such as `color_count`, `rank_title` are missing in some files.
- **Split product title:** the title is in `goods_title_link` for most rows but in `goods_title_link_jump` (+ URL) for others.
- **No product ID**, URL available for ~1% of rows -> a product key has to be built.
- **Prices/discounts are text** (`$2.03`, `-22%`), ranking/sales info is free text (`#4 Best Sellers`, `5.6k+ sold recently`).
- **Duplicates:** 5,711 exact duplicate groups (6,226 extra rows), more than half of them spanning several category files.
- **Placeholder price outlier** (`$888,888`) that single-handedly distorts the average price.
- Mostly-empty / constant image-URL columns.

## Pipeline
| Step | Where | What it does |
|---|---|---|
| 1. Ingest & schema alignment | `src/clean.py` | all columns read as strings, snake_case, schema report, `source_file` lineage |
| 2. Profiling | `notebooks/01_eda_profiling.ipynb` | nulls, text-typed numbers, title split, outliers, noise, duplicates |
| 3. Cleaning & feature extraction | `src/clean.py`, `src/pipeline.py` | `product_name` (coalesce), `category` (from file name), `price_usd`, `discount_pct`, `has_discount`, `price_before_discount_usd`, `rank_num/type/category`, `sold_recently_min`, `color_count` |
| 4. Quarantine | `src/clean.py` | bad rows -> `products_quarantine.csv` + `quarantine_reason` |
| 5. De-duplication | `src/clean.py` | one row per product (`name + price`), keeps the most complete listing; `n_listings` and `all_categories` preserve what was merged |
| 6. Validation | `src/validate.py` | raises `DataQualityError` when a rule is violated |
| 7. Impact analysis | `src/analyze.py`, `notebooks/02_cleaning_and_impact.ipynb` | before vs after statistics, category insights |

## Data-quality rules enforced (`src/validate.py`)
unique non-null `product_key` | non-empty `product_name` | `price_usd` > 0 and <= 10,000 (no placeholder prices) |
`0 <= discount_pct <= 100` | category never empty | no HTML/emoji/extra whitespace in names | lineage column present.
Quarantine reasons: `missing_name_and_price`, `missing_name`, `missing_price`, `unparseable_price`, `nonpositive_price`,
`price_outlier`, `non_usd_currency`, `discount_out_of_range`.

## Results (real run on the full dataset)
| Metric | Before | After |
|---|---|---|
| Rows / listings | 82,105 | **73,455** |
| Mean price (USD) | 22.52 | **11.72** |
| Median price (USD) | 5.95 | 5.99 |
| Max price (USD) | 888,888 | **2,399.99** |
| Mean discount % (discounted items) | 22.11 | 22.03 |

- **10.54%** of raw rows were duplicate or unusable: **8,635** duplicate listings removed (10.52%), **15** records quarantined (0.02%: 12 missing name, 2 missing name and price, 1 placeholder price). **4,382** products appear in several category files and are kept once (`all_categories` preserves where).
- **One placeholder listing (`$888,888`) almost doubled the average price.** It alone contributed about $10.83 to the raw mean; the median barely moved, which is why the mean was the misleading statistic. In the `home textile` category the naive mean was **$239.59** vs a real **$10.99**.
- Discount fields were already well formed (`-22%`), so cleaning left discount statistics practically unchanged; the value of the pipeline is in schema alignment, the split title column, de-duplication and outlier handling.
- 18 of 21 files have a different schema; 9 automated validation checks pass on the output.

![mean price before vs after](reports/figures/price_before_after.png)

### Business insights (cleaned data)
- 44.6% of products cost under $5; only 2.7% cost more than $50.
- Discounting is widespread: ~67% of products show a discount (mean depth ~22%). Shoes (97%), kids (99%), bags (97%) and beauty (94%) are discounted almost universally, while electronics, automotive and home textile are around 33-38%.
- Discount depth is U-shaped across price tiers: 26% (<$5), 20%, 16% ($10-20), 24%, 32% (>$50).
- Appliances have the highest median price ($16.50), electronics/beauty/office supplies the lowest (~$2.2).
- Caveat: a `0%` best-seller share for *baby and maternity* / *automotive* and a missing sales median for *swimwear* come from files that lack the ranking / selling-proposition columns (schema drift), not from the business; they are reported as missing, not zero.

![category summary](reports/figures/category_summary.png)

## Limitations
- `product_key` = lower-cased name + price: two different SKUs with identical title and price would be merged.
- Listings with plausible but suspicious prices (e.g. a luxury-brand bag at $2,305 in *office supplies*) are kept; only values above `max_price` (10,000) or placeholder-looking numbers are quarantined. A per-category IQR flag would be a natural next step.
- Snapshot data: prices and sales counts are as of the scrape date.

## Design decisions
- Everything is read as **strings** first so nothing is silently coerced.
- **Category = file name** (the dataset is split per category), cleaned with a regex (`us-shein-baby_and_maternity4433.csv` -> `baby and maternity`).
- **Product key = lower-cased name + price.** Same name at a different price is kept as a different listing. Products appearing in several category files are kept once; all categories are listed in `all_categories`.
- **Missing discount means "no discount shown"**, so `discount_pct` stays null and `has_discount` is `False`; mean discount is reported for discounted items.
- `"-22%"` is parsed as a 22% discount (magnitude); plain negative numbers would stay visible and be quarantined.
- Price outliers: prices above `max_price` (default 10,000, configurable) or placeholder-looking values (`888888`) are quarantined, not deleted.
- Dropped columns (constant/sprite image URLs, no analytical value): `blackfridaybelts_bg_src`, `product_locatelabels_img_src`.

## How to run
**Colab:** open `notebooks/01_eda_profiling.ipynb` / `02_cleaning_and_impact.ipynb`. The setup cell clones/uploads the repo and downloads the data with `kagglehub`.
**Local:** `pip install -r requirements.txt`, put the CSVs in `data/raw/`, run the notebooks from the repo root.
Outputs: `data/processed/products_clean.csv`, `data/processed/products_quarantine.csv`, `reports/`.
Tests: `python -m pytest tests` (parsers, quarantine and validation rules).

## Stack
Python, pandas, NumPy, regex, matplotlib, pytest.
