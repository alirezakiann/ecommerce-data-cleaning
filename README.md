# E-Commerce Catalog Data Cleaning & Standardization Pipeline

**English** | [فارسی](README.fa.md)

A reproducible Python/pandas pipeline that cleans and standardizes the Kaggle dataset
[*Dirty E-Commerce Data [80,000+ Products]*](https://www.kaggle.com/datasets/oleksiimartusiuk/e-commerce-data-shein)
(a scraped SHEIN catalog: **21 CSV files, 82,105 rows**). Records that cannot be trusted are **quarantined with an explicit
reason instead of being deleted**, and automated data-quality assertions make the pipeline **fail fast** when the output is not standard.

## Highlights

| Metric | Before | After |
|---|---:|---:|
| Rows / listings | 82,105 | **73,455** |
| Mean price (USD) | 22.52 | **11.72** |
| Median price (USD) | 5.95 | 5.99 |
| Max price (USD) | 888,888 | **2,399.99** |
| Mean discount % (discounted items) | 22.11 | 22.03 |
| Share of items with a discount | 66.96% | 66.84% |

- **10.54%** of raw rows were duplicate or unusable: **8,635** duplicate listings removed (10.52%) and **15** records quarantined (0.02%).
- **One placeholder listing priced at $888,888 nearly doubled the average price.** It alone added about $10.83 to the raw mean
  (888,888 / 82,103 priced rows). The median barely moved, which is why the mean was the misleading statistic.
  In *home textile* the naive mean price was **$239.59** versus a real **$10.99**.
- **4,382 products** are listed in several category files; they are kept once and every category is preserved in `all_categories`.
- **18 of 21 files** have a different column layout; the product title is split across two columns.
- Discount fields were already well formed (`-22%`), so cleaning barely changed discount statistics. The value of the pipeline
  lies in schema alignment, title recovery, de-duplication and outlier handling, not in discount parsing.

![Mean price by category: before vs after](reports/figures/price_before_after.png)

## Problems found in the raw data (`notebooks/01_eda_profiling.ipynb`)

1. **Schema drift:** 17 different column layouts across 21 files (e.g. `color_count`, `rank_title`, `rank_sub`, `selling_proposition` missing in some files).
2. **Split product title:** the title is in `goods_title_link` for 81,427 rows and in `goods_title_link_jump` for 664 rows (14 rows have neither).
3. **No product ID**, and a URL for only ~1% of rows, so a product key has to be built.
4. **Text-typed numbers:** price `$2.03`, discount `-22%`, rank `#4 Best Sellers`, sales `5.6k+ sold recently`, promo `Save $0.70`.
5. **Exact duplicates:** 5,711 duplicate groups (6,226 extra rows); 3,126 of the groups span several category files.
6. **Placeholder price outlier:** `$888,888` on a junk listing ("This Is A Very Goods Product Name A A A A !!! 00000 ...").
7. **Text noise:** 1,062 titles with non-ASCII characters, 2,712 with double spaces, 6 with HTML tags.
8. **Low-value columns:** constant or sprite image-URL columns (95%+ null).

## Pipeline

| Step | Module | What it does |
|---|---|---|
| 1. Ingest & schema alignment | `src/clean.py` | reads every column as string, snake_case headers, schema report, `source_file` lineage |
| 2. Profiling | `notebooks/01_eda_profiling.ipynb`, `src/analyze.py` | nulls, text-typed numbers, title split, outliers, noise, duplicates |
| 3. Cleaning & feature extraction | `src/clean.py`, `src/pipeline.py` | `product_name` (coalesce of two columns), `category` (from file name), `price_usd`, `discount_pct`, `has_discount`, `price_before_discount_usd`, `rank_num` / `rank_type` / `rank_category`, `sold_recently_min`, `color_count` |
| 4. Quarantine | `src/clean.py` | untrusted rows go to `products_quarantine.csv` with `quarantine_reason` |
| 5. De-duplication | `src/clean.py` | one row per product; keeps the most complete listing; `n_listings` and `all_categories` preserve what was merged |
| 6. Validation | `src/validate.py` | raises `DataQualityError` when a rule is violated |
| 7. Impact analysis | `src/analyze.py`, `notebooks/02_cleaning_and_impact.ipynb` | before vs after statistics and category insights |

### Data-quality rules enforced

Unique and non-null `product_key` · non-empty `product_name` · `0 < price_usd <= 10,000` · `0 <= discount_pct <= 100` ·
non-empty category · no HTML/emoji/extra whitespace in names · lineage column present (9 checks).

Quarantine reasons: `missing_name_and_price`, `missing_name`, `missing_price`, `unparseable_price`, `nonpositive_price`,
`price_outlier`, `non_usd_currency`, `discount_out_of_range`.
In this run: 12 × `missing_name`, 2 × `missing_name_and_price`, 1 × `price_outlier`.

## Business insights (cleaned data)

- **Price structure:** 44.6% of products cost under $5 and only 2.7% cost more than $50. Appliances have the highest median price ($16.50);
  beauty, electronics and office supplies the lowest (about $2.2-2.3).
- **Discounting is pervasive:** about 67% of products show a discount, with a mean depth of about 22%. Kids (98.8%), shoes (97.0%), bags (96.7%),
  swimwear (94.5%) and beauty (93.9%) are discounted almost universally, versus 33-38% for automotive, electronics, home textile and office supplies.
- **Discount depth is U-shaped across price tiers:** 26.2% (<$5), 20.2% ($5-10), 15.7% ($10-20), 24.1% ($20-50), 32.1% (>$50).
- **Caveat:** a 0% best-seller share for *baby and maternity* / *automotive* and a missing sales median for *swimwear* come from files that lack the
  ranking / selling-proposition columns (schema drift). They are reported as missing, not as zero.

![Category summary](reports/figures/category_summary.png)

## Repository structure

```
ecommerce-data-cleaning/
├── notebooks/
│   ├── 01_eda_profiling.ipynb          # how dirty is the data?
│   └── 02_cleaning_and_impact.ipynb    # run the pipeline, before/after analysis, insights
├── src/
│   ├── clean.py                        # independent cleaning functions
│   ├── validate.py                     # data-quality assertions
│   ├── pipeline.py                     # end-to-end orchestration
│   └── analyze.py                      # profiling, impact tables, plots
├── tests/test_clean.py                 # unit tests for parsers, quarantine and validation
├── data/raw/                           # raw CSVs (not tracked)
├── data/processed/                     # products_clean.csv, products_quarantine.csv
├── reports/                            # pipeline_stats.json, impact tables, figures
└── requirements.txt
```

## Design decisions

- **Everything is read as strings first**, so nothing is silently coerced at load time.
- **Category = file name** (the dataset is split per category), extracted with a regex: `us-shein-baby_and_maternity4433.csv` -> `baby and maternity`.
- **Product key = lower-cased name + price.** The same name at a different price stays a separate listing.
- **Missing discount means "no discount shown"**: `discount_pct` stays null and `has_discount` is `False`; mean discount is reported for discounted items.
- `-22%` is parsed as a 22% discount (magnitude); plain negative numbers stay visible and are quarantined.
- **Outliers are quarantined, not deleted:** prices above `max_price` (default 10,000, configurable) or placeholder-looking values such as `888888`.
- **Dropped columns** (constant/sprite image URLs): `blackfridaybelts_bg_src`, `product_locatelabels_img_src`.

## How to run

**Google Colab:** open `notebooks/01_eda_profiling.ipynb` and then `notebooks/02_cleaning_and_impact.ipynb`.
The setup cell clones or uploads the repo and downloads the dataset with `kagglehub`.

**Local:**

```bash
git clone https://github.com/YOUR_USERNAME/ecommerce-data-cleaning.git
cd ecommerce-data-cleaning
pip install -r requirements.txt
# put the dataset CSV files into data/raw/ and run the notebooks from the repository root
python -m pytest tests
```

Outputs: `data/processed/products_clean.csv`, `data/processed/products_quarantine.csv`, `reports/`.

## Limitations and next steps

- `product_key` could merge two different SKUs that share the same title and price.
- Listings with plausible but suspicious prices (e.g. a luxury-brand bag at $2,305 in *office supplies*) are kept; adding a per-category
  IQR outlier flag is a natural next step.
- The data is a snapshot: prices and sales counts are as of the scrape date.
- Possible extensions: price-prediction model on the cleaned data, a Power BI dashboard, an Airflow/Prefect schedule.

## Tech stack

Python · pandas · NumPy · regex · matplotlib · pytest · Google Colab

## Data source and credits

Dataset: *Dirty E-Commerce Data [80,000+ Products]* by oleksiimartusiuk on Kaggle. The raw data is not redistributed in this repository.

## Author

Alireza Kian · [LinkedIn](https://www.linkedin.com/in/alireza-kian-692472441) · [GitHub](https://github.com/Alirezakiann)
