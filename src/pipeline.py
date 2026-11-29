"""
pipeline.py - end-to-end, reproducible run:
load -> align schema -> standardise -> extract features -> quarantine -> dedupe -> validate -> save.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import clean as C
from .validate import validate

# Column roles of THIS dataset (found during EDA, see notebooks/01_eda_profiling.ipynb).
# The product title lives in `goods_title_link` for ~99% of rows and in `goods_title_link_jump`
# for the rest (different scraper layout), so the name is a coalesce of the two.
COLUMNS: dict = {
    "name": ["goods_title_link", "goods_title_link_jump"],
    "url": "goods_title_link_jump_href",
    "price": "price",
    "discount": "discount",
    "rank_title": "rank_title",
    "rank_sub": "rank_sub",
    "selling_proposition": "selling_proposition",
    "color_count": "color_count",
    "promo_text": "blackfridaybelts_content",
}
# Image-URL columns without analytical value (constant / sprite URLs), dropped on purpose and documented.
DROPPED_COLUMNS = ["blackfridaybelts_bg_src", "product_locatelabels_img_src"]


def run_pipeline(
    raw_dir: str | Path,
    out_dir: str | Path = "data/processed",
    reports_dir: str | Path = "reports",
    columns: dict | None = None,
    max_price: float = 10_000,
):
    """Returns (clean_df, quarantine_df, stats, raw_df)."""
    out_dir, reports_dir = Path(out_dir), Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    cfg = {**COLUMNS, **(columns or {})}

    # ---- 1. load + schema ------------------------------------------------- #
    frames = C.load_raw_files(raw_dir)
    schema = C.schema_report(frames)
    raw = C.combine_frames(frames)

    def col(key: str) -> pd.Series:
        c = cfg[key]
        return raw[c] if c in raw.columns else pd.Series(np.nan, index=raw.index, dtype="object")

    name_cols = [c for c in cfg["name"] if c in raw.columns]
    both_titles = int(raw[name_cols].notna().all(axis=1).sum()) if len(name_cols) > 1 else 0
    content_cols = [c for c in raw.columns if c != "source_file"]
    stats: dict = {
        "n_files": len(frames),
        "raw_rows": len(raw),
        "files_with_different_schema": int((~schema["same_as_majority"]).sum()),
        "raw_null_pct": (raw.isna().mean() * 100).round(2).to_dict(),
        "raw_duplicates": C.duplicate_report(raw, content_cols),
        "title_in_both_columns": both_titles,
        "dropped_columns": [c for c in DROPPED_COLUMNS if c in raw.columns],
    }

    # ---- 2. standardise + extract features ---------------------------------- #
    price = C.parse_price(col("price"))
    disc = C.parse_discount(col("discount"))
    rank = C.parse_rank(C.clean_text(col("rank_title")), C.clean_text(col("rank_sub")))
    sp = C.clean_text(col("selling_proposition"))

    df = pd.DataFrame(
        {
            "source_file": raw["source_file"],
            "category": C.category_from_filename(raw["source_file"]),
            "product_name": C.coalesce([C.clean_text(raw[c]) for c in name_cols]),
            "product_url": C.clean_text(col("url")),
            "price_raw": col("price"),
            "price_usd": price["price_usd"],
            "price_currency": price["price_currency"],
            "is_price_range": price["is_price_range"],
            "discount_raw": col("discount"),
            "discount_pct": disc,
            "has_discount": disc.notna(),
            "selling_proposition": sp,
            "sold_recently_min": C.parse_sold(sp),
            "color_count": C.parse_count(col("color_count")),
            "promo_text": C.clean_text(col("promo_text")),
        },
        index=raw.index,
    ).join(rank)
    ok = df["discount_pct"].between(0, 99.99)
    df["price_before_discount_usd"] = (df["price_usd"] / (1 - df["discount_pct"] / 100)).where(ok).round(2)

    # ---- 3. quarantine ------------------------------------------------------ #
    clean_df, quarantine = C.split_quarantine(df, max_price=max_price)
    stats["quarantine_rows"] = len(quarantine)
    stats["quarantine_reasons"] = (
        quarantine["quarantine_reason"].str.split(";").explode().value_counts().to_dict() if len(quarantine) else {}
    )
    stats["quarantined_prices"] = sorted(quarantine["price_usd"].dropna().unique().tolist(), reverse=True)[:10]

    # ---- 4. dedupe ---------------------------------------------------------- #
    clean_df, dd = C.dedupe_products(clean_df)
    stats["dedup"] = dd

    # ---- 5. validate (raises DataQualityError on failure) -------------------- #
    stats["validation"] = validate(clean_df, max_price).to_dict("records")

    stats["clean_rows"] = len(clean_df)
    stats["pct_duplicates_removed"] = round(100 * dd["duplicates_removed"] / len(raw), 2)
    stats["pct_quarantined"] = round(100 * len(quarantine) / len(raw), 2)
    stats["pct_clean_of_raw"] = round(100 * len(clean_df) / len(raw), 2)
    stats["pct_duplicate_or_bad"] = round(100 - stats["pct_clean_of_raw"], 2)

    # ---- 6. save ------------------------------------------------------------ #
    clean_df = clean_df.drop(columns=["price_raw", "discount_raw", "price_currency", "is_price_range"])
    clean_df.to_csv(out_dir / "products_clean.csv", index=False)
    quarantine.to_csv(out_dir / "products_quarantine.csv", index=False)
    schema.to_csv(reports_dir / "schema_report.csv", index=False)
    (reports_dir / "pipeline_stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    print(f"raw: {len(raw):,} | quarantined: {len(quarantine):,} | duplicates removed: {dd['duplicates_removed']:,} | clean: {len(clean_df):,}")
    return clean_df, quarantine, stats, raw
