"""
analyze.py - EDA helpers and business impact: misleading naive statistics BEFORE cleaning vs real ones AFTER.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import clean as C  # noqa: E402


def naive_numeric(series: pd.Series) -> pd.Series:
    """What a careless analyst does: strip every non-digit char and cast to float."""
    return pd.to_numeric(series.astype("string").str.replace(r"[^\d.]", "", regex=True), errors="coerce")


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column profile of a raw (string) DataFrame: nulls, uniques and dirt indicators."""
    s = df.astype("string")
    rows = []
    for c in df.columns:
        col = s[c].dropna()
        pct = lambda m: round(m.mean() * 100, 2) if len(col) else 0  # noqa: E731
        rows.append(
            {
                "column": c,
                "null_pct": round(df[c].isna().mean() * 100, 2),
                "n_unique": int(df[c].nunique()),
                "currency_symbol_pct": pct(col.str.contains(r"[$€£¥₹]")),
                "percent_sign_pct": pct(col.str.contains("%")),
                "html_tag_pct": pct(col.str.contains(r"<[^>]+>")),
                "non_ascii_pct": pct(col.str.contains(r"[^\x00-\x7F]")),
                "lead_trail_space_pct": pct(col != col.str.strip()),
            }
        )
    return pd.DataFrame(rows).sort_values("null_pct", ascending=False).reset_index(drop=True)


def impact_tables(raw: pd.DataFrame, clean: pd.DataFrame, price_col: str = "price", discount_col: str = "discount") -> dict:
    """Before (naive, raw) vs after (cleaned) statistics, overall and per category."""
    bp = naive_numeric(raw[price_col])
    bd = naive_numeric(raw[discount_col])
    cat_before = C.category_from_filename(raw["source_file"])

    overall = pd.DataFrame(
        [
            ("rows / listings", len(raw), len(clean)),
            ("mean price (USD)", bp.mean(), clean["price_usd"].mean()),
            ("median price (USD)", bp.median(), clean["price_usd"].median()),
            ("max price (USD)", bp.max(), clean["price_usd"].max()),
            ("mean discount % (discounted items)", bd.mean(), clean["discount_pct"].mean()),
            ("share of items with a discount %", bd.notna().mean() * 100, clean["has_discount"].mean() * 100),
        ],
        columns=["metric", "before_cleaning", "after_cleaning"],
    ).round(2)

    b = pd.DataFrame({"category": cat_before, "price": bp}).groupby("category").agg(
        rows_before=("price", "size"),
        mean_price_before=("price", "mean"),
        max_price_before=("price", "max"),
    )
    a = clean.groupby("category").agg(
        rows_after=("price_usd", "size"),
        mean_price_after=("price_usd", "mean"),
        median_price_after=("price_usd", "median"),
        max_price_after=("price_usd", "max"),
    )
    comp = b.join(a, how="outer")
    comp["mean_price_inflation_pct"] = ((comp["mean_price_before"] / comp["mean_price_after"] - 1) * 100).round(1)
    return {"overall": overall, "by_category": comp.sort_values("mean_price_inflation_pct", ascending=False).round(2)}


def category_summary(clean: pd.DataFrame) -> pd.DataFrame:
    """Business view per category (cleaned data only)."""
    g = clean.groupby("category")
    out = pd.DataFrame(
        {
            "products": g.size(),
            "median_price": g["price_usd"].median(),
            "pct_discounted": g["has_discount"].mean() * 100,
            "mean_discount_if_discounted": g["discount_pct"].mean(),
            # NaN (not 0) when the category's source file has no ranking column at all (schema drift)
            "pct_best_seller_ranked": g["rank_num"].apply(lambda s: s.notna().mean() * 100 if s.notna().any() else np.nan),
            "median_sold_recently": g["sold_recently_min"].median(),
        }
    )
    return out.sort_values("products", ascending=False).round(2)


def results_markdown(stats: dict, tables: dict) -> str:
    """Ready-to-paste README 'Results' section built from real numbers."""
    dd, qr = stats["dedup"], stats["quarantine_reasons"]
    o = tables["overall"].set_index("metric")
    lines = [
        f"- Raw rows: **{stats['raw_rows']:,}** across **{stats['n_files']}** files "
        f"({stats['files_with_different_schema']} files had a different schema)",
        f"- Duplicates removed: **{dd['duplicates_removed']:,}** ({stats['pct_duplicates_removed']}%); "
        f"{dd['products_in_multiple_categories']:,} products appear in several category files (kept once, all categories preserved)",
        f"- Quarantined: **{stats['quarantine_rows']:,}** ({stats['pct_quarantined']}%) - reasons: {qr}",
        f"- Clean rows: **{stats['clean_rows']:,}** ({stats['pct_clean_of_raw']}% of raw); "
        f"**{stats['pct_duplicate_or_bad']}%** of raw rows were duplicate or unusable",
        f"- Mean price: **${o.loc['mean price (USD)','before_cleaning']} -> ${o.loc['mean price (USD)','after_cleaning']}**, "
        f"max price: **${o.loc['max price (USD)','before_cleaning']:,} -> ${o.loc['max price (USD)','after_cleaning']:,}**",
        f"- Median price (robust): ${o.loc['median price (USD)','before_cleaning']} -> ${o.loc['median price (USD)','after_cleaning']}",
    ]
    return "\n".join(lines)


def plot_before_after(by_cat: pd.DataFrame, path: str | Path = "reports/figures/price_before_after.png"):
    d = by_cat[["mean_price_before", "mean_price_after"]].sort_values("mean_price_before", ascending=False)
    ax = d.plot(kind="bar", figsize=(12, 5))
    ax.set_title("Mean price by category: naive (before) vs cleaned (after)")
    ax.set_ylabel("price (USD)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    return ax


def plot_distributions(clean: pd.DataFrame, path: str | Path = "reports/figures/distributions.png"):
    panels = []
    if "price_usd" in clean:
        panels.append(("log10(price_usd)", np.log10(clean["price_usd"].dropna())))
    if "discount_pct" in clean:
        panels.append(("discount_pct (discounted items)", clean["discount_pct"].dropna()))
    if "sold_recently_min" in clean and clean["sold_recently_min"].notna().any():
        panels.append(("log10(sold recently, lower bound)", np.log10(clean["sold_recently_min"].dropna())))
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4))
    for ax, (title, s) in zip(np.atleast_1d(axes), panels):
        s.plot(kind="hist", bins=40, ax=ax, title=title)
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    return fig


def plot_category_summary(summary: pd.DataFrame, path: str | Path = "reports/figures/category_summary.png"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    summary["median_price"].sort_values().plot(kind="barh", ax=axes[0], title="Median price by category (USD)")
    summary["pct_discounted"].sort_values().plot(kind="barh", ax=axes[1], title="% of products with a discount")
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    return fig
