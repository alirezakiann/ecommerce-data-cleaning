"""
validate.py - automatic data-quality assertions. The pipeline FAILS if the cleaned data is not standard.
"""
from __future__ import annotations

import pandas as pd

from .clean import EMOJI_RE, TAG_RE


class DataQualityError(AssertionError):
    """Raised when one or more data-quality rules are violated."""


def run_checks(df: pd.DataFrame, max_price: float = 10_000) -> pd.DataFrame:
    """Return a report DataFrame (check, passed, n_violations). Does not raise."""
    rows = []

    def add(name: str, violations: int):
        rows.append({"check": name, "passed": int(violations) == 0, "n_violations": int(violations)})

    add("product_key is unique and never null", df["product_key"].isna().sum() + df["product_key"].duplicated().sum())
    add("product_name is never empty", (df["product_name"].isna() | (df["product_name"].str.strip() == "")).sum())
    add("price_usd is never null and > 0", (df["price_usd"].isna() | (df["price_usd"] <= 0)).sum())
    add(f"price_usd <= {max_price:,.0f} (no placeholder/sentinel prices)", (df["price_usd"] > max_price).sum())
    d = df["discount_pct"].dropna()
    add("0 <= discount_pct <= 100", ((d < 0) | (d > 100)).sum())
    add("category is never empty", (df["category"].isna() | (df["category"].astype(str).str.strip() == "")).sum())
    if "rating" in df:
        r = df["rating"].dropna()
        add("0.0 <= rating <= 5.0", ((r < 0) | (r > 5)).sum())
    s = df["product_name"].dropna().astype(str)
    add("no HTML tags / emoji left in product_name", (s.str.contains(TAG_RE) | s.str.contains(EMOJI_RE)).sum())
    add("no leading/trailing whitespace in product_name", (s != s.str.strip()).sum())
    add("source_file present and non-null", df["source_file"].isna().sum())
    return pd.DataFrame(rows)


def validate(df: pd.DataFrame, max_price: float = 10_000) -> pd.DataFrame:
    """Run all checks; raise DataQualityError if any fails. Returns the report when everything passes."""
    report = run_checks(df, max_price)
    failed = report[~report["passed"]]
    if not failed.empty:
        raise DataQualityError("Data quality checks failed:\n" + failed.to_string(index=False))
    return report
