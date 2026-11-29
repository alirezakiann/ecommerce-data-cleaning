"""
clean.py - independent, testable cleaning functions for the Dirty E-Commerce (SHEIN) dataset.

* Every function does ONE thing and takes/returns pandas objects.
* All raw columns are read as strings so nothing is silently coerced at load time.
"""
from __future__ import annotations

import html
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF"
    "\U0000FE0F\U0000200D\U00002B50\U00002B06]+"
)
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
NUM_RE = re.compile(r"\d[\d,]*\.?\d*|\.\d+")
PCT_RE = re.compile(r"(-?\s*\d+(?:\.\d+)?)\s*%")
NULL_TOKENS = {"", "nan", "none", "null", "n/a", "na", "-", "--", "undefined"}


# --------------------------------------------------------------------------- #
# 1. Loading & schema alignment
# --------------------------------------------------------------------------- #
def to_snake(col: str) -> str:
    """'Product Name ' -> 'product_name'."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(col).strip()).strip("_").lower()


def read_csv_robust(path: Path) -> pd.DataFrame:
    """Read a CSV as all-strings, trying several encodings."""
    last_err = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, dtype=str, encoding=enc)
        except UnicodeDecodeError as e:
            last_err = e
    raise last_err  # pragma: no cover


def load_raw_files(raw_dir: str | Path, pattern: str = "*.csv") -> dict[str, pd.DataFrame]:
    """Load every CSV under raw_dir (recursively) -> {file_name: DataFrame}, snake_case columns."""
    files = sorted(Path(raw_dir).rglob(pattern))
    if not files:
        raise FileNotFoundError(f"No CSV files found under {raw_dir}")
    frames = {}
    for f in files:
        df = read_csv_robust(f)
        df.columns = [to_snake(c) for c in df.columns]
        frames[f.name] = df
    return frames


def schema_report(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compare schemas across files; flags files whose column set differs from the most common one."""
    sigs = {name: tuple(df.columns) for name, df in frames.items()}
    common = pd.Series(list(sigs.values()), dtype=object).value_counts().index[0]
    rows = []
    for name, df in frames.items():
        cols = set(df.columns)
        rows.append(
            {
                "file": name,
                "n_rows": len(df),
                "n_cols": df.shape[1],
                "same_as_majority": sigs[name] == common,
                "missing_vs_majority": sorted(set(common) - cols),
                "extra_vs_majority": sorted(cols - set(common)),
            }
        )
    return pd.DataFrame(rows)


def combine_frames(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Concatenate all files and keep lineage in `source_file`."""
    parts = []
    for name, df in frames.items():
        d = df.copy()
        d["source_file"] = name
        parts.append(d)
    return pd.concat(parts, ignore_index=True, sort=False)


# --------------------------------------------------------------------------- #
# 2. Text standardisation
# --------------------------------------------------------------------------- #
def _clean_text_one(s: str) -> str | None:
    s = html.unescape(str(s))
    s = TAG_RE.sub(" ", s)
    s = EMOJI_RE.sub(" ", s)
    s = unicodedata.normalize("NFKC", s)
    s = WS_RE.sub(" ", s).strip()
    return None if s.lower() in NULL_TOKENS else s


def clean_text(series: pd.Series) -> pd.Series:
    """Unescape HTML, strip tags/emoji, normalise unicode and whitespace; null-like tokens -> NA."""
    out = [None if pd.isna(v) else _clean_text_one(v) for v in series]
    return pd.Series(out, index=series.index, dtype="object")


def coalesce(series_list: list[pd.Series]) -> pd.Series:
    """First non-null value across several columns (e.g. title stored in two different columns)."""
    out = series_list[0].copy()
    for s in series_list[1:]:
        out = out.where(out.notna(), s)
    return out


def category_from_filename(source_file: pd.Series) -> pd.Series:
    """
    The dataset is split per category, the file name IS the category:
    'us-shein-baby_and_maternity4433.csv' -> 'baby and maternity'
    """
    def one(f: str) -> str:
        s = Path(str(f)).stem.lower()
        s = re.sub(r"^us[-_ ]*shein[-_ ]*", "", s)
        s = re.sub(r"[-_ ]*\d+$", "", s)
        return WS_RE.sub(" ", re.sub(r"[_\-]+", " ", s)).strip()

    return source_file.map(one)


# --------------------------------------------------------------------------- #
# 3. Feature extraction
# --------------------------------------------------------------------------- #
def _detect_currency(s: str) -> str | None:
    for token, code in (("CA$", "CAD"), ("C$", "CAD"), ("A$", "AUD"), ("US$", "USD"), ("€", "EUR"),
                        ("£", "GBP"), ("₹", "INR"), ("¥", "JPY"), ("$", "USD")):
        if token in s:
            return code
    m = re.search(r"\b(USD|EUR|GBP|CAD|AUD|INR|JPY)\b", s.upper())
    return m.group(1) if m else None


def _to_float(token: str) -> float | None:
    try:
        return float(token.replace(",", ""))
    except ValueError:
        return None


def parse_price(series: pd.Series) -> pd.DataFrame:
    """
    '$19.99' -> 19.99 | '$10-$15' -> min 10, max 15, price_usd = 12.5 (midpoint), is_price_range=True
    '-$5' -> -5 (kept negative on purpose so it is caught as an outlier).
    """
    mins, maxs, curs = [], [], []
    for v in series:
        if pd.isna(v):
            mins.append(np.nan); maxs.append(np.nan); curs.append(None); continue
        s = str(v).strip()
        nums = [n for n in (_to_float(t) for t in NUM_RE.findall(s)) if n is not None]
        curs.append(_detect_currency(s))
        if not nums:
            mins.append(np.nan); maxs.append(np.nan); continue
        nums = nums[:2]
        if s.startswith("-") and len(nums) == 1:
            nums = [-nums[0]]
        mins.append(min(nums)); maxs.append(max(nums))
    out = pd.DataFrame({"price_min": mins, "price_max": maxs, "price_currency": curs}, index=series.index)
    out["is_price_range"] = out["price_max"] > out["price_min"]
    out["price_usd"] = (out["price_min"] + out["price_max"]) / 2
    return out


def parse_discount(series: pd.Series) -> pd.Series:
    """'-22%' / '20% OFF' -> 22.0 / 20.0 (magnitude). Plain numbers kept as-is so outliers stay visible. '$5 OFF' -> NaN."""
    out = []
    for v in series:
        if pd.isna(v):
            out.append(np.nan); continue
        s = str(v).strip()
        m = PCT_RE.search(s)
        if m:
            out.append(abs(float(m.group(1).replace(" ", ""))))
            continue
        try:
            out.append(float(s.replace(",", "")))
        except ValueError:
            out.append(np.nan)
    return pd.Series(out, index=series.index, dtype="float64")


def parse_count(series: pd.Series) -> pd.Series:
    """'1,234' -> 1234 | '1.2k' -> 1200 | '3M' -> 3_000_000 | '5 Colors' -> 5 (first number in the string)"""
    mult = {"k": 1e3, "m": 1e6}
    out = []
    for v in series:
        if pd.isna(v):
            out.append(np.nan); continue
        m = re.search(r"(\d[\d,]*\.?\d*)\s*([kKmM])?", str(v))
        if not m:
            out.append(np.nan); continue
        out.append(float(m.group(1).replace(",", "")) * mult.get((m.group(2) or "").lower(), 1))
    return pd.Series(out, index=series.index, dtype="float64")


def parse_sold(series: pd.Series) -> pd.Series:
    """'400+ sold recently' -> 400 | '5.6k+ sold recently' -> 5600 | anything else -> NaN"""
    mult = {"k": 1e3, "m": 1e6}
    out = []
    for v in series:
        m = re.search(r"(\d[\d,]*\.?\d*)\s*([kKmM])?\s*\+?\s*sold", str(v)) if pd.notna(v) else None
        out.append(float(m.group(1).replace(",", "")) * mult.get((m.group(2) or "").lower(), 1) if m else np.nan)
    return pd.Series(out, index=series.index, dtype="float64")


def parse_rank(rank_title: pd.Series, rank_sub: pd.Series) -> pd.DataFrame:
    """('#1 Best Sellers', 'in Give Gifts') -> rank_num=1, rank_type='best sellers', rank_category='Give Gifts'"""
    num, rtype, rcat = [], [], []
    for t, s in zip(rank_title, rank_sub):
        t = "" if pd.isna(t) else str(t)
        s = "" if pd.isna(s) else str(s)
        m = re.search(r"#\s*(\d+)", t)
        num.append(float(m.group(1)) if m else np.nan)
        typ = re.sub(r"#\s*\d+", "", t).strip().lower()
        rtype.append(typ or None)
        cat = re.sub(r"^\s*in\s+", "", s, flags=re.I).strip()
        rcat.append(cat or None)
    return pd.DataFrame({"rank_num": num, "rank_type": rtype, "rank_category": rcat}, index=rank_title.index)


# --------------------------------------------------------------------------- #
# 4. Duplicates
# --------------------------------------------------------------------------- #
def duplicate_report(df: pd.DataFrame, subset: list[str]) -> dict:
    """Split duplicate groups into cross-file vs within-file."""
    dup = df[df.duplicated(subset, keep=False)]
    if dup.empty:
        return {"dup_groups": 0, "extra_rows": 0, "cross_file_groups": 0, "within_file_groups": 0}
    g = dup.groupby(subset, dropna=False)["source_file"].agg(["size", "nunique"])
    return {
        "dup_groups": int(len(g)),
        "extra_rows": int((g["size"] - 1).sum()),
        "cross_file_groups": int((g["nunique"] > 1).sum()),
        "within_file_groups": int((g["nunique"] == 1).sum()),
    }


def dedupe_products(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    One row per product. product_key = lower-cased name + price.
    The most complete listing is kept; the information of the dropped ones is preserved in
    `n_listings` (how many times it appeared) and `all_categories` (every category file it appeared in).
    """
    key = df["product_name"].str.lower() + "||" + df["price_usd"].round(2).astype(str)
    d = df.assign(product_key=key)
    d["_completeness"] = d.notna().sum(axis=1)
    agg = d.groupby("product_key").agg(
        n_listings=("product_key", "size"),
        all_categories=("category", lambda s: "|".join(sorted(set(s)))),
    )
    d = d.sort_values("_completeness", ascending=False, kind="stable")
    d = d.drop_duplicates(subset="product_key", keep="first").sort_index().drop(columns="_completeness")
    d = d.join(agg, on="product_key")
    stats = {
        "rows_before": len(df),
        "rows_after": len(d),
        "duplicates_removed": len(df) - len(d),
        "products_in_multiple_categories": int((d["all_categories"].str.contains(r"\|")).sum()),
    }
    return d, stats


# --------------------------------------------------------------------------- #
# 5. Quarantine
# --------------------------------------------------------------------------- #
def is_sentinel_price(p) -> bool:
    """Placeholder-looking prices such as 888888 / 99999 (>= 4 identical digits)."""
    if p is None or pd.isna(p) or p < 1000:
        return False
    return len(set(str(int(p)))) == 1


def split_quarantine(df: pd.DataFrame, max_price: float = 10_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Nothing is deleted: untrustworthy rows go to a quarantine frame with a `quarantine_reason` column.
    Needs: product_name, price_usd; optional: price_raw, price_currency, discount_pct.
    """
    idx = df.index
    price = df["price_usd"]
    name_na = df["product_name"].isna()
    raw_na = df["price_raw"].isna() if "price_raw" in df else pd.Series(True, index=idx)
    cur = df["price_currency"] if "price_currency" in df else pd.Series(None, index=idx, dtype="object")
    disc = df["discount_pct"] if "discount_pct" in df else pd.Series(np.nan, index=idx)
    sentinel = price.map(is_sentinel_price).astype(bool)

    flags = {
        "missing_name_and_price": name_na & price.isna(),
        "missing_name": name_na & price.notna(),
        "missing_price": ~name_na & price.isna() & raw_na,
        "unparseable_price": price.isna() & ~raw_na,
        "nonpositive_price": price <= 0,
        "price_outlier": (price > max_price) | sentinel,
        "non_usd_currency": cur.notna() & (cur != "USD"),
        "discount_out_of_range": (disc < 0) | (disc > 100),
    }
    reason = pd.Series([""] * len(df), index=idx, dtype="object")
    for label, mask in flags.items():
        mask = mask.fillna(False).astype(bool)
        sep = np.where(reason == "", "", ";")
        reason = reason.where(~mask, reason + sep + label)

    bad = reason != ""
    return df[~bad].copy(), df[bad].assign(quarantine_reason=reason[bad])
