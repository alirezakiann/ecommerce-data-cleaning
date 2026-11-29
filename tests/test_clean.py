import numpy as np
import pandas as pd

from src import clean as C
from src.validate import DataQualityError, validate


def S(x):
    return pd.Series(x, dtype="object")


def test_price_parsing():
    p = C.parse_price(S(["$19.99", "$10-$15", "1,299.00", "-$5", None]))
    assert p.price_usd.iloc[0] == 19.99
    assert p.price_usd.iloc[1] == 12.5 and p.is_price_range.iloc[1]
    assert p.price_usd.iloc[2] == 1299
    assert p.price_usd.iloc[3] == -5
    assert np.isnan(p.price_usd.iloc[4])


def test_discount_and_sold_and_rank():
    assert C.parse_discount(S(["-22%", "20% OFF", "$5 OFF"])).tolist()[:2] == [22.0, 20.0]
    assert np.isnan(C.parse_discount(S(["$5 OFF"])).iloc[0])
    assert C.parse_sold(S(["400+ sold recently", "5.6k+ sold recently", "Only 2 left"])).iloc[:2].tolist() == [400, 5600]
    r = C.parse_rank(S(["#4 Best Sellers"]), S(["in Top rated in Portable Fans"]))
    assert r.rank_num.iloc[0] == 4 and r.rank_category.iloc[0] == "Top rated in Portable Fans"


def test_text_and_category():
    assert C.clean_text(S(["  Cute <b>Dress</b> 😍 &amp; Co "])).iloc[0] == "Cute Dress & Co"
    f = S(["us-shein-baby_and_maternity4433.csv", "us-sheinjewelry_and_accessories3548.csv", "us-shein-curve-2849.csv"])
    assert C.category_from_filename(f).tolist() == ["baby and maternity", "jewelry and accessories", "curve"]


def test_quarantine_and_validation():
    df = pd.DataFrame({"product_name": ["a", "b", None, "c"], "price_usd": [5.0, 888888.0, None, -1.0],
                       "price_raw": ["$5", "$888888", None, "-$1"], "discount_pct": [10.0, 5.0, np.nan, 5.0]})
    clean, q = C.split_quarantine(df)
    assert len(clean) == 1 and len(q) == 3
    assert "price_outlier" in q.loc[1, "quarantine_reason"]
    bad = clean.assign(product_key=["k"], category="x", source_file="f", discount_pct=150.0)
    try:
        validate(bad)
        assert False
    except DataQualityError:
        pass
