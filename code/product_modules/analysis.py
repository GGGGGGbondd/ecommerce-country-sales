"""Read aligned sales files and calculate the three product analyses."""

from math import ceil

import numpy as np
import pandas as pd


PRODUCT_KEY = ["StockCode", "Description"]
MEASURES = ["Quantity", "Sales"]
TOP_N = 10
PRICE_BANDS = ["Low", "Middle", "High"]


def load_sales(path, order_key):
    columns = PRODUCT_KEY + MEASURES + ["InvoiceDate", "IsServiceOrAdjustment"]
    columns += [column for column in order_key if column not in columns]
    text_columns = ["StockCode"] + [column for column in order_key if column != "InvoiceDate"]
    lines = pd.read_csv(
        path,
        dtype={column: "string" for column in text_columns},
        parse_dates=["InvoiceDate"],
    )
    merchandise = lines.loc[~lines["IsServiceOrAdjustment"], columns].copy()
    if merchandise.empty:
        raise ValueError(f"{path}: no merchandise sales records")
    if not merchandise["Quantity"].gt(0).fillna(False).all():
        raise ValueError(f"{path}: merchandise Quantity must be positive and non-missing")
    # Lecture 3 string operations, applied to the description column.
    merchandise["Description"] = (
        merchandise["Description"].str.upper().str.split().str.join(" ")
    )
    return merchandise


def summarize_products(sales):
    totals = sales.groupby(PRODUCT_KEY)[MEASURES].sum().reset_index()
    totals["SalesPerUnit"] = totals["Sales"] / totals["Quantity"]
    return totals


def build_rankings(totals):
    rankings = {}
    for measure in MEASURES:
        # Stock code and description determine the order of tied products.
        rankings[measure] = (
            totals.sort_values([measure] + PRODUCT_KEY, ascending=[False, True, True])
            .head(TOP_N)
            .reset_index(drop=True)
        )
    return rankings


def build_sales_concentration(totals):
    """Measure how much sales value comes from the highest-selling products."""
    sorted_sales = totals["Sales"].sort_values(ascending=False).to_numpy()
    product_count = len(sorted_sales)

    # Lecture 5: each element holds the sum up to that position.
    cumulative_sales = np.add.accumulate(sorted_sales)
    cumulative_share = cumulative_sales / cumulative_sales[-1]
    product_counts = np.arange(product_count + 1)
    curve = pd.DataFrame({
        "ProductCount": product_counts,
        "ProductShare": product_counts / product_count,
        "SalesShare": np.concatenate(([0.0], cumulative_share)),
    })
    return {
        "curve": curve,
        "top10": curve.iloc[ceil(product_count * 0.10)],
        "top20": curve.iloc[ceil(product_count * 0.20)],
        "at80": curve.loc[curve["SalesShare"] >= 0.80].iloc[0],
    }


def build_price_profile(sales, totals, rankings, order_key):
    # Use the full catalog to set cutoffs, then profile only the two Top 10 lists.
    lower, upper = np.percentile(totals["SalesPerUnit"], [100 / 3, 200 / 3])
    featured_keys = pd.merge(
        rankings["Quantity"][PRODUCT_KEY],
        rankings["Sales"][PRODUCT_KEY],
        on=PRODUCT_KEY,
        how="outer",
    )
    featured = pd.merge(totals, featured_keys, on=PRODUCT_KEY)

    prices = featured["SalesPerUnit"]
    featured["PriceBand"] = "High"
    featured.loc[(prices > lower) & (prices <= upper), "PriceBand"] = "Middle"
    featured.loc[prices <= lower, "PriceBand"] = "Low"

    # A product can appear on multiple lines of the same order.
    featured_lines = pd.merge(sales, featured_keys, on=PRODUCT_KEY)
    order_units = (
        featured_lines.groupby(PRODUCT_KEY + order_key, dropna=False)["Quantity"]
        .sum()
        .reset_index()
    )
    order_profile = (
        order_units.groupby(PRODUCT_KEY)["Quantity"]
        .aggregate(["count", "mean", "median"])
        .rename(columns={
            "count": "Orders",
            "mean": "MeanUnitsPerOrder",
            "median": "MedianUnitsPerOrder",
        })
        .reset_index()
    )
    profile = pd.merge(featured, order_profile, on=PRODUCT_KEY)
    return profile.sort_values(["SalesPerUnit"] + PRODUCT_KEY), lower, upper
