"""Reproduce Section 6 from the two cleaned CSV files.

Run "python price_quantity.py" in the course project, or pass
"--data-dir PATH" to point to another folder containing the two CSV files.
Outputs are written under outputs/price_quantity/. Requires pandas, NumPy and Matplotlib.
"""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "price_quantity"
KEY = ["StockCode", "Description", "Country", "Month"]
BANDS = ["0%", "(0%, 20%]", "(20%, 40%]", ">40%"]
BLUE = "#2E5E8C"
MUTED = "#9DB2C4"
RED = "#C8553D"


def price_comparison(path):
    columns = ["StockCode", "Description", "Country", "InvoiceDate", "UnitPrice",
               "Quantity", "IsServiceOrAdjustment"]
    lines = pd.read_csv(path, usecols=columns, dtype={"StockCode": "string"},
                        parse_dates=["InvoiceDate"])
    if not pd.api.types.is_bool_dtype(lines["IsServiceOrAdjustment"]):
        raise ValueError("Expected a Boolean merchandise filter.")
    data = lines.loc[~lines["IsServiceOrAdjustment"]].copy()
    data["Description"] = data["Description"].str.upper().str.split().str.join(" ")
    data["Month"] = data["InvoiceDate"].dt.to_period("M")
    if data[KEY + ["UnitPrice", "Quantity"]].isna().any().any():
        raise ValueError("Incomplete price, quantity or group key in merchandise lines.")
    if not data[["Quantity", "UnitPrice"]].gt(0).all().all():
        raise ValueError("Expected positive merchandise lines.")

    reference = data.groupby(KEY)["UnitPrice"].transform("median")
    data["PriceGroup"] = np.select(
        [data["UnitPrice"] < reference, data["UnitPrice"] == reference],
        ["Lower", "Reference"], default="Higher")
    compared = data.loc[data["PriceGroup"] != "Higher"]
    stats = compared.groupby(KEY + ["PriceGroup"])["Quantity"].agg(
        Lines="size", MedianUnits="median").unstack()
    stats = stats.loc[(stats["Lines", "Lower"] >= 3) &
                      (stats["Lines", "Reference"] >= 3)].copy()
    stats.columns = [f"{price}{measure}" for measure, price in stats.columns]
    diff = stats["LowerMedianUnits"] - stats["ReferenceMedianUnits"]
    stats["Outcome"] = np.select([diff > 0, diff < 0], ["More", "Fewer"], default="Same")
    print(f"08ecomm: {len(data):,} merchandise lines; {len(stats):,} eligible groups.")
    return stats.reset_index()


def discount_summary(path):
    data = pd.read_csv(path, usecols=["Discount", "Profit", "Sales", "Quantity", "Category"])
    if data.isna().any().any() or not data["Discount"].between(0, 1).all():
        raise ValueError("Missing measures or invalid discount.")
    if not data[["Sales", "Quantity"]].gt(0).all().all():
        raise ValueError("Expected positive sales and quantity.")
    data["Band"] = pd.cut(data["Discount"], [-.001, 0, .20, .40, 1],
                          labels=BANDS, include_lowest=True)
    bands = data.groupby("Band", observed=True).agg(
        Lines=("Sales", "size"), MedianUnits=("Quantity", "median"),
        Sales=("Sales", "sum"), Profit=("Profit", "sum"))
    bands["Margin"] = bands["Profit"] / bands["Sales"]
    if len(bands) != 4 or bands.Lines.sum() != len(data):
        raise ValueError("Discount bands do not reconcile to the input lines.")
    np.testing.assert_allclose(bands[["Sales", "Profit"]].sum(),
                               data[["Sales", "Profit"]].sum(), rtol=0, atol=.001)
    deep = data.loc[data["Discount"] > 0.40].groupby("Category")[["Profit", "Sales"]].sum()
    deep["Margin"] = deep["Profit"] / deep["Sales"]
    return bands, deep


def plot_results(groups, bands, target):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    fig.subplots_adjust(left=.135, right=.985, top=.77, bottom=.23, wspace=.35)
    outcomes = ["More", "Same", "Fewer"]
    shares = groups.Outcome.value_counts().reindex(outcomes, fill_value=0) / len(groups)
    left.barh(outcomes, shares, height=.53, color=[BLUE, MUTED, RED])
    left.invert_yaxis()
    left.set(xlim=(0, 1.04), xticks=[0, .25, .50, .75, 1],
             xlabel="Share of eligible groups")
    left.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.set_yticks(range(3), ["More units", "Same units", "Fewer units"])
    for y, share in enumerate(shares):
        left.text(share+.02, y, f"{share:.1%}", va="center", fontsize=9)
    left.grid(axis="x", color="#DCE3E8", linewidth=.65)
    left.set_title("(a)  08ecomm", loc="left", weight="bold", pad=28)
    left.text(0, 1.055, "Median units at the lower price", transform=left.transAxes)

    x = np.arange(len(bands))
    margins = bands.Margin.to_numpy()
    right.bar(x, margins, width=.64, color=[BLUE if v >= 0 else RED for v in margins])
    right.axhline(0, color="#46525B", lw=.9)
    right.set(ylim=(-.92, .42), yticks=[-.75, -.50, -.25, 0, .25])
    right.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.set_xticks(x, ["0%", ">0–20%", ">20–40%", ">40%"])
    right.tick_params(axis="x", labelsize=9)
    for i, margin in enumerate(margins):
        right.text(i, margin+(.026 if margin >= 0 else -.026), f"{margin:.1%}",
                   ha="center", va="bottom" if margin >= 0 else "top", fontsize=9)
    for i, qty in enumerate(bands.MedianUnits):
        right.text(i, -.17, f"{qty:g} units", ha="center", fontsize=9,
                   color="#46525B", transform=right.get_xaxis_transform())
    right.grid(axis="y", color="#DCE3E8", linewidth=.65)
    right.set_title("(b)  Global Superstore", loc="left", weight="bold", pad=28)
    right.text(0, 1.055, "Aggregate profit margin by discount band",
               transform=right.transAxes)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#A9B2BA")
    fig.savefig(target, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "cleaned")
    args = parser.parse_args()
    groups = price_comparison(args.data_dir / "08ecomm_cleaned.csv")
    bands, deep = discount_summary(args.data_dir / "Global_Superstore_cleaned.csv")
    tables, figures = OUTPUT_DIR / "tables", OUTPUT_DIR / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    groups.to_csv(tables / "ecomm_matched_groups.csv", index=False)
    bands.to_csv(tables / "superstore_discount_bands.csv")
    deep.to_csv(tables / "superstore_deep_discount_by_category.csv")
    plot_results(groups, bands, figures / "price_quantity_margin.pdf")
    print(groups.Outcome.value_counts().to_string())
    print("Compared lines:", groups[["LowerLines", "ReferenceLines"]].sum().to_dict())
    stricter = groups.loc[(groups.LowerLines >= 5) & (groups.ReferenceLines >= 5)]
    print("Minimum five per price group:", len(stricter), stricter.Outcome.value_counts().to_dict())
    print(bands.to_string())


if __name__ == "__main__":
    main()
