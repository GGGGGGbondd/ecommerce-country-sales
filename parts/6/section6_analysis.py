"""Reproduce Section 6 (Findings 1 and 2) from the two cleaned CSV files.

Run "python parts/6/section6_analysis.py" from Group_Report_Final, or pass
"--data-dir PATH" to point to another folder containing the two CSV files.
Outputs are written to ./tables and ./figures beside this script.
"""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patheffects import withStroke
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = HERE.parents[1] / "data" / "cleaned"

BLUE = "#2E5E8C"
MUTED = "#9DB2C4"
RED = "#C8553D"
INK = "#334155"
GRID = "#DCE3E8"
SPINE = "#A9B2BA"

PRICE_KEY = ["StockCode", "Description", "Country", "Month"]
PRODUCT_KEY = ["StockCode", "Description"]
DISCOUNT_BANDS = ["0%", "(0%, 20%]", "(20%, 40%]", ">40%"]
DISCOUNT_LABELS = ["0%", ">0–20%", ">20–40%", ">40%"]

ORDER_CONFIGS = [
    {
        "key": "ecomm",
        "name": "08ecomm",
        "filename": "08ecomm_cleaned.csv",
        "order_key": ["InvoiceNo"],
    },
    {
        "key": "superstore",
        "name": "Global Superstore",
        "filename": "Global_Superstore_cleaned.csv",
        "order_key": ["InvoiceNo", "Market", "CustomerID", "InvoiceDate", "Country"],
    },
]


def setup_matplotlib():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def normalize_description(series):
    return series.str.upper().str.split().str.join(" ")


# ---------------------------------------------------------------------------
# Finding 1: Lower prices / recorded discounts vs units per sales line & margin
# ---------------------------------------------------------------------------
def price_comparison(path):
    columns = [
        "StockCode",
        "Description",
        "Country",
        "InvoiceDate",
        "UnitPrice",
        "Quantity",
        "IsServiceOrAdjustment",
    ]
    lines = pd.read_csv(
        path,
        usecols=columns,
        dtype={"StockCode": "string"},
        parse_dates=["InvoiceDate"],
    )
    if not pd.api.types.is_bool_dtype(lines["IsServiceOrAdjustment"]):
        raise ValueError("Expected a Boolean merchandise filter.")
    data = lines.loc[~lines["IsServiceOrAdjustment"]].copy()
    data["Description"] = normalize_description(data["Description"])
    data["Month"] = data["InvoiceDate"].dt.to_period("M")

    if data[PRICE_KEY + ["UnitPrice", "Quantity"]].isna().any().any():
        raise ValueError("Incomplete price, quantity or group key in merchandise lines.")
    if not data[["Quantity", "UnitPrice"]].gt(0).all().all():
        raise ValueError("Expected positive merchandise lines.")

    reference = data.groupby(PRICE_KEY)["UnitPrice"].transform("median")
    data["PriceGroup"] = np.select(
        [data["UnitPrice"] < reference, data["UnitPrice"] == reference],
        ["Lower", "Reference"],
        default="Higher",
    )
    compared = data.loc[data["PriceGroup"] != "Higher"]
    stats = (
        compared.groupby(PRICE_KEY + ["PriceGroup"])["Quantity"]
        .agg(Lines="size", MedianUnits="median")
        .unstack()
    )
    stats = stats.loc[
        (stats["Lines", "Lower"] >= 3) & (stats["Lines", "Reference"] >= 3)
    ].copy()
    stats.columns = [f"{price}{measure}" for measure, price in stats.columns]
    diff = stats["LowerMedianUnits"] - stats["ReferenceMedianUnits"]
    stats["Outcome"] = np.select([diff > 0, diff < 0], ["More", "Fewer"], default="Same")

    assert len(data) == 522_571
    assert len(stats) == 3_484
    assert int(stats[["LowerLines", "ReferenceLines"]].sum().sum()) == 117_223
    return stats.reset_index()


def discount_summary(path):
    data = pd.read_csv(
        path, usecols=["Discount", "Profit", "Sales", "Quantity", "Category"]
    )
    if data.isna().any().any() or not data["Discount"].between(0, 1).all():
        raise ValueError("Missing measures or invalid discount.")
    if not data[["Sales", "Quantity"]].gt(0).all().all():
        raise ValueError("Expected positive sales and quantity.")

    data["Band"] = pd.cut(
        data["Discount"],
        [-0.001, 0, 0.20, 0.40, 1.0],
        labels=DISCOUNT_BANDS,
        include_lowest=True,
    )
    bands = data.groupby("Band", observed=True).agg(
        Lines=("Sales", "size"),
        MedianUnits=("Quantity", "median"),
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
    )
    bands["Margin"] = bands["Profit"] / bands["Sales"]
    if len(bands) != 4 or int(bands["Lines"].sum()) != len(data):
        raise ValueError("Discount bands do not reconcile to the input lines.")
    np.testing.assert_allclose(
        bands[["Sales", "Profit"]].sum(), data[["Sales", "Profit"]].sum(), rtol=0, atol=0.001
    )
    deep = data.loc[data["Discount"] > 0.40].groupby("Category")[["Profit", "Sales"]].sum()
    deep["Margin"] = deep["Profit"] / deep["Sales"]
    return bands, deep


def plot_finding1(groups, bands, target):
    setup_matplotlib()
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    fig.subplots_adjust(left=0.135, right=0.985, top=0.77, bottom=0.23, wspace=0.35)

    outcomes = ["More", "Same", "Fewer"]
    shares = groups["Outcome"].value_counts().reindex(outcomes, fill_value=0) / len(groups)
    left.barh(outcomes, shares, height=0.53, color=[BLUE, MUTED, RED])
    left.invert_yaxis()
    left.set(
        xlim=(0, 1.04),
        xticks=[0, 0.25, 0.50, 0.75, 1],
        xlabel="Share of eligible groups",
    )
    left.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.set_yticks(range(3), ["More units", "Same units", "Fewer units"])
    for y, share in enumerate(shares):
        left.text(share + 0.02, y, f"{share:.1%}", va="center", fontsize=9)
    left.grid(axis="x", color=GRID, linewidth=0.65)
    left.set_title("(a)  08ecomm", loc="left", weight="bold", pad=28)
    left.text(0, 1.055, "Median units at the lower price", transform=left.transAxes)

    x = np.arange(len(bands))
    margins = bands["Margin"].to_numpy()
    right.bar(x, margins, width=0.64, color=[BLUE if v >= 0 else RED for v in margins])
    right.axhline(0, color="#46525B", lw=0.9)
    right.set(ylim=(-0.92, 0.42), yticks=[-0.75, -0.50, -0.25, 0, 0.25])
    right.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.set_xticks(x, DISCOUNT_LABELS)
    right.tick_params(axis="x", labelsize=9)
    for i, margin in enumerate(margins):
        right.text(
            i,
            margin + (0.026 if margin >= 0 else -0.026),
            f"{margin:.1%}",
            ha="center",
            va="bottom" if margin >= 0 else "top",
            fontsize=9,
        )
    for i, qty in enumerate(bands["MedianUnits"]):
        right.text(
            i,
            -0.17,
            f"{qty:g} units",
            ha="center",
            fontsize=9,
            color="#46525B",
            transform=right.get_xaxis_transform(),
        )
    right.grid(axis="y", color=GRID, linewidth=0.65)
    right.set_title("(b)  Global Superstore", loc="left", weight="bold", pad=28)
    right.text(
        0, 1.055, "Aggregate profit margin by discount band", transform=right.transAxes
    )

    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(SPINE)

    fig.savefig(target, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Finding 2: Basket decomposition (Normal [P40-P60] vs Large [>=P90] orders)
# ---------------------------------------------------------------------------
def load_merchandise_orders(path, order_key):
    columns = list(
        dict.fromkeys(
            PRODUCT_KEY + ["Quantity", "Sales", "IsServiceOrAdjustment"] + order_key
        )
    )
    text_cols = {
        col: "string"
        for col in (["StockCode"] + [c for c in order_key if c != "InvoiceDate"])
    }
    parse_dates = ["InvoiceDate"] if "InvoiceDate" in columns else None
    lines = pd.read_csv(path, usecols=columns, dtype=text_cols, parse_dates=parse_dates)
    if not pd.api.types.is_bool_dtype(lines["IsServiceOrAdjustment"]):
        raise ValueError("Expected a Boolean merchandise filter.")

    merch = lines.loc[~lines["IsServiceOrAdjustment"]].copy()
    merch["Description"] = normalize_description(merch["Description"])
    if not merch[["Quantity", "Sales"]].gt(0).all().all():
        raise ValueError("Expected positive merchandise Quantity and Sales.")

    merch["ProductKey"] = merch["StockCode"] + "||" + merch["Description"]

    orders = (
        merch.groupby(order_key, dropna=False)
        .agg(
            LineCount=("Quantity", "size"),
            DistinctProducts=("ProductKey", "nunique"),
            TotalUnits=("Quantity", "sum"),
            OrderSales=("Sales", "sum"),
        )
        .reset_index()
    )
    orders["UnitsPerProduct"] = orders["TotalUnits"] / orders["DistinctProducts"]
    orders["AvgSellingPrice"] = orders["OrderSales"] / orders["TotalUnits"]

    np.testing.assert_allclose(
        orders["DistinctProducts"] * orders["UnitsPerProduct"] * orders["AvgSellingPrice"],
        orders["OrderSales"],
        rtol=1e-12,
        atol=1e-9,
    )
    assert int(orders["TotalUnits"].sum()) == int(merch["Quantity"].sum())
    np.testing.assert_allclose(
        orders["OrderSales"].sum(), merch["Sales"].sum(), rtol=1e-12, atol=1e-6
    )

    meta = {
        "MerchandiseLines": len(merch),
        "CatalogProducts": int(merch["ProductKey"].nunique()),
        "Orders": len(orders),
        "OrdersWithDuplicateProductLines": int(
            (orders["LineCount"] > orders["DistinctProducts"]).sum()
        ),
        "TotalUnitsSum": int(orders["TotalUnits"].sum()),
        "OrderSalesSum": float(orders["OrderSales"].sum()),
    }
    return orders, meta


def basket_analysis(data_dir):
    orders_by_ds = {}
    typical_rows = []
    compare_rows = []
    recon_rows = []

    metrics = [
        ("OrderSales", "Order sales"),
        ("DistinctProducts", "Distinct products"),
        ("UnitsPerProduct", "Units per product"),
        ("AvgSellingPrice", "Average selling price"),
        ("TotalUnits", "Total units (reference)"),
    ]

    for cfg in ORDER_CONFIGS:
        orders, meta = load_merchandise_orders(
            data_dir / cfg["filename"], cfg["order_key"]
        )
        orders_by_ds[cfg["name"]] = orders
        recon_rows.append({"Dataset": cfg["name"], **meta})

        single_orders = int((orders["DistinctProducts"] == 1).sum())
        typical_rows.append(
            {
                "Dataset": cfg["name"],
                "Orders": len(orders),
                "SingleProductOrders": single_orders,
                "SingleProductShare": single_orders / len(orders),
                "MedianOrderSales": orders["OrderSales"].median(),
                "Q25OrderSales": orders["OrderSales"].quantile(0.25),
                "Q75OrderSales": orders["OrderSales"].quantile(0.75),
                "MedianDistinctProducts": orders["DistinctProducts"].median(),
                "Q25DistinctProducts": orders["DistinctProducts"].quantile(0.25),
                "Q75DistinctProducts": orders["DistinctProducts"].quantile(0.75),
                "MedianUnitsPerProduct": orders["UnitsPerProduct"].median(),
                "Q25UnitsPerProduct": orders["UnitsPerProduct"].quantile(0.25),
                "Q75UnitsPerProduct": orders["UnitsPerProduct"].quantile(0.75),
                "MedianTotalUnits": orders["TotalUnits"].median(),
                "MedianAvgSellingPrice": orders["AvgSellingPrice"].median(),
                "Q25AvgSellingPrice": orders["AvgSellingPrice"].quantile(0.25),
                "Q75AvgSellingPrice": orders["AvgSellingPrice"].quantile(0.75),
            }
        )

        p40, p60, p90 = orders["OrderSales"].quantile([0.40, 0.60, 0.90]).to_numpy()
        normal = orders.loc[
            (orders["OrderSales"] >= p40) & (orders["OrderSales"] <= p60)
        ]
        large = orders.loc[orders["OrderSales"] >= p90]

        for col, label in metrics:
            n_med = float(normal[col].median())
            l_med = float(large[col].median())
            compare_rows.append(
                {
                    "Dataset": cfg["name"],
                    "Metric": col,
                    "MetricLabel": label,
                    "P40": float(p40),
                    "P60": float(p60),
                    "P90": float(p90),
                    "NormalOrders": len(normal),
                    "LargeOrders": len(large),
                    "NormalMedian": n_med,
                    "LargeMedian": l_med,
                    "LargeToNormalRatio": l_med / n_med,
                }
            )

    return (
        orders_by_ds,
        pd.DataFrame(typical_rows),
        pd.DataFrame(compare_rows),
        pd.DataFrame(recon_rows),
    )


def plot_typical_baskets(orders_by_ds, target):
    setup_matplotlib()
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.8, 4.0))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.76, bottom=0.20, wspace=0.24)

    ds_names = ["08ecomm", "Global Superstore"]
    colors = [BLUE, RED]
    width = 0.34
    gap = 0.04
    halo = [withStroke(linewidth=2.4, foreground="white")]

    prod_bins = [0, 1, 3, 10, 25, np.inf]
    prod_labels = ["1\n(single)", "2–3", "4–10", "11–25", ">25"]
    x_a = np.arange(len(prod_labels))
    for idx, (name, color) in enumerate(zip(ds_names, colors)):
        binned = pd.cut(
            orders_by_ds[name]["DistinctProducts"], prod_bins, labels=prod_labels
        )
        shares = binned.value_counts(normalize=True).reindex(prod_labels, fill_value=0)
        offset = (idx - 0.5) * (width + gap)
        bars = left.bar(
            x_a + offset, shares.to_numpy(), width=width, color=color, label=name
        )
        for bar, val in zip(bars, shares.to_numpy()):
            if val >= 0.005:
                left.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.014,
                    f"{val:.1%}",
                    ha="center",
                    va="bottom",
                    fontsize=7.9,
                    color=INK,
                    path_effects=halo,
                )
    left.set(
        ylim=(0, 0.62),
        yticks=[0, 0.15, 0.30, 0.45, 0.60],
        ylabel="Share of orders",
    )
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.set_xticks(x_a, prod_labels)
    left.grid(axis="y", color=GRID, linewidth=0.65)
    left.set_title("(a)  Distinct products per order", loc="left", weight="bold", pad=22)
    left.text(
        0,
        1.045,
        "Median: 15 (08ecomm) vs. 1 (Global Superstore)",
        transform=left.transAxes,
        fontsize=8.8,
        color=INK,
    )

    depth_bins = [0, 2, 5, 12, np.inf]
    depth_labels = ["≤2", ">2–5", ">5–12", ">12"]
    x_b = np.arange(len(depth_labels))
    for idx, (name, color) in enumerate(zip(ds_names, colors)):
        binned = pd.cut(
            orders_by_ds[name]["UnitsPerProduct"], depth_bins, labels=depth_labels
        )
        shares = binned.value_counts(normalize=True).reindex(depth_labels, fill_value=0)
        offset = (idx - 0.5) * (width + gap)
        bars = right.bar(
            x_b + offset, shares.to_numpy(), width=width, color=color, label=name
        )
        for bar, val in zip(bars, shares.to_numpy()):
            if val >= 0.005:
                right.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.014,
                    f"{val:.1%}",
                    ha="center",
                    va="bottom",
                    fontsize=7.9,
                    color=INK,
                    path_effects=halo,
                )
    right.set(ylim=(0, 0.62), yticks=[0, 0.15, 0.30, 0.45, 0.60])
    right.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.set_xticks(x_b, depth_labels)
    right.grid(axis="y", color=GRID, linewidth=0.65)
    right.set_title("(b)  Units per product in an order", loc="left", weight="bold", pad=22)
    right.text(
        0,
        1.045,
        "Median: 9.89 (08ecomm) vs. 3.00 (Global Superstore)",
        transform=right.transAxes,
        fontsize=8.8,
        color=INK,
    )

    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5, labelsize=9)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(SPINE)

    handles, labels = left.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.01),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    fig.savefig(target, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_large_vs_normal_ratios(compare_df, target):
    setup_matplotlib()
    core = compare_df.loc[
        compare_df["Metric"].isin(["DistinctProducts", "UnitsPerProduct", "AvgSellingPrice"])
    ].copy()

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.8, 3.85), sharex=True)
    fig.subplots_adjust(left=0.175, right=0.985, top=0.77, bottom=0.22, wspace=0.26)

    order = ["DistinctProducts", "UnitsPerProduct", "AvgSellingPrice"]
    labels = ["Distinct products", "Units per product", "Avg. selling price"]

    panels = [
        (left, "08ecomm", "(a)  08ecomm", "Large (≥P90) / Normal (P40–P60) median ratio", BLUE),
        (
            right,
            "Global Superstore",
            "(b)  Global Superstore",
            "Large (≥P90) / Normal (P40–P60) median ratio",
            RED,
        ),
    ]

    for ax, ds_name, title, subtitle, accent in panels:
        sub = core.loc[core["Dataset"] == ds_name].set_index("Metric").reindex(order)
        ratios = sub["LargeToNormalRatio"].to_numpy()
        max_idx = int(np.argmax(ratios))
        bar_colors = [accent if i == max_idx else MUTED for i in range(len(ratios))]
        y = np.arange(len(order))
        ax.barh(y, ratios, height=0.52, color=bar_colors)
        ax.axvline(1.0, color="#46525B", linestyle="--", linewidth=0.95)
        ax.invert_yaxis()
        ax.set(xlim=(0, 7.1), xticks=[0, 1, 2, 3, 4, 5], xlabel="Median ratio (Large / Normal)")
        ax.set_yticks(y, labels)
        for i, row in enumerate(sub.itertuples()):
            if row.Index == "DistinctProducts":
                detail = f"{row.LargeToNormalRatio:.2f}×  ({row.NormalMedian:.0f} → {row.LargeMedian:.0f})"
            else:
                detail = f"{row.LargeToNormalRatio:.2f}×  ({row.NormalMedian:.2f} → {row.LargeMedian:.2f})"
            ax.text(
                row.LargeToNormalRatio + 0.12,
                i,
                detail,
                va="center",
                fontsize=8.6,
                weight="bold" if i == max_idx else "normal",
                color=accent if i == max_idx else INK,
            )
        ax.grid(axis="x", color=GRID, linewidth=0.65)
        ax.set_title(title, loc="left", weight="bold", pad=26)
        ax.text(0, 1.055, subtitle, transform=ax.transAxes, fontsize=8.8, color=INK)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5, labelsize=9.2)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(SPINE)

    right.tick_params(axis="y", labelleft=False)
    fig.savefig(target, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    tables_dir = HERE / "tables"
    figures_dir = HERE / "figures"
    tables_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    # Finding 1
    groups = price_comparison(args.data_dir / "08ecomm_cleaned.csv")
    bands, deep = discount_summary(args.data_dir / "Global_Superstore_cleaned.csv")
    groups.to_csv(tables_dir / "ecomm_matched_groups.csv", index=False)
    bands.to_csv(tables_dir / "superstore_discount_bands.csv")
    deep.to_csv(tables_dir / "superstore_deep_discount_by_category.csv")
    plot_finding1(groups, bands, figures_dir / "price_quantity_margin.pdf")

    # Finding 2
    orders_by_ds, typical_df, compare_df, recon_df = basket_analysis(args.data_dir)
    typical_df.to_csv(tables_dir / "basket_typical_summary.csv", index=False)
    compare_df.to_csv(tables_dir / "basket_normal_vs_large.csv", index=False)
    recon_df.to_csv(tables_dir / "basket_reconciliation.csv", index=False)
    plot_typical_baskets(orders_by_ds, figures_dir / "typical_basket_structure.pdf")
    plot_large_vs_normal_ratios(compare_df, figures_dir / "large_vs_normal_ratios.pdf")

    print("Finding 1 validated:", groups["Outcome"].value_counts().to_dict())
    print(bands.to_string())
    print("\nFinding 2 validated:")
    print(recon_df.to_string(index=False))
    print(
        compare_df[
            ["Dataset", "Metric", "NormalMedian", "LargeMedian", "LargeToNormalRatio"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
