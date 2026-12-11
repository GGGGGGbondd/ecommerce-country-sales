"""Run the shared Part 4 analyses for the selected cleaned dataset."""

import argparse
from math import isclose
from pathlib import Path

from product_modules.analysis import (
    PRICE_BANDS,
    PRODUCT_KEY,
    build_price_profile,
    build_rankings,
    build_sales_concentration,
    load_sales,
    summarize_products,
)
from product_modules.plots import save_concentration_chart, save_price_chart, save_ranking_charts


PROJECT_DIR = Path(__file__).resolve().parents[1]
PRODUCT_OUTPUT_DIR = PROJECT_DIR / "figures"
SENSITIVITY_INVOICE = "581483"
DATASETS = {
    "ecomm": {
        "name": "08ecomm",
        "filename": "08ecomm_cleaned.csv",
        "order_key": ["InvoiceNo"],
    },
    "superstore": {
        "name": "Global Superstore",
        "filename": "Global_Superstore_cleaned.csv",
        # Order IDs can be reused, even within the same market.
        "order_key": ["InvoiceNo", "Market", "CustomerID", "InvoiceDate", "Country"],
    },
}
NUMBER_FORMATS = {
    "Quantity": "{:,}".format,
    "Sales": "{:,.2f}".format,
    "SalesPerUnit": "{:,.2f}".format,
    "Orders": "{:,}".format,
    "MeanUnitsPerOrder": "{:,.2f}".format,
    "MedianUnitsPerOrder": "{:,.1f}".format,
}


def print_rankings(rankings):
    for measure, other in [("Quantity", "Sales"), ("Sales", "Quantity")]:
        ranking = rankings[measure][PRODUCT_KEY + [measure, other, "SalesPerUnit"]].copy()
        ranking.index = range(1, len(ranking) + 1)
        ranking.index.name = "Rank"
        print("\nTop 10 by {}".format(measure.lower()))
        print(ranking.to_string(formatters=NUMBER_FORMATS))


def print_sales_concentration(concentration):
    print("\nSales concentration")
    for percent, key in [(10, "top10"), (20, "top20")]:
        result = concentration[key]
        print("Top {}% of products ({:,}) account for {:.1%} of sales.".format(
            percent, int(result["ProductCount"]), result["SalesShare"]
        ))
    result = concentration["at80"]
    print("80% of sales is reached with {:,} products ({:.1%}).".format(
        int(result["ProductCount"]), result["ProductShare"]
    ))


def print_price_profile(profile, rankings, lower, upper):
    print("\nPrice band cutoffs")
    print("Low <= {0:.4f} | {0:.4f} < Middle <= {1:.4f} | High > {1:.4f}".format(lower, upper))
    print("{} featured products".format(len(profile)))
    for band in PRICE_BANDS:
        print("{}: {}".format(band, (profile["PriceBand"] == band).sum()))
    for measure in ("Quantity", "Sales"):
        high_count = rankings[measure]["SalesPerUnit"].gt(upper).sum()
        print(f"High price band in Top 10 by {measure.lower()}: {high_count}")
    print("\nPrice, quantity and sales value")
    columns = PRODUCT_KEY + ["PriceBand", "SalesPerUnit", "Quantity", "Sales"]
    print(profile[columns].to_string(index=False, formatters=NUMBER_FORMATS))
    print("\nPurchase quantity on orders containing the product")
    columns = PRODUCT_KEY + ["Orders", "MeanUnitsPerOrder", "MedianUnitsPerOrder"]
    print(profile[columns].to_string(index=False, formatters=NUMBER_FORMATS))


def ranking_overlap(rankings):
    quantity_keys = rankings["Quantity"].set_index(PRODUCT_KEY).index
    sales_keys = rankings["Sales"].set_index(PRODUCT_KEY).index
    return quantity_keys.intersection(sales_keys)


def print_invoice_sensitivity(sales):
    """Recompute the 08ecomm rankings after excluding the invoice discussed in the report."""
    remaining = sales.loc[sales["InvoiceNo"].ne(SENSITIVITY_INVOICE)]
    if remaining.empty or len(remaining) == len(sales):
        return

    rankings = build_rankings(summarize_products(remaining))
    print(f"\nSensitivity check excluding invoice {SENSITIVITY_INVOICE}")
    print(f"Quantity leader: {rankings['Quantity'].iloc[0]['Description']}")
    print(f"Sales amount leader: {rankings['Sales'].iloc[0]['Description']}")
    print(f"Products appearing in both Top 10 lists: {len(ranking_overlap(rankings))}")


def analyze_dataset(sales, dataset_name, order_key, output_dir):
    totals = summarize_products(sales)
    rankings = build_rankings(totals)
    shared_keys = ranking_overlap(rankings)
    concentration = build_sales_concentration(totals)
    profile, lower, upper = build_price_profile(sales, totals, rankings, order_key)

    print("\n{} | {:,} merchandise lines | {:,} product keys".format(
        dataset_name, len(sales), len(totals)
    ))
    print("{} products appear in both Top 10 lists.".format(len(shared_keys)))
    units = totals["Quantity"].sum()
    amount = totals["Sales"].sum()
    if units != sales["Quantity"].sum() or not isclose(amount, sales["Sales"].sum(), rel_tol=1e-12):
        raise ValueError(f"{dataset_name}: line and product totals do not agree")
    print(f"Validated product totals: {units:,} units and {amount:,.3f} in sales.")
    print_rankings(rankings)
    print_sales_concentration(concentration)
    print_price_profile(profile, rankings, lower, upper)

    first_date = sales["InvoiceDate"].min().date()
    last_date = sales["InvoiceDate"].max().date()
    context = "{} | Positive merchandise sales | {} to {}".format(
        dataset_name, first_date, last_date
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    save_ranking_charts(rankings, shared_keys, context, output_dir)
    save_price_chart(profile, lower, upper, context, output_dir)
    print("\nCharts saved to {}".format(output_dir))
    return concentration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all"] + list(DATASETS), default="all")
    parser.add_argument(
        "--data-dir", type=Path, default=PROJECT_DIR.parents[1] / "data" / "cleaned",
        help="Folder containing the cleaned CSV files (default: data/cleaned)",
    )
    args = parser.parse_args()
    datasets = DATASETS
    if args.dataset != "all":
        datasets = {args.dataset: DATASETS[args.dataset]}

    concentration_by_dataset = {}
    # Read one CSV per iteration and pass its DataFrame to the same analysis.
    for dataset, config in datasets.items():
        sales_path = args.data_dir / config["filename"]
        sales = load_sales(sales_path, config["order_key"])
        output_dir = PRODUCT_OUTPUT_DIR / dataset
        concentration_by_dataset[config["name"]] = analyze_dataset(
            sales, config["name"], config["order_key"], output_dir
        )
        if dataset == "ecomm":
            print_invoice_sensitivity(sales)

    chart_dir = PRODUCT_OUTPUT_DIR
    if args.dataset != "all":
        chart_dir = chart_dir / args.dataset
    chart_path = chart_dir / "sales_concentration.png"
    save_concentration_chart(concentration_by_dataset, chart_path)
    print("\nSales concentration chart saved to {}".format(chart_path))


if __name__ == "__main__":
    main()
