"""Clean the supplied Global Superstore workbook using pandas.

The supplied .csv is actually an XLS workbook with Orders, Returns and People.
Install: python -m pip install -r requirements.txt
Run: python clean_superstore.py --input "Global Superstore.csv" --output results
Original files are never modified. Negative profits and flagged outliers stay.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd

# Optional local installation; ordinary users can just install requirements.txt.
BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
LOCAL_DEPS = BASE / ".deps"
if LOCAL_DEPS.is_dir():
    sys.path.insert(0, str(LOCAL_DEPS))

ORDER_COLUMNS = ["Row ID", "Order ID", "Order Date", "Ship Date", "Ship Mode",
    "Customer ID", "Customer Name", "Segment", "City", "State", "Country",
    "Postal Code", "Market", "Region", "Product ID", "Category", "Sub-Category",
    "Product Name", "Sales", "Quantity", "Discount", "Profit", "Shipping Cost",
    "Order Priority"]
KEY = ["Order ID", "Market"]
MEASURES = ["Sales", "Quantity", "Discount", "Profit", "Shipping Cost"]
REQUIRED = ["Row ID", "Order ID", "Customer ID", "Product ID", "Country", "Market"]
ECOMM_COLUMNS = ["SourceRow", "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country", "Sales", "CustomerIDMissing",
    "DescriptionMissing", "CountryUnspecified", "IsServiceOrAdjustment",
    "TransactionType", "HighQuantityOrPrice"]
OUTPUT_RENAMES = {"Order ID": "InvoiceNo", "Product ID": "StockCode",
    "Product Name": "Description", "Order Date": "InvoiceDate",
    "Customer ID": "CustomerID", "EffectiveUnitPrice": "UnitPrice"}


def align_ecomm_headers(orders):
    """Use the 08ecomm result's 16-column prefix; retain all other columns."""
    result = orders.rename(columns=OUTPUT_RENAMES).copy()
    result["CustomerIDMissing"] = result.CustomerID.isna()
    result["DescriptionMissing"] = result.Description.isna()
    result["CountryUnspecified"] = result.Country.fillna("").str.casefold().eq("unspecified")
    # This dataset's three supplied categories describe merchandise. No service
    # coding system is provided, so this is an explicit dataset-specific rule.
    if not result.Category.isin(["Furniture", "Office Supplies", "Technology"]).all():
        raise ValueError("Review service classification for unexpected categories.")
    result["IsServiceOrAdjustment"] = False
    # Positive order-line records remain sales even if a return key is matched.
    # The separate Returns sheet cannot identify returned quantities/refunds.
    result["TransactionType"] = "Sale"
    extra_columns = [c for c in result.columns if c not in ECOMM_COLUMNS]
    return result[ECOMM_COLUMNS + extra_columns]


def read_source(path):
    """Detect actual contents instead of trusting the misleading extension."""
    magic = Path(path).read_bytes()[:8]
    if magic == bytes.fromhex("d0cf11e0a1b11ae1"):
        engine, detected = "xlrd", "Excel XLS (OLE/BIFF), despite .csv extension"
    elif magic[:2] == b"PK":
        engine, detected = "openpyxl", "Excel XLSX (ZIP)"
    else:
        raise ValueError("Expected the supplied Excel workbook with three sheets; this is not an Excel file.")
    with pd.ExcelFile(path, engine=engine) as book:
        if not {"Orders", "Returns", "People"}.issubset(book.sheet_names):
            raise ValueError(f"Required sheets missing: {book.sheet_names}")
        sheets = {name: pd.read_excel(book, sheet_name=name)
                  for name in ("Orders", "Returns", "People")}
    if list(sheets["Orders"].columns) != ORDER_COLUMNS:
        raise ValueError("Unexpected Orders schema; review the cleaning rules first.")
    return sheets, detected


def normalize_strings(frame):
    """Trim surrounding whitespace, preserving identifiers and names."""
    result = frame.copy()
    changes = 0
    for c in frame.columns:
        if pd.api.types.is_string_dtype(frame[c]) or frame[c].dtype == "object":
            old = frame[c].astype("string")
            new = old.str.strip().replace("", pd.NA)
            changes += int((old.fillna("") != new.fillna("")).sum())
            result[c] = new
    return result, changes


def profile(frame):
    return pd.DataFrame([{"Column": c, "Dtype": str(frame[c].dtype),
                          "Rows": len(frame), "Missing": int(frame[c].isna().sum()),
                          "MissingPercent": round(float(frame[c].isna().mean() * 100), 4),
                          "DistinctNonMissing": int(frame[c].nunique())}
                         for c in frame.columns])


def write_csv(frame, path):
    # Retain source monetary precision; Sales is already a line amount.
    frame.to_csv(path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")


def clean_dataset(input_path, output_dir):
    input_path, output_dir = Path(input_path).resolve(), Path(output_dir).resolve()
    if input_path.parent == output_dir:
        raise ValueError("Use a separate output folder to protect the input.")
    output_dir.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()
    raw, detected_format = read_source(input_path)
    cleaned, trimmed, duplicates = {}, {}, {}
    for name, source in raw.items():
        normalized, trimmed[name] = normalize_strings(source)
        mask = normalized.duplicated(keep="first")
        # SourceRow is the original row number in this Excel sheet, header=1.
        normalized.insert(0, "SourceRow", np.arange(2, len(source) + 2))
        duplicates[name] = normalized.loc[mask].copy()
        cleaned[name] = normalized.loc[~mask].copy()

    # Orders are invoice/order LINES. Do not deduplicate by Order ID/Product ID.
    orders, returns, people = (cleaned[n] for n in ("Orders", "Returns", "People"))
    before = profile(raw["Orders"])
    for c in ("Order Date", "Ship Date"):
        # Source cells are native Excel dates; no locale/date-text guessing.
        if not pd.api.types.is_datetime64_any_dtype(orders[c]):
            raise ValueError(f"{c} is not an Excel date column; review before parsing.")
        orders[c] = pd.to_datetime(orders[c], errors="coerce")
    for c in MEASURES + ["Row ID"]:
        orders[c] = pd.to_numeric(orders[c], errors="coerce")

    # Assign one mutually exclusive primary exclusion reason.
    reasons = pd.Series("", index=orders.index, dtype="string")
    invalid_measure = pd.Series(False, index=orders.index)
    for c in MEASURES + ["Row ID"]:
        invalid_measure |= orders[c].isna() | ~np.isfinite(orders[c].fillna(0).astype(float))
    rules = [
        ("missing_required_identifier_or_country", orders[REQUIRED].isna().any(axis=1)),
        ("invalid_numeric_value", invalid_measure),
        ("invalid_date", orders[["Order Date", "Ship Date"]].isna().any(axis=1)),
        ("invalid_row_id", orders["Row ID"].le(0) | orders["Row ID"].mod(1).ne(0)),
        ("nonpositive_or_noninteger_quantity", orders.Quantity.le(0) | orders.Quantity.mod(1).ne(0)),
        ("nonpositive_sales", orders.Sales.le(0)),
        ("discount_outside_0_1", ~orders.Discount.between(0, 1)),
        ("negative_shipping_cost", orders["Shipping Cost"].lt(0)),
        ("ship_date_before_order_date", orders["Ship Date"].lt(orders["Order Date"])),
    ]
    rule_counts = {name: int(mask.fillna(False).sum()) for name, mask in rules}
    for name, mask in rules:
        reasons.loc[reasons.eq("") & mask.fillna(False)] = name
    excluded = orders.loc[reasons.ne("")].copy()
    excluded["RemovalReason"] = reasons.loc[excluded.index]
    orders = orders.loc[reasons.eq("")].copy()
    orders["Row ID"] = orders["Row ID"].astype("int64")
    orders["Quantity"] = orders["Quantity"].astype("int64")
    if orders["Row ID"].duplicated().any():
        raise ValueError("Conflicting Row ID values; do not silently deduplicate them.")

    # Postal codes are identifiers, not numeric measures. All known codes here
    # are US ZIPs. Restore 5 digits (e.g. 2149 -> 02149); retain missing values.
    postal = orders["Postal Code"]
    if postal.notna().any() and (postal.dropna().mod(1).ne(0).any() or postal.dropna().lt(0).any()):
        raise ValueError("Unexpected postal-code format; review before converting.")
    orders["Postal Code"] = postal.astype("Int64").astype("string")
    us = orders.Country.eq("United States") & orders["Postal Code"].notna()
    padded_zip_count = int((us & orders["Postal Code"].str.len().lt(5)).sum())
    orders.loc[us, "Postal Code"] = orders.loc[us, "Postal Code"].str.zfill(5)

    # Reconcile the one verified Market alias across sheets.
    returns["OriginalMarket"] = returns["Market"]
    alias_count = int(returns.Market.eq("United States").sum())
    returns["Market"] = returns.Market.replace({"United States": "US"})
    if returns[KEY].isna().any().any() or returns.duplicated(KEY).any():
        raise ValueError("Missing or conflicting Returns keys; review the source.")
    if not returns.Returned.str.casefold().eq("yes").all():
        raise ValueError("Unexpected Returned values; review their meaning first.")
    if people.Region.isna().any() or people.Region.duplicated().any():
        raise ValueError("People Region is not a unique populated dimension key.")

    # A repeated order number can describe multiple order contexts. Match by
    # Order ID + Market, and explicitly flag context ambiguity. Returns has no
    # returned product, quantity, date or refund amount; never invent negatives.
    context_columns = KEY + ["Customer ID", "Order Date", "Country"]
    contexts = (orders[context_columns].drop_duplicates().groupby(KEY, dropna=False)
                .size().rename("OrderContextCount").reset_index())
    returns = returns.merge(contexts, on=KEY, how="left", validate="one_to_one")
    returns["MatchedToOrders"] = returns.OrderContextCount.notna()
    returns["ReturnMatchAmbiguous"] = returns.OrderContextCount.gt(1)
    lookup = returns[KEY].assign(ReturnRecordMatched=True)
    orders = orders.merge(lookup, on=KEY, how="left", validate="many_to_one")
    orders["ReturnRecordMatched"] = orders.ReturnRecordMatched.eq(True)
    orders = orders.merge(contexts, on=KEY, how="left", validate="many_to_one")
    orders["OrderKeyReused"] = orders.OrderContextCount.gt(1)
    orders["ReturnMatchAmbiguous"] = orders.ReturnRecordMatched & orders.OrderKeyReused
    orders["PostalCodeMissing"] = orders["Postal Code"].isna()
    orders["NegativeProfit"] = orders.Profit.lt(0)
    orders["RegionOwnerMissing"] = ~orders.Region.isin(people.Region)
    conflicting_products = orders.groupby("Product ID")["Product Name"].nunique().gt(1)
    orders["ProductIDNameConflict"] = orders["Product ID"].map(conflicting_products).fillna(False)

    # Sales is already the discounted line total: NEVER Sales * Quantity again.
    orders["EffectiveUnitPrice"] = orders.Sales / orders.Quantity
    q99 = float(orders.Quantity.quantile(.99))
    price99 = float(orders.EffectiveUnitPrice.quantile(.99))
    orders["HighQuantityOrPrice"] = orders.Quantity.gt(q99) | orders.EffectiveUnitPrice.gt(price99)
    orders.sort_values(["Order Date", "Order ID", "Row ID"], inplace=True)
    orders.reset_index(drop=True, inplace=True)

    # Record dimension/join issues instead of guessing a correction.
    issues = []
    for region in sorted(set(orders.Region) - set(people.Region)):
        issues.append({"Issue": "orders_region_without_people_key", "Key": region,
                       "AffectedOrderLines": int(orders.Region.eq(region).sum()),
                       "Action": "retained; no owner inferred"})
    for region in sorted(set(people.Region) - set(orders.Region)):
        issues.append({"Issue": "people_region_without_orders_key", "Key": region,
                       "AffectedOrderLines": 0, "Action": "retained; no spelling correction inferred"})
    issue_frame = pd.DataFrame(issues, columns=["Issue", "Key", "AffectedOrderLines", "Action"])

    # Validate coverage, one-to-many joins and value preservation.
    covered = pd.concat([orders.SourceRow, excluded.SourceRow, duplicates["Orders"].SourceRow])
    assert len(covered) == len(raw["Orders"]) and covered.nunique() == len(raw["Orders"])
    assert set(covered) == set(range(2, len(raw["Orders"]) + 2))
    assert orders["Row ID"].is_unique and not orders[ORDER_COLUMNS].duplicated().any()
    for c in ["Sales", "Quantity", "Profit", "Shipping Cost"]:
        expected = raw["Orders"].loc[orders.SourceRow.to_numpy() - 2, c].to_numpy()
        assert np.array_equal(orders[c].to_numpy(), expected), f"Source values changed: {c}"
    assert hashlib.sha256(input_path.read_bytes()).hexdigest() == source_hash

    export_orders = align_ecomm_headers(orders)
    assert export_orders.columns[:len(ECOMM_COLUMNS)].tolist() == ECOMM_COLUMNS
    assert export_orders.columns.is_unique and len(export_orders) == len(orders)
    write_csv(export_orders, output_dir / "Global_Superstore_cleaned.csv")
    write_csv(returns, output_dir / "Global_Superstore_returns.csv")
    write_csv(people, output_dir / "Global_Superstore_people.csv")
    write_csv(excluded, output_dir / "Global_Superstore_excluded.csv")
    for name, frame in duplicates.items():
        write_csv(frame, output_dir / f"duplicates_{name.lower()}.csv")
    write_csv(before, output_dir / "profile_before.csv")
    write_csv(profile(export_orders), output_dir / "profile_after.csv")
    write_csv(pd.DataFrame([{"OriginalColumn": old, "OutputColumn": new}
                           for old, new in OUTPUT_RENAMES.items()]),
              output_dir / "header_mapping.csv")
    write_csv(issue_frame, output_dir / "join_issues.csv")
    stages = [{"Sheet": name, "InputRows": len(raw[name]),
               "DuplicateRowsRemoved": len(duplicates[name]),
               "OtherRowsExcluded": len(excluded) if name == "Orders" else 0,
               "OutputRows": len(orders) if name == "Orders" else len(cleaned[name])}
              for name in raw]
    write_csv(pd.DataFrame(stages), output_dir / "cleaning_audit.csv")
    summary = {
        "source_file": input_path.name, "detected_format": detected_format,
        "source_sha256": source_hash,
        "input_rows_by_sheet": {n: len(f) for n, f in raw.items()},
        "orders_input_columns": len(ORDER_COLUMNS), "orders_output_rows": len(orders),
        "orders_output_columns": len(export_orders.columns),
        "shared_ecomm_header_prefix": ECOMM_COLUMNS,
        "header_renames": OUTPUT_RENAMES,
        "additional_output_columns": [c for c in export_orders.columns if c not in ECOMM_COLUMNS],
        "duplicate_rows_removed_by_sheet": {n: len(f) for n, f in duplicates.items()},
        "orders_excluded_rows": len(excluded), "rules_failed_overlap_allowed": rule_counts,
        "trimmed_cells_by_sheet": trimmed, "us_zip_codes_zero_padded": padded_zip_count,
        "postal_codes_missing_retained": int(orders.PostalCodeMissing.sum()),
        "negative_profit_rows_retained": int(orders.NegativeProfit.sum()),
        "outlier_thresholds": {"quantity_p99": q99, "effective_unit_price_p99": price99},
        "high_quantity_or_price_rows_retained": int(orders.HighQuantityOrPrice.sum()),
        "returns_market_alias_rows_normalized": alias_count,
        "returns_output_rows": len(returns),
        "return_keys_matched": int(returns.MatchedToOrders.sum()),
        "return_keys_unmatched": int((~returns.MatchedToOrders).sum()),
        "order_lines_with_return_record_match": int(orders.ReturnRecordMatched.sum()),
        "ambiguous_return_keys": int(returns.ReturnMatchAmbiguous.sum()),
        "ambiguous_return_matched_order_lines": int(orders.ReturnMatchAmbiguous.sum()),
        "reused_order_market_keys": int(contexts.OrderContextCount.gt(1).sum()),
        "product_ids_with_multiple_names": int(conflicting_products.sum()),
        "order_lines_with_product_id_name_conflict": int(orders.ProductIDNameConflict.sum()),
        "orders_region_without_people_key": sorted(set(orders.Region) - set(people.Region)),
        "people_region_without_orders_key": sorted(set(people.Region) - set(orders.Region)),
        "order_lines_without_region_owner": int(orders.RegionOwnerMissing.sum()),
        "distinct_customer_ids": int(orders["Customer ID"].nunique()),
        "distinct_customer_names": int(orders["Customer Name"].nunique()),
        "countries": int(orders.Country.nunique()),
        "order_date_min": str(orders["Order Date"].min()),
        "order_date_max": str(orders["Order Date"].max()),
        "totals": {c: float(orders[c].sum()) for c in ("Sales", "Profit", "Quantity", "Shipping Cost")},
        "row_coverage_and_no_join_expansion": "PASS",
        "original_sales_quantity_profit_shipping_preserved": "PASS",
        "input_sha256_unchanged": "PASS",
        "notes": [
            "No order rows are removed solely for missing postal code, negative profit or extreme values.",
            "ReturnRecordMatched is an order/market key match, not confirmed returned line quantities.",
            "Do not subtract all matched order sales to claim net sales: no line refunds/quantities are supplied.",
            "Some order/market keys refer to multiple customer/date/country contexts; matching is ambiguous.",
            "Sales is the existing discounted line amount. Output UnitPrice = Sales / Quantity (formerly EffectiveUnitPrice).",
            "IsServiceOrAdjustment is False under the supplied merchandise-category classification; there is no separate service-code field.",
            "TransactionType is Sale for positive order lines; ReturnRecordMatched does not determine returned line quantities.",
            "All dates are native Excel dates; timezone is not inferred.",
            "People AMEA and Orders EMEA are preserved as unresolved labels, not automatically equated.",
            "Customer names can share multiple IDs; no identity merging was inferred.",
            "Product IDs with multiple names are flagged; no product renaming was inferred.",
            "Currency units follow the supplied amounts; no conversion or unverified currency label is added.",
        ],
    }
    (output_dir / "cleaning_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("Global Superstore.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    clean_dataset(args.input, args.output)
