"""Verify every exported order line against the XLS source, without pandas.

python verify_superstore.py --input "Global Superstore.xls" --output results
"""
from pathlib import Path
from collections import defaultdict
from decimal import Decimal
from typing import Any
import argparse
import csv
import hashlib
import json
import math

import xlrd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "Global Superstore.xls"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "global_superstore"


EXPECTED_PREFIX = ["SourceRow", "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country", "Sales", "CustomerIDMissing",
    "DescriptionMissing", "CountryUnspecified", "IsServiceOrAdjustment",
    "TransactionType", "HighQuantityOrPrice"]
OUTPUT_NAMES = {"Order ID": "InvoiceNo", "Product ID": "StockCode",
    "Product Name": "Description", "Order Date": "InvoiceDate", "Customer ID": "CustomerID"}


def quantile99(values):
    values = sorted(values)
    index = (len(values) - 1) * .99
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def verify(input_path, output_dir):
    path, base = Path(input_path), Path(output_dir)
    summary = json.loads((base / "cleaning_summary.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == summary["source_sha256"]
    book = xlrd.open_workbook(str(path))
    sheet = book.sheet_by_name("Orders")
    columns = sheet.row_values(0)
    source_rows: dict[int, dict[str, Any]] = {
        i + 1: dict(zip(columns, sheet.row_values(i))) for i in range(1, sheet.nrows)
    }
    contexts = defaultdict(set)
    product_names = defaultdict(set)
    for row in source_rows.values():
        key = (row["Order ID"].strip(), row["Market"].strip())
        contexts[key].add((row["Customer ID"].strip(), row["Order Date"], row["Country"].strip()))
        product_names[row["Product ID"].strip()].add(row["Product Name"].strip())
    return_sheet = book.sheet_by_name("Returns")
    returns = set()
    for i in range(1, return_sheet.nrows):
        raw = dict(zip(return_sheet.row_values(0), return_sheet.row_values(i)))
        market = raw["Market"].strip()
        returns.add((raw["Order ID"].strip(), "US" if market == "United States" else market))
    people = book.sheet_by_name("People")
    people_regions = {people.cell_value(i, 1).strip() for i in range(1, people.nrows)}
    q99 = quantile99([row["Quantity"] for row in source_rows.values()])
    p99 = quantile99([row["Sales"] / row["Quantity"] for row in source_rows.values()])
    assert q99 == summary["outlier_thresholds"]["quantity_p99"]
    assert abs(p99 - summary["outlier_thresholds"]["effective_unit_price_p99"]) < 1e-10
    seen, totals = set(), {c: Decimal("0") for c in ("Sales", "Profit", "Quantity", "Shipping Cost")}
    flag_counts = defaultdict(int)
    with (base / "Global_Superstore_cleaned.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        assert fieldnames is not None
        assert fieldnames[:16] == EXPECTED_PREFIX
        assert len(fieldnames) == 40 and len(set(fieldnames)) == 40
        for row in reader:
            record = int(row["SourceRow"])
            assert record not in seen
            seen.add(record)
            raw = source_rows[record]
            for c in columns:
                value = raw[c]
                output_column = OUTPUT_NAMES.get(c, c)
                if c in ("Order Date", "Ship Date"):
                    assert row[output_column] == xlrd.xldate_as_datetime(value, book.datemode).strftime("%Y-%m-%d")
                elif c == "Postal Code":
                    expected = "" if value == "" else str(int(value))
                    if expected and raw["Country"].strip() == "United States":
                        expected = expected.zfill(5)
                    assert row[c] == expected
                elif isinstance(value, (int, float)):
                    assert Decimal(row[output_column]) == Decimal(str(value)), (record, c)
                else:
                    assert row[output_column] == value.strip(), (record, c)
            key = (row["InvoiceNo"], row["Market"])
            expected_flags = {
                "ReturnRecordMatched": key in returns,
                "OrderKeyReused": len(contexts[key]) > 1,
                "ReturnMatchAmbiguous": key in returns and len(contexts[key]) > 1,
                "PostalCodeMissing": row["Postal Code"] == "",
                "NegativeProfit": raw["Profit"] < 0,
                "RegionOwnerMissing": row["Region"] not in people_regions,
                "ProductIDNameConflict": len(product_names[row["StockCode"]]) > 1,
                "HighQuantityOrPrice": raw["Quantity"] > q99 or raw["Sales"] / raw["Quantity"] > p99,
                "CustomerIDMissing": not bool(row["CustomerID"]),
                "DescriptionMissing": not bool(row["Description"]),
                "CountryUnspecified": row["Country"].casefold() == "unspecified",
                "IsServiceOrAdjustment": False,
            }
            assert int(row["OrderContextCount"]) == len(contexts[key])
            assert math.isclose(float(row["UnitPrice"]), raw["Sales"] / raw["Quantity"], rel_tol=1e-14)
            assert row["TransactionType"] == "Sale"
            for name, expected in expected_flags.items():
                assert row[name] == str(expected), (record, name)
                flag_counts[name] += int(expected)
            for c in totals:
                totals[c] += Decimal(row[c])
    assert seen == set(source_rows)
    for c, exported_total in totals.items():
        source_total = sum((Decimal(str(row[c])) for row in source_rows.values()), Decimal("0"))
        assert exported_total == source_total
    # The source has no duplicates or invalid lines, so all audit files are empty.
    for filename in ("Global_Superstore_excluded.csv", "duplicates_orders.csv",
                     "duplicates_returns.csv", "duplicates_people.csv"):
        with (base / filename).open(encoding="utf-8-sig", newline="") as handle:
            assert not list(csv.DictReader(handle))
    with (base / "Global_Superstore_returns.csv").open(encoding="utf-8-sig", newline="") as handle:
        exported_returns = list(csv.DictReader(handle))
    assert len(exported_returns) == return_sheet.nrows - 1
    assert {(r["Order ID"], r["Market"]) for r in exported_returns} == returns
    result = {"source_sha256_unchanged": "PASS", "all_original_order_fields_verified": "PASS",
              "all_original_measure_totals_preserved": "PASS", "all_order_rows_present_once": "PASS",
              "all_analysis_flags_independently_verified": "PASS", "return_keys_verified": "PASS",
              "ecomm_header_prefix_and_40_unique_columns": "PASS",
              "verified_order_rows": len(seen), "verified_original_columns": len(columns),
              "exact_decimal_export_totals": {c: str(v) for c, v in totals.items()},
              "flag_counts": dict(flag_counts)}
    (base / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    verify(args.input, args.output)
