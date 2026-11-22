"""Independent verification using the Python standard library (no pandas).

python verify_ecomm.py --input 08ecomm.csv --output results
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path


def verify(input_path, output_dir):
    base = Path(output_dir)
    summary = json.loads((base / "cleaning_summary.json").read_text(encoding="utf-8"))
    counts, totals, samples = {}, {}, {}
    covered = set()
    for filename in ("08ecomm_cleaned.csv", "08ecomm_returns.csv",
                     "08ecomm_excluded.csv", "08ecomm_duplicates.csv"):
        count, amount_sum = 0, Decimal("0")
        with (base / filename).open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                record_id = int(row["SourceRow"])
                assert record_id not in covered, "Output categories overlap"
                covered.add(record_id)
                count += 1
                if "Sales" not in row:
                    continue
                q, p, amount = (Decimal(row[c]) for c in ("Quantity", "UnitPrice", "Sales"))
                assert q * p == amount, f"Incorrect Sales at source record {record_id}"
                assert p > 0
                assert q > 0 if filename == "08ecomm_cleaned.csv" else q < 0
                datetime.strptime(row["InvoiceDate"], "%Y-%m-%d %H:%M:%S")
                amount_sum += amount
                if record_id in (2, 3, 4, 100000, 200000, 400000):
                    samples[record_id] = row
        counts[filename] = count
        if filename in ("08ecomm_cleaned.csv", "08ecomm_returns.csv"):
            totals[filename] = str(amount_sum)
    assert covered == set(range(2, summary["input_rows"] + 2))
    assert Decimal(totals["08ecomm_cleaned.csv"]) == Decimal(str(summary["gross_positive_line_amount"]))
    assert Decimal(totals["08ecomm_returns.csv"]) == Decimal(str(summary["signed_return_line_amount"]))
    source = Path(input_path)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == summary["source_sha256"]
    with source.open(encoding=summary["encoding"], newline="") as handle:
        for record_id, raw in enumerate(csv.DictReader(handle), start=2):
            if record_id not in samples:
                continue
            clean = samples[record_id]
            for column in ("InvoiceNo", "StockCode", "Description", "CustomerID", "Country"):
                assert raw[column].strip() == clean[column]
            assert datetime.strptime(raw["InvoiceDate"], "%m/%d/%Y %H:%M") == datetime.strptime(clean["InvoiceDate"], "%Y-%m-%d %H:%M:%S")
    results = {"independent_csv_partition_check": "PASS",
               "all_exported_sales_values_decimal_check": "PASS",
               "all_exported_dates_parse_check": "PASS",
               "source_sample_value_check": "PASS",
               "source_sha256_check": "PASS",
               "sample_source_records": sorted(samples),
               "counts": counts, "exact_decimal_totals": totals}
    (base / "verification.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("08ecomm.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    verify(args.input, args.output)
