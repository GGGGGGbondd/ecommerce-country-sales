"""Independent verification using the Python standard library (no pandas).

Run from the project root: python parts/1/verify_ecomm.py
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "08ecomm.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "08ecomm"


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
                expected = (q * p).quantize(Decimal("0.0001"), rounding=ROUND_HALF_EVEN)
                assert expected == amount, f"Incorrect Sales at source record {record_id}"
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
    assert counts["08ecomm_cleaned.csv"] == summary["sales_rows"]
    assert counts["08ecomm_returns.csv"] == summary["return_rows"]
    assert counts["08ecomm_excluded.csv"] == summary["excluded_rows"]
    assert counts["08ecomm_duplicates.csv"] == summary["exact_duplicates_removed"]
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
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    verify(args.input, args.output)
