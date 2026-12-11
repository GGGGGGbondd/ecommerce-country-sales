"""Clean 08ecomm.csv with pandas; retain an audit trail for every source row.

Install from the project root: python -m pip install -r requirements.txt
Run from the project root: python parts/1/clean_ecomm.py
The input file is never modified. Sales and returns are exported separately.
"""

from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
from typing import cast
import argparse
import hashlib
import json

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "08ecomm.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "08ecomm"


COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
           "UnitPrice", "CustomerID", "Country"]
# These known codes describe charges/adjustments rather than ordinary products.
# Flag them for later product ranking; do not remove them from transaction totals.
SERVICE_CODES = {"POST", "DOT", "M", "C2", "D", "S", "BANK CHARGES",
                 "AMAZONFEE", "CRUK", "B"}


def read_source(path):
    """Read IDs as strings so leading zeros and missing IDs are preserved."""
    for encoding in ("utf-8-sig", "cp1252", "latin1"):
        try:
            frame = pd.read_csv(path, encoding=encoding, dtype="string",
                                keep_default_na=False, on_bad_lines="error")
            if list(frame.columns) != COLUMNS:
                raise ValueError(f"Expected columns {COLUMNS}; got {list(frame.columns)}")
            return frame, encoding
        except UnicodeDecodeError:
            continue
    raise ValueError("Cannot decode the source file.")


def profile(frame):
    """Compact per-column profile; a row represents an invoice line, not an order."""
    records = []
    for column in COLUMNS:
        s = frame[column]
        missing = s.isna() | s.fillna("").str.strip().eq("")
        records.append({"Column": column, "Rows": len(frame),
                        "Missing": int(missing.sum()),
                        "MissingPercent": round(float(missing.mean() * 100), 4),
                        "DistinctNonMissing": int(s.mask(missing).nunique())})
    return pd.DataFrame(records)


def add_analysis_columns(frame):
    """Keep original dimensions and add signed sales and transparent flags."""
    frame = frame.copy()
    # Round the decimal product, including exact halfway cases.
    sales = []
    for quantity, unit_price in zip(frame["Quantity"], frame["UnitPrice"]):
        amount = Decimal(int(quantity)) * Decimal(str(unit_price))
        rounded = amount.quantize(Decimal("0.0001"), rounding=ROUND_HALF_EVEN)
        sales.append(float(rounded))
    frame["Sales"] = sales
    frame["CustomerIDMissing"] = frame["CustomerID"].isna()
    frame["DescriptionMissing"] = frame["Description"].isna()
    frame["CountryUnspecified"] = frame["Country"].str.casefold().eq("unspecified")
    frame["IsServiceOrAdjustment"] = frame["StockCode"].str.upper().isin(SERVICE_CODES)
    return frame


def write_csv(frame, path):
    # UTF-8 BOM permits readable opening in Excel. Missing IDs stay empty.
    frame.to_csv(path, index=False, encoding="utf-8-sig",
                 date_format="%Y-%m-%d %H:%M:%S")


def clean_dataset(input_path, output_dir):
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if input_path.parent == output_dir:
        raise ValueError("Use a separate output directory to protect the input.")
    source_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()
    raw, encoding = read_source(input_path)
    n = len(raw)
    before_profile = profile(raw)

    # 1. Strip surrounding whitespace; do not alter case or country meanings.
    normalized = raw.copy()
    whitespace_cells = 0
    for column in COLUMNS:
        stripped = normalized[column].str.strip()
        whitespace_cells += int(normalized[column].ne(stripped).to_numpy().sum())
        normalized[column] = stripped.mask(stripped.eq(""), pd.NA)

    # 2. Remove exact full-row duplicates after whitespace normalization.
    # InvoiceNo alone and InvoiceNo+StockCode are NOT unique line identifiers.
    # This is an analytical assumption; duplicates remain recoverable in an audit.
    duplicate_mask = normalized.duplicated(subset=COLUMNS, keep="first")
    # SourceRow is a logical CSV record number (header=1), not a physical line.
    normalized.insert(0, "SourceRow", np.arange(2, n + 2))
    duplicates = raw.loc[duplicate_mask].copy()
    duplicates.insert(0, "SourceRow", normalized.loc[duplicate_mask, "SourceRow"])
    duplicates["RemovalReason"] = "exact_duplicate_after_whitespace_normalization"
    work = normalized.loc[~duplicate_mask].copy()

    # 3. Convert dates with an EXPLICIT US month/day/year format.
    # Example: 12/1/2010 means 1 December 2010, not 12 January.
    date = cast(pd.Series, pd.to_datetime(work["InvoiceDate"], format="%m/%d/%Y %H:%M", errors="coerce"))
    quantity = cast(pd.Series, pd.to_numeric(work["Quantity"], errors="coerce"))
    price = cast(pd.Series, pd.to_numeric(work["UnitPrice"], errors="coerce"))
    finite_q = quantity.notna() & np.isfinite(quantity.fillna(0).astype(float))
    finite_p = price.notna() & np.isfinite(price.fillna(0).astype(float))
    customer_invalid = work["CustomerID"].notna() & ~work["CustomerID"].str.fullmatch(r"\d+", na=False)
    cancelled = work["InvoiceNo"].str.upper().str.startswith("C", na=False)

    # 4. Assign one primary removal reason per nonduplicate row.
    # Stage counts are mutually exclusive; they must reconcile to source rows.
    reasons = pd.Series("", index=work.index, dtype="string")
    rules = [
        ("missing_invoice_or_stock_or_country", work[["InvoiceNo", "StockCode", "Country"]].isna().any(axis=1)),
        ("invalid_invoice_date", date.isna()),
        ("invalid_or_noninteger_quantity", ~finite_q | quantity.mod(1).ne(0).fillna(True)),
        ("invalid_unit_price", ~finite_p),
        ("invalid_customer_id", customer_invalid),
        ("nonpositive_unit_price", price.le(0)),
        ("zero_quantity", quantity.eq(0)),
        ("cancelled_invoice_with_positive_quantity", cancelled & quantity.gt(0)),
        ("negative_quantity_without_cancelled_invoice", ~cancelled & quantity.lt(0)),
        ("unrecognized_invoice_format", ~work["InvoiceNo"].str.fullmatch(r"\d{6}|[Cc]\d{6}", na=False)),
    ]
    independent_flags = {name: int(mask.fillna(False).sum()) for name, mask in rules}
    for name, mask in rules:
        reasons.loc[reasons.eq("") & mask.fillna(False)] = name
    excluded = raw.loc[reasons.index[reasons.ne("").to_numpy()]].copy()
    excluded.insert(0, "SourceRow", normalized.loc[excluded.index, "SourceRow"])
    excluded["RemovalReason"] = reasons.loc[excluded.index]

    # 5. Keep valid positive sales and valid signed cancellation/return lines.
    # Missing CustomerID is deliberately NOT imputed or dropped.
    valid = work.loc[reasons.eq("")].copy()
    valid["InvoiceDate"] = date.loc[valid.index]
    valid["Quantity"] = quantity.loc[valid.index].astype("int64")
    valid["UnitPrice"] = price.loc[valid.index].astype("float64")
    valid = add_analysis_columns(valid)
    valid["TransactionType"] = np.where(valid["Quantity"].gt(0), "Sale", "ReturnOrCancellation")
    sales = valid.loc[valid["TransactionType"].eq("Sale")].copy()
    returns = valid.loc[valid["TransactionType"].eq("ReturnOrCancellation")].copy()
    # High quantity/price alone does not prove an error. Flag, retain, and document.
    q99 = float(sales["Quantity"].quantile(.99))
    p99 = float(sales["UnitPrice"].quantile(.99))
    for frame in (sales, returns):
        frame["HighQuantityOrPrice"] = frame["Quantity"].abs().gt(q99) | frame["UnitPrice"].gt(p99)
        frame.sort_values(["InvoiceDate", "InvoiceNo", "StockCode", "SourceRow"], inplace=True)
        frame.reset_index(drop=True, inplace=True)

    # 6. Check partition coverage, business rules, and preservation of the input.
    groups = [sales, returns, excluded, duplicates]
    covered = cast(pd.Series, pd.concat([f["SourceRow"] for f in groups], ignore_index=True))
    assert len(covered) == n and covered.nunique() == n
    assert set(covered) == set(range(2, n + 2))
    assert sales["Quantity"].gt(0).all() and sales["UnitPrice"].gt(0).all()
    assert returns["Quantity"].lt(0).all() and returns["UnitPrice"].gt(0).all()
    assert not sales[COLUMNS].duplicated().any()
    assert not returns[COLUMNS].duplicated().any()
    assert valid["InvoiceDate"].notna().all()
    assert hashlib.sha256(input_path.read_bytes()).hexdigest() == source_hash

    # 7. Export all results plus a reproducible reconciliation and data profile.
    write_csv(sales, output_dir / "08ecomm_cleaned.csv")
    write_csv(returns, output_dir / "08ecomm_returns.csv")
    write_csv(excluded, output_dir / "08ecomm_excluded.csv")
    write_csv(duplicates, output_dir / "08ecomm_duplicates.csv")
    write_csv(before_profile, output_dir / "profile_before.csv")
    after_profile = profile(sales.assign(InvoiceDate=sales.InvoiceDate.astype("string"),
                                        Quantity=sales.Quantity.astype("string"),
                                        UnitPrice=sales.UnitPrice.astype("string")))
    write_csv(after_profile, output_dir / "profile_after.csv")
    stages = [{"Category": "Input", "Rows": n},
              {"Category": "Exact duplicates removed", "Rows": len(duplicates)}]
    stages.extend({"Category": f"Excluded: {reason}", "Rows": int(count)}
                  for reason, count in excluded["RemovalReason"].value_counts().items())
    stages.extend([{"Category": "Valid positive sales", "Rows": len(sales)},
                   {"Category": "Valid returns/cancellations", "Rows": len(returns)}])
    write_csv(pd.DataFrame(stages), output_dir / "cleaning_audit.csv")
    summary = {
        "source_file": input_path.name, "source_sha256": source_hash,
        "encoding": encoding, "date_format_in_source": "%m/%d/%Y %H:%M",
        "input_rows": n, "input_columns": len(COLUMNS),
        "source_date_min": str(date.min()), "source_date_max": str(date.max()),
        "whitespace_cells_trimmed": whitespace_cells,
        "missing_before": dict(zip(before_profile.Column, before_profile.Missing)),
        "exact_duplicates_removed": len(duplicates),
        "excluded_rows": len(excluded),
        "exclusion_reasons_mutually_exclusive": excluded.RemovalReason.value_counts().to_dict(),
        "quality_flags_after_dedup_overlap_allowed": independent_flags,
        "sales_rows": len(sales), "return_rows": len(returns),
        "sales_missing_customer_id": int(sales.CustomerIDMissing.sum()),
        "sales_with_customer_id": int(sales.CustomerID.notna().sum()),
        "distinct_identified_sales_customers": int(sales.CustomerID.nunique()),
        "sales_countries_including_unspecified": int(sales.Country.nunique()),
        "sales_missing_description": int(sales.DescriptionMissing.sum()),
        "sales_service_or_adjustment_rows": int(sales.IsServiceOrAdjustment.sum()),
        "outlier_flag_thresholds": {"quantity_sales_p99": q99, "unit_price_sales_p99": p99},
        "sales_outlier_flagged_not_removed": int(sales.HighQuantityOrPrice.sum()),
        "row_partition_check": "PASS", "input_unchanged_sha256_check": "PASS",
        "notes": [
            "Exact duplicate removal assumes identical full rows are repeated records; no line ID is supplied.",
            "Gross sales exclude returns. Concatenate sales and returns for signed net transaction amounts.",
            "Both the sales and returns exports retain service or adjustment lines that pass the cleaning rules.",
            "Customer counts use distinct nonmissing CustomerID; unidentified sales remain in sales totals.",
            "Country labels are preserved; Unspecified is an unknown category, not a real country.",
            "Service/adjustment flags identify known codes only; validate other unusual codes before product ranking.",
            "Some extreme sales have offsetting cancellations; review net quantities before product ranking.",
            "No currency column is present; amounts use original price units without currency conversion.",
            "Dates are timezone-naive; no timezone was inferred. December 2011 is only partially covered.",
        ],
    }
    (output_dir / "cleaning_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    clean_dataset(args.input, args.output)
