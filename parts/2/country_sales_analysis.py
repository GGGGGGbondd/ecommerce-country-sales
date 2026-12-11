"""Country-level sales analysis for the e-commerce project.

This module is intentionally limited to the team's country-sales contribution.
It treats the cleaned CSV files as the primary analysis inputs, preserves each
dataset's sales definition across all retained sales lines, and harmonizes
verified country aliases. It produces four report figures and validation results.
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

SECTION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SECTION_DIR.parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "cleaned"
SOURCE_DIR = PROJECT_ROOT / "data" / "cleaning_artifacts"
OUTPUT_DIR = SECTION_DIR / "outputs"
FIG_DIR = SECTION_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
VALIDATION_DIR = OUTPUT_DIR / "validation"

MONEY_ATOL = 1e-6
SHARE_ATOL = 1e-10

COUNTRY_MAPPING = {
    "EIRE": "Ireland",
    "USA": "United States",
    "RSA": "South Africa",
}
SPECIAL_LABELS = {
    "Unspecified", 
    "European Community", 
    "Channel Islands"
}
COLORS = {
    "a": "#2E5E8C",
    "b": "#C8553D",
    "accent": "#C8553D",
    "neutral": "#6b7280",
    "grid": "#d1d5db",
}


@dataclass(frozen=True)
class DatasetConfig:
    key: str
    label: str
    path: Path
    date_column: str
    currency_symbol: str = ""


DATASETS = (
    DatasetConfig(
        key="dataset_a",
        label="Dataset A (08ecomm)",
        path=DATA_DIR / "08ecomm_cleaned.csv",
        date_column="InvoiceDate",
        currency_symbol="£",
    ),
    DatasetConfig(
        key="dataset_b",
        label="Dataset B (Global Superstore)",
        path=DATA_DIR / "Global_Superstore_cleaned.csv",
        date_column="InvoiceDate",
        currency_symbol="$",
    ),
)


def configure_plot_style() -> None:
    """Use a consistent, readable style for all report figures."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.titlesize": 17,
            "axes.labelsize": 16,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": COLORS["grid"],
            "grid.alpha": 0.55,
            "grid.linestyle": "--",
            "legend.frameon": False,
            "legend.fontsize": 13,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
        }
    )


def load_dataset(config: DatasetConfig) -> pd.DataFrame:
    """Load one analysis-ready CSV and enforce the shared country schema."""
    df = pd.read_csv(config.path, encoding="utf-8-sig", low_memory=False)
    if "Country" not in df.columns:
        raise ValueError(f"{config.path.name} is missing Country")
    if "Sales" not in df.columns:
        raise ValueError(f"{config.path.name} is missing Sales")
    df["Country_Original"] = df["Country"]
    # Keep the cleaned/exported Sales field as the analysis measure.
    df["Sales"] = pd.to_numeric(df["Sales"], errors="raise")

    df["Country_Normalized"] = df["Country_Original"].astype("string").str.strip()
    df["Country_Comparable"] = df["Country_Normalized"].replace(COUNTRY_MAPPING)
    df["IsSpecialLabel"] = df["Country_Normalized"].isin(tuple(SPECIAL_LABELS))
    df["IsComparableCountry"] = ~df["IsSpecialLabel"]
    return df


def read_boolean_flag(df: pd.DataFrame, column: str) -> pd.Series:
    """Read a complete Boolean flag, including text exported by older tools."""
    if column not in df.columns:
        raise ValueError(f"Missing required flag: {column}")
    values = df[column]
    if not pd.api.types.is_bool_dtype(values):
        labels = values.astype("string").str.strip().str.casefold()
        values = labels.map({"true": True, "false": False})
    if values.isna().any():
        raise ValueError(f"{column} must contain only True or False")
    return values.astype(bool)


def summarize_country_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate line sales before return adjustment."""
    summary = (
        df.groupby(
            ["Country_Normalized", "Country_Comparable", "IsSpecialLabel"],
            dropna=False,
            as_index=False,
        )
        .agg(TotalSales=("Sales", "sum"))
        .rename(columns={"Country_Normalized": "Country"})
        .sort_values(["TotalSales", "Country"], ascending=[False, True])
        .reset_index(drop=True)
    )
    total_sales = summary["TotalSales"].sum()
    summary["Rank"] = np.arange(1, len(summary) + 1)
    summary["SalesShareAll"] = summary["TotalSales"] / total_sales
    summary["CumulativeSalesShareAll"] = summary["SalesShareAll"].cumsum()
    return summary


def comparable_country_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate only confirmed country labels for cross-dataset comparison."""
    comparable = df.loc[df["IsComparableCountry"]].copy()
    summary = (
        comparable.groupby("Country_Comparable", as_index=False)
        .agg(ComparableSales=("Sales", "sum"))
        .rename(columns={"Country_Comparable": "Country"})
        .sort_values(["ComparableSales", "Country"], ascending=[False, True])
        .reset_index(drop=True)
    )
    total = summary["ComparableSales"].sum()
    summary["ComparableSalesShare"] = summary["ComparableSales"] / total
    return summary


def high_quantity_or_price_sensitivity(
    df: pd.DataFrame, dataset_label: str
) -> pd.DataFrame:
    """Compare country-sales concentration before and after the outlier flag."""
    flagged = read_boolean_flag(df, "HighQuantityOrPrice")
    rows = []
    for label, view in [
        ("All cleaned sales lines", df),
        ("Excluding flagged sales lines", df.loc[~flagged]),
    ]:
        if view.empty:
            raise ValueError(f"{dataset_label}: no lines remain for {label}")
        summary = summarize_country_sales(view)
        rows.append(
            {
                "Dataset": dataset_label,
                "Scenario": label,
                "Rows": int(len(view)),
                "TotalSales": float(view["Sales"].sum()),
                "HighQuantityOrPriceRows": (
                    int(flagged.to_numpy().sum())
                    if label.startswith("All")
                    else 0
                ),
                "HighQuantityOrPriceSales": (
                    float(df.loc[flagged, "Sales"].sum())
                    if label.startswith("All")
                    else 0.0
                ),
                "HighQuantityOrPriceShareOfAllSales": (
                    float(df.loc[flagged, "Sales"].sum() / df["Sales"].sum())
                    if label.startswith("All")
                    else 0.0
                ),
                "TopLabel": str(summary.iloc[0]["Country"]),
                "TopLabelSalesShare": float(summary.iloc[0]["SalesShareAll"]),
                "Top5SalesShare": float(
                    summary.head(5)["SalesShareAll"].to_numpy().sum()
                ),
                "LabelsFor80Percent": int(
                    np.argmax(summary["CumulativeSalesShareAll"].to_numpy() >= 0.8)
                    + 1
                ),
            }
        )
    return pd.DataFrame(rows)


def validate_dataset(df: pd.DataFrame, config: DatasetConfig) -> dict[str, Any]:
    """Run internal checks for one dataset."""
    grouped_total = float(
        df.groupby("Country_Normalized", dropna=False)
        .agg(Sales=("Sales", "sum"))["Sales"]
        .to_numpy()
        .sum()
    )
    pivot = df.pivot_table(
        index="Country_Normalized", values="Sales", aggfunc="sum", dropna=False
    )
    groupby = cast(
        pd.Series,
        df.groupby("Country_Normalized", dropna=False)["Sales"].sum(),
    ).sort_index()
    shares = summarize_country_sales(df)["SalesShareAll"]
    parsed_dates = pd.to_datetime(df[config.date_column], errors="coerce")
    sales_array = df["Sales"].to_numpy(dtype=float)
    result: dict[str, Any] = {
        "dataset": config.label,
        "rows": int(len(df)),
        "valid_sales_numeric": bool(pd.api.types.is_numeric_dtype(df["Sales"])),
        "missing_country_count": int(
            df["Country_Original"].isna().to_numpy().sum()
        ),
        "blank_country_count": int(
            (df["Country_Normalized"].fillna("") == "").to_numpy().sum()
        ),
        "negative_sales_count": int(
            (df["Sales"] < 0).to_numpy().sum()
        ),
        "non_finite_sales_count": int((~np.isfinite(sales_array)).sum()),
        "invalid_date_count": int(parsed_dates.isna().to_numpy().sum()),
        "row_level_sales_total": float(df["Sales"].to_numpy().sum()),
        "grouped_sales_total": grouped_total,
        "grouped_total_matches_row_total": bool(
            np.isclose(df["Sales"].sum(), grouped_total, rtol=0, atol=MONEY_ATOL)
        ),
        "sales_share_sum": float(shares.to_numpy().sum()),
        "sales_share_sum_is_one": bool(
            np.isclose(shares.sum(), 1.0, rtol=0, atol=SHARE_ATOL)
        ),
        "groupby_matches_pivot_table": bool(
            np.allclose(
                groupby.to_numpy(),
                pivot["Sales"].sort_index().to_numpy(),
                rtol=0,
                atol=MONEY_ATOL,
            )
        ),
        "special_label_count": int(
            df.loc[df["IsSpecialLabel"], "Country_Normalized"].nunique()
        ),
        "comparable_country_count": int(
            df.loc[df["IsComparableCountry"], "Country_Comparable"].nunique()
        ),
    }
    result["all_internal_checks_pass"] = bool(
        result["valid_sales_numeric"]
        and result["missing_country_count"] == 0
        and result["blank_country_count"] == 0
        and result["negative_sales_count"] == 0
        and result["non_finite_sales_count"] == 0
        and result["invalid_date_count"] == 0
        and result["grouped_total_matches_row_total"]
        and result["sales_share_sum_is_one"]
        and result["groupby_matches_pivot_table"]
    )
    return result


def validate_artifact_flags(payload: dict[str, Any], required_fields: list[str]) -> bool:
    """Return True only when every required cleaning-artifact flag is PASS."""
    return all(payload.get(field) == "PASS" for field in required_fields)


def source_reconciliation(df: pd.DataFrame, config: DatasetConfig) -> dict[str, Any]:
    """Reconcile analysis inputs with the cleaning and verification records."""
    if config.key == "dataset_a":
        manifest_path = SOURCE_DIR / "08ecomm_cleaning_summary.json"
        verification_path = SOURCE_DIR / "08ecomm_verification.json"
        audit_path = SOURCE_DIR / "08ecomm_cleaning_audit.csv"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        verification = json.loads(
            verification_path.read_text(encoding="utf-8-sig")
        )
        verified_sales_total = float(
            verification["exact_decimal_totals"]["08ecomm_cleaned.csv"]
        )
        cleaned_sales_total = float(df["Sales"].sum())
        audit = pd.read_csv(audit_path, encoding="utf-8-sig")
        cleaned_path = config.path
        source_bytes = cleaned_path.read_bytes()
        source_hash = hashlib.sha256(source_bytes).hexdigest()
        independent = pd.read_csv(cleaned_path, encoding="utf-8-sig", low_memory=False)
        independent["Sales"] = pd.to_numeric(independent["Sales"], errors="raise")
        independent["Country_Normalized"] = (
            independent["Country"].astype("string").str.strip()
        )
        analysis_country = (
            df.groupby("Country_Normalized", dropna=False)
            .agg(analysis=("Sales", "sum"))
            .sort_index()
        )
        independent_country = (
            independent.groupby("Country_Normalized", dropna=False)
            .agg(independent=("Sales", "sum"))
            .sort_index()
        )
        country_join = (
            analysis_country.join(independent_country, how="outer").fillna(0)
        )
        country_diff = (country_join["analysis"] - country_join["independent"]).abs()
        return {
            "source": manifest_path.name,
            "verification_source": verification_path.name,
            "manifest_service_or_adjustment_rows": int(
                manifest["sales_service_or_adjustment_rows"]
            ),
            "source_reconciliation_available": True,
            "manifest_sales_rows": int(manifest["sales_rows"]),
            "manifest_sales_countries": int(
                manifest["sales_countries_including_unspecified"]
            ),
            "manifest_input_rows": int(manifest["input_rows"]),
            "manifest_duplicates_removed": int(manifest["exact_duplicates_removed"]),
            "manifest_excluded_rows": int(manifest["excluded_rows"]),
            "manifest_return_rows": int(manifest["return_rows"]),
            "audit_sales_rows": int(
                audit.loc[audit["Category"].eq("Valid positive sales"), "Rows"].iloc[0]
            ),
            "audit_return_rows": int(
                audit.loc[
                    audit["Category"].eq("Valid returns/cancellations"), "Rows"
                ].iloc[0]
            ),
            "cleaned_rows": int(len(df)),
            "cleaned_country_labels": len(df["Country_Normalized"].unique()),
            "verified_sales_total": verified_sales_total,
            "cleaned_sales_total": cleaned_sales_total,
            "rows_match": int(manifest["sales_rows"]) == len(df),
            "sales_match": bool(
                np.isclose(
                    verified_sales_total,
                    cleaned_sales_total,
                    rtol=0,
                    atol=MONEY_ATOL,
                )
            ),
            "country_labels_match": int(
                manifest["sales_countries_including_unspecified"]
            )
            == len(df["Country_Normalized"].unique()),
            "country_level_rows_match": len(country_join)
            == len(df["Country_Normalized"].unique()),
            "country_level_max_abs_difference": float(
                country_diff.to_numpy().max()
            ),
            "country_level_sales_match": bool(
                np.allclose(
                    country_join["analysis"],
                    country_join["independent"],
                    rtol=0,
                    atol=MONEY_ATOL,
                )
            ),
            "cleaned_input_sha256": source_hash,
            "artifact_checks_pass": bool(
                int(
                    audit.loc[
                        audit["Category"].eq("Valid positive sales"), "Rows"
                    ].iloc[0]
                )
                == int(manifest["sales_rows"])
                and int(
                    audit.loc[
                        audit["Category"].eq("Valid returns/cancellations"), "Rows"
                    ].iloc[0]
                )
                == int(manifest["return_rows"])
                and
                validate_artifact_flags(
                    manifest,
                    ["row_partition_check", "input_unchanged_sha256_check"],
                )
                and validate_artifact_flags(
                    verification,
                    [
                        "independent_csv_partition_check",
                        "all_exported_sales_values_decimal_check",
                        "all_exported_dates_parse_check",
                        "source_sample_value_check",
                    ],
                )
            ),
            "artifact_flag_details": {
                "row_partition_check": manifest["row_partition_check"],
                "input_unchanged_sha256_check": manifest[
                    "input_unchanged_sha256_check"
                ],
                "independent_csv_partition_check": verification[
                    "independent_csv_partition_check"
                ],
                "all_exported_sales_values_decimal_check": verification[
                    "all_exported_sales_values_decimal_check"
                ],
                "all_exported_dates_parse_check": verification[
                    "all_exported_dates_parse_check"
                ],
                "source_sample_value_check": verification[
                    "source_sample_value_check"
                ],
            },
        }
    manifest_path = SOURCE_DIR / "global_superstore_cleaning_summary.json"
    verification_path = SOURCE_DIR / "global_superstore_verification.json"
    audit_path = SOURCE_DIR / "global_superstore_cleaning_audit.csv"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    verification = json.loads(verification_path.read_text(encoding="utf-8-sig"))
    verified_sales_total = float(verification["exact_decimal_export_totals"]["Sales"])
    cleaned_sales_total = float(df["Sales"].sum())
    audit = pd.read_csv(audit_path, encoding="utf-8-sig")
    independent = pd.read_csv(config.path, encoding="utf-8-sig", low_memory=False)
    independent["Country_Normalized"] = (
        independent["Country"].astype("string").str.strip()
    )
    independent["Sales"] = pd.to_numeric(independent["Sales"], errors="raise")
    analysis_country = (
        df.groupby("Country_Normalized", dropna=False)
        .agg(analysis=("Sales", "sum"))
        .sort_index()
    )
    source_country = (
        independent.groupby("Country_Normalized", dropna=False)
        .agg(source=("Sales", "sum"))
        .sort_index()
    )
    country_join = (
        analysis_country.join(source_country, how="outer").fillna(0)
    )
    return {
        "source": manifest_path.name,
        "verification_source": verification_path.name,
        "raw_workbook": manifest["source_file"],
        "source_reconciliation_available": True,
        "manifest_orders_input_rows": int(manifest["input_rows_by_sheet"]["Orders"]),
        "manifest_orders_output_rows": int(manifest["orders_output_rows"]),
        "manifest_countries": int(manifest["countries"]),
        "audit_orders_output_rows": int(
            audit.loc[audit["Sheet"].eq("Orders"), "OutputRows"].iloc[0]
        ),
        "verification_all_original_order_fields": verification[
            "all_original_order_fields_verified"
        ],
        "verification_all_original_measure_totals": verification[
            "all_original_measure_totals_preserved"
        ],
        "cleaned_rows": int(len(df)),
        "verified_sales_total": verified_sales_total,
        "cleaned_sales_total": cleaned_sales_total,
        "rows_match": int(manifest["orders_output_rows"]) == len(df),
        "sales_match": bool(
            np.isclose(
                verified_sales_total,
                cleaned_sales_total,
                rtol=0,
                atol=MONEY_ATOL,
            )
        ),
        "country_labels_match": int(manifest["countries"])
        == len(df["Country_Normalized"].unique()),
        "country_level_rows_match": len(country_join)
        == len(df["Country_Normalized"].unique()),
        "country_level_max_abs_difference": float(
            (country_join["analysis"] - country_join["source"])
            .abs()
            .to_numpy()
            .max()
        ),
        "country_level_sales_match": bool(
            np.allclose(
                country_join["analysis"],
                country_join["source"],
                rtol=0,
                atol=MONEY_ATOL,
            )
        ),
        "artifact_checks_pass": bool(
            int(
                audit.loc[audit["Sheet"].eq("Orders"), "OutputRows"].iloc[0]
            )
            == int(manifest["orders_output_rows"])
            and
            validate_artifact_flags(
                manifest,
                [
                    "row_coverage_and_no_join_expansion",
                    "original_sales_quantity_profit_shipping_preserved",
                ],
            )
            and validate_artifact_flags(
                verification,
                [
                    "all_original_order_fields_verified",
                    "all_original_measure_totals_preserved",
                    "all_analysis_flags_independently_verified",
                ],
            )
        ),
        "artifact_flag_details": {
            "row_coverage_and_no_join_expansion": manifest[
                "row_coverage_and_no_join_expansion"
            ],
            "original_sales_quantity_profit_shipping_preserved": manifest[
                "original_sales_quantity_profit_shipping_preserved"
            ],
            "all_original_order_fields_verified": verification[
                "all_original_order_fields_verified"
            ],
            "all_original_measure_totals_preserved": verification[
                "all_original_measure_totals_preserved"
            ],
        },
    }


def save_tables(
    frames: dict[str, pd.DataFrame], overview: pd.DataFrame, comparison: pd.DataFrame
) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    overview.to_csv(
        TABLE_DIR / "dataset_overview.csv", index=False, encoding="utf-8-sig"
    )
    for key, summary in frames.items():
        summary.to_csv(
            TABLE_DIR / f"{key}_country_market_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
        summary.head(15).to_csv(
            TABLE_DIR / f"{key}_top15.csv", index=False, encoding="utf-8-sig"
        )
    comparison.to_csv(
        TABLE_DIR / "comparable_country_share_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )


def annotate_bars(ax: Axes, bars: Any, currency_symbol: str) -> None:
    """Label horizontal bars in the currency notation of the panel."""
    for bar in bars:
        value = bar.get_width()
        label = f"{currency_symbol}{value:,.0f}"
        ax.text(
            value,
            bar.get_y() + bar.get_height() / 2,
            " " + label,
            va="center",
            fontsize=12,
        )


def plot_top15(summaries: dict[str, pd.DataFrame]) -> None:
    """Plot the top fifteen labels for each dataset with independent scales."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.5), constrained_layout=True)
    for ax, config, color in zip(axes, DATASETS, [COLORS["a"], COLORS["b"]]):
        view = summaries[config.key].head(15).sort_values("TotalSales")
        bars = ax.barh(view["Country"], view["TotalSales"], color=color, alpha=0.88)
        annotate_bars(ax, bars, config.currency_symbol)
        ax.set_title(config.label)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value / 1_000_000:g}")
        )
        ax.set_xlabel(f"Sales (millions of {config.currency_symbol})")
        ax.set_ylabel("")
        ax.set_xlim(0, view["TotalSales"].max() * 1.22)
    fig.suptitle(
        "Top 15 Geographic Labels by Total Sales",
        fontsize=17,
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "fig1_top15_sales.png", bbox_inches="tight")
    plt.close(fig)


def plot_pareto(summaries: dict[str, pd.DataFrame]) -> None:
    """Plot the full ranked cumulative sales-share curves only.

    The earlier Top-20-plus-Others bars repeated information already shown in
    Figure 1 and reduced the space available for readable country labels.  The
    cumulative curves use every original rank, so the 80% threshold remains
    statistically exact rather than being recalculated on display groups.
    """
    fig, axes = plt.subplots(
        len(summaries),
        1,
        figsize=(13, 9),
        constrained_layout=True,
        sharex=False,
    )
    axes = np.atleast_1d(axes)
    for row, ((key, summary), color) in enumerate(
        zip(summaries.items(), [COLORS["a"], COLORS["b"]])
    ):
        curve_ax = axes[row]
        full_rank = np.arange(1, len(summary) + 1)
        curve_ax.plot(
            full_rank,
            summary["CumulativeSalesShareAll"] * 100,
            color=COLORS["accent"],
            linewidth=2.8,
        )
        curve_ax.axhline(80, color=COLORS["neutral"], linestyle=":", linewidth=1.4)
        # argmax returns the first full-data rank whose cumulative share reaches 80%.
        full_idx80 = (
            int(np.argmax(summary["CumulativeSalesShareAll"].to_numpy() >= 0.8)) + 1
        )
        threshold_share = (
            summary["CumulativeSalesShareAll"].iloc[full_idx80 - 1] * 100
        )
        threshold_point = (full_idx80, threshold_share)
        curve_ax.scatter(*threshold_point, color=COLORS["accent"], zorder=4)
        curve_ax.annotate(
            f"At least 80%: {full_idx80} "
            f"{'label' if full_idx80 == 1 else 'labels'}",
            xy=threshold_point,
            xytext=(30, -28),
            textcoords="offset points",
            va="top",
            arrowprops={"arrowstyle": "-", "color": COLORS["neutral"]},
            fontsize=19,
            fontweight="bold",
        )
        curve_ax.set_xlabel("Geographic label rank")
        curve_ax.set_ylabel("Cumulative sales share (%)")
        curve_ax.set_ylim(0, 105)
        curve_ax.set_xlim(1, len(summary))
        curve_ax.set_title(
            "Dataset A (08ecomm)" if key == "dataset_a" else "Dataset B (Global Superstore)"
        )
        tick_count = min(8, len(summary))
        rank_ticks = np.unique(
            np.linspace(1, len(summary), num=tick_count, dtype=int)
        )
        curve_ax.set_xticks(rank_ticks)
    fig.suptitle(
        "Cumulative Sales Share by Geographic Label",
        fontsize=17,
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "fig2_pareto_sales.png", bbox_inches="tight")
    plt.close(fig)


def plot_comparison(comparable: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Plot the leading union comparison with hollow markers for missing labels."""
    a, b = comparable.values()
    comparison = a.merge(b, on="Country", how="outer", suffixes=("_A", "_B"))
    comparison["UnionSelectionScore"] = (
        comparison[["ComparableSalesShare_A", "ComparableSalesShare_B"]]
        .fillna(0)
        .sum(axis=1)
    )
    view = (
        comparison.sort_values("UnionSelectionScore", ascending=False)
        .head(12)
        .sort_values("UnionSelectionScore")
    )
    fig, ax = plt.subplots(figsize=(12, 8.5), constrained_layout=True)
    y = np.arange(len(view))
    a_present = view["ComparableSalesShare_A"].notna().to_numpy()
    b_present = view["ComparableSalesShare_B"].notna().to_numpy()
    a_values = view["ComparableSalesShare_A"].fillna(0).to_numpy() * 100
    b_values = view["ComparableSalesShare_B"].fillna(0).to_numpy() * 100
    for idx in range(len(view)):
        if a_present[idx] and b_present[idx]:
            ax.hlines(
                y[idx], a_values[idx], b_values[idx], color="#9ca3af", linewidth=2
            )
    ax.scatter(
        a_values[a_present], y[a_present], color=COLORS["a"], s=65, label="Dataset A"
    )
    ax.scatter(
        b_values[b_present], y[b_present], color=COLORS["b"], s=65, label="Dataset B"
    )
    if (~a_present).any():
        ax.scatter(
            np.zeros((~a_present).sum()),
            y[~a_present],
            facecolors="none",
            edgecolors=COLORS["a"],
            s=65,
            linewidths=1.5,
            label="Dataset A: not observed",
        )
    if (~b_present).any():
        ax.scatter(
            np.zeros((~b_present).sum()),
            y[~b_present],
            facecolors="none",
            edgecolors=COLORS["b"],
            s=65,
            linewidths=1.5,
            label="Dataset B: not observed",
        )
    ax.set_yticks(y, view["Country"])
    ax.set_xlabel("Share of sales across all eligible labels (%)")
    ax.set_title("Sales Shares Across Selected Geographic Labels")
    ax.legend(loc="lower right")
    ax.set_xlim(left=-2)
    fig.savefig(FIG_DIR / "fig3_comparable_sales_share.png", bbox_inches="tight")
    plt.close(fig)
    return comparison.sort_values("UnionSelectionScore", ascending=False).reset_index(
        drop=True
    )


def plot_matched_country_comparison(
    comparable: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Compare the 31-country intersection with a matched denominator."""
    a, b = comparable.values()
    common = sorted(set(a["Country"]).intersection(b["Country"]))
    a_matched = a.loc[a["Country"].isin(common)].copy()
    b_matched = b.loc[b["Country"].isin(common)].copy()
    a_matched["MatchedSalesShare"] = (
        a_matched["ComparableSales"] / a_matched["ComparableSales"].sum()
    )
    b_matched["MatchedSalesShare"] = (
        b_matched["ComparableSales"] / b_matched["ComparableSales"].sum()
    )
    matched = a_matched[["Country", "MatchedSalesShare"]].merge(
        b_matched[["Country", "MatchedSalesShare"]],
        on="Country",
        suffixes=("_A", "_B"),
    )
    matched["MatchedSelectionScore"] = (
        matched["MatchedSalesShare_A"] + matched["MatchedSalesShare_B"]
    )
    view = matched.sort_values("MatchedSelectionScore", ascending=False).reset_index(
        drop=True
    )
    plot_view = view.sort_values("MatchedSelectionScore").copy()
    fig, (ax, detail_ax) = plt.subplots(
        1, 2,
        figsize=(13, 12),
        width_ratios=(2.1, 1),
        sharey=True,
        constrained_layout=True,
    )
    y = np.arange(len(plot_view))
    share_a = plot_view["MatchedSalesShare_A"].to_numpy() * 100
    share_b = plot_view["MatchedSalesShare_B"].to_numpy() * 100
    detail_limit = 2.0
    # Draw complete pairs in the zoom and align them with the full plot.
    in_detail = (share_a <= detail_limit) & (share_b <= detail_limit)
    for panel, rows in ((ax, slice(None)), (detail_ax, in_detail)):
        panel.hlines(
            y[rows], share_a[rows], share_b[rows],
            color="#9ca3af", linewidth=1.6,
        )
        panel.scatter(
            share_a[rows], y[rows], color=COLORS["a"], s=36, label="Dataset A",
            clip_on=False,
        )
        panel.scatter(
            share_b[rows], y[rows], color=COLORS["b"], s=30, marker="D",
            label="Dataset B", clip_on=False,
        )

    ax.set_yticks(y, plot_view["Country"])
    ax.set_xlabel("Sales share within shared labels (%)")
    ax.set_title("All shared labels")
    ax.legend(loc="lower right")
    ax.set_xlim(left=-0.5)
    detail_ax.set_xlim(0, detail_limit)
    detail_ax.set_xticks([0, 0.5, 1, 1.5, 2])
    detail_ax.set_title("Detail: both shares at most 2%")
    detail_ax.set_xlabel("Sales share (%)")
    detail_ax.tick_params(axis="y", left=False)
    fig.suptitle(
        f"Sales Shares within the {len(common)} Shared Geographic Labels",
        fontsize=17,
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "fig4_matched_country_shares.png", bbox_inches="tight")
    plt.close(fig)
    matched_stats = {
        "matched_country_count": int(len(matched)),
        "dataset_a_only_country_count": int(len(set(a["Country"]) - set(b["Country"]))),
        "dataset_b_only_country_count": int(len(set(b["Country"]) - set(a["Country"]))),
        "dataset_b_only_sales_share_all": float(
            b.loc[
                ~b["Country"].isin(tuple(a["Country"])), "ComparableSalesShare"
            ].to_numpy().sum()
        ),
        "dataset_a_only_sales_share_all": float(
            a.loc[
                ~a["Country"].isin(tuple(b["Country"])), "ComparableSalesShare"
            ].to_numpy().sum()
        ),
        "dataset_a_matched_denominator": float(a_matched["ComparableSales"].sum()),
        "dataset_b_matched_denominator": float(b_matched["ComparableSales"].sum()),
    }
    return view, matched_stats


def build_overview(
    frames: dict[str, pd.DataFrame], summaries: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    records = []
    for config in DATASETS:
        df = frames[config.key]
        summary = summaries[config.key]
        date_values = pd.to_datetime(df[config.date_column], errors="coerce")
        top = summary.iloc[0]
        records.append(
            {
                "Dataset": config.label,
                "Cleaned sales rows": len(df),
                "Currency symbol": config.currency_symbol,
                "Country/market labels": summary["Country"].nunique(),
                "Total sales": summary["TotalSales"].sum(),
                "Date start": date_values.min().date().isoformat(),
                "Date end": date_values.max().date().isoformat(),
                "Top label": top["Country"],
                "Top-label share": top["SalesShareAll"],
                "Special-label sales": df.loc[df["IsSpecialLabel"], "Sales"].sum(),
            }
        )
    return pd.DataFrame(records)


def save_failure_diagnostics(
    stage: str,
    error: Exception | str,
    validations: list[dict[str, Any]],
    reconciliations: list[dict[str, Any]],
) -> None:
    """Persist validation failure details before stopping the analysis."""
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "FAIL",
        "stage": stage,
        "error": str(error),
        "internal_validation": validations,
        "cleaning_artifact_reconciliation": reconciliations,
    }
    (VALIDATION_DIR / "validation_failure_diagnostics.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )


def main() -> None:
    configure_plot_style()
    for directory in (FIG_DIR, TABLE_DIR, VALIDATION_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    frames: dict[str, pd.DataFrame] = {}
    summaries: dict[str, pd.DataFrame] = {}
    validations: list[dict[str, Any]] = []
    reconciliations: list[dict[str, Any]] = []
    comparable: dict[str, pd.DataFrame] = {}

    try:
        for config in DATASETS:
            cleaned = load_dataset(config)
            reconciliation = source_reconciliation(cleaned, config)
            reconciliations.append(reconciliation)
            validations.append(validate_dataset(cleaned, config))
            frames[config.key] = cleaned
    except Exception as exc:
        save_failure_diagnostics(
            "dataset_processing", exc, validations, reconciliations
        )
        raise

    if not all(item["all_internal_checks_pass"] for item in validations):
        save_failure_diagnostics(
            "internal_validation", "Internal validation failed", validations, reconciliations
        )
        raise RuntimeError("Internal validation failed. Analysis outputs were not generated.")
    if not all(
        item["rows_match"]
        and item["sales_match"]
        and item.get("country_labels_match", True)
        and item.get("country_level_sales_match", True)
        and item.get("artifact_checks_pass", True)
        for item in reconciliations
    ):
        save_failure_diagnostics(
            "cleaning_artifact_reconciliation",
            "Cleaning-artifact reconciliation failed",
            validations,
            reconciliations,
        )
        raise RuntimeError(
            "Cleaning-artifact reconciliation failed. Analysis outputs were not generated."
        )

    # Build summaries only after all validation and artifact checks pass.
    # This fail-fast order prevents partially validated data from producing
    # report tables or figures.
    for config in DATASETS:
        df = frames[config.key]
        summaries[config.key] = summarize_country_sales(df)
        comparable[config.key] = comparable_country_summary(df)

    overview = build_overview(frames, summaries)
    try:
        high_quantity_or_price = pd.concat(
            [
                high_quantity_or_price_sensitivity(frames[config.key], config.label)
                for config in DATASETS
            ],
            ignore_index=True,
        )
    except ValueError as exc:
        save_failure_diagnostics(
            "high_quantity_or_price_sensitivity", exc, validations, reconciliations
        )
        raise
    comparison = plot_comparison(comparable)
    matched_comparison, comparison_stats = plot_matched_country_comparison(comparable)
    save_tables(summaries, overview, comparison)
    high_quantity_or_price.to_csv(
        TABLE_DIR / "high_quantity_or_price_sensitivity.csv",
        index=False,
        encoding="utf-8-sig",
    )
    matched_comparison.to_csv(
        TABLE_DIR / "matched_country_share_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame([comparison_stats]).to_csv(
        TABLE_DIR / "comparison_set_summary.csv", index=False, encoding="utf-8-sig"
    )
    plot_top15(summaries)
    plot_pareto(summaries)

    validation_payload = {
        "internal_validation": validations,
        "source_reconciliation": reconciliations,
        "all_internal_checks_pass": all(
            item["all_internal_checks_pass"] for item in validations
        ),
        "all_source_reconciliations_match": all(
            item["rows_match"]
            and item["sales_match"]
            and item.get("country_labels_match", True)
            and item.get("country_level_sales_match", True)
            and item.get("artifact_checks_pass", True)
            for item in reconciliations
        ),
    }
    (VALIDATION_DIR / "validation_results.json").write_text(
        json.dumps(validation_payload, indent=2), encoding="utf-8"
    )
    pd.DataFrame(validations).to_csv(
        VALIDATION_DIR / "internal_validation.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(reconciliations).to_csv(
        VALIDATION_DIR / "source_reconciliation.csv", index=False, encoding="utf-8-sig"
    )

    report_payload = {
        "analysis_scope": "All retained sales lines before return adjustment",
        "overview": overview.to_dict(orient="records"),
        "validation": validation_payload,
        "top15": {
            key: value.head(15).to_dict(orient="records")
            for key, value in summaries.items()
        },
        "comparison_top12": comparison.head(12).to_dict(orient="records"),
        "matched_country_comparison": matched_comparison.to_dict(orient="records"),
        "comparison_set_summary": comparison_stats,
        "high_quantity_or_price_sensitivity": high_quantity_or_price.to_dict(
            orient="records"
        ),
    }
    (OUTPUT_DIR / "analysis_results.json").write_text(
        json.dumps(report_payload, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(report_payload, indent=2, default=str))


if __name__ == "__main__":
    main()
