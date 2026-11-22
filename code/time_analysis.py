"""
time_analysis.py -- Task (5): sales per day, per week and per month.

Part of the DS 2043 E-Commerce group project.  This module is owned by the
time-analysis member; the other three modules in this folder
(customer_analysis.py, country_sales_analysis.py, product_analysis.py) are
owned by the other group members and are not touched here.

Inputs   data/cleaned/08ecomm_cleaned.csv     UK online giftware wholesaler
         data/cleaned/Global_Superstore_cleaned.csv       Global Superstore (second dataset)
Outputs  outputs/time/figures/A_*.png / B_*.png     figures
         outputs/time/A_*.csv / B_*.csv     aggregation tables
         outputs/time/summary.csv           one-row-per-dataset key figures

Run      python3 code/time_analysis.py          # both datasets
         python3 code/time_analysis.py A        # primary dataset only
         python3 code/time_analysis.py B        # second dataset only

Why the two datasets need different treatment
    A covers 2010-12-01 .. 2011-12-09: 13 months, 374 calendar days but only
      305 trading days.  The shop trades Monday-Friday and Sunday, never
      Saturday, and closes for Christmas and the bank holidays.  Partial weeks
      and the truncated final month must be marked, otherwise "fewer open days"
      reads as "sold less".
    B covers four full calendar years and grows steadily.  A monthly chart of B
      is dominated by that growth, so panel (d) indexes every month to its own
      year's mean to expose the season underneath.
"""

import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

# --------------------------------------------------------------------------
# paths -- every path is derived from this file, so the script runs from any
# working directory (python3 code/time_analysis.py, or cd code && python3 ...)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED = PROJECT_ROOT / "data" / "cleaned"
OUT = PROJECT_ROOT / "outputs" / "time"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# shared style
# --------------------------------------------------------------------------
C_MAIN = "#2E5E8C"      # primary series
C_ALT = "#C8553D"       # highlight / mean line
C_MUTE = "#9DB2C4"      # incomplete periods

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": "#4A4A4A", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#D9D9D9", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})

DATASETS = {
    "A": {
        "file": "08ecomm_cleaned.csv",
        "title": "UK online giftware wholesaler (Dec 2010 - Dec 2011)",
        "currency": "£",
    },
    "B": {
        "file": "Global_Superstore_cleaned.csv",
        "title": "Global Superstore (2011 - 2014)",
        "currency": "$",
    },
}

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ==========================================================================
# formatting helpers
# ==========================================================================
def money_formatter(symbol):
    """Axis formatter: 1500000 -> £1.5M, 500000 -> £500k, 0 -> 0."""
    def _fmt(v, _):
        if v == 0:
            return "0"
        for scale, suffix in ((1e6, "M"), (1e3, "k")):
            if abs(v) >= scale:
                text = f"{v / scale:.1f}".rstrip("0").rstrip(".")
                return f"{symbol}{text}{suffix}"
        return f"{symbol}{v:.0f}"
    return mticker.FuncFormatter(_fmt)


def money_short(v, symbol):
    """Compact value for labels and annotations."""
    if abs(v) >= 1e6:
        return f"{symbol}{v / 1e6:.2f}M"
    if abs(v) >= 1e3:
        return f"{symbol}{v / 1e3:.0f}k"
    return f"{symbol}{v:.0f}"


def style_time_axis(ax, monthly):
    """Yearly ticks for multi-year data, every-other-month ticks otherwise.

    The short-series ticks are anchored on the first month present, not on
    January: dataset A starts in December 2010, and a January-anchored locator
    leaves that first bar without a label, which makes the chart look as if the
    series started in 2011.
    """
    if len(monthly) > 24:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
        ax.tick_params(axis="x", which="minor", length=2.5, color="#999999")
    else:
        months = pd.date_range(monthly["MonthStart"].min(),
                               monthly["MonthStart"].max(), freq="MS")
        ticks = months[::2]
        ax.set_xticks(ticks)
        ax.set_xticklabels([d.strftime("%b\n%Y") for d in ticks])
    ax.tick_params(axis="x", labelsize=8.5)


# ==========================================================================
# data loading and aggregation
# ==========================================================================
def load(path):
    """Read one cleaned file and keep only what task (5) needs."""
    df = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["InvoiceDate"])
    df["Date"] = df["InvoiceDate"].dt.normalize()          # drop the time of day
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce").fillna(0)
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    return df[["InvoiceDate", "Date", "InvoiceNo", "Sales"]]


def aggregate(df):
    """Build the daily, weekly and monthly tables from one clean table."""
    # --- daily ------------------------------------------------------------
    daily = (df.groupby("Date")
               .agg(revenue=("Sales", "sum"), orders=("InvoiceNo", "nunique"))
               .reset_index().sort_values("Date"))

    # 7-day centred mean over the calendar.  rolling().mean() skips NaN, so the
    # closed days are excluded instead of being averaged in as zeros.
    calendar = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
    on_calendar = daily.set_index("Date").reindex(calendar)
    daily["ma7"] = daily["Date"].map(
        on_calendar["revenue"].rolling(7, center=True, min_periods=3).mean())

    # --- weekly (Monday start) -------------------------------------------
    df = df.assign(WeekStart=df["InvoiceDate"].dt.to_period("W-SUN").dt.start_time)
    weekly = (df.groupby("WeekStart")
                .agg(revenue=("Sales", "sum"), orders=("InvoiceNo", "nunique"),
                     trading_days=("Date", "nunique"))
                .reset_index().sort_values("WeekStart"))
    full_week = weekly["trading_days"].max()
    weekly["incomplete"] = weekly["trading_days"] < full_week

    # --- monthly ----------------------------------------------------------
    df = df.assign(MonthStart=df["InvoiceDate"].dt.to_period("M").dt.start_time)
    monthly = (df.groupby("MonthStart")
                 .agg(revenue=("Sales", "sum"), orders=("InvoiceNo", "nunique"),
                      trading_days=("Date", "nunique"))
                 .reset_index().sort_values("MonthStart"))
    monthly["revenue_per_day"] = monthly["revenue"] / monthly["trading_days"]

    first, last = df["Date"].min(), df["Date"].max()
    monthly["incomplete"] = monthly["MonthStart"].apply(
        lambda m: m < first or (m + pd.offsets.MonthEnd(0)) > last)

    return daily, weekly, monthly


def seasonality(df):
    """Month-of-year index: each month as a % of its own year's average month."""
    d = df.assign(Year=df["Date"].dt.year, Month=df["Date"].dt.month)
    m = d.groupby(["Year", "Month"])["Sales"].sum().reset_index()
    m["year_mean"] = m.groupby("Year")["Sales"].transform("mean")
    m["index"] = m["Sales"] / m["year_mean"] * 100
    return m


# ==========================================================================
# panel builders -- each draws one chart into a given axis, so the same code
# serves both the single figure and the four-panel overview
# ==========================================================================
def panel_daily(ax, daily, sym, monthly):
    ax.plot(daily["Date"], daily["revenue"], color=C_MUTE, lw=0.7,
            alpha=0.9, label="Daily sales")
    ax.plot(daily["Date"], daily["ma7"], color=C_MAIN, lw=1.9,
            label="7-day centred mean")
    peak = daily.loc[daily["revenue"].idxmax()]
    ax.scatter([peak["Date"]], [peak["revenue"]], color=C_ALT, s=42, zorder=5)
    ax.annotate(f"peak {peak['Date']:%d %b %Y}\n{money_short(peak['revenue'], sym)}",
                xy=(peak["Date"], peak["revenue"]),
                xytext=(-100, -34), textcoords="offset points",
                fontsize=8.5, color=C_ALT,
                arrowprops=dict(arrowstyle="->", color=C_ALT, lw=0.9))
    ax.set_title("Sales per day", loc="left")
    ax.set_ylabel("Sales per day")
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    style_time_axis(ax, monthly)


def panel_weekly(ax, weekly, sym, monthly):
    colors = [C_MUTE if p else C_MAIN for p in weekly["incomplete"]]
    ax.bar(weekly["WeekStart"], weekly["revenue"], width=6.0, color=colors)
    ax.axhline(weekly["revenue"].mean(), color=C_ALT, lw=1, ls="--",
               label=f"mean {money_short(weekly['revenue'].mean(), sym)}")
    ax.set_title("Sales per week (Monday start; grey = week with fewer open days)",
                 loc="left")
    ax.set_ylabel("Sales per week")
    ax.legend(loc="upper left", fontsize=8.5)
    style_time_axis(ax, monthly)


def panel_monthly(ax, monthly, sym):
    colors = [C_MUTE if p else C_MAIN for p in monthly["incomplete"]]
    bars = ax.bar(monthly["MonthStart"], monthly["revenue"], width=20, color=colors)

    if len(monthly) <= 14:
        # Short series: a value on every bar stays readable.
        for b, v in zip(bars, monthly["revenue"]):
            ax.text(b.get_x() + b.get_width() / 2,
                    v + monthly["revenue"].max() * 0.02,
                    money_short(v, sym), ha="center", fontsize=7.5)
    else:
        # Four years of bars: labels collide, so show the 12-month trend.
        trend = monthly["revenue"].rolling(12, center=True, min_periods=6).mean()
        ax.plot(monthly["MonthStart"], trend, color=C_ALT, lw=2, label="12-month mean")
        ax.legend(loc="upper left", fontsize=8)

    grey_note = "; grey = incomplete month" if monthly["incomplete"].any() else ""
    ax.set_title(f"Sales per month ({len(monthly)} months{grey_note})", loc="left")
    ax.set_ylabel("Sales per month")
    ax.set_ylim(0, monthly["revenue"].max() * 1.18)
    style_time_axis(ax, monthly)


def panel_weekday(ax, df, sym):
    """Average sales per open day for each weekday."""
    weekday = (df.groupby(df["Date"].dt.day_name())
                 .agg(revenue=("Sales", "sum"), days=("Date", "nunique")))
    weekday["per_day"] = weekday["revenue"] / weekday["days"]
    weekday = weekday.reindex(WEEKDAYS).fillna(0)

    bars = ax.bar(range(7), weekday["per_day"], color=C_MAIN)
    bars[5].set_color(C_ALT)                       # Saturday: closed
    for b, v in zip(bars, weekday["per_day"]):
        ax.text(b.get_x() + b.get_width() / 2,
                v + weekday["per_day"].max() * 0.02,
                money_short(v, sym) if v > 0 else "closed",
                ha="center", fontsize=7.5)
    ax.set_xticks(range(7))
    ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_title("Average sales per open day, by weekday", loc="left")
    ax.set_ylabel("Sales per day")
    ax.set_ylim(0, weekday["per_day"].max() * 1.16)


def panel_seasonality(ax, df):
    """Month-of-year index, one line per year, plus the four-year average."""
    seas = seasonality(df)
    years = sorted(seas["Year"].unique())
    cmap = plt.get_cmap("Blues")
    for i, y in enumerate(years):
        sub = seas[seas["Year"] == y]
        ax.plot(sub["Month"], sub["index"], marker="o", ms=3.5, lw=1.4,
                color=cmap(0.35 + 0.6 * i / max(len(years) - 1, 1)), label=str(y))
    avg = seas.groupby("Month")["index"].mean()
    ax.plot(avg.index, avg.values, color=C_ALT, lw=2.2, ls="--", label="average")
    ax.axhline(100, color="#666666", lw=0.8, ls=":")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_title("Seasonality: each month vs its own year's mean (=100)", loc="left")
    ax.set_ylabel("Index")
    ax.legend(fontsize=8, ncol=5, loc="upper left")


# ==========================================================================
# figure assembly
# ==========================================================================
def save_single(tag, name, builder, figsize, *args, sym=None):
    """Draw one panel into its own figure and save it as outputs/time/<tag>_<name>.png."""
    fig, ax = plt.subplots(figsize=figsize)
    builder(ax, *args)
    if sym:                                   # seasonality uses an index axis
        ax.yaxis.set_major_formatter(money_formatter(sym))
    path = OUT / "figures" / f"{tag}_{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.relative_to(PROJECT_ROOT)}")


def make_figures(tag, df, daily, weekly, monthly, cfg):
    sym = cfg["currency"]
    has_season = len(monthly) > 24

    # Individual figures -- these are what goes into the report.
    save_single(tag, "daily_sales", panel_daily, (11.5, 4.2), daily, sym, monthly, sym=sym)
    save_single(tag, "weekly_sales", panel_weekly, (11.5, 4.0), weekly, sym, monthly, sym=sym)
    save_single(tag, "monthly_sales", panel_monthly, (10.5, 4.3), monthly, sym, sym=sym)
    if has_season:
        save_single(tag, "seasonality", panel_seasonality, (7.8, 4.0), df)
    else:
        save_single(tag, "weekday_profile", panel_weekday, (7.8, 3.8), df, sym, sym=sym)

    # Four-panel overview -- this is what goes into the slides.
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0),
                            gridspec_kw={"hspace": 0.45, "wspace": 0.17})
    ax_d, ax_w, ax_m, ax_s = axes.ravel()

    panel_daily(ax_d, daily, sym, monthly)
    panel_weekly(ax_w, weekly, sym, monthly)
    panel_monthly(ax_m, monthly, sym)
    if has_season:
        panel_seasonality(ax_s, df)
    else:
        panel_weekday(ax_s, df, sym)
    for ax in (ax_d, ax_w, ax_m):
        ax.yaxis.set_major_formatter(money_formatter(sym))
    if not has_season:
        ax_s.yaxis.set_major_formatter(money_formatter(sym))

    fig.suptitle(f"Sales through time -- {cfg['title']}",
                 fontsize=13.5, fontweight="bold", y=0.985)
    path = OUT / "figures" / f"{tag}_overview.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.relative_to(PROJECT_ROOT)}")


# ==========================================================================
# console summary
# ==========================================================================
def report(tag, df, daily, weekly, monthly, sym):
    print(f"\n{'=' * 70}\nDataset {tag}\n{'=' * 70}")
    print(f"rows {len(df):,}   total {sym}{df['Sales'].sum():,.2f}   "
          f"orders {df['InvoiceNo'].nunique():,}")
    print(f"period {daily['Date'].min():%Y-%m-%d} .. {daily['Date'].max():%Y-%m-%d}"
          f"   trading days {len(daily):,} of "
          f"{(daily['Date'].max() - daily['Date'].min()).days + 1:,} calendar days")
    print(f"daily  mean {sym}{daily['revenue'].mean():,.0f}   "
          f"median {sym}{daily['revenue'].median():,.0f}")
    print(f"weekly mean {sym}{weekly['revenue'].mean():,.0f}   "
          f"CV {weekly['revenue'].std() / weekly['revenue'].mean():.2f}")

    for label, table in (("daily", daily), ("weekly", weekly), ("monthly", monthly)):
        b = table.loc[table["revenue"].idxmax()]
        w = table.loc[table["revenue"].idxmin()]
        date_col = {"daily": "Date", "weekly": "WeekStart", "monthly": "MonthStart"}[label]
        print(f"{label:8s} best {b[date_col]:%Y-%m-%d} {sym}{b['revenue']:,.0f}   "
              f"worst {w[date_col]:%Y-%m-%d} {sym}{w['revenue']:,.0f}")

    if len(monthly) <= 14:
        print("\nmonthly table:")
        print(monthly.assign(
            MonthStart=lambda d: d["MonthStart"].dt.strftime("%Y-%m"),
            revenue=lambda d: d["revenue"].map("{:,.0f}".format),
            revenue_per_day=lambda d: d["revenue_per_day"].map("{:,.0f}".format),
        ).to_string(index=False))


# ==========================================================================
# main
# ==========================================================================
def main(tags):
    summary = []
    for tag in tags:
        cfg = DATASETS[tag]
        df = load(CLEANED / cfg["file"])
        daily, weekly, monthly = aggregate(df)
        report(tag, df, daily, weekly, monthly, cfg["currency"])
        make_figures(tag, df, daily, weekly, monthly, cfg)

        daily.to_csv(OUT / f"{tag}_daily.csv", index=False)
        weekly.to_csv(OUT / f"{tag}_weekly.csv", index=False)
        monthly.to_csv(OUT / f"{tag}_monthly.csv", index=False)

        summary.append({
            "dataset": tag,
            "rows": len(df),
            "total_sales": round(df["Sales"].sum(), 2),
            "orders": df["InvoiceNo"].nunique(),
            "first_day": daily["Date"].min().date(),
            "last_day": daily["Date"].max().date(),
            "trading_days": len(daily),
            "daily_mean": round(daily["revenue"].mean(), 2),
            "best_day": daily.loc[daily["revenue"].idxmax(), "Date"].date(),
            "best_day_sales": round(daily["revenue"].max(), 2),
            "best_month": monthly.loc[monthly["revenue"].idxmax(), "MonthStart"].strftime("%Y-%m"),
            "best_month_sales": round(monthly["revenue"].max(), 2),
        })

    pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)
    print(f"\nSummary written to {OUT.relative_to(PROJECT_ROOT)}/summary.csv")


if __name__ == "__main__":
    requested = [a.upper() for a in sys.argv[1:]] or ["A", "B"]
    unknown = [t for t in requested if t not in DATASETS]
    if unknown:
        sys.exit(f"unknown dataset {unknown}; choose from {list(DATASETS)}")
    main(requested)
