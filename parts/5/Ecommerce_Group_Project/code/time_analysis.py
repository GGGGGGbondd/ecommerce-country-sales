"""
time_analysis.py -- Task (5): sales per day, per week and per month.

Part of the DS 2043 E-Commerce group project.  This module is owned by the
time-analysis member; the other three modules in this folder
(customer_analysis.py, country_sales_analysis.py, product_analysis.py) are
owned by the other group members and are not touched here.

Inputs   data/cleaned/08ecomm_cleaned.csv     UK-based online giftware wholesaler
         data/cleaned/Global_Superstore_cleaned.csv       Global Superstore (second dataset)
Outputs  outputs/time/A_*.png / B_*.png     figures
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

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib.ticker as mticker
import pandas as pd

# --------------------------------------------------------------------------
# paths -- every path is derived from this file, so the script runs from any
# working directory (python3 code/time_analysis.py, or cd code && python3 ...)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED = PROJECT_ROOT.parents[2] / "data" / "cleaned"
OUT = PROJECT_ROOT / "outputs" / "time"
OUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# shared style
# --------------------------------------------------------------------------
C_MAIN = "#2E5E8C"      # primary series
C_ALT = "#C8553D"       # highlight / mean line
C_MUTE = "#9DB2C4"      # incomplete periods
C_LIGHT = "#2E5E8C"     # (unused placeholder)
C_CUT = "#6F8090"       # week cut by the data boundary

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
        "title": "UK-based online giftware wholesaler (Dec 2010 - Dec 2011)",
        "currency": "£",
        # The shop trades Monday-Friday and Sunday and closes on bank holidays,
        # so every lost open day is a real closure worth flagging.
        "week_style": "closure",
    },
    "B": {
        "file": "Global_Superstore_cleaned.csv",
        "title": "Global Superstore (2011 - 2014)",
        "currency": "$",
        # The busiest weeks have sales on all seven days, so
        # a missing Sunday is shown in a lighter shade rather than as a defect.
        "week_style": "weekday",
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


def style_time_axis(ax, monthly, fine=False):
    """Month-level ticks, with a finer rail underneath for reading days.

    fine=False is the default for the weekly and monthly charts: one label
    per month for the thirteen-month series, one per quarter for the
    four-year series, which is all a bar chart needs.

    fine=True is for the daily charts, where the reader has to place a point
    inside a month.  Every month is labelled, and minor ticks add a finer
    reference: one per week (Mondays) for dataset A, the middle of each month
    for dataset B, where 209 weekly ticks would turn the axis into a solid
    band.

    Labels carry the year in a second line when they are the first tick or a
    January, so the year boundary is visible without repeating it thirteen
    times.

    Ticks are placed on the first month present, never on January of the
    calendar year: dataset A starts in December 2010, and a January-anchored
    locator drops that first label and makes the series look as if it began
    in 2011.
    """
    months = pd.date_range(monthly["MonthStart"].min(),
                           monthly["MonthStart"].max() + pd.offsets.MonthEnd(0),
                           freq="MS")
    short = len(months) <= 14
    if short:
        ticks = months
    elif fine:
        # Two-month labels: every month is too dense to read at the width the
        # figure is printed, every quarter too coarse to place a day.
        ticks = months[months.month.isin([1, 3, 5, 7, 9, 11])]
    else:
        ticks = months[months.month.isin([1, 4, 7, 10])]

    show_year = lambda d: d == ticks[0] or d.month == 1 or d == ticks[-1]
    labels = [f"{d:%b}\n{d.year}" if show_year(d) else f"{d:%b}" for d in ticks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=7.5, linespacing=1.1,
                       rotation=0, horizontalalignment="center")

    if short:
        ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.MO)
                                   if fine else mdates.DayLocator(bymonthday=15))
    else:
        ax.xaxis.set_minor_locator(mdates.DayLocator(bymonthday=15)
                                   if fine else mdates.MonthLocator())
    ax.tick_params(axis="x", which="major", length=4.5, color="#4A4A4A")
    ax.tick_params(axis="x", which="minor", length=2.5, color="#9DB2C4")
    ax.tick_params(axis="x", labelsize=7.5)
    ax.margins(x=0.025)


# ==========================================================================
# data loading and aggregation
# ==========================================================================
def load(path, include_category=False):
    """Read one cleaned file and keep only what task (5) needs."""
    df = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["InvoiceDate"])
    df["Date"] = df["InvoiceDate"].dt.normalize()          # drop the time of day
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce").fillna(0)
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    columns = ["InvoiceDate", "Date", "InvoiceNo", "Sales"]
    if include_category:
        columns.append("Category")
    return df[columns]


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
    first, last = df["Date"].min(), df["Date"].max()
    df = df.assign(WeekStart=df["InvoiceDate"].dt.to_period("W-SUN").dt.start_time)
    weekly = (df.groupby("WeekStart")
                .agg(revenue=("Sales", "sum"), orders=("InvoiceNo", "nunique"),
                     trading_days=("Date", "nunique"))
                .reset_index().sort_values("WeekStart"))
    full_week = weekly["trading_days"].max()
    weekly["incomplete"] = weekly["trading_days"] < full_week
    # A boundary week is cut by the export itself (the Monday or the Sunday of
    # the week falls outside the data), which is different from a week that was
    # fully observed but lost a day to a closure.
    weekly["boundary"] = ((weekly["WeekStart"] < first) |
                          (weekly["WeekStart"] + pd.Timedelta(days=6) > last))

    # --- monthly ----------------------------------------------------------
    df = df.assign(MonthStart=df["InvoiceDate"].dt.to_period("M").dt.start_time)
    monthly = (df.groupby("MonthStart")
                 .agg(revenue=("Sales", "sum"), orders=("InvoiceNo", "nunique"),
                      trading_days=("Date", "nunique"))
                 .reset_index().sort_values("MonthStart"))
    monthly["revenue_per_day"] = monthly["revenue"] / monthly["trading_days"]

    monthly["incomplete"] = monthly["MonthStart"].apply(
        lambda m: m < first or (m + pd.offsets.MonthEnd(0)) > last)

    return daily, weekly, monthly


def seasonality(df, by_category=False):
    """Express monthly sales as a percentage of that year's mean monthly sales."""
    yearly_keys = ["Year", "Category"] if by_category else ["Year"]
    dates = df.assign(Year=df["Date"].dt.year, Month=df["Date"].dt.month)
    monthly = dates.groupby(yearly_keys + ["Month"], as_index=False)["Sales"].sum()
    monthly["year_mean"] = monthly.groupby(yearly_keys)["Sales"].transform("mean")
    monthly["index"] = monthly["Sales"] / monthly["year_mean"] * 100
    return monthly


def report_seasonality(df, weekly, monthly):
    """Reproduce Section 5.3's index table, STL measures and weekly comparison."""
    from statsmodels.tsa.seasonal import STL

    index = seasonality(df).groupby("Month")["index"].agg(["mean", "min", "max"])
    index.to_csv(OUT / "B_seasonality_index.csv")
    print("\nMonth-of-year index (100 = average month of the year)")
    print(index.round(1).T.to_string())

    # Measure the seasonal share of variation after removing the STL trend.
    series = monthly.set_index("MonthStart")["revenue"]
    stl = STL(series, period=12).fit()
    strength = max(0.0, 1 - stl.resid.var() / (stl.seasonal + stl.resid).var())
    seasonal_range = stl.seasonal.max() - stl.seasonal.min()
    print(f"STL seasonal strength: {strength:.3f}; peak-to-trough: {seasonal_range:,.0f}")

    categories = seasonality(df, by_category=True)
    by_month = categories.groupby(["Category", "Month"])["index"].mean().unstack()
    print("\nCategory indices, July and November–December")
    print(by_month[[7, 11, 12]].round(1).to_string())

    # Use weeks fully inside each calendar year for the comparison mean.
    weeks = weekly.set_index("WeekStart")["revenue"]
    monday = weeks.index
    sunday = monday + pd.Timedelta(days=6)
    print("\nBlack Friday week sales relative to the year's average full week")
    for year in sorted(series.index.year.unique()):
        thanksgiving = pd.Timestamp(year, 11, 1) + pd.offsets.WeekOfMonth(week=3, weekday=3)
        black_friday = thanksgiving + pd.Timedelta(days=1)
        holiday_week = black_friday.to_period("W-SUN").start_time
        full_weeks = weeks[(monday.year == year) & (sunday.year == year)]
        print(f"{year}: {holiday_week:%Y-%m-%d}, {weeks[holiday_week] / full_weeks.mean():.2f}x")


# ==========================================================================
# panel builders -- each draws one chart into a given axis, so the same code
# serves both the single figure and the four-panel overview
# ==========================================================================
def panel_daily(ax, daily, sym, monthly, fine=True):
    # Raw daily values only: no smoothed line, so that every plotted point is
    # a fact of the data and the peak is not visually merged into a trend.
    ax.plot(daily["Date"], daily["revenue"], color=C_MAIN, lw=0.8,
            alpha=0.95, label="Daily sales")

    # Days with no transaction at all.  Without a mark they vanish inside the
    # line, which joins the days either side and hides the weekly rhythm (the
    # Saturday closures in A, the missing Sundays in B).
    calendar = pd.date_range(daily["Date"].min(), daily["Date"].max(), freq="D")
    missing = calendar.difference(pd.DatetimeIndex(daily["Date"]))
    ymax = daily["revenue"].max()
    # The ticks hang in a narrow strip below zero, between the data and the
    # axis, so they read as a calendar rail rather than as low sales.  A
    # regular weekly closure (dataset A's Saturdays) is drawn light so it does
    # not compete with the line; an isolated missing Sunday (dataset B) is
    # drawn dark, because it is the exception the chart has to expose.
    dow = pd.DatetimeIndex(missing).day_name()
    only_sunday = bool((dow == "Sunday").all())
    rug_c = "#5E7389" if only_sunday else "#AFC0CF"
    rug_lw = 1.4 if only_sunday else 1.0
    rail = ymax * (0.06 if only_sunday else 0.045)
    ax.set_ylim(-rail, ymax * 1.08)
    ax.vlines(missing, -rail, 0, color=rug_c, lw=rug_lw, zorder=3)
    label = (f"Sunday without sales ({len(missing)})" if only_sunday
             else f"date without sales ({len(missing)})")
    ax.legend(handles=[
        plt.Line2D([], [], color=C_MAIN, lw=1.0, label="Daily sales"),
        plt.Line2D([], [], color=rug_c, lw=max(rug_lw, 1.2), label=label),
    ], loc="upper left", fontsize=8, handlelength=1.8)

    # A long closure is worth naming: the ticks alone show that something is
    # missing, not which dates.  Only dataset A has a run this long.
    runs, start, prev = [], None, None
    for day in pd.DatetimeIndex(missing):
        if start is None:
            start = prev = day
        elif (day - prev).days == 1:
            prev = day
        else:
            runs.append((start, prev))
            start = prev = day
    if start is not None:
        runs.append((start, prev))
    for a, b in runs:
        if (b - a).days + 1 >= 5:
            mid = a + (b - a) / 2
            ax.annotate(f"no sales {a.day} {a:%b}\u2013{b.day} {b:%b}", xy=(mid, 0),
                        xytext=(mid, ymax * 0.62), ha="center", fontsize=7.5,
                        color="#3E5368",
                        arrowprops=dict(arrowstyle="-", color="#8FA6B8", lw=0.8))

    peak = daily.loc[daily["revenue"].idxmax()]
    ax.scatter([peak["Date"]], [peak["revenue"]], color=C_ALT, s=42, zorder=5)
    ax.annotate(f"peak {peak['Date']:%d %b %Y}\n{money_short(peak['revenue'], sym)}",
                xy=(peak["Date"], peak["revenue"]),
                xytext=(-100, -34), textcoords="offset points",
                fontsize=8.5, color=C_ALT,
                arrowprops=dict(arrowstyle="->", color=C_ALT, lw=0.9))
    ax.set_title("Sales per day", loc="left")
    ax.set_ylabel("Sales per day")
    style_time_axis(ax, monthly, fine=fine)


def panel_weekly(ax, weekly, sym, monthly, mode="closure"):
    """One bar per Monday-start week.

    mode="closure"  (dataset A)  six open days make a full week; every week
                     that lost a day to a closure is hatched and labelled
                     "n d", because a bank-holiday week is a real calendar
                     effect on revenue.
    mode="weekday"  (dataset B)  seven open days make a full week.  A week
                     missing one day (almost always a Sunday, 1.8% of
                     revenue) is drawn in a lighter blue, a week cut by the
                     data boundary in grey and hatched, so the three cases
                     stay distinguishable at the scale of 210 bars.
    """
    boundary = weekly["boundary"]
    short = weekly["incomplete"] & ~boundary
    if mode == "weekday":
        colors = [C_CUT if cut else (C_MUTE if lost else C_MAIN)
                  for cut, lost in zip(boundary, short)]
        flagged = boundary
    else:
        colors = [C_MUTE if p else C_MAIN for p in weekly["incomplete"]]
        flagged = weekly["incomplete"]
        short = weekly["incomplete"]

    bars = ax.bar(weekly["WeekStart"], weekly["revenue"], width=6.0, color=colors)

    for bar, cut, lost, days in zip(bars, boundary, short, weekly["trading_days"]):
        if cut or (mode == "closure" and lost):
            bar.set_hatch("////")
            bar.set_edgecolor("#5E7389")
        if mode == "closure" and lost:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + weekly["revenue"].max() * 0.015,
                    f"{int(days)} d", ha="center", va="bottom",
                    fontsize=7.5, color="#3E5368", clip_on=False,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))

    ax.set_ylim(0, weekly["revenue"].max() * 1.12)
    ax.axhline(weekly["revenue"].mean(), color=C_ALT, lw=1, ls="--",
               label=f"mean {money_short(weekly['revenue'].mean(), sym)}")

    if mode == "weekday":
        handles = [
            Patch(facecolor=C_MAIN, label="sales on 7 days"),
            Patch(facecolor=C_MUTE, label="sales on 6 days"),
            Patch(facecolor=C_CUT, hatch="////", edgecolor="#3E4C5A",
                  label="cut by the data boundary"),
            plt.Line2D([], [], color=C_ALT, lw=1, ls="--",
                       label=f"mean {money_short(weekly['revenue'].mean(), sym)}"),
        ]
        ax.legend(handles=handles, loc="upper left", fontsize=7.6,
                  handlelength=1.6, borderaxespad=0.6)
        ax.set_title("Sales per week (Monday start)", loc="left")
    else:
        handles = [
            Patch(facecolor=C_MAIN, label="sales on 6 days"),
            Patch(facecolor=C_MUTE, hatch="////", edgecolor="#5E7389",
                  label="sales on fewer than 6 days"),
            plt.Line2D([], [], color=C_ALT, lw=1, ls="--",
                       label=f"mean {money_short(weekly['revenue'].mean(), sym)}"),
        ]
        ax.legend(handles=handles, loc="upper left", fontsize=8)
        ax.set_title("Sales per week (Monday start)", loc="left")
    ax.set_ylabel("Sales per week")
    style_time_axis(ax, monthly)


def panel_monthly(ax, monthly, sym):
    colors = [C_MUTE if p else C_MAIN for p in monthly["incomplete"]]
    bars = ax.bar(monthly["MonthStart"], monthly["revenue"], width=20, color=colors)
    handles = [Patch(facecolor=C_MAIN,
                     label="complete month" if monthly["incomplete"].any()
                     else "monthly sales")]
    if monthly["incomplete"].any():
        handles.append(Patch(facecolor=C_MUTE, label="incomplete month"))

    if len(monthly) <= 14:
        # Short series: a value on every bar stays readable.
        for b, v in zip(bars, monthly["revenue"]):
            ax.text(b.get_x() + b.get_width() / 2,
                    v + monthly["revenue"].max() * 0.02,
                    money_short(v, sym), ha="center", fontsize=7.5)
    else:
        # Four years of bars: labels collide, so show the 12-month trend.
        trend = monthly["revenue"].rolling(12, center=True, min_periods=6).mean()
        ax.plot(monthly["MonthStart"], trend, color=C_ALT, lw=2)
        handles.append(plt.Line2D([], [], color=C_ALT, lw=2,
                                  label="12-month mean"))

    ax.legend(handles=handles, loc="upper left", fontsize=8)
    ax.set_title(f"Sales per month ({len(monthly)} months)", loc="left")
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
                money_short(v, sym) if v > 0 else "no sales",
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
    path = OUT / f"{tag}_{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.relative_to(PROJECT_ROOT)}")


def make_figures(tag, df, daily, weekly, monthly, cfg):
    sym = cfg["currency"]
    has_season = len(monthly) > 24

    # Individual figures -- these are what goes into the report.
    save_single(tag, "daily_sales", panel_daily, (11.5, 4.2), daily, sym, monthly, sym=sym)
    save_single(tag, "weekly_sales", panel_weekly, (11.5, 4.0), weekly, sym, monthly,
                cfg["week_style"], sym=sym)
    save_single(tag, "monthly_sales", panel_monthly, (10.5, 4.3), monthly, sym, sym=sym)
    if has_season:
        save_single(tag, "seasonality", panel_seasonality, (7.8, 4.0), df)
    else:
        save_single(tag, "weekday_profile", panel_weekday, (7.8, 3.8), df, sym, sym=sym)

    # Four-panel overview -- this is what goes into the slides.
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0),
                            gridspec_kw={"hspace": 0.45, "wspace": 0.17})
    ax_d, ax_w, ax_m, ax_s = axes.ravel()

    panel_daily(ax_d, daily, sym, monthly, fine=False)
    panel_weekly(ax_w, weekly, sym, monthly, cfg["week_style"])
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
    path = OUT / f"{tag}_overview.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.relative_to(PROJECT_ROOT)}")


# ==========================================================================
# console summary
# ==========================================================================
def report(tag, df, daily, weekly, monthly, sym):
    print(f"\n{'=' * 70}\nDataset {tag}\n{'=' * 70}")
    print(f"rows {len(df):,}   total {sym}{df['Sales'].sum():,.2f}   "
          f"distinct invoice IDs {df['InvoiceNo'].nunique():,}")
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
        df = load(CLEANED / cfg["file"], include_category=(tag == "B"))
        daily, weekly, monthly = aggregate(df)
        report(tag, df, daily, weekly, monthly, cfg["currency"])
        make_figures(tag, df, daily, weekly, monthly, cfg)
        if tag == "B":
            report_seasonality(df, weekly, monthly)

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
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    requested = [a.upper() for a in sys.argv[1:]] or ["A", "B"]
    unknown = [t for t in requested if t not in DATASETS]
    if unknown:
        sys.exit(f"unknown dataset {unknown}; choose from {list(DATASETS)}")
    main(requested)
