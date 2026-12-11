"""Draw Part 4 charts from the calculated results and dataset metadata."""

import math
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patheffects import withStroke
from matplotlib.ticker import MaxNLocator, NullLocator, PercentFormatter, StrMethodFormatter

from .analysis import PRODUCT_KEY


PRICE_COLORS = {"Low": "#448B87", "Middle": "#2E5E8C", "High": "#CB905C"}
NOTE_COLOR = "#475569"


def wrap_product_name(description, width, suffix=""):
    """Format a chart label without adding the stock code."""
    return fill(
        description.title().replace(" ,", ",") + suffix,
        width=width, break_long_words=False, break_on_hyphens=False,
    )


def save_ranking_charts(rankings, shared_keys, context, output_dir):
    chart_specs = [
        ("Quantity", "units sold", "Units sold", "{:,.0f}", "top10_by_quantity.png"),
        (
            "Sales", "sales value", "Sales value (original data unit)",
            "{:,.2f}", "top10_by_sales.png",
        ),
    ]
    for measure, title, axis_label, value_format, filename in chart_specs:
        ranking = rankings[measure]
        in_both = ranking.set_index(PRODUCT_KEY).index.isin(shared_keys)
        labels = []
        colors = []
        for description, shared in zip(ranking["Description"], in_both):
            marker = " *" if shared else ""
            labels.append(wrap_product_name(description, width=47, suffix=marker))
            colors.append("#2E5E8C" if shared else "#9DB2C4")

        fig, ax = plt.subplots(figsize=(11.3, 6.8))
        positions = range(len(ranking))
        values = ranking[measure]
        ax.barh(positions, values, color=colors, height=0.65)
        ax.set_yticks(positions, labels, fontsize=10.5)
        ax.invert_yaxis()
        ax.set(xlim=(0, values.max() * 1.23), xlabel=axis_label)
        # Lecture 15: anchor the label to the bar tip, then offset the text.
        for position, value in zip(positions, values):
            ax.annotate(
                value_format.format(value), xy=(value, position),
                xytext=(5, 0), textcoords="offset points",
                ha="left", va="center", fontsize=10,
            )
        ax.set_title(
            "Top {} products by {}".format(len(ranking), title),
            loc="left", pad=12, fontsize=15, fontweight="bold",
        )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E1E7ED")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=7)

        fig.tight_layout(rect=(0, 0.09, 1, 1))
        overlap_note = (
            "* In both Top 10 lists" if len(shared_keys)
            else "The two Top 10 lists share no products."
        )
        fig.text(0.025, 0.052, overlap_note, fontsize=9, color="#2E5E8C")
        fig.text(0.025, 0.021, context, fontsize=9, color=NOTE_COLOR)
        fig.savefig(output_dir / filename, dpi=180)
        plt.close(fig)


def save_concentration_chart(concentration_by_dataset, chart_path):
    """Plot each dataset on the same percentage axes."""
    fig, ax = plt.subplots(figsize=(9.6, 6.4))
    styles = [("#2E5E8C", "-"), ("#C8553D", "--")]
    products_needed = []

    for index, (name, result) in enumerate(concentration_by_dataset.items()):
        color, line_style = styles[index % len(styles)]
        curve = result["curve"]
        # Lecture 14: draw both labeled lines on the same Axes.
        ax.plot(
            curve["ProductShare"], curve["SalesShare"], line_style,
            color=color, linewidth=2.7, label=name,
        )

        top20 = result["top20"]
        marker = (top20["ProductShare"], top20["SalesShare"])
        label_above = index % 2 == 0
        ax.scatter(*marker, s=46, color=color, edgecolors="white", linewidths=0.8, zorder=4)
        ax.annotate(
            "{:.1%}".format(top20["SalesShare"]), xy=marker,
            xytext=(-8, 10) if label_above else (8, -16),
            textcoords="offset points", ha="right" if label_above else "left",
            fontsize=11, fontweight="bold", color=color,
            path_effects=[withStroke(linewidth=2.5, foreground="white")],
        )
        products_needed.append("{}  {:.1%}".format(name, result["at80"]["ProductShare"]))

    ax.axvline(0.20, color="#8391A1", linestyle=":", linewidth=1.2)
    ax.axhline(0.80, color="#8391A1", linestyle=":", linewidth=1.2)
    ax.set(
        xlim=(0, 1), ylim=(0, 1),
        xlabel="Share of products, ranked from highest sales",
        ylabel="Cumulative share of sales",
    )
    ticks = [0, 0.20, 0.40, 0.60, 0.80, 1]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title("Sales concentration by product", loc="left", pad=13, fontsize=17, fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E7ED")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)

    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.text(0.02, 0.10, "Product share needed to reach 80% of sales", fontsize=10, fontweight="bold")
    fig.text(0.02, 0.064, "   |   ".join(products_needed), fontsize=11)
    fig.text(0.02, 0.025, "Positive merchandise sales in each cleaned dataset", fontsize=9, color=NOTE_COLOR)
    fig.savefig(chart_path, dpi=180)
    plt.close(fig)


def annotate_products(ax, profile):
    """Label a few representative bubbles with product names."""
    example_rows = [
        profile["SalesPerUnit"].idxmin(),
        profile["SalesPerUnit"].idxmax(),
        profile["Quantity"].idxmax(),
        profile["Sales"].idxmax(),
    ]
    multi_order = profile.loc[profile["Orders"] > 1]
    if not multi_order.empty:
        order_ratio = multi_order["MeanUnitsPerOrder"] / multi_order["MedianUnitsPerOrder"]
        example_rows.append(order_ratio.idxmax())

    examples = profile.loc[example_rows].drop_duplicates(subset=PRODUCT_KEY).head(4)
    left, right = ax.get_xlim()
    log_left = math.log2(left)
    log_width = math.log2(right) - log_left
    top = ax.get_ylim()[1]
    for row in examples.itertuples(index=False):
        # At the plot edges, place names inward. In the middle, spread them apart.
        x_fraction = (math.log2(row.SalesPerUnit) - log_left) / log_width
        label_on_right = x_fraction < 0.20 or 0.50 <= x_fraction <= 0.80
        x_offset = 17 if label_on_right else -17
        y_offset = 14
        vertical_alignment = "bottom"
        label_width = 21 if x_fraction > 0.80 else 24
        if x_fraction > 0.80 and row.Quantity < top * 0.10:
            x_offset = -42
            y_offset = 5
            vertical_alignment = "center"
            label_width = 24
        ax.annotate(
            wrap_product_name(row.Description, width=label_width),
            xy=(row.SalesPerUnit, row.Quantity),
            xytext=(x_offset, y_offset),
            textcoords="offset points",
            ha="left" if label_on_right else "right",
            va=vertical_alignment, fontsize=9.5, color="#182638", zorder=4,
            arrowprops={"arrowstyle": "-", "color": "#68788B", "lw": 0.8, "shrinkB": 6},
            path_effects=[withStroke(linewidth=2, foreground="white")],
        )


def save_price_chart(profile, lower, upper, context, output_dir):
    fig, ax = plt.subplots(figsize=(10.5, 6.7))
    max_sales = profile["Sales"].max()
    area_per_sales = 620 / max_sales
    bubble_areas = profile["Sales"] * area_per_sales
    bubble_colors = profile["PriceBand"].map(PRICE_COLORS)
    # Lecture 14: encode extra variables with scatter marker area and color.
    ax.scatter(
        profile["SalesPerUnit"], profile["Quantity"],
        s=bubble_areas, c=bubble_colors,
        alpha=0.82, edgecolors="white", linewidths=0.8, zorder=3,
    )

    # Include both catalog cutoffs and the full price range of the featured products.
    left = min(profile["SalesPerUnit"].min() * 0.8, lower / 1.6)
    right = max(profile["SalesPerUnit"].max() * 1.35, upper * 1.6)
    start = math.ceil(math.log2(left))
    end = math.floor(math.log2(right))
    ticks = [2.0 ** power for power in range(start, end + 1)]
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, ["{:,.8g}".format(value) for value in ticks])
    ax.set_xlim(left, right)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0, profile["Quantity"].max() * 1.23)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E7ED")
    ax.spines[["top", "right"]].set_visible(False)

    for cutoff in [lower, upper]:
        ax.axvline(cutoff, color="#738193", linestyle="--", linewidth=1)
    for band, start_price, end_price in [
        ("Low", left, lower), ("Middle", lower, upper), ("High", upper, right),
    ]:
        ax.text(
            math.sqrt(start_price * end_price), 0.95, "{} price".format(band.lower()),
            transform=ax.get_xaxis_transform(), ha="center", va="center",
            fontsize=10, color=PRICE_COLORS[band],
        )
    annotate_products(ax, profile)

    size_values = MaxNLocator(nbins=3).tick_values(0, max_sales)[1:]
    # Lecture 15: labeled empty scatter plots make the size legend.
    for value in size_values:
        ax.scatter(
            [], [], s=value * area_per_sales, label="{:,.0f}".format(value),
            facecolors="none", edgecolors="#68788B",
        )
    fig.legend(
        title="Sales value (bubble area)", loc="lower center",
        bbox_to_anchor=(0.5, 0.088), ncol=len(size_values), frameon=False,
        columnspacing=2.5, labelspacing=1.5,
    )

    ax.set_title(
        "Price and sales volume of top-selling products",
        loc="left", pad=14, fontsize=15, fontweight="bold",
    )
    ax.set(
        xlabel="Realized sales per unit (original data unit, log scale)",
        ylabel="Units sold",
    )
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    fig.text(
        0.02, 0.05,
        "Catalog price cutoffs at {:,.2f} and {:,.2f} | Top 10 by units or sales value".format(
            lower, upper
        ),
        fontsize=9, color=NOTE_COLOR,
    )
    fig.text(0.02, 0.02, context, fontsize=9, color=NOTE_COLOR)
    fig.savefig(output_dir / "price_volume_bubble.png", dpi=180)
    plt.close(fig)
