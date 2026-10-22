"""Charts for the notebooks, the report and the dashboard.

Structure
---------
Each chart is built in two halves:

* an **aggregation function** that turns the casualty-level table into the
  small tidy frame the chart needs, and
* a **plotting function** that renders that frame.

The dashboard calls the same aggregation functions and renders them with
Plotly, so an interactive chart and its static counterpart in the report can
never show different numbers.

Design rules applied
--------------------
* A fixed categorical hue order, assigned by slot and never cycled.
* One y-axis per chart; no dual-axis charts.
* Scatter and bubble charts use at most three series, because those forms put
  every pair of colours on screen at once.
* Recessive grid and axis ink; the data is the most prominent thing.
* A legend whenever there are two or more series, and none when there is one -
  the title names the single series instead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import resolve_path

# ---------------------------------------------------------------------------
# Palette (light mode). Slots are assigned in this order and never cycled.
# ---------------------------------------------------------------------------

CATEGORICAL: Tuple[str, ...] = (
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#6250d6",  # 7 violet
    "#e34948",  # 8 red
)

#: Scatter / bubble charts show every pair of colours simultaneously, and only
#: the first three slots are separable under that condition.
ALL_PAIRS_CAP = 3

#: Single-hue ramp for ordered magnitude.
SEQUENTIAL_BLUE: Tuple[str, ...] = (
    "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b",
)

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

#: Severity reads as an ordered scale of harm, so it is given the status
#: palette rather than arbitrary categorical hues.
SEVERITY_COLOURS = {"Fatal": "#d03b3b", "Serious": "#ec835a", "Slight": "#2a78d6"}
KSI_COLOURS = {"KSI": "#d03b3b", "Slight": "#2a78d6"}


def apply_theme() -> None:
    """Set matplotlib defaults once, so every figure matches without repetition."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
            "font.size": 10,
            "axes.titlesize": 12.5,
            "axes.titleweight": "semibold",
            "axes.titlecolor": INK_PRIMARY,
            "axes.titlepad": 10,
            "axes.labelsize": 10,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": BASELINE,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRIDLINE,
            "grid.linewidth": 0.7,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
            "lines.markersize": 8,
            "patch.linewidth": 0,
        }
    )


def _caption(ax: plt.Axes, text: str) -> None:
    """Put an interpretation line under a chart, in secondary ink."""
    ax.figure.text(0.01, -0.02, text, ha="left", va="top", fontsize=8.5,
                   color=INK_SECONDARY, wrap=True)


def save_figure(fig: plt.Figure, name: str, subdir: str = "outputs/figures") -> Path:
    """Save a figure as PNG under *subdir* and return the path."""
    path = resolve_path(subdir, f"{name}.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


# ---------------------------------------------------------------------------
# Aggregations - shared by matplotlib (report) and Plotly (dashboard)
# ---------------------------------------------------------------------------

def monthly_severity_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Casualties per calendar month, split by severity. Feeds the area chart."""
    if "collision_date" not in df.columns:
        raise KeyError("monthly_severity_counts needs the parsed 'collision_date' column.")
    frame = df.loc[df["collision_date"].notna(), ["collision_date", "casualty_severity"]].copy()
    frame["month"] = frame["collision_date"].dt.to_period("M").dt.to_timestamp()
    frame["severity"] = pd.to_numeric(frame["casualty_severity"], errors="coerce").map(
        {1: "Fatal", 2: "Serious", 3: "Slight"}
    )
    out = (
        frame.pivot_table(index="month", columns="severity", values="casualty_severity",
                          aggfunc="size", fill_value=0)
        .reindex(columns=["Slight", "Serious", "Fatal"], fill_value=0)
    )
    return out


def age_distribution(df: pd.DataFrame) -> pd.Series:
    """Known casualty ages. Feeds the histogram."""
    return pd.to_numeric(df["age_of_casualty"], errors="coerce").dropna()


def ksi_rate_by(
    df: pd.DataFrame,
    column: str,
    label_map: Optional[Dict[int, str]] = None,
    min_count: int = 500,
    top_n: Optional[int] = 12,
) -> pd.DataFrame:
    """KSI rate and volume for each category of *column*.

    ``min_count`` drops categories with too few casualties for a rate to mean
    anything: a 100% KSI rate computed from three people is noise, and plotting
    it would be misleading rather than informative.
    """
    frame = df[[column, "is_ksi"]].copy()
    keys = pd.to_numeric(frame[column], errors="coerce")
    frame["category"] = keys.map(label_map) if label_map else frame[column].astype("string")
    grouped = (
        frame.dropna(subset=["category"])
        .groupby("category", observed=True)["is_ksi"]
        .agg(casualties="size", ksi="sum")
    )
    grouped = grouped[grouped["casualties"] >= min_count]
    grouped["ksi_rate_pct"] = (grouped["ksi"] / grouped["casualties"] * 100).round(2)
    grouped = grouped.sort_values("ksi_rate_pct", ascending=False)
    if top_n:
        grouped = grouped.head(top_n)
    return grouped.reset_index()


def class_share(df: pd.DataFrame) -> pd.Series:
    """Share of casualties by road-user class. Feeds the pie chart."""
    labels = pd.to_numeric(df["casualty_class"], errors="coerce").map(
        {1: "Driver or rider", 2: "Passenger", 3: "Pedestrian"}
    )
    return labels.value_counts()


def age_by_class(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Age arrays per road-user class. Feeds the box plot."""
    labels = pd.to_numeric(df["casualty_class"], errors="coerce").map(
        {1: "Driver or rider", 2: "Passenger", 3: "Pedestrian"}
    )
    ages = pd.to_numeric(df["age_of_casualty"], errors="coerce")
    frame = pd.DataFrame({"group": labels, "age": ages}).dropna()
    return {
        name: group["age"].to_numpy()
        for name, group in frame.groupby("group", observed=True)
    }


def district_summary(df: pd.DataFrame, min_casualties: int = 200) -> pd.DataFrame:
    """Per local-authority volume, KSI rate and dominant setting.

    Feeds the scatter chart: each point is one local authority, so the chart
    answers "do busier areas have more serious outcomes?" rather than plotting
    389,000 individually meaningless points on top of each other.
    """
    needed = {"local_authority_ons_district", "is_ksi", "urban_or_rural_area"}
    if not needed.issubset(df.columns):
        raise KeyError(f"district_summary needs {sorted(needed)}.")
    frame = df[list(needed)].copy()
    frame["urban"] = pd.to_numeric(frame["urban_or_rural_area"], errors="coerce").eq(1)
    grouped = frame.groupby("local_authority_ons_district", observed=True).agg(
        casualties=("is_ksi", "size"),
        ksi=("is_ksi", "sum"),
        urban_share=("urban", "mean"),
    )
    grouped = grouped[grouped["casualties"] >= min_casualties]
    grouped["ksi_rate_pct"] = (grouped["ksi"] / grouped["casualties"] * 100).round(2)
    grouped["setting"] = np.where(
        grouped["urban_share"] >= 0.8, "Mainly urban",
        np.where(grouped["urban_share"] <= 0.4, "Mainly rural", "Mixed"),
    )
    return grouped.reset_index()


def hourly_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Casualty volume and KSI rate for each hour, by road-user class.

    Feeds the bubble chart. Exactly three classes, which is the cap for a form
    that displays every colour pair at once.
    """
    frame = df[["collision_hour", "casualty_class", "is_ksi"]].copy()
    frame["hour"] = pd.to_numeric(frame["collision_hour"], errors="coerce")
    frame["road_user"] = pd.to_numeric(frame["casualty_class"], errors="coerce").map(
        {1: "Driver or rider", 2: "Passenger", 3: "Pedestrian"}
    )
    frame = frame.dropna(subset=["hour", "road_user"])
    grouped = frame.groupby(["hour", "road_user"], observed=True)["is_ksi"].agg(
        casualties="size", ksi="sum"
    )
    grouped["ksi_rate_pct"] = (grouped["ksi"] / grouped["casualties"] * 100).round(2)
    return grouped.reset_index()


def monthly_ksi_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly KSI rate split by urban/rural. Feeds the line chart."""
    frame = df.loc[df["collision_date"].notna(),
                   ["collision_date", "urban_or_rural_area", "is_ksi"]].copy()
    frame["month"] = frame["collision_date"].dt.to_period("M").dt.to_timestamp()
    frame["setting"] = pd.to_numeric(frame["urban_or_rural_area"], errors="coerce").map(
        {1: "Urban", 2: "Rural"}
    )
    frame = frame.dropna(subset=["setting"])
    grouped = frame.groupby(["month", "setting"], observed=True)["is_ksi"].agg(
        casualties="size", ksi="sum"
    )
    grouped["ksi_rate_pct"] = (grouped["ksi"] / grouped["casualties"] * 100).round(2)
    return grouped.reset_index()


# ---------------------------------------------------------------------------
# 1. Area plot
# ---------------------------------------------------------------------------

def plot_area_monthly_severity(counts: pd.DataFrame) -> plt.Figure:
    """Stacked area: how the monthly casualty total splits across severities.

    An area chart is the right form here because the quantity is a total that
    decomposes into parts, and the reader wants both the overall level and the
    composition over a continuous time axis.
    """
    fig, ax = plt.subplots(figsize=(10, 4.6))
    order = [c for c in ("Slight", "Serious", "Fatal") if c in counts.columns]
    ax.stackplot(
        counts.index,
        *[counts[c].to_numpy() for c in order],
        labels=order,
        colors=[SEVERITY_COLOURS[c] for c in order],
        edgecolor=SURFACE,
        linewidth=2,  # 2px surface gap between stacked bands
    )
    ax.set_title("Monthly road casualties in Great Britain by injury severity, 2023-2025")
    ax.set_xlabel("Month of collision")
    ax.set_ylabel("Casualties (count)")
    ax.set_ylim(bottom=0)
    ax.margins(x=0)
    ax.legend(loc="upper right", ncols=3)
    ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Histogram
# ---------------------------------------------------------------------------

def plot_histogram_age(ages: pd.Series, bins: int = 40) -> plt.Figure:
    """Histogram of casualty age - the shape of who gets hurt on the roads.

    A histogram is appropriate because age is a continuous measurement and the
    question is about the shape of its distribution. One series, so no legend;
    the title names what is plotted.
    """
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.hist(ages, bins=bins, color=CATEGORICAL[0], edgecolor=SURFACE, linewidth=0.6)
    median = float(ages.median())
    ax.axvline(median, color=INK_SECONDARY, linestyle="--", linewidth=1.3)
    ax.annotate(
        f"Median {median:.0f} years",
        xy=(median, ax.get_ylim()[1] * 0.92),
        xytext=(8, 0), textcoords="offset points",
        fontsize=9, color=INK_SECONDARY,
    )
    ax.set_title("Distribution of casualty age (known ages only)")
    ax.set_xlabel("Age of casualty (years)")
    ax.set_ylabel("Casualties (count)")
    ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Bar chart
# ---------------------------------------------------------------------------

def plot_bar_ksi_rate(rates: pd.DataFrame, title: str,
                      category_label: str = "Category") -> plt.Figure:
    """Horizontal bar: KSI rate by category, sorted.

    Bars are the right form for comparing a magnitude across unordered
    categories. Horizontal, because the category names are long text and
    rotated labels are hard to read. Sorted, because the comparison is the
    point. One series, so the bars share one colour and carry direct labels.
    """
    frame = rates.sort_values("ksi_rate_pct")
    fig, ax = plt.subplots(figsize=(9, max(3.2, 0.42 * len(frame) + 1.4)))
    bars = ax.barh(frame["category"], frame["ksi_rate_pct"], color=CATEGORICAL[0], height=0.62)
    for bar, count in zip(bars, frame["casualties"]):
        ax.annotate(
            f"{bar.get_width():.1f}%  (n={count:,})",
            xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2),
            xytext=(5, 0), textcoords="offset points",
            va="center", fontsize=8.5, color=INK_SECONDARY,
        )
    ax.set_title(title)
    ax.set_xlabel("Casualties killed or seriously injured (% of that category)")
    ax.set_ylabel(category_label)
    ax.set_xlim(0, frame["ksi_rate_pct"].max() * 1.30)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Pie chart
# ---------------------------------------------------------------------------

def plot_pie_class_share(shares: pd.Series) -> plt.Figure:
    """Pie: how casualties divide between drivers, passengers and pedestrians.

    A pie is defensible here only because the three categories are mutually
    exclusive, exhaustive, and few. With more than about five slices the same
    data belongs in a bar chart, since comparing angles is harder than
    comparing lengths.
    """
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    total = int(shares.sum())
    ax.pie(
        shares.to_numpy(),
        labels=shares.index.tolist(),
        autopct=lambda pct: f"{pct:.1f}%\n({pct / 100 * total:,.0f})",
        colors=[CATEGORICAL[i] for i in range(len(shares))],
        startangle=90,
        counterclock=False,
        wedgeprops={"edgecolor": SURFACE, "linewidth": 2},
        textprops={"fontsize": 9.5, "color": INK_PRIMARY},
        pctdistance=0.68,
    )
    ax.set_title(f"Share of road casualties by road-user class\n(n = {total:,})")
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Box plot
# ---------------------------------------------------------------------------

def plot_box_age_by_class(groups: Dict[str, np.ndarray]) -> plt.Figure:
    """Box plot: age distribution within each road-user class.

    Box plots are the right form for comparing distributions side by side: each
    box shows the median, the middle 50% and the spread at once, which a bar
    chart of means would hide entirely.
    """
    names = list(groups)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    parts = ax.boxplot(
        [groups[n] for n in names],
        tick_labels=names,
        patch_artist=True,
        widths=0.5,
        showfliers=False,  # 389k rows would render as a solid black column
        medianprops={"color": INK_PRIMARY, "linewidth": 1.8},
        whiskerprops={"color": BASELINE, "linewidth": 1.2},
        capprops={"color": BASELINE, "linewidth": 1.2},
    )
    for patch, colour in zip(parts["boxes"], CATEGORICAL):
        patch.set_facecolor(colour)
        patch.set_edgecolor(SURFACE)
        patch.set_linewidth(2)
    ax.set_title("Casualty age distribution by road-user class")
    ax.set_xlabel("Road-user class")
    ax.set_ylabel("Age of casualty (years)")
    ax.grid(axis="x", visible=False)
    _caption(ax, "Outliers are hidden: with 389,132 rows they would form a solid band "
                 "and obscure the boxes. Whiskers span 1.5 x IQR.")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. Scatter plot
# ---------------------------------------------------------------------------

def plot_scatter_district(summary: pd.DataFrame) -> plt.Figure:
    """Scatter: casualty volume against KSI rate, one point per local authority.

    Scatter is the right form for the relationship between two continuous
    measurements. Aggregating to local authorities first is deliberate: a
    scatter of 389,132 individual casualties would be an unreadable block,
    because both axes would be discrete codes.

    Three series only - this form shows every colour pair at once.
    """
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    settings = ["Mainly urban", "Mixed", "Mainly rural"][:ALL_PAIRS_CAP]
    for slot, setting in enumerate(settings):
        subset = summary[summary["setting"] == setting]
        ax.scatter(
            subset["casualties"], subset["ksi_rate_pct"],
            s=34, color=CATEGORICAL[slot], label=setting,
            edgecolor=SURFACE, linewidth=0.8, alpha=0.9,
        )
    ax.set_title("Local-authority casualty volume against serious-injury rate")
    ax.set_xlabel("Total casualties recorded, 2023-2025 (count)")
    ax.set_ylabel("Casualties killed or seriously injured (%)")
    ax.set_xscale("log")  # volume spans two orders of magnitude
    ax.xaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.legend(title="Area setting", loc="upper right")
    _caption(ax, "The x axis is logarithmic because casualty volume spans two orders "
                 "of magnitude across local authorities.")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 7. Bubble plot
# ---------------------------------------------------------------------------

def plot_bubble_hourly(profile: pd.DataFrame) -> plt.Figure:
    """Bubble: hour of day against KSI rate, sized by casualty volume.

    A bubble chart adds a third measure to a scatter through mark area. It
    earns its place here because the KSI rate alone is misleading - the 04:00
    rate is high but rests on very few casualties, and the bubble size shows
    that immediately. Area, not radius, is proportional to the count, so the
    visual comparison is not exaggerated.
    """
    fig, ax = plt.subplots(figsize=(10, 5.0))
    groups = list(profile["road_user"].unique())[:ALL_PAIRS_CAP]
    scale = 1400 / profile["casualties"].max()
    for slot, group in enumerate(groups):
        subset = profile[profile["road_user"] == group]
        ax.scatter(
            subset["hour"], subset["ksi_rate_pct"],
            s=subset["casualties"] * scale,
            color=CATEGORICAL[slot], label=group,
            alpha=0.72, edgecolor=SURFACE, linewidth=1.4,
        )
    ax.set_title("Serious-injury rate by hour of day and road-user class\n"
                 "(bubble area is proportional to the number of casualties)")
    ax.set_xlabel("Hour of collision (24-hour clock)")
    ax.set_ylabel("Casualties killed or seriously injured (%)")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(-1, 24)
    legend = ax.legend(title="Road-user class", loc="upper right")
    for handle in legend.legend_handles:
        handle.set_sizes([60])
    _caption(ax, "Small bubbles carry little weight: the high early-morning rates rest "
                 "on far fewer casualties than the daytime points.")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 8. Line plot
# ---------------------------------------------------------------------------

def plot_line_monthly_ksi_rate(rates: pd.DataFrame) -> plt.Figure:
    """Line: monthly KSI rate for urban and rural roads.

    Lines are the right form for a value measured repeatedly over time: the
    slope between points is meaningful. Two series on one axis, both measured
    in the same unit (%), so no second axis is needed or wanted.
    """
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for slot, setting in enumerate(["Urban", "Rural"]):
        subset = rates[rates["setting"] == setting].sort_values("month")
        ax.plot(subset["month"], subset["ksi_rate_pct"], color=CATEGORICAL[slot],
                label=setting, marker="o", markersize=4,
                markeredgecolor=SURFACE, markeredgewidth=1.2)
        if not subset.empty:  # direct label at the end of the line
            last = subset.iloc[-1]
            ax.annotate(
                setting, xy=(last["month"], last["ksi_rate_pct"]),
                xytext=(8, 0), textcoords="offset points",
                color=CATEGORICAL[slot], fontsize=9.5, fontweight="semibold", va="center",
            )
    ax.set_title("Monthly serious-injury rate on urban and rural roads, 2023-2025")
    ax.set_xlabel("Month of collision")
    ax.set_ylabel("Casualties killed or seriously injured (%)")
    ax.legend(title="Area setting", loc="center left")
    ax.margins(x=0.06)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Supporting analytical charts
# ---------------------------------------------------------------------------

def plot_missingness(report: pd.DataFrame, top_n: int = 20) -> plt.Figure:
    """Bar chart of true missingness (blank + sentinel) per column."""
    frame = report.head(top_n).sort_values("true_missing_pct")
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.38 * len(frame) + 1.2)))
    ax.barh(frame["column"], frame["true_missing_pct"], color=CATEGORICAL[1], height=0.62)
    for y, value in enumerate(frame["true_missing_pct"]):
        ax.annotate(f"{value:.1f}%", xy=(value, y), xytext=(5, 0),
                    textcoords="offset points", va="center",
                    fontsize=8.5, color=INK_SECONDARY)
    ax.set_title(f"True missingness by column (top {len(frame)}):\n"
                 "blank cells plus hidden 'unknown' sentinel codes")
    ax.set_xlabel("Missing values (% of rows)")
    ax.set_ylabel("Column")
    ax.set_xlim(0, max(frame["true_missing_pct"].max() * 1.18, 1))
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_target_balance(df: pd.DataFrame) -> plt.Figure:
    """Bar chart of the class balance of the KSI target."""
    counts = df["is_ksi"].map({0: "Slight", 1: "KSI"}).value_counts()
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    bars = ax.bar(counts.index, counts.to_numpy(),
                  color=[KSI_COLOURS[i] for i in counts.index], width=0.52)
    total = int(counts.sum())
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f"{height:,.0f}\n({height / total * 100:.1f}%)",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=9.5, color=INK_PRIMARY)
    ax.set_title("Class balance of the prediction target")
    ax.set_xlabel("Outcome")
    ax.set_ylabel("Casualties (count)")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, columns: Sequence[str]) -> plt.Figure:
    """Diverging heatmap of Pearson correlations between numeric measurements.

    A diverging scale is correct because the value has a meaningful zero
    (no association) and a sign, and the midpoint is neutral grey rather than
    a third hue.
    """
    available = [c for c in columns if c in df.columns]
    matrix = df[available].apply(pd.to_numeric, errors="coerce").corr()
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(available), 0.9 + 0.55 * len(available)))
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "blue_grey_red", ["#184f95", "#9ec5f4", "#f0efec", "#ec835a", "#d03b3b"]
    )
    image = ax.imshow(matrix.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(available)), available, rotation=45, ha="right")
    ax.set_yticks(range(len(available)), available)
    for i in range(len(available)):
        for j in range(len(available)):
            value = matrix.iat[i, j]
            if pd.notna(value):
                ax.annotate(f"{value:.2f}", (j, i), ha="center", va="center",
                            fontsize=8,
                            color=INK_PRIMARY if abs(value) < 0.6 else SURFACE)
    ax.set_title("Pearson correlation between numeric measurements")
    ax.grid(False)
    fig.colorbar(image, ax=ax, shrink=0.78, label="Correlation coefficient")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(frame: pd.DataFrame, title: str) -> plt.Figure:
    """Confusion matrix on a single-hue sequential scale."""
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    cmap = mpl.colors.LinearSegmentedColormap.from_list("blues", SEQUENTIAL_BLUE)
    values = frame.to_numpy()
    image = ax.imshow(values, cmap=cmap)
    ax.set_xticks(range(frame.shape[1]), frame.columns)
    ax.set_yticks(range(frame.shape[0]), frame.index)
    threshold = values.max() * 0.55
    for i in range(frame.shape[0]):
        for j in range(frame.shape[1]):
            ax.annotate(f"{values[i, j]:,}", (j, i), ha="center", va="center",
                        fontsize=11,
                        color=SURFACE if values[i, j] > threshold else INK_PRIMARY)
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Casualties (count)")
    fig.tight_layout()
    return fig


def plot_roc(points: pd.DataFrame, auc: float, title: str) -> plt.Figure:
    """ROC curve against the no-skill diagonal."""
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    ax.plot(points["false_positive_rate"], points["true_positive_rate"],
            color=CATEGORICAL[0], label=f"Model (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=INK_MUTED, linestyle="--", linewidth=1.2,
            label="No-skill baseline (AUC = 0.500)")
    ax.set_title(title)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall on KSI)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_feature_importance(importance: pd.DataFrame, top_n: int = 15) -> plt.Figure:
    """Permutation importance of the top features."""
    frame = importance.head(top_n).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.4 * len(frame) + 1.2)))
    ax.barh(frame["feature"], frame["importance_mean"],
            xerr=frame["importance_std"], color=CATEGORICAL[2], height=0.62,
            error_kw={"ecolor": INK_MUTED, "elinewidth": 1})
    ax.set_title(f"Permutation importance of the top {len(frame)} features\n"
                 "(drop in ROC-AUC when the column is shuffled)")
    ax.set_xlabel("Mean decrease in ROC-AUC")
    ax.set_ylabel("Feature")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig
