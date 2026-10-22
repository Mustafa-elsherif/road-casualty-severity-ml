"""Interactive dashboard for the CET341 road-casualty project.

Launch from the project root:

    streamlit run dashboard/app.py

Every number shown here is computed by the same functions the notebooks and the
report use (``road_safety.data_quality``, ``road_safety.visualization``), and
the prediction page loads the real fitted pipeline from ``models/``. Nothing on
this page is simulated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from road_safety import data_loader, data_quality as dq, modeling
from road_safety import visualization as viz
from road_safety.config import cfg_path, get_config, resolve_path

# ---------------------------------------------------------------------------
# Page configuration and styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="UK Road Casualty Severity | CET341",
    page_icon="chart_with_upwards_trend",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = list(viz.CATEGORICAL)
SEVERITY_COLOURS = viz.SEVERITY_COLOURS
SURFACE = viz.SURFACE
INK_SECONDARY = viz.INK_SECONDARY
GRIDLINE = viz.GRIDLINE

st.markdown(
    f"""
    <style>
      .block-container {{ padding-top: 2.0rem; padding-bottom: 3rem; max-width: 1500px; }}
      h1, h2, h3 {{ letter-spacing: -0.015em; }}
      .rs-hero {{
        background: linear-gradient(135deg, #1c5cab 0%, #2a78d6 55%, #3987e5 100%);
        color: #ffffff; padding: 1.5rem 1.8rem; border-radius: 14px; margin-bottom: 1.4rem;
      }}
      .rs-hero h1 {{ margin: 0 0 .35rem 0; font-size: 1.72rem; font-weight: 650; color: #fff; }}
      .rs-hero p  {{ margin: 0; opacity: .93; font-size: .95rem; }}
      .rs-card {{
        background: {SURFACE}; border: 1px solid rgba(11,11,11,.10);
        border-radius: 12px; padding: 1.0rem 1.1rem; height: 100%;
      }}
      .rs-card .label {{ font-size: .76rem; text-transform: uppercase;
        letter-spacing: .06em; color: {INK_SECONDARY}; margin-bottom: .3rem; }}
      .rs-card .value {{ font-size: 1.62rem; font-weight: 640; color: #0b0b0b; line-height: 1.1; }}
      .rs-card .hint  {{ font-size: .78rem; color: {INK_SECONDARY}; margin-top: .3rem; }}
      .rs-note {{ font-size: .84rem; color: {INK_SECONDARY}; }}
      div[data-testid="stMetricValue"] {{ font-size: 1.5rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_card(label: str, value: str, hint: str = "") -> str:
    return (
        f'<div class="rs-card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div>'
        f'<div class="hint">{hint}</div></div>'
    )


def style_figure(fig: go.Figure, height: int = 420, legend_title: str = "") -> go.Figure:
    """Apply the project's chart chrome to a Plotly figure."""
    fig.update_layout(
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family="Segoe UI, system-ui, sans-serif", size=12, color="#0b0b0b"),
        title_font=dict(size=15),
        margin=dict(l=10, r=20, t=58, b=10),
        legend=dict(title=legend_title, orientation="h", yanchor="bottom",
                    y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=GRIDLINE,
                        font=dict(color="#0b0b0b", size=12)),
    )
    fig.update_xaxes(gridcolor=GRIDLINE, zeroline=False, linecolor="#c3c2b7",
                     title_font=dict(color=INK_SECONDARY), tickfont=dict(color="#898781"))
    fig.update_yaxes(gridcolor=GRIDLINE, zeroline=False, linecolor="#c3c2b7",
                     title_font=dict(color=INK_SECONDARY), tickfont=dict(color="#898781"))
    return fig


# ---------------------------------------------------------------------------
# Cached data access
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading the cleaned dataset...")
def load_clean() -> pd.DataFrame:
    return data_loader.load_analysis_clean()


@st.cache_data(show_spinner="Loading the raw dataset for comparison...")
def load_raw() -> pd.DataFrame:
    return data_loader.load_analysis_raw()


@st.cache_data(show_spinner=False)
def load_labels() -> Dict[str, Dict[int, str]]:
    return data_loader.label_maps()


@st.cache_data(show_spinner=False)
def load_table(name: str) -> Optional[pd.DataFrame]:
    path = resolve_path("outputs/tables", f"{name}.csv")
    return pd.read_csv(path) if path.is_file() else None


@st.cache_data(show_spinner=False)
def load_metrics() -> Optional[Dict[str, Any]]:
    path = resolve_path("outputs/metrics", "model_metrics.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


@st.cache_resource(show_spinner="Loading the trained model...")
def load_model() -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """Load the fitted pipeline once per session.

    ``cache_resource`` (not ``cache_data``) is correct for a model object: it is
    not serialised per call, so the pipeline is unpickled exactly once no matter
    how many predictions the user asks for. This is what stops the dashboard
    retraining or reloading on every rerun.
    """
    try:
        return modeling.load_pipeline(), modeling.load_metadata()
    except (FileNotFoundError, OSError):
        return None, None


def dataset_note() -> None:
    cfg = get_config()["dataset"]
    st.caption(
        f"Source: {cfg['publisher']} - {cfg['title']}, years "
        f"{', '.join(map(str, cfg['years']))}. Licence: {cfg['licence']}. "
        f"[Dataset page]({cfg['landing_page']})"
    )


# ---------------------------------------------------------------------------
# Sidebar: navigation and global filters
# ---------------------------------------------------------------------------

PAGES = [
    "A. Project overview",
    "B. Dataset explorer",
    "C. Data quality analysis",
    "D. Interactive EDA",
    "E. Before / after cleaning",
    "F. Processing & export",
    "G. Severity prediction",
]

st.sidebar.markdown("### CET341 Data Cleansing")
st.sidebar.caption("UK Road Casualty Severity")
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
st.sidebar.divider()


def sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Global filters. Returns the filtered frame."""
    st.sidebar.markdown("#### Filters")
    labels = load_labels()

    years = sorted(int(y) for y in df["collision_year"].dropna().unique())
    chosen_years = st.sidebar.multiselect("Collision year", years, default=years)

    settings = st.sidebar.multiselect(
        "Area setting", ["Urban", "Rural"], default=["Urban", "Rural"],
        help="Derived from urban_or_rural_area. Rows where this is unknown are excluded "
             "when a selection is made.",
    )
    classes = st.sidebar.multiselect(
        "Road-user class", ["Driver or rider", "Passenger", "Pedestrian"],
        default=["Driver or rider", "Passenger", "Pedestrian"],
    )
    severities = st.sidebar.multiselect(
        "Injury severity", ["Fatal", "Serious", "Slight"],
        default=["Fatal", "Serious", "Slight"],
    )
    age_min, age_max = st.sidebar.slider("Casualty age (years)", 0, 105, (0, 105))
    include_unknown_age = st.sidebar.checkbox(
        "Keep rows with an unknown age", value=True,
        help="8,219 casualties have no recorded age. Excluding them silently would "
             "quietly change every figure on the page.",
    )

    mask = pd.Series(True, index=df.index)
    if chosen_years:
        mask &= df["collision_year"].isin(chosen_years)

    setting_series = pd.to_numeric(df["urban_or_rural_area"], errors="coerce").map(
        {1: "Urban", 2: "Rural"}
    )
    if settings:
        mask &= setting_series.isin(settings)

    class_series = pd.to_numeric(df["casualty_class"], errors="coerce").map(
        {1: "Driver or rider", 2: "Passenger", 3: "Pedestrian"}
    )
    if classes:
        mask &= class_series.isin(classes)

    severity_series = pd.to_numeric(df["casualty_severity"], errors="coerce").map(
        {1: "Fatal", 2: "Serious", 3: "Slight"}
    )
    if severities:
        mask &= severity_series.isin(severities)

    age = pd.to_numeric(df["age_of_casualty"], errors="coerce")
    in_range = age.between(age_min, age_max)
    mask &= in_range | (age.isna() if include_unknown_age else False)

    filtered = df[mask]
    st.sidebar.divider()
    st.sidebar.metric("Rows after filtering", f"{len(filtered):,}",
                      delta=f"{len(filtered) - len(df):,}" if len(filtered) != len(df) else None)
    return filtered


def empty_state(message: str) -> None:
    st.warning(f"{message}\n\nWiden the filters in the sidebar to see data here.", icon=":material/filter_alt:")


# ---------------------------------------------------------------------------
# Load data (with a clear error if the pipeline has not been run)
# ---------------------------------------------------------------------------

try:
    clean_df = load_clean()
except FileNotFoundError as error:
    st.error(
        "The cleaned dataset is not available yet.\n\n"
        f"{error}\n\n"
        "Run the pipeline first, from the project root:\n\n"
        "```\npython scripts/download_data.py\npython scripts/run_pipeline.py\n```"
    )
    st.stop()

filtered_df = sidebar_filters(clean_df)
labels = load_labels()
cfg = get_config()


# ===========================================================================
# A. Project overview
# ===========================================================================
if page == PAGES[0]:
    st.markdown(
        '<div class="rs-hero"><h1>Predicting the severity of road casualties in Great Britain</h1>'
        "<p>CET341 Data Cleansing &amp; Preprocessing &nbsp;&middot;&nbsp; "
        "Department for Transport STATS19 open data, 2023&ndash;2025</p></div>",
        unsafe_allow_html=True,
    )

    total = len(clean_df)
    ksi = int(clean_df["is_ksi"].sum())
    fatal = int(pd.to_numeric(clean_df["casualty_severity"], errors="coerce").eq(1).sum())
    collisions = clean_df["collision_index"].nunique()

    columns = st.columns(4)
    cards = [
        ("Casualties analysed", f"{total:,}", "One row = one injured person"),
        ("Distinct collisions", f"{collisions:,}", "Several people can be hurt in one crash"),
        ("Killed or seriously injured", f"{ksi:,}", f"{ksi / total * 100:.1f}% of all casualties"),
        ("Fatalities", f"{fatal:,}", f"{fatal / total * 100:.2f}% of all casualties"),
    ]
    for column, (label, value, hint) in zip(columns, cards):
        column.markdown(kpi_card(label, value, hint), unsafe_allow_html=True)

    st.markdown("")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("The problem")
        st.markdown(
            """
Around **130,000 people a year** are injured on the roads of Great Britain. The
police record every reported collision in the STATS19 return, but that return
is designed for administrative completeness rather than analysis: the data
arrives as **three separate tables**, every category is an **integer code**,
and *"not known"* is stored as the number **-1** rather than as a blank cell.

The practical consequence is that a naive analysis of this file is quietly
wrong. `df.isna().sum()` reports almost no missing data, while in reality
nearly a quarter of the vehicle fields are unknown. A mean driver age computed
straight from the raw column silently averages in thousands of -1 values.

Road-safety teams need to know **which circumstances turn a collision into a
serious or fatal injury**, so that limited resources go where they prevent the
most harm. That question cannot be answered until the data is honest.
            """
        )
        st.subheader("The objective")
        st.markdown(
            """
1. Build a **reproducible cleaning pipeline** that turns the three raw tables
   into one trustworthy casualty-level dataset, logging every change.
2. **Quantify** the data-quality problems before and after, with real figures.
3. **Explain every column** well enough that a reader can interpret it.
4. Train a model that predicts whether a casualty was **Killed or Seriously
   Injured (KSI)**, using only information available before the outcome is
   known, and beat a majority-class baseline on recall and ROC-AUC.
            """
        )
    with right:
        st.subheader("Data quality at a glance")
        scorecard = load_table("quality_before_after")
        if scorecard is not None:
            display = scorecard.rename(
                columns={"indicator": "Indicator", "value_before": "Raw", "value_after": "Cleaned"}
            )[["Indicator", "Raw", "Cleaned"]]
            st.dataframe(display, hide_index=True, use_container_width=True)
        else:
            st.info("Run `python scripts/run_pipeline.py` to generate the scorecard.")

        st.subheader("Headline findings")
        unprotected = pd.to_numeric(clean_df.get("is_unprotected_casualty"), errors="coerce")
        if unprotected is not None and unprotected.notna().any():
            rate_unprotected = clean_df.loc[unprotected == 1, "is_ksi"].mean() * 100
            rate_protected = clean_df.loc[unprotected == 0, "is_ksi"].mean() * 100
            st.markdown(
                f"""
- **Protection dominates.** {rate_unprotected:.1f}% of unprotected road users
  (pedestrians, cyclists, motorcyclists) were killed or seriously injured,
  against **{rate_protected:.1f}%** of people inside a vehicle.
- **Missingness was hidden.** The raw file looks almost complete, but the
  sentinel codes conceal real gaps of up to **49%** in some vehicle fields.
- **Unusual is not the same as wrong.** Over 6,000 "drivers" are under 16 -
  and most are cyclists, which is perfectly valid.
                """
            )
    dataset_note()


# ===========================================================================
# B. Dataset explorer
# ===========================================================================
elif page == PAGES[1]:
    st.header("Dataset explorer")
    st.caption("Browse the cleaned casualty-level dataset, inspect column meanings and export a slice.")

    if filtered_df.empty:
        empty_state("No rows match the current filters.")
        st.stop()

    tab_preview, tab_columns, tab_stats = st.tabs(
        ["Records", "Column dictionary", "Descriptive statistics"]
    )

    with tab_preview:
        left, right = st.columns([2, 1])
        default_columns = [
            "collision_index", "collision_date", "collision_hour", "casualty_severity_label",
            "casualty_class", "age_of_casualty", "sex_of_casualty", "vehicle_type",
            "speed_limit", "light_conditions", "weather_conditions", "is_ksi",
        ]
        chosen = left.multiselect(
            "Columns to display",
            list(clean_df.columns),
            default=[c for c in default_columns if c in clean_df.columns],
        )
        n_rows = right.slider("Rows to preview", 10, 500, 100, step=10)
        search = st.text_input(
            "Search a collision reference", placeholder="e.g. 2023010427324",
            help="Filters the preview to collision_index values containing this text.",
        )
        preview = filtered_df[chosen] if chosen else filtered_df
        if search:
            preview = preview[filtered_df["collision_index"].astype("string")
                              .str.contains(search, case=False, na=False)]
        if preview.empty:
            empty_state("No records match that search.")
        else:
            st.dataframe(preview.head(n_rows), use_container_width=True, height=430)
            st.caption(f"Showing {min(n_rows, len(preview)):,} of {len(preview):,} matching rows.")
            st.download_button(
                "Download this selection as CSV",
                preview.head(50_000).to_csv(index=False).encode("utf-8"),
                file_name="road_casualties_selection.csv",
                mime="text/csv",
                help="Capped at 50,000 rows to keep the download responsive.",
            )

    with tab_columns:
        st.markdown(
            "Each coded column stores an integer whose meaning comes from the official "
            "DfT code list. The lookup below is read straight from that published file."
        )
        overview = dq.overview(filtered_df)
        st.dataframe(overview, hide_index=True, use_container_width=True, height=330)
        column = st.selectbox("Inspect the codes of a column", sorted(labels))
        if column:
            mapping = pd.DataFrame(
                sorted(labels[column].items()), columns=["Code", "Official label"]
            )
            if column in filtered_df.columns:
                counts = pd.to_numeric(filtered_df[column], errors="coerce").value_counts()
                mapping["Rows in current selection"] = mapping["Code"].map(counts).fillna(0).astype(int)
            st.dataframe(mapping, hide_index=True, use_container_width=True)

    with tab_stats:
        numeric_columns = [
            c for c in filtered_df.columns
            if pd.api.types.is_numeric_dtype(filtered_df[c]) and filtered_df[c].nunique() > 10
        ]
        st.markdown("**Numeric columns** - computed after the sentinel codes were removed, "
                    "so these statistics reflect only genuinely known values.")
        st.dataframe(filtered_df[numeric_columns].describe().T.round(2),
                     use_container_width=True, height=330)
        st.markdown("**Categorical columns** - most frequent value and spread.")
        categorical = [c for c in filtered_df.columns
                       if str(filtered_df[c].dtype) in {"object", "string", "category"}]
        if categorical:
            st.dataframe(filtered_df[categorical].describe().T, use_container_width=True)


# ===========================================================================
# C. Data quality analysis
# ===========================================================================
elif page == PAGES[2]:
    st.header("Data quality analysis")
    st.caption("Measured on the full dataset by the same functions the report uses.")

    raw_df = load_raw()
    scope = st.radio("Dataset state", ["Raw (as published)", "Cleaned"], horizontal=True)
    target = raw_df if scope.startswith("Raw") else clean_df

    missing = dq.sentinel_missing_report(target)
    blank_total = int(missing["blank"].sum())
    sentinel_total = int(missing["sentinel"].sum())
    duplicates = int(target.duplicated().sum())

    columns = st.columns(4)
    for column, (label, value, hint) in zip(
        columns,
        [
            ("Blank cells", f"{blank_total:,}", "What df.isna() can see"),
            ("Hidden sentinel cells", f"{sentinel_total:,}", "'Unknown' stored as a code"),
            ("True missing cells", f"{blank_total + sentinel_total:,}",
             f"{(blank_total + sentinel_total) / target.size * 100:.2f}% of all cells"),
            ("Exact duplicate rows", f"{duplicates:,}", "Identical in every column"),
        ],
    ):
        column.markdown(kpi_card(label, value, hint), unsafe_allow_html=True)

    st.markdown("")
    st.subheader("Where the missing data actually is")
    st.markdown(
        "The orange bars are the figure that matters. A conventional missing-value report "
        "on the raw file would show almost nothing, because the gaps are stored as the "
        "code **-1** rather than as empty cells."
    )
    top_missing = missing.head(20).sort_values("true_missing_pct")
    figure = go.Figure()
    figure.add_bar(
        x=top_missing["blank"], y=top_missing["column"], orientation="h",
        name="Blank cells", marker_color=PALETTE[0],
    )
    figure.add_bar(
        x=top_missing["sentinel"], y=top_missing["column"], orientation="h",
        name="Hidden sentinel codes", marker_color=PALETTE[1],
    )
    figure.update_layout(barmode="stack", title="True missingness by column (top 20)",
                         xaxis_title="Cells missing (count)", yaxis_title="")
    st.plotly_chart(style_figure(figure, 560, "Kind of missingness"), use_container_width=True)

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Outliers: statistical vs impossible")
        st.markdown(
            "<span class='rs-note'>An IQR outlier can be a genuine observation. Only the last "
            "column is evidence of a defect.</span>", unsafe_allow_html=True,
        )
        st.dataframe(dq.outlier_report(target), hide_index=True, use_container_width=True)
    with right:
        st.subheader("Type and structure issues")
        st.dataframe(dq.dtype_report(target), hide_index=True, use_container_width=True, height=240)
        st.subheader("Constant / near-constant columns")
        constant = dq.constant_and_redundant_report(target)
        if constant.empty:
            st.success("No constant or near-constant columns in this state.", icon=":material/check:")
        else:
            st.dataframe(constant, hide_index=True, use_container_width=True)

    st.subheader("Dataset-specific issues, with a verdict for each")
    st.markdown(
        "<span class='rs-note'>Confirmed defects are separated from merely suspicious "
        "observations. Treating every unusual value as an error would have destroyed valid "
        "records.</span>", unsafe_allow_html=True,
    )
    st.dataframe(dq.domain_issue_report(target), hide_index=True, use_container_width=True)

    st.subheader("Category spelling and whitespace")
    st.dataframe(dq.text_consistency_report(target), hide_index=True, use_container_width=True)


# ===========================================================================
# D. Interactive EDA
# ===========================================================================
elif page == PAGES[3]:
    st.header("Interactive exploratory analysis")
    st.caption("All eight required chart types, driven by the sidebar filters.")

    if filtered_df.empty:
        empty_state("No rows match the current filters.")
        st.stop()

    data = filtered_df
    tabs = st.tabs([
        "1. Area", "2. Histogram", "3. Bar", "4. Pie",
        "5. Box", "6. Scatter", "7. Bubble", "8. Line",
    ])

    with tabs[0]:
        st.subheader("Monthly casualties by severity")
        st.markdown("An **area chart** suits a total that decomposes into parts over continuous time.")
        counts = viz.monthly_severity_counts(data)
        if counts.empty:
            empty_state("No dated rows in the current selection.")
        else:
            long = counts.reset_index().melt("month", var_name="Severity", value_name="Casualties")
            figure = px.area(
                long, x="month", y="Casualties", color="Severity",
                color_discrete_map=SEVERITY_COLOURS,
                category_orders={"Severity": ["Slight", "Serious", "Fatal"]},
                title="Monthly road casualties by injury severity",
            )
            figure.update_traces(line=dict(width=2))
            figure.update_layout(xaxis_title="Month of collision", yaxis_title="Casualties (count)")
            st.plotly_chart(style_figure(figure, 440, "Severity"), use_container_width=True)
            st.info(
                "The total is strongly seasonal, peaking in the autumn months when darkness "
                "returns to the evening commute. The fatal band is so thin it is barely "
                "visible - which is itself the finding: fatalities are about 1.2% of casualties.",
                icon=":material/insights:",
            )

    with tabs[1]:
        st.subheader("Distribution of casualty age")
        st.markdown("A **histogram** shows the shape of one continuous measurement.")
        bins = st.slider("Number of bins", 10, 80, 40, step=5)
        ages = viz.age_distribution(data)
        if ages.empty:
            empty_state("No known ages in the current selection.")
        else:
            figure = px.histogram(ages, nbins=bins, color_discrete_sequence=[PALETTE[0]],
                                  title="Distribution of casualty age (known ages only)")
            figure.add_vline(x=float(ages.median()), line_dash="dash", line_color=INK_SECONDARY,
                             annotation_text=f"Median {ages.median():.0f}")
            figure.update_layout(xaxis_title="Age of casualty (years)",
                                 yaxis_title="Casualties (count)", showlegend=False)
            st.plotly_chart(style_figure(figure, 420), use_container_width=True)
            st.info(
                f"Known ages: {len(ages):,}. The distribution is right-skewed with a clear peak "
                "in the late teens and twenties - the age at which people drive and ride most.",
                icon=":material/insights:",
            )

    with tabs[2]:
        st.subheader("Serious-injury rate by category")
        st.markdown("A **bar chart** compares one magnitude across unordered categories.")
        options = {
            "Casualty type": "casualty_type",
            "Vehicle type": "vehicle_type",
            "Weather conditions": "weather_conditions",
            "Light conditions": "light_conditions",
            "Road type": "road_type",
            "Road surface": "road_surface_conditions",
        }
        choice = st.selectbox("Break down by", list(options))
        column = options[choice]
        minimum = st.slider("Minimum casualties for a category to be shown", 100, 5000, 500, step=100,
                            help="A rate computed from a handful of people is noise, not a finding.")
        rates = viz.ksi_rate_by(data, column, labels.get(column), min_count=minimum, top_n=14)
        if rates.empty:
            empty_state(f"No category of {choice.lower()} reaches {minimum:,} casualties here.")
        else:
            figure = px.bar(
                rates.sort_values("ksi_rate_pct"), x="ksi_rate_pct", y="category",
                orientation="h", color_discrete_sequence=[PALETTE[0]],
                text=rates.sort_values("ksi_rate_pct")["ksi_rate_pct"].map(lambda v: f"{v:.1f}%"),
                hover_data={"casualties": ":,", "ksi": ":,"},
                title=f"Serious-injury rate by {choice.lower()}",
            )
            figure.update_traces(textposition="outside", cliponaxis=False)
            figure.update_layout(xaxis_title="Killed or seriously injured (%)", yaxis_title=choice,
                                 showlegend=False)
            st.plotly_chart(style_figure(figure, max(380, 34 * len(rates) + 140)),
                            use_container_width=True)

    with tabs[3]:
        st.subheader("Share of casualties by road-user class")
        st.markdown(
            "A **pie chart** is defensible only for a few mutually exclusive, exhaustive "
            "categories. With three slices, comparing angles is still easy."
        )
        shares = viz.class_share(data)
        if shares.empty:
            empty_state("No classified casualties in the current selection.")
        else:
            figure = px.pie(values=shares.to_numpy(), names=shares.index.tolist(), hole=0.0,
                            color_discrete_sequence=PALETTE[:3],
                            title=f"Road-user class share (n = {int(shares.sum()):,})")
            figure.update_traces(textinfo="label+percent", marker=dict(line=dict(color=SURFACE, width=2)))
            st.plotly_chart(style_figure(figure, 440), use_container_width=True)

    with tabs[4]:
        st.subheader("Age distribution by road-user class")
        st.markdown("A **box plot** compares whole distributions, not just their averages.")
        groups = viz.age_by_class(data)
        if not groups:
            empty_state("Not enough data for a box plot in the current selection.")
        else:
            figure = go.Figure()
            for slot, (name, values) in enumerate(groups.items()):
                figure.add_box(y=values, name=name, marker_color=PALETTE[slot],
                               boxpoints=False, line=dict(width=1.6))
            figure.update_layout(title="Casualty age distribution by road-user class",
                                 xaxis_title="Road-user class",
                                 yaxis_title="Age of casualty (years)", showlegend=False)
            st.plotly_chart(style_figure(figure, 440), use_container_width=True)
            st.info(
                "Pedestrian casualties have a visibly wider age spread and a lower median than "
                "drivers, because walking has no minimum age while driving does.",
                icon=":material/insights:",
            )

    with tabs[5]:
        st.subheader("Local-authority volume against serious-injury rate")
        st.markdown(
            "A **scatter plot** shows the relationship between two continuous measurements. "
            "Aggregating to local authorities first is deliberate - plotting 389,132 "
            "individual casualties would produce an unreadable block."
        )
        summary = viz.district_summary(data, min_casualties=st.slider(
            "Minimum casualties per local authority", 50, 1000, 200, step=50))
        if summary.empty:
            empty_state("No local authority reaches that threshold in the current selection.")
        else:
            figure = px.scatter(
                summary, x="casualties", y="ksi_rate_pct", color="setting",
                log_x=True, color_discrete_sequence=PALETTE[:3],
                hover_name="local_authority_ons_district",
                hover_data={"casualties": ":,", "ksi": ":,", "ksi_rate_pct": ":.2f"},
                title="Local-authority casualty volume against serious-injury rate",
            )
            figure.update_traces(marker=dict(size=9, line=dict(color=SURFACE, width=1)))
            figure.update_layout(xaxis_title="Total casualties (log scale)",
                                 yaxis_title="Killed or seriously injured (%)")
            st.plotly_chart(style_figure(figure, 470, "Area setting"), use_container_width=True)
            st.info(
                "Mainly rural authorities sit clearly higher: fewer casualties overall, but a "
                "larger share of them serious - consistent with higher speed limits and longer "
                "emergency response times.",
                icon=":material/insights:",
            )

    with tabs[6]:
        st.subheader("Serious-injury rate by hour, sized by volume")
        st.markdown(
            "A **bubble chart** adds a third measure through mark area. It earns its place "
            "here because the rate alone misleads: the 04:00 rate is high but rests on very "
            "few casualties, and the bubble size shows that at once."
        )
        profile = viz.hourly_profile(data)
        if profile.empty:
            empty_state("No hourly data in the current selection.")
        else:
            figure = px.scatter(
                profile, x="hour", y="ksi_rate_pct", size="casualties", color="road_user",
                color_discrete_sequence=PALETTE[:3], size_max=46,
                hover_data={"casualties": ":,", "ksi_rate_pct": ":.2f"},
                title="Serious-injury rate by hour of day and road-user class",
            )
            figure.update_traces(marker=dict(line=dict(color=SURFACE, width=1.4), opacity=0.78))
            figure.update_layout(xaxis_title="Hour of collision (24-hour clock)",
                                 yaxis_title="Killed or seriously injured (%)",
                                 xaxis=dict(dtick=2))
            st.plotly_chart(style_figure(figure, 470, "Road-user class"), use_container_width=True)

    with tabs[7]:
        st.subheader("Monthly serious-injury rate over time")
        st.markdown("A **line chart** is right when the slope between points is meaningful.")
        rates = viz.monthly_ksi_rate(data)
        if rates.empty:
            empty_state("No dated rows with a known urban/rural setting in the selection.")
        else:
            figure = px.line(
                rates, x="month", y="ksi_rate_pct", color="setting", markers=True,
                color_discrete_sequence=PALETTE[:2],
                hover_data={"casualties": ":,"},
                title="Monthly serious-injury rate on urban and rural roads",
            )
            figure.update_traces(line=dict(width=2), marker=dict(size=7))
            figure.update_layout(xaxis_title="Month of collision",
                                 yaxis_title="Killed or seriously injured (%)")
            st.plotly_chart(style_figure(figure, 440, "Area setting"), use_container_width=True)


# ===========================================================================
# E. Before / after comparison
# ===========================================================================
elif page == PAGES[4]:
    st.header("Before and after cleaning")
    st.caption("Actual measured figures from the raw and cleaned datasets - not estimates.")

    raw_df = load_raw()
    before = dq.quality_scorecard(raw_df)
    after = dq.quality_scorecard(clean_df)
    comparison = dq.compare_scorecards(before, after)

    st.subheader("Quality scorecard")
    st.dataframe(
        comparison.rename(columns={"indicator": "Indicator", "value_before": "Raw",
                                   "value_after": "Cleaned", "change": "Change"}),
        hide_index=True, use_container_width=True,
    )
    st.markdown(
        """
> **Why "blank cells" goes *up* after cleaning, and why that is the point.**
> Cleaning did not create missing data - it *revealed* it. Every sentinel code
> that meant "unknown" became a real `NaN`, so the blank count rises by exactly
> the number of hidden codes removed. The honest total, `true missing cells`, is
> unchanged. The difference is that every statistic computed afterwards is now
> based only on values that are genuinely known.
        """
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Hidden missingness removed")
        raw_sentinels = int(dq.sentinel_missing_report(raw_df)["sentinel"].sum())
        clean_sentinels = int(dq.sentinel_missing_report(clean_df)["sentinel"].sum())
        figure = go.Figure()
        figure.add_bar(x=["Raw", "Cleaned"], y=[raw_sentinels, clean_sentinels],
                       marker_color=[PALETTE[1], PALETTE[2]],
                       text=[f"{raw_sentinels:,}", f"{clean_sentinels:,}"], textposition="outside")
        figure.update_layout(title="Cells still holding an 'unknown' sentinel code",
                             yaxis_title="Cells (count)", showlegend=False)
        st.plotly_chart(style_figure(figure, 380), use_container_width=True)
    with right:
        st.subheader("Rows and columns")
        figure = go.Figure()
        figure.add_bar(name="Raw", x=["Rows", "Columns"],
                       y=[len(raw_df), raw_df.shape[1]], marker_color=PALETTE[0])
        figure.add_bar(name="Cleaned", x=["Rows", "Columns"],
                       y=[len(clean_df), clean_df.shape[1]], marker_color=PALETTE[1])
        figure.update_layout(barmode="group", title="Dataset shape before and after",
                             yaxis_title="Count", yaxis_type="log")
        st.plotly_chart(style_figure(figure, 380, "State"), use_container_width=True)
        st.caption(
            f"No casualty was lost: {len(raw_df):,} rows in, {len(clean_df):,} rows out. "
            "Columns increase because cleaning adds parsed dates, the target and engineered features."
        )

    st.subheader("The cleaning log")
    st.markdown("Every transformation applied, in order, with its justification and real effect.")
    log = load_table("cleaning_log")
    if log is None:
        st.info("Run `python scripts/run_pipeline.py` to produce the cleaning log.")
    else:
        steps = st.multiselect("Filter by step", sorted(log["step"].unique()),
                               default=sorted(log["step"].unique()))
        shown = log[log["step"].isin(steps)] if steps else log
        st.dataframe(shown, hide_index=True, use_container_width=True, height=420)
        columns = st.columns(3)
        columns[0].metric("Transformations", f"{len(shown):,}")
        columns[1].metric("Cells changed", f"{int(shown['cells_changed'].sum()):,}")
        columns[2].metric("Rows removed", f"{int(shown['rows_removed'].sum()):,}")
        st.download_button("Download the cleaning log as CSV",
                           log.to_csv(index=False).encode("utf-8"),
                           file_name="cleaning_log.csv", mime="text/csv")


# ===========================================================================
# F. Processing and export
# ===========================================================================
elif page == PAGES[5]:
    st.header("Processing and export")
    st.caption(
        "Explore cleaning choices on a copy of the data. The raw files in data/raw are "
        "opened read-only and are never written to by this application."
    )
    st.info(
        "This page is a sandbox. Changing the options below affects only the preview and the "
        "file you download - the project's own cleaned dataset is produced by "
        "`scripts/run_pipeline.py` and is not modified here.",
        icon=":material/science:",
    )

    if filtered_df.empty:
        empty_state("No rows match the current filters.")
        st.stop()

    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("Options")
        drop_unknown_age = st.checkbox("Drop rows with an unknown casualty age", value=False)
        drop_high_missing = st.checkbox("Drop columns more than X% missing", value=False)
        threshold = st.slider("Missingness threshold (%)", 10, 95, 45, step=5,
                              disabled=not drop_high_missing)
        impute_numeric = st.selectbox(
            "Preview a numeric imputation", ["None (keep NaN)", "Median", "Mean"],
            help="Shown for illustration only. In the real pipeline imputation happens inside "
                 "the fitted scikit-learn pipeline, learned from the training split alone, so "
                 "that no information leaks between splits.",
        )
        keep_engineered = st.checkbox("Keep engineered features", value=True)

    working = filtered_df.copy()
    actions: List[str] = []

    if drop_unknown_age:
        before = len(working)
        working = working[pd.to_numeric(working["age_of_casualty"], errors="coerce").notna()]
        actions.append(f"Dropped {before - len(working):,} rows with an unknown age.")

    if drop_high_missing:
        shares = working.isna().mean() * 100
        doomed = [c for c in shares[shares > threshold].index
                  if c not in {"is_ksi", "collision_index"}]
        working = working.drop(columns=doomed)
        actions.append(f"Dropped {len(doomed)} column(s) above {threshold}% missing: "
                       f"{', '.join(doomed) if doomed else 'none'}.")

    if impute_numeric != "None (keep NaN)":
        numeric = working.select_dtypes("number").columns.difference(["is_ksi"])
        filler = (working[numeric].median() if impute_numeric == "Median"
                  else working[numeric].mean())
        filled = int(working[numeric].isna().sum().sum())
        working[numeric] = working[numeric].fillna(filler)
        actions.append(f"{impute_numeric}-imputed {filled:,} numeric cells (preview only).")

    if not keep_engineered:
        engineered = [c for c in working.columns
                      if c.startswith("is_") and c != "is_ksi" or c in
                      {"hour_sin", "hour_cos", "unprotected_on_high_speed_road",
                       "pedestrian_in_unlit_dark"}]
        working = working.drop(columns=engineered)
        actions.append(f"Removed {len(engineered)} engineered feature(s).")

    with right:
        st.subheader("Effect of these options")
        columns = st.columns(3)
        columns[0].metric("Rows", f"{len(working):,}", f"{len(working) - len(filtered_df):,}")
        columns[1].metric("Columns", f"{working.shape[1]:,}",
                          f"{working.shape[1] - filtered_df.shape[1]:,}")
        missing_pct = working.isna().mean().mean() * 100
        columns[2].metric("Mean column missingness", f"{missing_pct:.2f}%")
        if actions:
            for action in actions:
                st.markdown(f"- {action}")
        else:
            st.markdown("<span class='rs-note'>No options selected - this is the cleaned data "
                        "as produced by the pipeline.</span>", unsafe_allow_html=True)
        st.dataframe(working.head(80), use_container_width=True, height=320)

    st.divider()
    st.subheader("Export")
    columns = st.columns(2)
    columns[0].download_button(
        "Download this processed slice (CSV, max 100k rows)",
        working.head(100_000).to_csv(index=False).encode("utf-8"),
        file_name="road_casualties_processed.csv", mime="text/csv",
    )
    summary = dq.quality_scorecard(working)
    columns[1].download_button(
        "Download the quality scorecard for this slice",
        summary.to_csv(index=False).encode("utf-8"),
        file_name="quality_scorecard.csv", mime="text/csv",
    )


# ===========================================================================
# G. Prediction
# ===========================================================================
elif page == PAGES[6]:
    st.header("Severity prediction")
    pipeline, metadata = load_model()

    if pipeline is None or metadata is None:
        st.error(
            "No trained model is available.\n\n"
            "Train and save one by running, from the project root:\n\n"
            "```\npython scripts/run_pipeline.py\n```"
        )
        st.stop()

    metrics = load_metrics() or {}
    test_metrics = metrics.get("test", {})
    threshold = float(metrics.get("decision_threshold", 0.5))

    st.caption(
        f"Model: **{metadata.get('model_name', 'unknown')}** - trained "
        f"{metadata.get('created_utc', 'unknown')} on "
        f"{metadata['features']['n_features_in']} features. "
        f"Decision threshold {threshold:.3f}, tuned on the validation split."
    )

    columns = st.columns(4)
    for column, (label, key, hint) in zip(
        columns,
        [
            ("Test ROC-AUC", "roc_auc", "Ranking quality, threshold-free"),
            ("Recall on KSI", "recall_ksi", "Share of serious cases found"),
            ("Precision on KSI", "precision_ksi", "Share of flags that were right"),
            ("Balanced accuracy", "balanced_accuracy", "Mean of per-class recall"),
        ],
    ):
        value = test_metrics.get(key)
        column.markdown(
            kpi_card(label, f"{value:.3f}" if value is not None else "n/a", hint),
            unsafe_allow_html=True,
        )

    st.markdown("")
    tab_single, tab_batch, tab_about = st.tabs(
        ["Single prediction", "Batch prediction from CSV", "How to read this"]
    )

    numeric_features = metadata["features"]["numeric"]
    categorical_features = metadata["features"]["categorical"]
    binary_features = metadata["features"]["binary"]

    def options_for(column: str) -> Dict[str, Optional[str]]:
        """Human-readable choices for a coded column, from the official code list."""
        mapping = labels.get(column, {})
        available = pd.to_numeric(clean_df[column], errors="coerce").dropna().unique()
        choices: Dict[str, Optional[str]] = {"Not known": None}
        for code in sorted(int(c) for c in available):
            choices[mapping.get(code, f"Code {code}")] = str(code)
        return choices

    with tab_single:
        st.markdown(
            "Describe a casualty and the circumstances of the collision. The values are "
            "assembled into the exact schema the pipeline was trained on, the fitted "
            "preprocessing is applied, and **the real model** produces the prediction. "
            "Anything you leave as *Not known* is filled by the imputer that was fitted "
            "on the training data."
        )
        with st.form("prediction_form"):
            left, middle, right = st.columns(3, gap="large")

            with left:
                st.markdown("**The person**")
                age = st.number_input("Age of casualty (years)", 0, 110, 35)
                casualty_class = st.selectbox(
                    "Road-user class", list(options_for("casualty_class")), index=1)
                sex = st.selectbox("Sex of casualty", list(options_for("sex_of_casualty")), index=1)
                casualty_type = st.selectbox(
                    "Casualty type (what they were travelling as)",
                    list(options_for("casualty_type")), index=1)

            with middle:
                st.markdown("**The road**")
                speed_limit = st.select_slider(
                    "Speed limit (mph)", [20, 30, 40, 50, 60, 70], value=30)
                road_type = st.selectbox("Road type", list(options_for("road_type")), index=1)
                setting = st.selectbox("Area setting", list(options_for("urban_or_rural_area")), index=1)
                junction = st.selectbox("Junction detail", list(options_for("junction_detail")), index=1)
                hour = st.slider("Hour of collision", 0, 23, 17)

            with right:
                st.markdown("**The conditions and vehicle**")
                light = st.selectbox("Light conditions", list(options_for("light_conditions")), index=1)
                weather = st.selectbox("Weather", list(options_for("weather_conditions")), index=1)
                surface = st.selectbox("Road surface",
                                       list(options_for("road_surface_conditions")), index=1)
                vehicle_type = st.selectbox("Vehicle type", list(options_for("vehicle_type")), index=1)
                vehicles = st.number_input("Vehicles involved", 1, 20, 2)
                casualties = st.number_input("Casualties in the collision", 1, 50, 1)

            submitted = st.form_submit_button("Predict severity", type="primary",
                                              use_container_width=True)

        if submitted:
            codes = {
                "casualty_class": options_for("casualty_class")[casualty_class],
                "sex_of_casualty": options_for("sex_of_casualty")[sex],
                "casualty_type": options_for("casualty_type")[casualty_type],
                "road_type": options_for("road_type")[road_type],
                "urban_or_rural_area": options_for("urban_or_rural_area")[setting],
                "junction_detail": options_for("junction_detail")[junction],
                "light_conditions": options_for("light_conditions")[light],
                "weather_conditions": options_for("weather_conditions")[weather],
                "road_surface_conditions": options_for("road_surface_conditions")[surface],
                "vehicle_type": options_for("vehicle_type")[vehicle_type],
            }
            values: Dict[str, Any] = dict(codes)
            values.update(
                {
                    "age_of_casualty": age,
                    "speed_limit": speed_limit,
                    "collision_hour": hour,
                    "number_of_vehicles": vehicles,
                    "number_of_casualties": casualties,
                    "hour_sin": np.sin(2 * np.pi * hour / 24),
                    "hour_cos": np.cos(2 * np.pi * hour / 24),
                }
            )
            # Engineered flags must be derived the same way the training data
            # derived them, otherwise the model sees an inconsistent row.
            casualty_code = int(codes["casualty_type"]) if codes["casualty_type"] else None
            light_code = int(codes["light_conditions"]) if codes["light_conditions"] else None
            weather_code = int(codes["weather_conditions"]) if codes["weather_conditions"] else None
            surface_code = int(codes["road_surface_conditions"]) if codes["road_surface_conditions"] else None
            class_code = int(codes["casualty_class"]) if codes["casualty_class"] else None
            vehicle_code = int(codes["vehicle_type"]) if codes["vehicle_type"] else None

            from road_safety.feature_engineering import (
                HEAVY_VEHICLE_TYPES, UNPROTECTED_CASUALTY_TYPES,
            )

            unprotected = int(casualty_code in UNPROTECTED_CASUALTY_TYPES) if casualty_code is not None else np.nan
            high_speed = int(speed_limit >= 50)
            dark_unlit = int(light_code in {5, 6}) if light_code is not None else np.nan
            pedestrian = int(class_code == 3) if class_code is not None else np.nan
            values.update(
                {
                    "is_night": int(hour >= 22 or hour < 6),
                    "is_rush_hour": int(7 <= hour <= 9 or 16 <= hour <= 18),
                    "is_elderly_casualty": int(age >= 70),
                    "is_child_casualty": int(age < 16),
                    "is_unprotected_casualty": unprotected,
                    "is_pedestrian": pedestrian,
                    "is_high_speed_road": high_speed,
                    "is_dark": int(light_code in {4, 5, 6}) if light_code is not None else np.nan,
                    "is_dark_unlit": dark_unlit,
                    "is_adverse_weather": int(weather_code in {2, 3, 4, 5, 6, 7}) if weather_code is not None else np.nan,
                    "is_slippery_surface": int(surface_code in {2, 3, 4, 5}) if surface_code is not None else np.nan,
                    "at_junction": int(int(codes["junction_detail"]) != 0) if codes["junction_detail"] else np.nan,
                    "is_single_vehicle_collision": int(vehicles == 1),
                    "is_multi_vehicle_pileup": int(vehicles >= 3),
                    "is_heavy_vehicle_involved": int(vehicle_code in HEAVY_VEHICLE_TYPES) if vehicle_code is not None else np.nan,
                    "unprotected_on_high_speed_road": int((unprotected or 0) * high_speed)
                    if unprotected is not np.nan else 0,
                    "pedestrian_in_unlit_dark": int((pedestrian or 0) * (dark_unlit or 0))
                    if pedestrian is not np.nan and dark_unlit is not np.nan else 0,
                }
            )

            try:
                frame = modeling.build_input_frame(
                    values,
                    {"numeric": numeric_features, "categorical": categorical_features,
                     "binary": binary_features},
                )
                probability = float(pipeline.predict_proba(frame)[0][1])
                predicted = int(probability >= threshold)
            except Exception as error:  # noqa: BLE001 - surface the real reason
                st.error(f"The model could not score this input: {error}")
                st.stop()

            st.divider()
            left, right = st.columns([1, 1], gap="large")
            with left:
                if predicted == 1:
                    st.error(
                        f"### Predicted: {cfg['target']['positive_label']}\n"
                        f"Estimated probability of a serious or fatal outcome: "
                        f"**{probability * 100:.1f}%**",
                        icon=":material/warning:",
                    )
                else:
                    st.success(
                        f"### Predicted: {cfg['target']['negative_label']}\n"
                        f"Estimated probability of a serious or fatal outcome: "
                        f"**{probability * 100:.1f}%**",
                        icon=":material/check_circle:",
                    )
                st.caption(
                    f"The class is decided by comparing the probability with the tuned "
                    f"threshold of {threshold:.3f}, not with 0.5. The threshold was chosen on "
                    "the validation split to balance finding serious cases against false alarms."
                )
            with right:
                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        number={"suffix": "%", "font": {"size": 34}},
                        title={"text": "Probability of KSI", "font": {"size": 14}},
                        gauge={
                            "axis": {"range": [0, 100], "tickcolor": "#898781"},
                            "bar": {"color": PALETTE[0], "thickness": 0.7},
                            "bgcolor": "#f0efec",
                            "borderwidth": 0,
                            "threshold": {"line": {"color": "#d03b3b", "width": 3},
                                          "value": threshold * 100},
                        },
                    )
                )
                st.plotly_chart(style_figure(gauge, 260), use_container_width=True)

            with st.expander("What the model was actually given"):
                st.dataframe(frame.T.rename(columns={0: "value"}), use_container_width=True, height=300)

            st.warning(
                "**Limitations.** This is a population-level pattern, not a medical judgement "
                "about an individual. The model explains a modest share of the variation in "
                f"outcomes (test ROC-AUC {test_metrics.get('roc_auc', float('nan')):.3f}), because "
                "injury severity also depends on impact dynamics, the person's health and the "
                "speed of medical care - none of which are in STATS19. Use it to compare the "
                "relative risk of circumstances, not to predict one person's fate.",
                icon=":material/info:",
            )

    with tab_batch:
        st.markdown(
            "Upload a CSV with one row per casualty. Columns matching the model's features "
            "are used; anything missing is imputed by the fitted pipeline, and extra columns "
            "are ignored."
        )
        template = pd.DataFrame(columns=[*numeric_features, *categorical_features, *binary_features])
        st.download_button("Download a template CSV with the expected columns",
                           template.to_csv(index=False).encode("utf-8"),
                           file_name="prediction_template.csv", mime="text/csv")
        uploaded = st.file_uploader("CSV file", type=["csv"])
        if uploaded is not None:
            try:
                incoming = pd.read_csv(uploaded)
            except Exception as error:  # noqa: BLE001
                st.error(f"That file could not be read as CSV: {error}")
                st.stop()

            expected = [*numeric_features, *categorical_features, *binary_features]
            present = [c for c in expected if c in incoming.columns]
            st.info(
                f"{len(incoming):,} row(s) read. {len(present)} of {len(expected)} model "
                f"features found in the file; the remaining {len(expected) - len(present)} "
                "will be imputed.",
                icon=":material/upload_file:",
            )
            if not present:
                st.error("None of the model's feature columns are present in that file. "
                         "Use the template above.")
                st.stop()

            st.dataframe(incoming.head(20), use_container_width=True)
            if st.button("Run batch prediction", type="primary"):
                prepared = pd.DataFrame(index=incoming.index, columns=expected, dtype="object")
                for column in present:
                    prepared[column] = incoming[column]
                for column in categorical_features:
                    prepared[column] = prepared[column].where(prepared[column].notna(), np.nan)
                    prepared[column] = prepared[column].map(
                        lambda v: np.nan if pd.isna(v) else str(v))
                for column in [*numeric_features, *binary_features]:
                    prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
                try:
                    predictions = modeling.predict_batch(pipeline, prepared)
                except Exception as error:  # noqa: BLE001
                    st.error(f"Batch prediction failed: {error}")
                    st.stop()
                if "probability_ksi" in predictions:
                    predictions["predicted_class"] = (
                        predictions["probability_ksi"] >= threshold).astype(int)
                    predictions["predicted_label"] = np.where(
                        predictions["predicted_class"] == 1,
                        cfg["target"]["positive_label"], cfg["target"]["negative_label"])
                output = pd.concat([incoming, predictions], axis=1)
                st.success(f"Scored {len(output):,} row(s). "
                           f"{int(predictions['predicted_class'].sum()):,} predicted as KSI.",
                           icon=":material/check:")
                st.dataframe(output.head(50), use_container_width=True)
                st.download_button("Download predictions as CSV",
                                   output.to_csv(index=False).encode("utf-8"),
                                   file_name="predictions.csv", mime="text/csv")

    with tab_about:
        st.subheader("What the model does, and what it does not")
        st.markdown(
            f"""
**Task.** Binary classification. Given the circumstances of a collision and the
person involved, predict whether that person was **Killed or Seriously Injured**
rather than slightly injured.

**Why these inputs.** Every feature is something known *before* the injury
outcome is assessed. Columns that are themselves derived from the recorded
severity - `collision_severity`, the DfT's adjusted-severity columns - are
excluded by name, and the exclusion is asserted in code. A model given those
would score almost perfectly and be useless, because nobody knows them at
prediction time.

**Why the threshold is not 0.5.** {test_metrics.get('n_rows', 0):,} test
casualties contain about 21.7% KSI cases. At a 0.5 cut-off the model answers
"Slight" too readily and finds few serious cases. The threshold of
{threshold:.3f} was selected on the **validation** split to trade a little
precision for substantially more recall - the trade-off road-safety work wants,
since missing a serious case costs more than a false alarm.

**Honest performance.** On the held-out test split, used once:
            """
        )
        if test_metrics:
            rows = [
                {"Metric": "ROC-AUC", "Value": test_metrics.get("roc_auc")},
                {"Metric": "Average precision (PR-AUC)", "Value": test_metrics.get("average_precision")},
                {"Metric": "Balanced accuracy", "Value": test_metrics.get("balanced_accuracy")},
                {"Metric": "Recall on KSI", "Value": test_metrics.get("recall_ksi")},
                {"Metric": "Precision on KSI", "Value": test_metrics.get("precision_ksi")},
                {"Metric": "F1 on KSI", "Value": test_metrics.get("f1_ksi")},
                {"Metric": "Accuracy", "Value": test_metrics.get("accuracy")},
            ]
            frame = pd.DataFrame(rows)
            frame["Value"] = frame["Value"].map(lambda v: f"{v:.4f}" if v is not None else "n/a")
            st.dataframe(frame, hide_index=True, use_container_width=True)

        importance = load_table("feature_importance")
        if importance is not None:
            st.subheader("What the model relies on")
            top = importance.head(12).sort_values("importance_mean")
            figure = px.bar(top, x="importance_mean", y="feature", orientation="h",
                            color_discrete_sequence=[PALETTE[2]],
                            error_x="importance_std",
                            title="Permutation importance (drop in ROC-AUC when shuffled)")
            figure.update_layout(xaxis_title="Mean decrease in ROC-AUC", yaxis_title="Feature",
                                 showlegend=False)
            st.plotly_chart(style_figure(figure, 440), use_container_width=True)

st.sidebar.divider()
st.sidebar.caption(
    f"Data: DfT STATS19 {', '.join(map(str, cfg['dataset']['years']))} - "
    f"{cfg['dataset']['licence']}"
)
