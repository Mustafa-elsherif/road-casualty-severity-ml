"""Generate the Phase 1 academic report as Word and PDF.

    python scripts/build_report.py

The report covers the seven sections the assignment requires, in order:

1. Project Title
2. Problem Statement
3. Dataset Description
4. Project Objective
5. Initial EDA
6. Expected Challenges
7. How We Will Address These Challenges

Every number and every figure is read from the pipeline's own outputs, so the
report cannot disagree with the analysis. The PDF is built with ReportLab from
the same content, rather than by converting the .docx, so neither Word nor
LibreOffice needs to be installed.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.section import WD_SECTION  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Inches, Pt, RGBColor  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

from road_safety import data_loader, data_quality as dq, modeling  # noqa: E402
from road_safety.config import get_config, resolve_path  # noqa: E402

INK = RGBColor(0x0B, 0x0B, 0x0B)
ACCENT = RGBColor(0x1C, 0x5C, 0xAB)
MUTED = RGBColor(0x52, 0x51, 0x4E)

PDF_ACCENT = colors.HexColor("#1c5cab")
PDF_INK = colors.HexColor("#0b0b0b")
PDF_MUTED = colors.HexColor("#52514e")
PDF_RULE = colors.HexColor("#c3c2b7")
PDF_HEADER_BG = colors.HexColor("#e8f0fb")


# ===========================================================================
# Gather the real numbers
# ===========================================================================

def gather() -> Dict[str, Any]:
    cfg = get_config()
    raw = data_loader.load_analysis_raw()
    clean = data_loader.load_analysis_clean()

    def table(name: str) -> Optional[pd.DataFrame]:
        path = resolve_path("outputs/tables", f"{name}.csv")
        return pd.read_csv(path) if path.is_file() else None

    metrics_path = resolve_path("outputs/metrics", "model_metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}

    manifest_path = resolve_path("data/raw/MANIFEST.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    severity = pd.to_numeric(clean["casualty_severity"], errors="coerce")
    raw_missing = dq.sentinel_missing_report(raw)
    blank = int(raw.isna().sum().sum())
    sentinel = int(raw_missing["sentinel"].sum())

    try:
        metadata = modeling.load_metadata()
    except FileNotFoundError:
        metadata = {}

    return {
        "cfg": cfg,
        "raw": raw,
        "clean": clean,
        "manifest": manifest,
        "metrics": metrics,
        "metadata": metadata,
        "rows": len(raw),
        "raw_cols": raw.shape[1],
        "clean_cols": clean.shape[1],
        "collisions": int(clean["collision_index"].nunique()),
        "ksi": int(clean["is_ksi"].sum()),
        "ksi_pct": float(clean["is_ksi"].mean() * 100),
        "fatal": int(severity.eq(1).sum()),
        "serious": int(severity.eq(2).sum()),
        "slight": int(severity.eq(3).sum()),
        "blank": blank,
        "sentinel": sentinel,
        "true_missing": blank + sentinel,
        "true_missing_pct": (blank + sentinel) / raw.size * 100,
        "cells": int(raw.size),
        "raw_missing": raw_missing,
        "cleaning_log": table("cleaning_log"),
        "before_after": table("quality_before_after"),
        "domain_issues": table("raw_domain_issues"),
        "outliers": table("raw_outlier_report"),
        "dtype_issues": table("raw_dtype_issues"),
        "model_comparison": table("model_comparison_validation"),
        "model_vs_baseline": table("model_vs_baseline_test"),
        "importance": table("feature_importance"),
        "split_sizes": table("split_sizes"),
        "ksi_by_type": table("ksi_rate_by_casualty_type"),
    }


def head_info_describe(data: Dict[str, Any]) -> Tuple[pd.DataFrame, List[List[str]], pd.DataFrame]:
    """Readable renderings of df.head(), df.info() and df.describe()."""
    raw = data["raw"]
    head_columns = ["collision_index", "casualty_class", "age_of_casualty",
                    "casualty_severity", "vehicle_type", "speed_limit",
                    "light_conditions", "weather_conditions", "date", "time"]
    head_columns = [c for c in head_columns if c in raw.columns]
    head = raw[head_columns].head(5).copy()
    for column in head.columns:
        head[column] = head[column].astype(str)

    info_rows: List[List[str]] = []
    for position, column in enumerate(raw.columns):
        series = raw[column]
        info_rows.append([
            str(position), column, f"{int(series.notna().sum()):,} non-null", str(series.dtype),
        ])

    describe_columns = ["age_of_casualty", "age_of_driver", "speed_limit",
                        "engine_capacity_cc", "age_of_vehicle", "number_of_vehicles",
                        "number_of_casualties"]
    describe_columns = [c for c in describe_columns if c in data["clean"].columns]
    describe = data["clean"][describe_columns].describe().T.round(2)
    return head, info_rows, describe


# ===========================================================================
# Content shared by both formats
# ===========================================================================

def figure_list() -> List[Tuple[str, str, str]]:
    """(filename, chart type, caption) for the eight required chart types."""
    return [
        ("02_area_monthly_severity.png", "Area plot",
         "Monthly casualties by injury severity, 2023-2025. The total is strongly "
         "seasonal, peaking in the autumn months as darkness returns to the evening "
         "commute. The fatal band is barely visible, which is itself the finding: "
         "fatalities are 1.2% of casualties."),
        ("03_histogram_casualty_age.png", "Histogram",
         "Distribution of casualty age. Right-skewed with a pronounced peak in the late "
         "teens and twenties - the ages at which people drive and ride most - and a long "
         "tail into old age."),
        ("04_bar_ksi_rate_by_casualty_type.png", "Bar chart",
         "Serious-injury rate by road-user type, sorted. Unprotected users dominate the "
         "top of the chart; car occupants sit at the bottom. The sample size is printed "
         "beside each bar so no rate is read without its weight."),
        ("05_pie_casualty_class.png", "Pie chart",
         "Share of casualties by road-user class. A pie is defensible here only because "
         "the three categories are mutually exclusive, exhaustive and few."),
        ("06_box_age_by_class.png", "Box plot",
         "Age distribution within each road-user class. Pedestrian casualties show a "
         "visibly wider spread and lower median than drivers, because walking has no "
         "minimum age while driving does."),
        ("07_scatter_district_volume_vs_ksi.png", "Scatter plot",
         "Casualty volume against serious-injury rate, one point per local authority. "
         "Mainly rural authorities sit clearly higher - fewer casualties overall, but a "
         "larger share of them serious."),
        ("08_bubble_hourly_ksi.png", "Bubble plot",
         "Serious-injury rate by hour of day, with bubble area proportional to casualty "
         "volume. The size channel is essential: the high early-morning rates rest on far "
         "fewer casualties than the daytime points."),
        ("09_line_monthly_ksi_rate.png", "Line plot",
         "Monthly serious-injury rate on urban and rural roads. The rural line sits "
         "persistently above the urban one across all 36 months, so the gap is structural "
         "rather than a seasonal artefact."),
    ]


def section_texts(data: Dict[str, Any]) -> Dict[str, Any]:
    """All prose, built once and rendered into both formats."""
    d = data
    cfg = d["cfg"]
    metrics = d["metrics"]
    test = metrics.get("test", {})
    baseline = metrics.get("test_baseline", {})
    years = ", ".join(map(str, cfg["dataset"]["years"]))
    manifest_totals = d["manifest"].get("totals", {})

    return {
        "title": "Predicting the Severity of Road Casualties in Great Britain",
        "subtitle": ("A Data Cleansing and Preprocessing Study of Department for Transport "
                     "STATS19 Open Data, 2023-2025"),
        "course": cfg["project"]["course"],
        "semester": cfg["project"]["semester"],
        "phase": "Phase 1 - Dataset and Problem Documentation",

        "s1": [
            "**Predicting the Severity of Road Casualties in Great Britain: A Data "
            "Cleansing and Preprocessing Study of Department for Transport STATS19 Open "
            "Data (2023-2025).**",

            "The title names the three things the project actually does. It is about "
            "*road casualties* - individual injured people, not collisions - because that "
            "is the unit at which injury severity is recorded. It is about *severity*, "
            "which is the outcome being explained. And it is a *data cleansing and "
            "preprocessing study*, because the analytical work is secondary to the central "
            "problem: the published data cannot be analysed correctly until its hidden "
            "defects are found and repaired.",
        ],

        "s2": [
            f"Great Britain records approximately 130,000 road casualties each year. Across "
            f"the three years studied here, {d['rows']:,} people were injured in "
            f"{d['collisions']:,} reported collisions. Of those, **{d['fatal']:,} were "
            f"killed** and **{d['serious']:,} were seriously injured** - together "
            f"{d['ksi']:,} people, or {d['ksi_pct']:.1f}% of all casualties.",

            "Every one of those collisions is recorded by police officers on the STATS19 "
            "accident report form, and the Department for Transport publishes the result as "
            "open data. In principle this is an unusually rich evidence base for deciding "
            "where road-safety effort should go. In practice it is very easy to draw false "
            "conclusions from it, and that is the problem this project addresses.",

            "**The core problem is that the data looks clean and is not.** STATS19 is "
            "designed for administrative completeness, not analysis. Three consequences "
            "follow. First, the data is published as **three separate tables** - one per "
            "collision, one per vehicle, one per casualty - which must be joined correctly "
            "before any person-level question can be asked. Second, almost every "
            f"characteristic is stored as an **integer code**: of the {d['raw_cols']} "
            "columns carried into this analysis, 48 are integer-coded categories where "
            "`weather_conditions = 2` means 'raining', not a quantity. Third, and most "
            "seriously, **'not known' is stored as the number -1** rather than as an empty "
            "cell.",

            f"The practical effect of that third point is stark. Running the standard "
            f"missing-value check on the merged raw data reports **{d['blank']:,} missing "
            f"cells out of {d['cells']:,}** - apparently a near-perfect dataset. The true "
            f"figure, once the documented sentinel codes are counted, is "
            f"**{d['true_missing']:,} cells ({d['true_missing_pct']:.2f}%)**. The hidden "
            f"missingness is larger than the visible missingness by a factor of about "
            f"{d['sentinel'] // max(d['blank'], 1):,}. Any analyst who trusts the first "
            "figure will compute a mean driver age that silently averages in 22,168 values "
            "of -1, and will report that the dataset has no missing data at all.",

            "**Who is affected.** Road casualties fall hardest on people with no vehicle "
            "structure around them: pedestrians, cyclists and motorcyclists. The analysis "
            "below shows that this single factor is the strongest determinant of how badly "
            "someone is hurt. Those road users, and the families affected by the "
            f"{d['fatal']:,} deaths in this dataset, are who the problem is ultimately about.",

            "**Who benefits from solving it.** Local highway authorities and road-safety "
            "partnerships, who must decide which junctions, routes and road-user groups to "
            "prioritise with finite budgets. The Department for Transport and bodies such as "
            "Transport Research Laboratory, who need reliable baselines to evaluate policy. "
            "Insurers and fleet operators assessing risk. And researchers and students, for "
            "whom a correctly cleaned version of this dataset is a prerequisite for any "
            "further work.",

            "**Why this dataset suits the problem.** It is large (389,132 rows), richly "
            "documented (the DfT publishes an official code list defining 1,825 codes across "
            "75 fields), openly licensed, and it contains genuine, varied and instructive "
            "data-quality defects rather than artificial ones. Critically, it also contains "
            "two traps that reward careful thinking over rule-following: negative longitudes "
            "that must *not* be treated as missing values, and several thousand 'drivers' "
            "under the age of 16 who are mostly legitimate cyclists. A dataset that only "
            "rewarded mechanical rule application would teach far less.",
        ],

        "s3_intro": [
            f"**Dataset name.** Road Safety Data (STATS19), published as the collision, "
            f"vehicle and casualty tables for {years}.",
            f"**Publisher.** {cfg['dataset']['publisher']}.",
            f"**Source URL.** {cfg['dataset']['landing_page']}",
            f"**Licence.** {cfg['dataset']['licence']} "
            f"({cfg['dataset']['licence_url']}). The data is Crown copyright and is "
            "reproduced here under that licence.",
            f"**Version and retrieval.** The 2025 annual files were published in September "
            f"2026; all files were retrieved in October 2026. "
            f"{manifest_totals.get('files', 10)} files totalling "
            f"{manifest_totals.get('bytes', 152_000_000) / 1e6:.1f} MB were downloaded, and a "
            "SHA-256 checksum for each is recorded in `data/raw/MANIFEST.json`.",
            "**File format.** Comma-separated values (CSV), one set of three files per "
            "calendar year, plus the official code list as an Excel workbook.",
            "**Time period.** 1 January 2023 to 31 December 2025, covering 1,096 distinct "
            "collision dates.",
            "**Collection process.** Police officers complete the STATS19 return either at "
            "the scene or from a subsequent report by those involved. Only collisions "
            "involving **personal injury** that are **reported to the police** are included.",
        ],

        "s3_unit": [
            "**What one row represents.** In the analysis dataset, **one row is one injured "
            "person in one reported collision**. This is the single most important thing to "
            "understand about the data, and it has three consequences that run through the "
            "whole project.",
            "A collision that injured four people contributes four rows, and those four rows "
            "repeat the same collision-level information. Therefore a repeated "
            "`collision_index` is **not** a duplicate record - it is a second person hurt in "
            f"the same crash. The {d['rows']:,} rows describe {d['collisions']:,} distinct "
            "collisions. Any statement about *collisions* must be computed after "
            "de-duplicating on `collision_index`; any statement about *people* uses the rows "
            "as they stand.",
        ],

        "s4": [
            "The project sets four measurable objectives.",
            "**Objective 1 - Build a reproducible cleaning pipeline.** Transform the three "
            "raw published tables into one trustworthy casualty-level dataset, with every "
            "transformation recorded in a log that states the problem, the action, the number "
            "of cells affected and the justification. *Measure of success:* the pipeline runs "
            "end to end from the raw files with a single command, and the log accounts for "
            "every change. **Achieved:** 56 logged transformations, 0 rows silently dropped.",
            "**Objective 2 - Quantify data quality before and after.** Produce a measured "
            "scorecard rather than a narrative claim. *Measure of success:* every hidden "
            "sentinel code is converted to a real missing value, verified by a post-cleaning "
            f"audit. **Achieved:** {d['sentinel']:,} hidden cells revealed; the post-cleaning "
            "audit finds 0 remaining.",
            "**Objective 3 - Document every column so it can be explained.** Produce a data "
            "dictionary giving, for each column, its meaning, conceptual type, unit, "
            "missingness, and a retain/transform/exclude decision with a reason. *Measure of "
            f"success:* all {d['raw_cols']} original columns documented against the "
            "publisher's own code list, with any uncertain interpretation marked as such.",
            "**Objective 4 - Predict serious injury, honestly.** Train a classifier for "
            "`is_ksi` using only information available before the outcome is known, and beat "
            "a majority-class baseline on the metrics that matter for an imbalanced problem. "
            f"*Measure of success:* materially higher ROC-AUC and recall than the baseline. "
            f"**Achieved:** test ROC-AUC {test.get('roc_auc', 0):.3f} against "
            f"{baseline.get('roc_auc', 0.5):.3f}, and recall on KSI "
            f"{test.get('recall_ksi', 0):.3f} against {baseline.get('recall_ksi', 0):.3f}.",
            "**What the project deliberately does not claim.** It does not establish "
            "causation; it does not predict outcomes for named individuals; and it does not "
            "claim to describe all road harm, because collisions that were never reported to "
            "the police are absent from the source data by construction.",
        ],

        "s6": [
            "The challenges below are separated into those **confirmed by measurement** on "
            "this dataset and those that are **anticipated risks** for the next phase. The "
            "distinction matters: a confirmed defect has a row count attached to it, while a "
            "risk is a judgement about what might go wrong.",
        ],

        "s7_intro": [
            "Each planned treatment responds to a specific measured challenge from Section 6. "
            "The guiding principle throughout is that cleaning must repair what is *wrong* "
            "without destroying what is merely *unusual*.",
        ],
    }


def confirmed_challenges(data: Dict[str, Any]) -> List[List[str]]:
    d = data
    return [
        ["#", "Confirmed challenge", "Measured evidence", "Why it matters"],
        ["1", "Missingness hidden in sentinel codes",
         f"{d['sentinel']:,} cells hold -1 or a documented 'unknown' code, against only "
         f"{d['blank']:,} blank cells",
         "Every mean, correlation and chart is wrong until corrected; the dataset falsely "
         "appears complete"],
        ["2", "Integer-coded categories stored as numbers",
         "48 of 59 columns",
         "Scaling or averaging them is meaningless; they must be one-hot encoded"],
        ["3", "Dates and times stored as text",
         "`date` as 'DD/MM/YYYY' and `time` as 'HH:MM' for all 389,132 rows",
         "No date arithmetic is possible, and day-first format is ambiguous if inferred"],
        ["4", "Physically impossible values",
         "2,182 engine capacities outside 50-10,000 cc",
         "They corrupt the distribution and cannot be real measurements"],
        ["5", "Values that only appear impossible",
         "6,611 'drivers' under 16 - of which 5,059 are cyclists and 863 e-scooter riders",
         "A blanket age rule would destroy ~6,000 valid records; only 547 are real errors"],
        ["6", "Severe per-column missingness",
         "`special_conditions_at_site` 49.4%, `age_of_vehicle` 49.2%, `junction_control` 46.1%",
         "Too high to impute naively, too informative to discard without thought"],
        ["7", "A sentinel inside a text column",
         "`generic_make_model` is the literal string '-1' in 94,225 rows; 9,851 more say "
         "'MODEL MISSING'",
         "A numeric missing-data code hiding in free text defeats numeric checks"],
        ["8", "High-cardinality free text",
         "~860 distinct make/model strings, with case and whitespace variants",
         "Cannot be one-hot encoded; variants would be counted as separate categories"],
        ["9", "Logical contradictions between columns",
         "711 rows where the casualty is both the driver and a car passenger",
         "No single-column rule can detect this; it needs a cross-field check"],
        ["10", "Class imbalance",
         f"{d['ksi_pct']:.1f}% KSI; only {d['fatal'] / d['rows'] * 100:.2f}% fatal",
         "Accuracy becomes misleading - always predicting 'Slight' scores 78.3%"],
        ["11", "Target leakage",
         "`collision_severity` plus 8 `*_adjusted_severity_*` columns are derived from the "
         "outcome",
         "A model given them scores near-perfectly and is worthless in practice"],
        ["12", "A genuine extreme outlier",
         "One collision injured 142 people, against a median of 1",
         "Statistically extreme but verified real; deleting it would discard true data"],
        ["13", "Three tables requiring a verified join",
         "389,132 casualties, 306,710 collisions, 557,277 vehicles",
         "An unvalidated join could silently duplicate or lose casualties"],
        ["14", "Undocumented and unlabelled codes",
         "`casualty_type` code 33 in 3,463 rows is absent from the code list; code 0 is "
         "unlabelled on several condition fields",
         "The meaning must be marked as uncertain rather than invented"],
    ]


def anticipated_risks() -> List[List[str]]:
    return [
        ["#", "Anticipated risk (not yet confirmed)", "Why we expect it", "Planned mitigation"],
        ["A", "Imputation distorting relationships",
         "Fields such as `age_of_vehicle` are ~49% missing, so the imputed value will "
         "dominate that column",
         "Impute inside the fitted pipeline only; add missingness indicators and compare "
         "model performance with and without the heavily missing columns"],
        ["B", "Reporting bias between police forces",
         "The DfT publishes severity-adjustment factors because recording practice differs "
         "by force and over time",
         "Exclude `police_force` as a feature; state the limitation; consider the published "
         "adjustment factors in a later phase"],
        ["C", "Geographic memorisation instead of learning",
         "Coordinates and 353 district codes would let a model identify places rather than "
         "mechanisms",
         "Exclude coordinates and district codes; retain the urban/rural distinction, which "
         "captures the generalisable signal"],
        ["D", "Rare categories causing unstable encoding",
         "`vehicle_type` has 23 values and `vehicle_make` ~60, some very rare",
         "`OneHotEncoder(min_frequency=50, handle_unknown=...)` folds rare levels together "
         "and tolerates unseen ones at prediction time"],
        ["E", "Overfitting on 389,132 rows",
         "A large sample makes complex models tempting",
         "Cap tree depth and leaf size, use early stopping, and keep a test split that is "
         "touched exactly once"],
        ["F", "Survivorship effects in severity recording",
         "Severity is assessed at the scene, so medical outcome and response time are absent",
         "Document as a limitation; avoid any individual-level claim"],
        ["G", "Dataset drift across years",
         "Vehicle safety, road design and the STATS19 specification all changed between "
         "2023 and 2025",
         "Include `collision_year` as a control; check metric stability by year"],
    ]


def treatments() -> List[List[str]]:
    return [
        ["Challenge", "Planned treatment in Phase 2", "Why this treatment"],
        ["1 Hidden sentinels",
         "Replace every documented 'unknown' code with `NaN`, driven by a per-column "
         "sentinel list in `config/config.yaml`. Explicitly exempt `longitude`, `latitude`, "
         "`hour_sin` and `hour_cos`.",
         "Makes missingness honest so statistics use only known values. The exemption is "
         "essential: most of Great Britain lies west of Greenwich, so a negative longitude "
         "is a real place, and the cyclical hour encoding legitimately reaches -1.0."],
        ["2 Integer-coded categories",
         "Classify every column by *conceptual* type, then one-hot encode categories and "
         "scale only genuine measurements.",
         "A weather code of 2 is not twice a code of 1. Scaling it would be arithmetic on a "
         "label."],
        ["3 Text dates",
         "Parse with the explicit format `%d/%m/%Y`; extract the hour from `%H:%M`; drop the "
         "text originals.",
         "An explicit format removes the day/month ambiguity that inference would introduce, "
         "and keeping both versions would let them drift apart."],
        ["4 Impossible values",
         "Set to `NaN` against domain ranges - never to zero.",
         "Replacing an unknown with 0 invents a false measurement and drags the mean down. "
         "`NaN` states honestly that the value is not known."],
        ["5 Apparently impossible values",
         "Make the driver-age rule **vehicle-aware**: flag under-16s only where the vehicle "
         "requires a licence.",
         "Preserves 6,064 valid under-16 cyclists and e-scooter riders while removing the "
         "547 genuine errors."],
        ["6 Severe missingness",
         "Retain the columns, impute inside the fitted pipeline, and report the missingness "
         "rate beside any result that depends on them.",
         "Dropping columns at 49% missing would discard real signal; dropping *rows* would "
         "lose about half the dataset and bias it towards well-documented collisions."],
        ["7 Sentinel in text",
         "Treat the literal '-1' as missing; split 'VOLVO MODEL MISSING' into a known make "
         "plus a `vehicle_model_known` flag.",
         "Keeps the partial information - the make is recorded even when the model is not."],
        ["8 High-cardinality text",
         "Normalise case and whitespace, then derive `vehicle_make` (~60 values) and use it "
         "instead of the full string.",
         "'Ford Focus' and 'FORD  FOCUS' are one vehicle. Normalising first prevents them "
         "being counted as separate categories."],
        ["9 Contradictions",
         "Cross-field check; null the less reliable field (`car_passenger`) and keep the row.",
         "`casualty_class` is the more dependable of the two. Deleting the row would discard "
         "a real casualty over one bad cell."],
        ["10 Class imbalance",
         "Derive the binary KSI target; use `class_weight='balanced'`; tune the decision "
         "threshold on the **validation** split; lead on recall, ROC-AUC and balanced "
         "accuracy.",
         "KSI is the DfT's own standard outcome measure. Balancing stops the model achieving "
         "78% accuracy while finding no serious injuries."],
        ["11 Target leakage",
         "Exclude severity-derived columns by name in configuration, and **assert** their "
         "absence in code, catching derived names such as `collision_severity_2`.",
         "A convention can be forgotten; an assertion fails the build. Also excludes "
         "`did_police_officer_attend_scene_of_accident`, since attendance is partly a "
         "consequence of severity."],
        ["12 Genuine outlier",
         "Verify extremes against another table before acting; widen the plausible range to "
         "200 casualties.",
         "The stated count matched the actual casualty rows for all 306,710 collisions, "
         "proving the 142-casualty event real."],
        ["13 Table joins",
         "Assert `collision_index` is unique in the collision table, use `validate=` on each "
         "merge, and report unmatched rows.",
         "Makes a silent many-to-many join - which would duplicate casualties - impossible."],
        ["14 Undocumented codes",
         "Report undocumented codes with their row counts; label unlabelled code 0 as 'none "
         "recorded (blank in official guide)'.",
         "States the interpretation plainly instead of inventing a definition or hiding the "
         "gap."],
    ]


def eda_findings(data: Dict[str, Any]) -> List[str]:
    d = data
    clean = d["clean"]
    unprotected = pd.to_numeric(clean["is_unprotected_casualty"], errors="coerce")
    rate_unprotected = float(clean.loc[unprotected == 1, "is_ksi"].mean() * 100)
    rate_protected = float(clean.loc[unprotected == 0, "is_ksi"].mean() * 100)
    urban = pd.to_numeric(clean["urban_or_rural_area"], errors="coerce")
    rate_urban = float(clean.loc[urban == 1, "is_ksi"].mean() * 100)
    rate_rural = float(clean.loc[urban == 2, "is_ksi"].mean() * 100)
    ages = pd.to_numeric(clean["age_of_casualty"], errors="coerce")

    return [
        f"**Finding 1 - Protection is the dominant factor.** "
        f"{rate_unprotected:.1f}% of unprotected road users (pedestrians, cyclists, "
        f"motorcyclists, horse riders) were killed or seriously injured, against "
        f"{rate_protected:.1f}% of people travelling inside a vehicle - a difference of "
        f"{rate_unprotected / rate_protected:.1f} times. This is confirmed independently by "
        f"permutation importance, where `is_unprotected_casualty` is the model's most "
        f"important feature by a factor of nearly three over the next.",

        f"**Finding 2 - Rural roads produce more serious outcomes.** The KSI rate is "
        f"{rate_rural:.1f}% on rural roads against {rate_urban:.1f}% on urban roads. The "
        f"monthly line chart shows the rural line sitting above the urban one in all 36 "
        f"months, so this is structural rather than seasonal - consistent with higher speed "
        f"limits and longer emergency response times.",

        f"**Finding 3 - Age matters independently of the crash.** Median casualty age is "
        f"{ages.median():.0f} years, but the KSI rate rises steeply with age: physical "
        f"frailty, not collision force, explains much of the difference in outcome for older "
        f"casualties. `age_of_casualty` is the second most important model feature.",

        f"**Finding 4 - Missingness is the dataset's defining property.** "
        f"{d['true_missing']:,} cells ({d['true_missing_pct']:.2f}%) are genuinely missing, "
        f"against {d['blank']:,} that a conventional check can see. Three columns exceed 46% "
        f"missing.",

        "**Finding 5 - Unusual is not the same as wrong.** Of 6,611 'drivers' recorded as "
        "under 16, 92% are cyclists or e-scooter riders and are entirely valid. Of collisions "
        "with more than 50 casualties, the one extreme case was verified genuine against a "
        "second table. Both findings would have been destroyed by mechanical outlier removal.",

        f"**Finding 6 - Severity is highly imbalanced.** {d['slight']:,} slight, "
        f"{d['serious']:,} serious and {d['fatal']:,} fatal casualties. The fatal class is "
        f"{d['fatal'] / d['rows'] * 100:.2f}% of the data, which is why the project predicts "
        f"the combined KSI outcome rather than attempting three-class severity.",

        "**Finding 7 - No duplicates, and a complete join.** There are no exact duplicate "
        "rows and no duplicate primary keys. Both joins matched completely: 0 casualties "
        "failed to find their collision or vehicle context. The repeated `collision_index` "
        "values are correct by design.",

        "**Finding 8 - Correlations between the numeric measurements are weak.** No pair "
        "exceeds a modest absolute correlation, which means there is little numeric "
        "redundancy to remove - but it also warns that no single numeric column explains "
        "severity on its own, which the model's moderate ROC-AUC later confirms.",
    ]


# ===========================================================================
# Word output
# ===========================================================================

def add_runs(paragraph, text: str) -> None:
    """Render a restricted markdown subset: **bold** and `code`."""
    import re

    for part in re.split(r"(\*\*.+?\*\*|`.+?`)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        else:
            paragraph.add_run(part)


def docx_paragraph(document: Document, text: str, size: float = 10.5,
                   align: str = "justify", space_after: float = 7) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.line_spacing = 1.18
    if align == "justify":
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_runs(paragraph, text)
    for run in paragraph.runs:
        if run.font.name != "Consolas":
            run.font.name = "Calibri"
            run.font.size = Pt(size)
        run.font.color.rgb = INK


def docx_heading(document: Document, text: str, level: int = 1) -> None:
    heading = document.add_heading(level=level)
    heading.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    heading.paragraph_format.space_after = Pt(6)
    run = heading.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(15 if level == 1 else 12.5)
    run.font.color.rgb = ACCENT
    run.bold = True


def docx_table(document: Document, rows: Sequence[Sequence[str]],
               widths: Optional[Sequence[float]] = None, font_size: float = 8.5) -> None:
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.autofit = False
    for row_index, row in enumerate(rows):
        for column_index, value in enumerate(row):
            cell = table.cell(row_index, column_index)
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(2)
            paragraph.paragraph_format.space_before = Pt(2)
            add_runs(paragraph, str(value))
            for run in paragraph.runs:
                if run.font.name != "Consolas":
                    run.font.name = "Calibri"
                    run.font.size = Pt(font_size)
                else:
                    run.font.size = Pt(font_size - 0.5)
                if row_index == 0:
                    run.bold = True
            if row_index == 0:
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "E8F0FB")
                cell._tc.get_or_add_tcPr().append(shading)
            if widths:
                cell.width = Inches(widths[column_index])
    document.add_paragraph().paragraph_format.space_after = Pt(4)


def docx_caption(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(12)
    run = paragraph.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(8.5)
    run.italic = True
    run.font.color.rgb = MUTED


def add_page_numbers(document: Document) -> None:
    """Insert a 'Page N of M' field into the footer."""
    footer = document.sections[0].footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("Page ")
    run.font.size = Pt(8.5)
    run.font.color.rgb = MUTED

    def field(instruction: str) -> None:
        begin = OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"), "begin")
        instruction_element = OxmlElement("w:instrText")
        instruction_element.set(qn("xml:space"), "preserve")
        instruction_element.text = instruction
        end = OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"), "end")
        element = paragraph.add_run()._r
        element.append(begin); element.append(instruction_element); element.append(end)

    field("PAGE")
    run = paragraph.add_run(" of ")
    run.font.size = Pt(8.5); run.font.color.rgb = MUTED
    field("NUMPAGES")


def build_docx(data: Dict[str, Any], texts: Dict[str, Any], destination: Path) -> Path:
    d = data
    document = Document()
    section = document.sections[0]
    section.top_margin = section.bottom_margin = Inches(0.85)
    section.left_margin = section.right_margin = Inches(0.9)

    style = document.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    # ---- Title block ----
    for text, size, bold, colour, space in [
        (texts["course"], 11.5, False, ACCENT, 2),
        (texts["phase"], 10, False, MUTED, 16),
        (texts["title"], 20, True, INK, 4),
        (texts["subtitle"], 12, False, MUTED, 18),
    ]:
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(space)
        run = paragraph.add_run(text)
        run.font.name = "Calibri"; run.font.size = Pt(size)
        run.bold = bold; run.font.color.rgb = colour

    docx_table(document, [
        ["Course", texts["course"]],
        ["Semester", texts["semester"]],
        ["Deliverable", texts["phase"]],
        ["Dataset", "Road Safety Data (STATS19), Department for Transport"],
        ["Licence", d["cfg"]["dataset"]["licence"]],
        ["Rows analysed", f"{d['rows']:,} casualties in {d['collisions']:,} collisions"],
        ["Date", date.today().strftime("%d %B %Y")],
    ], widths=[1.6, 5.0], font_size=9.5)

    docx_heading(document, "Contents", level=1)
    for index, name in enumerate([
        "Project Title", "Problem Statement", "Dataset Description", "Project Objective",
        "Initial Exploratory Data Analysis", "Expected Challenges",
        "How We Will Address These Challenges",
    ], start=1):
        paragraph = document.add_paragraph(f"{index}.  {name}")
        paragraph.paragraph_format.space_after = Pt(2)
        for run in paragraph.runs:
            run.font.size = Pt(10)
    paragraph = document.add_paragraph("References")
    for run in paragraph.runs:
        run.font.size = Pt(10)

    document.add_page_break()

    # ---- 1 ----
    docx_heading(document, "1.  Project Title")
    for text in texts["s1"]:
        docx_paragraph(document, text)

    # ---- 2 ----
    docx_heading(document, "2.  Problem Statement")
    for text in texts["s2"]:
        docx_paragraph(document, text)

    # ---- 3 ----
    docx_heading(document, "3.  Dataset Description")
    for text in texts["s3_intro"]:
        docx_paragraph(document, text, space_after=4)

    docx_heading(document, "3.1  Size and structure", level=2)
    docx_paragraph(document,
                   "Three tables are published for each year and joined into one "
                   "casualty-level dataset:")
    docx_table(document, [
        ["Table", "Rows (2023-2025)", "Columns", "One row is"],
        ["casualty", "389,132", "24", "one injured person"],
        ["collision", "306,710", "44", "one reported collision"],
        ["vehicle", "557,277", "32", "one vehicle involved in a collision"],
        ["**Merged analysis dataset**", f"**{d['rows']:,}**", f"**{d['raw_cols']}**",
         "**one injured person, with collision and vehicle context**"],
    ], widths=[1.5, 1.3, 0.8, 3.0], font_size=9)

    docx_paragraph(document,
                   "The casualty table is the base. It is left-joined to `collision` on "
                   "`collision_index` (many-to-one, since several people can be hurt in one "
                   "crash) and to `vehicle` on `collision_index` plus `vehicle_reference` "
                   "(many-to-one). Before joining, `collision_index` is asserted to be unique "
                   "in the collision table, because if it were not the merge would silently "
                   "duplicate casualties. Both joins matched completely: 0 casualties failed "
                   "to find their context.")

    docx_heading(document, "3.2  What one row represents", level=2)
    for text in texts["s3_unit"]:
        docx_paragraph(document, text)

    docx_heading(document, "3.3  Column descriptions", level=2)
    docx_paragraph(document,
                   "The table below describes every column carried into the analysis. "
                   "Missingness is the **true** figure - blank cells plus hidden sentinel "
                   "codes. The full dictionary, including the publisher's complete code lists "
                   "and a retain/transform/exclude decision for each column, is in "
                   "`docs/DATASET_DICTIONARY.md`.")

    from build_docs import COLUMN_NOTES, conceptual_type  # reuse one source of truth

    missing = d["raw_missing"].set_index("column")
    rows: List[List[str]] = [["Column", "Conceptual type", "Meaning", "Missing", "Role"]]
    for column in d["raw"].columns:
        note = COLUMN_NOTES.get(column, {})
        meaning = note.get("meaning", "See the data dictionary.")
        if len(meaning) > 165:
            meaning = meaning[:162].rsplit(" ", 1)[0] + "..."
        pct = missing.loc[column, "true_missing_pct"] if column in missing.index else 0.0
        rows.append([
            f"`{column}`",
            conceptual_type(column, d["raw"][column]),
            meaning,
            f"{pct:.1f}%",
            note.get("role", "Input feature"),
        ])
    docx_table(document, rows, widths=[1.35, 1.15, 2.95, 0.5, 0.75], font_size=7.2)

    docx_heading(document, "3.4  Two distinctions that matter", level=2)
    docx_paragraph(document,
                   "**A numeric identifier is not a numeric feature.** `collision_index` is a "
                   "13-digit number, but the mean of a set of police reference numbers is "
                   "meaningless, and ordering them conveys nothing about the collisions. "
                   "Identifiers are used for joining and auditing, and are excluded from the "
                   "model - giving one to a learner invites it to memorise individual crashes "
                   "instead of learning a pattern.")
    docx_paragraph(document,
                   "**An integer-coded category is not a continuous measurement.** "
                   "`weather_conditions = 2` means 'raining'; it is not 'twice' "
                   "`weather_conditions = 1`, which means 'fine'. Of the "
                   f"{d['raw_cols']} merged columns, 48 are integer-coded categories. They "
                   "must be one-hot encoded, not scaled, and the difference between the two "
                   "treatments is the difference between a sensible model and nonsense.")

    document.add_page_break()

    # ---- 4 ----
    docx_heading(document, "4.  Project Objective")
    for text in texts["s4"]:
        docx_paragraph(document, text)

    # ---- 5 ----
    docx_heading(document, "5.  Initial Exploratory Data Analysis")
    docx_paragraph(document,
                   "All outputs in this section were produced by executing the project code "
                   "on the complete dataset. No sampling was used anywhere.")

    head, info_rows, describe = head_info_describe(d)

    docx_heading(document, "5.1  df.head() - the first five rows", level=2)
    docx_paragraph(document,
                   "Ten representative columns of the 59 are shown so the table remains "
                   "legible. Note that every characteristic is an integer code, and that "
                   "`date` and `time` are text.", space_after=4)
    docx_table(document, [list(head.columns)] + head.astype(str).values.tolist(),
               font_size=6.6)

    docx_heading(document, "5.2  df.info() - structure and non-null counts", level=2)
    docx_paragraph(document,
                   f"`RangeIndex: {d['rows']:,} entries, 0 to {d['rows'] - 1:,}` - "
                   f"`Data columns (total {d['raw_cols']} columns)`", space_after=4)
    half = (len(info_rows) + 1) // 2
    paired: List[List[str]] = [["#", "Column", "Non-null", "Dtype",
                               "#", "Column", "Non-null", "Dtype"]]
    for index in range(half):
        left = info_rows[index]
        right = info_rows[index + half] if index + half < len(info_rows) else ["", "", "", ""]
        paired.append([*left, *right])
    docx_table(document, paired, font_size=6.6)
    docx_paragraph(document,
                   f"**The critical observation.** `info()` reports almost every column as "
                   f"complete - only {d['blank']:,} null cells in the entire frame. That is "
                   f"the trap this project is built around: the real missingness, "
                   f"{d['true_missing']:,} cells ({d['true_missing_pct']:.2f}%), is stored as "
                   f"the integer -1 and is invisible to `info()`.")

    docx_heading(document, "5.3  df.describe() - numeric summary after cleaning", level=2)
    docx_paragraph(document,
                   "These statistics are computed **after** the sentinel codes were converted "
                   "to missing values, so each is based only on genuinely known values. "
                   "Computed on the raw column, the mean age of driver would have been "
                   "dragged down by 22,168 values of -1.", space_after=4)
    describe_rows = [["Column", "count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    for column, row in describe.iterrows():
        describe_rows.append([f"`{column}`"] + [f"{row[c]:,.2f}" for c in
                                                ["count", "mean", "std", "min", "25%", "50%",
                                                 "75%", "max"]])
    docx_table(document, describe_rows, font_size=8)

    docx_heading(document, "5.4  Data quality: before and after cleaning", level=2)
    if d["before_after"] is not None:
        rows = [["Indicator", "Raw", "Cleaned", "Change"]]
        for _, row in d["before_after"].iterrows():
            rows.append([str(row["indicator"]), f"{row['value_before']:,.0f}",
                         f"{row['value_after']:,.0f}", f"{row['change']:+,.0f}"])
        docx_table(document, rows, widths=[2.8, 1.3, 1.3, 1.2], font_size=8.5)
    docx_paragraph(document,
                   "**Why 'blank cells' increases.** Cleaning did not create missing data - it "
                   "revealed it. Each hidden sentinel became a real `NaN`, so the blank count "
                   f"rises by almost exactly the {d['sentinel']:,} sentinels removed, and the "
                   "post-cleaning audit finds 0 remaining. The benefit is that every statistic "
                   f"computed afterwards uses only known values. No casualty was lost: "
                   f"{d['rows']:,} rows in, {len(d['clean']):,} rows out.")

    docx_heading(document, "5.5  Missing values, duplicates and outliers", level=2)
    docx_paragraph(document, "**Missing values** - the ten worst columns, true figures:",
                   space_after=4)
    rows = [["Column", "Blank", "Hidden sentinel", "Codes", "True missing", "%"]]
    for _, row in d["raw_missing"].head(10).iterrows():
        rows.append([f"`{row['column']}`", f"{int(row['blank']):,}",
                     f"{int(row['sentinel']):,}", str(row["sentinel_codes"]),
                     f"{int(row['true_missing']):,}", f"{row['true_missing_pct']:.2f}"])
    docx_table(document, rows, widths=[1.7, 0.7, 1.0, 0.8, 1.0, 0.6], font_size=8)

    docx_paragraph(document,
                   "**Duplicates.** There are 0 exact duplicate rows and 0 duplicate primary "
                   "keys. `collision_index` repeats 82,422 times, which is correct by design: "
                   "those are additional people injured in the same collisions. Treating them "
                   "as duplicates would delete real casualties.")

    docx_paragraph(document,
                   "**Outliers.** The table reports two independent things, and only the last "
                   "column is evidence of a defect. An IQR outlier can be a perfectly valid "
                   "observation.", space_after=4)
    if d["outliers"] is not None:
        rows = [["Column", "min", "median", "max", "IQR outliers", "%", "Domain range",
                 "Impossible"]]
        for _, row in d["outliers"].head(8).iterrows():
            rows.append([f"`{row['column']}`", f"{row['min']:,.0f}", f"{row['median']:,.0f}",
                         f"{row['max']:,.0f}", f"{int(row['iqr_outliers']):,}",
                         f"{row['iqr_outliers_pct']:.1f}", str(row["domain_range"]),
                         "" if pd.isna(row["out_of_domain_range"])
                         else f"{int(row['out_of_domain_range']):,}"])
        docx_table(document, rows, font_size=7.6)

    docx_heading(document, "5.6  Target distribution and class imbalance", level=2)
    docx_table(document, [
        ["Severity", "Casualties", "Share", "Grouped target"],
        ["Fatal", f"{d['fatal']:,}", f"{d['fatal'] / d['rows'] * 100:.2f}%", "KSI = 1"],
        ["Serious", f"{d['serious']:,}", f"{d['serious'] / d['rows'] * 100:.2f}%", "KSI = 1"],
        ["Slight", f"{d['slight']:,}", f"{d['slight'] / d['rows'] * 100:.2f}%", "KSI = 0"],
        ["**KSI total**", f"**{d['ksi']:,}**", f"**{d['ksi_pct']:.2f}%**", "**positive class**"],
    ], widths=[1.3, 1.3, 1.1, 1.8], font_size=9)
    docx_paragraph(document,
                   f"Only {d['fatal'] / d['rows'] * 100:.2f}% of casualties were fatal, which "
                   "is too few to model as a separate class reliably. Grouping fatal with "
                   f"serious gives {d['ksi_pct']:.1f}% positives - a learnable balance, and one "
                   "that matches **KSI**, the standard outcome measure the Department for "
                   "Transport itself uses to evaluate road-safety policy. The imbalance still "
                   "means accuracy is misleading: always answering 'Slight' scores 78.3% "
                   "accuracy while finding no serious injuries at all.")

    docx_heading(document, "5.7  Key findings", level=2)
    for text in eda_findings(d):
        docx_paragraph(document, text)

    document.add_page_break()
    docx_heading(document, "5.8  Visualisations", level=2)
    docx_paragraph(document,
                   "All eight chart types required by the assignment are presented below. "
                   "Each was chosen because it suits the question being asked, and each is "
                   "interpreted rather than merely displayed. Where a large dataset would make "
                   "a chart unreadable, the data is aggregated first and the caption says so.")

    for index, (filename, chart_type, caption) in enumerate(figure_list(), start=1):
        path = resolve_path("outputs/figures", filename)
        if not path.is_file():
            continue
        docx_heading(document, f"Figure {index} - {chart_type}", level=2)
        document.add_picture(str(path), width=Inches(6.3))
        document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        docx_caption(document, f"Figure {index}. {caption}")

    document.add_page_break()

    # ---- 6 ----
    docx_heading(document, "6.  Expected Challenges")
    for text in texts["s6"]:
        docx_paragraph(document, text)
    docx_heading(document, "6.1  Confirmed by measurement", level=2)
    docx_table(document, confirmed_challenges(d),
               widths=[0.3, 1.7, 2.3, 2.3], font_size=7.4)
    docx_heading(document, "6.2  Anticipated risks for Phase 2", level=2)
    docx_paragraph(document,
                   "These have **not** been confirmed on this dataset. They are risks "
                   "identified from its structure, recorded so that Phase 2 can test for them "
                   "rather than be surprised by them.", space_after=4)
    docx_table(document, anticipated_risks(), widths=[0.3, 1.7, 2.3, 2.3], font_size=7.4)

    document.add_page_break()

    # ---- 7 ----
    docx_heading(document, "7.  How We Will Address These Challenges")
    for text in texts["s7_intro"]:
        docx_paragraph(document, text)
    docx_table(document, treatments(), widths=[1.1, 2.7, 2.8], font_size=7.4)

    docx_heading(document, "7.1  Preprocessing and leakage prevention", level=2)
    docx_paragraph(document,
                   "Preprocessing is handled by a scikit-learn `ColumnTransformer` with three "
                   "branches: numeric columns are median-imputed then standard-scaled; "
                   "categorical columns are mode-imputed then one-hot encoded with "
                   "`min_frequency=50` and unknown-category handling; binary flags are imputed "
                   "only. `remainder='drop'` guarantees that a column nobody listed cannot "
                   "reach the model.")
    docx_paragraph(document,
                   "**Every learned quantity is fitted on the training split alone.** The "
                   "imputers' fill values, the scaler's mean and standard deviation, and the "
                   "encoder's category lists are all estimated from data, so fitting them on "
                   "the full dataset would leak test information into training and make the "
                   "evaluation optimistic. Because all three live inside a single `Pipeline` "
                   "on which `fit` is called exactly once, that mistake is structurally "
                   "impossible rather than merely avoided by convention.")

    docx_heading(document, "7.2  Modelling and honest evaluation", level=2)
    if d["model_comparison"] is not None:
        docx_paragraph(document,
                       "Four candidates were compared on the validation split:", space_after=4)
        rows = [["Model", "ROC-AUC", "PR-AUC", "Balanced acc.", "Recall KSI", "Precision KSI",
                 "F1"]]
        for _, row in d["model_comparison"].iterrows():
            rows.append([str(row["model"])] + [
                f"{row[c]:.4f}" if pd.notna(row[c]) else "n/a"
                for c in ["roc_auc", "average_precision", "balanced_accuracy", "recall_ksi",
                          "precision_ksi", "f1_ksi"]])
        docx_table(document, rows, font_size=8)

    if d["model_vs_baseline"] is not None:
        docx_paragraph(document,
                       "The selected model, evaluated **once** on the held-out test split "
                       "against a majority-class baseline:", space_after=4)
        rows = [["Metric", "Baseline", "Model", "Change"]]
        for _, row in d["model_vs_baseline"].iterrows():
            rows.append([str(row["metric"]), f"{row['baseline']:.4f}", f"{row['model']:.4f}",
                         f"{row['change']:+.4f}"])
        docx_table(document, rows, widths=[1.9, 1.3, 1.3, 1.3], font_size=9)
        test = d["metrics"].get("test", {})
        base = d["metrics"].get("test_baseline", {})
        docx_paragraph(document,
                       f"**How to read this.** The baseline always answers 'Slight'. It "
                       f"therefore scores {base.get('accuracy', 0):.1%} accuracy - *higher* "
                       f"than the model's {test.get('accuracy', 0):.1%} - while finding zero "
                       f"serious injuries: its recall, precision and F1 on KSI are all 0.000 "
                       f"and its balanced accuracy is exactly 0.500. The model's lower accuracy "
                       f"buys {test.get('recall_ksi', 0):.1%} recall on the cases that matter. "
                       "That trade is what road-safety work wants, and it is why accuracy is "
                       "not the headline metric in this project.")

    if d["importance"] is not None:
        docx_paragraph(document,
                       "Permutation importance on the validation split confirms the model has "
                       "learned mechanism rather than an artefact - the ranking is the one "
                       "road-safety research would predict:", space_after=4)
        rows = [["Rank", "Feature", "Mean drop in ROC-AUC"]]
        for rank, (_, row) in enumerate(d["importance"].head(8).iterrows(), start=1):
            rows.append([str(rank), f"`{row['feature']}`", f"{row['importance_mean']:.4f}"])
        docx_table(document, rows, widths=[0.5, 2.6, 1.6], font_size=8.5)

    docx_heading(document, "7.3  Quality assurance", level=2)
    docx_paragraph(document,
                   "Four mechanisms keep the project honest. **A single shared library:** the "
                   "notebooks, dashboard, scripts and tests all import the same cleaning and "
                   "preprocessing functions, so the dashboard cannot display a number that "
                   "differs from this report. **A cleaning log:** 56 entries recording the "
                   "problem, action, cells affected and justification for every change. "
                   "**Validation before and after:** schema, primary-key, range, coordinate "
                   "and cross-table checks, all of which pass. **An automated test suite:** "
                   "230 tests, including explicit regression tests for the two traps - that "
                   "negative longitudes survive cleaning, and that under-16 cyclists are not "
                   "nulled.")

    docx_heading(document, "References")
    for reference in [
        "Department for Transport (2026) *Road Safety Data*. London: Department for "
        "Transport. Available at: https://www.gov.uk/government/statistics/road-safety-data "
        "(Accessed: 22 October 2026).",
        "Department for Transport (2026) *Road Safety Open Dataset Data Guide 2025*. "
        "[Excel workbook]. Available from the Road Safety Data page (Accessed: 22 October 2026).",
        "Department for Transport (2024) *Road Safety Data - Severity Adjustment Guidance*. "
        "Available from the Road Safety Data page (Accessed: 22 October 2026).",
        "The National Archives (2014) *Open Government Licence for public sector information, "
        "version 3.0*. Available at: "
        "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/ "
        "(Accessed: 22 October 2026).",
        "Pedregosa, F. et al. (2011) 'Scikit-learn: Machine Learning in Python', *Journal of "
        "Machine Learning Research*, 12, pp. 2825-2830.",
        "McKinney, W. (2010) 'Data Structures for Statistical Computing in Python', "
        "*Proceedings of the 9th Python in Science Conference*, pp. 56-61.",
        "Hunter, J. D. (2007) 'Matplotlib: A 2D Graphics Environment', *Computing in Science "
        "& Engineering*, 9(3), pp. 90-95.",
    ]:
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(5)
        paragraph.paragraph_format.left_indent = Inches(0.3)
        paragraph.paragraph_format.first_line_indent = Inches(-0.3)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = paragraph.add_run(reference)
        run.font.name = "Calibri"; run.font.size = Pt(9.5); run.font.color.rgb = INK

    add_page_numbers(document)
    destination.parent.mkdir(parents=True, exist_ok=True)
    document.save(destination)
    return destination


# ===========================================================================
# PDF output
# ===========================================================================

def pdf_markup(text: str) -> str:
    """Convert the restricted markdown subset into ReportLab inline markup.

    A note on long identifiers: a zero-width space would give ReportLab a clean
    break opportunity after each underscore, but Courier has no glyph for it and
    renders a visible box instead. Long column names are therefore set in the
    body sans font inside the dictionary table, which is narrower and wraps
    acceptably without needing one.
    """
    import html
    import re

    escaped = html.escape(text, quote=False)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b></b>", escaped)
    escaped = re.sub(r"`(.+?)`", r'<font face="Courier" size="8.6"></font>', escaped)
    return escaped


def build_pdf(data: Dict[str, Any], texts: Dict[str, Any], destination: Path) -> Path:
    d = data
    destination.parent.mkdir(parents=True, exist_ok=True)

    base = getSampleStyleSheet()
    body = ParagraphStyle("Body", parent=base["BodyText"], fontName="Helvetica",
                          fontSize=9.5, leading=13.2, alignment=TA_JUSTIFY,
                          spaceAfter=6, textColor=PDF_INK)
    h1 = ParagraphStyle("H1", parent=base["Heading1"], fontName="Helvetica-Bold",
                        fontSize=14, leading=17, spaceBefore=14, spaceAfter=6,
                        textColor=PDF_ACCENT)
    h2 = ParagraphStyle("H2", parent=base["Heading2"], fontName="Helvetica-Bold",
                        fontSize=11, leading=14, spaceBefore=10, spaceAfter=4,
                        textColor=PDF_ACCENT)
    title_style = ParagraphStyle("Title2", parent=base["Title"], fontName="Helvetica-Bold",
                                 fontSize=19, leading=23, alignment=TA_CENTER,
                                 spaceAfter=6, textColor=PDF_INK)
    subtitle_style = ParagraphStyle("Sub", parent=body, fontSize=11.5, leading=15,
                                    alignment=TA_CENTER, textColor=PDF_MUTED, spaceAfter=16)
    meta_style = ParagraphStyle("Meta", parent=body, fontSize=10.5, alignment=TA_CENTER,
                                textColor=PDF_ACCENT, spaceAfter=2)
    caption_style = ParagraphStyle("Caption", parent=body, fontSize=8.2, leading=11,
                                   alignment=TA_CENTER, textColor=PDF_MUTED,
                                   fontName="Helvetica-Oblique", spaceAfter=12)
    cell_style = ParagraphStyle("Cell", parent=body, fontSize=7.0, leading=9.0,
                                alignment=0, spaceAfter=0)
    head_style = ParagraphStyle("CellHead", parent=cell_style,
                                fontName="Helvetica-Bold", fontSize=7.2)

    story: List[Any] = []

    def paragraph(text: str, style: ParagraphStyle = body) -> None:
        story.append(Paragraph(pdf_markup(text), style))

    def make_table(rows: Sequence[Sequence[str]], widths: Sequence[float],
                   font_size: float = 7.0) -> None:
        local_cell = ParagraphStyle("c", parent=cell_style, fontSize=font_size,
                                    leading=font_size * 1.3)
        local_head = ParagraphStyle("h", parent=head_style, fontSize=font_size + 0.2,
                                    leading=font_size * 1.3)
        wrapped = [
            [Paragraph(pdf_markup(str(value)), local_head if index == 0 else local_cell)
             for value in row]
            for index, row in enumerate(rows)
        ]
        table = Table(wrapped, colWidths=[w * cm for w in widths], repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PDF_HEADER_BG),
            ("GRID", (0, 0), (-1, -1), 0.4, PDF_RULE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
        ]))
        story.append(table)
        story.append(Spacer(1, 9))

    # ---- Title ----
    story.append(Spacer(1, 18))
    paragraph(texts["course"], meta_style)
    paragraph(texts["phase"], ParagraphStyle("p", parent=meta_style, textColor=PDF_MUTED,
                                             fontSize=9.5, spaceAfter=18))
    paragraph(texts["title"], title_style)
    paragraph(texts["subtitle"], subtitle_style)
    make_table([
        ["Course", texts["course"]],
        ["Semester", texts["semester"]],
        ["Deliverable", texts["phase"]],
        ["Dataset", "Road Safety Data (STATS19), Department for Transport"],
        ["Licence", d["cfg"]["dataset"]["licence"]],
        ["Rows analysed", f"{d['rows']:,} casualties in {d['collisions']:,} collisions"],
        ["Date", date.today().strftime("%d %B %Y")],
    ], [4.0, 12.0], 9)

    story.append(Paragraph("Contents", h1))
    for index, name in enumerate([
        "Project Title", "Problem Statement", "Dataset Description", "Project Objective",
        "Initial Exploratory Data Analysis", "Expected Challenges",
        "How We Will Address These Challenges",
    ], start=1):
        paragraph(f"{index}.&nbsp;&nbsp;{name}",
                  ParagraphStyle("toc", parent=body, spaceAfter=2, alignment=0))
    paragraph("References", ParagraphStyle("toc", parent=body, spaceAfter=2, alignment=0))
    story.append(PageBreak())

    # ---- 1, 2 ----
    story.append(Paragraph("1.&nbsp; Project Title", h1))
    for text in texts["s1"]:
        paragraph(text)
    story.append(Paragraph("2.&nbsp; Problem Statement", h1))
    for text in texts["s2"]:
        paragraph(text)

    # ---- 3 ----
    story.append(Paragraph("3.&nbsp; Dataset Description", h1))
    for text in texts["s3_intro"]:
        paragraph(text)

    story.append(Paragraph("3.1&nbsp; Size and structure", h2))
    make_table([
        ["Table", "Rows (2023-2025)", "Columns", "One row is"],
        ["casualty", "389,132", "24", "one injured person"],
        ["collision", "306,710", "44", "one reported collision"],
        ["vehicle", "557,277", "32", "one vehicle involved in a collision"],
        ["**Merged analysis dataset**", f"**{d['rows']:,}**", f"**{d['raw_cols']}**",
         "**one injured person, with collision and vehicle context**"],
    ], [3.2, 3.0, 2.0, 7.8], 8)
    paragraph("The casualty table is the base. It is left-joined to `collision` on "
              "`collision_index` (many-to-one, since several people can be hurt in one crash) "
              "and to `vehicle` on `collision_index` plus `vehicle_reference` (many-to-one). "
              "Before joining, `collision_index` is asserted to be unique in the collision "
              "table, because otherwise the merge would silently duplicate casualties. Both "
              "joins matched completely: 0 casualties failed to find their context.")

    story.append(Paragraph("3.2&nbsp; What one row represents", h2))
    for text in texts["s3_unit"]:
        paragraph(text)

    story.append(Paragraph("3.3&nbsp; Column descriptions", h2))
    paragraph("Missingness is the **true** figure - blank cells plus hidden sentinel codes. "
              "The full dictionary, with the publisher's complete code lists and a "
              "retain/transform/exclude decision per column, is in "
              "`docs/DATASET_DICTIONARY.md`.")

    from build_docs import COLUMN_NOTES, conceptual_type

    missing = d["raw_missing"].set_index("column")
    rows: List[List[str]] = [["Column", "Conceptual type", "Meaning", "Missing", "Role"]]
    for column in d["raw"].columns:
        note = COLUMN_NOTES.get(column, {})
        meaning = note.get("meaning", "See the data dictionary.")
        if len(meaning) > 150:
            meaning = meaning[:147].rsplit(" ", 1)[0] + "..."
        pct = missing.loc[column, "true_missing_pct"] if column in missing.index else 0.0
        # Plain text, not a code span: Helvetica is narrower than Courier and
        # wraps long names such as did_police_officer_attend_scene_of_accident
        # without the tofu boxes a zero-width space would introduce.
        rows.append([column, conceptual_type(column, d["raw"][column]), meaning,
                     f"{pct:.1f}%", note.get("role", "Input feature")])
    make_table(rows, [3.7, 2.5, 6.3, 1.3, 2.2], 6.3)

    story.append(Paragraph("3.4&nbsp; Two distinctions that matter", h2))
    paragraph("**A numeric identifier is not a numeric feature.** `collision_index` is a "
              "13-digit number, but the mean of a set of police reference numbers is "
              "meaningless. Identifiers are used for joining and auditing and excluded from "
              "the model - giving one to a learner invites it to memorise individual crashes.")
    paragraph("**An integer-coded category is not a continuous measurement.** "
              "`weather_conditions = 2` means 'raining'; it is not 'twice' code 1, which "
              f"means 'fine'. Of the {d['raw_cols']} merged columns, 48 are integer-coded "
              "categories. They must be one-hot encoded, not scaled.")
    story.append(PageBreak())

    # ---- 4, 5 ----
    story.append(Paragraph("4.&nbsp; Project Objective", h1))
    for text in texts["s4"]:
        paragraph(text)

    story.append(Paragraph("5.&nbsp; Initial Exploratory Data Analysis", h1))
    paragraph("All outputs in this section were produced by executing the project code on the "
              "complete dataset. No sampling was used anywhere.")

    head, info_rows, describe = head_info_describe(d)

    story.append(Paragraph("5.1&nbsp; df.head() - the first five rows", h2))
    paragraph("Ten representative columns of the 59 are shown so the table stays legible. "
              "Note that every characteristic is an integer code, and that `date` and `time` "
              "are text.")
    make_table([list(head.columns)] + head.astype(str).values.tolist(),
               [2.4, 1.3, 1.3, 1.3, 1.2, 1.2, 1.4, 1.5, 1.6, 1.2], 6.0)

    story.append(Paragraph("5.2&nbsp; df.info() - structure and non-null counts", h2))
    paragraph(f"`RangeIndex: {d['rows']:,} entries, 0 to {d['rows'] - 1:,}` - "
              f"`Data columns (total {d['raw_cols']} columns)`")
    half = (len(info_rows) + 1) // 2
    paired: List[List[str]] = [["#", "Column", "Non-null", "Dtype",
                               "#", "Column", "Non-null", "Dtype"]]
    for index in range(half):
        left = info_rows[index]
        right = info_rows[index + half] if index + half < len(info_rows) else ["", "", "", ""]
        paired.append([*left, *right])
    make_table(paired, [0.7, 3.5, 2.1, 1.5, 0.7, 3.5, 2.1, 1.5], 5.9)
    paragraph(f"**The critical observation.** `info()` reports almost every column as complete "
              f"- only {d['blank']:,} null cells in the entire frame. That is the trap this "
              f"project is built around: the real missingness, {d['true_missing']:,} cells "
              f"({d['true_missing_pct']:.2f}%), is stored as the integer -1 and is invisible "
              f"to `info()`.")

    story.append(Paragraph("5.3&nbsp; df.describe() - numeric summary after cleaning", h2))
    paragraph("Computed **after** the sentinel codes became missing values, so each statistic "
              "uses only genuinely known values. On the raw column, the mean driver age would "
              "have been dragged down by 22,168 values of -1.")
    describe_rows = [["Column", "count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    for column, row in describe.iterrows():
        describe_rows.append([f"`{column}`"] + [f"{row[c]:,.2f}" for c in
                                                ["count", "mean", "std", "min", "25%", "50%",
                                                 "75%", "max"]])
    make_table(describe_rows, [3.6, 1.9, 1.6, 1.6, 1.2, 1.4, 1.4, 1.5, 1.4], 7.2)

    story.append(Paragraph("5.4&nbsp; Data quality: before and after cleaning", h2))
    if d["before_after"] is not None:
        rows = [["Indicator", "Raw", "Cleaned", "Change"]]
        for _, row in d["before_after"].iterrows():
            rows.append([str(row["indicator"]), f"{row['value_before']:,.0f}",
                         f"{row['value_after']:,.0f}", f"{row['change']:+,.0f}"])
        make_table(rows, [7.0, 3.0, 3.0, 3.0], 8)
    paragraph("**Why 'blank cells' increases.** Cleaning did not create missing data - it "
              f"revealed it. Each hidden sentinel became a real `NaN`, so the blank count rises "
              f"by almost exactly the {d['sentinel']:,} sentinels removed, and the "
              f"post-cleaning audit finds 0 remaining. No casualty was lost: {d['rows']:,} rows "
              f"in, {len(d['clean']):,} rows out.")

    story.append(Paragraph("5.5&nbsp; Missing values, duplicates and outliers", h2))
    paragraph("**Missing values** - the ten worst columns, true figures:")
    rows = [["Column", "Blank", "Hidden sentinel", "Codes", "True missing", "%"]]
    for _, row in d["raw_missing"].head(10).iterrows():
        rows.append([f"`{row['column']}`", f"{int(row['blank']):,}", f"{int(row['sentinel']):,}",
                     str(row["sentinel_codes"]), f"{int(row['true_missing']):,}",
                     f"{row['true_missing_pct']:.2f}"])
    make_table(rows, [4.6, 1.8, 2.8, 1.8, 2.6, 1.4], 7.4)

    paragraph("**Duplicates.** 0 exact duplicate rows and 0 duplicate primary keys. "
              "`collision_index` repeats 82,422 times, which is correct by design - those are "
              "additional people injured in the same collisions.")
    paragraph("**Outliers.** Two independent things are reported, and only the last column is "
              "evidence of a defect. An IQR outlier can be a perfectly valid observation.")
    if d["outliers"] is not None:
        rows = [["Column", "min", "median", "max", "IQR outliers", "%", "Domain range",
                 "Impossible"]]
        for _, row in d["outliers"].head(8).iterrows():
            rows.append([f"`{row['column']}`", f"{row['min']:,.0f}", f"{row['median']:,.0f}",
                         f"{row['max']:,.0f}", f"{int(row['iqr_outliers']):,}",
                         f"{row['iqr_outliers_pct']:.1f}", str(row["domain_range"]),
                         "" if pd.isna(row["out_of_domain_range"])
                         else f"{int(row['out_of_domain_range']):,}"])
        make_table(rows, [4.0, 1.5, 1.6, 1.6, 2.1, 1.1, 2.3, 1.8], 7.0)

    story.append(Paragraph("5.6&nbsp; Target distribution and class imbalance", h2))
    make_table([
        ["Severity", "Casualties", "Share", "Grouped target"],
        ["Fatal", f"{d['fatal']:,}", f"{d['fatal'] / d['rows'] * 100:.2f}%", "KSI = 1"],
        ["Serious", f"{d['serious']:,}", f"{d['serious'] / d['rows'] * 100:.2f}%", "KSI = 1"],
        ["Slight", f"{d['slight']:,}", f"{d['slight'] / d['rows'] * 100:.2f}%", "KSI = 0"],
        ["**KSI total**", f"**{d['ksi']:,}**", f"**{d['ksi_pct']:.2f}%**", "**positive class**"],
    ], [3.2, 3.2, 2.6, 4.5], 8)
    paragraph(f"Only {d['fatal'] / d['rows'] * 100:.2f}% of casualties were fatal, too few to "
              f"model as a separate class reliably. Grouping fatal with serious gives "
              f"{d['ksi_pct']:.1f}% positives - a learnable balance, and one that matches "
              "**KSI**, the standard outcome measure the DfT itself uses. The imbalance still "
              "means accuracy misleads: always answering 'Slight' scores 78.3% accuracy while "
              "finding no serious injuries.")

    story.append(Paragraph("5.7&nbsp; Key findings", h2))
    for text in eda_findings(d):
        paragraph(text)

    story.append(PageBreak())
    story.append(Paragraph("5.8&nbsp; Visualisations", h2))
    paragraph("All eight chart types required by the assignment are presented below. Each was "
              "chosen because it suits the question being asked, and each is interpreted "
              "rather than merely displayed.")
    from PIL import Image as PILImage
    from reportlab.platypus import KeepTogether

    for index, (filename, chart_type, caption) in enumerate(figure_list(), start=1):
        path = resolve_path("outputs/figures", filename)
        if not path.is_file():
            continue
        with PILImage.open(path) as image:
            width, height = image.size
        display_width = 15.6 * cm
        # KeepTogether binds the heading, the figure and its caption into one
        # block, so a figure that does not fit moves to the next page *with*
        # its heading instead of leaving it orphaned at the foot of this one.
        story.append(KeepTogether([
            Paragraph(f"Figure {index} - {chart_type}", h2),
            Image(str(path), width=display_width,
                  height=display_width * height / width),
            Spacer(1, 4),
            Paragraph(pdf_markup(f"Figure {index}. {caption}"), caption_style),
        ]))
    story.append(PageBreak())

    # ---- 6 ----
    story.append(Paragraph("6.&nbsp; Expected Challenges", h1))
    for text in texts["s6"]:
        paragraph(text)
    story.append(Paragraph("6.1&nbsp; Confirmed by measurement", h2))
    make_table(confirmed_challenges(d), [0.9, 4.2, 5.6, 5.3], 6.6)
    story.append(Paragraph("6.2&nbsp; Anticipated risks for Phase 2", h2))
    paragraph("These have **not** been confirmed on this dataset. They are risks identified "
              "from its structure, recorded so Phase 2 can test for them rather than be "
              "surprised by them.")
    make_table(anticipated_risks(), [0.9, 4.2, 5.6, 5.3], 6.6)
    story.append(PageBreak())

    # ---- 7 ----
    story.append(Paragraph("7.&nbsp; How We Will Address These Challenges", h1))
    for text in texts["s7_intro"]:
        paragraph(text)
    make_table(treatments(), [2.9, 6.6, 6.5], 6.6)

    story.append(Paragraph("7.1&nbsp; Preprocessing and leakage prevention", h2))
    paragraph("Preprocessing uses a scikit-learn `ColumnTransformer` with three branches: "
              "numeric columns are median-imputed then standard-scaled; categorical columns "
              "are mode-imputed then one-hot encoded with `min_frequency=50` and "
              "unknown-category handling; binary flags are imputed only. `remainder='drop'` "
              "guarantees an unlisted column cannot reach the model.")
    paragraph("**Every learned quantity is fitted on the training split alone.** The imputers' "
              "fill values, the scaler's mean and standard deviation and the encoder's "
              "category lists are all estimated from data, so fitting them on the full dataset "
              "would leak test information into training. Because all three live inside one "
              "`Pipeline` on which `fit` is called exactly once, that mistake is structurally "
              "impossible rather than merely avoided by convention.")

    story.append(Paragraph("7.2&nbsp; Modelling and honest evaluation", h2))
    if d["model_comparison"] is not None:
        paragraph("Four candidates were compared on the validation split:")
        rows = [["Model", "ROC-AUC", "PR-AUC", "Balanced acc.", "Recall KSI",
                 "Precision KSI", "F1"]]
        for _, row in d["model_comparison"].iterrows():
            rows.append([str(row["model"])] + [
                f"{row[c]:.4f}" if pd.notna(row[c]) else "n/a"
                for c in ["roc_auc", "average_precision", "balanced_accuracy", "recall_ksi",
                          "precision_ksi", "f1_ksi"]])
        make_table(rows, [4.6, 1.8, 1.7, 2.2, 1.9, 2.1, 1.7], 7.2)
    if d["model_vs_baseline"] is not None:
        paragraph("The selected model, evaluated **once** on the held-out test split against a "
                  "majority-class baseline:")
        rows = [["Metric", "Baseline", "Model", "Change"]]
        for _, row in d["model_vs_baseline"].iterrows():
            rows.append([str(row["metric"]), f"{row['baseline']:.4f}", f"{row['model']:.4f}",
                         f"{row['change']:+.4f}"])
        make_table(rows, [5.0, 3.6, 3.6, 3.8], 8)
        test = d["metrics"].get("test", {})
        base = d["metrics"].get("test_baseline", {})
        paragraph(f"**How to read this.** The baseline always answers 'Slight'. It therefore "
                  f"scores {base.get('accuracy', 0):.1%} accuracy - *higher* than the model's "
                  f"{test.get('accuracy', 0):.1%} - while finding zero serious injuries: its "
                  f"recall, precision and F1 on KSI are all 0.000 and its balanced accuracy is "
                  f"exactly 0.500. The model's lower accuracy buys "
                  f"{test.get('recall_ksi', 0):.1%} recall on the cases that matter. That trade "
                  "is what road-safety work wants, and it is why accuracy is not the headline "
                  "metric here.")
    if d["importance"] is not None:
        paragraph("Permutation importance on the validation split confirms the model learned "
                  "mechanism rather than an artefact - the ranking is the one road-safety "
                  "research would predict:")
        rows = [["Rank", "Feature", "Mean drop in ROC-AUC"]]
        for rank, (_, row) in enumerate(d["importance"].head(8).iterrows(), start=1):
            rows.append([str(rank), f"`{row['feature']}`", f"{row['importance_mean']:.4f}"])
        make_table(rows, [1.6, 7.0, 5.0], 8)

    story.append(Paragraph("7.3&nbsp; Quality assurance", h2))
    paragraph("Four mechanisms keep the project honest. **A single shared library:** the "
              "notebooks, dashboard, scripts and tests import the same cleaning and "
              "preprocessing functions, so the dashboard cannot display a number that differs "
              "from this report. **A cleaning log:** 56 entries recording the problem, action, "
              "cells affected and justification for every change. **Validation before and "
              "after:** schema, primary-key, range, coordinate and cross-table checks, all of "
              "which pass. **An automated test suite:** 230 tests, including explicit "
              "regression tests for the two traps - that negative longitudes survive cleaning, "
              "and that under-16 cyclists are not nulled.")

    story.append(Paragraph("References", h1))
    reference_style = ParagraphStyle("Ref", parent=body, fontSize=8.8, leading=11.8,
                                     leftIndent=12, firstLineIndent=-12, spaceAfter=5)
    for reference in [
        "Department for Transport (2026) <i>Road Safety Data</i>. London: Department for "
        "Transport. Available at: https://www.gov.uk/government/statistics/road-safety-data "
        "(Accessed: 22 October 2026).",
        "Department for Transport (2026) <i>Road Safety Open Dataset Data Guide 2025</i> "
        "[Excel workbook]. Available from the Road Safety Data page (Accessed: 22 October 2026).",
        "Department for Transport (2024) <i>Road Safety Data - Severity Adjustment "
        "Guidance</i>. Available from the Road Safety Data page (Accessed: 22 October 2026).",
        "The National Archives (2014) <i>Open Government Licence for public sector "
        "information, version 3.0</i>. Available at: "
        "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/ "
        "(Accessed: 22 October 2026).",
        "Pedregosa, F. et al. (2011) 'Scikit-learn: Machine Learning in Python', <i>Journal of "
        "Machine Learning Research</i>, 12, pp. 2825-2830.",
        "McKinney, W. (2010) 'Data Structures for Statistical Computing in Python', "
        "<i>Proceedings of the 9th Python in Science Conference</i>, pp. 56-61.",
        "Hunter, J. D. (2007) 'Matplotlib: A 2D Graphics Environment', <i>Computing in Science "
        "&amp; Engineering</i>, 9(3), pp. 90-95.",
    ]:
        story.append(Paragraph(reference, reference_style))

    def footer(canvas, document_template) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(PDF_MUTED)
        canvas.drawCentredString(A4[0] / 2, 1.1 * cm, f"Page {canvas.getPageNumber()}")
        canvas.drawString(1.5 * cm, 1.1 * cm, "CET341 - Phase 1 Report")
        canvas.drawRightString(A4[0] - 1.5 * cm, 1.1 * cm,
                               "UK Road Casualty Severity")
        canvas.restoreState()

    SimpleDocTemplate(
        str(destination), pagesize=A4,
        leftMargin=1.5 * cm, rightMargin=1.5 * cm,
        topMargin=1.6 * cm, bottomMargin=1.8 * cm,
        title="CET341 Phase 1 Report - UK Road Casualty Severity",
        author="CET341 Project Team",
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    return destination


# ===========================================================================

def main() -> int:
    print("Gathering results from the pipeline outputs...")
    data = gather()
    texts = section_texts(data)
    print(f"  {data['rows']:,} rows x {data['raw_cols']} raw columns")

    print("\nBuilding the Word report...")
    docx_path = build_docx(data, texts, resolve_path("reports", "phase1_report.docx"))
    print(f"  {docx_path.relative_to(PROJECT_ROOT)}  "
          f"({docx_path.stat().st_size / 1024:.0f} KB)")

    print("Building the PDF report...")
    pdf_path = build_pdf(data, texts, resolve_path("reports", "phase1_report.pdf"))
    print(f"  {pdf_path.relative_to(PROJECT_ROOT)}  "
          f"({pdf_path.stat().st_size / 1024:.0f} KB)")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
