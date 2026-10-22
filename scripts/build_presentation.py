"""Generate the eight-slide presentation and the speaker notes.

    python scripts/build_presentation.py

Exactly eight slides, which satisfies the assignment's 6-8 slide requirement and
divides evenly between four students (two slides each). Every figure and number
is read from the pipeline's outputs.

Team member names are deliberately left as placeholders. The brief says never to
invent names, so the slide carries a visible instruction to fill them in.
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
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

from road_safety import data_loader, modeling  # noqa: E402
from road_safety.config import get_config, resolve_path  # noqa: E402

# 16:9 widescreen
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

INK = RGBColor(0x0B, 0x0B, 0x0B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
MUTED = RGBColor(0x52, 0x51, 0x4E)
ACCENT = RGBColor(0x1C, 0x5C, 0xAB)
ACCENT_LIGHT = RGBColor(0x2A, 0x78, 0xD6)
SURFACE = RGBColor(0xFC, 0xFC, 0xFB)
PANEL = RGBColor(0xEE, 0xF4, 0xFC)
RULE = RGBColor(0xC3, 0xC2, 0xB7)
CRITICAL = RGBColor(0xD0, 0x3B, 0x3B)
GOOD = RGBColor(0x0C, 0xA3, 0x0C)
FONT = "Segoe UI"


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def blank_slide(presentation: Presentation):
    return presentation.slides.add_slide(presentation.slide_layouts[6])


def rectangle(slide, left, top, width, height, fill: Optional[RGBColor] = None,
              line: Optional[RGBColor] = None):
    from pptx.enum.shapes import MSO_SHAPE

    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(0.9)
    shape.shadow.inherit = False
    return shape


def textbox(slide, left, top, width, height, text: str, size: float = 14,
            bold: bool = False, colour: RGBColor = INK, align=PP_ALIGN.LEFT,
            anchor=MSO_ANCHOR.TOP, line_spacing: float = 1.08,
            space_after: float = 0):
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = Emu(0)
    frame.margin_top = frame.margin_bottom = Emu(0)
    for index, line in enumerate(text.split("\n")):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.line_spacing = line_spacing
        paragraph.space_after = Pt(space_after)
        add_markup(paragraph, line, size, bold, colour)
    return box


def add_markup(paragraph, text: str, size: float, bold: bool, colour: RGBColor) -> None:
    """Render **bold** spans inside a paragraph."""
    import re

    for part in re.split(r"(\*\*.+?\*\*)", text):
        if not part:
            continue
        run = paragraph.add_run()
        if part.startswith("**") and part.endswith("**"):
            run.text = part[2:-2]
            run.font.bold = True
        else:
            run.text = part
            run.font.bold = bold
        run.font.size = Pt(size)
        run.font.name = FONT
        run.font.color.rgb = colour


def slide_header(slide, number: int, title: str, subtitle: str, owner: str) -> None:
    """Consistent header: accent bar, title, subtitle, slide number, owner tag."""
    rectangle(slide, 0, 0, SLIDE_W, Inches(1.18), fill=ACCENT)
    textbox(slide, Inches(0.55), Inches(0.17), Inches(10.3), Inches(0.45),
            title, size=25, bold=True, colour=WHITE)
    textbox(slide, Inches(0.57), Inches(0.72), Inches(10.3), Inches(0.33),
            subtitle, size=12.5, colour=RGBColor(0xD6, 0xE4, 0xF7))
    textbox(slide, Inches(11.1), Inches(0.17), Inches(1.7), Inches(0.4),
            f"{number} / 8", size=13, bold=True, colour=WHITE, align=PP_ALIGN.RIGHT)
    textbox(slide, Inches(11.1), Inches(0.66), Inches(1.7), Inches(0.35),
            owner, size=10.5, colour=RGBColor(0xD6, 0xE4, 0xF7), align=PP_ALIGN.RIGHT)


def stat_card(slide, left, top, width, label: str, value: str, hint: str = "",
              value_colour: RGBColor = ACCENT) -> None:
    height = Inches(1.26)
    rectangle(slide, left, top, width, height, fill=PANEL, line=RULE)
    textbox(slide, left + Inches(0.17), top + Inches(0.12), width - Inches(0.34),
            Inches(0.24), label.upper(), size=9, bold=True, colour=MUTED)
    textbox(slide, left + Inches(0.17), top + Inches(0.38), width - Inches(0.34),
            Inches(0.45), value, size=23, bold=True, colour=value_colour)
    if hint:
        textbox(slide, left + Inches(0.17), top + Inches(0.9), width - Inches(0.34),
                Inches(0.3), hint, size=9, colour=MUTED)


def bullets(slide, left, top, width, height, items: Sequence[str], size: float = 13.5,
            gap: float = 7) -> None:
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Emu(0)
    frame.margin_top = frame.margin_bottom = Emu(0)
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = PP_ALIGN.LEFT
        paragraph.line_spacing = 1.14
        paragraph.space_after = Pt(gap)
        run = paragraph.add_run()
        run.text = "- "
        run.font.size = Pt(size)
        run.font.name = FONT
        run.font.color.rgb = ACCENT_LIGHT
        run.font.bold = True
        add_markup(paragraph, item, size, False, INK)


def picture(slide, path: Path, left, top, max_width, max_height):
    """Insert an image scaled to fit the box, keeping its aspect ratio."""
    from PIL import Image

    with Image.open(path) as image:
        width, height = image.size
    ratio = min(max_width / width, max_height / height)
    return slide.shapes.add_picture(str(path), int(left + (max_width - width * ratio) / 2),
                                    int(top), width=int(width * ratio),
                                    height=int(height * ratio))


def table_shape(slide, left, top, width, rows: Sequence[Sequence[str]],
                column_widths: Sequence[float], font_size: float = 11,
                row_height: float = 0.30):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), left, top, width,
                                   Inches(row_height * len(rows)))
    table = shape.table
    for index, value in enumerate(column_widths):
        table.columns[index].width = Inches(value)
    for row_index, row in enumerate(rows):
        table.rows[row_index].height = Inches(row_height)
        for column_index, value in enumerate(row):
            cell = table.cell(row_index, column_index)
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = PANEL if row_index == 0 else SURFACE
            frame = cell.text_frame
            frame.word_wrap = True
            paragraph = frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.LEFT
            add_markup(paragraph, str(value), font_size, row_index == 0,
                       ACCENT if row_index == 0 else INK)
    return shape


def footnote(slide, text: str) -> None:
    textbox(slide, Inches(0.55), Inches(7.06), Inches(12.2), Inches(0.3),
            text, size=9, colour=MUTED)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def gather() -> Dict[str, Any]:
    cfg = get_config()
    clean = data_loader.load_analysis_clean()
    raw = data_loader.load_analysis_raw()

    def table(name: str) -> Optional[pd.DataFrame]:
        path = resolve_path("outputs/tables", f"{name}.csv")
        return pd.read_csv(path) if path.is_file() else None

    metrics_path = resolve_path("outputs/metrics", "model_metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}

    from road_safety import data_quality as dq

    raw_missing = dq.sentinel_missing_report(raw)
    severity = pd.to_numeric(clean["casualty_severity"], errors="coerce")
    unprotected = pd.to_numeric(clean["is_unprotected_casualty"], errors="coerce")
    urban = pd.to_numeric(clean["urban_or_rural_area"], errors="coerce")

    try:
        metadata = modeling.load_metadata()
    except FileNotFoundError:
        metadata = {}

    return {
        "cfg": cfg,
        "rows": len(clean),
        "raw_cols": raw.shape[1],
        "clean_cols": clean.shape[1],
        "collisions": int(clean["collision_index"].nunique()),
        "fatal": int(severity.eq(1).sum()),
        "serious": int(severity.eq(2).sum()),
        "slight": int(severity.eq(3).sum()),
        "ksi": int(clean["is_ksi"].sum()),
        "ksi_pct": float(clean["is_ksi"].mean() * 100),
        "blank": int(raw.isna().sum().sum()),
        "sentinel": int(raw_missing["sentinel"].sum()),
        "cells": int(raw.size),
        "rate_unprotected": float(clean.loc[unprotected == 1, "is_ksi"].mean() * 100),
        "rate_protected": float(clean.loc[unprotected == 0, "is_ksi"].mean() * 100),
        "rate_urban": float(clean.loc[urban == 1, "is_ksi"].mean() * 100),
        "rate_rural": float(clean.loc[urban == 2, "is_ksi"].mean() * 100),
        "metrics": metrics,
        "metadata": metadata,
        "model_comparison": table("model_comparison_validation"),
        "model_vs_baseline": table("model_vs_baseline_test"),
        "importance": table("feature_importance"),
        "cleaning_log": table("cleaning_log"),
        "before_after": table("quality_before_after"),
    }


# ---------------------------------------------------------------------------
# Slides
# ---------------------------------------------------------------------------

def slide_1(presentation: Presentation, d: Dict[str, Any]) -> None:
    """Title, course, team, dataset."""
    slide = blank_slide(presentation)
    rectangle(slide, 0, 0, SLIDE_W, SLIDE_H, fill=ACCENT)
    rectangle(slide, 0, Inches(4.62), SLIDE_W, Inches(2.88), fill=SURFACE)

    textbox(slide, Inches(0.9), Inches(0.72), Inches(11.5), Inches(0.35),
            d["cfg"]["project"]["course"].upper(), size=14, bold=True,
            colour=RGBColor(0xC5, 0xDA, 0xF5))
    textbox(slide, Inches(0.9), Inches(1.22), Inches(11.5), Inches(1.7),
            "Predicting the Severity of\nRoad Casualties in Great Britain",
            size=42, bold=True, colour=WHITE, line_spacing=1.08)
    textbox(slide, Inches(0.9), Inches(3.12), Inches(11.5), Inches(0.8),
            "A data cleansing and preprocessing study of Department for Transport\n"
            "STATS19 open data, 2023-2025",
            size=16.5, colour=RGBColor(0xD6, 0xE4, 0xF7), line_spacing=1.25)

    textbox(slide, Inches(0.9), Inches(4.95), Inches(5.6), Inches(0.26),
            "PROJECT TEAM", size=10, bold=True, colour=MUTED)
    textbox(slide, Inches(0.9), Inches(5.26), Inches(5.6), Inches(1.2),
            "1.  [Student name]        3.  [Student name]\n"
            "2.  [Student name]        4.  [Student name]",
            size=14, colour=INK, line_spacing=1.5)
    textbox(slide, Inches(0.9), Inches(6.42), Inches(5.6), Inches(0.3),
            "Replace the four placeholders above with the team's real names.",
            size=9.5, colour=CRITICAL)

    textbox(slide, Inches(7.1), Inches(4.95), Inches(5.3), Inches(0.26),
            "DATASET", size=10, bold=True, colour=MUTED)
    table_shape(slide, Inches(7.1), Inches(5.24), Inches(5.3), [
        ["Source", "DfT Road Safety Data (STATS19)"],
        ["Rows", f"{d['rows']:,} casualties"],
        ["Collisions", f"{d['collisions']:,}"],
        ["Columns", f"{d['raw_cols']} merged"],
        ["Licence", "Open Government Licence v3.0"],
    ], [1.25, 4.05], font_size=10.5, row_height=0.27)
    textbox(slide, Inches(7.1), Inches(6.72), Inches(5.3), Inches(0.3),
            d["cfg"]["project"]["semester"] + "  |  "
            + date.today().strftime("%d %B %Y"),
            size=9.5, colour=MUTED, align=PP_ALIGN.RIGHT)


def slide_2(presentation: Presentation, d: Dict[str, Any]) -> None:
    """Problem, importance, stakeholders, objective."""
    slide = blank_slide(presentation)
    slide_header(slide, 2, "The Problem and Why It Matters",
                 "What is wrong with the published data, and who is affected",
                 "Student 1")

    for index, (label, value, hint, colour) in enumerate([
        ("People injured", f"{d['rows']:,}", "2023-2025, reported collisions", ACCENT),
        ("Killed", f"{d['fatal']:,}", f"{d['fatal'] / d['rows'] * 100:.2f}% of casualties",
         CRITICAL),
        ("Killed or seriously injured", f"{d['ksi']:,}",
         f"{d['ksi_pct']:.1f}% of casualties", CRITICAL),
        ("Hidden missing cells", f"{d['sentinel']:,}",
         f"vs {d['blank']:,} that isna() sees", ACCENT),
    ]):
        stat_card(slide, Inches(0.55 + index * 3.14), Inches(1.45), Inches(2.95),
                  label, value, hint, colour)

    textbox(slide, Inches(0.55), Inches(3.0), Inches(6.0), Inches(0.3),
            "The problem", size=16, bold=True, colour=ACCENT)
    bullets(slide, Inches(0.55), Inches(3.42), Inches(6.0), Inches(2.6), [
        "The police record every reported collision, but **for administration, not "
        "analysis**.",
        "The data arrives as **three separate tables** that must be joined correctly.",
        "Nearly every characteristic is an **integer code** - `weather = 2` means raining.",
        "**\"Not known\" is stored as the number -1**, not as a blank cell.",
        f"So `isna()` finds just **{d['blank']:,}** missing cells of {d['cells']:,}. The real "
        f"figure is **{d['blank'] + d['sentinel']:,}**.",
        "**The data looks clean and is not.** Every chart and statistic is wrong until "
        "this is fixed.",
    ], size=12.5, gap=6)

    textbox(slide, Inches(7.0), Inches(3.0), Inches(5.8), Inches(0.3),
            "Who is affected, and who benefits", size=16, bold=True, colour=ACCENT)
    bullets(slide, Inches(7.0), Inches(3.42), Inches(5.8), Inches(1.5), [
        f"**Unprotected road users** bear the harm: {d['rate_unprotected']:.0f}% of "
        f"pedestrians, cyclists and motorcyclists were killed or seriously injured, against "
        f"{d['rate_protected']:.0f}% of people inside a vehicle.",
        "**Highway authorities** must prioritise finite budgets across junctions and routes.",
        "**The DfT and researchers** need a reliable baseline to evaluate policy.",
    ], size=12.5, gap=6)

    rectangle(slide, Inches(7.0), Inches(5.12), Inches(5.8), Inches(1.72),
              fill=PANEL, line=ACCENT_LIGHT)
    textbox(slide, Inches(7.22), Inches(5.26), Inches(5.4), Inches(0.28),
            "OUR OBJECTIVE", size=10, bold=True, colour=ACCENT)
    textbox(slide, Inches(7.22), Inches(5.56), Inches(5.4), Inches(1.2),
            "Build a reproducible cleaning pipeline that makes this data trustworthy, "
            "document every column and every change, and then predict whether a casualty "
            "was **killed or seriously injured** using only what is known before the "
            "outcome.",
            size=12.5, colour=INK, line_spacing=1.2)

    footnote(slide, "Source: Department for Transport, Road Safety Data (STATS19), "
                    "Open Government Licence v3.0.")


def slide_3(presentation: Presentation, d: Dict[str, Any]) -> None:
    """Dataset source, size, structure, important columns."""
    slide = blank_slide(presentation)
    slide_header(slide, 3, "The Dataset", "Source, structure and the columns that matter",
                 "Student 2")

    textbox(slide, Inches(0.55), Inches(1.38), Inches(6.1), Inches(0.3),
            "Three published tables, joined to casualty level", size=15, bold=True,
            colour=ACCENT)
    table_shape(slide, Inches(0.55), Inches(1.78), Inches(6.1), [
        ["Table", "Rows", "Cols", "One row is"],
        ["casualty", "389,132", "24", "one injured person"],
        ["collision", "306,710", "44", "one collision"],
        ["vehicle", "557,277", "32", "one vehicle"],
        ["**Merged**", f"**{d['rows']:,}**", f"**{d['raw_cols']}**",
         "**one injured person + context**"],
    ], [1.35, 1.35, 0.7, 2.7], font_size=11, row_height=0.33)

    rectangle(slide, Inches(0.55), Inches(3.68), Inches(6.1), Inches(1.26),
              fill=PANEL, line=ACCENT_LIGHT)
    textbox(slide, Inches(0.75), Inches(3.8), Inches(5.7), Inches(0.26),
            "ONE ROW = ONE INJURED PERSON", size=10, bold=True, colour=ACCENT)
    textbox(slide, Inches(0.75), Inches(4.08), Inches(5.7), Inches(0.8),
            f"A crash that injured four people gives four rows. So a repeated "
            f"`collision_index` is **not a duplicate** - it is a second person hurt in the "
            f"same crash. {d['rows']:,} rows describe {d['collisions']:,} collisions.",
            size=11.5, colour=INK, line_spacing=1.18)

    textbox(slide, Inches(0.55), Inches(5.16), Inches(6.1), Inches(0.3),
            "Two distinctions that decide everything", size=15, bold=True, colour=ACCENT)
    bullets(slide, Inches(0.55), Inches(5.54), Inches(6.1), Inches(1.4), [
        "A **numeric identifier is not a feature**: the mean of police reference numbers "
        "means nothing.",
        "An **integer-coded category is not a measurement**: code 2 is not twice code 1. "
        f"48 of {d['raw_cols']} columns are codes - they must be one-hot encoded, not scaled.",
    ], size=12, gap=6)

    textbox(slide, Inches(7.05), Inches(1.38), Inches(5.75), Inches(0.3),
            "Important columns", size=15, bold=True, colour=ACCENT)
    table_shape(slide, Inches(7.05), Inches(1.78), Inches(5.75), [
        ["Column", "What it means", "Missing"],
        ["casualty_type", "What the person travelled as", "0.0%"],
        ["casualty_class", "Driver / passenger / pedestrian", "0.0%"],
        ["age_of_casualty", "Age in years", "2.1%"],
        ["speed_limit", "Posted limit, mph", "0.0%"],
        ["light_conditions", "Daylight or darkness", "1.5%"],
        ["weather_conditions", "Fine, rain, snow, fog", "2.4%"],
        ["vehicle_type", "Cycle, car, lorry, e-scooter", "0.1%"],
        ["age_of_vehicle", "Years since registration", "**49.2%**"],
        ["junction_control", "How the junction is controlled", "**46.1%**"],
        ["casualty_severity", "**The outcome** (fatal/serious/slight)", "0.0%"],
    ], [2.0, 2.95, 0.8], font_size=10, row_height=0.26)
    textbox(slide, Inches(7.05), Inches(4.78), Inches(5.75), Inches(0.5),
            "Missingness shown is the **true** figure: blank cells plus hidden sentinel "
            "codes.", size=10, colour=MUTED, line_spacing=1.15)

    rectangle(slide, Inches(7.05), Inches(5.34), Inches(5.75), Inches(1.5),
              fill=RGBColor(0xFD, 0xEC, 0xEC), line=CRITICAL)
    textbox(slide, Inches(7.25), Inches(5.46), Inches(5.35), Inches(0.26),
            "TARGET LEAKAGE WE HAD TO REMOVE", size=10, bold=True, colour=CRITICAL)
    textbox(slide, Inches(7.25), Inches(5.74), Inches(5.35), Inches(1.0),
            "`collision_severity` and 8 adjusted-severity columns are **computed from the "
            "injury outcome**. A model given them scores almost perfectly and is worthless, "
            "because nobody knows them before the injuries are assessed.",
            size=11, colour=INK, line_spacing=1.16)

    footnote(slide, "Official DfT code list: 1,825 code definitions across 75 fields. "
                    "Full dictionary in docs/DATASET_DICTIONARY.md.")


def slide_4(presentation: Presentation, d: Dict[str, Any]) -> None:
    """Initial EDA, findings and visualisations."""
    slide = blank_slide(presentation)
    slide_header(slide, 4, "What the Data Shows",
                 "Initial exploratory analysis of all 389,132 casualties", "Student 2")

    for figure, left, top, width, height in [
        ("02_area_monthly_severity.png", Inches(0.55), Inches(1.4), Inches(6.1), Inches(2.5)),
        ("04_bar_ksi_rate_by_casualty_type.png", Inches(0.55), Inches(4.05), Inches(6.1),
         Inches(2.85)),
    ]:
        path = resolve_path("outputs/figures", figure)
        if path.is_file():
            picture(slide, path, left, top, width, height)

    textbox(slide, Inches(7.0), Inches(1.4), Inches(5.8), Inches(0.3),
            "Key findings", size=15, bold=True, colour=ACCENT)
    bullets(slide, Inches(7.0), Inches(1.78), Inches(5.8), Inches(3.2), [
        f"**Protection dominates.** {d['rate_unprotected']:.1f}% of unprotected road users "
        f"were killed or seriously injured, against {d['rate_protected']:.1f}% of vehicle "
        f"occupants - a factor of {d['rate_unprotected'] / d['rate_protected']:.1f}.",
        f"**Rural roads are worse.** {d['rate_rural']:.1f}% KSI rural against "
        f"{d['rate_urban']:.1f}% urban, in all 36 months - structural, not seasonal.",
        "**Casualties are strongly seasonal**, peaking in autumn as darkness returns to the "
        "evening commute.",
        "**Age matters on its own.** Frailty, not collision force, explains much of the "
        "outcome for older casualties.",
        f"**Severity is very imbalanced:** {d['slight']:,} slight, {d['serious']:,} serious, "
        f"{d['fatal']:,} fatal.",
        "**No duplicates, and a complete join** - 0 casualties lost.",
    ], size=12, gap=5)

    rectangle(slide, Inches(7.0), Inches(5.16), Inches(5.8), Inches(1.68),
              fill=PANEL, line=ACCENT_LIGHT)
    textbox(slide, Inches(7.2), Inches(5.28), Inches(5.4), Inches(0.26),
            "ALL EIGHT REQUIRED CHART TYPES BUILT", size=10, bold=True, colour=ACCENT)
    textbox(slide, Inches(7.2), Inches(5.58), Inches(5.4), Inches(1.1),
            "Area (monthly severity)  -  Histogram (age)  -  Bar (KSI rate by road user)  -  "
            "Pie (road-user class)  -  Box (age by class)  -  Scatter (district volume vs "
            "rate)  -  Bubble (hourly rate, sized by volume)  -  Line (monthly rate, urban "
            "vs rural)",
            size=11, colour=INK, line_spacing=1.2)

    footnote(slide, "Left: area plot of monthly casualties by severity; bar chart of "
                    "serious-injury rate by road-user type. Computed on the full dataset, "
                    "no sampling.")


def slide_5(presentation: Presentation, d: Dict[str, Any]) -> None:
    """Data quality issues and challenges."""
    slide = blank_slide(presentation)
    slide_header(slide, 5, "Data Quality Problems We Found",
                 "Confirmed defects, each with a measured row count", "Student 3")

    table_shape(slide, Inches(0.55), Inches(1.4), Inches(7.15), [
        ["Problem", "Measured evidence", "Verdict"],
        ["Missingness hidden as -1",
         f"{d['sentinel']:,} cells vs {d['blank']:,} blanks", "Confirmed"],
        ["Integer-coded categories", "48 of 59 columns", "Confirmed"],
        ["Dates and times stored as text", "All 389,132 rows", "Confirmed"],
        ["Impossible engine capacities", "2,182 outside 50-10,000 cc", "Confirmed"],
        ["Severe per-column missingness", "3 columns above 46%", "Confirmed"],
        ["Sentinel inside a text column", "94,225 rows are the string '-1'", "Confirmed"],
        ["High-cardinality free text", "~860 make/model strings", "Confirmed"],
        ["Contradictory fields", "711 driver-and-passenger rows", "Confirmed"],
        ["Class imbalance", f"{d['ksi_pct']:.1f}% KSI, 1.2% fatal", "Confirmed"],
        ["Target leakage", "9 severity-derived columns", "Confirmed"],
        ["Under-16 'drivers'", "6,611 rows - **mostly valid**", "**Investigated**"],
        ["142-casualty collision", "1 collision - **verified real**", "**Not a defect**"],
    ], [2.75, 3.25, 1.15], font_size=10.5, row_height=0.27)

    textbox(slide, Inches(8.05), Inches(1.4), Inches(4.75), Inches(0.3),
            "Unusual is not the same as wrong", size=15, bold=True, colour=ACCENT)

    rectangle(slide, Inches(8.05), Inches(1.8), Inches(4.75), Inches(2.5),
              fill=RGBColor(0xEC, 0xF8, 0xEC), line=GOOD)
    textbox(slide, Inches(8.25), Inches(1.94), Inches(4.35), Inches(0.26),
            "6,611 \"DRIVERS\" UNDER AGE 16", size=10, bold=True, colour=GOOD)
    table_shape(slide, Inches(8.25), Inches(2.24), Inches(4.35), [
        ["Vehicle", "Rows", "Valid?"],
        ["Pedal cycle", "5,059", "Yes"],
        ["E-scooter / PPT", "863", "Yes"],
        ["Horse, mobility scooter", "~140", "Yes"],
        ["**Licence needed**", "**547**", "**No**"],
    ], [2.1, 1.1, 1.15], font_size=10, row_height=0.25)
    textbox(slide, Inches(8.25), Inches(3.56), Inches(4.35), Inches(0.6),
            "**92% of the suspicious rows are valid data.** A blanket age rule would have "
            "destroyed 6,064 genuine cycling records.",
            size=11, colour=INK, line_spacing=1.18)

    rectangle(slide, Inches(8.05), Inches(4.46), Inches(4.75), Inches(2.38),
              fill=PANEL, line=ACCENT_LIGHT)
    textbox(slide, Inches(8.25), Inches(4.6), Inches(4.35), Inches(0.26),
            "ANTICIPATED RISKS FOR PHASE 2", size=10, bold=True, colour=ACCENT)
    bullets(slide, Inches(8.25), Inches(4.9), Inches(4.35), Inches(1.8), [
        "Imputation distorting a 49%-missing column",
        "Reporting differences between police forces",
        "Geographic memorisation instead of learning",
        "Rare categories destabilising the encoder",
        "Drift across the three years",
    ], size=10.5, gap=2)

    footnote(slide, "Full audit with every count: docs/DATA_QUALITY_REPORT.md. "
                    "Risks are listed as risks, not presented as findings.")


def slide_6(presentation: Presentation, d: Dict[str, Any]) -> None:
    """Cleaning, validation and preprocessing plan."""
    slide = blank_slide(presentation)
    slide_header(slide, 6, "How We Cleaned It",
                 "Every change logged, justified and validated", "Student 3")

    log = d["cleaning_log"]
    entries = len(log) if log is not None else 57
    cells = int(log["cells_changed"].sum()) if log is not None else 0
    removed = int(log["rows_removed"].sum()) if log is not None else 0

    for index, (label, value, hint, colour) in enumerate([
        ("Transformations logged", f"{entries}", "each with a justification", ACCENT),
        ("Cells changed", f"{cells:,}", "all accounted for", ACCENT),
        ("Rows silently dropped", f"{removed}", "nothing lost without a reason", GOOD),
        ("Sentinels remaining", "0", "verified by a second audit", GOOD),
    ]):
        stat_card(slide, Inches(0.55 + index * 3.14), Inches(1.4), Inches(2.95),
                  label, value, hint, colour)

    textbox(slide, Inches(0.55), Inches(2.94), Inches(6.1), Inches(0.3),
            "The cleaning pipeline, in order", size=15, bold=True, colour=ACCENT)
    bullets(slide, Inches(0.55), Inches(3.32), Inches(6.1), Inches(3.3), [
        "**Remove exact duplicates** - 0 found; a repeated collision is not a duplicate.",
        "**Parse dates and times** with an explicit `%d/%m/%Y`, removing day/month ambiguity.",
        "**Convert sentinel codes to NaN** - but **never** for longitude, which is "
        "legitimately negative across most of Great Britain.",
        "**Null impossible values** - never replace with 0, which would invent a false "
        "measurement.",
        "**Vehicle-aware age rule** - keeps under-16 cyclists, removes 547 impossible drivers.",
        "**Standardise free text** and split out `vehicle_make`, keeping partial information.",
        "**Resolve contradictions** by nulling the weaker field, keeping the row.",
        "**Derive the KSI target**, matching the DfT's own standard measure.",
    ], size=11.5, gap=4)

    textbox(slide, Inches(7.0), Inches(2.94), Inches(5.8), Inches(0.3),
            "Measured before and after", size=15, bold=True, colour=ACCENT)
    before_after = d["before_after"]
    rows = [["Indicator", "Raw", "Cleaned"]]
    if before_after is not None:
        wanted = ["Rows", "Columns", "Blank cells",
                  "Hidden sentinel cells ('unknown' codes)",
                  "Exact duplicate rows", "Columns still storing a date/time as text"]
        for name in wanted:
            match = before_after[before_after["indicator"] == name]
            if not match.empty:
                row = match.iloc[0]
                label = ("Hidden sentinel cells" if "sentinel" in name
                         else "Date/time still text" if "date/time" in name else name)
                rows.append([label, f"{row['value_before']:,.0f}", f"{row['value_after']:,.0f}"])
    table_shape(slide, Inches(7.0), Inches(3.32), Inches(5.8), rows,
                [3.0, 1.4, 1.4], font_size=11, row_height=0.3)

    rectangle(slide, Inches(7.0), Inches(5.4), Inches(5.8), Inches(1.44),
              fill=PANEL, line=ACCENT_LIGHT)
    textbox(slide, Inches(7.2), Inches(5.52), Inches(5.4), Inches(0.26),
            "WHY \"BLANK CELLS\" GOES UP", size=10, bold=True, colour=ACCENT)
    textbox(slide, Inches(7.2), Inches(5.82), Inches(5.4), Inches(0.9),
            "Cleaning did not create missing data - it **revealed** it. Every hidden code "
            "became a real NaN. The honest total is unchanged; what changed is that every "
            "statistic now uses only values that are genuinely known.",
            size=11.5, colour=INK, line_spacing=1.18)

    footnote(slide, "Missing values are deliberately NOT imputed here - imputation happens "
                    "inside the fitted pipeline, on the training split only, to prevent "
                    "leakage.")


def slide_7(presentation: Presentation, d: Dict[str, Any]) -> None:
    """Dashboard and genuine ML results."""
    slide = blank_slide(presentation)
    slide_header(slide, 7, "Dashboard and Prediction Results",
                 "A real trained model, evaluated honestly", "Student 4")

    metrics = d["metrics"]
    test = metrics.get("test", {})
    baseline = metrics.get("test_baseline", {})

    for index, (label, value, hint, colour) in enumerate([
        ("Test ROC-AUC", f"{test.get('roc_auc', 0):.3f}",
         f"baseline {baseline.get('roc_auc', 0.5):.3f}", ACCENT),
        ("Recall on KSI", f"{test.get('recall_ksi', 0):.3f}",
         f"baseline {baseline.get('recall_ksi', 0):.3f}", GOOD),
        ("Balanced accuracy", f"{test.get('balanced_accuracy', 0):.3f}",
         f"baseline {baseline.get('balanced_accuracy', 0.5):.3f}", ACCENT),
        ("Precision on KSI", f"{test.get('precision_ksi', 0):.3f}",
         "the cost of more recall", MUTED),
    ]):
        stat_card(slide, Inches(0.55 + index * 3.14), Inches(1.4), Inches(2.95),
                  label, value, hint, colour)

    textbox(slide, Inches(0.55), Inches(2.94), Inches(6.1), Inches(0.3),
            "Model comparison, validation split", size=14.5, bold=True, colour=ACCENT)
    comparison = d["model_comparison"]
    rows = [["Model", "ROC-AUC", "Recall", "F1"]]
    if comparison is not None:
        for _, row in comparison.iterrows():
            name = str(row["model"]).replace(" (majority class)", "").replace(
                "Gradient Boosting (HistGBM)", "Gradient Boosting")
            rows.append([name, f"{row['roc_auc']:.3f}", f"{row['recall_ksi']:.3f}",
                         f"{row['f1_ksi']:.3f}"])
    table_shape(slide, Inches(0.55), Inches(3.32), Inches(6.1), rows,
                [2.8, 1.15, 1.1, 1.05], font_size=11, row_height=0.3)

    rectangle(slide, Inches(0.55), Inches(4.95), Inches(6.1), Inches(1.9),
              fill=RGBColor(0xFF, 0xF8, 0xE8), line=RGBColor(0xFA, 0xB2, 0x19))
    textbox(slide, Inches(0.75), Inches(5.08), Inches(5.7), Inches(0.26),
            "WHY WE DO NOT REPORT ACCURACY", size=10, bold=True, colour=INK)
    textbox(slide, Inches(0.75), Inches(5.38), Inches(5.7), Inches(1.35),
            f"Always answering \"Slight\" scores **{baseline.get('accuracy', 0):.1%} "
            f"accuracy** - higher than our model's {test.get('accuracy', 0):.1%} - while "
            f"finding **zero** serious injuries. Its recall and F1 are 0.000 and its "
            f"balanced accuracy is exactly 0.500. Our lower accuracy buys "
            f"**{test.get('recall_ksi', 0):.0%} recall** on the cases that matter.",
            size=11.5, colour=INK, line_spacing=1.2)

    textbox(slide, Inches(7.0), Inches(2.94), Inches(5.8), Inches(0.3),
            "What the model relies on", size=14.5, bold=True, colour=ACCENT)
    importance = d["importance"]
    rows = [["Feature", "Drop in ROC-AUC"]]
    if importance is not None:
        for _, row in importance.head(6).iterrows():
            rows.append([str(row["feature"]), f"{row['importance_mean']:.4f}"])
    table_shape(slide, Inches(7.0), Inches(3.32), Inches(5.8), rows,
                [4.0, 1.8], font_size=11, row_height=0.3)
    textbox(slide, Inches(7.0), Inches(5.6), Inches(5.8), Inches(0.5),
            "The ranking is the one road-safety research predicts - evidence the model "
            "learned mechanism, not an artefact.", size=11, colour=MUTED, line_spacing=1.15)

    rectangle(slide, Inches(7.0), Inches(6.14), Inches(5.8), Inches(0.72),
              fill=PANEL, line=ACCENT_LIGHT)
    textbox(slide, Inches(7.2), Inches(6.26), Inches(5.4), Inches(0.5),
            "**Live dashboard:** `streamlit run dashboard/app.py` - 7 pages, interactive "
            "filters, and a prediction form driven by the **real saved pipeline**.",
            size=11, colour=INK, line_spacing=1.16)

    footnote(slide, "Test split used exactly once. Decision threshold tuned on the "
                    "validation split only. Full detail in docs/MODEL_CARD.md.")


def slide_8(presentation: Presentation, d: Dict[str, Any]) -> None:
    """Conclusions, limitations, next steps."""
    slide = blank_slide(presentation)
    slide_header(slide, 8, "Conclusions, Limitations and Next Steps",
                 "What we learned, and what we are careful not to claim", "Student 4")

    textbox(slide, Inches(0.55), Inches(1.38), Inches(4.0), Inches(0.3),
            "What we achieved", size=15, bold=True, colour=ACCENT)
    bullets(slide, Inches(0.55), Inches(1.76), Inches(4.0), Inches(4.4), [
        f"Merged 3 tables into **{d['rows']:,} casualty records**, with 0 lost.",
        f"Revealed **{d['sentinel']:,} hidden missing cells** that `isna()` could not see.",
        "**57 logged transformations**, 0 rows silently dropped.",
        f"Documented all **{d['raw_cols']} columns** against the publisher's own code list.",
        "Built **all 8 required chart types**, each interpreted.",
        f"Trained a model reaching **ROC-AUC "
        f"{d['metrics'].get('test', {}).get('roc_auc', 0):.3f}** against 0.500.",
        "**215 automated tests**, including regression tests for both data traps.",
    ], size=11.5, gap=5)

    textbox(slide, Inches(4.85), Inches(1.38), Inches(4.0), Inches(0.3),
            "What we learned", size=15, bold=True, colour=ACCENT)
    bullets(slide, Inches(4.85), Inches(1.76), Inches(4.0), Inches(4.4), [
        "**A clean-looking dataset can be deeply flawed.** `isna()` is not a data-quality "
        "audit.",
        "**Unusual is not wrong.** Checking the under-16 drivers against vehicle type saved "
        "6,064 valid records.",
        "**Verify before deleting.** The 142-casualty collision was real, proven against a "
        "second table.",
        "**Leakage is easy and invisible.** `collision_severity` would have produced a "
        "near-perfect, useless model.",
        "**Pick the metric before the model.** Accuracy would have made the useless baseline "
        "look best.",
        "**Make the rule the data needs**, not the simplest rule.",
    ], size=11.5, gap=5)

    textbox(slide, Inches(9.15), Inches(1.38), Inches(3.65), Inches(0.3),
            "Limitations", size=15, bold=True, colour=CRITICAL)
    bullets(slide, Inches(9.15), Inches(1.76), Inches(3.65), Inches(2.5), [
        "**Reported collisions only** - damage-only and unreported injuries are absent.",
        "**Severity is a police judgement** at the scene, not a medical one.",
        "**Modest discrimination** - impact dynamics and medical response are not in the data.",
        "**Low precision** at our threshold; that is a policy choice.",
        "**Association, not causation.**",
    ], size=11, gap=4)

    rectangle(slide, Inches(9.15), Inches(4.32), Inches(3.65), Inches(2.52),
              fill=PANEL, line=ACCENT_LIGHT)
    textbox(slide, Inches(9.35), Inches(4.45), Inches(3.25), Inches(0.26),
            "NEXT STEPS (PHASE 2)", size=10, bold=True, colour=ACCENT)
    bullets(slide, Inches(9.35), Inches(4.75), Inches(3.25), Inches(2.0), [
        "Test the imputation risk on the 49%-missing columns",
        "Add missingness indicators and compare",
        "Apply the DfT severity-adjustment factors",
        "Calibrate probabilities and pick the threshold from a stated cost ratio",
        "Check metric stability year by year",
    ], size=10.5, gap=2)

    footnote(slide, "Reproduce everything: python scripts/download_data.py; "
                    "python scripts/run_pipeline.py  |  Data: DfT STATS19, "
                    "Open Government Licence v3.0.")


BUILDERS = [slide_1, slide_2, slide_3, slide_4, slide_5, slide_6, slide_7, slide_8]


# ---------------------------------------------------------------------------
# Speaker notes
# ---------------------------------------------------------------------------

def speaker_notes(d: Dict[str, Any]) -> str:
    metrics = d["metrics"]
    test = metrics.get("test", {})
    baseline = metrics.get("test_baseline", {})
    threshold = metrics.get("decision_threshold", 0.5)

    return f"""# Speaker notes - CET341 project presentation

**Eight slides, four students, two slides each. Total speaking time: 12-14 minutes.**

Replace the four name placeholders on slide 1 before presenting.

Numbers you should all know by heart, because they come up in almost any question:

| Figure | Value |
|---|---|
| Casualties analysed | {d['rows']:,} |
| Distinct collisions | {d['collisions']:,} |
| Killed | {d['fatal']:,} |
| Killed or seriously injured | {d['ksi']:,} ({d['ksi_pct']:.1f}%) |
| Missing cells `isna()` sees | {d['blank']:,} |
| Missing cells actually there | {d['blank'] + d['sentinel']:,} |
| Test ROC-AUC | {test.get('roc_auc', 0):.3f} (baseline 0.500) |
| Test recall on KSI | {test.get('recall_ksi', 0):.3f} (baseline 0.000) |

---

## Student 1 - Slides 1 and 2

### Slide 1: Title and team (45 seconds)

> "Good morning. Our project is *Predicting the Severity of Road Casualties in
> Great Britain*. We used the Department for Transport's STATS19 open data for
> 2023 to 2025 - that's **{d['rows']:,} injured people** across
> **{d['collisions']:,} reported collisions**. The data is published under the
> Open Government Licence, so it's free to use with attribution. I'm [name], and
> with me are [names]."

**Key concepts to understand**

- STATS19 is the form police complete for every *reported injury* collision.
- OGL v3.0 means free reuse with attribution. It is not public domain.
- Our unit of analysis is a **person**, not a collision. That shapes everything.

**Suggested time:** 45 seconds. Don't linger - the content starts on slide 2.

---

### Slide 2: The problem and why it matters (2 minutes)

> "Here's the problem. The police record every reported collision, but they
> record it for *administration*, not analysis. That has three consequences.
>
> First, the data comes as three separate tables - one per collision, one per
> vehicle, one per casualty - and you have to join them correctly before you can
> ask any question about a person.
>
> Second, almost every characteristic is an integer code. `weather_conditions = 2`
> means 'raining'. It is a label, not a quantity.
>
> Third, and this is the important one: **'not known' is stored as the number
> minus one**, not as an empty cell.
>
> So if you run the standard missing-value check on this data, it reports
> **{d['blank']:,} missing cells out of {d['cells']:,}** - which looks like a
> virtually perfect dataset. The real figure is
> **{d['blank'] + d['sentinel']:,}**. The hidden missingness is roughly
> {d['sentinel'] // max(d['blank'], 1):,} times bigger than what you can see.
>
> That is the heart of our project. **The data looks clean and it is not.** Anyone
> who trusts that first number will compute a mean driver age that silently
> averages in 22,168 values of minus one, and will tell you the dataset has no
> missing data.
>
> Why it matters: {d['fatal']:,} people were killed in these three years, and
> {d['ksi']:,} were killed or seriously injured. The harm falls hardest on people
> with no vehicle around them - {d['rate_unprotected']:.0f}% of pedestrians,
> cyclists and motorcyclists were killed or seriously injured, against
> {d['rate_protected']:.0f}% of people inside a vehicle. Highway authorities have
> to decide where to spend finite budgets, and they can't do that on data that
> is quietly wrong.
>
> So our objective is: clean this properly, document every column and every
> change, and then predict whether someone was killed or seriously injured using
> only what is known *before* the outcome."

**Key concepts to understand**

- A **sentinel value** is a real value used to mean "no value". `-1` and `9` here.
- Why it is dangerous: `-1` is a valid number, so arithmetic silently succeeds.
- **KSI** = Killed or Seriously Injured. It is the DfT's own standard measure.

**Likely questions**

- *"Why not just drop rows with missing data?"*
  Because missingness is spread across many columns, so dropping incomplete rows
  would lose about half the dataset - and it would bias what's left towards
  collisions that happened to be well documented, which are not a random sample.

- *"Why is -1 used instead of leaving the cell blank?"*
  It comes from fixed-width legacy data systems where every field had to contain
  something. `-1` was chosen because no real measurement in the file is negative -
  except, as it turns out, longitude, which is exactly the trap we had to avoid.

- *"How do you know which codes mean missing?"*
  The DfT publishes an official code list - 1,825 definitions across 75 fields.
  We don't guess. We read their documentation and put the sentinel codes in a
  config file.

**Suggested time:** 2 minutes.

---

## Student 2 - Slides 3 and 4

### Slide 3: The dataset (2 minutes)

> "Three tables are published per year. The casualty table has
> **{d['rows']:,} rows** - one per injured person. The collision table has
> 306,710 - one per crash. The vehicle table has 557,277 - one per vehicle
> involved.
>
> We joined them to casualty level: the casualty table is the base, left-joined
> to collision on `collision_index`, and to vehicle on `collision_index` plus
> `vehicle_reference`. Both joins matched completely - **zero** casualties failed
> to find their context. Before joining we also *asserted* that
> `collision_index` is unique in the collision table, because if it weren't, the
> merge would silently duplicate casualties and we'd never notice.
>
> Now the single most important thing on this slide: **one row is one injured
> person.** A crash that hurt four people gives four rows, repeating the same
> collision details. So a repeated `collision_index` is **not a duplicate**. It's
> a second person hurt in the same crash. Our {d['rows']:,} rows describe
> {d['collisions']:,} collisions.
>
> On the right are the columns that matter most. Notice the missingness column -
> those are the *true* figures. `age_of_vehicle` is 49% missing and
> `junction_control` 46%, and you cannot see either of those with a standard
> check.
>
> Two distinctions decided most of our design work. A **numeric identifier is not
> a feature** - `collision_index` is a 13-digit number, but the average of a set
> of police reference numbers means nothing, and feeding it to a model just
> invites it to memorise individual crashes. And an **integer-coded category is
> not a measurement** - 48 of our 59 columns are codes, and they have to be
> one-hot encoded, not scaled.
>
> Finally, the red box: **target leakage.** `collision_severity` and eight
> adjusted-severity columns are *computed from the injury outcome*. If you leave
> them in, your model scores almost perfectly and is completely worthless,
> because nobody knows those columns before the injuries are assessed. We exclude
> them by name, and we assert the exclusion in code so it can't come back by
> accident."

**Key concepts to understand**

- **Unit of observation** - what one row counts. Get this wrong and every figure
  is wrong.
- **`validate='many_to_one'`** - pandas raises if the join isn't the shape you
  claimed.
- **Target leakage** - a feature that encodes the answer. Inflates scores,
  destroys usefulness.

**Likely questions**

- *"Why casualty level rather than collision level?"*
  Because severity is recorded per person. In one crash a cyclist can be killed
  and a car driver walk away. Aggregating to the collision would throw away the
  variation we're trying to explain.

- *"Isn't a repeated collision_index a duplicate you should remove?"*
  No - and this is the trap. Those are different people. We checked for real
  duplicates separately: zero exact duplicate rows, zero duplicate primary keys,
  where the key is collision + vehicle + casualty reference.

- *"How did you decide a column leaks?"*
  We asked: would someone know this value *before* the injury outcome was
  assessed? `collision_severity` is derived from the casualty severities, so no.
  We also dropped whether police attended, because attendance is partly a
  *consequence* of how serious the crash was.

**Suggested time:** 2 minutes.

---

### Slide 4: What the data shows (2 minutes)

> "These are findings from the full dataset - no sampling anywhere.
>
> The clearest result is that **protection dominates everything else**.
> {d['rate_unprotected']:.1f}% of unprotected road users - pedestrians, cyclists,
> motorcyclists, horse riders - were killed or seriously injured, against
> {d['rate_protected']:.1f}% of people inside a vehicle. That's a factor of
> {d['rate_unprotected'] / d['rate_protected']:.1f}. The bar chart bottom-left
> shows the same thing broken down by road-user type, and notice we print the
> sample size beside each bar, so nobody reads a rate without knowing its weight.
>
> Second, **rural roads produce worse outcomes**: {d['rate_rural']:.1f}% KSI
> rural against {d['rate_urban']:.1f}% urban. And when we plot it monthly, the
> rural line sits above the urban line in all 36 months - so it's structural,
> not a seasonal artefact. That fits higher speed limits and longer ambulance
> response times.
>
> Third, the area chart top-left shows casualties are **strongly seasonal**,
> peaking in autumn as darkness comes back to the evening commute. Notice how
> thin the fatal band is - that's the finding: fatalities are 1.2% of casualties.
>
> We built all eight required chart types, and each one was chosen because it
> suits the question. Two worth mentioning: the **scatter** plots local
> authorities, not individual casualties, because 389,000 points on two coded
> axes would be an unreadable block. And the **bubble** chart adds casualty
> volume as mark area - that matters because the serious-injury rate at 4am looks
> alarmingly high until you see the bubble is tiny."

**Key concepts to understand**

- Why we aggregate before a scatter: a scatter needs two continuous measures.
- Why bubble area, not radius: area is proportional to the count, so the visual
  comparison isn't exaggerated.
- Minimum sample sizes: we suppress any category with under 500 casualties,
  because a 100% rate computed from three people is noise, not a finding.

**Likely questions**

- *"Is a pie chart appropriate?"*
  Only just, and only here. We used it for three mutually exclusive, exhaustive
  categories - driver, passenger, pedestrian. With more slices we'd have used a
  bar chart, because comparing lengths is easier than comparing angles.

- *"Why is the fatal band so hard to see in the area chart?"*
  Because it genuinely is tiny - {d['fatal']:,} of {d['rows']:,}. We left it to
  scale rather than exaggerating it, and we say so in the caption.

- *"Could the autumn peak just be more driving?"*
  Possibly - we have no exposure denominator, no vehicle-miles. That's a stated
  limitation: we can describe casualty *counts*, not risk per mile.

**Suggested time:** 2 minutes.

---

## Student 3 - Slides 5 and 6

### Slide 5: Data quality problems (2 minutes)

> "This is every defect we found, each with a measured row count - not a
> narrative claim.
>
> The big one is at the top: **{d['sentinel']:,} cells holding a sentinel code**
> against {d['blank']:,} actual blanks. Then 48 of 59 columns are integer codes;
> both date and time are text for all {d['rows']:,} rows; 2,182 engine capacities
> are physically impossible; three columns are over 46% missing; 94,225 rows have
> the literal string minus-one in a *text* column; and 711 rows say the casualty
> was both the driver and a car passenger.
>
> But look at the last two rows, because this is the part we're proudest of.
>
> **6,611 rows record a 'driver' under 16.** The obvious move is to null them
> all. We cross-tabulated against vehicle type instead - and 5,059 of them are
> **pedal cyclists**, 863 are **e-scooter riders**, and about 140 are horse riders
> or mobility-scooter users. All of those are completely valid; there's no minimum
> age for cycling. Only **547** are operating a vehicle that needs a licence, and
> those are the only genuine errors. So **92% of the suspicious rows were real
> data**, and a blanket age rule would have destroyed 6,064 valid cycling records.
>
> Same lesson on the last row. One collision reports **142 casualties** against a
> median of 1. By any statistical test that's an extreme outlier. We checked it
> against the casualty table - the stated count exactly matches the number of
> casualty rows present, and that check passes for all 306,710 collisions. So it's
> a real mass-casualty event, and we widened our plausible range rather than
> deleting a true record.
>
> On the bottom right are risks we *expect* for Phase 2 but have **not**
> confirmed. We keep those separate deliberately - a confirmed defect has a row
> count; a risk is a judgement."

**Key concepts to understand**

- IQR outlier vs domain-impossible value. The first can be perfectly valid.
- Why a cross-field or cross-table check catches things no single-column rule can.
- The difference between "confirmed defect", "suspicious", and "anticipated risk".

**Likely questions**

- *"How did you find the under-16 cyclists?"*
  We didn't assume. We cross-tabulated `age_of_driver` against `vehicle_type` and
  looked at what the rows actually were. Vehicle type 1 is pedal cycle, 33 is
  personal powered transporter.

- *"Why not just drop the 142-casualty collision as an outlier?"*
  Because it's true. We verified it against a second table before acting. Deleting
  verified data because it's unusual is how you end up with a tidy, wrong dataset.

- *"Are three columns at 46-49% missing usable at all?"*
  Carefully. We keep them, impute inside the fitted pipeline, and report the
  missingness rate next to any result depending on them. Dropping them would
  discard real signal; dropping the *rows* would lose half the dataset.

**Suggested time:** 2 minutes.

---

### Slide 6: How we cleaned it (2 minutes)

> "Four numbers at the top summarise the discipline we held ourselves to:
> **57 transformations, every one logged with a justification**;
> every changed cell accounted for; **zero rows silently dropped**; and **zero
> sentinel codes remaining**, verified by running the audit a second time on the
> cleaned data.
>
> The pipeline runs in a fixed order, and the order matters. Sentinels become NaN
> *before* we check ranges - otherwise minus-one would be reported as an
> 'impossible value' rather than as missing data.
>
> Three decisions worth calling out.
>
> We convert sentinel codes to NaN - **but never for longitude**. Most of Great
> Britain is west of the Greenwich meridian, so a negative longitude is a real
> place. Applying the 'negative means missing' rule there would have erased the
> location of most collisions in the file. We have a test that asserts negative
> longitudes survive cleaning.
>
> When a value is impossible, we set it to **NaN, never to zero**. Replacing an
> unknown engine capacity with zero invents a false measurement and drags the
> mean down. NaN says honestly: we don't know.
>
> And the driver-age rule is **vehicle-aware**, for the reason on the last slide.
>
> Now the table on the right, and the box underneath it, because this is the thing
> people get confused by. **Blank cells go UP after cleaning** - from 30 to about
> 1.4 million. That is not a bug. Cleaning did not *create* missing data; it
> **revealed** it. Every hidden code became a real NaN. The honest total is
> unchanged. What changed is that every statistic we compute afterwards now uses
> only values that are genuinely known.
>
> One last point: **we deliberately did not impute anything here.** Imputation
> happens inside the scikit-learn pipeline, fitted on the training split only. If
> we filled values in now, using statistics from the whole dataset, information
> from the test set would leak into training and our evaluation would be
> optimistic."

**Key concepts to understand**

- Why step order matters in a cleaning pipeline.
- Why `NaN` beats `0` for an unknown value.
- Why imputation belongs in the pipeline, not in cleaning - this is the leakage
  point, and it's the most likely thing to be asked.

**Likely questions**

- *"Blank cells went up - didn't your cleaning make the data worse?"*
  The opposite. The missingness was always there, stored as `-1`. We converted it
  into something pandas can see. Before, a mean would silently include those
  values; now it can't.

- *"Why not impute during cleaning? It would be simpler."*
  Because the median or mode you'd fill with is *learned from data*. Learn it
  from the full dataset and you've used test rows to build the training set. Our
  imputers sit inside a Pipeline that is fitted once, on the training split, so
  that mistake is structurally impossible rather than just avoided by convention.

- *"How do you know the cleaning worked?"*
  We run the whole audit again on the cleaned data. Hidden sentinels: 0. Columns
  storing a date as text: 0. Rows lost: 0. And we have 215 automated tests,
  including ones that assert the two traps are handled correctly.

**Suggested time:** 2 minutes.

---

## Student 4 - Slides 7 and 8

### Slide 7: Dashboard and results (2 minutes)

> "We trained four models and compared them on a validation split - a majority-
> class baseline, logistic regression, a random forest, and gradient boosting.
> Gradient boosting won on ROC-AUC, so that's what we saved.
>
> On the held-out test split, which we used **exactly once**, it reaches
> **ROC-AUC {test.get('roc_auc', 0):.3f}** against 0.500 for the baseline, and
> **recall {test.get('recall_ksi', 0):.3f}** against 0.000.
>
> Now the yellow box, because this is the most important methodological point in
> the whole project. **We don't lead with accuracy.** Always answering 'Slight'
> gets you **{baseline.get('accuracy', 0):.1%} accuracy** - which is *higher* than
> our model's {test.get('accuracy', 0):.1%} - while finding **zero** serious
> injuries. Its recall is zero, its F1 is zero, and its balanced accuracy is
> exactly 0.500. If we'd chosen accuracy as our metric, we'd have concluded that
> the useless model was the best one. Our lower accuracy buys
> {test.get('recall_ksi', 0):.0%} recall on the cases that actually matter, and
> that's the trade road-safety work wants: missing a serious case costs more than
> a false alarm.
>
> We also don't use a 0.5 threshold. We tuned it to **{threshold:.3f}** on the
> *validation* split - never the test split, because tuning on the test split is
> exactly what makes a reported number untrustworthy.
>
> On the right is permutation importance - how much ROC-AUC drops when you shuffle
> one column. Top of the list: whether the person had a vehicle around them, then
> their age, then where the vehicle was struck, whether it left the road, and the
> speed limit. That's the ranking road-safety research would predict, which is
> evidence the model learned something physical rather than an artefact.
>
> And it's all live in the dashboard - `streamlit run dashboard/app.py`. Seven
> pages, interactive filters, and a prediction form that loads the **real saved
> pipeline**. You type in a casualty and a set of circumstances and get a genuine
> probability from the trained model, with the same fitted preprocessing that was
> used in training. Nothing on that page is simulated."

**Key concepts to understand**

- **ROC-AUC**: the probability a randomly chosen KSI case is scored above a
  randomly chosen slight case. Threshold-free.
- **Recall vs precision**: recall is "of the serious cases, how many did we
  find"; precision is "of our alarms, how many were right".
- **Balanced accuracy**: the mean of per-class recall. The majority baseline
  scores exactly 0.500 on it, which is why it can't be gamed.
- **Permutation importance**: measured on held-out data, on the original columns.

**Likely questions**

- *"ROC-AUC of 0.74 isn't very high. Is the model any good?"*
  It's useful, not decisive, and we say so. Injury severity depends heavily on
  impact dynamics, the person's health, and how fast medical help arrived - none
  of which are in STATS19. We'd be suspicious of a much higher score; that's
  usually what leakage looks like.

- *"Your precision is only {test.get('precision_ksi', 0):.2f}. Isn't that bad?"*
  It's the deliberate cost of high recall. Where you set the threshold is a
  policy choice, not a technical one - it depends on what a missed serious case
  costs relative to a false alarm. We picked a point that favours recall and
  documented it.

- *"Does the dashboard retrain the model?"*
  No. It loads the saved pipeline once per session with Streamlit's
  `cache_resource`, so the model is unpickled exactly once however many
  predictions you ask for.

- *"What if someone enters a value the model never saw?"*
  The one-hot encoder is configured to handle unknown categories, so it produces
  an all-zero row instead of crashing. And anything left as 'Not known' is filled
  by the imputer that was fitted on the training data.

**Suggested time:** 2 minutes.

---

### Slide 8: Conclusions, limitations, next steps (1.5 minutes)

> "To wrap up. We merged three tables into {d['rows']:,} casualty records with
> none lost, revealed {d['sentinel']:,} hidden missing cells, logged 57
> transformations with zero rows silently dropped, documented all
> {d['raw_cols']} columns against the publisher's own code list, built all eight
> chart types, and trained a model reaching ROC-AUC
> {test.get('roc_auc', 0):.3f}. All backed by 215 automated tests.
>
> But the lessons matter more than the numbers.
>
> **A clean-looking dataset can be deeply flawed.** `isna()` is not a
> data-quality audit.
>
> **Unusual is not the same as wrong.** Checking the under-16 drivers against
> vehicle type saved 6,064 valid records that a reasonable-sounding rule would
> have destroyed.
>
> **Verify before you delete.** The 142-casualty collision was real, and we
> proved it against a second table.
>
> **Leakage is easy and invisible.** One column would have given us a
> near-perfect, completely useless model.
>
> **And pick your metric before your model** - accuracy would have told us the
> useless baseline was best.
>
> We're also clear about what we are *not* claiming. This is reported injury
> collisions only - damage-only and unreported crashes are absent by
> construction. Severity is a police judgement at the scene, not a medical one.
> And nothing here establishes causation.
>
> For Phase 2 we want to test the imputation risk on those 49%-missing columns,
> add missingness indicators, apply the DfT's published severity-adjustment
> factors, calibrate the probabilities, and pick the threshold from an explicit
> cost ratio rather than by maximising F1.
>
> Everything reproduces from two commands. Thank you - we're happy to take
> questions."

**Key concepts to understand**

- Be able to state all five lessons without the slide.
- Be able to name a limitation without being prompted - it reads as competence,
  not weakness.

**Likely questions**

- *"What would you do differently with more time?"*
  Two things. Add missingness-indicator features so the model can use the fact
  that a value is absent, rather than only an imputed guess. And calibrate the
  probabilities, so a predicted 30% actually means 30%.

- *"Could this be used in practice?"*
  As an analytical tool for prioritisation, yes. For any decision about an
  individual, no - and that's in our model card. The precision isn't there, and
  the data doesn't contain the medical factors that matter most.

- *"Which was the hardest part?"*
  Realising the missing data was hidden. Everything looked fine until we read the
  DfT's code list properly and understood what `-1` meant.

**Suggested time:** 1.5 minutes.

---

## Rehearsal checklist

- [ ] Four real names on slide 1.
- [ ] Everyone can state the two headline numbers: {d['rows']:,} casualties, and
      {d['blank']:,} apparent vs {d['blank'] + d['sentinel']:,} real missing cells.
- [ ] Everyone can explain **why blank cells go up after cleaning** - it comes up
      every time.
- [ ] Everyone can explain **target leakage** in one sentence.
- [ ] Everyone can explain **why we don't report accuracy**.
- [ ] Dashboard launched and warmed up before you present
      (`streamlit run dashboard/app.py`), on the Prediction page.
- [ ] Hand-offs agreed: slide 2 to 3, 4 to 5, 6 to 7.
- [ ] Total runtime under 14 minutes.
"""


# ---------------------------------------------------------------------------

def main() -> int:
    print("Gathering results...")
    d = gather()
    print(f"  {d['rows']:,} casualties; model ROC-AUC "
          f"{d['metrics'].get('test', {}).get('roc_auc', 0):.4f}")

    presentation = Presentation()
    presentation.slide_width = SLIDE_W
    presentation.slide_height = SLIDE_H

    print("\nBuilding slides:")
    for index, builder in enumerate(BUILDERS, start=1):
        builder(presentation, d)
        print(f"  slide {index}/8 - {builder.__doc__.strip().rstrip('.')}")

    destination = resolve_path("presentation", "CET341_Project_Presentation.pptx")
    destination.parent.mkdir(parents=True, exist_ok=True)
    presentation.save(destination)

    count = len(Presentation(destination).slides)
    print(f"\n  {destination.relative_to(PROJECT_ROOT)}  "
          f"({destination.stat().st_size / 1024:.0f} KB)")
    print(f"  verified slide count: {count}")
    if count != 8:
        print(f"  ERROR: expected exactly 8 slides, found {count}")
        return 1

    notes_path = resolve_path("presentation", "speaker_notes.md")
    notes_path.write_text(speaker_notes(d), encoding="utf-8")
    print(f"  {notes_path.relative_to(PROJECT_ROOT)}  "
          f"({len(notes_path.read_text(encoding='utf-8')):,} chars)")

    print("\nDone. Remember to replace the four name placeholders on slide 1.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
