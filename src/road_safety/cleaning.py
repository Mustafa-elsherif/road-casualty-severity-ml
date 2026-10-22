"""The cleaning pipeline.

Design rules that this module follows, and that the notebooks explain:

1. **The raw files are never touched.** Every function takes a DataFrame and
   returns a new one; nothing writes into ``data/raw``.
2. **Every change is logged.** :class:`CleaningLog` records what changed, why,
   and how many cells or rows it affected, so the report can quote real
   figures instead of claims.
3. **Nothing is dropped silently.** Rows are only removed when a documented
   rule says so, and the count is logged.
4. **Missing values are made honest, not filled in.** Cleaning converts hidden
   sentinel codes into real ``NaN``. Imputation happens later, inside the
   scikit-learn pipeline, fitted on the training split only - otherwise the
   imputed values would leak information between splits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import get_config
from .data_quality import NON_CODED_NUMERIC, sentinels_for
from .data_validation import (
    GB_BOUNDS,
    PLAUSIBLE_RANGES,
    PRIMARY_KEY,
    implausible_driver_age_mask,
)


# ---------------------------------------------------------------------------
# Cleaning log
# ---------------------------------------------------------------------------

@dataclass
class CleaningLog:
    """An ordered record of every transformation applied to the data."""

    entries: List[Dict[str, object]] = field(default_factory=list)

    def record(
        self,
        step: str,
        column: str,
        problem: str,
        action: str,
        rows_affected: int = 0,
        cells_changed: int = 0,
        rows_removed: int = 0,
        justification: str = "",
    ) -> None:
        self.entries.append(
            {
                "order": len(self.entries) + 1,
                "step": step,
                "column": column,
                "problem": problem,
                "action": action,
                "rows_affected": int(rows_affected),
                "cells_changed": int(cells_changed),
                "rows_removed": int(rows_removed),
                "justification": justification,
            }
        )

    def to_frame(self) -> pd.DataFrame:
        if not self.entries:
            return pd.DataFrame(
                columns=["order", "step", "column", "problem", "action",
                         "rows_affected", "cells_changed", "rows_removed", "justification"]
            )
        return pd.DataFrame(self.entries)

    def summary(self) -> str:
        frame = self.to_frame()
        if frame.empty:
            return "No transformations applied."
        return (
            f"{len(frame)} transformation(s) across {frame['column'].nunique()} column(s); "
            f"{int(frame['cells_changed'].sum()):,} cell(s) changed, "
            f"{int(frame['rows_removed'].sum()):,} row(s) removed."
        )


# ---------------------------------------------------------------------------
# Individual cleaning steps
# ---------------------------------------------------------------------------

def drop_exact_duplicates(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Remove rows that are identical in every column."""
    count = int(df.duplicated().sum())
    out = df.drop_duplicates(ignore_index=True) if count else df
    log.record(
        step="Duplicate removal",
        column="(all columns)",
        problem=f"{count:,} exactly duplicated row(s)",
        action="Dropped exact duplicates, keeping the first occurrence" if count
        else "No action needed - none found",
        rows_affected=count,
        rows_removed=count,
        justification=(
            "An identical casualty record repeated twice would double-count a real person "
            "and bias every statistic. Note that a repeated collision_index is NOT a "
            "duplicate: one crash can injure several people."
        ),
    )
    return out


def parse_datetime(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Turn the text ``date`` (DD/MM/YYYY) and ``time`` (HH:MM) into real types.

    The format is given explicitly rather than letting pandas infer it. With
    ``dayfirst`` inference, 03/04/2023 is ambiguous (3 April or 4 March); an
    explicit format makes the result deterministic and wrong parses visible.
    """
    out = df.copy()
    if "date" in out.columns:
        before_missing = int(out["date"].isna().sum())
        parsed = pd.to_datetime(out["date"], format="%d/%m/%Y", errors="coerce")
        failures = int(parsed.isna().sum()) - before_missing
        out["collision_date"] = parsed
        log.record(
            step="Type conversion",
            column="date -> collision_date",
            problem="Date stored as the text 'DD/MM/YYYY'; no date arithmetic possible",
            action="Parsed with the explicit format '%d/%m/%Y' into a datetime64 column",
            rows_affected=len(out),
            cells_changed=len(out),
            justification=(
                "An explicit format removes the day/month ambiguity that inference would "
                f"introduce. Unparseable values: {failures:,}."
            ),
        )
    if "time" in out.columns:
        times = out["time"].astype("string").str.strip()
        parsed_time = pd.to_datetime(times, format="%H:%M", errors="coerce")
        out["collision_hour"] = parsed_time.dt.hour.astype("Int8")
        failures = int(parsed_time.isna().sum())
        log.record(
            step="Type conversion",
            column="time -> collision_hour",
            problem="Time of day stored as the text 'HH:MM'",
            action="Parsed with the format '%H:%M' and extracted the hour (0-23) as Int8",
            rows_affected=len(out),
            cells_changed=len(out),
            justification=(
                "The hour is the part that matters analytically (rush hour, night-time "
                f"driving). Unparseable values: {failures:,}."
            ),
        )
    if {"collision_date", "collision_hour"}.issubset(out.columns):
        out["collision_datetime"] = out["collision_date"] + pd.to_timedelta(
            out["collision_hour"].astype("float"), unit="h"
        )
        log.record(
            step="Type conversion",
            column="collision_datetime",
            problem="Date and time of day held in two separate columns",
            action="Combined into a single datetime column at hour resolution",
            rows_affected=len(out),
            cells_changed=len(out),
            justification="A single timestamp makes time-series resampling straightforward.",
        )
    return out


def convert_sentinels_to_na(
    df: pd.DataFrame, log: CleaningLog, columns: Optional[List[str]] = None
) -> pd.DataFrame:
    """Replace documented "unknown" codes with real missing values.

    This is the single most important step for this dataset. Before it,
    ``df.isna().sum()`` is almost all zeros and a mean age of 38.8 silently
    includes thousands of -1 values. After it, every summary statistic is
    computed only over values that are actually known.

    Coordinates are excluded: a negative longitude is a real location west of
    Greenwich, not a sentinel.
    """
    out = df.copy()
    columns = columns if columns is not None else list(out.columns)
    for column in columns:
        if column not in out.columns or column in NON_CODED_NUMERIC:
            continue
        codes = sentinels_for(column)
        if not codes:
            continue
        series = out[column]
        if pd.api.types.is_numeric_dtype(series):
            mask = series.isin(codes)
        else:
            mask = series.astype("string").isin([str(c) for c in codes])
        changed = int(mask.sum())
        if not changed:
            continue
        out[column] = series.mask(mask)
        log.record(
            step="Hidden missing values",
            column=column,
            problem=f"{changed:,} cell(s) hold the 'unknown' code(s) {codes} instead of a blank",
            action="Replaced the sentinel code(s) with NaN",
            rows_affected=changed,
            cells_changed=changed,
            justification=(
                "The DfT code list documents these values as 'Data missing or out of range' / "
                "'Unknown'. Leaving them as numbers would corrupt every mean, correlation and "
                "chart, and would hide the real extent of missingness."
            ),
        )
    return out


def fix_implausible_values(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Set physically impossible measurements to missing (never to zero).

    Each rule is narrow and justified from the domain. Values that are merely
    unusual - a 93-year-old vehicle, a 105-year-old casualty - are kept,
    because being rare is not the same as being wrong.
    """
    out = df.copy()

    # --- Engine capacity -----------------------------------------------------
    if "engine_capacity_cc" in out.columns:
        cc = pd.to_numeric(out["engine_capacity_cc"], errors="coerce")
        low, high = PLAUSIBLE_RANGES["engine_capacity_cc"]
        mask = cc.notna() & ((cc < low) | (cc > high))
        changed = int(mask.sum())
        if changed:
            out["engine_capacity_cc"] = cc.mask(mask)
            log.record(
                step="Impossible values",
                column="engine_capacity_cc",
                problem=f"{changed:,} value(s) outside [{low}, {high}] cc",
                action="Set to NaN (treated as unknown), not to 0",
                rows_affected=changed,
                cells_changed=changed,
                justification=(
                    "No road-legal vehicle has an engine under 50 cc or over 10,000 cc, so these "
                    "are recording errors. Replacing them with 0 would invent a false "
                    "measurement and drag the mean down; NaN states honestly that we do not know."
                ),
            )

    # --- Driver age, judged against the vehicle type -------------------------
    if {"age_of_driver", "vehicle_type"}.issubset(out.columns):
        mask = implausible_driver_age_mask(out)
        changed = int(mask.sum())
        if changed:
            out["age_of_driver"] = pd.to_numeric(out["age_of_driver"], errors="coerce").mask(mask)
            log.record(
                step="Impossible values",
                column="age_of_driver",
                problem=f"{changed:,} driver(s) under 16 operating a vehicle that requires a licence",
                action="Set the age to NaN for those rows only",
                rows_affected=changed,
                cells_changed=changed,
                justification=(
                    "No GB licence category permits driving a motor vehicle under 16, so the age "
                    "is wrong. Crucially, the rule is vehicle-aware: an under-16 cyclist or "
                    "e-scooter rider is perfectly valid and is deliberately left untouched. A "
                    "blanket 'age < 16 is invalid' rule would have destroyed about 6,000 valid "
                    "cycling records."
                ),
            )

    # --- Other plain numeric ranges -----------------------------------------
    for column in ("age_of_casualty", "age_of_vehicle", "speed_limit",
                   "number_of_vehicles", "number_of_casualties"):
        if column not in out.columns:
            continue
        low, high = PLAUSIBLE_RANGES[column]
        values = pd.to_numeric(out[column], errors="coerce")
        mask = values.notna() & ((values < low) | (values > high))
        changed = int(mask.sum())
        if changed:
            out[column] = values.mask(mask)
            log.record(
                step="Impossible values",
                column=column,
                problem=f"{changed:,} value(s) outside the plausible range [{low}, {high}]",
                action="Set to NaN",
                rows_affected=changed,
                cells_changed=changed,
                justification="Outside what the quantity can physically take in this domain.",
            )

    # --- Coordinates ---------------------------------------------------------
    if {"longitude", "latitude"}.issubset(out.columns):
        lon = pd.to_numeric(out["longitude"], errors="coerce")
        lat = pd.to_numeric(out["latitude"], errors="coerce")
        mask = (
            (lon < GB_BOUNDS["lon_min"]) | (lon > GB_BOUNDS["lon_max"])
            | (lat < GB_BOUNDS["lat_min"]) | (lat > GB_BOUNDS["lat_max"])
        )
        changed = int(mask.sum())
        out["longitude"] = lon.mask(mask)
        out["latitude"] = lat.mask(mask)
        log.record(
            step="Impossible values",
            column="longitude, latitude",
            problem=f"{changed:,} coordinate pair(s) outside the Great Britain bounding box",
            action="Set both coordinates to NaN for those rows" if changed
            else "No action needed - all coordinates are inside Great Britain",
            rows_affected=changed,
            cells_changed=changed * 2,
            justification=(
                "Every collision in this dataset happened in Great Britain, so a point outside "
                "the bounding box cannot be right. The negative longitudes in this file are NOT "
                "errors - most of Great Britain lies west of the Greenwich meridian."
            ),
        )
    return out


def standardise_text(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Normalise the one free-text column and split it into make and model."""
    out = df.copy()
    column = "generic_make_model"
    if column not in out.columns:
        return out

    series = out[column].astype("string")
    stripped = series.str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
    changed = int((stripped.fillna("") != series.fillna("")).sum())
    out[column] = stripped
    log.record(
        step="Text standardisation",
        column=column,
        problem="Free-text make/model with inconsistent spacing and capitalisation",
        action="Trimmed, upper-cased and collapsed repeated whitespace",
        rows_affected=changed,
        cells_changed=changed,
        justification=(
            "'Ford Focus', 'FORD  FOCUS' and ' FORD FOCUS' are the same vehicle. Without "
            "normalisation they would be counted as three separate categories."
        ),
    )

    placeholder = out[column].isin(["-1", "", "NAN"]) | out[column].isna()
    changed = int(placeholder.sum())
    out[column] = out[column].mask(placeholder)
    log.record(
        step="Text standardisation",
        column=column,
        problem=f"{changed:,} value(s) are the placeholder '-1' or empty rather than a vehicle name",
        action="Replaced the placeholder with NaN",
        rows_affected=changed,
        cells_changed=changed,
        justification="A numeric missing-data sentinel stored inside a text column is still missing data.",
    )

    # "VOLVO MODEL MISSING" tells us the make but not the model. Keeping the
    # make is more useful than discarding the whole value.
    make = out[column].str.split(" ", n=1).str[0]
    model_missing = out[column].str.contains("MODEL MISSING", na=False)
    out["vehicle_make"] = make
    out["vehicle_model_known"] = (~model_missing & out[column].notna()).astype("Int8")
    log.record(
        step="Text standardisation",
        column="generic_make_model -> vehicle_make, vehicle_model_known",
        problem=f"{int(model_missing.sum()):,} value(s) say 'MODEL MISSING' after a valid make",
        action="Extracted the make into 'vehicle_make' and flagged model availability",
        rows_affected=int(model_missing.sum()),
        cells_changed=len(out),
        justification=(
            "The make is recorded even when the model is not, so partial information is kept "
            "rather than thrown away. 'vehicle_make' also has far lower cardinality than the "
            "full make+model string, which makes it usable as a model feature."
        ),
    )
    return out


def resolve_contradictions(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Fix records whose fields contradict one another."""
    out = df.copy()
    if {"casualty_class", "car_passenger"}.issubset(out.columns):
        cls = pd.to_numeric(out["casualty_class"], errors="coerce")
        passenger = pd.to_numeric(out["car_passenger"], errors="coerce")
        mask = (cls == 1) & (passenger > 0)
        changed = int(mask.sum())
        out["car_passenger"] = passenger.mask(mask)
        log.record(
            step="Logical consistency",
            column="car_passenger",
            problem=f"{changed:,} row(s) where the casualty is the driver (class 1) yet is coded as a car passenger",
            action="Set car_passenger to NaN on the contradictory rows" if changed
            else "No action needed - no contradictions found",
            rows_affected=changed,
            cells_changed=changed,
            justification=(
                "casualty_class is the more reliable of the two fields, so the passenger code is "
                "the one treated as unknown. The row itself is kept."
            ),
        )
    return out


def drop_uninformative_columns(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Remove columns that carry no usable information for this project."""
    out = df.copy()

    # Replaced by parsed equivalents.
    for column, replacement in (("date", "collision_date"), ("time", "collision_hour")):
        if column in out.columns and replacement in out.columns:
            out = out.drop(columns=[column])
            log.record(
                step="Column removal",
                column=column,
                problem="Superseded by a correctly typed column",
                action=f"Dropped; '{replacement}' now holds this information",
                justification="Keeping both the text and the parsed version invites them to drift apart.",
            )

    # age_band_of_casualty is a coarser recoding of age_of_casualty.
    if {"age_band_of_casualty", "age_of_casualty"}.issubset(out.columns):
        out = out.drop(columns=["age_band_of_casualty"])
        log.record(
            step="Column removal",
            column="age_band_of_casualty",
            problem="Redundant: a banded recoding of age_of_casualty",
            action="Dropped from the modelling dataset",
            justification=(
                "It is derived from age_of_casualty, so it adds no information while making the "
                "two columns able to disagree. The finer-grained age is kept."
            ),
        )
    return out


def add_target(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Derive the binary KSI target from ``casualty_severity``."""
    out = df.copy()
    cfg = get_config()["target"]
    source, name = cfg["source_column"], cfg["name"]
    if source not in out.columns:
        return out
    severity = pd.to_numeric(out[source], errors="coerce")
    out[name] = severity.isin([1, 2]).astype("int8")
    out["casualty_severity_label"] = severity.map(
        {1: "Fatal", 2: "Serious", 3: "Slight"}
    ).astype("category")
    positives = int(out[name].sum())
    log.record(
        step="Target creation",
        column=f"{source} -> {name}",
        problem="The three-class severity is very unevenly distributed (only ~1.2% fatal)",
        action="Derived a binary target: 1 = Killed or Seriously Injured (codes 1-2), 0 = Slight (code 3)",
        rows_affected=len(out),
        cells_changed=len(out),
        justification=(
            f"KSI is the standard road-safety outcome measure used by the DfT itself. Grouping "
            f"Fatal with Serious gives {positives:,} positive cases instead of ~4,800 fatalities, "
            "which is a learnable class balance, and it matches how road-safety policy is "
            "actually evaluated."
        ),
    )
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

#: The cleaning steps, in the order they must run. Order matters: sentinels
#: must become NaN before range checks, or -1 would be flagged as an
#: "impossible value" rather than as missing data.
PIPELINE_STEPS = (
    drop_exact_duplicates,
    parse_datetime,
    convert_sentinels_to_na,
    fix_implausible_values,
    standardise_text,
    resolve_contradictions,
    add_target,
    drop_uninformative_columns,
)


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningLog]:
    """Run the whole cleaning pipeline on a copy of *df*.

    Returns the cleaned DataFrame and the log of what was done. The input is
    never modified, which is what guarantees the raw data stays intact.
    """
    log = CleaningLog()
    out = df.copy()
    for step in PIPELINE_STEPS:
        out = step(out, log)
    return out, log
