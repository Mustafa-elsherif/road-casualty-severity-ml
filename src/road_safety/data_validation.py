"""Schema and integrity validation.

Validation answers a different question from cleaning. Cleaning *changes* the
data; validation only *checks* it and raises or reports. We run validation
immediately after loading (so a corrupted download is caught early) and again
after cleaning (so we can prove the cleaning did what we claimed).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .config import get_config

#: Business key of the casualty-level dataset: one row per casualty, where a
#: casualty is identified by its collision, the vehicle it relates to, and its
#: own reference number within that collision.
PRIMARY_KEY: Tuple[str, ...] = ("collision_index", "vehicle_reference", "casualty_reference")

#: Great Britain bounding box, used to decide whether a coordinate is usable.
#: Lands End / Shetland / Norfolk give the practical extremes.
GB_BOUNDS = {"lon_min": -8.65, "lon_max": 1.80, "lat_min": 49.85, "lat_max": 60.90}

#: Plausible physical ranges, from the domain rather than from the data. A
#: value outside these cannot be a real measurement and is treated as unknown.
PLAUSIBLE_RANGES: Dict[str, Tuple[float, float]] = {
    "age_of_casualty": (0, 110),
    "age_of_driver": (0, 110),
    "age_of_vehicle": (0, 100),
    "engine_capacity_cc": (50, 10_000),
    "speed_limit": (10, 70),
    "number_of_vehicles": (1, 50),
    # The upper bound is deliberately generous. Great Britain records very rare
    # mass-casualty collisions: the largest in 2023-2025 injured 142 people in
    # a single event, and that figure was verified against the number of
    # casualty rows actually present for that collision. A tighter bound such
    # as 100 would have wrongly deleted a genuine record.
    "number_of_casualties": (1, 200),
    "day_of_week": (1, 7),
}

#: Vehicle types that may legally be used by someone under 16, so a very young
#: "driver" is not an error for these. Codes come from the official code list.
NO_LICENCE_VEHICLE_TYPES = {
    1,    # Pedal cycle
    16,   # Ridden horse
    22,   # Mobility scooter
    33,   # Personal powered transporter (e-scooter and similar)
    90,   # Other vehicle
}

#: Minimum age at which a motor vehicle may be ridden/driven in Great Britain
#: (16 for a moped; 17 for a car). We use the lower bound so that we only flag
#: values that are impossible under any licence category.
MIN_MOTOR_VEHICLE_AGE = 16


@dataclass
class ValidationResult:
    """Outcome of a validation run: a list of problems, not an exception."""

    checks_run: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def add_error(self, message: str) -> None:
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)

    def summary(self) -> str:
        status = "PASSED" if self.ok else "FAILED"
        return (
            f"Validation {status}: {self.checks_run} checks, "
            f"{len(self.errors)} error(s), {len(self.warnings)} warning(s)"
        )

    def report(self) -> str:
        lines = [self.summary()]
        for message in self.errors:
            lines.append(f"  ERROR   {message}")
        for message in self.warnings:
            lines.append(f"  WARNING {message}")
        return "\n".join(lines)


def expected_columns() -> List[str]:
    """Columns the analysis dataset must contain, from the loader's selections."""
    from .data_loader import CASUALTY_COLUMNS, COLLISION_COLUMNS, VEHICLE_COLUMNS

    ordered: List[str] = []
    for group in (CASUALTY_COLUMNS, COLLISION_COLUMNS, VEHICLE_COLUMNS):
        for column in group:
            if column not in ordered:
                ordered.append(column)
    return ordered


#: Columns that cleaning deliberately removes, together with what replaces
#: them. The cleaned data must therefore be validated against its own schema,
#: not against the raw one - otherwise a successful cleaning step would be
#: reported as a validation failure.
REPLACED_BY_CLEANING = {
    "date": "collision_date",
    "time": "collision_hour",
    "age_band_of_casualty": "age_of_casualty",
}


def expected_columns_after_cleaning() -> List[str]:
    """The schema the cleaned dataset must satisfy."""
    kept = [c for c in expected_columns() if c not in REPLACED_BY_CLEANING]
    return [*kept, "collision_date", "collision_hour", "is_ksi"]


def validate_schema(df: pd.DataFrame, required: Optional[Sequence[str]] = None) -> ValidationResult:
    """Check that the required columns are present and are not entirely empty."""
    result = ValidationResult()
    required = list(required) if required is not None else expected_columns()

    result.checks_run += 1
    missing = [c for c in required if c not in df.columns]
    if missing:
        result.add_error(f"{len(missing)} required column(s) absent: {missing}")

    result.checks_run += 1
    if df.empty:
        result.add_error("The dataset has no rows.")

    for column in required:
        if column in df.columns:
            result.checks_run += 1
            if df[column].isna().all():
                result.add_error(f"Column '{column}' is entirely missing (100% null).")
    return result


def validate_primary_key(df: pd.DataFrame, key: Sequence[str] = PRIMARY_KEY) -> ValidationResult:
    """Check that *key* uniquely identifies a row and contains no nulls."""
    result = ValidationResult()
    key = [c for c in key if c in df.columns]

    result.checks_run += 1
    if not key:
        result.add_error("None of the primary-key columns are present.")
        return result

    result.checks_run += 1
    null_keys = int(df[key].isna().any(axis=1).sum())
    if null_keys:
        result.add_error(f"{null_keys:,} row(s) have a null in the primary key {tuple(key)}.")

    result.checks_run += 1
    duplicates = int(df.duplicated(subset=key).sum())
    if duplicates:
        result.add_error(f"{duplicates:,} duplicate primary-key value(s) for {tuple(key)}.")
    return result


def validate_ranges(
    df: pd.DataFrame,
    ranges: Optional[Dict[str, Tuple[float, float]]] = None,
) -> ValidationResult:
    """Check numeric columns against domain-plausible ranges.

    Out-of-range values are reported as *warnings*, not errors: in the raw data
    they are expected (STATS19 uses -1 for "unknown"), and the point of the
    check is to quantify them before and after cleaning.
    """
    result = ValidationResult()
    ranges = ranges if ranges is not None else PLAUSIBLE_RANGES
    for column, (low, high) in ranges.items():
        if column not in df.columns:
            continue
        result.checks_run += 1
        values = pd.to_numeric(df[column], errors="coerce")
        offending = int(((values < low) | (values > high)).sum())
        if offending:
            share = offending / len(df) * 100
            result.add_warning(
                f"'{column}': {offending:,} value(s) ({share:.2f}%) outside the "
                f"plausible range [{low}, {high}]."
            )
    return result


def validate_coordinates(df: pd.DataFrame) -> ValidationResult:
    """Check that longitude/latitude fall inside Great Britain.

    Longitude is legitimately negative west of Greenwich, so a negative value
    here is *not* a missing-data sentinel. This check exists to make that
    distinction explicit.
    """
    result = ValidationResult()
    if not {"longitude", "latitude"}.issubset(df.columns):
        return result
    result.checks_run += 1
    lon = pd.to_numeric(df["longitude"], errors="coerce")
    lat = pd.to_numeric(df["latitude"], errors="coerce")
    outside = (
        (lon < GB_BOUNDS["lon_min"]) | (lon > GB_BOUNDS["lon_max"])
        | (lat < GB_BOUNDS["lat_min"]) | (lat > GB_BOUNDS["lat_max"])
    )
    count = int(outside.sum())
    if count:
        result.add_warning(f"{count:,} coordinate pair(s) fall outside the Great Britain bounding box.")
    return result


def implausible_driver_age_mask(df: pd.DataFrame) -> pd.Series:
    """Rows where the driver's age is impossible *for that vehicle type*.

    A 10-year-old recorded as the "driver" of a pedal cycle is perfectly
    normal; a 10-year-old recorded as the driver of a car is not. Applying a
    blanket age rule would therefore destroy thousands of valid cycling
    records, which is why this check is vehicle-aware.
    """
    if not {"age_of_driver", "vehicle_type"}.issubset(df.columns):
        return pd.Series(False, index=df.index)
    age = pd.to_numeric(df["age_of_driver"], errors="coerce")
    vtype = pd.to_numeric(df["vehicle_type"], errors="coerce")
    needs_licence = ~vtype.isin(NO_LICENCE_VEHICLE_TYPES)
    return (age >= 0) & (age < MIN_MOTOR_VEHICLE_AGE) & needs_licence


def validate_casualty_count_consistency(df: pd.DataFrame) -> ValidationResult:
    """Cross-table check: does ``number_of_casualties`` match reality?

    ``number_of_casualties`` is recorded on the collision table, while the
    casualty table holds one row per injured person. The two must agree. This
    is a referential-integrity check that no single-column rule could express,
    and it is what lets us say that an extreme value such as 142 casualties is
    a genuine mass-casualty event rather than a typing error.
    """
    result = ValidationResult()
    if not {"collision_index", "number_of_casualties", "casualty_reference"}.issubset(df.columns):
        return result
    result.checks_run += 1
    grouped = df.groupby("collision_index").agg(
        actual=("casualty_reference", "size"),
        stated=("number_of_casualties", "first"),
    )
    mismatched = int((grouped["actual"] != grouped["stated"]).sum())
    if mismatched:
        result.add_error(
            f"{mismatched:,} of {len(grouped):,} collision(s) state a casualty count that "
            "disagrees with the number of casualty rows present."
        )
    return result


def validate_no_leakage(feature_names: Sequence[str]) -> ValidationResult:
    """Fail if any severity-derived column reached the model's feature list."""
    result = ValidationResult()
    forbidden = set(get_config()["leakage_columns"])
    result.checks_run += 1
    found = sorted({f for f in feature_names if f in forbidden})
    # Also catch engineered names that embed a forbidden column, e.g. one-hot
    # columns such as "collision_severity_2".
    result.checks_run += 1
    embedded = sorted(
        {f for f in feature_names
         if f not in found and any(f.startswith(bad + "_") for bad in forbidden)}
    )
    if found:
        result.add_error(f"Target-leaking column(s) present in the feature set: {found}")
    if embedded:
        result.add_error(f"Feature(s) derived from a leaking column: {embedded}")
    return result


def validate_all(
    df: pd.DataFrame,
    stage: str = "raw",
    complete_dataset: bool = True,
) -> ValidationResult:
    """Run every structural check and merge the results into one report.

    Parameters
    ----------
    stage:
        ``"raw"`` validates against the published schema; ``"clean"`` validates
        against :func:`expected_columns_after_cleaning`, which accounts for the
        columns cleaning replaces.
    complete_dataset:
        Set to False when only part of each table was read (the ``--quick``
        smoke test). The casualty-count cross-check is then skipped, because
        truncating the three tables independently breaks the relationship by
        construction - it would report a data defect that does not exist.
    """
    required = expected_columns_after_cleaning() if stage == "clean" else expected_columns()
    parts = [
        validate_schema(df, required),
        validate_primary_key(df),
        validate_ranges(df),
        validate_coordinates(df),
    ]
    if complete_dataset:
        parts.append(validate_casualty_count_consistency(df))

    combined = ValidationResult()
    for part in parts:
        combined.checks_run += part.checks_run
        combined.errors.extend(part.errors)
        combined.warnings.extend(part.warnings)
    return combined
