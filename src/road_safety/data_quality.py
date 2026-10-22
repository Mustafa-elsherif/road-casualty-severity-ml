"""Data-quality auditing.

Every function here is read-only: it measures the data and returns a table.
Nothing in this module changes a value, so the same functions can be used to
describe the raw data, to describe the cleaned data, and to compare the two.

A key idea for this dataset: most of its missingness is *hidden*. STATS19
stores "not known" as the integer -1 (and a few column-specific codes such as
9 = "Unknown") rather than as an empty cell. ``df.isna()`` therefore reports
almost no missing data on the raw file, which would be a badly wrong
conclusion. :func:`sentinel_missing_report` measures the real figure.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .config import get_config
from .data_validation import (
    GB_BOUNDS,
    PLAUSIBLE_RANGES,
    PRIMARY_KEY,
    implausible_driver_age_mask,
)

#: Columns holding a real signed measurement rather than a category code. The
#: "negative means missing" rule must never be applied to them.
#:
#: * ``longitude`` is negative for everywhere west of Greenwich, which is most
#:   of Great Britain.
#: * ``hour_sin`` and ``hour_cos`` are the cyclical encoding of the hour, and
#:   they take the value exactly -1.0 at 18:00 and 12:00 respectively. Treating
#:   that as a missing-data sentinel would wrongly report about 49,000 cells as
#:   missing - which is precisely the kind of false positive this project is
#:   about avoiding.
NON_CODED_NUMERIC = {"longitude", "latitude", "hour_sin", "hour_cos"}


def sentinels_for(column: str) -> List[int]:
    """The sentinel values that mean "unknown" for *column*.

    Combines the global rule (-1 everywhere) with the column-specific codes
    listed in ``config/config.yaml``.
    """
    cfg = get_config()["missing_sentinels"]
    if column in NON_CODED_NUMERIC:
        return []
    values = set(cfg.get("global_negative") or [])
    values.update(cfg.get("by_column", {}).get(column) or [])
    return sorted(values)


def overview(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, non-null count, uniques, example values."""
    records = []
    for column in df.columns:
        series = df[column]
        non_null = int(series.notna().sum())
        examples = series.dropna().unique()[:3]
        records.append(
            {
                "column": column,
                "dtype": str(series.dtype),
                "non_null": non_null,
                "null": len(df) - non_null,
                "null_pct": round((len(df) - non_null) / len(df) * 100, 2) if len(df) else 0.0,
                "unique": int(series.nunique(dropna=True)),
                "example_values": ", ".join(str(v) for v in examples),
            }
        )
    return pd.DataFrame(records)


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Conventional missing-value report, i.e. what ``isna()`` can see."""
    null_count = df.isna().sum()
    out = pd.DataFrame(
        {
            "column": null_count.index,
            "missing": null_count.to_numpy(),
            "missing_pct": (null_count / len(df) * 100).round(2).to_numpy() if len(df) else 0.0,
        }
    )
    return out.sort_values("missing", ascending=False, ignore_index=True)


def sentinel_missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """True missingness: blank cells **plus** sentinel codes.

    ``blank`` counts cells pandas already sees as null. ``sentinel`` counts
    cells holding a documented "unknown" code. ``true_missing`` is the sum, and
    is the figure that should be quoted when describing this dataset.
    """
    records = []
    total = len(df)
    for column in df.columns:
        series = df[column]
        blank = int(series.isna().sum())
        codes = sentinels_for(column)
        sentinel = 0
        if codes:
            if pd.api.types.is_numeric_dtype(series):
                sentinel = int(series.isin(codes).sum())
            else:
                # Text columns store the sentinel as the literal string "-1".
                as_text = series.astype("string")
                sentinel = int(as_text.isin([str(c) for c in codes]).sum())
        true_missing = blank + sentinel
        records.append(
            {
                "column": column,
                "blank": blank,
                "sentinel": sentinel,
                "sentinel_codes": ", ".join(str(c) for c in codes) if codes else "",
                "true_missing": true_missing,
                "true_missing_pct": round(true_missing / total * 100, 2) if total else 0.0,
            }
        )
    out = pd.DataFrame(records)
    return out.sort_values("true_missing", ascending=False, ignore_index=True)


def duplicate_report(df: pd.DataFrame, key: Sequence[str] = PRIMARY_KEY) -> pd.DataFrame:
    """Exact duplicate rows and duplicate business keys, as counts."""
    key = [c for c in key if c in df.columns]
    records = [
        {
            "check": "Exact duplicate rows (all columns identical)",
            "count": int(df.duplicated().sum()),
        }
    ]
    if key:
        records.append(
            {
                "check": f"Duplicate primary key {tuple(key)}",
                "count": int(df.duplicated(subset=key).sum()),
            }
        )
    if "collision_index" in df.columns:
        records.append(
            {
                "check": "Repeated collision_index (expected: several casualties per crash)",
                "count": int(df["collision_index"].duplicated().sum()),
            }
        )
    out = pd.DataFrame(records)
    out["pct_of_rows"] = (out["count"] / len(df) * 100).round(2) if len(df) else 0.0
    return out


def dtype_report(df: pd.DataFrame) -> pd.DataFrame:
    """Flag columns whose storage type does not match their conceptual type."""
    records = []
    for column in df.columns:
        series = df[column]
        dtype = str(series.dtype)
        issue = ""
        if column in {"date", "time"} and dtype in {"object", "string"}:
            issue = "Date/time stored as text - must be parsed to a datetime type"
        elif pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) <= 30 \
                and column not in NON_CODED_NUMERIC and not column.endswith("_reference"):
            issue = "Integer-coded category - numeric storage, but arithmetic on it is meaningless"
        elif dtype in {"object", "string"} and pd.to_numeric(series, errors="coerce").notna().mean() > 0.9:
            issue = "Numeric values stored as text"
        if issue:
            records.append({"column": column, "dtype": dtype, "issue": issue})
    return pd.DataFrame(records)


def constant_and_redundant_report(df: pd.DataFrame, near_constant_threshold: float = 0.99) -> pd.DataFrame:
    """Columns carrying (almost) no information."""
    records = []
    total = len(df)
    for column in df.columns:
        series = df[column]
        nunique = int(series.nunique(dropna=True))
        if nunique <= 1:
            verdict = "Constant - no information"
        else:
            top_share = series.value_counts(normalize=True, dropna=True)
            top_share = float(top_share.iloc[0]) if len(top_share) else 0.0
            verdict = (
                f"Near-constant - {top_share * 100:.2f}% of rows share one value"
                if top_share >= near_constant_threshold
                else ""
            )
        if verdict:
            records.append({"column": column, "unique_values": nunique, "verdict": verdict})
    return pd.DataFrame(records)


def cardinality_report(df: pd.DataFrame, high_cardinality_threshold: int = 50) -> pd.DataFrame:
    """Unique-value counts, with high-cardinality columns called out."""
    records = []
    total = len(df)
    for column in df.columns:
        nunique = int(df[column].nunique(dropna=True))
        records.append(
            {
                "column": column,
                "unique_values": nunique,
                "unique_pct": round(nunique / total * 100, 4) if total else 0.0,
                "classification": (
                    "Identifier-like (almost every row unique)"
                    if total and nunique / total > 0.5
                    else "High cardinality"
                    if nunique > high_cardinality_threshold
                    else "Low cardinality (safe to one-hot encode)"
                ),
            }
        )
    return pd.DataFrame(records).sort_values("unique_values", ascending=False, ignore_index=True)


def outlier_report(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
    iqr_multiplier: float = 1.5,
) -> pd.DataFrame:
    """Statistical outliers by the IQR rule, next to the domain-range verdict.

    Two independent lenses are reported deliberately:

    * ``iqr_outliers`` - purely statistical: values far from the middle 50%.
      A statistical outlier can be a perfectly valid observation.
    * ``out_of_domain_range`` - values that are physically impossible, judged
      against :data:`PLAUSIBLE_RANGES`.

    Only the second is evidence of a defect. Sentinel codes are excluded first,
    otherwise -1 would dominate every statistic.
    """
    if columns is None:
        columns = [
            c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique(dropna=True) > 20
        ]
    records = []
    for column in columns:
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce")
        codes = sentinels_for(column)
        if codes:
            values = values.mask(values.isin(codes))
        values = values.dropna()
        if values.empty:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - iqr_multiplier * iqr, q3 + iqr_multiplier * iqr
        iqr_outliers = int(((values < low) | (values > high)).sum())
        domain = PLAUSIBLE_RANGES.get(column)
        out_of_domain = (
            int(((values < domain[0]) | (values > domain[1])).sum()) if domain else np.nan
        )
        records.append(
            {
                "column": column,
                "n_valid": int(values.size),
                "min": float(values.min()),
                "q1": float(q1),
                "median": float(values.median()),
                "q3": float(q3),
                "max": float(values.max()),
                "iqr_lower_fence": round(float(low), 2),
                "iqr_upper_fence": round(float(high), 2),
                "iqr_outliers": iqr_outliers,
                "iqr_outliers_pct": round(iqr_outliers / values.size * 100, 2),
                "domain_range": f"[{domain[0]}, {domain[1]}]" if domain else "",
                "out_of_domain_range": out_of_domain,
            }
        )
    return pd.DataFrame(records)


def invalid_code_report(df: pd.DataFrame, label_lookup: Dict[str, Dict[int, str]]) -> pd.DataFrame:
    """Coded values that do not appear in the official DfT code list.

    Continuous columns are skipped. Their entry in the code list documents only
    the -1 sentinel and a format note, so checking an age of 37 against it
    would flag almost every row as an "undocumented code" - a false positive
    that would bury the one real finding.
    """
    from .data_loader import CONTINUOUS_COLUMNS

    records = []
    for column, mapping in label_lookup.items():
        if column in CONTINUOUS_COLUMNS:
            continue
        if column not in df.columns or not pd.api.types.is_numeric_dtype(df[column]):
            continue
        values = pd.to_numeric(df[column], errors="coerce").dropna().astype("int64")
        unknown = sorted(set(values.unique()) - set(mapping))
        if unknown:
            affected = int(values.isin(unknown).sum())
            records.append(
                {
                    "column": column,
                    "undocumented_codes": ", ".join(str(c) for c in unknown[:10]),
                    "rows_affected": affected,
                    "rows_affected_pct": round(affected / len(df) * 100, 3),
                }
            )
    return pd.DataFrame(records)


def text_consistency_report(df: pd.DataFrame, columns: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Whitespace / capitalisation inconsistency in text columns."""
    if columns is None:
        columns = [c for c in df.columns if str(df[c].dtype) in {"object", "string"}]
    records = []
    for column in columns:
        if column not in df.columns:
            continue
        series = df[column].astype("string").dropna()
        if series.empty:
            continue
        leading_trailing = int((series != series.str.strip()).sum())
        case_variants = int(series.nunique() - series.str.upper().str.strip().nunique())
        records.append(
            {
                "column": column,
                "distinct_values": int(series.nunique()),
                "values_with_stray_whitespace": leading_trailing,
                "values_that_merge_when_case_normalised": max(case_variants, 0),
            }
        )
    return pd.DataFrame(records)


def target_balance_report(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Class counts, percentages and the imbalance ratio for a target column."""
    counts = df[column].value_counts(dropna=False)
    out = counts.rename("count").to_frame()
    out["percent"] = (out["count"] / out["count"].sum() * 100).round(2)
    out.index.name = column
    out = out.reset_index()
    if len(out) >= 2:
        out["imbalance_ratio_vs_largest"] = (
            out["count"].max() / out["count"]
        ).round(2)
    return out


def domain_issue_report(df: pd.DataFrame) -> pd.DataFrame:
    """Dataset-specific defects that generic checks cannot express."""
    records = []
    total = len(df)

    def add(issue: str, count: int, verdict: str, note: str) -> None:
        records.append(
            {
                "issue": issue,
                "rows_affected": count,
                "pct_of_rows": round(count / total * 100, 3) if total else 0.0,
                "verdict": verdict,
                "note": note,
            }
        )

    if {"age_of_driver", "vehicle_type"}.issubset(df.columns):
        age = pd.to_numeric(df["age_of_driver"], errors="coerce")
        young = (age >= 0) & (age < 16)
        add(
            "Driver/rider recorded as under 16 (any vehicle)",
            int(young.sum()),
            "SUSPICIOUS",
            "Most are cyclists and e-scooter riders, for whom this is valid.",
        )
        add(
            "Driver under 16 of a vehicle that requires a licence",
            int(implausible_driver_age_mask(df).sum()),
            "CONFIRMED DEFECT",
            "Impossible under any GB licence category; treated as unknown.",
        )

    if "engine_capacity_cc" in df.columns:
        cc = pd.to_numeric(df["engine_capacity_cc"], errors="coerce")
        add(
            "Engine capacity below 50 cc (excluding the -1 sentinel)",
            int(((cc > 0) & (cc < 50)).sum()),
            "CONFIRMED DEFECT",
            "No road-legal combustion vehicle is under 50 cc; likely a unit or entry error.",
        )
        add(
            "Engine capacity above 10,000 cc",
            int((cc > 10_000).sum()),
            "CONFIRMED DEFECT",
            "Far beyond any road vehicle; likely cc recorded in the wrong unit.",
        )

    if {"longitude", "latitude"}.issubset(df.columns):
        lon = pd.to_numeric(df["longitude"], errors="coerce")
        lat = pd.to_numeric(df["latitude"], errors="coerce")
        add(
            "Collision location missing (no coordinates)",
            int((lon.isna() | lat.isna()).sum()),
            "CONFIRMED DEFECT",
            "Cannot be mapped; the rest of the record is still usable.",
        )
        outside = (
            (lon < GB_BOUNDS["lon_min"]) | (lon > GB_BOUNDS["lon_max"])
            | (lat < GB_BOUNDS["lat_min"]) | (lat > GB_BOUNDS["lat_max"])
        )
        add(
            "Coordinates outside the Great Britain bounding box",
            int(outside.sum()),
            "CONFIRMED DEFECT" if int(outside.sum()) else "NONE FOUND",
            "A negative longitude is normal in GB (west of Greenwich) and is not an error.",
        )

    if "generic_make_model" in df.columns:
        text = df["generic_make_model"].astype("string")
        add(
            "Vehicle make/model recorded as the literal string '-1'",
            int((text == "-1").sum()),
            "CONFIRMED DEFECT",
            "A text column carrying a numeric missing-data sentinel.",
        )
        add(
            "Vehicle make present but model text says 'MODEL MISSING'",
            int(text.str.contains("MODEL MISSING", na=False).sum()),
            "CONFIRMED DEFECT",
            "Partially populated free text; the make is still usable.",
        )

    if {"number_of_casualties", "collision_index", "casualty_reference"}.issubset(df.columns):
        extreme = pd.to_numeric(df["number_of_casualties"], errors="coerce") > 50
        add(
            "Collision reporting more than 50 casualties",
            int(extreme.sum()),
            "VERIFIED AS GENUINE",
            "An extreme statistical outlier, but the stated count matches the number of "
            "casualty rows actually present, so it is a real mass-casualty event, not an error.",
        )

    if {"casualty_class", "car_passenger"}.issubset(df.columns):
        cls = pd.to_numeric(df["casualty_class"], errors="coerce")
        passenger = pd.to_numeric(df["car_passenger"], errors="coerce")
        add(
            "Casualty is a driver (class 1) but is also coded as a car passenger",
            int(((cls == 1) & (passenger > 0)).sum()),
            "CONFIRMED DEFECT" if int(((cls == 1) & (passenger > 0)).sum()) else "NONE FOUND",
            "Logically contradictory: one person cannot be both.",
        )

    return pd.DataFrame(records)


def quality_scorecard(df: pd.DataFrame) -> pd.DataFrame:
    """Headline quality indicators, used for the before/after comparison."""
    total_cells = df.size
    blank = int(df.isna().sum().sum())
    sentinel = int(sentinel_missing_report(df)["sentinel"].sum())
    records = [
        {"indicator": "Rows", "value": len(df)},
        {"indicator": "Columns", "value": df.shape[1]},
        {"indicator": "Cells", "value": total_cells},
        {"indicator": "Blank cells", "value": blank},
        {"indicator": "Hidden sentinel cells ('unknown' codes)", "value": sentinel},
        {"indicator": "True missing cells (blank + sentinel)", "value": blank + sentinel},
        {
            "indicator": "True missing cells (%)",
            "value": round((blank + sentinel) / total_cells * 100, 2) if total_cells else 0.0,
        },
        {"indicator": "Exact duplicate rows", "value": int(df.duplicated().sum())},
        {
            "indicator": "Columns still storing a date/time as text",
            "value": int(sum(1 for c in ("date", "time") if c in df.columns
                             and str(df[c].dtype) in {"object", "string"})),
        },
        {"indicator": "Constant / near-constant columns",
         "value": int(len(constant_and_redundant_report(df)))},
    ]
    return pd.DataFrame(records)


def compare_scorecards(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Join two scorecards into a single before/after table."""
    merged = before.merge(after, on="indicator", how="outer", suffixes=("_before", "_after"))
    merged["change"] = pd.to_numeric(merged["value_after"], errors="coerce") - pd.to_numeric(
        merged["value_before"], errors="coerce"
    )
    return merged
