"""Preprocessing: turning the cleaned table into a model-ready matrix.

The whole module exists to enforce two rules.

**Rule 1 - no target leakage.** Columns that are themselves derived from the
recorded injury severity (``collision_severity``, every ``*_adjusted_severity_*``
column, and the target itself) are excluded by name and the exclusion is
asserted, not assumed. A model that sees ``collision_severity`` would score
near-perfectly and be worthless, because at prediction time nobody knows it.

**Rule 2 - fit on training data only.** Imputation values, category lists and
scaling parameters are all *learned* quantities. If they are learned from the
whole dataset, information from the test rows reaches the training process and
the evaluation becomes optimistic. Wrapping every learned step in a
:class:`~sklearn.pipeline.Pipeline` and calling ``fit`` once, on the training
split, makes that mistake structurally impossible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import get_config, seed
from .data_validation import validate_no_leakage

# ---------------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------------

#: Identifiers. A number that labels a record is not a measurement of it:
#: ``collision_index`` is numeric-looking but ordering or averaging it is
#: meaningless, and giving it to a model invites memorisation of individual
#: records instead of learning a pattern.
IDENTIFIER_COLUMNS = [
    "collision_index",
    "collision_ref_no",
    "casualty_reference",
    "vehicle_reference",
    "lsoa_of_accident_location",
    "lsoa_of_casualty",
    "lsoa_of_driver",
]

#: Columns excluded for reasons other than leakage or being an identifier.
OTHER_EXCLUDED_COLUMNS = {
    # Free text with ~860 categories; the lower-cardinality `vehicle_make`
    # derived from it is kept instead.
    "generic_make_model": "Very high cardinality free text; replaced by vehicle_make",
    # Raw timestamp columns: the useful parts are already extracted as
    # features, and a raw datetime cannot be fed to an estimator.
    "collision_date": "Replaced by year / month / day_name / is_weekend features",
    "collision_datetime": "Replaced by extracted calendar and clock features",
    "casualty_severity_label": "Text form of the target",
    # Geography. Coordinates would let the model memorise locations rather than
    # learn mechanisms, and the ONS district code has 353 categories whose
    # effect is mostly urban/rural, which is captured directly.
    "longitude": "Encourages memorising places rather than learning risk factors",
    "latitude": "Encourages memorising places rather than learning risk factors",
    "local_authority_ons_district": "353 categories; its signal is captured by urban_or_rural_area",
    "police_force": "Administrative unit, not a property of the collision",
    # Known only because the collision was severe enough to be attended.
    "did_police_officer_attend_scene_of_accident":
        "Partly a consequence of severity rather than a cause of it",
    # Direct recodings of columns that are already included.
    "month_name": "Duplicate of the numeric month",
    "day_name": "Duplicate of day_of_week",
    "casualty_age_group": "Banded duplicate of age_of_casualty",
    "speed_limit_band": "Banded duplicate of speed_limit",
    "time_of_day_band": "Banded duplicate of collision_hour",
}

#: Columns that are genuinely continuous or ordered counts.
NUMERIC_FEATURES = [
    "age_of_casualty", "age_of_driver", "age_of_vehicle", "engine_capacity_cc",
    "speed_limit", "number_of_vehicles", "number_of_casualties", "collision_hour",
    "casualty_imd_decile", "driver_imd_decile", "month", "day_of_month",
    "week_of_year", "quarter", "year", "hour_sin", "hour_cos",
]

#: Integer-coded categories. Stored as numbers, but the numbers are labels:
#: weather code 2 is not "twice" weather code 1, so they must be one-hot
#: encoded rather than scaled.
CATEGORICAL_FEATURES = [
    "casualty_class", "sex_of_casualty", "casualty_type", "car_passenger",
    "bus_or_coach_passenger", "pedestrian_location", "pedestrian_movement",
    "pedestrian_road_maintenance_worker", "escooter_flag", "day_of_week",
    "first_road_class", "road_type", "junction_detail", "junction_control",
    "pedestrian_crossing", "light_conditions", "weather_conditions",
    "road_surface_conditions", "special_conditions_at_site", "carriageway_hazards",
    "urban_or_rural_area", "trunk_road_flag", "vehicle_type",
    "towing_and_articulation", "vehicle_manoeuvre", "junction_location",
    "skidding_and_overturning", "hit_object_in_carriageway",
    "vehicle_leaving_carriageway", "hit_object_off_carriageway",
    "first_point_of_impact", "vehicle_left_hand_drive", "journey_purpose_of_driver",
    "sex_of_driver", "propulsion_code", "vehicle_make", "vehicle_model_known",
]

#: Engineered 0/1 indicators. They need imputation but neither scaling nor
#: encoding, so they get their own branch of the ColumnTransformer.
BINARY_FEATURES = [
    "is_weekend", "is_night", "is_rush_hour", "is_elderly_casualty",
    "is_child_casualty", "is_unprotected_casualty", "is_pedestrian",
    "is_high_speed_road", "is_dark", "is_dark_unlit", "is_adverse_weather",
    "is_slippery_surface", "at_junction", "is_single_vehicle_collision",
    "is_multi_vehicle_pileup", "is_heavy_vehicle_involved",
    "unprotected_on_high_speed_road", "pedestrian_in_unlit_dark",
]


@dataclass
class FeatureSpec:
    """The agreed feature list, split by how each group must be transformed."""

    numeric: List[str]
    categorical: List[str]
    binary: List[str]

    @property
    def all_features(self) -> List[str]:
        return [*self.numeric, *self.categorical, *self.binary]

    def describe(self) -> pd.DataFrame:
        rows = (
            [{"feature": f, "group": "numeric", "treatment": "median impute + standard scale"}
             for f in self.numeric]
            + [{"feature": f, "group": "categorical",
                "treatment": "most-frequent impute + one-hot encode"} for f in self.categorical]
            + [{"feature": f, "group": "binary", "treatment": "most-frequent impute only"}
               for f in self.binary]
        )
        return pd.DataFrame(rows)


def excluded_columns() -> Dict[str, str]:
    """Every excluded column mapped to the reason, for the model card."""
    reasons: Dict[str, str] = {}
    for column in get_config()["leakage_columns"]:
        reasons[column] = "TARGET LEAKAGE: derived from the recorded injury severity"
    for column in IDENTIFIER_COLUMNS:
        reasons.setdefault(column, "Identifier: labels a record, does not measure it")
    for column, reason in OTHER_EXCLUDED_COLUMNS.items():
        reasons.setdefault(column, reason)
    reasons[get_config()["target"]["name"]] = "This is the target variable"
    return reasons


def build_feature_spec(df: pd.DataFrame) -> FeatureSpec:
    """Choose the features actually available in *df*, excluding the forbidden.

    The exclusion is then verified with
    :func:`~road_safety.data_validation.validate_no_leakage`, so a future edit
    that accidentally adds a severity-derived column fails loudly here rather
    than producing a suspiciously good model.
    """
    forbidden = set(excluded_columns())

    def keep(names: Sequence[str]) -> List[str]:
        return [c for c in names if c in df.columns and c not in forbidden]

    spec = FeatureSpec(
        numeric=keep(NUMERIC_FEATURES),
        categorical=keep(CATEGORICAL_FEATURES),
        binary=keep(BINARY_FEATURES),
    )
    check = validate_no_leakage(spec.all_features)
    if not check.ok:
        raise ValueError(check.report())
    return spec


# ---------------------------------------------------------------------------
# The preprocessing transformer
# ---------------------------------------------------------------------------

def build_preprocessor(spec: FeatureSpec) -> ColumnTransformer:
    """Assemble the ColumnTransformer that feeds the estimator.

    Branches and why each parameter is set the way it is:

    * numeric - ``SimpleImputer(strategy="median")`` because several of these
      columns are strongly skewed (engine capacity, vehicle age) and the median
      is not dragged by the tail; then ``StandardScaler`` so that a logistic
      regression's coefficients are comparable and its solver converges.
    * categorical - ``SimpleImputer(strategy="most_frequent")`` followed by
      ``OneHotEncoder``. ``handle_unknown="ignore"`` is essential: a category
      that appears only in the test split, or in a value typed into the
      dashboard, must produce an all-zero row rather than crash.
      ``min_frequency=50`` folds categories with fewer than 50 training rows
      into a single "infrequent" column, which keeps the matrix small and stops
      the model fitting noise from a handful of rows.
    * binary - imputed only. Scaling a 0/1 flag changes nothing useful, and
      one-hot encoding it would just duplicate the column.

    ``remainder="drop"`` guarantees that a column nobody listed cannot sneak
    into the model - the safest default when leakage is the main risk.
    """
    numeric_branch = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_branch = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=50, sparse_output=False)),
        ]
    )
    binary_branch = Pipeline(steps=[("impute", SimpleImputer(strategy="most_frequent"))])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_branch, spec.numeric),
            ("categorical", categorical_branch, spec.categorical),
            ("binary", binary_branch, spec.binary),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def prepare_model_frame(df: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """Select the feature columns and give them estimator-friendly dtypes.

    Categorical columns are cast to ``str`` so that one encoder handles both
    the integer-coded categories and the genuinely textual ``vehicle_make``
    consistently; missing values are preserved as ``np.nan`` for the imputer.
    """
    out = df[spec.all_features].copy()
    for column in spec.categorical:
        series = out[column]
        out[column] = np.where(series.isna(), np.nan, series.astype("object").astype("str"))
    for column in [*spec.numeric, *spec.binary]:
        out[column] = pd.to_numeric(out[column], errors="coerce").astype("float64")
    return out


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

@dataclass
class DataSplits:
    """Train / validation / test splits, kept together so they cannot be mixed up."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series

    def sizes(self) -> pd.DataFrame:
        rows = []
        for name, X, y in (
            ("train", self.X_train, self.y_train),
            ("validation", self.X_val, self.y_val),
            ("test", self.X_test, self.y_test),
        ):
            rows.append(
                {
                    "split": name,
                    "rows": len(X),
                    "positives (KSI)": int(y.sum()),
                    "positive_rate_%": round(float(y.mean()) * 100, 2),
                }
            )
        return pd.DataFrame(rows)


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: Optional[float] = None,
    val_size: Optional[float] = None,
    random_state: Optional[int] = None,
) -> DataSplits:
    """Stratified three-way split.

    Stratifying on *y* keeps the ~21.7% KSI rate identical in all three splits.
    Without it, random sampling could hand the test set a different class
    balance from the training set, and the measured performance would partly
    reflect that difference rather than the model.

    The validation split exists so that model choice and threshold tuning never
    touch the test set. The test set is used exactly once, at the end.
    """
    cfg = get_config()["split"]
    test_size = cfg["test_size"] if test_size is None else test_size
    val_size = cfg["val_size"] if val_size is None else val_size
    random_state = seed() if random_state is None else random_state

    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_size, random_state=random_state, stratify=y_rest
    )
    return DataSplits(X_train, X_val, X_test, y_train, y_val, y_test)


def feature_names_out(preprocessor: ColumnTransformer) -> List[str]:
    """Column names of the matrix a *fitted* preprocessor produces."""
    return list(preprocessor.get_feature_names_out())
