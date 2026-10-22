"""Model definition, training and persistence.

The predictive task
-------------------
Given everything that is known about a collision, the vehicle involved and the
person injured - but **not** the recorded severity - predict whether that
person was Killed or Seriously Injured (KSI) rather than slightly injured.

This is a binary classification problem. It is defensible because every input
is genuinely available before the injury outcome is assessed: road type, speed
limit, lighting, weather, vehicle type, the casualty's age and whether they
were protected by a vehicle body. The use is prioritisation and insight - which
circumstances make a serious outcome likely - not individual diagnosis.

Why the estimator and the preprocessing are saved together
----------------------------------------------------------
``joblib`` stores the whole :class:`~sklearn.pipeline.Pipeline`. That means the
dashboard loads one object which already contains the fitted imputers, scaler
and one-hot encoder. There is no way for the dashboard to preprocess a user's
input differently from how the training data was preprocessed, because it
simply does not have its own copy of that logic.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import cfg_path, get_config, seed
from .preprocessing import FeatureSpec, build_preprocessor


def build_candidates(spec: FeatureSpec) -> Dict[str, Pipeline]:
    """The models to compare, each as a full preprocess-then-estimate pipeline.

    ``class_weight="balanced"`` is used on the two models that support it. The
    KSI class is only ~21.7% of rows, so an unweighted model can score 78%
    accuracy by predicting "Slight" for everyone while finding no serious
    injuries at all. Balancing re-weights the loss so that missing a KSI case
    costs roughly as much as a false alarm, which is the trade-off road-safety
    work actually wants.
    """
    random_state = seed()
    return {
        "Baseline (majority class)": Pipeline(
            steps=[
                ("preprocess", build_preprocessor(spec)),
                ("model", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocess", build_preprocessor(spec)),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocess", build_preprocessor(spec)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        # Depth and leaf size are capped so the forest cannot
                        # grow a leaf per training row, which is how a forest
                        # this size overfits 249k rows.
                        max_depth=18,
                        min_samples_leaf=20,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting (HistGBM)": Pipeline(
            steps=[
                ("preprocess", build_preprocessor(spec)),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=300,
                        learning_rate=0.08,
                        max_leaf_nodes=31,
                        early_stopping=True,
                        validation_fraction=0.1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def fit_model(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit a pipeline on the training split only.

    This is the single place where ``fit`` is called on anything that learns.
    Validation and test data are only ever passed to ``predict`` /
    ``predict_proba``, which is what keeps the evaluation honest.
    """
    pipeline.fit(X_train, y_train)
    return pipeline


def save_pipeline(
    pipeline: Pipeline,
    spec: FeatureSpec,
    metrics: Dict[str, Any],
    path: Optional[Path] = None,
    model_name: str = "",
    notes: str = "",
) -> Tuple[Path, Path]:
    """Persist the fitted pipeline plus a JSON sidecar describing it.

    The sidecar records the exact feature list and library versions. The
    dashboard reads it to build its input form, so the form can never drift out
    of step with what the model expects.
    """
    default_path = path is None
    path = Path(path) if path is not None else cfg_path("model_pipeline")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)

    cfg = get_config()
    metadata = {
        "model_name": model_name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": cfg["target"],
        "features": {
            "numeric": spec.numeric,
            "categorical": spec.categorical,
            "binary": spec.binary,
            "n_features_in": len(spec.all_features),
        },
        "dataset_years": cfg["dataset"]["years"],
        "random_seed": cfg["project"]["random_seed"],
        "metrics": metrics,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "notes": notes,
    }
    # The sidecar must live beside the artefact it describes. Deriving it from
    # *path* rather than always from the config means saving to a temporary
    # location (as the tests do) cannot overwrite the project's real metadata.
    meta_path = (
        cfg_path("model_metadata") if default_path
        else path.with_name(path.stem + "_metadata.json")
    )
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path, meta_path


def load_pipeline(path: Optional[Path] = None) -> Pipeline:
    """Load the fitted pipeline saved by :func:`save_pipeline`.

    ``joblib.load`` executes pickled code, so it must only ever be pointed at
    an artefact this project produced. The default path is taken from the
    config rather than from user input for exactly that reason.
    """
    path = Path(path) if path is not None else cfg_path("model_pipeline", must_exist=True)
    return joblib.load(path)


def load_metadata(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the JSON sidecar describing the saved model."""
    path = Path(path) if path is not None else cfg_path("model_metadata", must_exist=True)
    return json.loads(path.read_text(encoding="utf-8"))


def build_input_frame(values: Dict[str, Any], spec_like: Dict[str, List[str]]) -> pd.DataFrame:
    """Build a one-row DataFrame in exactly the schema the pipeline expects.

    Any feature the caller did not supply is inserted as ``NaN`` so the
    pipeline's fitted imputer fills it, rather than the row being rejected.
    This is what lets the dashboard ask for ten understandable inputs while the
    model consumes seventy.
    """
    ordered = [*spec_like["numeric"], *spec_like["categorical"], *spec_like["binary"]]
    row: Dict[str, Any] = {}
    for column in ordered:
        value = values.get(column, np.nan)
        if column in spec_like["categorical"]:
            row[column] = np.nan if value is None or pd.isna(value) else str(value)
        else:
            row[column] = pd.to_numeric(value, errors="coerce")
    return pd.DataFrame([row], columns=ordered)


@dataclass
class Prediction:
    """A single genuine model prediction, with its probability."""

    label: str
    predicted_class: int
    probability_ksi: Optional[float]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "label": self.label,
            "probability_ksi": self.probability_ksi,
        }


def predict_one(pipeline: Pipeline, frame: pd.DataFrame) -> Prediction:
    """Run the real model on one prepared row.

    ``predict_proba`` is only called when the fitted estimator actually
    provides it, so no confidence figure is ever invented for a model that
    cannot produce one.
    """
    if len(frame) != 1:
        raise ValueError(f"predict_one expects exactly one row, received {len(frame)}.")
    cfg = get_config()["target"]
    predicted = int(pipeline.predict(frame)[0])
    probability: Optional[float] = None
    if hasattr(pipeline, "predict_proba"):
        try:
            probability = float(pipeline.predict_proba(frame)[0][1])
        except (AttributeError, NotImplementedError):
            probability = None
    label = cfg["positive_label"] if predicted == 1 else cfg["negative_label"]
    return Prediction(label=label, predicted_class=predicted, probability_ksi=probability)


def predict_batch(pipeline: Pipeline, frame: pd.DataFrame) -> pd.DataFrame:
    """Predict for many rows, returning the class and probability per row."""
    predictions = pipeline.predict(frame)
    out = pd.DataFrame({"predicted_class": predictions.astype(int)}, index=frame.index)
    cfg = get_config()["target"]
    out["predicted_label"] = np.where(
        out["predicted_class"] == 1, cfg["positive_label"], cfg["negative_label"]
    )
    if hasattr(pipeline, "predict_proba"):
        try:
            out["probability_ksi"] = pipeline.predict_proba(frame)[:, 1]
        except (AttributeError, NotImplementedError):
            pass
    return out


def permutation_feature_importance(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 5,
    scoring: str = "roc_auc",
    sample_size: int = 20_000,
) -> pd.DataFrame:
    """Which input columns the model actually relies on.

    Permutation importance is used rather than a tree's built-in importance
    because it is measured on held-out data and on the *original* columns, so
    the result is reported per understandable feature rather than per one-hot
    column. It is computed on a random subsample because shuffling every
    column several times over the full split is slow.
    """
    from sklearn.inspection import permutation_importance

    if len(X) > sample_size:
        sampled = X.sample(sample_size, random_state=seed())
        X, y = sampled, y.loc[sampled.index]
    result = permutation_importance(
        pipeline, X, y, n_repeats=n_repeats, random_state=seed(), scoring=scoring, n_jobs=1
    )
    out = pd.DataFrame(
        {
            "feature": X.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return out.sort_values("importance_mean", ascending=False, ignore_index=True)
