"""Model evaluation.

Why accuracy is not the headline metric here
--------------------------------------------
78.3% of casualties in this dataset were slightly injured. A model that always
answers "Slight" is therefore 78.3% accurate while finding not one serious
injury. Accuracy is reported for completeness, but the metrics that carry the
meaning are:

* **Recall (sensitivity) on KSI** - of the people who really were killed or
  seriously injured, what fraction did the model flag? Missing these is the
  expensive error in road safety.
* **Precision on KSI** - of the cases flagged, what fraction really were KSI?
  This is the cost of acting on false alarms.
* **F1** - the harmonic mean of the two, for a single comparable number.
* **ROC-AUC** - the probability that a randomly chosen KSI case is scored
  higher than a randomly chosen slight case. It is threshold-free, so it
  compares models rather than decision rules.
* **Average precision (PR-AUC)** - the area under the precision-recall curve,
  which is more informative than ROC-AUC when the positive class is a
  minority.
* **Balanced accuracy** - the mean of per-class recall, which the
  always-predict-majority baseline cannot inflate; it scores exactly 0.50.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

#: Metric keys in the order they should be presented.
METRIC_ORDER = [
    "accuracy", "balanced_accuracy", "precision_ksi", "recall_ksi",
    "f1_ksi", "roc_auc", "average_precision",
]


def _probabilities(pipeline, X: pd.DataFrame) -> Optional[np.ndarray]:
    """Positive-class scores, or ``None`` if the estimator cannot produce them."""
    if hasattr(pipeline, "predict_proba"):
        try:
            return pipeline.predict_proba(X)[:, 1]
        except (AttributeError, NotImplementedError, IndexError):
            return None
    return None


def evaluate_classifier(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute every headline metric for one fitted pipeline on one split.

    When probabilities are available the class is taken from *threshold*, so
    that a tuned threshold can be evaluated without refitting. Otherwise the
    estimator's own ``predict`` is used.
    """
    scores = _probabilities(pipeline, X)
    if scores is not None:
        y_pred = (scores >= threshold).astype(int)
    else:
        y_pred = pipeline.predict(X).astype(int)

    metrics: Dict[str, Any] = {
        "n_rows": int(len(y)),
        "n_positives": int(np.sum(y)),
        "threshold": float(threshold) if scores is not None else None,
        "accuracy": float((y_pred == np.asarray(y)).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
        # zero_division=0 makes the baseline's undefined precision report as
        # 0.0 instead of raising; it predicts no positives at all.
        "precision_ksi": float(precision_score(y, y_pred, zero_division=0)),
        "recall_ksi": float(recall_score(y, y_pred, zero_division=0)),
        "f1_ksi": float(f1_score(y, y_pred, zero_division=0)),
    }
    if scores is not None and len(np.unique(y)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y, scores))
        metrics["average_precision"] = float(average_precision_score(y, scores))
    else:
        metrics["roc_auc"] = None
        metrics["average_precision"] = None

    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    metrics["confusion_matrix"] = {
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
    }
    return metrics


def metrics_table(results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Turn ``{model_name: metrics}`` into a comparison table."""
    rows = []
    for name, metrics in results.items():
        row: Dict[str, Any] = {"model": name}
        for key in METRIC_ORDER:
            value = metrics.get(key)
            row[key] = round(float(value), 4) if value is not None else None
        rows.append(row)
    return pd.DataFrame(rows)


def confusion_frame(metrics: Dict[str, Any]) -> pd.DataFrame:
    """The confusion matrix as a labelled 2x2 table."""
    cm = metrics["confusion_matrix"]
    return pd.DataFrame(
        [[cm["true_negative"], cm["false_positive"]],
         [cm["false_negative"], cm["true_positive"]]],
        index=["Actual: Slight", "Actual: KSI"],
        columns=["Predicted: Slight", "Predicted: KSI"],
    )


def classification_text(pipeline, X: pd.DataFrame, y: pd.Series,
                        threshold: float = 0.5) -> str:
    """scikit-learn's per-class report, with readable class names."""
    scores = _probabilities(pipeline, X)
    y_pred = (scores >= threshold).astype(int) if scores is not None else pipeline.predict(X)
    return classification_report(
        y, y_pred, target_names=["Slight injury", "KSI"], zero_division=0, digits=4
    )


def roc_points(pipeline, X: pd.DataFrame, y: pd.Series) -> Optional[pd.DataFrame]:
    """Points of the ROC curve, for plotting."""
    scores = _probabilities(pipeline, X)
    if scores is None:
        return None
    fpr, tpr, thresholds = roc_curve(y, scores)
    return pd.DataFrame({"false_positive_rate": fpr, "true_positive_rate": tpr,
                         "threshold": thresholds})


def pr_points(pipeline, X: pd.DataFrame, y: pd.Series) -> Optional[pd.DataFrame]:
    """Points of the precision-recall curve, for plotting."""
    scores = _probabilities(pipeline, X)
    if scores is None:
        return None
    precision, recall, thresholds = precision_recall_curve(y, scores)
    return pd.DataFrame(
        {
            "precision": precision[:-1],
            "recall": recall[:-1],
            "threshold": thresholds,
        }
    )


def best_threshold_by_f1(pipeline, X: pd.DataFrame, y: pd.Series) -> Tuple[float, float]:
    """Find the decision threshold that maximises F1 **on the given split**.

    This must be called with the *validation* split. Choosing a threshold on
    the test set would be tuning on the test set, which is exactly what makes a
    reported score untrustworthy.
    """
    points = pr_points(pipeline, X, y)
    if points is None or points.empty:
        return 0.5, float("nan")
    denominator = points["precision"] + points["recall"]
    f1 = np.where(denominator > 0, 2 * points["precision"] * points["recall"] / denominator, 0.0)
    best = int(np.argmax(f1))
    return float(points["threshold"].iloc[best]), float(f1[best])


def improvement_over_baseline(
    model_metrics: Dict[str, Any],
    baseline_metrics: Dict[str, Any],
) -> pd.DataFrame:
    """Side-by-side model vs baseline, with the absolute change."""
    rows = []
    for key in METRIC_ORDER:
        model_value, baseline_value = model_metrics.get(key), baseline_metrics.get(key)
        if model_value is None or baseline_value is None:
            change = None
        else:
            change = round(float(model_value) - float(baseline_value), 4)
        rows.append(
            {
                "metric": key,
                "baseline": round(float(baseline_value), 4) if baseline_value is not None else None,
                "model": round(float(model_value), 4) if model_value is not None else None,
                "change": change,
            }
        )
    return pd.DataFrame(rows)


def to_json_safe(obj: Any) -> Any:
    """Convert numpy scalars so ``json.dump`` can write the metrics file."""
    if isinstance(obj, dict):
        return {k: to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj
