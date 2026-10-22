"""Tests for model building, evaluation, persistence and prediction."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from road_safety import evaluation, modeling, preprocessing as pp
from road_safety.config import get_config


# ---------------------------------------------------------------------------
# A small but genuinely learnable synthetic problem.
# The signal is real (age and the unprotected flag drive the outcome), so a
# working model must beat the baseline; nothing here is hard-coded.
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def toy_problem():
    rng = np.random.default_rng(42)
    n = 4000
    age = rng.integers(0, 95, n)
    unprotected = rng.integers(0, 2, n)
    speed = rng.choice([20, 30, 40, 60, 70], n)
    weather = rng.choice(["1", "2", "8"], n)
    # The intercept is set so that roughly 22% of rows are positive, matching
    # the real dataset's KSI rate. That matters: with a *majority* positive
    # class, a "most frequent" baseline would score perfect recall and the
    # baseline comparisons below would be meaningless.
    logit = -4.9 + 0.030 * age + 1.5 * unprotected + 0.028 * speed
    y = pd.Series(rng.random(n) < 1 / (1 + np.exp(-logit)), name="is_ksi").astype(int)
    assert 0.12 < y.mean() < 0.33, f"toy problem is not imbalanced as intended ({y.mean():.3f})"
    X = pd.DataFrame(
        {
            "age_of_casualty": age.astype(float),
            "speed_limit": speed.astype(float),
            "weather_conditions": weather,
            "is_unprotected_casualty": unprotected.astype(float),
        }
    )
    spec = pp.FeatureSpec(
        numeric=["age_of_casualty", "speed_limit"],
        categorical=["weather_conditions"],
        binary=["is_unprotected_casualty"],
    )
    return X, y, spec


@pytest.fixture(scope="module")
def fitted(toy_problem):
    X, y, spec = toy_problem
    splits = pp.split_data(X, y)
    pipeline = modeling.build_candidates(spec)["Logistic Regression"]
    modeling.fit_model(pipeline, splits.X_train, splits.y_train)
    return pipeline, splits, spec


class TestCandidateModels:
    def test_every_candidate_is_a_full_pipeline(self, toy_problem) -> None:
        """Preprocessing must be inside the pipeline, not applied beforehand."""
        _, _, spec = toy_problem
        for name, pipeline in modeling.build_candidates(spec).items():
            assert isinstance(pipeline, Pipeline), name
            assert pipeline.named_steps["preprocess"] is not None
            assert pipeline.named_steps["model"] is not None

    def test_a_baseline_is_among_the_candidates(self, toy_problem) -> None:
        _, _, spec = toy_problem
        assert any("Baseline" in name for name in modeling.build_candidates(spec))

    def test_candidates_use_the_configured_seed(self, toy_problem) -> None:
        _, _, spec = toy_problem
        model = modeling.build_candidates(spec)["Random Forest"].named_steps["model"]
        assert model.random_state == get_config()["project"]["random_seed"]

    def test_imbalance_is_addressed_where_supported(self, toy_problem) -> None:
        _, _, spec = toy_problem
        candidates = modeling.build_candidates(spec)
        assert candidates["Logistic Regression"].named_steps["model"].class_weight == "balanced"
        assert candidates["Random Forest"].named_steps["model"].class_weight == "balanced"


class TestFittingAndLeakage:
    def test_the_model_learns_the_real_signal(self, fitted) -> None:
        pipeline, splits, _ = fitted
        metrics = evaluation.evaluate_classifier(pipeline, splits.X_test, splits.y_test)
        assert metrics["roc_auc"] > 0.65

    def test_the_model_beats_the_majority_class_baseline(self, fitted, toy_problem) -> None:
        pipeline, splits, spec = fitted
        baseline = modeling.build_candidates(spec)["Baseline (majority class)"]
        modeling.fit_model(baseline, splits.X_train, splits.y_train)
        model_metrics = evaluation.evaluate_classifier(pipeline, splits.X_test, splits.y_test)
        baseline_metrics = evaluation.evaluate_classifier(baseline, splits.X_test, splits.y_test)
        assert model_metrics["recall_ksi"] > baseline_metrics["recall_ksi"]
        assert model_metrics["roc_auc"] > baseline_metrics["roc_auc"]

    def test_the_fitted_preprocessor_was_fitted_only_on_training_rows(self, fitted) -> None:
        """The scaler's learned mean must come from the training split alone."""
        pipeline, splits, spec = fitted
        preprocessor = pipeline.named_steps["preprocess"]
        learned = preprocessor.named_transformers_["numeric"].named_steps["scale"].mean_
        train_mean = splits.X_train[spec.numeric].mean().to_numpy()
        full_mean = pd.concat([splits.X_train, splits.X_val, splits.X_test])[spec.numeric].mean().to_numpy()
        assert np.allclose(learned, train_mean, rtol=1e-6)
        assert not np.allclose(learned, full_mean, rtol=1e-9)

    def test_predictions_are_deterministic(self, fitted) -> None:
        pipeline, splits, _ = fitted
        first = pipeline.predict(splits.X_test)
        second = pipeline.predict(splits.X_test)
        np.testing.assert_array_equal(first, second)


class TestEvaluationMetrics:
    def test_all_headline_metrics_are_produced(self, fitted) -> None:
        pipeline, splits, _ = fitted
        metrics = evaluation.evaluate_classifier(pipeline, splits.X_val, splits.y_val)
        for key in evaluation.METRIC_ORDER:
            assert key in metrics

    def test_metrics_are_within_their_valid_bounds(self, fitted) -> None:
        pipeline, splits, _ = fitted
        metrics = evaluation.evaluate_classifier(pipeline, splits.X_val, splits.y_val)
        for key in evaluation.METRIC_ORDER:
            if metrics[key] is not None:
                assert 0.0 <= metrics[key] <= 1.0, key

    def test_the_confusion_matrix_sums_to_the_row_count(self, fitted) -> None:
        pipeline, splits, _ = fitted
        metrics = evaluation.evaluate_classifier(pipeline, splits.X_val, splits.y_val)
        cm = metrics["confusion_matrix"]
        assert sum(cm.values()) == len(splits.y_val)

    def test_a_majority_baseline_scores_exactly_half_on_balanced_accuracy(
        self, fitted, toy_problem
    ) -> None:
        """Proof that balanced accuracy cannot be gamed by predicting one class."""
        _, splits, spec = fitted
        baseline = modeling.build_candidates(spec)["Baseline (majority class)"]
        modeling.fit_model(baseline, splits.X_train, splits.y_train)
        metrics = evaluation.evaluate_classifier(baseline, splits.X_val, splits.y_val)
        assert abs(metrics["balanced_accuracy"] - 0.5) < 1e-9
        assert metrics["recall_ksi"] == 0.0

    def test_no_division_error_when_the_model_predicts_no_positives(
        self, fitted, toy_problem
    ) -> None:
        _, splits, spec = fitted
        baseline = modeling.build_candidates(spec)["Baseline (majority class)"]
        modeling.fit_model(baseline, splits.X_train, splits.y_train)
        metrics = evaluation.evaluate_classifier(baseline, splits.X_val, splits.y_val)
        assert metrics["precision_ksi"] == 0.0

    def test_a_lower_threshold_increases_recall(self, fitted) -> None:
        pipeline, splits, _ = fitted
        high = evaluation.evaluate_classifier(pipeline, splits.X_val, splits.y_val, threshold=0.7)
        low = evaluation.evaluate_classifier(pipeline, splits.X_val, splits.y_val, threshold=0.2)
        assert low["recall_ksi"] >= high["recall_ksi"]

    def test_threshold_tuning_returns_a_usable_probability(self, fitted) -> None:
        pipeline, splits, _ = fitted
        threshold, f1 = evaluation.best_threshold_by_f1(pipeline, splits.X_val, splits.y_val)
        assert 0.0 <= threshold <= 1.0
        assert 0.0 <= f1 <= 1.0

    def test_metrics_table_and_comparison_render(self, fitted) -> None:
        pipeline, splits, _ = fitted
        metrics = evaluation.evaluate_classifier(pipeline, splits.X_val, splits.y_val)
        table = evaluation.metrics_table({"model": metrics})
        assert len(table) == 1
        comparison = evaluation.improvement_over_baseline(metrics, metrics)
        assert (comparison["change"].fillna(0) == 0).all()

    def test_curves_have_points(self, fitted) -> None:
        pipeline, splits, _ = fitted
        roc = evaluation.roc_points(pipeline, splits.X_val, splits.y_val)
        pr = evaluation.pr_points(pipeline, splits.X_val, splits.y_val)
        assert roc is not None and len(roc) > 2
        assert pr is not None and len(pr) > 2

    def test_json_conversion_handles_numpy_scalars(self) -> None:
        payload = evaluation.to_json_safe({"a": np.float64(0.5), "b": np.int64(3),
                                           "c": np.array([1, 2])})
        json.dumps(payload)  # must not raise
        assert isinstance(payload["a"], float)
        assert isinstance(payload["b"], int)


class TestPersistence:
    def test_saving_then_loading_reproduces_the_predictions(self, fitted, tmp_path) -> None:
        pipeline, splits, spec = fitted
        path = tmp_path / "pipeline.joblib"
        modeling.save_pipeline(pipeline, spec, {"note": "test"}, path=path, model_name="test")
        assert path.is_file()
        reloaded = modeling.load_pipeline(path)
        np.testing.assert_array_equal(
            pipeline.predict(splits.X_test), reloaded.predict(splits.X_test)
        )

    def test_the_metadata_sidecar_records_the_feature_list(self, fitted, tmp_path) -> None:
        pipeline, _, spec = fitted
        _, meta_path = modeling.save_pipeline(
            pipeline, spec, {"roc_auc": 0.7}, path=tmp_path / "p.joblib", model_name="LR"
        )
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        assert metadata["model_name"] == "LR"
        assert metadata["features"]["numeric"] == spec.numeric
        assert metadata["features"]["n_features_in"] == len(spec.all_features)
        assert "scikit_learn" in metadata["environment"]

    def test_loading_a_missing_artefact_gives_a_helpful_error(self, tmp_path) -> None:
        with pytest.raises((FileNotFoundError, OSError)):
            modeling.load_pipeline(tmp_path / "does_not_exist.joblib")


class TestPredictionInterface:
    def test_an_input_frame_matches_the_expected_schema_exactly(self, toy_problem) -> None:
        _, _, spec = toy_problem
        spec_like = {"numeric": spec.numeric, "categorical": spec.categorical,
                     "binary": spec.binary}
        frame = modeling.build_input_frame({"age_of_casualty": 40}, spec_like)
        assert list(frame.columns) == spec.all_features
        assert len(frame) == 1

    def test_unsupplied_features_become_nan_for_the_imputer(self, toy_problem) -> None:
        _, _, spec = toy_problem
        spec_like = {"numeric": spec.numeric, "categorical": spec.categorical,
                     "binary": spec.binary}
        frame = modeling.build_input_frame({"age_of_casualty": 40}, spec_like)
        assert frame["age_of_casualty"].iloc[0] == 40
        assert pd.isna(frame["speed_limit"].iloc[0])

    def test_a_sparse_input_still_yields_a_genuine_prediction(self, fitted, toy_problem) -> None:
        """The dashboard asks for a few inputs; the pipeline must fill the rest."""
        pipeline, _, spec = fitted
        spec_like = {"numeric": spec.numeric, "categorical": spec.categorical,
                     "binary": spec.binary}
        frame = modeling.build_input_frame({"age_of_casualty": 80}, spec_like)
        prediction = modeling.predict_one(pipeline, frame)
        assert prediction.predicted_class in {0, 1}
        assert 0.0 <= prediction.probability_ksi <= 1.0

    def test_the_prediction_responds_to_the_inputs(self, fitted, toy_problem) -> None:
        """A higher-risk input must not score lower - otherwise the form is
        not actually reaching the model."""
        pipeline, _, spec = fitted
        spec_like = {"numeric": spec.numeric, "categorical": spec.categorical,
                     "binary": spec.binary}
        low = modeling.predict_one(pipeline, modeling.build_input_frame(
            {"age_of_casualty": 20, "speed_limit": 20, "is_unprotected_casualty": 0}, spec_like))
        high = modeling.predict_one(pipeline, modeling.build_input_frame(
            {"age_of_casualty": 85, "speed_limit": 70, "is_unprotected_casualty": 1}, spec_like))
        assert high.probability_ksi > low.probability_ksi

    def test_the_label_matches_the_predicted_class(self, fitted, toy_problem) -> None:
        pipeline, _, spec = fitted
        cfg = get_config()["target"]
        spec_like = {"numeric": spec.numeric, "categorical": spec.categorical,
                     "binary": spec.binary}
        prediction = modeling.predict_one(pipeline, modeling.build_input_frame(
            {"age_of_casualty": 85, "speed_limit": 70, "is_unprotected_casualty": 1}, spec_like))
        expected = cfg["positive_label"] if prediction.predicted_class == 1 else cfg["negative_label"]
        assert prediction.label == expected

    def test_predict_one_rejects_a_multi_row_frame(self, fitted, toy_problem) -> None:
        pipeline, splits, _ = fitted
        with pytest.raises(ValueError, match="exactly one row"):
            modeling.predict_one(pipeline, splits.X_test.head(3))

    def test_no_confidence_is_invented_for_a_model_without_probabilities(
        self, fitted, toy_problem
    ) -> None:
        """A model that cannot produce probabilities must report None, not a guess."""
        from sklearn.pipeline import Pipeline as SkPipeline
        from sklearn.svm import LinearSVC

        X, y, spec = toy_problem
        splits = pp.split_data(X, y)
        pipeline = SkPipeline(
            steps=[("preprocess", pp.build_preprocessor(spec)),
                   ("model", LinearSVC(dual="auto", max_iter=3000))]
        ).fit(splits.X_train, splits.y_train)
        prediction = modeling.predict_one(pipeline, splits.X_test.head(1))
        assert prediction.probability_ksi is None
        assert prediction.predicted_class in {0, 1}

    def test_batch_prediction_returns_one_row_per_input(self, fitted) -> None:
        pipeline, splits, _ = fitted
        output = modeling.predict_batch(pipeline, splits.X_test.head(50))
        assert len(output) == 50
        assert set(output["predicted_class"].unique()) <= {0, 1}
        assert output["probability_ksi"].between(0, 1).all()

    def test_batch_prediction_tolerates_missing_values(self, fitted) -> None:
        pipeline, splits, _ = fitted
        incomplete = splits.X_test.head(10).copy()
        incomplete["age_of_casualty"] = np.nan
        output = modeling.predict_batch(pipeline, incomplete)
        assert len(output) == 10


@pytest.mark.needs_model
class TestSavedArtefact:
    def test_the_real_saved_model_loads_and_predicts(self, real_clean) -> None:
        from road_safety.config import cfg_path

        if not cfg_path("model_pipeline").is_file():
            pytest.skip("No saved model; run `python scripts/run_pipeline.py` first.")
        pipeline = modeling.load_pipeline()
        metadata = modeling.load_metadata()
        features = metadata["features"]
        spec = pp.FeatureSpec(features["numeric"], features["categorical"], features["binary"])
        frame = pp.prepare_model_frame(real_clean.head(100), spec)
        probabilities = pipeline.predict_proba(frame)[:, 1]
        assert probabilities.shape == (100,)
        assert ((probabilities >= 0) & (probabilities <= 1)).all()

    def test_the_saved_metadata_contains_no_leakage_column(self) -> None:
        from road_safety.config import cfg_path
        from road_safety import data_validation as dv

        if not cfg_path("model_metadata").is_file():
            pytest.skip("No saved model metadata.")
        features = modeling.load_metadata()["features"]
        names = [*features["numeric"], *features["categorical"], *features["binary"]]
        assert dv.validate_no_leakage(names).ok
