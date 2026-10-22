"""Tests for feature engineering, feature selection and the preprocessing pipeline.

The two properties these tests exist to protect are the ones that silently
invalidate a whole project if they break: **no target leakage** and **fit on
training data only**.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from road_safety import data_validation as dv, feature_engineering as fe, preprocessing as pp
from road_safety.config import get_config


class TestFeatureEngineering:
    def test_time_features_are_added(self, synthetic_featured) -> None:
        for column in ("year", "month", "quarter", "is_weekend", "is_night", "hour_sin", "hour_cos"):
            assert column in synthetic_featured.columns

    def test_weekend_flag_is_correct(self, synthetic_featured) -> None:
        """Row 0 is Saturday 4 March 2023."""
        assert synthetic_featured["is_weekend"].iloc[0] == 1

    def test_night_flag_is_correct(self, synthetic_featured) -> None:
        """Row 7 is at 23:15; row 0 is at 12:10."""
        assert synthetic_featured["is_night"].iloc[7] == 1
        assert synthetic_featured["is_night"].iloc[0] == 0

    def test_cyclical_hour_encoding_keeps_midnight_next_to_23_00(self) -> None:
        """23:00 and 00:00 are one hour apart, not 23 - that is what sin/cos fixes."""
        frame = pd.DataFrame({"collision_hour": [23, 0, 12]})
        out = fe.add_time_features(frame)
        near = np.hypot(out["hour_sin"].iloc[0] - out["hour_sin"].iloc[1],
                        out["hour_cos"].iloc[0] - out["hour_cos"].iloc[1])
        far = np.hypot(out["hour_sin"].iloc[2] - out["hour_sin"].iloc[1],
                       out["hour_cos"].iloc[2] - out["hour_cos"].iloc[1])
        assert near < far

    def test_unprotected_casualty_flag_identifies_pedestrians_and_cyclists(
        self, synthetic_featured
    ) -> None:
        """Row 1 is casualty_type 0 (pedestrian), row 2 is type 1 (cyclist)."""
        assert synthetic_featured["is_unprotected_casualty"].iloc[1] == 1
        assert synthetic_featured["is_unprotected_casualty"].iloc[2] == 1
        assert synthetic_featured["is_unprotected_casualty"].iloc[0] == 0  # car occupant

    def test_high_speed_road_flag(self, synthetic_featured) -> None:
        assert synthetic_featured["is_high_speed_road"].iloc[3] == 1  # 60 mph
        assert synthetic_featured["is_high_speed_road"].iloc[0] == 0  # 30 mph

    def test_interaction_feature_is_the_product_of_its_parts(self, synthetic_featured) -> None:
        product = (
            synthetic_featured["is_unprotected_casualty"].fillna(0)
            * synthetic_featured["is_high_speed_road"].fillna(0)
        )
        pd.testing.assert_series_equal(
            synthetic_featured["unprotected_on_high_speed_road"].astype("int64"),
            product.astype("int64"),
            check_names=False,
        )

    def test_engineering_is_row_wise_and_adds_no_cross_row_statistic(
        self, synthetic_featured
    ) -> None:
        """A feature computed from other rows would leak across the split.

        Engineering the first three rows alone must give the same values as
        engineering all eight and taking the first three.
        """
        from road_safety.cleaning import clean_dataset

        subset_source = synthetic_featured.head(3)
        recomputed = fe.engineer_features(subset_source)
        for column in ("is_night", "is_weekend", "is_high_speed_road", "hour_sin"):
            pd.testing.assert_series_equal(
                recomputed[column], subset_source[column], check_names=False
            )

    def test_engineering_does_not_mutate_its_input(self, synthetic_clean) -> None:
        before = synthetic_clean.copy(deep=True)
        fe.engineer_features(synthetic_clean)
        pd.testing.assert_frame_equal(synthetic_clean, before)

    def test_new_feature_names_reports_what_was_added(self, synthetic_clean) -> None:
        after = fe.engineer_features(synthetic_clean)
        added = fe.new_feature_names(synthetic_clean, after)
        assert len(added) > 20
        assert "is_night" in added


class TestLeakagePrevention:
    def test_the_feature_spec_excludes_every_leakage_column(self, synthetic_featured) -> None:
        spec = pp.build_feature_spec(synthetic_featured)
        forbidden = set(get_config()["leakage_columns"])
        assert not (set(spec.all_features) & forbidden)

    def test_collision_severity_is_specifically_excluded(self, synthetic_featured) -> None:
        """The column that would make the model look near-perfect and be useless."""
        spec = pp.build_feature_spec(synthetic_featured)
        assert "collision_severity" not in spec.all_features

    def test_the_target_is_not_among_its_own_features(self, synthetic_featured) -> None:
        spec = pp.build_feature_spec(synthetic_featured)
        assert get_config()["target"]["name"] not in spec.all_features

    def test_identifiers_are_excluded(self, synthetic_featured) -> None:
        spec = pp.build_feature_spec(synthetic_featured)
        for column in ("collision_index", "casualty_reference", "vehicle_reference"):
            assert column not in spec.all_features

    def test_the_leakage_check_catches_a_direct_column(self) -> None:
        result = dv.validate_no_leakage(["age_of_casualty", "collision_severity"])
        assert not result.ok
        assert any("collision_severity" in error for error in result.errors)

    def test_the_leakage_check_catches_a_derived_one_hot_column(self) -> None:
        """'collision_severity_2' must be caught, not just the bare name."""
        result = dv.validate_no_leakage(["age_of_casualty", "collision_severity_2"])
        assert not result.ok

    def test_a_clean_feature_list_passes(self) -> None:
        assert dv.validate_no_leakage(["age_of_casualty", "speed_limit", "is_night"]).ok

    def test_excluded_columns_all_carry_a_reason(self) -> None:
        reasons = pp.excluded_columns()
        assert len(reasons) > 20
        assert all(len(reason) > 10 for reason in reasons.values())
        assert "TARGET LEAKAGE" in reasons["collision_severity"]


class TestFeatureSpec:
    def test_groups_do_not_overlap(self, synthetic_featured) -> None:
        spec = pp.build_feature_spec(synthetic_featured)
        assert len(set(spec.all_features)) == len(spec.all_features)

    def test_every_selected_feature_exists_in_the_frame(self, synthetic_featured) -> None:
        spec = pp.build_feature_spec(synthetic_featured)
        assert set(spec.all_features) <= set(synthetic_featured.columns)

    def test_coded_categories_are_in_the_categorical_group_not_the_numeric_one(
        self, synthetic_featured
    ) -> None:
        """weather_conditions is stored as an integer, but code 2 is not 'twice' code 1."""
        spec = pp.build_feature_spec(synthetic_featured)
        assert "weather_conditions" in spec.categorical
        assert "weather_conditions" not in spec.numeric

    def test_genuine_measurements_are_numeric(self, synthetic_featured) -> None:
        spec = pp.build_feature_spec(synthetic_featured)
        assert "age_of_casualty" in spec.numeric
        assert "speed_limit" in spec.numeric

    def test_describe_documents_the_treatment_of_each_feature(self, synthetic_featured) -> None:
        spec = pp.build_feature_spec(synthetic_featured)
        described = spec.describe()
        assert len(described) == len(spec.all_features)
        assert described["treatment"].notna().all()


class TestModelFrame:
    def test_the_frame_has_exactly_the_specified_columns_in_order(
        self, synthetic_featured
    ) -> None:
        spec = pp.build_feature_spec(synthetic_featured)
        frame = pp.prepare_model_frame(synthetic_featured, spec)
        assert list(frame.columns) == spec.all_features

    def test_categorical_columns_become_strings(self, synthetic_featured) -> None:
        spec = pp.build_feature_spec(synthetic_featured)
        frame = pp.prepare_model_frame(synthetic_featured, spec)
        values = frame[spec.categorical[0]].dropna()
        assert all(isinstance(v, str) for v in values)

    def test_missing_values_are_preserved_for_the_imputer(self, synthetic_featured) -> None:
        spec = pp.build_feature_spec(synthetic_featured)
        frame = pp.prepare_model_frame(synthetic_featured, spec)
        assert frame.isna().sum().sum() > 0, "cleaning left real NaNs; they must reach the imputer"


class TestPreprocessor:
    def test_it_is_a_column_transformer_with_three_branches(self, synthetic_featured) -> None:
        spec = pp.build_feature_spec(synthetic_featured)
        preprocessor = pp.build_preprocessor(spec)
        assert isinstance(preprocessor, ColumnTransformer)
        assert {name for name, _, _ in preprocessor.transformers} == {
            "numeric", "categorical", "binary"}

    def test_unlisted_columns_are_dropped_not_passed_through(self, synthetic_featured) -> None:
        """remainder='drop' is what stops a leaking column sneaking in."""
        spec = pp.build_feature_spec(synthetic_featured)
        assert pp.build_preprocessor(spec).remainder == "drop"

    def test_fitting_produces_a_numeric_matrix_with_no_missing_values(
        self, synthetic_featured
    ) -> None:
        spec = pp.build_feature_spec(synthetic_featured)
        frame = pp.prepare_model_frame(synthetic_featured, spec)
        preprocessor = pp.build_preprocessor(spec)
        matrix = preprocessor.fit_transform(frame)
        assert np.isfinite(matrix).all(), "the imputers must leave no NaN behind"
        assert matrix.shape[0] == len(frame)

    def test_an_unseen_category_does_not_crash_the_transform(self, synthetic_featured) -> None:
        """A value typed into the dashboard that never appeared in training must
        produce a row, not an exception."""
        spec = pp.build_feature_spec(synthetic_featured)
        frame = pp.prepare_model_frame(synthetic_featured, spec)
        preprocessor = pp.build_preprocessor(spec).fit(frame)
        novel = frame.head(1).copy()
        novel[spec.categorical[0]] = "a category that has never been seen"
        transformed = preprocessor.transform(novel)
        assert transformed.shape[0] == 1

    def test_the_transformer_is_fitted_once_and_reused(self, synthetic_featured) -> None:
        """Transforming twice must give identical output - no refitting."""
        spec = pp.build_feature_spec(synthetic_featured)
        frame = pp.prepare_model_frame(synthetic_featured, spec)
        preprocessor = pp.build_preprocessor(spec).fit(frame)
        np.testing.assert_allclose(preprocessor.transform(frame), preprocessor.transform(frame))


class TestSplitting:
    @pytest.fixture
    def toy_split(self) -> pp.DataSplits:
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(size=2000)})
        y = pd.Series((rng.random(2000) < 0.22).astype(int))
        return pp.split_data(X, y)

    def test_the_three_splits_are_disjoint(self, toy_split) -> None:
        train = set(toy_split.X_train.index)
        val = set(toy_split.X_val.index)
        test = set(toy_split.X_test.index)
        assert not (train & val) and not (train & test) and not (val & test)

    def test_every_row_lands_in_exactly_one_split(self, toy_split) -> None:
        total = len(toy_split.X_train) + len(toy_split.X_val) + len(toy_split.X_test)
        assert total == 2000

    def test_stratification_preserves_the_class_balance(self, toy_split) -> None:
        rates = [toy_split.y_train.mean(), toy_split.y_val.mean(), toy_split.y_test.mean()]
        assert max(rates) - min(rates) < 0.03

    def test_the_test_split_is_the_configured_share(self, toy_split) -> None:
        expected = get_config()["split"]["test_size"]
        assert abs(len(toy_split.X_test) / 2000 - expected) < 0.01

    def test_splitting_is_reproducible(self) -> None:
        rng = np.random.default_rng(1)
        X = pd.DataFrame({"a": rng.normal(size=500)})
        y = pd.Series((rng.random(500) < 0.3).astype(int))
        first = pp.split_data(X, y)
        second = pp.split_data(X, y)
        assert list(first.X_test.index) == list(second.X_test.index)

    def test_sizes_table_reports_the_positive_rate(self, toy_split) -> None:
        sizes = toy_split.sizes()
        assert list(sizes["split"]) == ["train", "validation", "test"]
        assert "positive_rate_%" in sizes.columns
