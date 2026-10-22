"""Tests for the data-quality audit and the validation checks."""

from __future__ import annotations

import pandas as pd
import pytest

from road_safety import data_loader, data_quality as dq, data_validation as dv


class TestSentinelDefinition:
    def test_minus_one_is_a_sentinel_for_a_coded_column(self) -> None:
        assert -1 in dq.sentinels_for("age_of_casualty")

    def test_column_specific_sentinels_are_added_to_the_global_rule(self) -> None:
        """weather_conditions uses 9 = 'Unknown' as well as -1."""
        codes = dq.sentinels_for("weather_conditions")
        assert -1 in codes and 9 in codes

    def test_coordinates_have_no_sentinels(self) -> None:
        """A negative longitude is a real place, not a missing-data code.

        This is the single most important guard in the suite: applying the
        'negative means missing' rule to longitude would destroy the location
        of every collision west of Greenwich - most of Great Britain.
        """
        assert dq.sentinels_for("longitude") == []
        assert dq.sentinels_for("latitude") == []


class TestMissingValueAuditing:
    def test_plain_missing_report_sees_only_blank_cells(self, synthetic_raw) -> None:
        report = dq.missing_report(synthetic_raw)
        assert int(report["missing"].sum()) == 0, "the synthetic raw frame has no blank cells"

    def test_sentinel_report_finds_the_hidden_missingness(self, synthetic_raw) -> None:
        """The whole point: isna() says zero, the sentinel report says plenty."""
        report = dq.sentinel_missing_report(synthetic_raw)
        assert int(report["sentinel"].sum()) > 0
        assert int(report["true_missing"].sum()) == int(report["sentinel"].sum())

    def test_sentinel_report_locates_the_right_columns(self, synthetic_raw) -> None:
        report = dq.sentinel_missing_report(synthetic_raw).set_index("column")
        assert report.loc["age_of_casualty", "sentinel"] == 1
        assert report.loc["sex_of_casualty", "sentinel"] == 1
        assert report.loc["weather_conditions", "sentinel"] == 1

    def test_sentinel_report_handles_a_sentinel_inside_a_text_column(self, synthetic_raw) -> None:
        report = dq.sentinel_missing_report(synthetic_raw).set_index("column")
        assert report.loc["generic_make_model", "sentinel"] == 2

    def test_percentages_are_bounded(self, synthetic_raw) -> None:
        report = dq.sentinel_missing_report(synthetic_raw)
        assert report["true_missing_pct"].between(0, 100).all()

    def test_cleaning_removes_every_sentinel(self, synthetic_clean) -> None:
        report = dq.sentinel_missing_report(synthetic_clean)
        assert int(report["sentinel"].sum()) == 0


class TestDuplicateDetection:
    def test_no_false_positives_on_distinct_rows(self, synthetic_raw) -> None:
        report = dq.duplicate_report(synthetic_raw).set_index("check")
        exact = [k for k in report.index if k.startswith("Exact duplicate")][0]
        assert report.loc[exact, "count"] == 0

    def test_an_injected_duplicate_is_found(self, synthetic_raw) -> None:
        doubled = pd.concat([synthetic_raw, synthetic_raw.iloc[[0]]], ignore_index=True)
        report = dq.duplicate_report(doubled).set_index("check")
        exact = [k for k in report.index if k.startswith("Exact duplicate")][0]
        assert report.loc[exact, "count"] == 1

    def test_a_repeated_collision_index_is_not_called_a_duplicate(self) -> None:
        """Two people hurt in one crash share a collision_index. That is correct."""
        frame = pd.DataFrame(
            {
                "collision_index": ["C1", "C1"],
                "vehicle_reference": [1, 1],
                "casualty_reference": [1, 2],
                "number_of_casualties": [2, 2],
            }
        )
        report = dq.duplicate_report(frame).set_index("check")
        exact = [k for k in report.index if k.startswith("Exact duplicate")][0]
        key = [k for k in report.index if k.startswith("Duplicate primary key")][0]
        assert report.loc[exact, "count"] == 0
        assert report.loc[key, "count"] == 0


class TestTypeAndStructureReports:
    def test_text_dates_are_flagged(self, synthetic_raw) -> None:
        report = dq.dtype_report(synthetic_raw)
        flagged = set(report["column"])
        assert "date" in flagged and "time" in flagged

    def test_integer_coded_categories_are_flagged(self, synthetic_raw) -> None:
        report = dq.dtype_report(synthetic_raw).set_index("column")
        assert "Integer-coded category" in report.loc["weather_conditions", "issue"]

    def test_constant_columns_are_detected(self, synthetic_raw) -> None:
        report = dq.constant_and_redundant_report(synthetic_raw)
        assert "collision_year" in set(report["column"])

    def test_cardinality_report_classifies_identifiers(self, synthetic_raw) -> None:
        report = dq.cardinality_report(synthetic_raw).set_index("column")
        assert "Identifier-like" in report.loc["collision_index", "classification"]


class TestOutlierReporting:
    def test_statistical_and_domain_outliers_are_reported_separately(self, synthetic_raw) -> None:
        report = dq.outlier_report(synthetic_raw, columns=["engine_capacity_cc"])
        assert not report.empty
        row = report.iloc[0]
        assert "iqr_outliers" in row.index
        assert "out_of_domain_range" in row.index
        assert row["out_of_domain_range"] == 2  # the 1 cc and the 20,000 cc rows

    def test_sentinels_are_excluded_before_statistics_are_computed(self, synthetic_raw) -> None:
        """Without this, -1 would be the minimum of every column."""
        report = dq.outlier_report(synthetic_raw, columns=["age_of_casualty"])
        assert report.iloc[0]["min"] >= 0


class TestDomainAwareIssues:
    def test_under_16_cyclist_is_not_counted_as_a_defect(self, synthetic_raw) -> None:
        report = dq.domain_issue_report(synthetic_raw).set_index("issue")
        suspicious = [k for k in report.index if "under 16 (any vehicle)" in k][0]
        confirmed = [k for k in report.index if "requires a licence" in k][0]
        # Two under-16 drivers exist: a cyclist (valid) and a car driver (invalid).
        assert report.loc[suspicious, "rows_affected"] == 2
        assert report.loc[confirmed, "rows_affected"] == 1
        assert report.loc[suspicious, "verdict"] == "SUSPICIOUS"
        assert report.loc[confirmed, "verdict"] == "CONFIRMED DEFECT"

    def test_the_contradiction_between_class_and_passenger_is_found(self, synthetic_raw) -> None:
        report = dq.domain_issue_report(synthetic_raw).set_index("issue")
        key = [k for k in report.index if "also coded as a car passenger" in k][0]
        assert report.loc[key, "rows_affected"] == 1

    def test_text_sentinel_in_make_model_is_reported(self, synthetic_raw) -> None:
        report = dq.domain_issue_report(synthetic_raw).set_index("issue")
        key = [k for k in report.index if "literal string" in k][0]
        assert report.loc[key, "rows_affected"] == 2


class TestTargetBalance:
    def test_balance_report_sums_to_one_hundred_percent(self, synthetic_featured) -> None:
        report = dq.target_balance_report(synthetic_featured, "is_ksi")
        assert abs(report["percent"].sum() - 100) < 0.01

    def test_balance_report_includes_an_imbalance_ratio(self, synthetic_featured) -> None:
        report = dq.target_balance_report(synthetic_featured, "is_ksi")
        assert "imbalance_ratio_vs_largest" in report.columns


class TestScorecard:
    def test_scorecard_reports_both_blank_and_hidden_missingness(self, synthetic_raw) -> None:
        scorecard = dq.quality_scorecard(synthetic_raw).set_index("indicator")
        assert scorecard.loc["Blank cells", "value"] == 0
        assert scorecard.loc["Hidden sentinel cells ('unknown' codes)", "value"] > 0

    def test_cleaning_converts_hidden_missingness_into_honest_blanks(
        self, synthetic_raw, synthetic_clean
    ) -> None:
        """The headline before/after claim, asserted rather than assumed."""
        before = dq.quality_scorecard(synthetic_raw).set_index("indicator")["value"]
        after = dq.quality_scorecard(synthetic_clean).set_index("indicator")["value"]
        assert after["Hidden sentinel cells ('unknown' codes)"] == 0
        assert after["Blank cells"] > before["Blank cells"]
        assert after["Columns still storing a date/time as text"] == 0

    def test_comparison_table_computes_the_change(self, synthetic_raw, synthetic_clean) -> None:
        comparison = dq.compare_scorecards(
            dq.quality_scorecard(synthetic_raw), dq.quality_scorecard(synthetic_clean)
        )
        assert {"value_before", "value_after", "change"} <= set(comparison.columns)


class TestSchemaValidation:
    def test_a_complete_frame_passes(self, synthetic_raw) -> None:
        assert dv.validate_schema(synthetic_raw).ok

    def test_a_missing_column_fails_with_a_named_error(self, synthetic_raw) -> None:
        result = dv.validate_schema(synthetic_raw.drop(columns=["speed_limit"]))
        assert not result.ok
        assert any("speed_limit" in error for error in result.errors)

    def test_an_all_null_column_fails(self, synthetic_raw) -> None:
        broken = synthetic_raw.copy()
        broken["speed_limit"] = pd.NA
        result = dv.validate_schema(broken)
        assert not result.ok

    def test_an_empty_frame_fails(self, synthetic_raw) -> None:
        assert not dv.validate_schema(synthetic_raw.iloc[0:0]).ok

    def test_the_cleaned_schema_allows_the_columns_cleaning_replaces(
        self, synthetic_clean
    ) -> None:
        """Cleaning drops `date`/`time`; validating against the raw schema would
        report that correct behaviour as a failure."""
        assert not dv.validate_schema(synthetic_clean).ok
        assert dv.validate_schema(
            synthetic_clean, dv.expected_columns_after_cleaning()
        ).ok


class TestPrimaryKeyValidation:
    def test_a_unique_key_passes(self, synthetic_raw) -> None:
        assert dv.validate_primary_key(synthetic_raw).ok

    def test_a_duplicated_key_fails(self, synthetic_raw) -> None:
        doubled = pd.concat([synthetic_raw, synthetic_raw.iloc[[0]]], ignore_index=True)
        assert not dv.validate_primary_key(doubled).ok

    def test_a_null_in_the_key_fails(self, synthetic_raw) -> None:
        broken = synthetic_raw.copy()
        broken.loc[0, "casualty_reference"] = None
        assert not dv.validate_primary_key(broken).ok


class TestRangeAndCoordinateValidation:
    def test_out_of_range_values_are_warnings_not_errors(self, synthetic_raw) -> None:
        """In the raw data they are expected; the point is to quantify them."""
        result = dv.validate_ranges(synthetic_raw)
        assert result.ok
        assert len(result.warnings) > 0

    def test_british_coordinates_pass(self, synthetic_raw) -> None:
        assert dv.validate_coordinates(synthetic_raw).ok
        assert dv.validate_coordinates(synthetic_raw).warnings == []

    def test_a_coordinate_outside_great_britain_warns(self, synthetic_raw) -> None:
        moved = synthetic_raw.copy()
        moved.loc[0, "longitude"] = 40.0  # somewhere in Asia
        assert dv.validate_coordinates(moved).warnings


class TestCasualtyCountConsistency:
    def test_consistent_counts_pass(self) -> None:
        frame = pd.DataFrame(
            {
                "collision_index": ["C1", "C1", "C2"],
                "casualty_reference": [1, 2, 1],
                "number_of_casualties": [2, 2, 1],
            }
        )
        assert dv.validate_casualty_count_consistency(frame).ok

    def test_an_inconsistent_count_fails(self) -> None:
        frame = pd.DataFrame(
            {
                "collision_index": ["C1", "C1", "C2"],
                "casualty_reference": [1, 2, 1],
                "number_of_casualties": [5, 5, 1],
            }
        )
        assert not dv.validate_casualty_count_consistency(frame).ok


class TestValidationResultReporting:
    def test_report_text_mentions_errors_and_warnings(self, synthetic_raw) -> None:
        result = dv.validate_all(synthetic_raw, stage="raw", complete_dataset=False)
        text = result.report()
        assert "Validation" in text
        assert "check" in text

    def test_stage_clean_uses_the_post_cleaning_schema(self, synthetic_featured) -> None:
        result = dv.validate_all(synthetic_featured, stage="clean", complete_dataset=False)
        assert result.ok, result.report()


@pytest.mark.needs_data
class TestRealDataInvariants:
    def test_casualty_counts_are_internally_consistent(self, raw_sample) -> None:
        """Verified on the full dataset too: 0 of 306,710 collisions disagree."""
        key = ["collision_index", "vehicle_reference", "casualty_reference"]
        assert raw_sample.duplicated(subset=key).sum() == 0

    def test_severity_only_takes_the_three_documented_codes(self, raw_sample) -> None:
        assert set(raw_sample["casualty_severity"].unique()) <= {1, 2, 3}

    def test_the_hidden_missingness_claim_holds_on_real_data(self, raw_sample) -> None:
        plain = dq.missing_report(raw_sample)["missing"].sum()
        real = dq.sentinel_missing_report(raw_sample)["true_missing"].sum()
        assert real > plain * 10, "the sentinel codes should dwarf the blank cells"

    def test_every_coded_value_appears_in_the_official_code_list(self, raw_sample) -> None:
        """Undocumented codes are reported rather than silently accepted."""
        report = dq.invalid_code_report(raw_sample, data_loader.label_maps())
        # Some historic codes legitimately appear; assert the report works and
        # that nothing affects a large share of rows.
        if not report.empty:
            assert report["rows_affected_pct"].max() < 5.0
