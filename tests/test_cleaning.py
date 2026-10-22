"""Tests for the cleaning pipeline.

The theme running through these tests: cleaning must repair what is wrong
*without* destroying what is merely unusual, and it must never touch the raw
input frame.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from road_safety import cleaning
from road_safety.cleaning import CleaningLog


class TestCleaningLog:
    def test_an_empty_log_still_produces_a_well_formed_frame(self) -> None:
        frame = CleaningLog().to_frame()
        assert frame.empty
        assert "justification" in frame.columns

    def test_entries_are_numbered_in_order(self) -> None:
        log = CleaningLog()
        log.record("step one", "a", "problem", "action")
        log.record("step two", "b", "problem", "action")
        assert list(log.to_frame()["order"]) == [1, 2]

    def test_every_entry_carries_a_justification(self, synthetic_raw) -> None:
        _, log = cleaning.clean_dataset(synthetic_raw)
        frame = log.to_frame()
        assert (frame["justification"].str.len() > 20).all(), \
            "every transformation must explain why it was applied"

    def test_summary_reports_real_totals(self, synthetic_raw) -> None:
        _, log = cleaning.clean_dataset(synthetic_raw)
        assert "transformation" in log.summary()


class TestRawDataIsNotMutated:
    def test_clean_dataset_does_not_modify_its_input(self, synthetic_raw) -> None:
        """The guarantee that makes 'the raw data is never touched' true in code."""
        before = synthetic_raw.copy(deep=True)
        cleaning.clean_dataset(synthetic_raw)
        pd.testing.assert_frame_equal(synthetic_raw, before)

    def test_each_step_returns_a_new_object(self, synthetic_raw) -> None:
        log = CleaningLog()
        out = cleaning.convert_sentinels_to_na(synthetic_raw, log)
        assert out is not synthetic_raw


class TestNoRowsAreLostSilently:
    def test_row_count_is_preserved_when_there_are_no_duplicates(self, synthetic_raw) -> None:
        cleaned, log = cleaning.clean_dataset(synthetic_raw)
        assert len(cleaned) == len(synthetic_raw)
        assert int(log.to_frame()["rows_removed"].sum()) == 0

    def test_removing_a_duplicate_is_logged_with_its_count(self, synthetic_raw) -> None:
        doubled = pd.concat([synthetic_raw, synthetic_raw.iloc[[0]]], ignore_index=True)
        cleaned, log = cleaning.clean_dataset(doubled)
        assert len(cleaned) == len(synthetic_raw)
        assert int(log.to_frame()["rows_removed"].sum()) == 1


class TestDateTimeParsing:
    def test_date_is_parsed_to_a_real_datetime(self, synthetic_clean) -> None:
        assert pd.api.types.is_datetime64_any_dtype(synthetic_clean["collision_date"])

    def test_day_first_format_is_honoured(self, synthetic_clean) -> None:
        """'04/03/2023' must be 4 March, not 3 April."""
        first = synthetic_clean["collision_date"].iloc[0]
        assert (first.day, first.month, first.year) == (4, 3, 2023)

    def test_hour_is_extracted_correctly(self, synthetic_clean) -> None:
        assert synthetic_clean["collision_hour"].iloc[0] == 12
        assert synthetic_clean["collision_hour"].iloc[7] == 23

    def test_hours_are_within_the_clock(self, synthetic_clean) -> None:
        hours = pd.to_numeric(synthetic_clean["collision_hour"], errors="coerce").dropna()
        assert hours.between(0, 23).all()

    def test_a_combined_timestamp_is_produced(self, synthetic_clean) -> None:
        assert "collision_datetime" in synthetic_clean.columns
        assert pd.api.types.is_datetime64_any_dtype(synthetic_clean["collision_datetime"])

    def test_an_unparseable_date_becomes_na_rather_than_raising(self) -> None:
        frame = pd.DataFrame({"date": ["not a date", "01/01/2023"],
                              "time": ["12:00", "bad"]})
        out = cleaning.parse_datetime(frame, CleaningLog())
        assert out["collision_date"].isna().iloc[0]
        assert pd.isna(out["collision_hour"].iloc[1])


class TestSentinelConversion:
    def test_sentinels_become_real_missing_values(self, synthetic_raw) -> None:
        out = cleaning.convert_sentinels_to_na(synthetic_raw, CleaningLog())
        assert pd.isna(out["age_of_casualty"].iloc[1])
        assert pd.isna(out["sex_of_casualty"].iloc[1])
        assert pd.isna(out["weather_conditions"].iloc[1])

    def test_genuine_values_are_untouched(self, synthetic_raw) -> None:
        out = cleaning.convert_sentinels_to_na(synthetic_raw, CleaningLog())
        assert out["age_of_casualty"].iloc[0] == 35
        assert out["weather_conditions"].iloc[0] == 1

    def test_negative_longitudes_survive(self, synthetic_raw) -> None:
        """The most dangerous possible over-reach, asserted against."""
        out = cleaning.convert_sentinels_to_na(synthetic_raw, CleaningLog())
        assert out["longitude"].notna().all()
        assert (out["longitude"] < 0).sum() == 7

    def test_a_text_column_sentinel_is_converted(self, synthetic_raw) -> None:
        out = cleaning.convert_sentinels_to_na(synthetic_raw, CleaningLog())
        assert pd.isna(out["generic_make_model"].iloc[3])

    def test_conversion_is_logged_per_column(self, synthetic_raw) -> None:
        log = CleaningLog()
        cleaning.convert_sentinels_to_na(synthetic_raw, log)
        columns = set(log.to_frame()["column"])
        assert {"age_of_casualty", "sex_of_casualty", "weather_conditions"} <= columns


class TestImplausibleValues:
    def test_an_impossible_engine_capacity_is_nulled(self, synthetic_clean) -> None:
        assert pd.isna(synthetic_clean["engine_capacity_cc"].iloc[1])   # 1 cc
        assert pd.isna(synthetic_clean["engine_capacity_cc"].iloc[7])   # 20,000 cc

    def test_a_valid_engine_capacity_survives(self, synthetic_clean) -> None:
        assert synthetic_clean["engine_capacity_cc"].iloc[0] == 1598

    def test_values_are_never_replaced_with_zero(self, synthetic_clean) -> None:
        """Replacing an unknown with 0 would invent a false measurement."""
        capacity = pd.to_numeric(synthetic_clean["engine_capacity_cc"], errors="coerce")
        assert (capacity.dropna() > 0).all()

    def test_an_under_16_car_driver_is_nulled(self, synthetic_clean) -> None:
        """Row 4: a 14-year-old recorded as driving a car - impossible."""
        assert pd.isna(synthetic_clean["age_of_driver"].iloc[4])

    def test_an_under_16_cyclist_is_preserved(self, synthetic_clean) -> None:
        """Row 3: a 12-year-old cyclist - entirely valid, must not be touched.

        A blanket 'age < 16 is invalid' rule would have destroyed about 6,000
        genuine cycling records in the real dataset.
        """
        assert synthetic_clean["age_of_driver"].iloc[3] == 12

    def test_coordinates_outside_great_britain_are_nulled(self, synthetic_raw) -> None:
        moved = synthetic_raw.copy()
        moved.loc[0, "longitude"] = 40.0
        cleaned, _ = cleaning.clean_dataset(moved)
        assert pd.isna(cleaned["longitude"].iloc[0])
        assert pd.isna(cleaned["latitude"].iloc[0])

    def test_a_genuine_mass_casualty_count_is_preserved(self, synthetic_raw) -> None:
        """142 casualties in one collision is real, and must survive cleaning."""
        frame = synthetic_raw.copy()
        frame.loc[0, "number_of_casualties"] = 142
        cleaned, _ = cleaning.clean_dataset(frame)
        assert cleaned["number_of_casualties"].iloc[0] == 142


class TestTextStandardisation:
    def test_case_and_whitespace_are_normalised(self, synthetic_clean) -> None:
        """' ford  focus ' and 'FORD FOCUS' must become the same value."""
        assert synthetic_clean["generic_make_model"].iloc[0] == "FORD FOCUS"
        assert synthetic_clean["generic_make_model"].iloc[1] == "FORD FOCUS"

    def test_variants_collapse_to_one_category(self, synthetic_clean) -> None:
        values = synthetic_clean["generic_make_model"].dropna()
        assert (values == "FORD FOCUS").sum() == 2

    def test_the_make_is_extracted_even_when_the_model_is_missing(self, synthetic_clean) -> None:
        assert synthetic_clean["vehicle_make"].iloc[2] == "VOLVO"
        assert synthetic_clean["vehicle_model_known"].iloc[2] == 0

    def test_model_known_flag_is_set_when_the_model_is_present(self, synthetic_clean) -> None:
        assert synthetic_clean["vehicle_model_known"].iloc[0] == 1


class TestContradictions:
    def test_the_driver_who_is_also_a_passenger_is_resolved(self, synthetic_clean) -> None:
        """Row 6: casualty_class says driver, car_passenger says passenger."""
        assert pd.isna(synthetic_clean["car_passenger"].iloc[6])

    def test_the_row_itself_is_kept(self, synthetic_clean, synthetic_raw) -> None:
        assert len(synthetic_clean) == len(synthetic_raw)

    def test_a_genuine_passenger_is_untouched(self, synthetic_clean) -> None:
        assert synthetic_clean["car_passenger"].iloc[7] == 1


class TestTargetCreation:
    def test_ksi_is_one_for_fatal_and_serious(self, synthetic_clean) -> None:
        severity = pd.to_numeric(synthetic_clean["casualty_severity"], errors="coerce")
        ksi = synthetic_clean["is_ksi"]
        assert (ksi[severity == 1] == 1).all()
        assert (ksi[severity == 2] == 1).all()

    def test_ksi_is_zero_for_slight(self, synthetic_clean) -> None:
        severity = pd.to_numeric(synthetic_clean["casualty_severity"], errors="coerce")
        assert (synthetic_clean["is_ksi"][severity == 3] == 0).all()

    def test_the_target_is_strictly_binary_with_no_missing_values(self, synthetic_clean) -> None:
        assert set(synthetic_clean["is_ksi"].unique()) <= {0, 1}
        assert synthetic_clean["is_ksi"].notna().all()

    def test_a_readable_severity_label_is_added(self, synthetic_clean) -> None:
        labels = set(synthetic_clean["casualty_severity_label"].dropna())
        assert labels <= {"Fatal", "Serious", "Slight"}


class TestColumnRemoval:
    def test_superseded_text_columns_are_dropped(self, synthetic_clean) -> None:
        assert "date" not in synthetic_clean.columns
        assert "time" not in synthetic_clean.columns

    def test_the_redundant_age_band_is_dropped(self, synthetic_clean) -> None:
        assert "age_band_of_casualty" not in synthetic_clean.columns
        assert "age_of_casualty" in synthetic_clean.columns

    def test_each_removal_is_logged(self, synthetic_raw) -> None:
        _, log = cleaning.clean_dataset(synthetic_raw)
        removals = log.to_frame().query("step == 'Column removal'")
        assert set(removals["column"]) >= {"date", "time", "age_band_of_casualty"}


class TestPipelineOrdering:
    def test_sentinels_are_handled_before_range_checks(self) -> None:
        """If the order were reversed, -1 would be reported as an impossible
        value rather than as missing data."""
        steps = [step.__name__ for step in cleaning.PIPELINE_STEPS]
        assert steps.index("convert_sentinels_to_na") < steps.index("fix_implausible_values")

    def test_the_target_is_created_before_columns_are_dropped(self) -> None:
        steps = [step.__name__ for step in cleaning.PIPELINE_STEPS]
        assert steps.index("add_target") < steps.index("drop_uninformative_columns")

    def test_the_pipeline_is_idempotent(self, synthetic_clean) -> None:
        """Cleaning already-clean data must not change it further."""
        twice, log = cleaning.clean_dataset(synthetic_clean)
        assert len(twice) == len(synthetic_clean)
        assert int(log.to_frame()["rows_removed"].sum()) == 0


@pytest.mark.needs_data
class TestCleaningRealData:
    def test_no_sentinels_survive_on_real_data(self, raw_sample) -> None:
        from road_safety import data_quality as dq

        cleaned, _ = cleaning.clean_dataset(raw_sample)
        assert int(dq.sentinel_missing_report(cleaned)["sentinel"].sum()) == 0

    def test_no_casualty_is_lost(self, raw_sample) -> None:
        cleaned, _ = cleaning.clean_dataset(raw_sample)
        assert len(cleaned) == len(raw_sample)

    def test_real_under_16_cyclists_survive(self, raw_sample) -> None:
        cleaned, _ = cleaning.clean_dataset(raw_sample)
        age = pd.to_numeric(cleaned["age_of_driver"], errors="coerce")
        vtype = pd.to_numeric(cleaned["vehicle_type"], errors="coerce")
        young_cyclists = ((age < 16) & (vtype == 1)).sum()
        assert young_cyclists > 0, "under-16 cyclists should be preserved, not nulled"
