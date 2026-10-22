"""Tests for loading the raw data and assembling the analysis dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from road_safety import data_loader
from road_safety.config import PROJECT_ROOT, cfg_path, get_config, resolve_path


class TestConfiguration:
    def test_project_root_is_found_and_contains_the_marker(self) -> None:
        assert (PROJECT_ROOT / "config" / "config.yaml").is_file()

    def test_config_declares_the_expected_target(self) -> None:
        cfg = get_config()
        assert cfg["target"]["name"] == "is_ksi"
        assert cfg["target"]["source_column"] == "casualty_severity"

    def test_config_years_are_three_consecutive_full_years(self) -> None:
        years = get_config()["dataset"]["years"]
        assert years == sorted(years)
        assert len(years) == 3
        assert years[-1] - years[0] == 2

    def test_resolve_path_raises_a_helpful_error_for_a_missing_file(self) -> None:
        with pytest.raises(FileNotFoundError, match="download_data.py|run_pipeline.py"):
            resolve_path("data", "raw", "definitely_not_here.csv", must_exist=True)

    def test_leakage_columns_include_collision_severity(self) -> None:
        assert "collision_severity" in get_config()["leakage_columns"]
        assert "casualty_severity" in get_config()["leakage_columns"]


class TestMissingFileHandling:
    def test_load_raw_table_names_the_fix_when_a_file_is_absent(self) -> None:
        with pytest.raises(FileNotFoundError, match="download_data.py"):
            data_loader.load_raw_table("casualty", years=[1066])

    def test_raw_file_builds_the_published_filename(self) -> None:
        path = data_loader.raw_file("collision", 2024)
        assert path.name == "dft-road-casualty-statistics-collision-2024.csv"


class TestCodeLookup:
    def test_lookup_file_exists_and_has_the_expected_shape(self) -> None:
        lookup = data_loader.load_code_lookup()
        assert {"table", "field_name", "code", "label"} <= set(lookup.columns)
        assert len(lookup) > 1000

    def test_label_maps_cover_the_key_coded_columns(self) -> None:
        maps = data_loader.label_maps()
        for column in ("casualty_severity", "casualty_class", "vehicle_type",
                       "weather_conditions", "light_conditions", "urban_or_rural_area"):
            assert column in maps, f"{column} has no code list"

    def test_severity_codes_match_the_official_meanings(self) -> None:
        severity = data_loader.label_maps()["casualty_severity"]
        assert severity[1] == "Fatal"
        assert severity[2] == "Serious"
        assert severity[3] == "Slight"

    def test_free_text_fields_do_not_become_a_code_mapping(self) -> None:
        """`date` and `time` are documented with a format, not with codes."""
        maps = data_loader.label_maps()
        assert "date" not in maps
        assert "time" not in maps

    def test_add_labelled_columns_creates_readable_companions(self, synthetic_raw) -> None:
        out = data_loader.add_labelled_columns(synthetic_raw, ["casualty_class"])
        assert "casualty_class_label" in out.columns
        assert set(out["casualty_class_label"].dropna()) <= {
            "Driver or rider", "Passenger", "Pedestrian"}

    def test_labelling_leaves_the_numeric_code_in_place(self, synthetic_raw) -> None:
        out = data_loader.add_labelled_columns(synthetic_raw, ["casualty_class"])
        pd.testing.assert_series_equal(out["casualty_class"], synthetic_raw["casualty_class"])


@pytest.mark.needs_data
class TestRealDataLoading:
    def test_merge_preserves_one_row_per_casualty(self, raw_sample) -> None:
        """The joins must not duplicate casualties."""
        key = ["collision_index", "vehicle_reference", "casualty_reference"]
        assert raw_sample.duplicated(subset=key).sum() == 0

    def test_identifier_columns_are_read_as_text_not_floats(self, raw_sample) -> None:
        """A 13-digit id read as a float would lose precision."""
        assert str(raw_sample["collision_index"].dtype) == "string"

    def test_expected_column_groups_are_all_present(self, raw_sample) -> None:
        for column in ("casualty_severity", "collision_severity", "vehicle_type",
                       "age_of_casualty", "speed_limit", "date", "time"):
            assert column in raw_sample.columns

    def test_longitude_is_legitimately_negative_in_great_britain(self, raw_sample) -> None:
        """Guards against anyone 'fixing' negative longitudes as if they were sentinels."""
        longitude = pd.to_numeric(raw_sample["longitude"], errors="coerce")
        assert (longitude < 0).sum() > 0
        assert longitude.min() > -9.0

    def test_dates_are_published_as_text_in_day_first_format(self, raw_sample) -> None:
        sample = raw_sample["date"].dropna().iloc[0]
        assert isinstance(sample, str)
        day, month, year = sample.split("/")
        assert len(day) == 2 and len(month) == 2 and len(year) == 4


@pytest.mark.needs_data
class TestRawDataIsNeverModified:
    def test_raw_csv_files_are_unchanged_by_loading(self) -> None:
        """Hash the raw files, load them, hash again: the bytes must match."""
        import hashlib

        paths = [data_loader.raw_file(t, 2023) for t in ("collision", "casualty", "vehicle")]
        paths = [p for p in paths if p.is_file()]
        if not paths:
            pytest.skip("Raw data not downloaded.")

        def digest(path: Path) -> str:
            hasher = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    hasher.update(chunk)
            return hasher.hexdigest()

        before = {p: digest(p) for p in paths}
        data_loader.build_analysis_dataset(years=[2023], nrows=1000)
        after = {p: digest(p) for p in paths}
        assert before == after, "Loading the data modified a file in data/raw"


class TestParquetRoundTrip:
    def test_saving_and_reloading_preserves_the_data(self, synthetic_raw, tmp_path) -> None:
        path = tmp_path / "round_trip.parquet"
        data_loader.save_parquet(synthetic_raw, path)
        assert path.is_file()
        reloaded = pd.read_parquet(path)
        assert reloaded.shape == synthetic_raw.shape
        assert list(reloaded.columns) == list(synthetic_raw.columns)

    def test_save_parquet_creates_missing_directories(self, synthetic_raw, tmp_path) -> None:
        path = tmp_path / "a" / "b" / "c.parquet"
        data_loader.save_parquet(synthetic_raw, path)
        assert path.is_file()
