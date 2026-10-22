"""Shared pytest fixtures.

Most fixtures build a small synthetic frame rather than reading the real files.
That keeps the suite fast and, more importantly, lets a test construct the
exact defect it is checking for - a -1 in a particular column, a contradiction
between two fields - instead of hoping the real data happens to contain one.

A few tests do need the real files; they are marked ``needs_data`` and skip
cleanly when the pipeline has not been run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from road_safety.config import cfg_path, resolve_path  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "needs_data: requires the downloaded raw data")
    config.addinivalue_line("markers", "needs_pipeline: requires scripts/run_pipeline.py to have run")
    config.addinivalue_line("markers", "needs_model: requires a saved model artefact")


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture
def synthetic_raw() -> pd.DataFrame:
    """A small frame that reproduces every defect class the cleaner handles.

    Eight rows, each carrying a deliberate problem:

    0. clean baseline row
    1. ``-1`` sentinels in age, sex and weather
    2. an impossible engine capacity (1 cc)
    3. an under-16 *cyclist* - valid, must survive cleaning untouched
    4. an under-16 *car driver* - invalid, must be nulled
    5. a make/model of the literal string ``"-1"``
    6. a driver who is also coded as a car passenger (contradiction)
    7. an engine capacity of 20,000 cc (impossible)
    """
    return pd.DataFrame(
        {
            "collision_index": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"],
            "vehicle_reference": [1, 1, 1, 1, 1, 1, 1, 1],
            "casualty_reference": [1, 1, 1, 1, 1, 1, 1, 1],
            "casualty_class": [1, 2, 3, 1, 1, 1, 1, 2],
            "sex_of_casualty": [1, -1, 2, 1, 2, 1, 1, 2],
            "age_of_casualty": [35, -1, 50, 12, 14, 40, 22, 61],
            "age_band_of_casualty": [6, -1, 8, 4, 4, 7, 5, 9],
            "casualty_severity": [3, 2, 1, 3, 3, 2, 3, 3],
            "casualty_type": [9, 0, 1, 1, 9, 9, 9, 9],
            "car_passenger": [0, 0, 0, 0, 0, 0, 2, 1],
            "bus_or_coach_passenger": [0, 0, 0, 0, 0, 0, 0, 0],
            "pedestrian_location": [0, 0, 1, 0, 0, 0, 0, 0],
            "pedestrian_movement": [0, 0, 3, 0, 0, 0, 0, 0],
            "pedestrian_road_maintenance_worker": [0, -1, 0, 0, 0, 0, 0, 0],
            "casualty_imd_decile": [5, -1, 3, 4, 6, 7, 2, 8],
            "escooter_flag": [0, 0, 0, 0, 0, 0, 0, 0],
            "collision_year": [2023] * 8,
            "longitude": [-1.21, -0.14, 0.21, -2.58, -1.33, -0.07, -2.47, -1.59],
            "latitude": [54.56, 51.40, 51.59, 53.43, 54.56, 51.52, 53.76, 54.55],
            "police_force": [1, 1, 1, 1, 1, 1, 1, 1],
            "collision_severity": [3, 2, 1, 3, 3, 2, 3, 3],
            "number_of_vehicles": [2, 1, 2, 1, 2, 2, 1, 3],
            "number_of_casualties": [1, 1, 1, 1, 1, 1, 1, 1],
            "date": ["04/03/2023", "16/04/2023", "27/06/2023", "14/08/2023",
                     "19/01/2023", "23/04/2023", "02/08/2023", "11/11/2023"],
            "day_of_week": [7, 1, 3, 2, 5, 1, 4, 7],
            "time": ["12:10", "20:54", "09:30", "09:03", "08:45", "13:00", "16:30", "23:15"],
            "local_authority_ons_district": ["E06000002"] * 8,
            "first_road_class": [6, 3, 5, 3, 6, 6, 6, 3],
            "road_type": [6, 6, 6, 1, 6, 6, 6, 9],
            "speed_limit": [30, 30, 30, 60, 30, 20, 30, 70],
            "junction_detail": [0, 13, 0, 0, 16, 0, 0, -1],
            "junction_control": [-1, 4, -1, 4, 4, -1, -1, -1],
            "pedestrian_crossing": [0, 0, 1, 0, 0, 0, 0, -1],
            "light_conditions": [1, 4, 1, 1, 1, 1, 1, 7],
            "weather_conditions": [1, 9, 1, 2, 1, 1, 1, 1],
            "road_surface_conditions": [1, 2, 1, 1, 1, 1, 1, 9],
            "special_conditions_at_site": [0, -1, 0, 0, -1, 0, 0, -1],
            "carriageway_hazards": [0, 0, 0, 0, 0, 0, 0, -1],
            "urban_or_rural_area": [1, 1, 1, 2, 1, 1, 1, 2],
            "did_police_officer_attend_scene_of_accident": [1, 1, 1, 1, 1, 1, 1, 1],
            "trunk_road_flag": [2, 2, 2, 1, 2, 2, 2, -1],
            # Row 3 is a pedal cycle (code 1); row 4 is a car (code 9).
            "vehicle_type": [9, 9, 9, 1, 9, 9, 9, 9],
            "towing_and_articulation": [0, 0, 0, 0, 0, 0, 0, 0],
            "vehicle_manoeuvre": [2, 19, 9, 5, 2, 2, 2, 99],
            "junction_location": [0, 1, 0, 0, 6, 0, 0, -1],
            "skidding_and_overturning": [0, 0, 0, 0, 0, 0, 0, -1],
            "hit_object_in_carriageway": [0, 0, 0, 0, 0, 0, 0, 99],
            "vehicle_leaving_carriageway": [0, 0, 0, 0, 0, 0, 0, -1],
            "hit_object_off_carriageway": [0, 0, 0, 0, 0, 0, 0, 99],
            "first_point_of_impact": [2, 1, 4, 1, 2, 2, 2, -1],
            "vehicle_left_hand_drive": [1, 1, 1, 1, 1, 1, 1, 1],
            "journey_purpose_of_driver": [6, 1, 6, 6, 6, 6, 6, -1],
            "sex_of_driver": [1, 2, 1, 1, 1, 1, 1, 3],
            # Row 3: a 12-year-old cyclist (valid). Row 4: a 14-year-old car driver (invalid).
            "age_of_driver": [35, 44, 50, 12, 14, 40, 22, -1],
            "engine_capacity_cc": [1598, 1, 1998, -1, 1200, 2000, 1400, 20000],
            "propulsion_code": [1, 1, 2, -1, 1, 1, 1, -1],
            "age_of_vehicle": [6, 11, 3, -1, 5, 8, 2, -1],
            "generic_make_model": ["FORD FOCUS", " ford  focus ", "VOLVO MODEL MISSING",
                                   "-1", "BMW 3 SERIES", "AUDI A4", "KIA CEED", "-1"],
            "driver_imd_decile": [4, -1, 7, 3, 6, 2, 8, -1],
        }
    )


@pytest.fixture
def synthetic_clean(synthetic_raw: pd.DataFrame) -> pd.DataFrame:
    """The synthetic frame after the real cleaning pipeline has run on it."""
    from road_safety.cleaning import clean_dataset

    cleaned, _ = clean_dataset(synthetic_raw)
    return cleaned


@pytest.fixture
def synthetic_featured(synthetic_clean: pd.DataFrame) -> pd.DataFrame:
    from road_safety.feature_engineering import engineer_features

    return engineer_features(synthetic_clean)


@pytest.fixture(scope="session")
def real_clean() -> pd.DataFrame:
    """The real cleaned dataset, or skip if the pipeline has not been run."""
    path = resolve_path("data/processed/analysis_clean.parquet")
    if not path.is_file():
        pytest.skip("Cleaned dataset not found; run `python scripts/run_pipeline.py` first.")
    return pd.read_parquet(path)


@pytest.fixture(scope="session")
def raw_sample() -> pd.DataFrame:
    """One complete year of the real raw data, or skip if it is absent.

    A whole year is used rather than ``nrows=N``. Truncating the three tables
    independently would break the joins between them by construction, so the
    merged frame would be full of artificial gaps and the tests would be
    measuring the truncation rather than the data. One year is ~133,000 rows
    and loads in a few seconds, which is cheap enough for a session fixture.
    """
    from road_safety.data_loader import build_analysis_dataset, raw_file

    if not raw_file("casualty", 2023).is_file():
        pytest.skip("Raw data not found; run `python scripts/download_data.py` first.")
    return build_analysis_dataset(years=[2023])
