"""Feature engineering.

The distinction the notebooks draw, and that this module sits in the middle of:

* **Cleaning** repairs what is *wrong* (a -1 that means "unknown", an engine of
  1 cc). It is decided by the data's own documentation and by physics.
* **Feature engineering** creates new columns that express domain knowledge the
  raw columns only imply (that 23:00 is "night", that a motorcyclist is
  unprotected). It is decided by what we know about road safety.
* **Preprocessing** converts whatever columns exist into the numeric matrix an
  estimator requires (scaling, encoding, imputation). It is decided by the
  algorithm, and it must be *fitted on the training split only*.

Everything here is a deterministic row-wise function of existing columns, so it
can run before the train/test split without leaking anything: no statistic is
computed across rows.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

#: Casualty types with no vehicle structure around the person. Protection is
#: the single strongest known driver of injury severity, so expressing it
#: directly gives the model information it would otherwise have to infer from
#: a 20-category code.
UNPROTECTED_CASUALTY_TYPES = {
    0,   # Pedestrian
    1,   # Cyclist
    2,   # Motorcycle 50cc and under rider or passenger
    3,   # Motorcycle 125cc and under rider or passenger
    4,   # Motorcycle over 125cc and up to 500cc rider or passenger
    5,   # Motorcycle over 500cc rider or passenger
    16,  # Horse rider
    22,  # Mobility scooter rider
    23,  # Electric motorcycle rider or passenger
    97,  # Motorcycle - unknown cc
    103, 104, 105, 106,  # historic motorcycle codes
}

#: Vehicle types that are heavy goods or public-service vehicles. Mass matters:
#: the energy transferred in a collision scales with it.
HEAVY_VEHICLE_TYPES = {10, 11, 17, 18, 20, 21, 98, 113}


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar and clock features extracted from the parsed timestamp."""
    out = df.copy()
    if "collision_date" in out.columns:
        date = pd.to_datetime(out["collision_date"], errors="coerce")
        out["year"] = date.dt.year.astype("Int16")
        out["month"] = date.dt.month.astype("Int8")
        out["month_name"] = date.dt.month_name().astype("category")
        out["quarter"] = date.dt.quarter.astype("Int8")
        out["day_of_month"] = date.dt.day.astype("Int8")
        out["week_of_year"] = date.dt.isocalendar().week.astype("Int16")
        out["day_name"] = date.dt.day_name().astype("category")
        # Monday=0 ... Sunday=6, so 5 and 6 are the weekend.
        out["is_weekend"] = date.dt.dayofweek.isin([5, 6]).astype("Int8")

    if "collision_hour" in out.columns:
        hour = pd.to_numeric(out["collision_hour"], errors="coerce")
        out["is_night"] = ((hour >= 22) | (hour < 6)).astype("Int8")
        # Weekday commuting peaks, which have a distinctive collision profile.
        peak = hour.between(7, 9) | hour.between(16, 18)
        out["is_rush_hour"] = (peak & (out.get("is_weekend", 0) == 0)).astype("Int8")
        out["time_of_day_band"] = pd.cut(
            hour,
            bins=[-0.1, 5.99, 11.99, 17.99, 23.99],
            labels=["Night (00-06)", "Morning (06-12)", "Afternoon (12-18)", "Evening (18-24)"],
        ).astype("category")
        # The hour is cyclical: 23:00 and 00:00 are one hour apart, but as plain
        # numbers they are 23 apart. Sine/cosine encoding preserves that.
        out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return out


def add_person_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features describing the injured person."""
    out = df.copy()
    if "age_of_casualty" in out.columns:
        age = pd.to_numeric(out["age_of_casualty"], errors="coerce")
        out["casualty_age_group"] = pd.cut(
            age,
            bins=[-0.1, 15, 24, 39, 59, 74, 120],
            labels=["0-15 Child", "16-24 Young adult", "25-39 Adult",
                    "40-59 Middle-aged", "60-74 Older adult", "75+ Elderly"],
        ).astype("category")
        # Physical frailty rises sharply with age, independently of the crash.
        out["is_elderly_casualty"] = (age >= 70).astype("Int8").mask(age.isna())
        out["is_child_casualty"] = (age < 16).astype("Int8").mask(age.isna())

    if "casualty_type" in out.columns:
        ctype = pd.to_numeric(out["casualty_type"], errors="coerce")
        out["is_unprotected_casualty"] = (
            ctype.isin(UNPROTECTED_CASUALTY_TYPES).astype("Int8").mask(ctype.isna())
        )
    if "casualty_class" in out.columns:
        cls = pd.to_numeric(out["casualty_class"], errors="coerce")
        out["is_pedestrian"] = (cls == 3).astype("Int8").mask(cls.isna())
    return out


def add_collision_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features describing the circumstances of the crash."""
    out = df.copy()

    if "speed_limit" in out.columns:
        limit = pd.to_numeric(out["speed_limit"], errors="coerce")
        out["speed_limit_band"] = pd.cut(
            limit,
            bins=[0, 20, 30, 40, 60, 70],
            labels=["<=20 mph", "30 mph", "40 mph", "50-60 mph", "70 mph"],
        ).astype("category")
        out["is_high_speed_road"] = (limit >= 50).astype("Int8").mask(limit.isna())

    if "light_conditions" in out.columns:
        light = pd.to_numeric(out["light_conditions"], errors="coerce")
        # Codes 4, 5, 6 are the three darkness states that remain after the
        # "lighting unknown" code has been turned into NaN by cleaning.
        out["is_dark"] = light.isin([4, 5, 6]).astype("Int8").mask(light.isna())
        out["is_dark_unlit"] = light.isin([5, 6]).astype("Int8").mask(light.isna())

    if "weather_conditions" in out.columns:
        weather = pd.to_numeric(out["weather_conditions"], errors="coerce")
        out["is_adverse_weather"] = (
            weather.isin([2, 3, 4, 5, 6, 7]).astype("Int8").mask(weather.isna())
        )
    if "road_surface_conditions" in out.columns:
        surface = pd.to_numeric(out["road_surface_conditions"], errors="coerce")
        out["is_slippery_surface"] = (
            surface.isin([2, 3, 4, 5]).astype("Int8").mask(surface.isna())
        )
    if "junction_detail" in out.columns:
        junction = pd.to_numeric(out["junction_detail"], errors="coerce")
        out["at_junction"] = (junction != 0).astype("Int8").mask(junction.isna())

    if "number_of_vehicles" in out.columns:
        vehicles = pd.to_numeric(out["number_of_vehicles"], errors="coerce")
        out["is_single_vehicle_collision"] = (vehicles == 1).astype("Int8").mask(vehicles.isna())
        out["is_multi_vehicle_pileup"] = (vehicles >= 3).astype("Int8").mask(vehicles.isna())

    if "vehicle_type" in out.columns:
        vtype = pd.to_numeric(out["vehicle_type"], errors="coerce")
        out["is_heavy_vehicle_involved"] = (
            vtype.isin(HEAVY_VEHICLE_TYPES).astype("Int8").mask(vtype.isna())
        )
    return out


def add_exposure_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features combining two columns into a single risk indicator."""
    out = df.copy()
    if {"is_unprotected_casualty", "is_high_speed_road"}.issubset(out.columns):
        # An unprotected person struck at high speed is the worst combination
        # in road safety; an interaction term states it explicitly rather than
        # relying on a linear model to discover it.
        out["unprotected_on_high_speed_road"] = (
            out["is_unprotected_casualty"].fillna(0) * out["is_high_speed_road"].fillna(0)
        ).astype("Int8")
    if {"is_dark_unlit", "is_pedestrian"}.issubset(out.columns):
        out["pedestrian_in_unlit_dark"] = (
            out["is_pedestrian"].fillna(0) * out["is_dark_unlit"].fillna(0)
        ).astype("Int8")
    return out


#: Applied in order by :func:`engineer_features`.
FEATURE_STEPS = (
    add_time_features,
    add_person_features,
    add_collision_features,
    add_exposure_features,
)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add every engineered feature to a copy of *df*."""
    out = df.copy()
    for step in FEATURE_STEPS:
        out = step(out)
    return out


def new_feature_names(before: pd.DataFrame, after: pd.DataFrame) -> List[str]:
    """Which columns :func:`engineer_features` added, for reporting."""
    return [c for c in after.columns if c not in before.columns]
