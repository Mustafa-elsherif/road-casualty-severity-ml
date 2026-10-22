"""Loading the raw STATS19 tables and assembling the analysis dataset.

Three separate CSV tables are published for each year:

* ``collision`` - one row per reported road collision (the event).
* ``vehicle``   - one row per vehicle involved in a collision.
* ``casualty``  - one row per injured person.

The unit of observation for this project is **one casualty**, because the
question we want to answer is about how badly an individual person was hurt.
We therefore use the casualty table as the base and attach the context of the
collision it belongs to and of the vehicle the casualty was travelling in (or,
for pedestrians, the vehicle that struck them).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from .config import cfg_path, get_config, resolve_path

# ---------------------------------------------------------------------------
# Raw file access
# ---------------------------------------------------------------------------

#: Columns that STATS19 publishes as text, plus the join keys. Reading them as
#: strings prevents pandas from turning an id such as "2023010427324" into a
#: float and losing precision, and keeps leading zeros in reference numbers.
STRING_COLUMNS = {
    "collision_index",
    "collision_ref_no",
    "lsoa_of_accident_location",
    "lsoa_of_casualty",
    "lsoa_of_driver",
    "local_authority_ons_district",
    "local_authority_highway",
    "local_authority_highway_current",
    "generic_make_model",
    "date",
    "time",
}


def raw_file(table: str, year: int) -> Path:
    """Path of one published raw CSV, e.g. ``("casualty", 2024)``."""
    cfg = get_config()
    name = f"dft-road-casualty-statistics-{table}-{year}.csv"
    return resolve_path(cfg["paths"]["raw"], name)


def load_raw_table(
    table: str,
    years: Optional[Iterable[int]] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Read one STATS19 table for the configured years and concatenate it.

    ``nrows`` limits the rows read *per year*; it exists so that unit tests and
    quick exploratory runs stay fast. It is never used for reported results.
    """
    cfg = get_config()
    years = list(years) if years is not None else list(cfg["dataset"]["years"])
    frames: List[pd.DataFrame] = []
    for year in years:
        path = raw_file(table, year)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing raw file '{path.name}'. "
                "Run 'python scripts/download_data.py' first."
            )
        # low_memory=False makes pandas read a whole column before choosing a
        # dtype, which avoids the mixed-type warnings these files trigger on
        # columns that contain both codes and blanks.
        frame = pd.read_csv(
            path,
            dtype={c: "string" for c in STRING_COLUMNS},
            low_memory=False,
            nrows=nrows,
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


#: Label used where the official code list gives code 0 no label at all. The
#: wording states plainly that the reading is ours, not the DfT's.
BLANK_LABEL = "None recorded (blank in official guide)"

#: Columns that are genuine continuous measurements. Their entry in the DfT code
#: list documents only the -1 sentinel and a format note, not a set of
#: categories, so they must never be treated as coded columns.
CONTINUOUS_COLUMNS = {
    "age_of_casualty", "age_of_driver", "age_of_vehicle", "engine_capacity_cc",
    "speed_limit", "number_of_vehicles", "number_of_casualties",
    "longitude", "latitude", "first_road_number", "second_road_number",
}


def load_code_lookup() -> pd.DataFrame:
    """The official DfT code list (code -> human-readable label)."""
    path = cfg_path("code_lookup", must_exist=True)
    return pd.read_csv(path, dtype={"code": "string", "label": "string"})


def label_maps() -> Dict[str, Dict[int, str]]:
    """Build ``{column_name: {code: label}}`` from the official code list.

    Only integer codes are kept: the code list also documents free-text fields
    (``date``, ``time``, ``generic_make_model``) with a format description
    rather than a value, and those must not become a mapping.
    """
    lookup = load_code_lookup()
    maps: Dict[str, Dict[int, str]] = {}
    for field, group in lookup.groupby("field_name"):
        mapping: Dict[int, str] = {}
        for code, label in zip(group["code"], group["label"]):
            if pd.isna(code):
                continue
            try:
                value = int(str(code).strip())
            except ValueError:
                continue  # a format description, not a code
            if pd.isna(label) or not str(label).strip():
                # Several condition and hazard fields list code 0 with an empty
                # label. In context it is the "nothing of the kind listed
                # occurred" baseline, but the official guide does not say so, so
                # the interpretation is marked rather than asserted.
                mapping[value] = BLANK_LABEL if value == 0 else f"Code {value} (unlabelled)"
            else:
                mapping[value] = str(label).strip()
        if mapping:
            maps[str(field)] = mapping
    return maps


def add_labelled_columns(
    df: pd.DataFrame,
    columns: Iterable[str],
    suffix: str = "_label",
) -> pd.DataFrame:
    """Attach readable ``<column>_label`` companions for coded columns.

    The numeric code is kept, because it is the value the official
    documentation refers to, and the label is added for charts and for the data
    dictionary. Codes with no entry in the official list become <NA> rather
    than an invented label.
    """
    maps = label_maps()
    out = df.copy()
    for column in columns:
        if column not in out.columns or column not in maps:
            continue
        out[f"{column}{suffix}"] = (
            pd.to_numeric(out[column], errors="coerce")
            .map(maps[column])
            .astype("category")
        )
    return out


# ---------------------------------------------------------------------------
# Assembling the casualty-level analysis dataset
# ---------------------------------------------------------------------------

#: Collision-level context carried into the casualty-level dataset. The three
#: tables together have 100 columns; we keep those that describe the
#: circumstances of the crash and drop police bookkeeping fields.
COLLISION_COLUMNS = [
    "collision_index", "collision_year", "longitude", "latitude", "police_force",
    "collision_severity", "number_of_vehicles", "number_of_casualties", "date",
    "day_of_week", "time", "local_authority_ons_district", "first_road_class",
    "road_type", "speed_limit", "junction_detail", "junction_control",
    "pedestrian_crossing", "light_conditions", "weather_conditions",
    "road_surface_conditions", "special_conditions_at_site", "carriageway_hazards",
    "urban_or_rural_area", "did_police_officer_attend_scene_of_accident",
    "trunk_road_flag",
]

#: Vehicle-level context. ``vehicle_reference`` is part of the join key.
VEHICLE_COLUMNS = [
    "collision_index", "vehicle_reference", "vehicle_type", "towing_and_articulation",
    "vehicle_manoeuvre", "junction_location", "skidding_and_overturning",
    "hit_object_in_carriageway", "vehicle_leaving_carriageway",
    "hit_object_off_carriageway", "first_point_of_impact", "vehicle_left_hand_drive",
    "journey_purpose_of_driver", "sex_of_driver", "age_of_driver",
    "engine_capacity_cc", "propulsion_code", "age_of_vehicle", "generic_make_model",
    "driver_imd_decile",
]

#: Casualty-level columns (the base table).
CASUALTY_COLUMNS = [
    "collision_index", "vehicle_reference", "casualty_reference", "casualty_class",
    "sex_of_casualty", "age_of_casualty", "age_band_of_casualty", "casualty_severity",
    "pedestrian_location", "pedestrian_movement", "car_passenger",
    "bus_or_coach_passenger", "pedestrian_road_maintenance_worker", "casualty_type",
    "casualty_imd_decile", "escooter_flag",
]


def build_analysis_dataset(
    years: Optional[Iterable[int]] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Join casualty + collision + vehicle into one casualty-level table.

    Join logic
    ----------
    * casualty -> collision on ``collision_index`` (many-to-one: several people
      can be hurt in one crash).
    * casualty -> vehicle on ``collision_index`` **and** ``vehicle_reference``
      (one-to-one: ``vehicle_reference`` identifies the vehicle within the
      collision that this casualty is associated with).

    Both joins are LEFT joins from the casualty side, so no casualty is lost if
    a matching context record is absent; such gaps are reported instead of
    being hidden.
    """
    casualty = load_raw_table("casualty", years, nrows=nrows)
    collision = load_raw_table("collision", years, nrows=nrows)
    vehicle = load_raw_table("vehicle", years, nrows=nrows)

    casualty = casualty[[c for c in CASUALTY_COLUMNS if c in casualty.columns]]
    collision = collision[[c for c in COLLISION_COLUMNS if c in collision.columns]]
    vehicle = vehicle[[c for c in VEHICLE_COLUMNS if c in vehicle.columns]]

    # Guard the assumption that collision_index is a primary key of the
    # collision table. If it were not, the merge would duplicate casualties.
    duplicated_collisions = int(collision["collision_index"].duplicated().sum())
    if duplicated_collisions:
        raise ValueError(
            f"collision_index is not unique in the collision table "
            f"({duplicated_collisions} duplicates); the join would duplicate casualties."
        )

    merged = casualty.merge(
        collision, on="collision_index", how="left", validate="many_to_one"
    )
    merged = merged.merge(
        vehicle,
        on=["collision_index", "vehicle_reference"],
        how="left",
        validate="many_to_one",
    )
    return merged


def save_parquet(df: pd.DataFrame, path: Path) -> Path:
    """Write a DataFrame to Parquet, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_analysis_raw() -> pd.DataFrame:
    """The merged-but-uncleaned dataset produced by the pipeline."""
    return pd.read_parquet(cfg_path("analysis_raw", must_exist=True))


def load_analysis_clean() -> pd.DataFrame:
    """The cleaned dataset produced by the pipeline."""
    return pd.read_parquet(cfg_path("analysis_clean", must_exist=True))
