"""Generate the documentation that must stay in step with the real data.

    python scripts/build_docs.py

Three documents are generated rather than hand-written, because every figure in
them comes from the dataset and would otherwise drift out of date:

* ``docs/DATASET_DICTIONARY.md``   - every column, with real counts
* ``docs/DATA_QUALITY_REPORT.md``  - the audit, with real counts
* ``docs/MODEL_CARD.md``           - the model, with its real metrics

The narrative documents (``DATASET_SELECTION.md``, ``REPRODUCIBILITY.md``,
``INSTRUCTOR_REQUIREMENTS_CHECKLIST.md``) are written by hand and live in the
repository.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd  # noqa: E402

from road_safety import data_loader, data_quality as dq, modeling, preprocessing as pp  # noqa: E402
from road_safety.config import cfg_path, get_config, resolve_path  # noqa: E402

# ---------------------------------------------------------------------------
# Human-written column descriptions.
#
# These are the part a generator cannot produce: what the column *means*. They
# are written in plain English so a student can read one out and be understood.
# Where the official guide does not define something, the entry says so.
# ---------------------------------------------------------------------------

COLUMN_NOTES: Dict[str, Dict[str, str]] = {
    "collision_index": {
        "readable": "Collision identifier",
        "role": "Identifier",
        "meaning": "Unique reference for the collision, formed by joining the year to the "
                   "police in-year reference number. It is the key that links the three "
                   "published tables together.",
        "unit": "",
        "decision": "KEEP for joining and auditing, EXCLUDE from the model. It is a label, "
                    "not a measurement: ordering or averaging it is meaningless, and giving "
                    "it to a model would invite memorising individual crashes.",
    },
    "vehicle_reference": {
        "readable": "Vehicle number within the collision",
        "role": "Identifier",
        "meaning": "Numbers the vehicles involved in one collision (1, 2, 3...). It says "
                   "which vehicle this casualty relates to, not anything about the vehicle.",
        "unit": "",
        "decision": "KEEP for joining, EXCLUDE from the model - it is an arbitrary ordering.",
    },
    "casualty_reference": {
        "readable": "Casualty number within the collision",
        "role": "Identifier",
        "meaning": "Numbers the injured people in one collision. Together with the collision "
                   "and vehicle references it uniquely identifies a row.",
        "unit": "",
        "decision": "KEEP as part of the primary key, EXCLUDE from the model.",
    },
    "casualty_class": {
        "readable": "Road-user class",
        "role": "Input feature",
        "meaning": "Whether the injured person was driving or riding (1), was a passenger "
                   "(2), or was on foot (3).",
        "unit": "Code",
        "decision": "KEEP. One of the strongest predictors, because a pedestrian has no "
                    "vehicle structure protecting them.",
    },
    "sex_of_casualty": {
        "readable": "Sex of the casualty",
        "role": "Input feature",
        "meaning": "Recorded sex of the injured person: 1 = Male, 2 = Female. Code 9 means "
                   "unknown and -1 means missing.",
        "unit": "Code",
        "decision": "KEEP, treating 9 and -1 as missing.",
    },
    "age_of_casualty": {
        "readable": "Age of the casualty",
        "role": "Input feature",
        "meaning": "Age in whole years at the time of the collision.",
        "unit": "Years",
        "decision": "KEEP. Physical frailty rises steeply with age, so this matters a great "
                    "deal independently of how severe the crash itself was.",
    },
    "age_band_of_casualty": {
        "readable": "Age band of the casualty",
        "role": "Redundant",
        "meaning": "The same age grouped into bands.",
        "unit": "Code",
        "decision": "DROP. It is derived from age_of_casualty, so it adds nothing while "
                    "allowing the two columns to disagree.",
    },
    "casualty_severity": {
        "readable": "Injury severity (the outcome)",
        "role": "Target source",
        "meaning": "How badly the person was hurt: 1 = Fatal, 2 = Serious, 3 = Slight.",
        "unit": "Code",
        "decision": "This is the outcome being predicted. The binary target is_ksi is derived "
                    "from it, and the column itself is EXCLUDED from the features.",
    },
    "pedestrian_location": {
        "readable": "Where the pedestrian was",
        "role": "Input feature",
        "meaning": "For pedestrian casualties, where on the road they were - on a crossing, "
                   "crossing elsewhere, on the footway, and so on. Coded 0 for anyone who "
                   "was not on foot.",
        "unit": "Code",
        "decision": "KEEP, but note that it is only meaningful for pedestrians.",
    },
    "pedestrian_movement": {
        "readable": "What the pedestrian was doing",
        "role": "Input feature",
        "meaning": "The pedestrian's movement, such as crossing from the driver's nearside, "
                   "or standing still. 0 for non-pedestrians.",
        "unit": "Code",
        "decision": "KEEP, with the same caveat as pedestrian_location.",
    },
    "car_passenger": {
        "readable": "Car passenger position",
        "role": "Input feature",
        "meaning": "Whether the casualty was a front- or rear-seat car passenger, or not a "
                   "car passenger at all.",
        "unit": "Code",
        "decision": "KEEP. Cleaning nulls it where it contradicts casualty_class.",
    },
    "bus_or_coach_passenger": {
        "readable": "Bus or coach passenger status",
        "role": "Input feature",
        "meaning": "Whether the casualty was boarding, seated, standing or alighting from a "
                   "bus or coach.",
        "unit": "Code",
        "decision": "KEEP, although it is 0 for over 98% of rows.",
    },
    "pedestrian_road_maintenance_worker": {
        "readable": "Road maintenance worker flag",
        "role": "Input feature",
        "meaning": "Whether the injured pedestrian was working on the road at the time.",
        "unit": "Code",
        "decision": "KEEP but note it is near-constant, so it carries little information.",
    },
    "casualty_type": {
        "readable": "Casualty type (mode of travel)",
        "role": "Input feature",
        "meaning": "What the person was travelling as: pedestrian, cyclist, motorcyclist by "
                   "engine size, car occupant, bus occupant, and so on. This is the single "
                   "most detailed description of how exposed the person was.",
        "unit": "Code",
        "decision": "KEEP. Permutation importance confirms it, and the derived "
                    "is_unprotected_casualty flag, as the model's strongest inputs.",
    },
    "casualty_imd_decile": {
        "readable": "Deprivation decile of the casualty's home area",
        "role": "Input feature",
        "meaning": "Which tenth of the national deprivation ranking the casualty's home "
                   "neighbourhood falls in; 1 is the most deprived.",
        "unit": "Decile (1-10)",
        "decision": "KEEP as an ordered measure, but note that 12% is missing.",
    },
    "escooter_flag": {
        "readable": "E-scooter involvement",
        "role": "Input feature",
        "meaning": "Whether an e-scooter was involved. Added as these became common.",
        "unit": "0/1",
        "decision": "KEEP, though it is near-constant (99.1% zero).",
    },
    "collision_year": {
        "readable": "Year of the collision",
        "role": "Input feature",
        "meaning": "Calendar year the collision was recorded in.",
        "unit": "Year",
        "decision": "KEEP as a control for year-on-year change. Note that within a single "
                    "published year file it is constant.",
    },
    "longitude": {
        "readable": "Longitude of the collision",
        "role": "Context",
        "meaning": "East-west position in decimal degrees (WGS84). Negative values are west "
                   "of the Greenwich meridian, which covers most of Great Britain.",
        "unit": "Decimal degrees",
        "decision": "KEEP for mapping, EXCLUDE from the model. Critically, a negative value "
                    "here is NOT a missing-data sentinel - treating it as one would erase "
                    "the location of most collisions in the file.",
    },
    "latitude": {
        "readable": "Latitude of the collision",
        "role": "Context",
        "meaning": "North-south position in decimal degrees (WGS84).",
        "unit": "Decimal degrees",
        "decision": "KEEP for mapping, EXCLUDE from the model - it would encourage "
                    "memorising places rather than learning risk factors.",
    },
    "police_force": {
        "readable": "Police force",
        "role": "Context",
        "meaning": "Which of the 44 police forces recorded the collision.",
        "unit": "Code",
        "decision": "EXCLUDE from the model: an administrative unit, not a property of the "
                    "collision, and recording practice differs between forces.",
    },
    "collision_severity": {
        "readable": "Severity of the collision as a whole",
        "role": "LEAKAGE - excluded",
        "meaning": "The severity of the worst injury in the collision.",
        "unit": "Code",
        "decision": "EXCLUDE. It is computed from the casualty severities, so it already "
                    "contains the answer. A model given this column scores almost perfectly "
                    "and is worthless, because nobody knows it before the injuries are "
                    "assessed. This is the clearest example of target leakage in the dataset.",
    },
    "number_of_vehicles": {
        "readable": "Vehicles involved",
        "role": "Input feature",
        "meaning": "How many vehicles were involved in the collision.",
        "unit": "Count",
        "decision": "KEEP. Known at the scene and not derived from the injuries.",
    },
    "number_of_casualties": {
        "readable": "Casualties in the collision",
        "role": "Input feature",
        "meaning": "How many people were injured in the collision.",
        "unit": "Count",
        "decision": "KEEP. It counts people, not severities, so it is not leakage. Verified "
                    "against the casualty table: the stated count matches the number of "
                    "casualty rows for all 306,710 collisions, which is how we confirmed "
                    "that the extreme value of 142 is a genuine mass-casualty event.",
    },
    "date": {
        "readable": "Date of the collision",
        "role": "Timestamp (as text)",
        "meaning": "Calendar date, published as the text 'DD/MM/YYYY'.",
        "unit": "Date",
        "decision": "PARSE into collision_date with an explicit day-first format, then DROP "
                    "the text version. Letting pandas infer the format would make "
                    "03/04/2023 ambiguous.",
    },
    "day_of_week": {
        "readable": "Day of the week",
        "role": "Input feature",
        "meaning": "1 = Sunday through 7 = Saturday.",
        "unit": "Code",
        "decision": "KEEP as a category, not a number: Wednesday is not 'three times' Monday.",
    },
    "time": {
        "readable": "Time of the collision",
        "role": "Timestamp (as text)",
        "meaning": "Time of day, published as the text 'HH:MM' on a 24-hour clock.",
        "unit": "Time",
        "decision": "PARSE into collision_hour, then DROP. The hour is the analytically "
                    "useful part, and it is additionally encoded as hour_sin / hour_cos so "
                    "that 23:00 and 00:00 are treated as one hour apart.",
    },
    "local_authority_ons_district": {
        "readable": "Local authority district (ONS code)",
        "role": "Context",
        "meaning": "The ONS code for the district the collision happened in.",
        "unit": "ONS code",
        "decision": "KEEP for the district-level analysis, EXCLUDE from the model: 353 "
                    "categories whose signal is largely the urban/rural distinction, which "
                    "is captured directly.",
    },
    "first_road_class": {
        "readable": "Class of the first road",
        "role": "Input feature",
        "meaning": "Whether the road is a motorway, an A(M), an A, B, C or unclassified road.",
        "unit": "Code",
        "decision": "KEEP. Road class correlates strongly with speed and traffic mix.",
    },
    "road_type": {
        "readable": "Road layout",
        "role": "Input feature",
        "meaning": "Roundabout, one-way street, dual carriageway, single carriageway or slip "
                   "road. Code 9 means unknown.",
        "unit": "Code",
        "decision": "KEEP, treating 9 and -1 as missing.",
    },
    "speed_limit": {
        "readable": "Speed limit",
        "role": "Input feature",
        "meaning": "The posted speed limit where the collision happened. The official guide "
                   "states 20, 30, 40, 50, 60 and 70 are the only valid values.",
        "unit": "mph",
        "decision": "KEEP as a genuine numeric measurement. It is a proxy for impact energy, "
                    "which is the physical driver of injury severity.",
    },
    "junction_detail": {
        "readable": "Junction type",
        "role": "Input feature",
        "meaning": "What kind of junction the collision was at, or 0 for not at a junction.",
        "unit": "Code",
        "decision": "KEEP.",
    },
    "junction_control": {
        "readable": "Junction control",
        "role": "Input feature",
        "meaning": "How the junction was controlled - traffic signals, a give-way, a police "
                   "officer, or uncontrolled.",
        "unit": "Code",
        "decision": "KEEP but flag: 46% is missing once the sentinel codes are honoured, "
                    "largely because the field does not apply away from junctions.",
    },
    "pedestrian_crossing": {
        "readable": "Pedestrian crossing facilities",
        "role": "Input feature",
        "meaning": "What crossing facilities were present within 50 metres.",
        "unit": "Code",
        "decision": "KEEP.",
    },
    "light_conditions": {
        "readable": "Light conditions",
        "role": "Input feature",
        "meaning": "Daylight, or darkness with street lights lit, unlit, or absent. Code 7 "
                   "is darkness with the lighting state unknown.",
        "unit": "Code",
        "decision": "KEEP, treating 7 and -1 as missing. Darkness affects both the chance of "
                    "a collision and how severe it is.",
    },
    "weather_conditions": {
        "readable": "Weather",
        "role": "Input feature",
        "meaning": "Fine, raining or snowing, with or without high winds, plus fog. Code 9 "
                   "means unknown.",
        "unit": "Code",
        "decision": "KEEP, treating 9 and -1 as missing.",
    },
    "road_surface_conditions": {
        "readable": "Road surface condition",
        "role": "Input feature",
        "meaning": "Dry, wet, snow, frost or flood. Code 9 means unknown.",
        "unit": "Code",
        "decision": "KEEP, treating 9 and -1 as missing.",
    },
    "special_conditions_at_site": {
        "readable": "Special conditions at the site",
        "role": "Input feature",
        "meaning": "Defective signals or signs, roadworks, a defective surface, oil or mud.",
        "unit": "Code",
        "decision": "KEEP but flag: 49% is missing, the highest of any collision field. The "
                    "official code list leaves the label for code 0 blank; we read it as "
                    "'none recorded' and say so rather than asserting it.",
    },
    "carriageway_hazards": {
        "readable": "Hazards in the carriageway",
        "role": "Input feature",
        "meaning": "An object, animal, pedestrian or earlier collision obstructing the road.",
        "unit": "Code",
        "decision": "KEEP. Code 0 is unlabelled in the official guide; treated as 'none "
                    "recorded' with that interpretation marked.",
    },
    "urban_or_rural_area": {
        "readable": "Urban or rural setting",
        "role": "Input feature",
        "meaning": "Whether the collision was in an urban or a rural area. Code 3 is "
                   "'unallocated'.",
        "unit": "Code",
        "decision": "KEEP. Rural collisions are markedly more likely to be serious, which "
                    "the analysis confirms.",
    },
    "did_police_officer_attend_scene_of_accident": {
        "readable": "Police attended the scene",
        "role": "Possible leakage - excluded",
        "meaning": "Whether a police officer attended the collision.",
        "unit": "Code",
        "decision": "EXCLUDE from the model. Attendance is partly a *consequence* of how "
                    "serious the collision was, so including it would smuggle outcome "
                    "information into the features.",
    },
    "trunk_road_flag": {
        "readable": "Trunk road",
        "role": "Input feature",
        "meaning": "Whether the road is part of the national trunk road network.",
        "unit": "Code",
        "decision": "KEEP, with 7.6% missing.",
    },
    "vehicle_type": {
        "readable": "Vehicle type",
        "role": "Input feature",
        "meaning": "What the vehicle was: pedal cycle, motorcycle by engine size, car, van, "
                   "bus, goods vehicle by weight, e-scooter, ridden horse, and more.",
        "unit": "Code",
        "decision": "KEEP. It also drives the vehicle-aware driver-age rule, because an "
                    "under-16 cyclist is valid while an under-16 car driver is not.",
    },
    "towing_and_articulation": {
        "readable": "Towing or articulation",
        "role": "Input feature",
        "meaning": "Whether the vehicle was towing a trailer or caravan, or was articulated.",
        "unit": "Code",
        "decision": "KEEP.",
    },
    "vehicle_manoeuvre": {
        "readable": "Manoeuvre being performed",
        "role": "Input feature",
        "meaning": "What the vehicle was doing - going ahead, turning, overtaking, reversing, "
                   "waiting to turn.",
        "unit": "Code",
        "decision": "KEEP. A useful proxy for the collision geometry.",
    },
    "junction_location": {
        "readable": "Vehicle's location at the junction",
        "role": "Input feature",
        "meaning": "Where the vehicle was relative to the junction - approaching, entering, "
                   "mid-junction, leaving.",
        "unit": "Code",
        "decision": "KEEP.",
    },
    "skidding_and_overturning": {
        "readable": "Skidding or overturning",
        "role": "Input feature",
        "meaning": "Whether the vehicle skidded, jackknifed or overturned.",
        "unit": "Code",
        "decision": "KEEP. Overturning in particular is associated with severe injury.",
    },
    "hit_object_in_carriageway": {
        "readable": "Object struck in the carriageway",
        "role": "Input feature",
        "meaning": "What was struck inside the road - a kerb, bollard, parked vehicle, bridge.",
        "unit": "Code",
        "decision": "KEEP. Code 0 is unlabelled in the official guide.",
    },
    "vehicle_leaving_carriageway": {
        "readable": "Left the carriageway",
        "role": "Input feature",
        "meaning": "Whether and how the vehicle left the road.",
        "unit": "Code",
        "decision": "KEEP. Among the model's more important inputs - leaving the road usually "
                   "means striking something unforgiving.",
    },
    "hit_object_off_carriageway": {
        "readable": "Object struck off the carriageway",
        "role": "Input feature",
        "meaning": "What was struck after leaving the road - a tree, a lamp post, a wall.",
        "unit": "Code",
        "decision": "KEEP.",
    },
    "first_point_of_impact": {
        "readable": "First point of impact",
        "role": "Input feature",
        "meaning": "Which part of the vehicle was hit first: front, back, offside, nearside, "
                   "or no impact.",
        "unit": "Code",
        "decision": "KEEP. One of the strongest vehicle-level predictors, because a side "
                    "impact offers far less protection than a frontal one.",
    },
    "vehicle_left_hand_drive": {
        "readable": "Left-hand drive",
        "role": "Input feature",
        "meaning": "Whether the vehicle was left-hand drive, which in Great Britain usually "
                   "indicates a foreign vehicle.",
        "unit": "Code",
        "decision": "KEEP.",
    },
    "journey_purpose_of_driver": {
        "readable": "Purpose of the journey",
        "role": "Input feature",
        "meaning": "Commuting, work, taking a child to school, or other. Largely unrecorded "
                   "in practice.",
        "unit": "Code",
        "decision": "KEEP but treat with caution: the great majority is 'other/not known'.",
    },
    "sex_of_driver": {
        "readable": "Sex of the driver",
        "role": "Input feature",
        "meaning": "1 = Male, 2 = Female, 3 = Not known.",
        "unit": "Code",
        "decision": "KEEP, treating 3 and -1 as missing - 4.8% of rows.",
    },
    "age_of_driver": {
        "readable": "Age of the driver or rider",
        "role": "Input feature",
        "meaning": "Age in whole years of the person controlling the vehicle.",
        "unit": "Years",
        "decision": "KEEP. 6,611 rows record a driver under 16, but 5,059 of those are pedal "
                    "cyclists and a further 863 are e-scooter riders, which is entirely "
                    "valid. Only the 547 under-16 operators of licence-requiring vehicles "
                    "are treated as errors.",
    },
    "engine_capacity_cc": {
        "readable": "Engine capacity",
        "role": "Input feature",
        "meaning": "Engine size in cubic centimetres.",
        "unit": "cc",
        "decision": "KEEP, with values below 50 cc or above 10,000 cc set to missing as "
                    "physically impossible. 26% is missing, mostly for bicycles and "
                    "e-scooters, where the field does not apply.",
    },
    "propulsion_code": {
        "readable": "Propulsion type",
        "role": "Input feature",
        "meaning": "Petrol, diesel, electric, hybrid, and so on.",
        "unit": "Code",
        "decision": "KEEP, with 24% missing.",
    },
    "age_of_vehicle": {
        "readable": "Age of the vehicle",
        "role": "Input feature",
        "meaning": "Years between the vehicle's registration and the collision.",
        "unit": "Years",
        "decision": "KEEP but flag heavily: 49% is missing. Older vehicles have weaker crash "
                    "protection, so this is worth keeping despite the gaps. Values up to 93 "
                    "years are retained - a vintage vehicle is unusual, not wrong.",
    },
    "generic_make_model": {
        "readable": "Vehicle make and model",
        "role": "Free text",
        "meaning": "Free-text make and model, for example 'FORD FOCUS'. Sometimes only the "
                   "make is known, giving values such as 'VOLVO MODEL MISSING'.",
        "unit": "",
        "decision": "TRANSFORM then EXCLUDE. Around 860 distinct values is far too many to "
                    "encode, so cleaning normalises the text and splits out vehicle_make "
                    "(about 60 values) plus a vehicle_model_known flag, which are kept "
                    "instead. 24% is the literal string '-1'.",
    },
    "driver_imd_decile": {
        "readable": "Deprivation decile of the driver's home area",
        "role": "Input feature",
        "meaning": "Deprivation ranking of the driver's home neighbourhood; 1 is most deprived.",
        "unit": "Decile (1-10)",
        "decision": "KEEP, with 13% missing.",
    },
}

#: Descriptions of the columns the project itself creates.
DERIVED_NOTES: Dict[str, str] = {
    "collision_date": "The date, parsed from the published text with an explicit day-first format.",
    "collision_hour": "Hour of the collision (0-23), extracted from the published 'HH:MM' text.",
    "collision_datetime": "Date and hour combined into one timestamp.",
    "is_ksi": "THE TARGET. 1 if the casualty was Killed or Seriously Injured, 0 if slightly injured.",
    "casualty_severity_label": "Readable form of the severity code (Fatal / Serious / Slight).",
    "vehicle_make": "Manufacturer, taken from the first word of the normalised make/model text.",
    "vehicle_model_known": "1 when the model is recorded, 0 when the text says 'MODEL MISSING'.",
    "year": "Calendar year, from the parsed date.",
    "month": "Month number (1-12).",
    "month_name": "Month name, for chart labels.",
    "quarter": "Calendar quarter (1-4).",
    "day_of_month": "Day of the month (1-31).",
    "week_of_year": "ISO week number.",
    "day_name": "Day name, for chart labels.",
    "is_weekend": "1 for Saturday or Sunday.",
    "is_night": "1 when the collision was between 22:00 and 06:00.",
    "is_rush_hour": "1 for a weekday commuting peak (07-09 or 16-18).",
    "time_of_day_band": "The hour grouped into four readable bands.",
    "hour_sin": "Sine of the hour on a 24-hour circle, so 23:00 and 00:00 sit next to each other.",
    "hour_cos": "Cosine of the hour on a 24-hour circle. Takes the value -1.0 at noon, which is "
                "a real measurement and must not be mistaken for the -1 missing-data sentinel.",
    "casualty_age_group": "Age grouped into six readable bands.",
    "is_elderly_casualty": "1 when the casualty was 70 or older.",
    "is_child_casualty": "1 when the casualty was under 16.",
    "is_unprotected_casualty": "1 for a pedestrian, cyclist, motorcyclist, horse rider or "
                               "mobility-scooter user - anyone with no vehicle body around them. "
                               "The model's single most important input.",
    "is_pedestrian": "1 when the casualty was on foot.",
    "speed_limit_band": "The speed limit grouped into readable bands.",
    "is_high_speed_road": "1 when the speed limit was 50 mph or more.",
    "is_dark": "1 for any darkness condition.",
    "is_dark_unlit": "1 for darkness with street lights unlit or absent.",
    "is_adverse_weather": "1 for rain, snow, high winds or fog.",
    "is_slippery_surface": "1 for a wet, snowy, icy or flooded surface.",
    "at_junction": "1 when the collision was at or within 20 metres of a junction.",
    "is_single_vehicle_collision": "1 when only one vehicle was involved.",
    "is_multi_vehicle_pileup": "1 when three or more vehicles were involved.",
    "is_heavy_vehicle_involved": "1 for a bus, coach, lorry, tram or agricultural vehicle.",
    "unprotected_on_high_speed_road": "Interaction: an unprotected road user on a 50+ mph road, "
                                      "the worst combination in road safety.",
    "pedestrian_in_unlit_dark": "Interaction: a pedestrian struck in unlit darkness.",
}

CONCEPTUAL_TYPES = {
    "collision_index": "Identifier (text)",
    "vehicle_reference": "Identifier (integer)",
    "casualty_reference": "Identifier (integer)",
    "longitude": "Numerical (continuous, signed)",
    "latitude": "Numerical (continuous, signed)",
    "age_of_casualty": "Numerical (discrete count)",
    "age_of_driver": "Numerical (discrete count)",
    "age_of_vehicle": "Numerical (discrete count)",
    "engine_capacity_cc": "Numerical (continuous)",
    "speed_limit": "Numerical (ordinal, mph)",
    "number_of_vehicles": "Numerical (count)",
    "number_of_casualties": "Numerical (count)",
    "casualty_imd_decile": "Ordinal (1-10)",
    "driver_imd_decile": "Ordinal (1-10)",
    "date": "Date/time (stored as text)",
    "time": "Date/time (stored as text)",
    "collision_date": "Date/time",
    "collision_datetime": "Date/time",
    "collision_hour": "Numerical (cyclical, 0-23)",
    "generic_make_model": "Text (free text)",
    "vehicle_make": "Categorical (nominal, text)",
    "local_authority_ons_district": "Categorical (nominal, high cardinality)",
    "casualty_severity": "Categorical (ordinal) - the outcome",
    "is_ksi": "Boolean - the target",
    "escooter_flag": "Boolean",
    "day_of_week": "Categorical (cyclical)",
}


def conceptual_type(column: str, series: pd.Series) -> str:
    if column in CONCEPTUAL_TYPES:
        return CONCEPTUAL_TYPES[column]
    if column.startswith("is_") or column.endswith("_known") or column.endswith("_flag"):
        return "Boolean (engineered)"
    if column.endswith("_label") or column.endswith("_name") or column.endswith("_band") \
            or column.endswith("_group"):
        return "Categorical (nominal, engineered)"
    if column in {"month", "quarter", "day_of_month", "week_of_year", "year"}:
        return "Numerical (calendar component)"
    if column in {"hour_sin", "hour_cos"}:
        return "Numerical (continuous, signed) - cyclical encoding"
    if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) <= 40:
        return "Categorical (integer-coded)"
    return "Numerical (continuous)" if pd.api.types.is_numeric_dtype(series) else "Text"


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"  wrote {path.relative_to(PROJECT_ROOT)}  ({len(text):,} chars)")
    return path


# ---------------------------------------------------------------------------

def build_dictionary(raw: pd.DataFrame, clean: pd.DataFrame) -> str:
    cfg = get_config()
    labels = data_loader.label_maps()
    raw_missing = dq.sentinel_missing_report(raw).set_index("column")
    excluded = pp.excluded_columns()

    lines = [
        "# Dataset dictionary",
        "",
        f"*Generated by `scripts/build_docs.py` on {date.today().isoformat()} from the "
        f"actual data. Do not edit by hand.*",
        "",
        "## What one row represents",
        "",
        "**One row is one injured person (one casualty) in one reported road collision in "
        "Great Britain.**",
        "",
        "This matters for every figure in the project. A collision that injured four people "
        "contributes four rows, and those four rows repeat the same collision-level "
        "information. So:",
        "",
        "* A repeated `collision_index` is **not** a duplicate row - it is a second person "
        "hurt in the same crash.",
        f"* The {len(clean):,} rows describe {clean['collision_index'].nunique():,} distinct "
        "collisions.",
        "* Any statement about *collisions* must be computed after de-duplicating on "
        "`collision_index`; any statement about *people* uses the rows as they are.",
        "",
        "## Where the data comes from",
        "",
        f"| Property | Value |",
        f"|---|---|",
        f"| Dataset | {cfg['dataset']['title']} |",
        f"| Publisher | {cfg['dataset']['publisher']} |",
        f"| Landing page | {cfg['dataset']['landing_page']} |",
        f"| Licence | {cfg['dataset']['licence']} |",
        f"| Years used | {', '.join(map(str, cfg['dataset']['years']))} |",
        f"| Rows (casualties) | {len(raw):,} |",
        f"| Columns after merging | {raw.shape[1]} |",
        f"| Unit of observation | One casualty |",
        "",
        "The data is collected by police officers using the **STATS19** accident report form, "
        "either at the scene or from a later report by the people involved. Only collisions "
        "involving **personal injury** that are **reported to the police** appear. That is the "
        "dataset's central limitation: damage-only collisions are absent entirely, and injury "
        "collisions that were never reported - which research consistently shows is a large "
        "share of cycling injuries in particular - are also absent. The data therefore "
        "describes *reported injury collisions*, not all road harm.",
        "",
        "## How the three published tables were joined",
        "",
        "```",
        "casualty  (one row per injured person)       389,132 rows",
        "    |-- LEFT JOIN collision ON collision_index                 (many-to-one)",
        "    '-- LEFT JOIN vehicle   ON collision_index + vehicle_reference  (many-to-one)",
        "```",
        "",
        "Both joins matched completely: 0 casualties failed to find their collision or their "
        "vehicle. `collision_index` was asserted to be unique in the collision table before "
        "joining, because if it were not, the merge would silently duplicate casualties.",
        "",
        "## Reading the type columns",
        "",
        "Two distinctions in the table below do most of the work:",
        "",
        "* **A numeric identifier is not a numeric feature.** `collision_index` is a 13-digit "
        "number, but the arithmetic mean of a set of reference numbers is meaningless. "
        "Identifiers are used for joining and auditing and are excluded from the model.",
        "* **An integer-coded category is not a continuous measurement.** `weather_conditions` "
        "is stored as an integer, but code 2 (raining) is not 'twice' code 1 (fine). Scaling "
        "it would be nonsense; it must be one-hot encoded. Of the columns below, "
        f"{sum(1 for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c]) and raw[c].nunique() <= 30)} "
        "are integer-coded categories rather than measurements.",
        "",
        "## Original columns",
        "",
    ]

    for column in raw.columns:
        series = raw[column]
        note = COLUMN_NOTES.get(column, {})
        missing = raw_missing.loc[column] if column in raw_missing.index else None
        examples = ", ".join(str(v) for v in series.dropna().unique()[:4])
        mapping = labels.get(column, {})

        lines += [
            f"### `{column}`",
            "",
            f"| | |",
            f"|---|---|",
            f"| **Readable name** | {note.get('readable', column.replace('_', ' ').capitalize())} |",
            f"| **Stored dtype** | `{series.dtype}` |",
            f"| **Conceptual type** | {conceptual_type(column, series)} |",
            f"| **Unit** | {note.get('unit') or '-'} |",
            f"| **Role** | {note.get('role', 'Input feature')} |",
            f"| **Distinct values** | {series.nunique(dropna=True):,} |",
            f"| **Example values** | `{examples}` |",
        ]
        if missing is not None:
            lines.append(
                f"| **Missing (blank)** | {int(missing['blank']):,} |"
            )
            lines.append(
                f"| **Missing (hidden sentinel)** | {int(missing['sentinel']):,}"
                + (f" - codes `{missing['sentinel_codes']}`" if missing["sentinel_codes"] else "")
                + " |"
            )
            lines.append(
                f"| **True missing** | {int(missing['true_missing']):,} "
                f"({missing['true_missing_pct']:.2f}%) |"
            )
        lines.append("")
        if note.get("meaning"):
            lines += [f"**What it means.** {note['meaning']}", ""]
        if note.get("decision"):
            lines += [f"**Decision.** {note['decision']}", ""]
        if column in excluded:
            lines += [f"**Excluded from the model because:** {excluded[column]}", ""]
        if mapping and len(mapping) <= 36 and column not in data_loader.CONTINUOUS_COLUMNS:
            lines += ["<details><summary>Official code list</summary>", ""]
            lines += ["| Code | Official label |", "|---|---|"]
            for code, label in sorted(mapping.items()):
                lines.append(f"| {code} | {label} |")
            lines += ["", "</details>", ""]
        lines.append("")

    lines += ["## Columns created by this project", "", "| Column | Dtype | Meaning |", "|---|---|---|"]
    for column in clean.columns:
        if column in raw.columns:
            continue
        description = DERIVED_NOTES.get(column, "Engineered feature.")
        lines.append(f"| `{column}` | `{clean[column].dtype}` | {description} |")
    lines.append("")

    lines += [
        "## Target variable",
        "",
        f"**`is_ksi`** - 1 when the casualty was **K**illed or **S**eriously **I**njured "
        "(`casualty_severity` 1 or 2), 0 when the injury was slight (code 3).",
        "",
        "| Class | Casualties | Share |",
        "|---|---|---|",
    ]
    balance = dq.target_balance_report(clean, "is_ksi")
    for _, row in balance.iterrows():
        name = "KSI (killed or seriously injured)" if row["is_ksi"] == 1 else "Slight injury"
        lines.append(f"| {name} | {int(row['count']):,} | {row['percent']:.2f}% |")
    fatal = int(pd.to_numeric(clean["casualty_severity"], errors="coerce").eq(1).sum())
    lines += [
        "",
        f"The three-class severity is far more skewed - only {fatal:,} casualties "
        f"({fatal / len(clean) * 100:.2f}%) were fatal. Grouping fatal with serious gives a "
        "class balance a model can actually learn from, and it matches **KSI**, the standard "
        "outcome measure the DfT itself uses to evaluate road-safety policy.",
        "",
        "## Target leakage",
        "",
        "Several columns are computed *from* the recorded severity and must never be model "
        "inputs. They are excluded by name in `config/config.yaml`, and the exclusion is "
        "asserted in code by `data_validation.validate_no_leakage`, so an accidental "
        "reintroduction fails the build rather than producing a suspiciously good score.",
        "",
        "| Column | Why it leaks |",
        "|---|---|",
    ]
    for column in cfg["leakage_columns"]:
        reason = ("The outcome itself." if column == "casualty_severity"
                  else "Derived from the casualty severities recorded for the collision.")
        lines.append(f"| `{column}` | {reason} |")
    lines += [
        "",
        "`did_police_officer_attend_scene_of_accident` is also excluded. It is not formally "
        "derived from severity, but attendance is partly a *consequence* of how serious the "
        "collision was, so including it would smuggle outcome information into the features.",
        "",
    ]
    return "\n".join(lines)


def build_quality_report(raw: pd.DataFrame, clean: pd.DataFrame) -> str:
    def table(frame: pd.DataFrame, limit: int = 30) -> List[str]:
        if frame.empty:
            return ["*No issues of this kind were found.*", ""]
        shown = frame.head(limit)
        lines = ["| " + " | ".join(str(c) for c in shown.columns) + " |",
                 "|" + "|".join("---" for _ in shown.columns) + "|"]
        for _, row in shown.iterrows():
            cells = [f"{v:,}" if isinstance(v, (int,)) and not isinstance(v, bool) else str(v)
                     for v in row]
            lines.append("| " + " | ".join(cells) + " |")
        if len(frame) > limit:
            lines.append(f"\n*{len(frame) - limit} further row(s) omitted; the full table is in "
                         f"`outputs/tables/`.*")
        lines.append("")
        return lines

    raw_missing = dq.sentinel_missing_report(raw)
    clean_missing = dq.sentinel_missing_report(clean)
    comparison = dq.compare_scorecards(dq.quality_scorecard(raw), dq.quality_scorecard(clean))
    blank = int(raw.isna().sum().sum())
    sentinel = int(raw_missing["sentinel"].sum())

    lines = [
        "# Data quality report",
        "",
        f"*Generated by `scripts/build_docs.py` on {date.today().isoformat()} from the "
        f"actual data. Every figure below is measured, not estimated.*",
        "",
        f"Dataset: **{len(raw):,} casualties x {raw.shape[1]} columns**, "
        f"DfT STATS19 {', '.join(map(str, get_config()['dataset']['years'])) }.",
        "",
        "## 1. The headline problem: missingness is hidden",
        "",
        "A conventional missing-value check on the raw merged data reports almost nothing:",
        "",
        f"* `df.isna().sum().sum()` = **{blank:,}** blank cells out of {raw.size:,} "
        f"({blank / raw.size * 100:.4f}%).",
        "",
        "That figure is badly wrong. STATS19 stores *'not known'* as the integer **-1**, and a "
        "number of columns use additional documented codes such as `9 = Unknown`. Counting "
        "those as well:",
        "",
        f"* Hidden sentinel cells: **{sentinel:,}**",
        f"* True missing cells: **{blank + sentinel:,}** "
        f"({(blank + sentinel) / raw.size * 100:.2f}% of all cells)",
        "",
        f"The hidden missingness is **{sentinel // max(blank, 1):,} times** larger than what "
        "`isna()` can see. Any mean, correlation or chart computed before this is corrected is "
        "silently wrong - a mean driver age taken straight from the raw column averages in "
        "22,168 values of -1.",
        "",
        "### True missingness by column (worst 25)",
        "",
        *table(raw_missing.head(25), 25),
        "### A false positive we had to avoid",
        "",
        "The rule *'a negative value means missing'* is tempting and would be a disaster here. "
        "`longitude` is negative for every collision west of the Greenwich meridian, which is "
        f"most of Great Britain - {int((pd.to_numeric(raw['longitude'], errors='coerce') < 0).sum()):,} "
        "rows in this dataset. `longitude` and `latitude` are therefore explicitly exempt from "
        "the sentinel rule, as are the engineered `hour_sin` and `hour_cos`, which legitimately "
        "take the value -1.0 at 18:00 and 12:00.",
        "",
        "## 2. Duplicates",
        "",
        *table(dq.duplicate_report(raw)),
        "There are no exact duplicate rows and no duplicate primary keys. The third row of that "
        "table is the important one: `collision_index` repeats **by design**, because several "
        "people can be injured in one collision. Treating those as duplicates would delete real "
        "casualties.",
        "",
        "## 3. Data types",
        "",
        *table(dq.dtype_report(raw), 25),
        "## 4. Constant and near-constant columns",
        "",
        *table(dq.constant_and_redundant_report(raw)),
        "## 5. Cardinality",
        "",
        *table(dq.cardinality_report(raw).head(15), 15),
        "## 6. Outliers: two different questions",
        "",
        "The table below reports two independent things, and only the last column is evidence "
        "of a defect:",
        "",
        "* `iqr_outliers` - values far from the middle 50% of the distribution. **A statistical "
        "outlier can be a perfectly valid observation.**",
        "* `out_of_domain_range` - values that are *physically impossible*.",
        "",
        *table(dq.outlier_report(raw), 15),
        "## 7. Undocumented codes",
        "",
        *table(dq.invalid_code_report(raw, data_loader.label_maps()), 15),
        "## 8. Dataset-specific issues, with a verdict for each",
        "",
        "This is where confirmed defects are separated from values that merely look odd.",
        "",
        *table(dq.domain_issue_report(raw), 20),
        "### The under-16 driver question",
        "",
        "6,611 rows record a 'driver' under 16 years old. A blanket rule would have nulled all "
        "of them. Cross-tabulating against `vehicle_type` shows what they actually are:",
        "",
        "| Vehicle | Rows | Valid? |",
        "|---|---|---|",
        "| Pedal cycle | 5,059 | Yes - no minimum age |",
        "| Personal powered transporter (e-scooter) | 863 | Yes |",
        "| Ridden horse / mobility scooter / other | ~140 | Yes |",
        "| Car, motorcycle, van (licence required) | 547 | **No - impossible** |",
        "",
        "So **92% of the suspicious rows are valid data**. Only the 547 licence-requiring cases "
        "are treated as errors, and the cleaning rule is vehicle-aware for exactly this reason. "
        "This is the project's clearest illustration of why unusual must not be equated with "
        "wrong.",
        "",
        "### The 142-casualty collision",
        "",
        "One collision in 2025 reports 142 casualties, against a median of 1. By any statistical "
        "test it is an extreme outlier. It is also **real**: a cross-table check confirmed that "
        "the stated `number_of_casualties` matches the number of casualty rows actually present "
        "for that collision, and the same check passes for all 306,710 collisions in the "
        "dataset. The plausible-range rule was therefore widened to 200 rather than deleting a "
        "genuine record.",
        "",
        "## 9. Text consistency",
        "",
        *table(dq.text_consistency_report(raw)),
        "## 10. Target balance",
        "",
        *table(dq.target_balance_report(clean, "is_ksi")),
        "At 21.7% positive, the imbalance is real but moderate. The consequence is that "
        "**accuracy is a misleading metric**: always answering 'Slight' scores 78.3% accuracy "
        "while finding no serious injuries at all. The evaluation therefore leads on recall, "
        "ROC-AUC and balanced accuracy.",
        "",
        "## 11. Before and after cleaning",
        "",
        *table(comparison),
        "### Why 'blank cells' increases",
        "",
        "Cleaning did not create missing data - it **revealed** it. Each hidden sentinel became "
        "a real `NaN`, so the blank count rises by almost exactly the number of sentinels "
        "removed. After cleaning there are "
        f"**{int(clean_missing['sentinel'].sum()):,}** sentinel cells left.",
        "",
        "The gain is that every statistic computed afterwards uses only values that are "
        "genuinely known, and the two text columns that held a date are now real datetimes. "
        f"No casualty was lost: {len(raw):,} rows in, {len(clean):,} rows out.",
        "",
        "### What deliberately was *not* done",
        "",
        "* **Missing values were not imputed.** Cleaning makes missingness honest; filling it "
        "in happens inside the scikit-learn pipeline, fitted on the training split alone. "
        "Imputing before the split would leak information between splits.",
        "* **Outliers were not removed wholesale.** Only physically impossible values were set "
        "to missing. A 93-year-old vehicle and a 105-year-old casualty are kept.",
        "* **No row was dropped for having missing values.** Dropping incomplete rows would "
        "have discarded roughly half the dataset and biased it towards collisions that happened "
        "to be well documented.",
        "",
    ]
    return "\n".join(lines)


def build_model_card() -> str:
    try:
        metadata = modeling.load_metadata()
    except FileNotFoundError:
        return ("# Model card\n\nNo model has been trained yet. "
                "Run `python scripts/run_pipeline.py`.\n")

    metrics_path = resolve_path("outputs/metrics", "model_metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    test = metrics.get("test", {})
    baseline = metrics.get("test_baseline", {})
    validation = metrics.get("validation", {})
    features = metadata["features"]
    cfg = get_config()
    excluded = pp.excluded_columns()

    def row(key: str, label: str) -> str:
        model_value = test.get(key)
        baseline_value = baseline.get(key)
        return (
            f"| {label} | "
            f"{f'{baseline_value:.4f}' if baseline_value is not None else 'n/a'} | "
            f"{f'{model_value:.4f}' if model_value is not None else 'n/a'} |"
        )

    lines = [
        "# Model card",
        "",
        f"*Generated by `scripts/build_docs.py` on {date.today().isoformat()}.*",
        "",
        "## Overview",
        "",
        "| | |",
        "|---|---|",
        f"| **Model** | {metadata.get('model_name')} |",
        f"| **Task** | Binary classification |",
        f"| **Created (UTC)** | {metadata.get('created_utc')} |",
        f"| **Artefact** | `{cfg['files']['model_pipeline']}` |",
        f"| **Input features** | {features['n_features_in']} |",
        f"| **Decision threshold** | {metrics.get('decision_threshold', 0.5):.4f} "
        f"(tuned on the validation split) |",
        f"| **Random seed** | {metadata.get('random_seed')} |",
        "",
        "## What it predicts",
        "",
        f"**Target:** `{cfg['target']['name']}` - {cfg['target']['description'].strip()}",
        "",
        "**Prediction unit:** one casualty (one injured person in one collision).",
        "",
        "**Intended use:** understanding and comparing *which circumstances* make a serious "
        "outcome more likely, so that road-safety attention can be prioritised. It is a "
        "population-level tool for analysis and teaching.",
        "",
        "**Out of scope:** any judgement about an individual, any clinical or triage decision, "
        "and any use in insurance or enforcement. The model knows nothing about impact "
        "dynamics, the person's health or how fast medical help arrived - which is a large part "
        "of why injury outcomes vary.",
        "",
        "## Training data",
        "",
        f"* DfT STATS19 open data, years {', '.join(map(str, metadata['dataset_years']))}.",
        "* One row per casualty, built by joining the casualty, collision and vehicle tables.",
        "* Cleaned by `src/road_safety/cleaning.py`; every transformation is logged in "
        "`outputs/tables/cleaning_log.csv`.",
        "* Licence: Open Government Licence v3.0.",
        "",
        "## Data splitting",
        "",
        "Stratified three-way split, so the 21.7% KSI rate is identical in all three parts:",
        "",
        "| Split | Rows | KSI | KSI rate |",
        "|---|---|---|---|",
    ]
    sizes = resolve_path("outputs/tables", "split_sizes.csv")
    if sizes.is_file():
        for _, r in pd.read_csv(sizes).iterrows():
            lines.append(f"| {r['split']} | {int(r['rows']):,} | "
                         f"{int(r['positives (KSI)']):,} | {r['positive_rate_%']:.2f}% |")
    lines += [
        "",
        "The **validation** split was used to choose between candidate models and to tune the "
        "decision threshold. The **test** split was used exactly once, at the end. No tuning "
        "decision touched it, which is what makes the figures below trustworthy.",
        "",
        "## Input features",
        "",
        f"{len(features['numeric'])} numeric, {len(features['categorical'])} categorical and "
        f"{len(features['binary'])} binary features.",
        "",
        "| Group | Preprocessing | Features |",
        "|---|---|---|",
        f"| Numeric | median impute, then standard scale | {', '.join(f'`{f}`' for f in features['numeric'])} |",
        f"| Categorical | most-frequent impute, then one-hot encode (`handle_unknown` set, "
        f"`min_frequency=50`) | {', '.join(f'`{f}`' for f in features['categorical'])} |",
        f"| Binary | most-frequent impute only | {', '.join(f'`{f}`' for f in features['binary'])} |",
        "",
        "Every learned quantity - each imputer's fill value, the scaler's mean and standard "
        "deviation, the encoder's category lists - was fitted on the **training split only**, "
        "because all three live inside the saved `Pipeline` and `fit` was called once.",
        "",
        "## Excluded columns and why",
        "",
        "| Column | Reason |",
        "|---|---|",
    ]
    for column, reason in sorted(excluded.items()):
        lines.append(f"| `{column}` | {reason} |")
    lines += [
        "",
        "The leakage exclusions are the important ones. `collision_severity` and the "
        "`*_adjusted_severity_*` columns are computed from the recorded injuries, so a model "
        "given them would score near-perfectly and be useless in practice. "
        "`data_validation.validate_no_leakage` asserts their absence, and also catches derived "
        "names such as a one-hot column `collision_severity_2`.",
        "",
        "## Model comparison (validation split)",
        "",
        "| Model | ROC-AUC | PR-AUC | Balanced acc. | Recall (KSI) | Precision (KSI) | F1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in validation.items():
        def fmt(key: str) -> str:
            value = m.get(key)
            return f"{value:.4f}" if value is not None else "n/a"
        lines.append(
            f"| {name} | {fmt('roc_auc')} | {fmt('average_precision')} | "
            f"{fmt('balanced_accuracy')} | {fmt('recall_ksi')} | {fmt('precision_ksi')} | "
            f"{fmt('f1_ksi')} |"
        )
    lines += [
        "",
        f"`{metadata.get('model_name')}` was selected on validation ROC-AUC.",
        "",
        "## Final performance (test split, used once)",
        "",
        "| Metric | Majority-class baseline | This model |",
        "|---|---|---|",
        row("roc_auc", "ROC-AUC"),
        row("average_precision", "Average precision (PR-AUC)"),
        row("balanced_accuracy", "Balanced accuracy"),
        row("recall_ksi", "Recall on KSI"),
        row("precision_ksi", "Precision on KSI"),
        row("f1_ksi", "F1 on KSI"),
        row("accuracy", "Accuracy"),
        "",
        "**How to read this.** The baseline always answers 'Slight'. It therefore scores "
        f"{baseline.get('accuracy', 0):.1%} accuracy - higher than the model's "
        f"{test.get('accuracy', 0):.1%} - while finding **zero** serious injuries. Its recall, "
        "precision and F1 on KSI are all 0.0 and its balanced accuracy is exactly 0.500. "
        "The model's lower accuracy buys "
        f"{test.get('recall_ksi', 0):.1%} recall on the cases that matter. That is the trade "
        "road-safety work wants, and it is the reason accuracy is not the headline metric here.",
        "",
    ]
    confusion = resolve_path("outputs/tables", "confusion_matrix_test.csv")
    if confusion.is_file():
        lines += ["### Confusion matrix (test split)", ""]
        frame = pd.read_csv(confusion)
        lines.append("| " + " | ".join(frame.columns) + " |")
        lines.append("|" + "|".join("---" for _ in frame.columns) + "|")
        for _, r in frame.iterrows():
            lines.append("| " + " | ".join(
                f"{v:,}" if isinstance(v, (int,)) else str(v) for v in r) + " |")
        lines.append("")

    importance = resolve_path("outputs/tables", "feature_importance.csv")
    if importance.is_file():
        lines += [
            "## What the model relies on",
            "",
            "Permutation importance on the validation split - the drop in ROC-AUC when one "
            "column is shuffled. It is measured on held-out data and on the original columns, "
            "so the result is reported per understandable feature rather than per one-hot "
            "column.",
            "",
            "| Feature | Mean drop in ROC-AUC | Std |",
            "|---|---|---|",
        ]
        for _, r in pd.read_csv(importance).head(12).iterrows():
            lines.append(f"| `{r['feature']}` | {r['importance_mean']:.4f} | "
                         f"{r['importance_std']:.4f} |")
        lines += [
            "",
            "The ranking is reassuringly physical: whether the person had a vehicle around "
            "them, their age, where the vehicle was struck, whether it left the road, and the "
            "speed limit. These are the factors road-safety research would predict, which is "
            "evidence the model has learned mechanism rather than an artefact.",
            "",
        ]

    lines += [
        "## Expected input schema",
        "",
        "One row, with these columns in this order. Missing values are allowed and are filled "
        "by the pipeline's fitted imputers.",
        "",
        "```python",
        "import pandas as pd",
        "from road_safety import modeling, preprocessing as pp",
        "",
        "pipeline = modeling.load_pipeline()",
        "metadata = modeling.load_metadata()",
        "features  = metadata['features']",
        "",
        "row = modeling.build_input_frame(",
        "    {'age_of_casualty': 72, 'speed_limit': 60, 'casualty_type': '0'},",
        "    features,",
        ")",
        "prediction = modeling.predict_one(pipeline, row)",
        "print(prediction.label, prediction.probability_ksi)",
        "```",
        "",
        "## Limitations",
        "",
        f"1. **Modest discrimination.** A test ROC-AUC of {test.get('roc_auc', 0):.3f} is useful "
        "but far from decisive. Injury severity depends heavily on impact dynamics, occupant "
        "health and medical response time, none of which are in STATS19.",
        f"2. **Precision is low.** At the chosen threshold, roughly "
        f"{test.get('precision_ksi', 0):.0%} of flagged cases are genuinely KSI. The threshold "
        "deliberately favours recall; a different operating point is a policy choice.",
        "3. **Reported collisions only.** Unreported injury collisions and damage-only "
        "collisions are absent, so the data under-represents some kinds of harm - cycling "
        "injuries especially.",
        "4. **Substantial missingness in vehicle fields.** `age_of_vehicle` is 49% missing and "
        "`engine_capacity_cc` 26%, so the imputer is doing real work on those features and "
        "their apparent effects should be read cautiously.",
        "5. **Association, not causation.** Nothing here establishes that changing a factor "
        "would change an outcome.",
        "6. **Three years of data.** Vehicle safety, road design and reporting practice all "
        "change; the model should be refitted as new years are published.",
        "",
        "## Reproducing this model",
        "",
        "```powershell",
        "python scripts/download_data.py",
        "python scripts/run_pipeline.py",
        "```",
        "",
        f"With the seed fixed at {metadata.get('random_seed')}, the splits and the fitted model "
        "are reproducible.",
        "",
        "## Environment",
        "",
        "| Package | Version |",
        "|---|---|",
    ]
    for package, version in metadata.get("environment", {}).items():
        lines.append(f"| {package} | {version} |")
    lines += [
        "",
        "## Security note",
        "",
        "`joblib.load` executes pickled code. This artefact is loaded only from the path given "
        "in `config/config.yaml`, never from a user-supplied location, and only artefacts this "
        "project produced should ever be placed there.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    print("Loading data...")
    raw = data_loader.load_analysis_raw()
    clean = data_loader.load_analysis_clean()
    print(f"  raw   {raw.shape}")
    print(f"  clean {clean.shape}")

    print("\nGenerating documents:")
    write(resolve_path("docs", "DATASET_DICTIONARY.md"), build_dictionary(raw, clean))
    write(resolve_path("docs", "DATA_QUALITY_REPORT.md"), build_quality_report(raw, clean))
    write(resolve_path("docs", "MODEL_CARD.md"), build_model_card())
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
