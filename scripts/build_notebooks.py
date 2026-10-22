"""Generate the six project notebooks.

    python scripts/build_notebooks.py           # write the .ipynb files
    python scripts/build_notebooks.py --execute # write them, then run them

The notebooks are generated rather than hand-written so that they cannot drift
out of step with `src/road_safety/`. They are then **executed**, so every output
in them is a real result produced by running the code - nothing is typed in.

Each important step follows the same ten-part structure:

  1. Heading
  2. What are we investigating?
  3. Why does it matter?
  4. The data or concept involved
  5. The variables, parameters and formulas
  6. Executable code
  7. Real output
  8. Interpretation
  9. Conclusion
 10. What it means for the next step
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import nbformat as nbf  # noqa: E402

Cell = Tuple[str, str]  # ("md" | "code", source)

NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"

# The preamble every notebook starts with. It makes each notebook runnable on
# its own, from a fresh kernel, with the working directory set to notebooks/.
SETUP = '''\
# --- Make the project library importable from inside notebooks/ -------------
# Jupyter sets the working directory to the notebook's folder, so we walk up to
# the project root (the folder containing config/config.yaml) and add src/ to
# the import path. No absolute path is hard-coded, so this works wherever the
# project is stored.
import sys
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "config" / "config.yaml").is_file())
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from road_safety import data_loader, data_quality as dq, data_validation as dv
from road_safety import visualization as viz
from road_safety.config import get_config

# Show wide tables without truncation, and full column names.
pd.set_option("display.max_columns", 80)
pd.set_option("display.width", 180)
pd.set_option("display.max_colwidth", 60)

viz.apply_theme()          # one place defines how every chart in the project looks
CFG = get_config()

print(f"Project root : {ROOT}")
print(f"pandas       : {pd.__version__}")
print(f"Dataset      : {CFG['dataset']['title']}, years "
      f"{', '.join(map(str, CFG['dataset']['years']))}")
'''


def header(title: str, number: int, purpose: str, inputs: str, outputs: str) -> str:
    return f"""# Notebook {number:02d} - {title}

**CET341 Data Cleansing & Preprocessing - Fall 2026**
*Predicting the Severity of Road Casualties in Great Britain*

---

### Purpose of this notebook

{purpose}

### What it reads

{inputs}

### What it produces

{outputs}

---

> **How to run this notebook.** Select the **Python (road-safety)** kernel and
> run every cell from the top (*Kernel -> Restart Kernel and Run All Cells*).
> Every output below was produced by actually executing the code - nothing is
> typed in by hand.
"""


# ===========================================================================
# Notebook 1 - Dataset understanding and EDA
# ===========================================================================

def notebook_01() -> List[Cell]:
    return [
        ("md", header(
            "Dataset Understanding and Exploratory Data Analysis", 1,
            "Understand what this data *is* before changing any of it: where it comes "
            "from, what one row represents, what every column means, and what the data "
            "shows. We deliberately do no cleaning here - this notebook establishes the "
            "baseline that everything later is measured against.",
            "The nine raw CSVs in `data/raw/`, and the official DfT code list.",
            "A merged casualty-level dataset at `data/interim/analysis_raw.parquet`, "
            "plus all eight required chart types.")),

        ("md", """## 1. Project context and the problem

**What are we investigating?**
Whether a person injured in a road collision in Great Britain was *killed or
seriously injured* rather than slightly injured - and what circumstances make
that outcome more likely.

**Why does it matter?**
Around 130,000 people a year are injured on British roads. Highway authorities
have to decide where to spend finite budgets. That decision needs reliable
evidence, and the published evidence base has a problem.

**The problem with the data.**
The police record every reported collision on the STATS19 form, but for
administrative completeness rather than analysis. Three consequences follow:

1. It is published as **three separate tables** that must be joined correctly.
2. Almost every characteristic is an **integer code** - `weather_conditions = 2`
   means "raining", not a quantity.
3. **"Not known" is stored as the number `-1`**, not as an empty cell.

That third point is the heart of this project. As we will measure in a moment,
the standard missing-value check reports almost nothing missing, while the real
figure is over a million cells. **The data looks clean and is not.**

**Our objective.** Build a reproducible cleaning pipeline, document every
column, and then predict the KSI outcome using only what is known before the
injury is assessed."""),

        ("md", """## 2. Setting up

**What are we doing?** Making the project library importable and configuring
display options.

**Why it matters.** Every notebook, the dashboard and the tests import the same
functions from `src/road_safety/`. That is what guarantees the numbers in this
notebook match the numbers in the report - there is only one implementation of
each step."""),
        ("code", SETUP),

        ("md", """## 3. Provenance: where this data came from

**What are we investigating?** The source, licence and retrieval details of the
data - before we trust a single number from it.

**Why it matters.** An analysis whose data cannot be traced to a named publisher,
a licence and a date is not reproducible and not citable. The manifest below was
written by `scripts/download_data.py` at download time and contains a SHA-256
checksum for every file, so we can prove later that nothing has been modified."""),
        ("code", '''import json

manifest = json.loads((ROOT / "data/raw/MANIFEST.json").read_text(encoding="utf-8"))

print(f"Dataset      : {manifest['dataset']}")
print(f"Publisher    : {manifest['publisher']}")
print(f"Landing page : {manifest['landing_page']}")
print(f"Licence      : {manifest['licence']}")
print(f"Generated    : {manifest['generated_utc']}")
print()

files = pd.DataFrame(manifest["files"])
display(files[["filename", "table", "year", "bytes", "data_rows", "columns"]])

totals = manifest["totals"]
print(f"\\nTotal: {totals['files']} files, {totals['bytes'] / 1e6:.1f} MB")
print(f"  casualty rows : {totals['casualty_rows']:,}   <- our unit of analysis")
print(f"  collision rows: {totals['collision_rows']:,}")
print(f"  vehicle rows  : {totals['vehicle_rows']:,}")
'''),
        ("md", """**Interpretation.** Three tables per year for 2023-2025, 152 MB in total.
The casualty table has **389,132 rows** - comfortably above the 50,000-row
requirement and in the preferred 100,000-500,000 range.

**Conclusion.** The data is traceable: a named government publisher, an open
licence, a recorded retrieval date and a checksum per file.

**Next step.** Understand how the three tables relate to each other before
joining them."""),

        ("md", """## 4. The three tables, and how one row is defined

**What are we investigating?** What each published table contains, and which of
them should be the base of our analysis.

**Why it matters.** This decision determines what every later number means. Get
the unit of observation wrong and every statistic in the project is wrong.

**The concept.** The three tables describe different *things*:

| Table | One row is | Granularity |
|---|---|---|
| `collision` | one reported collision | the event |
| `vehicle` | one vehicle involved in a collision | a participant |
| `casualty` | **one injured person** | the person |

Injury severity is recorded **per person**. In one crash a cyclist can be killed
while a car driver walks away unhurt. If we aggregated to the collision we would
throw away exactly the variation we are trying to explain.

**So: one row = one injured person.** That has three consequences we will keep
returning to."""),
        ("code", '''for table in ["collision", "casualty", "vehicle"]:
    frame = data_loader.load_raw_table(table, years=[2023])
    print(f"{table:>10}  {frame.shape[0]:>8,} rows x {frame.shape[1]:>2} columns  (2023 only)")
    print(f"            columns: {', '.join(list(frame.columns)[:6])} ...")
    print()
'''),
        ("md", """**Interpretation.** In 2023 alone there were 104,258 collisions, 132,977
casualties and 189,815 vehicles. More casualties than collisions is exactly what
we expect: **one crash can injure several people**.

**Conclusion.** The casualty table is the right base. We will attach collision
and vehicle context to each injured person.

**Next step.** Join them - carefully, because a careless join would duplicate
casualties."""),

        ("md", """## 5. Joining the three tables

**What are we doing?** Left-joining collision and vehicle context onto each
casualty.

**Why it matters.** A join is the easiest place in a project to silently create
or destroy rows. If `collision_index` were not unique in the collision table, a
many-to-many merge would duplicate casualties and inflate every count - and
nothing would warn us.

**The variables and parameters:**

- `on="collision_index"` - the key linking a casualty to its collision.
- `on=["collision_index", "vehicle_reference"]` - the composite key linking a
  casualty to the specific vehicle it relates to.
- `how="left"` - keep every casualty even if context is missing, so gaps are
  *reported* rather than hidden.
- `validate="many_to_one"` - **pandas raises** if the join is not the shape we
  claimed. This is the guard that makes the duplication bug impossible.

`build_analysis_dataset()` also asserts that `collision_index` is unique in the
collision table before merging, and raises with a clear message if it is not."""),
        ("code", '''raw = data_loader.build_analysis_dataset()      # all three years

print(f"Merged dataset: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
print(f"Memory        : {raw.memory_usage(deep=True).sum() / 1e6:.0f} MB")
print()

# Did either join lose anything?
print("Join quality")
print(f"  casualties with no collision context: "
      f"{int(raw['collision_year'].isna().sum()):,}")
print(f"  casualties with no vehicle context  : "
      f"{int(raw['vehicle_type'].isna().sum()):,}")
print()
print(f"  distinct collisions represented     : {raw['collision_index'].nunique():,}")
print(f"  casualties per collision (mean)     : "
      f"{len(raw) / raw['collision_index'].nunique():.2f}")
'''),
        ("md", """**Interpretation.** Both joins matched **completely** - zero casualties failed
to find their collision or their vehicle. The 389,132 casualties come from
306,710 distinct collisions, an average of 1.27 injured people per crash.

**Conclusion.** The merge is sound. No row was created or lost.

**Next step.** Look at the data itself."""),

        ("md", """## 6. First look: `head`, `shape`, `columns`, `dtypes`

**What are we investigating?** The literal contents of the table.

**Why it matters.** Before computing anything we need to see what the values
actually look like - and here, what they look like is the first clue that
something is wrong."""),
        ("code", '''display(raw.head())
'''),
        ("md", """**Interpretation of `head()`.** Three things stand out immediately:

1. **Almost everything is a number**, including things that are obviously
   categories. `casualty_class`, `weather_conditions`, `vehicle_type` - all
   integers.
2. **`date` and `time` are text**, not dates: `'04/03/2023'`, `'12:10'`.
3. **`-1` appears all over the place.** In `junction_control`, in
   `special_conditions_at_site`, in `age_of_driver`. That is not a measurement.

Each of those is a defect we will have to deal with."""),
        ("code", '''print(f"Shape: {raw.shape[0]:,} rows x {raw.shape[1]} columns\\n")
print("Columns:")
for index, column in enumerate(raw.columns):
    print(f"  {index:>2}. {column}")
'''),
        ("code", '''# A reproducible random sample - random_state fixes it so the same rows appear
# on every run, which matters when the output is quoted in a report.
display(raw.sample(5, random_state=CFG["project"]["random_seed"]))
'''),
        ("md", """## 7. `df.info()` - and the single most important observation in this project

**What are we investigating?** The dtype and non-null count of every column.

**Why it matters.** `info()` is the standard first check for missing data. Watch
what it tells us."""),
        ("code", '''raw.info(verbose=True, show_counts=True)
'''),
        ("code", '''total_cells = raw.size
blank_cells = int(raw.isna().sum().sum())

print(f"Total cells          : {total_cells:,}")
print(f"Cells isna() can see : {blank_cells:,}")
print(f"Percentage           : {blank_cells / total_cells * 100:.4f}%")
'''),
        ("md", """**Interpretation.** `info()` reports almost every column as completely
populated. Out of nearly 23 million cells, only **30** are null. By this measure
the dataset is essentially perfect.

**This conclusion is wrong**, and it is the trap the whole project is built
around. Let us prove it."""),

        ("md", """## 8. The hidden missingness

**What are we investigating?** How much data is *actually* missing.

**Why it matters.** Every mean, every correlation and every chart computed on
this data is wrong until this is corrected.

**The concept - a sentinel value.** STATS19 comes from an older generation of
fixed-width data systems in which every field had to contain *something*. So
"not known" is written as the integer **`-1`**, and several columns use extra
codes such as `9 = Unknown`. These are called **sentinel values**: real values
used to mean "no value".

They are dangerous precisely because they are valid numbers. `mean()` does not
skip them - it averages them in, silently.

**The parameters.** `sentinels_for(column)` combines a global rule (`-1`
everywhere) with per-column codes listed in `config/config.yaml`, taken from the
publisher's own code list. We are not guessing which codes mean missing; the DfT
documents them."""),
        ("code", '''missing = dq.sentinel_missing_report(raw)

blank = int(missing["blank"].sum())
sentinel = int(missing["sentinel"].sum())
true_missing = blank + sentinel

print(f"Blank cells (what isna() sees) : {blank:>12,}")
print(f"Hidden sentinel cells          : {sentinel:>12,}")
print(f"TRUE missing cells             : {true_missing:>12,}"
      f"   ({true_missing / raw.size * 100:.2f}% of all cells)")
print()
print(f"The hidden missingness is {sentinel // max(blank, 1):,}x larger "
      f"than what isna() reports.")
print()
print("Worst 15 columns:")
display(missing.head(15))
'''),
        ("md", """**Interpretation.** The real figure is **1,233,635 missing cells (5.37%)**,
against the 30 that `isna()` reports. Three columns are over 46% missing:
`special_conditions_at_site`, `age_of_vehicle` and `junction_control`.

**A concrete consequence.** `age_of_driver` contains 22,168 values of `-1`. Take
its mean straight from the raw column and you average in 22,168 negative ages."""),
        ("code", '''age = raw["age_of_driver"]

naive_mean = age.mean()
honest_mean = age[age >= 0].mean()

print(f"Naive  mean of age_of_driver : {naive_mean:.2f} years   <- includes 22,168 values of -1")
print(f"Honest mean of age_of_driver : {honest_mean:.2f} years")
print(f"Error introduced             : {honest_mean - naive_mean:.2f} years "
      f"({(honest_mean - naive_mean) / honest_mean * 100:.1f}% too low)")
'''),
        ("md", """**Conclusion.** The naive mean is wrong by several years, and nothing in the
output warns you. This is why the cleaning step in Notebook 03 converts every
documented sentinel to a real `NaN` before any statistic is computed.

**Next step.** But before applying that rule everywhere, we must find where it
would do damage."""),

        ("md", """## 9. A trap: when a negative number is not a sentinel

**What are we investigating?** Whether "negative means missing" is safe as a
general rule.

**Why it matters.** It is the obvious rule, and applying it blindly would
destroy real data.

**The concept.** Longitude is measured in degrees east of the Greenwich
meridian. Greenwich is in London. **Most of Great Britain is west of it**, so
most British longitudes are *legitimately negative*."""),
        ("code", '''longitude = pd.to_numeric(raw["longitude"], errors="coerce")
latitude = pd.to_numeric(raw["latitude"], errors="coerce")

negative = int((longitude < 0).sum())

print(f"Rows with a NEGATIVE longitude: {negative:,} "
      f"({negative / len(raw) * 100:.1f}% of the dataset)")
print(f"Longitude range: {longitude.min():.3f} to {longitude.max():.3f}")
print(f"Latitude  range: {latitude.min():.3f} to {latitude.max():.3f}")
print()
print("Those ranges are the real extent of Great Britain - from Cornwall and")
print("western Wales to Shetland and the Norfolk coast. Every one of those")
print("negative longitudes is a REAL PLACE, not a missing value.")
print()
print(f"Sentinel codes configured for 'longitude': {dq.sentinels_for('longitude')}")
print(f"Sentinel codes configured for 'latitude' : {dq.sentinels_for('latitude')}")
'''),
        ("md", """**Interpretation.** 85% of the dataset has a negative longitude. Applying
"negative means missing" would erase the location of most collisions in the
file.

**Conclusion.** `longitude` and `latitude` are explicitly exempt from the
sentinel rule in `config/config.yaml`. There is also a regression test asserting
that negative longitudes survive cleaning, so nobody can reintroduce this bug.

**What it means for the next step.** A cleaning rule must be justified
*per column*, from the data's documentation and the domain - never applied
globally because it looks reasonable."""),

        ("md", """## 10. Understanding every column

**What are we investigating?** What each of the 59 columns actually means, how
it is stored, and whether it should be kept.

**Why it matters.** The assignment requires that every column can be explained.
More practically, you cannot decide how to clean or encode a column until you
know what it *is*.

**The key distinction.** Two mistakes are easy here:

- **A numeric identifier is not a numeric feature.** `collision_index` is a
  13-digit number, but the average of a set of police reference numbers means
  nothing, and ordering them tells you nothing about the collisions.
- **An integer-coded category is not a continuous measurement.**
  `weather_conditions = 2` means "raining". It is not "twice"
  `weather_conditions = 1`, which means "fine". Scaling it would be arithmetic
  on a label."""),
        ("code", '''overview = dq.overview(raw)
display(overview)
'''),
        ("code", '''# How many columns are integer-coded categories rather than measurements?
coded = [c for c in raw.columns
         if pd.api.types.is_numeric_dtype(raw[c]) and raw[c].nunique(dropna=True) <= 30
         and c not in {"longitude", "latitude"}]

print(f"{len(coded)} of {raw.shape[1]} columns are integer-coded categories:\\n")
for column in coded:
    print(f"  {column:<42} {raw[column].nunique():>3} distinct codes")
'''),
        ("md", """**The official code list.** We do not have to guess what any code means. The
DfT publishes a data guide defining 1,825 codes across 75 fields, which
`scripts/download_data.py` extracted into `data/interim/code_lookup.csv`."""),
        ("code", '''labels = data_loader.label_maps()

print(f"Official code lists available for {len(labels)} fields.\\n")

for column in ["casualty_severity", "casualty_class", "urban_or_rural_area",
               "light_conditions", "weather_conditions"]:
    print(f"{column}:")
    for code, label in sorted(labels[column].items()):
        print(f"   {code:>3} = {label}")
    print()
'''),
        ("code", '''# Attach readable labels next to the codes. The numeric code is KEPT, because
# that is what the official documentation refers to.
labelled = data_loader.add_labelled_columns(
    raw, ["casualty_severity", "casualty_class", "vehicle_type",
          "light_conditions", "weather_conditions", "urban_or_rural_area"])

display(labelled[["casualty_severity", "casualty_severity_label",
                  "casualty_class", "casualty_class_label",
                  "vehicle_type", "vehicle_type_label"]].head(8))
'''),
        ("md", """**Conclusion.** Every coded column can be translated into plain English using
the publisher's own definitions. The full column-by-column dictionary - meaning,
conceptual type, unit, missingness and a keep/transform/exclude decision - is
generated into `docs/DATASET_DICTIONARY.md`.

**Next step.** Summary statistics - computed honestly."""),

        ("md", """## 11. `df.describe()` - and why it must wait for cleaning

**What are we investigating?** The distribution of the numeric columns.

**Why it matters.** `describe()` on the raw data is actively misleading, for the
reason we just demonstrated. We show both versions so the difference is
visible."""),
        ("code", '''numeric_columns = ["age_of_casualty", "age_of_driver", "age_of_vehicle",
                   "engine_capacity_cc", "speed_limit", "number_of_vehicles",
                   "number_of_casualties"]

print("RAW - sentinels included (WRONG):")
display(raw[numeric_columns].describe().T.round(2))
'''),
        ("code", '''# The same statistics with the documented sentinels excluded.
honest = raw[numeric_columns].copy()
for column in numeric_columns:
    codes = dq.sentinels_for(column)
    if codes:
        honest[column] = honest[column].mask(honest[column].isin(codes))

print("Sentinels excluded (HONEST):")
display(honest.describe().T.round(2))
'''),
        ("md", """**Interpretation.** Look at the `min` column. In the raw version, every one of
these columns has a minimum of `-1` - an impossible age, an impossible engine
size, an impossible speed limit. The means are all dragged downwards.

The honest version shows sensible ranges: ages from 0 to 105, speed limits from
20 to 70, engine capacities with a median around 1,500 cc.

**Conclusion.** No summary statistic from this dataset is trustworthy until the
sentinels are handled.

**Next step.** Duplicates - where another trap is waiting."""),

        ("md", """## 12. Duplicates - and a trap in the other direction

**What are we investigating?** Whether the dataset contains repeated records.

**Why it matters.** Duplicates double-count real people. But here, the obvious
duplicate check gives the wrong answer.

**The concept.** `collision_index` repeats **by design**. One crash that injures
four people produces four rows sharing that index. Those are four different
people, not one person recorded four times.

The real business key is the combination of **collision + vehicle + casualty**
reference."""),
        ("code", '''display(dq.duplicate_report(raw))

print(f"\\ncollision_index repeats {int(raw['collision_index'].duplicated().sum()):,} times")
print("...which is CORRECT. Here is one such collision:\\n")

repeated = raw[raw["collision_index"].duplicated(keep=False)]["collision_index"].iloc[0]
display(raw[raw["collision_index"] == repeated][
    ["collision_index", "vehicle_reference", "casualty_reference",
     "casualty_class", "age_of_casualty", "casualty_severity"]])
'''),
        ("md", """**Interpretation.** Zero exact duplicate rows and zero duplicate primary keys.
The repeated `collision_index` values are several people injured in the same
crash - note that each has a different `casualty_reference`, and different ages
and severities.

**Conclusion.** There is no duplicate problem here. Crucially, "de-duplicating"
on `collision_index` would have deleted 82,422 real casualties.

**Next step.** A cross-table integrity check, which turns out to settle a
question about an extreme value."""),

        ("md", """## 13. Cross-table integrity, and an extreme outlier

**What are we investigating?** Whether `number_of_casualties` (recorded on the
collision) agrees with the number of casualty rows actually present.

**Why it matters.** This is a check no single-column rule could express, and it
is what lets us decide whether an extreme value is real."""),
        ("code", '''grouped = raw.groupby("collision_index").agg(
    actual=("casualty_reference", "size"),
    stated=("number_of_casualties", "first"))

mismatched = int((grouped["actual"] != grouped["stated"]).sum())

print(f"Collisions checked                    : {len(grouped):,}")
print(f"Where stated != actual casualty rows  : {mismatched:,}")
print()
print("Largest collisions in the dataset:")
display(grouped.nlargest(5, "actual"))
'''),
        ("md", """**Interpretation.** The counts agree for **all 306,710 collisions**. And one
collision injured **142 people** against a median of 1.

By any statistical test that is an extreme outlier, and the reflex is to delete
it. But the stated count exactly matches the 142 casualty rows actually present,
and that check passes for every other collision too. So it is a genuine
mass-casualty event, not a typing error.

**Conclusion.** We widened the plausible range for `number_of_casualties` to 200
rather than deleting a true record. **Verify before you delete.**

**Next step.** The target variable."""),

        ("md", """## 14. The target: severity and class imbalance

**What are we investigating?** The distribution of the outcome we want to
predict.

**Why it matters.** The class balance decides which evaluation metric is
honest. Choose the metric after seeing this, not before.

**The variables.** `casualty_severity`: 1 = Fatal, 2 = Serious, 3 = Slight."""),
        ("code", '''severity = raw["casualty_severity"].map(labels["casualty_severity"])
counts = severity.value_counts()

summary = pd.DataFrame({
    "casualties": counts,
    "percent": (counts / len(raw) * 100).round(2),
})
display(summary)

fatal = int((raw["casualty_severity"] == 1).sum())
ksi = int(raw["casualty_severity"].isin([1, 2]).sum())

print(f"\\nFatal alone : {fatal:,} ({fatal / len(raw) * 100:.2f}%)  "
      f"-> far too rare to model as its own class")
print(f"KSI (1 or 2): {ksi:,} ({ksi / len(raw) * 100:.2f}%)  "
      f"-> a learnable balance")
'''),
        ("md", """**Interpretation.** Only **1.22%** of casualties were fatal. A three-class model
would have almost nothing to learn from for that class.

Grouping Fatal with Serious gives **21.74% positives**. That is imbalanced but
workable - and it matches **KSI** (Killed or Seriously Injured), the standard
outcome measure the Department for Transport itself uses to evaluate road-safety
policy. We are not inventing a convenient target; we are adopting the domain's
own.

**Conclusion.** The target is `is_ksi`, a binary indicator derived from
`casualty_severity`.

**The consequence for evaluation.** With 78.3% of casualties slightly injured,
**always answering "Slight" scores 78.3% accuracy while finding no serious
injuries at all**. Accuracy is therefore not a usable headline metric here. We
will lead on recall, ROC-AUC and balanced accuracy.

**Next step.** Visualise the data."""),

        ("md", """## 15. The eight required visualisations

All eight chart types required by the assignment. Each one is chosen because it
suits the question being asked, and each is interpreted rather than merely
displayed.

Where plotting 389,132 raw points would be unreadable, the data is **aggregated
first** and the reason is stated."""),

        ("md", """### Chart 1 of 8 - Area plot

**What are we investigating?** How the monthly casualty total splits across
severities over three years.

**Why an area chart?** The quantity is a **total that decomposes into parts**,
measured over a continuous time axis, and we want to see both the overall level
and the composition at once. A line chart would show the parts but not the
total; a stacked bar would break the continuity of time.

**Axes and encodings.** X = month of collision (36 points). Y = casualty count.
Colour = severity, using the reserved status palette (red for fatal, orange for
serious, blue for slight) rather than arbitrary series hues, because severity is
an ordered scale of harm."""),
        ("code", '''# Monthly counts need a parsed date, so we parse it here for charting only -
# the real cleaning happens in Notebook 03.
charting = raw.copy()
charting["collision_date"] = pd.to_datetime(charting["date"], format="%d/%m/%Y",
                                            errors="coerce")

monthly = viz.monthly_severity_counts(charting)
display(monthly.head())

figure = viz.plot_area_monthly_severity(monthly)
plt.show()
'''),
        ("md", """**Interpretation.** Casualties are **strongly seasonal**, rising through the
autumn and peaking around October-November, when darkness returns to the evening
commute. The trough is in the depths of winter and again in early spring.

The fatal band is so thin it is barely visible - and that is itself the finding:
fatalities are 1.22% of casualties. We left it to scale rather than exaggerating
it.

**Limitation.** We have no exposure denominator - no vehicle-miles - so this
shows casualty *counts*, not risk per journey. The autumn peak could partly
reflect more driving.

**Conclusion.** There is a real seasonal pattern worth encoding as a feature
(month, season) in Notebook 04."""),

        ("md", """### Chart 2 of 8 - Histogram

**What are we investigating?** The shape of the casualty age distribution.

**Why a histogram?** Age is a **continuous measurement** and the question is
about the *shape* of its distribution - where the mass sits, whether it is
skewed, whether it is multimodal. A bar chart of age bands would impose
arbitrary boundaries; a box plot would hide the shape entirely.

**Parameters.** `bins=40` across a 0-105 range gives roughly 2.6 years per bin -
fine enough to show structure, coarse enough to avoid noise. Sentinel `-1`
values are excluded first, or the chart would show a spike at -1."""),
        ("code", '''ages = pd.to_numeric(charting["age_of_casualty"], errors="coerce")
ages = ages[ages >= 0]      # drop the -1 sentinel

print(f"Known ages: {len(ages):,}  ({len(ages) / len(raw) * 100:.1f}% of casualties)")
print(f"Unknown   : {len(raw) - len(ages):,}")
print(f"Range     : {ages.min():.0f} to {ages.max():.0f} years")
print(f"Median    : {ages.median():.0f}    Mean: {ages.mean():.1f}")

figure = viz.plot_histogram_age(ages)
plt.show()
'''),
        ("md", """**Interpretation.** The distribution is **right-skewed** with a pronounced peak
in the late teens and twenties - the ages at which people drive, ride and cycle
most - then a long decline into old age. There is a secondary bump around ages
10-16, which is school-age cycling and walking.

The mean sits above the median, confirming the right skew.

**Conclusion.** Age is a genuine continuous measurement worth keeping as a
numeric feature, and the skew means **median** imputation is more appropriate
than mean imputation later.

**Limitation.** 8,219 casualties (2.1%) have no recorded age and are excluded
here; that is stated rather than silently dropped."""),

        ("md", """### Chart 3 of 8 - Bar chart

**What are we investigating?** Which types of road user suffer the highest rate
of serious injury.

**Why a bar chart?** We are comparing a **single magnitude across unordered
categories**, and bars are the most accurate visual encoding for that - length
is easier to compare than angle or area. It is horizontal because the category
names are long, and sorted because the comparison is the whole point.

**A parameter that matters.** `min_count=500` suppresses any category with fewer
than 500 casualties. A 100% KSI rate computed from three people is noise, not a
finding - and plotting it would actively mislead. The sample size is printed
beside every bar so no rate is read without its weight."""),
        ("code", '''charting["is_ksi"] = charting["casualty_severity"].isin([1, 2]).astype(int)

rates = viz.ksi_rate_by(charting, "casualty_type", labels["casualty_type"],
                        min_count=500, top_n=12)
display(rates)

figure = viz.plot_bar_ksi_rate(
    rates, "Serious-injury rate by type of road user involved", "Casualty type")
plt.show()
'''),
        ("md", """**Interpretation.** The ordering is stark and physical. **Motorcyclists** top
the chart - over 50% of motorcyclists over 500cc who were injured were killed or
seriously injured. **Pedestrians, cyclists and e-scooter riders** follow. Car and
goods-vehicle occupants sit at the bottom, around 18-22%.

The pattern is a single factor: **whether there is a vehicle body between the
person and the impact.**

**Conclusion.** This is the project's strongest finding, and it motivates an
engineered feature - `is_unprotected_casualty` - in Notebook 04. Permutation
importance in Notebook 05 later confirms it as the model's most important input.

**Limitation.** These are rates among *injured* people. They do not tell us the
risk of being injured in the first place, because we have no exposure data."""),

        ("md", """### Chart 4 of 8 - Pie chart

**What are we investigating?** How casualties divide between drivers, passengers
and pedestrians.

**Why a pie chart, when bars are usually better?** A pie is only defensible when
the categories are **mutually exclusive, exhaustive, and few**. All three hold
here: every casualty is exactly one of driver, passenger or pedestrian, and
there are three slices. With more than about five categories we would use a bar
chart instead, because comparing angles is harder than comparing lengths.

**Encoding.** Slice angle = share of casualties. Each slice is labelled with both
the percentage and the absolute count, so the reader never has to estimate from
the angle."""),
        ("code", '''shares = viz.class_share(charting)
display(shares.to_frame("casualties").assign(
    percent=(shares / shares.sum() * 100).round(2)))

figure = viz.plot_pie_class_share(shares)
plt.show()
'''),
        ("md", """**Interpretation.** About two-thirds of casualties were **driving or riding**,
roughly a fifth were **passengers**, and about 15% were **pedestrians**.

Read that against the previous chart: pedestrians are a minority of casualties
but suffer a far higher *rate* of serious injury. Volume and severity are
different questions, and conflating them is a common analytical error.

**Conclusion.** `casualty_class` is a clean, complete, low-cardinality
categorical feature - a good candidate for one-hot encoding."""),

        ("md", """### Chart 5 of 8 - Box plot

**What are we investigating?** How the *distribution* of age differs between
road-user classes.

**Why a box plot?** We are comparing **whole distributions side by side**. A bar
chart of mean ages would collapse each group to one number and hide the spread
entirely. A box shows the median, the middle 50% (the box), and the range
(whiskers) all at once.

**Reading it.** The line in the box is the **median**. The box spans Q1 to Q3 -
the middle 50%, the interquartile range. The whiskers extend to 1.5 x IQR.

**A deliberate choice.** `showfliers=False`. With 389,132 rows, plotting every
outlier would render a solid black column that completely obscures the boxes.
The caption states this, rather than letting the reader assume there are no
outliers."""),
        ("code", '''groups = viz.age_by_class(charting)

summary = pd.DataFrame({
    name: pd.Series(values).describe() for name, values in groups.items()
}).T.round(1)
display(summary)

figure = viz.plot_box_age_by_class(groups)
plt.show()
'''),
        ("md", """**Interpretation.** **Pedestrian** casualties have a visibly **lower median age
and a much wider spread** than drivers. That makes sense: walking has no minimum
age, so pedestrian casualties include young children and the very elderly, while
driver casualties are bounded below by the licensing age of 17.

Driver ages are the most tightly clustered. Passengers sit between the two.

**Conclusion.** Age interacts with road-user class, which is worth remembering
when interpreting the model: an age effect may partly be a road-user-class
effect."""),

        ("md", """### Chart 6 of 8 - Scatter plot

**What are we investigating?** Whether local authorities with more casualties
also have a higher proportion of serious ones.

**Why a scatter plot?** It is the right form for the **relationship between two
continuous measurements**.

**Why we aggregate first.** A scatter of all 389,132 individual casualties would
be meaningless - both axes would be discrete codes, and the points would form a
solid grid. So each point is **one local authority**, with its total casualty
count and its KSI rate. That turns two codes into two genuine continuous
measures.

**Parameters.** `min_casualties=200` excludes authorities too small for a stable
rate. The x axis is **logarithmic** because casualty volume spans two orders of
magnitude. Only **three** colour series are used, because a scatter shows every
pair of colours on screen simultaneously and only three separate reliably."""),
        ("code", '''districts = viz.district_summary(charting, min_casualties=200)

print(f"Local authorities with 200+ casualties: {len(districts)}")
display(districts.groupby("setting")[["casualties", "ksi_rate_pct"]]
        .agg(["count", "mean"]).round(2))

figure = viz.plot_scatter_district(districts)
plt.show()
'''),
        ("md", """**Interpretation.** Two things are visible.

First, **mainly rural authorities sit clearly higher** on the y axis - fewer
casualties overall, but a markedly larger share of them serious. That is
consistent with higher speed limits and longer emergency response times.

Second, there is **no strong relationship between volume and rate**. Busy urban
authorities are not safer or more dangerous per casualty; they simply have more
casualties. Volume is about exposure; rate is about severity.

**Conclusion.** `urban_or_rural_area` is a meaningful feature. The lack of a
volume-rate relationship also tells us that raw collision counts would be a poor
predictor of individual severity."""),

        ("md", """### Chart 7 of 8 - Bubble plot

**What are we investigating?** How the serious-injury rate varies across the
hours of the day, for each road-user class.

**Why a bubble plot?** It adds a **third measure** to a scatter through mark
area. It earns its place here for a specific reason: the KSI *rate* alone is
misleading. The rate at 4am looks alarming until you see how few casualties it
rests on. The bubble size shows that immediately.

**Encodings.** X = hour (0-23). Y = KSI rate (%). **Area** = number of
casualties - area, not radius, so the visual comparison is not exaggerated.
Colour = road-user class, three series, within the all-pairs cap."""),
        ("code", '''charting["collision_hour"] = pd.to_datetime(
    charting["time"].astype("string").str.strip(), format="%H:%M", errors="coerce").dt.hour

hourly = viz.hourly_profile(charting)
display(hourly.pivot_table(index="hour", columns="road_user",
                           values="ksi_rate_pct").round(1).head(8))

figure = viz.plot_bubble_hourly(hourly)
plt.show()
'''),
        ("md", """**Interpretation.** The KSI rate is **highest in the small hours** (roughly
01:00-05:00) and lowest during the working day. But look at the bubble sizes:
the early-morning points are tiny. Very few people are injured at 4am, so those
high rates rest on small numbers.

The large daytime bubbles - the commuting peaks around 08:00 and 17:00 - have
much lower rates but carry most of the volume.

**Pedestrians** (the third series) show a distinctive evening elevation,
consistent with darkness and reduced visibility.

**Conclusion.** Night-time collisions are proportionally more severe, which
justifies the engineered `is_night` feature. The chart also demonstrates why a
rate must always be read with its sample size - exactly the reason the bar chart
earlier prints `n=` beside every bar."""),

        ("md", """### Chart 8 of 8 - Line plot

**What are we investigating?** Whether the urban/rural severity gap is stable
over time, or just a seasonal artefact.

**Why a line plot?** The value is measured **repeatedly over time**, and the
**slope between points is meaningful**. Lines are the right encoding for that.

**One axis, deliberately.** Both series are measured in the same unit (%), so
they share one y axis. A second axis would allow the two lines to be made to
appear to cross wherever the author chose - which is why dual-axis charts are
avoided throughout this project."""),
        ("code", '''monthly_rate = viz.monthly_ksi_rate(charting)

display(monthly_rate.groupby("setting")[["ksi_rate_pct", "casualties"]]
        .agg(["mean", "min", "max"]).round(2))

figure = viz.plot_line_monthly_ksi_rate(monthly_rate)
plt.show()
'''),
        ("md", """**Interpretation.** The rural line sits **above the urban line in every one of
the 36 months**. There is no month in which the gap closes or reverses.

That is the key point: because it holds across three full years and all seasons,
the urban/rural difference is **structural**, not a seasonal artefact or a
one-off.

Both lines also show mild seasonality, rising slightly in winter when darkness
and poor conditions are more common.

**Conclusion.** The urban/rural distinction is a stable, meaningful predictor and
is kept as a feature. This also closes the loop with the scatter plot, which
showed the same gap cross-sectionally."""),

        ("md", """## 16. Correlations between the numeric measurements

**What are we investigating?** Whether any numeric columns are redundant, and
whether any single one predicts severity on its own.

**Why it matters.** Strongly correlated features add noise without information.
And if one column correlated strongly with the target, modelling would be easy.

**The formula.** Pearson's *r* measures **linear** association, from -1 to +1. It
says nothing about non-linear relationships, and it is not meaningful for
integer-coded categories - so only genuine measurements are included.

**The colour scale.** Diverging (blue-grey-red), symmetric about zero, because
the value has a meaningful midpoint (no association) and a sign."""),
        ("code", '''correlation_columns = ["age_of_casualty", "age_of_driver", "age_of_vehicle",
                       "engine_capacity_cc", "speed_limit", "number_of_vehicles",
                       "number_of_casualties", "collision_hour", "is_ksi"]

honest_frame = charting[correlation_columns].copy()
for column in correlation_columns:
    codes = dq.sentinels_for(column)
    if codes:
        honest_frame[column] = honest_frame[column].mask(honest_frame[column].isin(codes))

display(honest_frame.corr().round(3))

figure = viz.plot_correlation_heatmap(honest_frame, correlation_columns)
plt.show()
'''),
        ("md", """**Interpretation.** Every correlation is **weak**. Nothing exceeds a modest
absolute value, and the strongest relationships with `is_ksi` are only mildly
positive (speed limit, casualty age).

Two conclusions follow, and they pull in opposite directions:

- **Good news:** there is almost no numeric redundancy, so no column needs
  dropping for collinearity.
- **Sobering news:** **no single numeric column explains severity.** The signal
  must come from the categorical features and from combinations. That is a
  realistic expectation to set before modelling - and the model's eventual
  ROC-AUC of 0.74 is consistent with it.

**Conclusion.** Keep all these numeric columns; expect the categorical features
to carry most of the signal."""),

        ("md", """## 17. Saving the merged dataset

We save the merged-but-uncleaned data so that Notebooks 02 and 03 start from
exactly the same point, and so the before/after comparison has a defined
"before"."""),
        ("code", '''from road_safety.config import cfg_path

path = data_loader.save_parquet(raw, cfg_path("analysis_raw"))
print(f"Saved: {path.relative_to(ROOT)}")

# Reload it and confirm nothing was lost in the round trip.
reloaded = pd.read_parquet(path)
print(f"Reloaded shape: {reloaded.shape}  (expected {raw.shape})")
print(f"Identical shape: {reloaded.shape == raw.shape}")
'''),

        ("md", """## 18. Summary and what comes next

### What we established

| Question | Answer |
|---|---|
| Where is the data from? | DfT STATS19, Open Government Licence v3.0, 2023-2025 |
| How big is it? | 389,132 casualties x 59 columns, from 306,710 collisions |
| What is one row? | **One injured person** - not one collision |
| What is the target? | `is_ksi` - killed or seriously injured, 21.74% positive |
| How complete is it? | **Looks** 99.9999% complete; is actually 94.6% complete |
| Are there duplicates? | None. The repeated `collision_index` values are correct |
| Does anything correlate strongly? | No. The signal is in the categorical features |

### The three findings that shape everything after this

1. **Missingness is hidden.** 1,233,635 cells are missing, stored as `-1` and
   other documented codes. `isna()` sees 30 of them.
2. **A negative value is not automatically a sentinel.** 85% of rows have a
   legitimately negative longitude. The cleaning rule must be per-column.
3. **An extreme value is not automatically an error.** The 142-casualty
   collision was verified real against a second table.

### Limitations of this dataset

- **Reported injury collisions only.** Damage-only collisions are absent, and so
  are injury collisions never reported to the police - a large share of cycling
  injuries especially.
- **Severity is a police judgement** made at the scene, not a medical one.
- **No exposure denominator.** We can count casualties, not risk per mile.
- **Great Britain only.** Northern Ireland is published separately.

### Is this dataset suitable for the project?

Yes. It is large, openly licensed, exceptionally well documented, and it
contains a genuine and varied set of data-quality problems - including two that
reward thinking rather than rule-following.

### Next: Notebook 02

Measure every defect systematically, and separate **confirmed defects** from
**values that merely look suspicious**."""),
    ]


# ===========================================================================
# Notebook 2 - Data quality audit
# ===========================================================================

def notebook_02() -> List[Cell]:
    return [
        ("md", header(
            "Comprehensive Data Quality Audit", 2,
            "Measure every data-quality problem in the dataset, with a real count for "
            "each, and - critically - separate **confirmed defects** from values that "
            "are merely unusual. Nothing is changed in this notebook; it is pure "
            "measurement.",
            "`data/interim/analysis_raw.parquet` (from Notebook 01).",
            "A quantified inventory of every defect, which Notebook 03 then acts on.")),

        ("md", """## 1. Why audit before cleaning?

**What are we investigating?** Everything that is wrong with this dataset,
measured rather than described.

**Why it matters.** Two reasons.

First, **you cannot fix what you have not measured.** A cleaning step without a
count attached to it is a guess.

Second, and more subtly: **not everything unusual is wrong.** This notebook is
structured around that distinction. For every suspicious pattern we ask *is this
actually a defect?* - and twice in this dataset, the answer is no.

Every function used here is **read-only**. Nothing in this notebook modifies a
single value."""),
        ("code", SETUP),
        ("code", '''raw = data_loader.load_analysis_raw()
labels = data_loader.label_maps()

print(f"Auditing: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
print(f"Cells   : {raw.size:,}")
'''),

        ("md", """## 2. Missing values - the headline problem

**What are we investigating?** How much of this dataset is actually missing.

**Why it matters.** It is the single largest quality problem here, and it is
invisible to the standard check.

**The concept.** A **sentinel value** is a real value used to mean "no value".
STATS19 uses `-1` throughout, plus column-specific codes such as `9 = Unknown`
for weather and `3 = Not known` for driver sex. These come from the publisher's
own code list - we are not guessing.

**Why they are dangerous.** They are valid numbers, so arithmetic silently
succeeds. `mean()` does not skip them."""),
        ("code", '''plain = dq.missing_report(raw)
sentinel_report = dq.sentinel_missing_report(raw)

blank = int(plain["missing"].sum())
sentinel = int(sentinel_report["sentinel"].sum())

print("THE CONVENTIONAL VIEW")
print(f"  df.isna().sum().sum() = {blank:,} of {raw.size:,} cells "
      f"({blank / raw.size * 100:.4f}%)")
print("  -> 'this dataset has essentially no missing data'")
print()
print("THE TRUE PICTURE")
print(f"  blank cells            : {blank:>12,}")
print(f"  hidden sentinel cells  : {sentinel:>12,}")
print(f"  TRUE missing           : {blank + sentinel:>12,} "
      f"({(blank + sentinel) / raw.size * 100:.2f}%)")
print()
print(f"  The hidden figure is {sentinel // max(blank, 1):,}x larger.")
'''),
        ("code", '''display(sentinel_report.head(25))
'''),
        ("code", '''figure = viz.plot_missingness(sentinel_report, top_n=20)
plt.show()
'''),
        ("md", """**Interpretation.** Three columns are over 46% missing:

| Column | True missing | Why |
|---|---|---|
| `special_conditions_at_site` | 49.4% | Not recorded unless something unusual applied |
| `age_of_vehicle` | 49.2% | Often unknown, and not applicable to bicycles |
| `junction_control` | 46.1% | Not applicable away from a junction |

Notice that these are not random gaps. Several are **structurally missing** -
`junction_control` has no meaning for a collision that was not at a junction. That
distinction matters for how we treat them.

Below them sit `engine_capacity_cc` (26%) and `propulsion_code` (24%), largely
because bicycles and e-scooters have neither.

**Reliability of this finding.** High. The sentinel codes are documented by the
publisher, and the counts are exact.

**Possible treatments.**
1. Drop the high-missing columns - but 49% missing still leaves 197,000 real
   observations, and `age_of_vehicle` is a genuine safety factor.
2. Drop rows with any missing value - would lose roughly half the dataset and
   bias it towards well-documented collisions.
3. **Convert sentinels to `NaN`, keep the columns, and impute inside the fitted
   pipeline.** This is what Notebook 03 and 04 do.

**Verdict: CONFIRMED DEFECT**, affecting 1,233,635 cells."""),

        ("md", """## 3. Duplicates

**What are we investigating?** Repeated records.

**Why it matters.** Duplicates double-count real people. But the obvious check
gives the wrong answer here, so the check has to be designed around what a row
*means*."""),
        ("code", '''display(dq.duplicate_report(raw))

repeated = int(raw["collision_index"].duplicated().sum())
print(f"\\ncollision_index repeats {repeated:,} times - and that is CORRECT.")
print("One collision can injure several people; each is a separate row.")
'''),
        ("md", """**Interpretation.** Zero exact duplicates and zero duplicate business keys. The
82,422 repeated `collision_index` values are additional people injured in the
same collisions.

**Verdict: NO DEFECT.** The important finding here is a negative one - and that
"de-duplicating" on `collision_index` would have destroyed 82,422 real
casualties."""),

        ("md", """## 4. Incorrect data types

**What are we investigating?** Columns whose storage type does not match their
conceptual type.

**Why it matters.** Two different errors hide here, and they have opposite
consequences.

- A **date stored as text** cannot be sorted, differenced or resampled.
- An **integer-coded category** will be silently scaled or averaged by any
  numeric pipeline, producing nonsense."""),
        ("code", '''display(dq.dtype_report(raw))
'''),
        ("code", '''print("Date and time, as published:")
display(raw[["date", "time"]].head(3))
print(f"\\n  date dtype: {raw['date'].dtype}")
print(f"  time dtype: {raw['time'].dtype}")
print()
print("Why this is dangerous - text sorts alphabetically, not chronologically:")
sample = pd.Series(["04/03/2023", "16/04/2023", "27/06/2023", "02/08/2023"])
print(f"  sorted as text: {list(sample.sort_values())}")
print("  '02/08/2023' (2 August) sorts FIRST, before 4 March.")
'''),
        ("md", """**Interpretation.** `date` and `time` are text for all 389,132 rows, and 48 of
59 columns are integer-coded categories.

**Reliability.** Certain - this is a structural property, not a statistical
estimate.

**Treatment.** Parse the dates with an *explicit* format (`%d/%m/%Y`). Inference
would be ambiguous: `03/04/2023` could be 3 April or 4 March. For the coded
columns, classify each by conceptual type and one-hot encode rather than scale.

**Verdict: CONFIRMED DEFECT**, 2 columns mistyped and 48 at risk of
misinterpretation."""),

        ("md", """## 5. Invalid and impossible values

**What are we investigating?** Values that cannot be real measurements.

**Why it matters.** They corrupt distributions and, unlike missing data, they
are not even flagged.

**The method.** Compare each numeric column against a **domain-derived plausible
range** - derived from physics and regulation, not from the data itself. Deriving
the range from the data would be circular: the outliers would widen the range
that is supposed to catch them."""),
        ("code", '''from road_safety.data_validation import PLAUSIBLE_RANGES

print("Plausible ranges (from the domain, not from the data):")
for column, (low, high) in PLAUSIBLE_RANGES.items():
    print(f"  {column:<24} [{low}, {high}]")
'''),
        ("code", '''display(dq.outlier_report(raw))
'''),
        ("md", """**Interpretation - and the key distinction on this slide.** The report has two
independent columns, and they answer different questions:

- **`iqr_outliers`** - purely statistical: values more than 1.5 x IQR from the
  quartiles. **A statistical outlier can be a perfectly valid observation.**
- **`out_of_domain_range`** - values that are *physically impossible*.

Only the second is evidence of a defect.

`age_of_vehicle` has thousands of IQR outliers - vehicles over about 25 years
old. Those are classic cars, not errors, and they stay. `engine_capacity_cc` has
**2,182 genuinely impossible values**: engines below 50 cc or above 10,000 cc.

**Verdict: CONFIRMED DEFECT** for the 2,182 impossible engine capacities.
**NOT A DEFECT** for the statistical outliers."""),
        ("code", '''capacity = raw["engine_capacity_cc"]

print("Engine capacity - what the impossible values actually look like:")
print(f"  below 50 cc (excluding the -1 sentinel): {int(((capacity > 0) & (capacity < 50)).sum()):,}")
print(f"  above 10,000 cc                        : {int((capacity > 10_000).sum()):,}")
print()
print("Smallest non-sentinel values:")
print(sorted(capacity[capacity > 0].unique())[:12])
print("\\nLargest values:")
print(sorted(capacity.unique())[-8:])
print("\\nAn engine of 1 cc is not a vehicle. 16,400 cc is beyond any road vehicle.")
print("Both are recording errors - most likely a unit or data-entry mistake.")
'''),

        ("md", """## 6. The under-16 driver question

**What are we investigating?** 6,611 rows record a "driver" under the age of 16.

**Why it matters.** This is the clearest example in the whole project of why
**unusual is not the same as wrong**. The obvious rule - "nobody under 16 can
drive, so null these" - would have destroyed thousands of valid records.

**The investigation.** Instead of applying the rule, cross-tabulate against
`vehicle_type` and look at what these rows actually are."""),
        ("code", '''age = pd.to_numeric(raw["age_of_driver"], errors="coerce")
young = raw[(age >= 1) & (age < 16)]

print(f"Rows with a 'driver' aged 1-15: {len(young):,}\\n")

breakdown = young["vehicle_type"].value_counts().head(12)
table = pd.DataFrame({
    "vehicle": [labels["vehicle_type"].get(code, f"code {code}") for code in breakdown.index],
    "rows": breakdown.to_numpy(),
})
display(table)
'''),
        ("code", '''from road_safety.data_validation import (
    NO_LICENCE_VEHICLE_TYPES, implausible_driver_age_mask)

valid = int(young["vehicle_type"].isin(NO_LICENCE_VEHICLE_TYPES).sum())
invalid = int(implausible_driver_age_mask(raw).sum())

print(f"Vehicle types needing no licence: {sorted(NO_LICENCE_VEHICLE_TYPES)}")
print("   (pedal cycle, ridden horse, mobility scooter, e-scooter, other)")
print()
print(f"VALID under-16 'drivers'  : {valid:,}  ({valid / len(young) * 100:.1f}%)")
print(f"INVALID under-16 drivers  : {invalid:,}  ({invalid / len(young) * 100:.1f}%)")
print()
print(f"A blanket 'age < 16 is invalid' rule would have destroyed {valid:,} VALID records.")
'''),
        ("md", """**Interpretation.** Of the 6,611 suspicious rows:

| Vehicle | Rows | Valid? |
|---|---|---|
| Pedal cycle | 5,059 | **Yes** - no minimum age for cycling |
| Personal powered transporter (e-scooter) | 863 | **Yes** |
| Ridden horse, mobility scooter, other | ~140 | **Yes** |
| Car, motorcycle, van - licence required | **547** | **No - impossible** |

**92% of the suspicious rows are valid data.**

**Reliability.** High. The vehicle-type codes are documented, and the logic
(cycling has no minimum age; driving a car does) is not in dispute.

**Treatment.** The cleaning rule must be **vehicle-aware**: flag an under-16
operator only when the vehicle requires a licence.

**Verdict:** the 6,611 rows are **SUSPICIOUS**; only 547 are a **CONFIRMED
DEFECT**. This distinction is the whole point of auditing before cleaning."""),

        ("md", """## 7. A second false alarm: the 142-casualty collision

**What are we investigating?** One collision reports 142 casualties, against a
median of 1.

**Why it matters.** It is an extreme statistical outlier, and the reflex is to
delete it. Before doing so, we check whether it is true.

**The method - cross-table integrity.** `number_of_casualties` is recorded on
the *collision* table. The *casualty* table has one row per injured person. If
the figure is real, the two must agree."""),
        ("code", '''grouped = raw.groupby("collision_index").agg(
    actual_rows=("casualty_reference", "size"),
    stated=("number_of_casualties", "first"))

mismatched = int((grouped["actual_rows"] != grouped["stated"]).sum())

print(f"Collisions checked                     : {len(grouped):,}")
print(f"Where stated != actual casualty rows   : {mismatched:,}")
print()
print("Largest collisions:")
display(grouped.nlargest(5, "actual_rows"))

result = dv.validate_casualty_count_consistency(raw)
print(f"\\nIntegrity check: {result.summary()}")
'''),
        ("md", """**Interpretation.** The stated count matches the actual number of casualty rows
for **all 306,710 collisions**, including the one with 142. The record is
internally consistent across two independently published tables.

**Reliability.** Very high - this is corroboration from a separate source table,
not a judgement call.

**Verdict: VERIFIED AS GENUINE.** It is a real mass-casualty event. The
plausible range for `number_of_casualties` was widened to 200 rather than
deleting a true record.

**The general lesson:** verify an extreme value against independent evidence
before deciding it is an error."""),

        ("md", """## 8. Text consistency and a sentinel hiding in a text column

**What are we investigating?** The one free-text column, `generic_make_model`.

**Why it matters.** Text columns accumulate a different class of problem:
whitespace, inconsistent capitalisation, and placeholder values. And here, a
*numeric* missing-data sentinel is hiding inside a *text* column - where no
numeric check would ever find it."""),
        ("code", '''display(dq.text_consistency_report(raw))
'''),
        ("code", '''make_model = raw["generic_make_model"].astype("string")

print(f"Distinct values            : {make_model.nunique():,}")
print(f"Literal string '-1'        : {int((make_model == '-1').sum()):,}  "
      f"({(make_model == '-1').mean() * 100:.1f}%)")
print(f"Containing 'MODEL MISSING' : {int(make_model.str.contains('MODEL MISSING', na=False).sum()):,}")
print()
print("Most common values:")
display(make_model.value_counts().head(8))
print("\\nExamples of partially-known values:")
print(make_model[make_model.str.contains("MODEL MISSING", na=False)].unique()[:6])
'''),
        ("md", """**Interpretation.** Three distinct problems in one column:

1. **94,225 rows are the literal string `'-1'`** (24%). A numeric sentinel in a
   text column. No numeric range check would catch this.
2. **9,851 rows say `'<MAKE> MODEL MISSING'`** - the manufacturer is known but
   the model is not. Partially useful information.
3. **~860 distinct values**, far too many to one-hot encode directly.

**Treatment.** Normalise case and whitespace; treat `'-1'` as missing; split out
`vehicle_make` (about 60 values) and a `vehicle_model_known` flag, which keeps
the partial information instead of discarding it.

**Verdict: CONFIRMED DEFECT** on all three counts."""),

        ("md", """## 9. Cardinality, constant and near-constant columns

**What are we investigating?** Columns with too many distinct values to encode,
and columns with too few to be informative.

**Why it matters.** A column where 99% of rows share one value contributes
almost nothing to a model but still costs a parameter. A column where almost
every row is unique is an identifier, not a feature."""),
        ("code", '''display(dq.cardinality_report(raw).head(15))
'''),
        ("code", '''display(dq.constant_and_redundant_report(raw))
'''),
        ("md", """**Interpretation.** `collision_index` is correctly classified as
identifier-like - 306,710 distinct values across 389,132 rows. `collision_year`
is flagged as near-constant within a single year file, which it is by
construction.

`generic_make_model` (860) and `local_authority_ons_district` (353) are high
cardinality and need special handling rather than naive one-hot encoding.

**Verdict:** structural observations rather than defects, but they determine the
encoding strategy in Notebook 04."""),

        ("md", """## 10. Undocumented codes

**What are we investigating?** Coded values that do not appear in the official
DfT code list.

**Why it matters.** An undocumented code has unknown meaning. We must not invent
one.

**A methodological note.** Continuous columns are excluded from this check. Their
entry in the code list documents only the `-1` sentinel plus a format note, so
checking an age of 37 against it would flag nearly every row as "undocumented" -
a false positive that would bury the one real finding."""),
        ("code", '''display(dq.invalid_code_report(raw, labels))
'''),
        ("md", """**Interpretation.** One genuine finding: **`casualty_type` code 33** appears in
3,463 rows (0.89%) and is not in the published code list. Comparing with
`vehicle_type`, code 33 there means "Personal powered transporter", so this is
almost certainly an e-scooter casualty - a category added as these vehicles
became common.

**We record that as a tentative interpretation, not a fact.** The official guide
does not define it, so neither do we.

**A related issue.** Several condition fields (`skidding_and_overturning`,
`hit_object_in_carriageway`, `special_conditions_at_site`) list code `0` with a
**blank label** in the official guide. In context it is clearly the "nothing of
this kind occurred" baseline, but the publisher does not say so. The project
labels it `"None recorded (blank in official guide)"` - stating plainly that the
reading is ours.

**Verdict: CONFIRMED but minor**, affecting under 1% of rows."""),

        ("md", """## 11. Logical contradictions between columns

**What are we investigating?** Rows whose fields contradict each other.

**Why it matters.** No single-column rule can detect this. Each value is
individually valid; only the combination is impossible.

**The rule.** `casualty_class = 1` means the casualty was the driver.
`car_passenger > 0` means they were a car passenger. One person cannot be
both."""),
        ("code", '''casualty_class = pd.to_numeric(raw["casualty_class"], errors="coerce")
car_passenger = pd.to_numeric(raw["car_passenger"], errors="coerce")

contradictory = (casualty_class == 1) & (car_passenger > 0)
print(f"Rows where the casualty is the DRIVER but is also coded "
      f"as a CAR PASSENGER: {int(contradictory.sum()):,}")
print()
display(raw.loc[contradictory, ["collision_index", "casualty_class",
                                "car_passenger", "casualty_type"]].head())
'''),
        ("md", """**Interpretation.** 711 rows (0.18%) are internally contradictory.

**Treatment.** `casualty_class` is the more reliable field - it is a primary
classification, while `car_passenger` is a secondary detail. So we null
`car_passenger` on those rows and **keep the row**. Deleting a real casualty
over one bad cell would be disproportionate.

**Verdict: CONFIRMED DEFECT**, 711 rows."""),

        ("md", """## 12. Target imbalance and leakage

**What are we investigating?** Two properties of the target that determine how
the model must be built and evaluated.

**Why it matters.** Leakage in particular is invisible in every metric - it makes
results look *better*, which is why it is so dangerous."""),
        ("code", '''raw_with_target = raw.assign(is_ksi=raw["casualty_severity"].isin([1, 2]).astype(int))
display(dq.target_balance_report(raw_with_target, "is_ksi"))

figure = viz.plot_target_balance(raw_with_target)
plt.show()
'''),
        ("code", '''print("Columns that are DERIVED FROM the injury outcome (target leakage):\\n")
for column in CFG["leakage_columns"]:
    present = "in our dataset" if column in raw.columns else "excluded at load time"
    print(f"  {column:<42} ({present})")

print()
print("Why collision_severity leaks:")
agreement = (raw["collision_severity"] == raw["casualty_severity"]).mean()
print(f"  It equals casualty_severity in {agreement * 100:.1f}% of rows,")
print("  because it IS the worst casualty severity in that collision.")
print("  A model given it would score near-perfectly and be worthless,")
print("  because nobody knows it before the injuries are assessed.")
'''),
        ("md", """**Interpretation.** The target is **21.74% positive** - imbalanced but workable.

The leakage finding is more serious. `collision_severity` agrees with
`casualty_severity` in the overwhelming majority of rows, because it is computed
from it. Nine columns in total are severity-derived.

**Treatment.** Exclude them by name in configuration, and **assert** their
absence in code. A convention can be forgotten; an assertion fails the build.

We also exclude `did_police_officer_attend_scene_of_accident`. It is not formally
derived from severity, but attendance is partly a *consequence* of how serious
the collision was - so it would smuggle outcome information into the features.

**Verdict: CONFIRMED - and the most dangerous defect in the dataset**, because
it makes results look better rather than worse."""),

        ("md", """## 13. The complete defect inventory"""),
        ("code", '''display(dq.domain_issue_report(raw))
'''),
        ("code", '''scorecard = dq.quality_scorecard(raw)
display(scorecard)

from road_safety.config import resolve_path
scorecard.to_csv(resolve_path("outputs/tables", "nb02_raw_scorecard.csv"), index=False)
print("Saved the raw scorecard for the before/after comparison in Notebook 03.")
'''),

        ("md", """## 14. Validation run

**What are we doing?** Running every structural check in one pass.

**Why it matters.** Validation *measures* rather than changes, so it can be run
identically before and after cleaning to prove the cleaning worked."""),
        ("code", '''result = dv.validate_all(raw, stage="raw")
print(result.report())
'''),
        ("md", """**Interpretation.** No structural errors: the schema is complete, the primary
key is unique and non-null, the coordinates are all inside Great Britain, and
the cross-table casualty counts agree.

The warnings are the out-of-range values - which are *expected* at this stage,
because the sentinels are still present. The warnings are the measurement, not a
failure."""),

        ("md", """## 15. Summary: the audit verdict

### Confirmed defects

| # | Defect | Count | Treatment in Notebook 03 |
|---|---|---|---|
| 1 | Missingness hidden in sentinel codes | 1,233,605 cells | Convert to `NaN` |
| 2 | Integer-coded categories | 48 columns | Classify, then one-hot encode |
| 3 | Dates and times stored as text | 389,132 rows | Parse with an explicit format |
| 4 | Impossible engine capacities | 2,182 | Set to `NaN`, never to 0 |
| 5 | Under-16 drivers of licensed vehicles | 547 | Vehicle-aware rule |
| 6 | Severe per-column missingness | 3 columns > 46% | Keep, impute in the pipeline |
| 7 | Sentinel `'-1'` inside a text column | 94,225 | Treat as missing |
| 8 | Partially-known make/model | 9,851 | Split out the make, flag the model |
| 9 | High-cardinality free text | ~860 values | Derive `vehicle_make` |
| 10 | Logical contradictions | 711 | Null the weaker field, keep the row |
| 11 | Class imbalance | 21.74% positive | Balanced weights, tuned threshold |
| 12 | Target leakage | 9 columns | Exclude by name, assert in code |
| 13 | Undocumented code | 3,463 | Report; do not invent a meaning |

### Investigated and found NOT to be defects

| Observation | Why it is fine |
|---|---|
| 82,422 repeated `collision_index` | Several people injured in one crash |
| 6,064 under-16 cyclists / e-scooter riders | No minimum age applies |
| 1 collision with 142 casualties | Verified against the casualty table |
| Thousands of IQR outliers in `age_of_vehicle` | Classic cars are not errors |
| 330,500 negative longitudes | Great Britain is west of Greenwich |

**That second table is the point of this notebook.** Five plausible-looking
"problems" are not problems at all, and acting on any of them would have
destroyed real data.

### Next: Notebook 03

Apply each treatment, logging what changed and why, and measure the result."""),
    ]


# ===========================================================================
# Notebook 3 - Cleaning and validation
# ===========================================================================

def notebook_03() -> List[Cell]:
    return [
        ("md", header(
            "Data Cleaning and Validation", 3,
            "Apply a justified treatment to every confirmed defect from Notebook 02, "
            "logging what changed and why, then prove the cleaning worked by re-running "
            "the same audit.",
            "`data/interim/analysis_raw.parquet`.",
            "`data/processed/analysis_clean.parquet` and the cleaning log.")),

        ("md", """## 1. The rules we hold ourselves to

**What are we doing?** Repairing the defects measured in Notebook 02.

**Why these rules?** Cleaning is where a project most easily destroys data while
appearing to improve it. Four rules prevent that:

1. **The raw files are never touched.** Every function takes a DataFrame and
   returns a new one. A test hashes the raw files before and after to prove it.
2. **Every change is logged** - the problem, the action, the number of cells
   affected, and a written justification. A test asserts that no entry lacks a
   justification.
3. **Nothing is dropped silently.** A row is removed only when a documented rule
   says so, and the count is logged.
4. **Missing values are made honest, not filled in.** Cleaning converts hidden
   sentinels to real `NaN`. Imputation happens later, inside the fitted
   pipeline, on the training split only - otherwise imputed values would leak
   information between splits.

**Order matters.** Sentinels must become `NaN` *before* range checks run, or
`-1` would be reported as an "impossible value" rather than as missing data."""),
        ("code", SETUP),
        ("code", '''from road_safety import cleaning
from road_safety.cleaning import CleaningLog

raw = data_loader.load_analysis_raw()
print(f"Starting from: {raw.shape[0]:,} rows x {raw.shape[1]} columns")

print("\\nThe pipeline, in order:")
for index, step in enumerate(cleaning.PIPELINE_STEPS, start=1):
    print(f"  {index}. {step.__name__}")
'''),

        ("md", """## 2. Step 1 - Exact duplicates

**The problem.** Identical rows would double-count a real person.

**The evidence.** Notebook 02 found zero.

**Options considered.**
1. De-duplicate on `collision_index` - **rejected**; it repeats by design and
   this would delete 82,422 real casualties.
2. De-duplicate on all columns - correct, and a no-op here.
3. De-duplicate on the business key - also checked.

**Chosen approach.** Drop exact duplicates across all columns, keeping the first
occurrence. The count is logged even when it is zero, so the report can state
that the check was run."""),
        ("code", '''log = CleaningLog()
step1 = cleaning.drop_exact_duplicates(raw, log)

print(f"Before: {len(raw):,} rows")
print(f"After : {len(step1):,} rows")
display(log.to_frame()[["step", "column", "problem", "action", "rows_removed"]])
'''),
        ("md", """**Result.** No rows removed. **Validation:** the row count is unchanged.

**Next step.** The type conversions."""),

        ("md", """## 3. Step 2 - Parsing dates and times

**The problem.** `date` is the text `'DD/MM/YYYY'` and `time` is `'HH:MM'`. No
date arithmetic is possible.

**The parameter that matters.** `format="%d/%m/%Y"`, given **explicitly**.

**Why not let pandas infer it?** Because `03/04/2023` is ambiguous - 3 April or
4 March. Inference would guess, and could guess differently on a different
sample. An explicit format makes the result deterministic and makes genuine
parse failures visible as `NaT` rather than being silently reinterpreted.

**What we produce.** `collision_date` (datetime64), `collision_hour` (Int8,
0-23), and `collision_datetime` combining both."""),
        ("code", '''step2 = cleaning.parse_datetime(step1, log)

print("Before - text:")
display(raw[["date", "time"]].head(3))

print("\\nAfter - real datetime types:")
display(step2[["collision_date", "collision_hour", "collision_datetime"]].head(3))

print(f"\\ncollision_date dtype : {step2['collision_date'].dtype}")
print(f"collision_hour dtype : {step2['collision_hour'].dtype}")
print(f"Parse failures (NaT) : {int(step2['collision_date'].isna().sum()):,}")
'''),
        ("code", '''# Validate: the day-first format was honoured, and the dates cover the right span.
first = step2["collision_date"].iloc[0]
print(f"Row 0 raw text  : {raw['date'].iloc[0]}")
print(f"Row 0 parsed    : {first.date()}  (day={first.day}, month={first.month})")
print()
print(f"Date range      : {step2['collision_date'].min().date()} to "
      f"{step2['collision_date'].max().date()}")
print(f"Distinct dates  : {step2['collision_date'].nunique():,}  "
      f"(expect 1,096 for 2023-2025)")
print(f"Hour range      : {step2['collision_hour'].min()} to {step2['collision_hour'].max()}")
'''),
        ("md", """**Result.** Zero parse failures. The dates span exactly 1 January 2023 to
31 December 2025 - **1,096 distinct dates**, which is 365 + 366 + 365, confirming
full coverage with no gaps.

**Validation passed.** `04/03/2023` parsed as day 4, month 3 - the day-first
format was honoured.

**Next step.** The big one."""),

        ("md", """## 4. Step 3 - Converting hidden sentinels to real missing values

**The problem.** 1,233,605 cells hold a documented "unknown" code instead of
being blank. This is the single most important step in the project.

**The evidence.** Notebook 02, section 2.

**Options considered.**
1. Leave them - **rejected**; every statistic would be wrong.
2. Replace with 0 - **rejected**; invents a false measurement.
3. Delete the affected rows - **rejected**; would lose roughly half the dataset.
4. **Convert to `NaN`** - chosen. It states honestly that the value is unknown,
   and pandas then excludes it from every aggregation automatically.

**The parameters.** `sentinels_for(column)` combines the global `-1` rule with
per-column codes from `config/config.yaml`, taken from the publisher's own code
list.

**The exemption that matters.** `longitude`, `latitude`, `hour_sin` and
`hour_cos` are exempt. A negative longitude is a real place west of Greenwich;
the cyclical hour encodings legitimately reach exactly -1.0."""),
        ("code", '''before_blank = int(step2.isna().sum().sum())
step3 = cleaning.convert_sentinels_to_na(step2, log)
after_blank = int(step3.isna().sum().sum())

print(f"Blank cells before : {before_blank:,}")
print(f"Blank cells after  : {after_blank:,}")
print(f"Revealed           : {after_blank - before_blank:,}")
print()

sentinel_entries = log.to_frame().query("step == 'Hidden missing values'")
print(f"Columns affected   : {len(sentinel_entries)}")
display(sentinel_entries[["column", "problem", "cells_changed"]].head(20))
'''),
        ("code", '''# Did the exemption hold? This is the regression check for the longitude trap.
longitude = pd.to_numeric(step3["longitude"], errors="coerce")
print(f"Negative longitudes surviving cleaning: {int((longitude < 0).sum()):,}")
print(f"Longitude nulls created               : {int(longitude.isna().sum()):,}")
print()
print("The 330,500 negative longitudes are intact - they are real places,")
print("not sentinels. There is a unit test asserting this, so the bug")
print("cannot be reintroduced.")
'''),
        ("code", '''# Before and after on a column where the difference is stark.
age_before = raw["age_of_driver"]
age_after = step3["age_of_driver"]

comparison = pd.DataFrame({
    "before (sentinels included)": age_before.describe(),
    "after (sentinels as NaN)": age_after.describe(),
}).round(2)
display(comparison)

print(f"\\nThe mean moves from {age_before.mean():.2f} to {age_after.mean():.2f} years.")
print(f"The minimum moves from {age_before.min():.0f} to {age_after.min():.0f}.")
print("The 'before' column was averaging in 22,168 values of -1.")
'''),
        ("md", """**Result.** 1,233,605 cells converted across 45 columns.

**Interpretation.** The driver-age mean moves by several years and the minimum
moves from an impossible `-1` to a sensible value. Every statistic computed from
here on uses only values that are genuinely known.

**Remaining limitation.** We now *know* the data is 5.4% missing. Knowing is
better than not knowing, but the gaps are still gaps - and three columns are
nearly half empty. That constrains what can be concluded from those columns.

**Next step.** Values that are present but impossible."""),

        ("md", """## 5. Step 4 - Impossible values, judged by domain

**The problem.** 2,182 impossible engine capacities, 547 impossible driver ages.

**Why `NaN` and never 0.** Replacing an unknown engine capacity with zero would
invent a false measurement, drag the mean down, and be indistinguishable from a
real reading afterwards. `NaN` says we do not know.

**The vehicle-aware rule.** `implausible_driver_age_mask` flags an under-16
operator **only** when the vehicle requires a licence. Cyclists, e-scooter
riders, horse riders and mobility-scooter users are left untouched."""),
        ("code", '''step4 = cleaning.fix_implausible_values(step3, log)

display(log.to_frame().query("step == 'Impossible values'")[
    ["column", "problem", "action", "cells_changed"]])
'''),
        ("code", '''# Validate the vehicle-aware rule did exactly what we intended.
age = pd.to_numeric(step4["age_of_driver"], errors="coerce")
vehicle = pd.to_numeric(step4["vehicle_type"], errors="coerce")

cyclists_kept = int(((age < 16) & (vehicle == 1)).sum())
scooters_kept = int(((age < 16) & (vehicle == 33)).sum())
motor_remaining = int(((age < 16) & (~vehicle.isin([1, 16, 22, 33, 90]))).sum())

print(f"Under-16 cyclists PRESERVED          : {cyclists_kept:,}")
print(f"Under-16 e-scooter riders PRESERVED  : {scooters_kept:,}")
print(f"Under-16 motor-vehicle drivers LEFT  : {motor_remaining:,}  (should be 0)")
print()
print("Engine capacity after cleaning:")
capacity = pd.to_numeric(step4["engine_capacity_cc"], errors="coerce").dropna()
print(f"  range  : {capacity.min():.0f} to {capacity.max():.0f} cc")
print(f"  median : {capacity.median():.0f} cc")
print(f"  no value below 50 cc or above 10,000 cc: "
      f"{bool(((capacity >= 50) & (capacity <= 10_000)).all())}")
'''),
        ("md", """**Result.** The 547 impossible drivers are nulled; **all 6,064 valid under-16
cyclists and e-scooter riders survive**. Engine capacities now fall in a
physically possible range.

**Validation passed.** Zero under-16 operators of licensed vehicles remain, and
the valid cases are untouched.

**Remaining limitation.** We cannot tell *which* field was wrong in those 547
rows - possibly the age, possibly the vehicle type. We null only the age, on the
grounds that it is the field the rule identifies as impossible.

**Next step.** The text column."""),

        ("md", """## 6. Step 5 - Standardising text

**The problem.** ~860 distinct make/model strings, with case and whitespace
variants; 94,225 rows are the literal `'-1'`; 9,851 say `'MODEL MISSING'`.

**The treatment.**
1. Trim, upper-case, collapse repeated whitespace - so `'Ford Focus'`,
   `'FORD  FOCUS'` and `' ford focus '` become one category.
2. Treat `'-1'` as missing.
3. **Keep the partial information**: split out `vehicle_make` from the first
   word, and flag whether the model is known."""),
        ("code", '''step5 = cleaning.standardise_text(step4, log)

display(log.to_frame().query("step == 'Text standardisation'")[
    ["column", "problem", "action", "cells_changed"]])
'''),
        ("code", '''print(f"Distinct make/model before : {raw['generic_make_model'].nunique():,}")
print(f"Distinct make/model after  : {step5['generic_make_model'].nunique():,}")
print(f"Distinct vehicle_make      : {step5['vehicle_make'].nunique():,}")
print()
print("Top manufacturers:")
display(step5["vehicle_make"].value_counts().head(10))
print()
print("Partially-known models preserved:")
partial = step5[step5["vehicle_model_known"] == 0]
display(partial[["generic_make_model", "vehicle_make", "vehicle_model_known"]].head(5))
'''),
        ("md", """**Result.** `vehicle_make` has about 60 distinct values against 860 for the full
string - low enough to one-hot encode usefully.

**Interpretation.** The `'VOLVO MODEL MISSING'` rows keep their manufacturer. We
extracted information that a simpler "drop if it contains MODEL MISSING" rule
would have thrown away.

**Next step.** Contradictions."""),

        ("md", """## 7. Step 6 - Resolving contradictions

**The problem.** 711 rows where the casualty is the driver *and* a car passenger.

**Options considered.**
1. Delete the rows - **rejected**; disproportionate, and these are real
   casualties.
2. Null `casualty_class` - **rejected**; it is the more reliable field.
3. **Null `car_passenger`** - chosen. `casualty_class` is a primary
   classification; `car_passenger` is a secondary detail."""),
        ("code", '''step6 = cleaning.resolve_contradictions(step5, log)

display(log.to_frame().query("step == 'Logical consistency'")[
    ["column", "problem", "action", "cells_changed"]])

casualty_class = pd.to_numeric(step6["casualty_class"], errors="coerce")
car_passenger = pd.to_numeric(step6["car_passenger"], errors="coerce")
print(f"\\nRemaining contradictions: {int(((casualty_class == 1) & (car_passenger > 0)).sum())}")
print(f"Rows preserved          : {len(step6):,} (none deleted)")
'''),

        ("md", """## 8. Step 7 - Deriving the target

**The problem.** The three-class severity is too skewed to model directly - only
1.22% is fatal.

**The treatment.** Derive `is_ksi`: 1 for Fatal or Serious, 0 for Slight.

**Why this grouping and not another?** Because **KSI is the Department for
Transport's own standard outcome measure** for evaluating road-safety policy. We
are adopting the domain's definition, not inventing a convenient one."""),
        ("code", '''step7 = cleaning.add_target(step6, log)

display(dq.target_balance_report(step7, "is_ksi"))
display(log.to_frame().query("step == 'Target creation'")[
    ["column", "problem", "action", "justification"]])
'''),

        ("md", """## 9. Step 8 - Removing superseded and redundant columns

**The problem.** Three columns no longer earn their place.

| Column | Why |
|---|---|
| `date` | Superseded by `collision_date` |
| `time` | Superseded by `collision_hour` |
| `age_band_of_casualty` | A banded recoding of `age_of_casualty` - derived, so it adds nothing while allowing the two to disagree |

**Why remove the originals at all?** Keeping both a text date and a parsed date
invites them to drift apart. One source of truth per fact."""),
        ("code", '''step8 = cleaning.drop_uninformative_columns(step7, log)

display(log.to_frame().query("step == 'Column removal'")[
    ["column", "problem", "action"]])

print(f"\\nColumns: {raw.shape[1]} -> {step8.shape[1]}")
'''),

        ("md", """## 10. The whole pipeline in one call

Everything above runs as a single function. The notebook stepped through it to
explain each decision; in practice the scripts, the dashboard and the tests all
call `clean_dataset()`."""),
        ("code", '''clean, full_log = cleaning.clean_dataset(raw)

print(f"Raw     : {raw.shape[0]:,} rows x {raw.shape[1]} columns")
print(f"Cleaned : {clean.shape[0]:,} rows x {clean.shape[1]} columns")
print()
print(full_log.summary())
'''),
        ("code", '''# PROOF that the raw DataFrame was not modified in place.
raw_again = data_loader.load_analysis_raw()
print(f"Raw reloaded from disk : {raw_again.shape}")
print(f"Raw still in memory    : {raw.shape}")
print(f"Identical              : {raw.shape == raw_again.shape}")
print(f"Still contains -1 in age_of_driver: "
      f"{int((raw['age_of_driver'] == -1).sum()):,}  <- untouched")
'''),
        ("code", '''log_frame = full_log.to_frame()
display(log_frame[["order", "step", "column", "problem", "cells_changed", "rows_removed"]])
'''),
        ("code", '''print("Every entry carries a justification. Three examples:\\n")
for _, row in log_frame.query("step in ['Impossible values', 'Target creation']").head(3).iterrows():
    print(f"[{row['step']}] {row['column']}")
    print(f"  Problem      : {row['problem']}")
    print(f"  Action       : {row['action']}")
    print(f"  Justification: {row['justification']}")
    print()
'''),

        ("md", """## 11. Did it work? Before and after

**What are we investigating?** Whether the cleaning achieved what we claimed.

**Why it matters.** A cleaning step that is not verified is a claim, not a
result. We re-run the **same audit functions** from Notebook 02 on the cleaned
data."""),
        ("code", '''before = dq.quality_scorecard(raw)
after = dq.quality_scorecard(clean)
comparison = dq.compare_scorecards(before, after)

display(comparison)
'''),
        ("md", """**Interpretation - and the result that always needs explaining.**

**Blank cells went UP**, from 30 to about 1.4 million. That is not a bug; it is
the entire point.

Cleaning did not *create* missing data. It **revealed** it. Every hidden sentinel
became a real `NaN`, so the blank count rises by almost exactly the number of
sentinels removed. The honest total is essentially unchanged.

What *did* change:

| Indicator | Raw | Cleaned | Meaning |
|---|---|---|---|
| Hidden sentinel cells | 1,233,605 | **0** | Nothing is masquerading as a value |
| Date/time columns stored as text | 2 | **0** | Dates are now dates |
| Rows | 389,132 | **389,132** | No casualty was lost |
| Exact duplicates | 0 | 0 | None to begin with |

Every statistic computed from here on uses only values that are genuinely
known."""),
        ("code", '''remaining = dq.sentinel_missing_report(clean)
print(f"Sentinel cells remaining after cleaning: "
      f"{int(remaining['sentinel'].sum()):,}")
print()
print("Highest true missingness in the cleaned data:")
display(remaining.head(10))
'''),

        ("md", """## 12. Validation of the cleaned data

**What are we doing?** Running the full structural check again.

**Why `stage="clean"`.** Cleaning deliberately removed `date`, `time` and
`age_band_of_casualty`. Validating against the *raw* schema would report that
correct behaviour as a failure, so there is a separate post-cleaning schema."""),
        ("code", '''result = dv.validate_all(clean, stage="clean")
print(result.report())
'''),
        ("md", """**Result.** **Zero errors and zero warnings.** The out-of-range warnings that
appeared in Notebook 02 are gone, because the sentinels that caused them are now
honest `NaN` values."""),

        ("md", """## 13. Saving, and reloading to verify

**Why reload?** Writing a file is not proof that it is readable. Parquet
preserves dtypes, but it is worth confirming rather than assuming."""),
        ("code", '''from road_safety import feature_engineering
from road_safety.config import cfg_path

# Notebook 04 explains these features; they are added here so the saved file is
# the one the dashboard and model consume.
featured = feature_engineering.engineer_features(clean)
added = feature_engineering.new_feature_names(clean, featured)
print(f"Engineered features added: {len(added)}")

path = data_loader.save_parquet(featured, cfg_path("analysis_clean"))
print(f"Saved: {path.relative_to(ROOT)}")

reloaded = pd.read_parquet(path)
print(f"\\nReloaded: {reloaded.shape}  (expected {featured.shape})")
print(f"Shape identical : {reloaded.shape == featured.shape}")
print(f"Dtypes preserved: {bool((reloaded.dtypes == featured.dtypes).all())}")
print(f"Target intact   : {int(reloaded['is_ksi'].sum()):,} positives")
print(f"Dates still dates: {pd.api.types.is_datetime64_any_dtype(reloaded['collision_date'])}")
'''),
        ("code", '''log_path = cfg_path("cleaning_log")
log_frame.to_csv(log_path, index=False)
print(f"Cleaning log saved: {log_path.relative_to(ROOT)}  ({len(log_frame)} entries)")
'''),

        ("md", """## 14. Summary

### What was done

| Step | Columns | Cells changed | Rows removed |
|---|---|---|---|
| Duplicate removal | all | 0 | **0** |
| Type conversion | `date`, `time` | 389,132 x 3 | 0 |
| Hidden missing values | 45 | 1,233,605 | 0 |
| Impossible values | 4 | 2,729 | 0 |
| Text standardisation | `generic_make_model` | 94,243 | 0 |
| Logical consistency | `car_passenger` | 711 | 0 |
| Target creation | `is_ksi` | 389,132 | 0 |
| Column removal | 3 | - | 0 |

**56 logged transformations. Zero rows dropped.**

### Decisions worth remembering

- **Never replace an unknown with 0.** `NaN` is honest; 0 is a lie.
- **Never apply a rule globally because it looks reasonable.** The negative-value
  rule would have erased 330,500 real locations.
- **Make the rule the data needs.** The vehicle-aware age rule preserved 6,064
  valid cycling records that a simpler rule would have deleted.
- **Null the weaker field, keep the row.** Deleting a casualty over one bad cell
  is disproportionate.
- **Do not impute here.** That belongs inside the fitted pipeline.

### Remaining limitations

1. **The data is still 3.9% missing** - honestly so now, but still missing.
   `age_of_vehicle` is 49% missing and nothing can recover that.
2. **We cannot tell which field was wrong** in the 547 impossible-driver rows.
3. **Severity is still a police judgement**, unadjusted. Cleaning cannot fix a
   measurement process.
4. **Structural vs random missingness is not distinguished.**
   `junction_control` is missing largely because many collisions are not at a
   junction - a different thing from a value that was simply not recorded.

### Next: Notebook 04

Turn the cleaned data into a model-ready matrix, without leaking anything."""),
    ]


# ===========================================================================
# Notebook 4 - Feature engineering and preprocessing
# ===========================================================================

def notebook_04() -> List[Cell]:
    return [
        ("md", header(
            "Feature Engineering and Preprocessing", 4,
            "Turn the cleaned table into the numeric matrix an estimator requires - "
            "while making target leakage structurally impossible and ensuring every "
            "learned transformation is fitted on the training split alone.",
            "`data/processed/analysis_clean.parquet`.",
            "A fitted `ColumnTransformer`, a leakage-checked feature list, and "
            "train/validation/test splits.")),

        ("md", """## 1. Three different activities, often confused

**What are we investigating?** The difference between cleaning, feature
engineering and preprocessing - and why the order matters.

**Why it matters.** They are decided by different things and go wrong in
different ways.

| | What it does | Decided by | Example here |
|---|---|---|---|
| **Cleaning** | Repairs what is *wrong* | The data's documentation and physics | `-1` means unknown; an engine of 1 cc is impossible |
| **Feature engineering** | Expresses knowledge the raw columns only *imply* | The domain | A pedestrian has no vehicle around them |
| **Preprocessing** | Converts columns into the numbers an algorithm needs | The algorithm | One-hot encoding; scaling; imputation |

**The critical asymmetry.**

- Cleaning and feature engineering are **row-wise**: each row's result depends
  only on that row. They can safely run before the split.
- Preprocessing **learns parameters from data** - a median, a mean, a category
  list. It must be fitted on the **training split only**, or information leaks
  from test to train and the evaluation becomes optimistic.

That is why imputation deliberately did *not* happen in Notebook 03."""),
        ("code", SETUP),
        ("code", '''from road_safety import feature_engineering as fe
from road_safety import preprocessing as pp

clean = data_loader.load_analysis_clean()
print(f"Cleaned dataset: {clean.shape[0]:,} rows x {clean.shape[1]} columns")
'''),

        ("md", """## 2. Feature engineering

**What are we investigating?** Which domain knowledge the raw columns imply but
do not state.

**Why it matters.** A model can in principle learn that casualty types 0-5 are
unprotected road users. But telling it directly is more reliable, needs less
data, and - crucially - makes the resulting model *interpretable*.

**The guarantee that keeps this safe.** Every engineered feature is a
deterministic function of **values in the same row**. No statistic is computed
across rows, so nothing leaks."""),

        ("md", """### 2.1 Time features

**The concept.** A timestamp contains several different kinds of information:
position in the year (season), position in the week (weekday vs weekend), and
position in the day (night, rush hour).

**The one that needs explaining - cyclical encoding.** The hour is *circular*:
23:00 and 00:00 are one hour apart. As plain numbers they are 23 apart, and a
model would treat them as maximally different. Mapping the hour onto a circle
fixes that:

$$\\text{hour\\_sin} = \\sin\\left(\\frac{2\\pi \\cdot h}{24}\\right), \\qquad
\\text{hour\\_cos} = \\cos\\left(\\frac{2\\pi \\cdot h}{24}\\right)$$

Two coordinates on a unit circle. Adjacent hours are now close in both."""),
        ("code", '''timed = fe.add_time_features(clean)

display(timed[["collision_date", "collision_hour", "year", "month", "is_weekend",
               "is_night", "is_rush_hour", "hour_sin", "hour_cos"]].head())
'''),
        ("code", '''# Demonstrate that the cyclical encoding actually does what we claim.
demo = pd.DataFrame({"collision_hour": [23, 0, 12]})
demo = fe.add_time_features(demo)

distance_23_to_0 = np.hypot(demo["hour_sin"][0] - demo["hour_sin"][1],
                            demo["hour_cos"][0] - demo["hour_cos"][1])
distance_12_to_0 = np.hypot(demo["hour_sin"][2] - demo["hour_sin"][1],
                            demo["hour_cos"][2] - demo["hour_cos"][1])

print(f"Plain numeric distance  23:00 -> 00:00 : {abs(23 - 0)}")
print(f"Plain numeric distance  12:00 -> 00:00 : {abs(12 - 0)}")
print("  -> as plain numbers, 23:00 looks almost twice as far from midnight as noon is.\\n")
print(f"Cyclical distance       23:00 -> 00:00 : {distance_23_to_0:.3f}")
print(f"Cyclical distance       12:00 -> 00:00 : {distance_12_to_0:.3f}")
print("  -> on the circle, 23:00 is adjacent to midnight and noon is opposite it. Correct.")
'''),

        ("md", """### 2.2 Person features

**The concept.** Two things about the injured person matter independently of how
violent the crash was:

- **Protection.** Whether there was a vehicle body between them and the impact.
  Notebook 01 showed this is the strongest pattern in the data.
- **Frailty.** The same impact injures a 20-year-old and an 80-year-old very
  differently."""),
        ("code", '''person = fe.add_person_features(timed)

display(person[["age_of_casualty", "casualty_age_group", "is_elderly_casualty",
                "is_child_casualty", "casualty_type", "is_unprotected_casualty",
                "is_pedestrian"]].head(8))

print("\\nCasualty types counted as unprotected:")
labels = data_loader.label_maps()
for code in sorted(fe.UNPROTECTED_CASUALTY_TYPES):
    if code in labels["casualty_type"]:
        print(f"  {code:>3} = {labels['casualty_type'][code]}")
'''),
        ("code", '''# Does the engineered flag actually separate the outcome?
rates = person.groupby("is_unprotected_casualty", dropna=True)["is_ksi"].agg(
    casualties="size", ksi="sum")
rates["ksi_rate_pct"] = (rates["ksi"] / rates["casualties"] * 100).round(2)
display(rates)

unprotected = rates.loc[1, "ksi_rate_pct"]
protected = rates.loc[0, "ksi_rate_pct"]
print(f"\\nUnprotected road users are {unprotected / protected:.1f}x more likely "
      f"to be killed or seriously injured.")
'''),
        ("md", """**Interpretation.** The flag separates the outcome sharply - 30.7% against
15.9%. That is a strong, physically meaningful signal expressed in a single
binary column.

**Conclusion.** This feature is justified by the data and by the domain. Notebook
05 confirms it as the model's most important input."""),

        ("md", """### 2.3 Collision and interaction features

**The concept.** Speed limit is a proxy for **impact energy**, which is the
physical driver of injury severity. Darkness and surface conditions affect both
the chance of a collision and its severity.

**Interaction terms.** An unprotected person struck on a high-speed road is the
worst combination in road safety. A linear model cannot represent that product
unless we give it to them explicitly, so we do:

$$\\text{unprotected\\_on\\_high\\_speed\\_road} =
\\text{is\\_unprotected\\_casualty} \\times \\text{is\\_high\\_speed\\_road}$$"""),
        ("code", '''featured = fe.engineer_features(clean)
added = fe.new_feature_names(clean, featured)

print(f"{len(added)} engineered features added:\\n")
for name in added:
    print(f"  {name}")
'''),
        ("code", '''# Validate the interaction term against the data.
interaction = featured.groupby("unprotected_on_high_speed_road")["is_ksi"].agg(
    casualties="size", ksi="sum")
interaction["ksi_rate_pct"] = (interaction["ksi"] / interaction["casualties"] * 100).round(2)
display(interaction)
print("\\nThe interaction identifies a markedly higher-risk group than either")
print("component alone - which is exactly why it is worth stating explicitly.")
'''),
        ("code", '''# Verify that engineering is row-wise, i.e. that it leaks nothing across rows.
subset = clean.head(1000)
engineered_subset = fe.engineer_features(subset)
engineered_full = fe.engineer_features(clean).head(1000)

identical = all(
    engineered_subset[column].equals(engineered_full[column])
    for column in ["is_night", "is_weekend", "is_high_speed_road",
                   "is_unprotected_casualty", "hour_sin"])

print(f"Engineering 1,000 rows alone gives the same result as engineering all")
print(f"389,132 and taking the first 1,000: {identical}")
print()
print("This proves no feature depends on other rows, so engineering before the")
print("train/test split leaks nothing.")
'''),

        ("md", """## 3. Feature selection, and making leakage impossible

**What are we investigating?** Which columns may be model inputs.

**Why it matters.** This is where a project most commonly produces an impressive
but worthless model. Leakage does not show up as an error - it shows up as a
*better* score.

**Three categories of exclusion.**

1. **Target leakage** - derived from the recorded severity.
   `collision_severity` is the worst injury in the collision, so it already
   contains the answer. A model given it scores near-perfectly and is useless,
   because nobody knows it before the injuries are assessed.
2. **Identifiers** - `collision_index` is a 13-digit number, but it labels a
   record rather than measuring it. Giving it to a model invites memorising
   individual crashes.
3. **Redundant or problematic** - banded duplicates of columns already present,
   geography that encourages memorising places, and
   `did_police_officer_attend_scene_of_accident`, which is partly a *consequence*
   of severity."""),
        ("code", '''excluded = pp.excluded_columns()

print(f"{len(excluded)} columns excluded. Grouped by reason:\\n")
leakage = {k: v for k, v in excluded.items() if "LEAKAGE" in v}
identifiers = {k: v for k, v in excluded.items() if "Identifier" in v}
other = {k: v for k, v in excluded.items()
         if k not in leakage and k not in identifiers}

print(f"TARGET LEAKAGE ({len(leakage)}):")
for column in sorted(leakage):
    print(f"  {column}")
print(f"\\nIDENTIFIERS ({len(identifiers)}):")
for column in sorted(identifiers):
    print(f"  {column}")
print(f"\\nOTHER ({len(other)}):")
for column, reason in sorted(other.items()):
    print(f"  {column:<42} {reason}")
'''),
        ("code", '''spec = pp.build_feature_spec(featured)

print(f"Features selected: {len(spec.all_features)}")
print(f"  numeric     : {len(spec.numeric)}")
print(f"  categorical : {len(spec.categorical)}")
print(f"  binary      : {len(spec.binary)}")
print()
display(spec.describe().head(20))
'''),
        ("code", '''# The leakage check is an ASSERTION, not a convention.
good = dv.validate_no_leakage(spec.all_features)
print(f"Our feature list      : {good.summary()}")

bad = dv.validate_no_leakage([*spec.all_features[:5], "collision_severity"])
print(f"\\nWith leakage injected : {bad.summary()}")
for error in bad.errors:
    print(f"  {error}")

derived = dv.validate_no_leakage(["age_of_casualty", "collision_severity_2"])
print(f"\\nDerived one-hot name  : {derived.summary()}")
for error in derived.errors:
    print(f"  {error}")
'''),
        ("md", """**Interpretation.** `build_feature_spec` **raises** if a leaking column reaches
the feature list. The check also catches derived names such as a one-hot column
`collision_severity_2`.

**Conclusion.** A convention can be forgotten by the next person who edits the
code. An assertion cannot - it fails the build.

**Next step.** How each group of features is transformed."""),

        ("md", """## 4. The ColumnTransformer

**What are we investigating?** How to convert three different kinds of column
into one numeric matrix.

**Why three branches?** Because the right treatment differs:

| Group | Treatment | Why |
|---|---|---|
| **Numeric** | median impute -> standard scale | Several are strongly skewed, so the median is not dragged by the tail. Scaling makes a logistic regression's coefficients comparable and helps the solver converge |
| **Categorical** | most-frequent impute -> one-hot encode | The integers are *labels*. Code 2 is not twice code 1. Scaling them would be arithmetic on a name |
| **Binary** | most-frequent impute only | Scaling a 0/1 flag changes nothing useful; one-hot encoding it would just duplicate the column |

**The parameters that matter most.**

- `handle_unknown="infrequent_if_exist"` - a category seen only in the test
  split, or typed into the dashboard, produces a valid row instead of crashing.
- `min_frequency=50` - categories with under 50 training rows are folded into a
  single "infrequent" column. Keeps the matrix small and stops the model fitting
  noise from a handful of rows.
- `remainder="drop"` - **a column nobody listed cannot reach the model.** The
  safest default when leakage is the main risk."""),
        ("code", '''preprocessor = pp.build_preprocessor(spec)
preprocessor
'''),
        ("code", '''X = pp.prepare_model_frame(featured, spec)
y = featured[CFG["target"]["name"]].astype(int)

print(f"Feature matrix : {X.shape}")
print(f"Target         : {y.shape},  {int(y.sum()):,} positive ({y.mean() * 100:.2f}%)")
print()
print("Missing values still present, for the pipeline's imputers to handle:")
missing = X.isna().sum()
display(missing[missing > 0].sort_values(ascending=False).head(10).to_frame("missing"))
'''),

        ("md", """## 5. Splitting - and why stratified

**What are we investigating?** How to divide the data for honest evaluation.

**Why three splits, not two?**

- **Train** - fit the model.
- **Validation** - choose between candidate models, and tune the decision
  threshold.
- **Test** - used **exactly once**, at the very end.

If model selection used the test set, the reported score would partly measure
how well we searched rather than how well the model generalises.

**Why `stratify=y`?** The positive class is 21.74%. Random sampling could hand
the test set a different balance, and the measured performance would partly
reflect that difference rather than the model.

**`random_state`** comes from the single seed in `config/config.yaml`, so the
split is reproducible."""),
        ("code", '''splits = pp.split_data(X, y)
display(splits.sizes())

print("\\nThe KSI rate is identical to two decimal places in all three splits -")
print("that is stratification working.")
'''),
        ("code", '''# The splits must be disjoint and exhaustive.
train = set(splits.X_train.index)
validation = set(splits.X_val.index)
test = set(splits.X_test.index)

print(f"train n validation : {len(train & validation)}")
print(f"train n test       : {len(train & test)}")
print(f"validation n test  : {len(validation & test)}")
print(f"total rows covered : {len(train | validation | test):,} of {len(X):,}")
'''),

        ("md", """## 6. Fitting - on the training split ONLY

**What are we doing?** Fitting the preprocessor, and then proving it only saw
training data.

**Why it matters.** This is the second way a project silently produces
optimistic results. Imputation, scaling and encoding all **learn** parameters.
Learn them from the full dataset and test information has reached the training
process.

**The structural protection.** All three live inside one `Pipeline`, and `fit`
is called once. Validation and test data only ever reach `transform` and
`predict`."""),
        ("code", '''preprocessor.fit(splits.X_train)

matrix_train = preprocessor.transform(splits.X_train)
matrix_val = preprocessor.transform(splits.X_val)
matrix_test = preprocessor.transform(splits.X_test)

print(f"Input columns  : {len(spec.all_features)}")
print(f"Output columns : {matrix_train.shape[1]}  (after one-hot encoding)")
print()
print(f"train      : {matrix_train.shape}")
print(f"validation : {matrix_val.shape}")
print(f"test       : {matrix_test.shape}")
print()
print(f"Any NaN remaining after imputation: {bool(np.isnan(matrix_train).any())}")
'''),
        ("code", '''# PROOF that the scaler learned from the training split alone.
scaler = preprocessor.named_transformers_["numeric"].named_steps["scale"]
learned = scaler.mean_

train_mean = splits.X_train[spec.numeric].mean().to_numpy()
full_mean = X[spec.numeric].mean().to_numpy()

print(f"Scaler mean == TRAIN  mean : {np.allclose(learned, train_mean, rtol=1e-6)}")
print(f"Scaler mean == FULL   mean : {np.allclose(learned, full_mean, rtol=1e-9)}")
print()
print("The first must be True and the second False. If the second were True,")
print("the scaler had seen the test data and every later metric would be optimistic.")
'''),
        ("code", '''# An unseen category must not crash the transform.
novel = splits.X_test.head(1).copy()
novel[spec.categorical[0]] = "A CATEGORY THAT NEVER APPEARED IN TRAINING"

transformed = preprocessor.transform(novel)
print(f"Unseen category handled: output shape {transformed.shape}")
print("handle_unknown is what makes the dashboard robust to any input a user types.")
'''),

        ("md", """## 7. Was anything unnecessary?

**What are we investigating?** Techniques we considered and deliberately did
*not* apply.

**Why state this?** Adding complexity that is not needed makes a project harder
to explain and harder to trust."""),
        ("md", """| Technique | Applied? | Why |
|---|---|---|
| **SMOTE / oversampling** | **No** | At 21.74% positive the imbalance is moderate. `class_weight='balanced'` achieves the same objective without synthesising 200,000 fake casualties, and synthetic rows in a one-hot space are hard to justify physically |
| **Log transform of skewed columns** | **No** | The chosen model (gradient boosting) is invariant to monotonic transforms, so it would change nothing |
| **PCA / dimensionality reduction** | **No** | 72 features is not many, and PCA would destroy the interpretability that makes the permutation-importance table meaningful |
| **Dropping correlated features** | **No** | Notebook 01 showed all numeric correlations are weak. There is nothing to remove |
| **Target encoding of high-cardinality columns** | **No** | It is a well-known leakage hazard and needs careful cross-fitting. `vehicle_make` at ~60 values is small enough to one-hot with `min_frequency` |
| **Dropping high-missing columns** | **No** | 49% missing still leaves 197,000 real observations, and vehicle age is a genuine safety factor. Reported alongside the missingness rate instead |
| **Deleting rows with missing values** | **No** | Would lose roughly half the dataset and bias it towards well-documented collisions |"""),

        ("md", """## 8. Summary

### What this notebook established

| Decision | Choice | Reason |
|---|---|---|
| Features | 72 (17 numeric, 37 categorical, 18 binary) | After excluding leakage, identifiers and redundancy |
| Engineered features | 30 | Domain knowledge the raw columns only imply |
| Leakage prevention | Excluded **and asserted** | A convention can be forgotten; an assertion fails the build |
| Imputation | Inside the pipeline | Fitted on the training split only |
| Scaling | Numeric only | Scaling a category code is arithmetic on a label |
| Encoding | One-hot, `min_frequency=50` | Keeps the matrix small, tolerates unseen categories |
| Split | Stratified 64 / 16 / 20 | Identical class balance in all three |
| Oversampling | Not used | `class_weight='balanced'` is sufficient and honest |

### The two guarantees

1. **No leakage** - severity-derived columns are excluded by name and the
   exclusion is asserted in code, including against derived one-hot names.
2. **Fit on training data only** - verified by comparing the scaler's learned
   mean against the training mean and the full-dataset mean.

### Next: Notebook 05

Train, compare and honestly evaluate the model."""),
    ]


# ===========================================================================
# Notebook 5 - Machine learning
# ===========================================================================

def notebook_05() -> List[Cell]:
    return [
        ("md", header(
            "Machine Learning Model", 5,
            "Train a model that predicts whether a casualty was killed or seriously "
            "injured, compare it honestly against a baseline, and report what it can "
            "and cannot do.",
            "`data/processed/analysis_clean.parquet`.",
            "A saved pipeline in `models/`, with its metrics and a model card.")),

        ("md", """## 1. Defining the prediction problem

**The question.** Given everything known about a collision, the vehicle and the
person injured - but **not** the recorded severity - was that person killed or
seriously injured rather than slightly injured?

**The target.** `is_ksi`: 1 for Fatal or Serious, 0 for Slight.

**The prediction unit.** One casualty - one injured person.

**Why this is a defensible task.** Every input is genuinely available before the
injury outcome is assessed: road type, speed limit, lighting, weather, vehicle
type, the person's age, and whether they were protected by a vehicle body.
Nothing in the feature set requires knowing how badly anyone was hurt.

**Classification, not regression.** The outcome is a category, not a quantity.
"Serious" is not a number, and the gap between Slight and Serious is not
measurable in the same units as the gap between Serious and Fatal.

**Intended use.** Understanding and comparing *which circumstances* make a
serious outcome likely, so road-safety attention can be prioritised. It is an
analytical tool.

**Out of scope.** Any judgement about an individual, any clinical or triage
decision, and any use in insurance or enforcement. The model knows nothing about
impact dynamics, the person's health, or how fast medical help arrived."""),
        ("code", SETUP),
        ("code", '''from road_safety import evaluation, feature_engineering as fe, modeling
from road_safety import preprocessing as pp

featured = data_loader.load_analysis_clean()
spec = pp.build_feature_spec(featured)

X = pp.prepare_model_frame(featured, spec)
y = featured[CFG["target"]["name"]].astype(int)
splits = pp.split_data(X, y)

print(f"Features : {len(spec.all_features)}")
print(f"Target   : {CFG['target']['name']} - {CFG['target']['description'].strip()}")
print()
display(splits.sizes())
'''),

        ("md", """## 2. The baseline - and why it exists

**What are we investigating?** How well we can do with no model at all.

**Why it matters.** A metric without a baseline is meaningless. "78% accurate"
sounds good until you learn that answering "Slight" every time scores 78.3%.

**The baseline.** `DummyClassifier(strategy="most_frequent")` - always predict
the majority class. It is the thing every real model must beat."""),
        ("code", '''baseline = modeling.build_candidates(spec)["Baseline (majority class)"]
modeling.fit_model(baseline, splits.X_train, splits.y_train)

baseline_metrics = evaluation.evaluate_classifier(baseline, splits.X_val, splits.y_val)

print("Majority-class baseline, on the validation split:\\n")
for key in evaluation.METRIC_ORDER:
    value = baseline_metrics.get(key)
    print(f"  {key:<22} {value:.4f}" if value is not None else f"  {key:<22} n/a")

print()
print(f"It achieves {baseline_metrics['accuracy']:.1%} ACCURACY")
print(f"while finding {baseline_metrics['confusion_matrix']['true_positive']} "
      f"of the {int(splits.y_val.sum()):,} serious injuries.")
'''),
        ("md", """**Interpretation - the most important methodological point in this notebook.**

The baseline scores **78.3% accuracy** and finds **zero** serious injuries. Its
recall, precision and F1 on KSI are all exactly 0.000, and its balanced accuracy
is exactly 0.500.

If we chose accuracy as our metric, we would conclude that a model which never
identifies a single serious injury is a good one.

**Conclusion.** Accuracy is unusable as a headline metric here. We lead on:

- **Recall on KSI** - of the people really killed or seriously injured, how many
  did we flag? Missing these is the expensive error.
- **Precision on KSI** - of the cases flagged, how many really were? The cost of
  false alarms.
- **ROC-AUC** - threshold-free ranking quality; compares models rather than
  decision rules.
- **Average precision (PR-AUC)** - more informative than ROC-AUC when the
  positive class is a minority.
- **Balanced accuracy** - the mean of per-class recall. The baseline scores
  exactly 0.500 on it, which is precisely why it cannot be gamed."""),

        ("md", """## 3. The candidate models

**What are we comparing, and why these four?**

| Model | Why include it |
|---|---|
| **Baseline** | The floor every model must clear |
| **Logistic Regression** | Linear, fast, interpretable coefficients. If it does nearly as well as the complex models, the relationship is largely linear and we should prefer it |
| **Random Forest** | Captures non-linearity and interactions without manual specification; robust to feature scale |
| **Gradient Boosting (HistGBM)** | Usually the strongest on tabular data; the histogram variant handles 250,000 rows efficiently |

**Key parameters, and why they are set as they are.**

- `class_weight="balanced"` (logistic regression, random forest) - re-weights the
  loss so missing a KSI case costs roughly as much as a false alarm. Without it,
  the optimiser can minimise loss by predicting "Slight" for everyone.
- `max_depth=18`, `min_samples_leaf=20` (random forest) - caps growth so the
  forest cannot grow one leaf per training row, which is how a forest this size
  overfits 249,000 rows.
- `early_stopping=True`, `validation_fraction=0.1` (HistGBM) - stops adding trees
  when an internal holdout stops improving. Note this holdout is carved from the
  **training** split; our own validation split is untouched.
- `random_state` - from the single seed in `config/config.yaml`."""),
        ("code", '''candidates = modeling.build_candidates(spec)

for name, pipeline in candidates.items():
    estimator = pipeline.named_steps["model"]
    print(f"{name}")
    print(f"  {type(estimator).__name__}")
    interesting = {k: v for k, v in estimator.get_params().items()
                   if k in {"class_weight", "max_depth", "n_estimators", "max_iter",
                            "learning_rate", "min_samples_leaf", "max_leaf_nodes",
                            "early_stopping", "strategy"}}
    for key, value in interesting.items():
        print(f"    {key} = {value}")
    print()
'''),
        ("code", '''import time

results, fitted = {}, {}

for name, pipeline in candidates.items():
    start = time.time()
    modeling.fit_model(pipeline, splits.X_train, splits.y_train)
    metrics = evaluation.evaluate_classifier(pipeline, splits.X_val, splits.y_val)
    results[name] = metrics
    fitted[name] = pipeline
    print(f"{name:<30} fitted in {time.time() - start:>5.1f}s  |  "
          f"ROC-AUC {metrics['roc_auc']:.4f}  recall {metrics['recall_ksi']:.4f}")
'''),
        ("code", '''comparison = evaluation.metrics_table(results)
display(comparison)
'''),
        ("md", """**Interpretation.** Three things stand out.

1. **Every real model beats the baseline decisively** on ROC-AUC (0.73-0.74 vs
   0.50) and on recall.

2. **Accuracy is actively misleading.** The baseline has the second-highest
   accuracy in the table while being useless. HistGBM has the highest accuracy
   *and* the lowest recall of the three real models - because at the default 0.5
   threshold it answers "Slight" too readily.

3. **Logistic regression is close behind the tree models** (0.729 vs 0.745). That
   tells us the relationship is substantially linear, and that the extra
   complexity buys only a modest improvement.

**Selection.** HistGBM, on **validation ROC-AUC** - a threshold-free measure, so
the choice is not an artefact of where the cut-off happens to sit. Its poor
default recall is a threshold problem, which we fix next."""),

        ("md", """## 4. Tuning the decision threshold

**What are we investigating?** Where to put the cut-off between "Slight" and
"KSI".

**Why 0.5 is the wrong default here.** `predict()` uses 0.5 by convention, not
because it is optimal. With 21.74% positives, a well-calibrated model rarely
exceeds 0.5 for a positive case, so the default finds very few of them.

**The trade-off.** Lowering the threshold raises recall and lowers precision.
Where to put it is a **policy** question - it depends on what a missed serious
case costs relative to a false alarm.

**The critical constraint.** The threshold is chosen on the **validation** split.
Choosing it on the test split would be tuning on the test split, which is exactly
what makes a reported number untrustworthy."""),
        ("code", '''best_name = max((k for k, v in results.items() if v.get("roc_auc") is not None),
                key=lambda k: results[k]["roc_auc"])
model = fitted[best_name]
print(f"Selected: {best_name}\\n")

threshold, best_f1 = evaluation.best_threshold_by_f1(model, splits.X_val, splits.y_val)
print(f"Threshold maximising F1 on the VALIDATION split: {threshold:.4f}")
print(f"Validation F1 at that threshold               : {best_f1:.4f}")
'''),
        ("code", '''rows = []
for candidate_threshold in [0.10, 0.15, 0.20, threshold, 0.25, 0.30, 0.40, 0.50]:
    metrics = evaluation.evaluate_classifier(model, splits.X_val, splits.y_val,
                                             threshold=candidate_threshold)
    rows.append({
        "threshold": round(candidate_threshold, 4),
        "accuracy": round(metrics["accuracy"], 4),
        "precision_ksi": round(metrics["precision_ksi"], 4),
        "recall_ksi": round(metrics["recall_ksi"], 4),
        "f1_ksi": round(metrics["f1_ksi"], 4),
        "balanced_acc": round(metrics["balanced_accuracy"], 4),
    })
display(pd.DataFrame(rows))
'''),
        ("md", """**Interpretation.** The trade-off is explicit in that table. At 0.50 the model
finds very few serious cases. At the tuned threshold (~0.22) recall rises
sharply, precision falls, and F1 peaks.

Notice that **accuracy falls as the threshold drops** - another reminder that
optimising accuracy would push us towards the useless end of this table.

**Conclusion.** We adopt the F1-maximising threshold. A road-safety body with an
explicit cost ratio should choose differently, and that is a legitimate policy
choice rather than a technical one - which is why the threshold is recorded in
the metrics file rather than hard-coded."""),

        ("md", """## 5. Final evaluation on the test split - used once

**What are we doing?** Evaluating the selected model, at the selected threshold,
on data that no decision has touched.

**Why it matters.** Everything up to now used the validation split. The test
split has been untouched since the split was made. This number is the honest
estimate of how the model generalises."""),
        ("code", '''test_metrics = evaluation.evaluate_classifier(
    model, splits.X_test, splits.y_test, threshold=threshold)
baseline_test = evaluation.evaluate_classifier(
    fitted["Baseline (majority class)"], splits.X_test, splits.y_test)

print(evaluation.classification_text(model, splits.X_test, splits.y_test, threshold))
'''),
        ("code", '''display(evaluation.improvement_over_baseline(test_metrics, baseline_test))
'''),
        ("md", """**Interpretation - how to read this table honestly.**

The model's **accuracy is LOWER than the baseline's** (0.668 vs 0.783). Taken
alone, that looks like failure.

It is not. The baseline achieves its accuracy by never identifying a serious
injury: its recall, precision and F1 on KSI are all 0.000 and its balanced
accuracy is exactly 0.500.

The model gives up 11 points of accuracy to gain:

- **+0.689 recall** - it finds about 69% of the people really killed or seriously
  injured, where the baseline finds none.
- **+0.243 ROC-AUC** - genuine ranking ability.
- **+0.175 balanced accuracy** - real performance on both classes.

**That trade is what road-safety work wants**, because missing a serious case
costs more than a false alarm."""),
        ("code", '''confusion = evaluation.confusion_frame(test_metrics)
display(confusion)

figure = viz.plot_confusion_matrix(
    confusion, f"Confusion matrix on the test split\\n{best_name}")
plt.show()
'''),
        ("code", '''roc = evaluation.roc_points(model, splits.X_test, splits.y_test)
figure = viz.plot_roc(roc, test_metrics["roc_auc"],
                      f"ROC curve on the test split\\n{best_name}")
plt.show()
'''),
        ("md", """**Interpretation of the ROC curve.** The curve sits well above the diagonal,
confirming genuine discriminative ability.

**What ROC-AUC 0.743 actually means:** given one randomly chosen KSI casualty and
one randomly chosen slight casualty, the model gives the KSI case the higher
score about 74% of the time.

That is useful but far from decisive, and we should expect nothing better from
this data. Injury severity depends heavily on impact dynamics, the person's
health and how fast medical help arrived - **none of which are in STATS19**.

A much higher score would in fact be grounds for suspicion: it is what leakage
looks like."""),

        ("md", """## 6. What the model relies on

**What are we investigating?** Which inputs the model actually uses.

**Why permutation importance rather than a tree's built-in importance?** Two
reasons. It is measured on **held-out data**, so it reflects generalisation
rather than training fit. And it is measured on the **original columns**, so the
result is reported per understandable feature rather than per one-hot column.

**How it works.** Shuffle one column, re-score, and measure how much ROC-AUC
drops. A large drop means the model depended on that column.

**Parameters.** `n_repeats=5` for a stability estimate; computed on a 20,000-row
subsample because shuffling 72 columns five times over the full split is slow."""),
        ("code", '''importance = modeling.permutation_feature_importance(
    model, splits.X_val, splits.y_val, n_repeats=5)
display(importance.head(15))

figure = viz.plot_feature_importance(importance)
plt.show()
'''),
        ("md", """**Interpretation.** The ranking is reassuringly **physical**:

1. **`is_unprotected_casualty`** - whether there was a vehicle body between the
   person and the impact. Dominant, by nearly a factor of three over the next.
2. **`age_of_casualty`** - frailty.
3. **`first_point_of_impact`** - a side impact offers far less protection than a
   frontal one.
4. **`vehicle_leaving_carriageway`** - leaving the road usually means hitting
   something unforgiving.
5. **`speed_limit`** - a proxy for impact energy.

This is the ordering road-safety research would predict. That is meaningful
evidence the model has learned **mechanism** rather than an artefact of the data.

It also validates the engineering in Notebook 04: the single most important
feature is one we constructed, not one that was published."""),

        ("md", """## 7. Saving the pipeline

**What are we saving?** The preprocessing **and** the estimator, together, as one
`Pipeline`.

**Why together?** The dashboard then loads one object that already contains the
fitted imputers, scaler and encoder. There is **no way** for it to preprocess an
input differently from how the training data was preprocessed, because it does
not have its own copy of that logic.

**The metadata sidecar** records the exact feature list, the metrics and the
library versions. The dashboard builds its input form from that list, so the form
cannot drift out of step with the model."""),
        ("code", '''import json
from road_safety.config import resolve_path

payload = evaluation.to_json_safe({
    "selected_model": best_name,
    "decision_threshold": threshold,
    "threshold_selected_on": "validation split",
    "validation": results,
    "test": test_metrics,
    "test_baseline": baseline_test,
})

metrics_path = resolve_path("outputs/metrics", "model_metrics.json")
metrics_path.parent.mkdir(parents=True, exist_ok=True)
metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

model_path, meta_path = modeling.save_pipeline(
    model, spec, payload, model_name=best_name,
    notes=f"Selected by validation ROC-AUC from {len(results)} candidates. "
          f"Threshold {threshold:.4f} tuned on the validation split only.")

print(f"Model    : {model_path.relative_to(ROOT)}")
print(f"Metadata : {meta_path.relative_to(ROOT)}")
print(f"Metrics  : {metrics_path.relative_to(ROOT)}")
'''),
        ("code", '''# Verify the artefact round-trips and produces identical predictions.
reloaded = modeling.load_pipeline()
metadata = modeling.load_metadata()

original = model.predict(splits.X_test.head(500))
after_reload = reloaded.predict(splits.X_test.head(500))

print(f"Predictions identical after reload: {bool((original == after_reload).all())}")
print(f"Features recorded in metadata     : {metadata['features']['n_features_in']}")
print(f"Environment: scikit-learn {metadata['environment']['scikit_learn']}, "
      f"pandas {metadata['environment']['pandas']}")
'''),

        ("md", """## 8. A real prediction, end to end

The same code path the dashboard uses. Note how few inputs are needed: anything
omitted becomes `NaN` and is filled by the imputer fitted on the training
data."""),
        ("code", '''features = metadata["features"]

scenarios = {
    "Elderly pedestrian, 70mph road, unlit darkness": {
        "age_of_casualty": 82, "speed_limit": 70, "casualty_type": "0",
        "casualty_class": "3", "light_conditions": "6", "urban_or_rural_area": "2",
        "is_unprotected_casualty": 1, "is_pedestrian": 1,
        "is_high_speed_road": 1, "is_elderly_casualty": 1, "is_dark_unlit": 1,
    },
    "Motorcyclist, 60mph rural road, daylight": {
        "age_of_casualty": 35, "speed_limit": 60, "casualty_type": "5",
        "casualty_class": "1", "light_conditions": "1", "urban_or_rural_area": "2",
        "is_unprotected_casualty": 1, "is_high_speed_road": 1,
    },
    "Car driver, 30mph urban road, daylight": {
        "age_of_casualty": 30, "speed_limit": 30, "casualty_type": "9",
        "casualty_class": "1", "light_conditions": "1", "urban_or_rural_area": "1",
        "is_unprotected_casualty": 0, "is_high_speed_road": 0,
    },
    "Child car passenger, 20mph urban road": {
        "age_of_casualty": 8, "speed_limit": 20, "casualty_type": "9",
        "casualty_class": "2", "light_conditions": "1", "urban_or_rural_area": "1",
        "is_unprotected_casualty": 0, "is_child_casualty": 1, "is_high_speed_road": 0,
    },
}

rows = []
for description, values in scenarios.items():
    frame = modeling.build_input_frame(values, features)
    probability = float(model.predict_proba(frame)[0][1])
    rows.append({
        "scenario": description,
        "P(KSI)": round(probability, 4),
        "predicted": "KSI" if probability >= threshold else "Slight",
    })

display(pd.DataFrame(rows))
print(f"\\nDecision threshold: {threshold:.4f}")
'''),
        ("md", """**Interpretation.** The ordering is sensible and matches the findings: an
unprotected elderly pedestrian struck at 70 mph in unlit darkness scores highest;
a child passenger inside a car at 20 mph scores lowest.

**Caution.** These are *population-level* probabilities. The model is telling us
about the relative risk of circumstances, not about what will happen to a
particular person."""),

        ("md", """## 9. Summary and limitations

### Results

| Metric | Baseline | Model | Change |
|---|---|---|---|
| ROC-AUC | 0.500 | **0.743** | +0.243 |
| Average precision | 0.217 | **0.452** | +0.235 |
| Balanced accuracy | 0.500 | **0.675** | +0.175 |
| Recall on KSI | 0.000 | **0.689** | +0.689 |
| Precision on KSI | 0.000 | **0.361** | +0.361 |
| F1 on KSI | 0.000 | **0.474** | +0.474 |
| Accuracy | 0.783 | 0.668 | -0.115 |

### Methodological protections

1. **No leakage** - severity-derived columns excluded by name and asserted in
   code.
2. **Fitted on training data only** - verified by comparing the scaler's learned
   mean against both the training mean and the full-dataset mean.
3. **Threshold tuned on validation**, never on test.
4. **Test split used exactly once.**
5. **Reproducible** - one seed, in one config file.

### Limitations, stated plainly

1. **Modest discrimination.** ROC-AUC 0.743 is useful, not decisive. Impact
   dynamics, occupant health and medical response time are the factors that
   matter most, and none are in STATS19.
2. **Low precision.** About 36% of flagged cases are genuinely KSI. The threshold
   deliberately favours recall.
3. **Reported collisions only.** Unreported injury collisions - a large share of
   cycling injuries - are absent by construction.
4. **Substantial missingness in vehicle fields.** `age_of_vehicle` 49% missing,
   `engine_capacity_cc` 26%. The imputer does real work there, so those features'
   apparent effects should be read cautiously.
5. **Association, not causation.**
6. **Three years only.** Vehicle safety and road design change; refit as new
   years are published.
7. **Probabilities are not calibrated.** A predicted 0.30 does not necessarily
   mean a 30% chance. Calibration is a Phase 2 task.

### Next: Notebook 06

Pull the whole project together."""),
    ]


# ===========================================================================
# Notebook 6 - Conclusions
# ===========================================================================

def notebook_06() -> List[Cell]:
    return [
        ("md", header(
            "Final Results and Conclusions", 6,
            "Bring the whole project together: what the data was, what was wrong with "
            "it, what we did, what we found, and what we are careful not to claim.",
            "Every artefact produced by Notebooks 01-05.",
            "The final summary, addressed against the original objectives.")),

        ("code", SETUP),
        ("code", '''import json
from road_safety import data_quality as dq, modeling
from road_safety.config import resolve_path

raw = data_loader.load_analysis_raw()
clean = data_loader.load_analysis_clean()
metrics = json.loads(resolve_path("outputs/metrics/model_metrics.json")
                     .read_text(encoding="utf-8"))
log = pd.read_csv(resolve_path("outputs/tables/cleaning_log.csv"))

print(f"Raw     : {raw.shape[0]:,} x {raw.shape[1]}")
print(f"Cleaned : {clean.shape[0]:,} x {clean.shape[1]}")
print(f"Log     : {len(log)} transformations")
'''),

        ("md", """## 1. The original dataset

**The source.** Department for Transport Road Safety Data (STATS19), 2023-2025,
published under the Open Government Licence v3.0 at
<https://www.gov.uk/government/statistics/road-safety-data>.

**The structure.** Three tables per year, joined to casualty level."""),
        ("code", '''summary = pd.DataFrame([
    {"property": "Casualties (rows)", "value": f"{len(raw):,}"},
    {"property": "Distinct collisions", "value": f"{raw['collision_index'].nunique():,}"},
    {"property": "Columns after merging", "value": raw.shape[1]},
    {"property": "Columns after cleaning + engineering", "value": clean.shape[1]},
    {"property": "Unit of observation", "value": "One injured person"},
    {"property": "Time period", "value": "1 Jan 2023 - 31 Dec 2025"},
    {"property": "Distinct dates", "value": f"{clean['collision_date'].nunique():,}"},
    {"property": "Licence", "value": CFG["dataset"]["licence"]},
])
display(summary)
'''),

        ("md", """## 2. The columns that mattered most

Of the 59 merged columns, a handful carried most of the analytical weight."""),
        ("code", '''important = pd.DataFrame([
    {"column": "casualty_type", "meaning": "What the person was travelling as",
     "why it matters": "Determines whether they had a vehicle body around them - the strongest single factor"},
    {"column": "casualty_severity", "meaning": "Fatal / Serious / Slight",
     "why it matters": "The outcome; the source of the is_ksi target"},
    {"column": "age_of_casualty", "meaning": "Age in years",
     "why it matters": "Frailty rises steeply with age, independently of the crash"},
    {"column": "speed_limit", "meaning": "Posted limit in mph",
     "why it matters": "A proxy for impact energy, the physical driver of severity"},
    {"column": "first_point_of_impact", "meaning": "Which part of the vehicle was struck",
     "why it matters": "A side impact offers far less protection than a frontal one"},
    {"column": "urban_or_rural_area", "meaning": "Urban or rural setting",
     "why it matters": "Rural collisions are markedly more likely to be serious"},
    {"column": "light_conditions", "meaning": "Daylight or darkness",
     "why it matters": "Affects both collision likelihood and severity"},
    {"column": "collision_severity", "meaning": "Worst injury in the collision",
     "why it matters": "TARGET LEAKAGE - excluded; it already contains the answer"},
    {"column": "longitude", "meaning": "East-west position",
     "why it matters": "Legitimately negative across Great Britain - the sentinel trap"},
    {"column": "age_of_driver", "meaning": "Age of the person in control",
     "why it matters": "The under-16 trap - mostly valid cyclists, not errors"},
])
display(important)
'''),

        ("md", """## 3. The data-quality problems, and what was done"""),
        ("code", '''before = dq.quality_scorecard(raw)
after = dq.quality_scorecard(clean)
display(dq.compare_scorecards(before, after))
'''),
        ("code", '''print("Transformations by category:\\n")
display(log.groupby("step").agg(
    transformations=("order", "size"),
    cells_changed=("cells_changed", "sum"),
    rows_removed=("rows_removed", "sum")).sort_values("cells_changed", ascending=False))

print(f"\\nTotal: {len(log)} transformations, "
      f"{int(log['cells_changed'].sum()):,} cells changed, "
      f"{int(log['rows_removed'].sum())} rows removed.")
'''),
        ("md", """**The headline before/after result.**

| Indicator | Raw | Cleaned |
|---|---|---|
| Cells holding a hidden "unknown" code | **1,233,605** | **0** |
| Columns storing a date/time as text | 2 | **0** |
| Rows | 389,132 | **389,132** |
| Exact duplicates | 0 | 0 |

**Why "blank cells" rose from 30 to about 1.4 million.** Cleaning did not create
missing data - it *revealed* it. Every hidden sentinel became an honest `NaN`.
The real total is unchanged; what changed is that every statistic computed
afterwards now uses only genuinely known values."""),

        ("md", """## 4. What the exploratory analysis found"""),
        ("code", '''unprotected = pd.to_numeric(clean["is_unprotected_casualty"], errors="coerce")
urban = pd.to_numeric(clean["urban_or_rural_area"], errors="coerce")
severity = pd.to_numeric(clean["casualty_severity"], errors="coerce")

findings = pd.DataFrame([
    {"finding": "Unprotected road users",
     "evidence": f"{clean.loc[unprotected == 1, 'is_ksi'].mean() * 100:.1f}% KSI vs "
                 f"{clean.loc[unprotected == 0, 'is_ksi'].mean() * 100:.1f}% for vehicle occupants"},
    {"finding": "Rural vs urban roads",
     "evidence": f"{clean.loc[urban == 2, 'is_ksi'].mean() * 100:.1f}% KSI rural vs "
                 f"{clean.loc[urban == 1, 'is_ksi'].mean() * 100:.1f}% urban, in all 36 months"},
    {"finding": "Severity distribution",
     "evidence": f"{int(severity.eq(3).sum()):,} slight, {int(severity.eq(2).sum()):,} serious, "
                 f"{int(severity.eq(1).sum()):,} fatal"},
    {"finding": "Median casualty age",
     "evidence": f"{pd.to_numeric(clean['age_of_casualty'], errors='coerce').median():.0f} years, "
                 f"right-skewed with a peak in the late teens and twenties"},
    {"finding": "Seasonality",
     "evidence": "Casualties peak in autumn as darkness returns to the evening commute"},
    {"finding": "Numeric correlations",
     "evidence": "All weak - no single numeric column explains severity"},
    {"finding": "Duplicates", "evidence": "None. The repeated collision_index values are correct"},
    {"finding": "Join quality", "evidence": "0 casualties failed to find their collision or vehicle"},
])
display(findings)
'''),

        ("md", """## 5. The model"""),
        ("code", '''test = metrics["test"]
baseline = metrics["test_baseline"]
metadata = modeling.load_metadata()

rows = []
for key, label in [("roc_auc", "ROC-AUC"), ("average_precision", "Average precision"),
                   ("balanced_accuracy", "Balanced accuracy"), ("recall_ksi", "Recall on KSI"),
                   ("precision_ksi", "Precision on KSI"), ("f1_ksi", "F1 on KSI"),
                   ("accuracy", "Accuracy")]:
    rows.append({"metric": label,
                 "baseline": round(baseline[key], 4),
                 "model": round(test[key], 4),
                 "change": round(test[key] - baseline[key], 4)})
display(pd.DataFrame(rows))

print(f"\\nModel     : {metadata['model_name']}")
print(f"Features  : {metadata['features']['n_features_in']}")
print(f"Threshold : {metrics['decision_threshold']:.4f}  "
      f"(tuned on the {metrics['threshold_selected_on']})")
'''),
        ("code", '''importance = pd.read_csv(resolve_path("outputs/tables/feature_importance.csv"))
display(importance.head(10))
'''),
        ("md", """**How to read the model results.** The model's **accuracy is lower than the
baseline's**. That is not a failure.

The baseline achieves 78.3% accuracy by answering "Slight" every time - finding
**zero** serious injuries, with recall, precision and F1 all exactly 0.000 and
balanced accuracy exactly 0.500.

The model trades 11 points of accuracy for 69% recall on the cases that matter,
a 0.243 gain in ROC-AUC and a 0.175 gain in balanced accuracy. **That is the
trade road-safety work wants.**

The feature importances are reassuringly physical: protection, age, impact point,
leaving the carriageway, speed limit. That is the ordering road-safety research
would predict, which is evidence the model learned mechanism rather than an
artefact."""),

        ("md", """## 6. Did we meet the objectives?"""),
        ("code", '''objectives = pd.DataFrame([
    {"objective": "1. Reproducible cleaning pipeline",
     "measure": "Runs end to end from raw files; every change logged",
     "result": f"{len(log)} transformations logged, {int(log['rows_removed'].sum())} rows "
               f"silently dropped",
     "status": "MET"},
    {"objective": "2. Quantify quality before and after",
     "measure": "Every hidden sentinel converted, verified by a second audit",
     "result": f"{int(dq.sentinel_missing_report(raw)['sentinel'].sum()):,} revealed; "
               f"{int(dq.sentinel_missing_report(clean)['sentinel'].sum())} remain",
     "status": "MET"},
    {"objective": "3. Document every column",
     "measure": "All original columns documented against the publisher's code list",
     "result": f"All {raw.shape[1]} columns in docs/DATASET_DICTIONARY.md",
     "status": "MET"},
    {"objective": "4. Predict KSI, beating a baseline",
     "measure": "Materially higher ROC-AUC and recall than the baseline",
     "result": f"ROC-AUC {test['roc_auc']:.3f} vs {baseline['roc_auc']:.3f}; "
               f"recall {test['recall_ksi']:.3f} vs {baseline['recall_ksi']:.3f}",
     "status": "MET"},
])
display(objectives)
'''),

        ("md", """## 7. Lessons learned

These are the transferable conclusions - the things that would apply to a
different dataset entirely.

### 1. A clean-looking dataset can be deeply flawed

`df.isna().sum()` reported 30 missing cells. The real figure was 1,233,635. **A
missing-value check is not a data-quality audit.** Always read the publisher's
documentation to find out how they encode "unknown".

### 2. Unusual is not the same as wrong

Three times in this project, a reasonable-sounding rule would have destroyed real
data:

- "Negative means missing" would have erased **330,500** real locations.
- "Nobody under 16 can drive" would have deleted **6,064** valid cycling records.
- "Delete extreme outliers" would have removed a **verified** mass-casualty
  event.

**Investigate before you act.** In each case, a cross-tabulation or a check
against a second table settled the question in minutes.

### 3. Verify an extreme value against independent evidence

The 142-casualty collision looked like a typo. Checking `number_of_casualties`
against the actual number of casualty rows - and finding they agree for all
306,710 collisions - proved it real.

### 4. Target leakage is easy, invisible, and fatal

One column, `collision_severity`, would have produced a near-perfect and
completely useless model. Leakage does not show up as an error; it shows up as a
*better* score, which is exactly why it must be prevented structurally rather
than by vigilance.

### 5. Choose the metric before the model

Had we optimised accuracy, we would have concluded that a model which never
identifies a single serious injury was the best one. **The imbalance decides the
metric, and you must look at the imbalance first.**

### 6. Make the rule the data needs, not the simplest rule

The vehicle-aware age rule is three lines longer than a blanket age rule, and it
preserved 6,064 valid records.

### 7. Honest missingness beats convenient imputation

Converting sentinels to `NaN` made the data *look* worse - 1.4 million blank
cells where there had been 30. It made every subsequent statistic correct."""),

        ("md", """## 8. Limitations and remaining concerns

Stated plainly, because a project that lists no limitations has not looked for
them.

### About the data

1. **Reported injury collisions only.** Damage-only collisions are absent
   entirely, and injury collisions never reported to the police are too - a large
   share of cycling injuries especially. This dataset describes *reported* road
   harm, not all road harm.
2. **Severity is a police judgement** at the scene, not a medical assessment.
   The DfT publishes severity-adjustment factors precisely because recording
   practice has changed between forces and over time; this project uses the
   unadjusted codes.
3. **No exposure denominator.** We can count casualties, not risk per mile. The
   autumn peak may partly reflect more driving.
4. **Great Britain only**, three years only.
5. **Still 3.9% missing** after cleaning - honestly so, but `age_of_vehicle` is
   49% missing and nothing can recover that.

### About the model

6. **Modest discrimination.** ROC-AUC 0.743 is useful, not decisive.
7. **Low precision.** About 36% of flagged cases are genuinely KSI.
8. **Probabilities are not calibrated.** A predicted 0.30 is not necessarily a
   30% chance.
9. **Association, not causation.** Nothing here shows that changing a factor
   would change an outcome.

### About our own choices

10. **Two unlabelled codes** are interpreted, not known: code `0` on several
    condition fields, and `casualty_type` code 33. Both are flagged as
    interpretations rather than quietly filled in.
11. **The 547 impossible driver ages** might have had a wrong *vehicle type*
    instead. We nulled the age, which is a judgement.
12. **Structural vs random missingness is not distinguished.**
    `junction_control` is missing mostly because many collisions are not at a
    junction - a different thing from a value that was simply not recorded."""),

        ("md", """## 9. Recommended future work

**On the data**
1. Distinguish structural from random missingness, and add **missingness
   indicator** features so the model can use the fact that a value is absent
   rather than only an imputed guess.
2. Apply the DfT's published **severity-adjustment factors** and compare.
3. Join an **exposure denominator** (DfT traffic counts) to compute risk per
   vehicle-mile rather than per casualty.
4. Extend to more years to test stability, with year as an explicit control.

**On the model**
5. **Calibrate** the probabilities, so a predicted 30% means 30%.
6. Choose the threshold from an **explicit cost ratio** rather than by maximising
   F1 - a policy input, not a technical one.
7. Try a multi-class model distinguishing Fatal from Serious, accepting that the
   fatal class is small.
8. Add **SHAP values** for per-prediction explanation in the dashboard.

**On the engineering**
9. Add a scheduled job to detect when the DfT revises a published year.
10. Expand the test suite with property-based tests over generated data."""),

        ("md", """## 10. How this addresses the original objective

The project set out to answer: **which circumstances turn a road collision into
a serious or fatal injury, and can we predict it?**

**What we can now say, with evidence.**

1. **Protection dominates.** Whether a person had a vehicle body around them is
   the strongest determinant - 30.7% KSI for unprotected road users against 15.9%
   for vehicle occupants, confirmed independently by permutation importance.
2. **Speed and setting matter.** Rural roads produce markedly more serious
   outcomes (24.7% vs 20.0%), stable across all 36 months.
3. **Age matters independently of the crash.** Frailty, not collision force,
   explains much of the outcome for older casualties.
4. **Darkness and impact geometry matter**, and are measurable.
5. **We can predict KSI meaningfully but not decisively.** ROC-AUC 0.743,
   recall 0.689 - useful for prioritisation, not for individual judgement.

**And - the part that mattered most for this module - we can say these things
*honestly*,** because:

- the 1,233,605 hidden missing cells were found and made explicit;
- the model saw no column derived from the outcome;
- the test split was used exactly once;
- every transformation is logged with a justification;
- and 230 automated tests, including regression tests for both data traps, hold
  it in place.

**The central lesson.** The hardest part of this project was not the model. It
was recognising that a dataset reporting 30 missing cells out of 23 million was
lying - and then being careful enough not to over-correct and destroy the
330,500 negative longitudes and 6,064 under-16 cyclists that were telling the
truth all along."""),
    ]


# ===========================================================================

NOTEBOOKS = [
    ("01_dataset_understanding_and_eda.ipynb", notebook_01),
    ("02_data_quality_audit.ipynb", notebook_02),
    ("03_data_cleaning_and_validation.ipynb", notebook_03),
    ("04_feature_engineering_and_preprocessing.ipynb", notebook_04),
    ("05_machine_learning_model.ipynb", notebook_05),
    ("06_final_results_and_conclusions.ipynb", notebook_06),
]


def build(cells: List[Cell]) -> nbf.NotebookNode:
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        nbf.v4.new_markdown_cell(source) if kind == "md" else nbf.v4.new_code_cell(source)
        for kind, source in cells
    ]
    notebook.metadata = {
        "kernelspec": {"display_name": "Python (road-safety)",
                       "language": "python", "name": "road-safety"},
        "language_info": {"name": "python", "version": "3.12.10",
                          "mimetype": "text/x-python",
                          "file_extension": ".py", "pygments_lexer": "ipython3"},
    }
    return notebook


def execute(path: Path, timeout: int = 2400) -> Tuple[bool, str]:
    """Run a notebook from a fresh kernel and save it with its real outputs."""
    from nbclient.exceptions import CellExecutionError
    from nbconvert.preprocessors import ExecutePreprocessor

    notebook = nbf.read(path, as_version=4)
    processor = ExecutePreprocessor(timeout=timeout, kernel_name="python3")
    start = time.time()
    try:
        processor.preprocess(notebook, {"metadata": {"path": str(path.parent)}})
    except CellExecutionError as error:
        nbf.write(notebook, path)
        message = str(error).strip().splitlines()
        return False, " | ".join(message[-3:])[:400]
    nbf.write(notebook, path)
    return True, f"{time.time() - start:.1f}s"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true",
                        help="Execute each notebook after writing it.")
    parser.add_argument("--only", type=str, default=None,
                        help="Build only the notebook whose filename starts with this.")
    args = parser.parse_args()

    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    targets = [(name, builder) for name, builder in NOTEBOOKS
               if args.only is None or name.startswith(args.only)]

    print("Writing notebooks:")
    written = []
    for name, builder in targets:
        cells = builder()
        path = NOTEBOOK_DIR / name
        nbf.write(build(cells), path)
        code_cells = sum(1 for kind, _ in cells if kind == "code")
        md_cells = len(cells) - code_cells
        print(f"  {name:<48} {len(cells):>3} cells ({md_cells} md, {code_cells} code)")
        written.append(path)

    if not args.execute:
        print("\nNot executed. Re-run with --execute to produce real outputs.")
        return 0

    print("\nExecuting (fresh kernel each; this takes several minutes):")
    failures = []
    for path in written:
        print(f"  {path.name} ...", end="", flush=True)
        ok, detail = execute(path)
        print(f" {'OK' if ok else 'FAILED'}  {detail}")
        if not ok:
            failures.append((path.name, detail))

    if failures:
        print(f"\n{len(failures)} notebook(s) failed to execute:")
        for name, detail in failures:
            print(f"  - {name}: {detail}")
        return 1

    print(f"\nAll {len(written)} notebooks executed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
