# Predicting the Severity of Road Casualties in Great Britain

**CET341 - Data Cleansing & Preprocessing - Fall 2026**
Phase 1: Dataset & Problem Documentation, with a complete reproducible pipeline,
an interactive dashboard and a trained prediction model.

---

## What this project is about

Around **130,000 people a year** are injured on the roads of Great Britain. The
police record every reported collision on the STATS19 form, and the Department
for Transport publishes the result as open data. But the file is built for
administrative completeness, not analysis:

- the data arrives as **three separate tables** that must be joined correctly;
- almost every category is an **integer code** (`weather_conditions = 2`);
- and *"not known"* is stored as the number **`-1`**, not as a blank cell.

That last point is the heart of the project. Run `df.isna().sum()` on the raw
merged data and it reports **30 missing cells out of 22.9 million**. The real
figure is **1,233,635 (5.37%)**. A mean driver age taken straight from the raw
column silently averages in 22,168 values of `-1`.

So the dataset looks clean and is not. Everything downstream - every chart,
every statistic, every model - is wrong until that is fixed. This project fixes
it, documents every change, and then uses the result to predict whether a
casualty was **Killed or Seriously Injured (KSI)** rather than slightly injured.

### Objective

1. Build a **reproducible cleaning pipeline** from the three raw tables to one
   trustworthy casualty-level dataset, logging every transformation.
2. **Quantify** the data-quality problems before and after, with real figures.
3. **Explain every column** well enough that a reader can interpret it.
4. Train a model that predicts KSI using only information available *before* the
   outcome is known, and beat a majority-class baseline on recall and ROC-AUC.

---

## Headline results

| | |
|---|---|
| Casualties analysed | **389,132** (one row = one injured person) |
| Distinct collisions | 306,710 |
| Columns after merging | 59 raw, 93 after cleaning and feature engineering |
| Hidden missing cells found | **1,233,605** stored as sentinel codes |
| Logged cleaning transformations | 56, with 0 rows silently dropped |
| Target | `is_ksi` - 21.7% positive (84,592 of 389,132) |
| Selected model | Gradient Boosting (HistGradientBoosting) |
| Test ROC-AUC | **0.743** vs 0.500 for the baseline |
| Test recall on KSI | **0.689** vs 0.000 for the baseline |

See `docs/MODEL_CARD.md` for the full metric table and the limitations.

### Three findings worth knowing

1. **Protection dominates everything else.** Unprotected road users
   (pedestrians, cyclists, motorcyclists) are far more likely to be seriously
   hurt than people inside a vehicle. `is_unprotected_casualty` is the model's
   single most important feature by a wide margin.
2. **Missingness was hidden.** 49% of `age_of_vehicle` and 46% of
   `junction_control` are unknown - invisible until the sentinel codes are
   honoured.
3. **Unusual is not the same as wrong.** 6,611 rows record a "driver" under 16.
   A blanket rule would have nulled them all. Cross-tabulating against vehicle
   type shows 5,059 are **cyclists** and 863 are **e-scooter riders** - entirely
   valid. Only 547 are real errors. The cleaning rule is vehicle-aware for
   exactly this reason.

---

## The dataset

| | |
|---|---|
| **Name** | Road Safety Data (STATS19) |
| **Publisher** | Department for Transport, United Kingdom |
| **Page** | <https://www.gov.uk/government/statistics/road-safety-data> |
| **Licence** | [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) |
| **Years used** | 2023, 2024, 2025 (the three latest full years) |
| **Download** | Direct HTTPS, **no account or API key needed** |
| **Size** | 152.1 MB across 10 files |

Three tables are published per year and joined into one casualty-level dataset:

```
casualty   389,132 rows x 24 cols   one row per injured person   <- the base
collision  306,710 rows x 44 cols   one row per collision
vehicle    557,277 rows x 32 cols   one row per vehicle involved
```

```
casualty
   |-- LEFT JOIN collision  ON collision_index                        (many-to-one)
   '-- LEFT JOIN vehicle    ON collision_index + vehicle_reference    (many-to-one)
```

Both joins matched completely - 0 casualties failed to find their context.

**One row is one injured person.** A collision that injured four people
contributes four rows. So a repeated `collision_index` is **not** a duplicate; it
is a second person hurt in the same crash.

Full column-by-column documentation, with real missingness figures and the
official DfT code lists, is in **`docs/DATASET_DICTIONARY.md`**.

### Attribution

> Contains public sector information licensed under the Open Government Licence
> v3.0. Source: Department for Transport, *Road Safety Data* (STATS19),
> <https://www.gov.uk/government/statistics/road-safety-data>, accessed October
> 2026.

---

## Directory structure

```
D:\Project Data Cleansing\
|
+-- README.md                     <- you are here
+-- requirements.txt              pinned dependency versions
+-- pytest.ini
+-- config\config.yaml            ALL paths and parameters live here
|
+-- data\
|   +-- raw\                      the published CSVs - NEVER modified
|   |   '-- MANIFEST.json         provenance: URL, date, size, SHA-256, row counts
|   +-- interim\                  merged-but-uncleaned data, code lookup
|   '-- processed\                the cleaned, model-ready dataset
|
+-- src\road_safety\              the library everything else reuses
|   +-- config.py                 finds the project root, loads config.yaml
|   +-- data_loader.py            reads the raw tables, joins them, code labels
|   +-- data_validation.py        schema, key, range and leakage checks
|   +-- data_quality.py           the audit (read-only; changes nothing)
|   +-- cleaning.py               the cleaning pipeline + its transformation log
|   +-- feature_engineering.py    domain features
|   +-- preprocessing.py          ColumnTransformer, splitting, leakage guards
|   +-- modeling.py               candidates, training, saving, prediction
|   +-- evaluation.py             metrics, curves, threshold tuning
|   '-- visualization.py          aggregations + the eight chart types
|
+-- notebooks\                    01..06, the academic walkthrough
+-- scripts\
|   +-- download_data.py          fetch and verify the raw data
|   +-- run_pipeline.py           the whole pipeline end to end
|   +-- build_docs.py             generate the data-driven documentation
|   +-- build_report.py           generate the Word and PDF report
|   +-- build_presentation.py     generate the 8-slide deck
|   '-- verify_project.py         check every deliverable actually exists and works
|
+-- dashboard\app.py              the Streamlit application
+-- models\                       the saved pipeline + its metadata sidecar
+-- outputs\                      figures, tables, metrics, cleaned samples
+-- reports\                      phase1_report.docx / .pdf
+-- presentation\                 the .pptx + speaker notes
+-- tests\                        230 automated tests
'-- docs\                         dictionary, selection, quality report, model card
```

**Everything reuses `src/road_safety/`.** The notebooks, the dashboard, the
scripts and the tests all import the same cleaning and preprocessing functions,
so there is exactly one implementation of each step and the dashboard cannot
display a number that differs from the report.

---

## Setup (Windows / PowerShell)

Requires **Python 3.12**. The project is pinned to 3.12 rather than 3.13+ because
the dependency set has stable wheels there.

```powershell
cd "D:\Project Data Cleansing"

py -3.12 -m venv .venv

.\.venv\Scripts\python.exe -m pip install --upgrade pip

.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Register the kernel so the notebooks can find the environment:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name road-safety --display-name "Python (road-safety)"
```

### Check it worked

```powershell
.\.venv\Scripts\python.exe -c "import pandas, sklearn, streamlit, plotly; print('ok')"
```

---

## Running the project

### 1. Download the data (~1 minute)

```powershell
.\.venv\Scripts\python.exe scripts\download_data.py
```

Downloads the nine CSVs plus the official data-guide workbook, verifies each
file, counts the rows, builds the code lookup and writes
`data/raw/MANIFEST.json` with a SHA-256 for every file.

`--verify` re-checks what is already there without downloading;
`--force` re-downloads.

### 2. Run the pipeline (~9 minutes)

```powershell
.\.venv\Scripts\python.exe scripts\run_pipeline.py
```

Loads and merges the raw tables, audits them, cleans them, engineers features,
audits again, builds every figure and table, trains and compares four models,
tunes the decision threshold on the validation split, evaluates once on the test
split, and saves the fitted pipeline.

```powershell
.\.venv\Scripts\python.exe scripts\run_pipeline.py --quick       # 20k rows/year smoke test
.\.venv\Scripts\python.exe scripts\run_pipeline.py --skip-model  # cleaning stages only
```

> `--quick` truncates each table independently, which breaks the joins between
> them on purpose. Its numbers are **not** valid results - it exists to check
> that the code runs.

### 3. Generate the documents

```powershell
.\.venv\Scripts\python.exe scripts\build_docs.py          # docs\*.md from the real data
.\.venv\Scripts\python.exe scripts\build_report.py        # reports\phase1_report.docx + .pdf
.\.venv\Scripts\python.exe scripts\build_presentation.py  # presentation\*.pptx
```

### 4. Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q          # the whole suite
.\.venv\Scripts\python.exe -m pytest -v tests\test_cleaning.py
```

Tests that need the downloaded data or a trained model skip cleanly when those
are absent, so the suite is useful before the pipeline has ever run.

### 5. Launch the dashboard

```powershell
.\.venv\Scripts\streamlit.exe run dashboard\app.py
```

Then open <http://localhost:8501>. It must be launched from the project root.

### 6. Verify everything

```powershell
.\.venv\Scripts\python.exe scripts\verify_project.py
```

Checks each deliverable actually exists and works - loads the model and makes a
real prediction, counts the slides in the PowerPoint, confirms the report
contains all seven required sections, and confirms the raw data is unchanged.

### Run the whole thing from scratch

```powershell
cd "D:\Project Data Cleansing"
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe scripts\run_pipeline.py
.\.venv\Scripts\python.exe scripts\build_docs.py
.\.venv\Scripts\python.exe scripts\build_report.py
.\.venv\Scripts\python.exe scripts\build_presentation.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\verify_project.py
```

---

## The notebooks

Run them in order; each depends on the one before. Select the
**Python (road-safety)** kernel.

| Notebook | What it covers |
|---|---|
| `01_dataset_understanding_and_eda.ipynb` | Source, provenance, what one row is, every column explained, and all eight required chart types |
| `02_data_quality_audit.ipynb` | Every defect measured, with confirmed defects separated from merely suspicious values |
| `03_data_cleaning_and_validation.ipynb` | Each transformation: evidence, options, choice, effect, validation |
| `04_feature_engineering_and_preprocessing.ipynb` | Cleaning vs engineering vs preprocessing; the ColumnTransformer; leakage prevention |
| `05_machine_learning_model.ipynb` | Baseline, four candidates, threshold tuning, honest evaluation |
| `06_final_results_and_conclusions.ipynb` | What was found, what was learned, what the limitations are |

Notebooks 01-04 run in a couple of minutes each; 05 takes about five minutes.

---

## Using the model

### In the dashboard

Go to **G. Severity prediction**, describe a casualty and the collision, and
press *Predict severity*. The inputs are assembled into the exact schema the
pipeline was trained on, the fitted preprocessing is applied, and the real saved
model produces the probability. Features left as *Not known* are filled by the
imputer that was fitted on the training data. The **Batch prediction** tab scores
an uploaded CSV, and offers a template with the expected columns.

### In Python

```python
import sys; sys.path.insert(0, "src")
from road_safety import modeling

pipeline = modeling.load_pipeline()
features = modeling.load_metadata()["features"]

row = modeling.build_input_frame(
    {
        "age_of_casualty": 72,
        "speed_limit": 60,
        "casualty_type": "0",       # pedestrian
        "light_conditions": "6",    # darkness, no lighting
        "is_unprotected_casualty": 1,
    },
    features,
)

prediction = modeling.predict_one(pipeline, row)
print(prediction.label, round(prediction.probability_ksi, 3))
```

Any feature you omit becomes `NaN` and is imputed, so you can supply ten inputs
to a model that consumes seventy-two.

> The decision threshold is **not 0.5**. It was tuned on the validation split and
> is recorded in `outputs/metrics/model_metrics.json`; the dashboard applies it
> automatically.

---

## Deliverables

| Deliverable | Location |
|---|---|
| Word report | `reports/phase1_report.docx` |
| PDF report | `reports/phase1_report.pdf` |
| Presentation (8 slides) | `presentation/CET341_Project_Presentation.pptx` |
| Speaker notes | `presentation/speaker_notes.md` |
| Dashboard | `dashboard/app.py` |
| Trained model | `models/ksi_pipeline.joblib` + `_metadata.json` |
| Data dictionary | `docs/DATASET_DICTIONARY.md` |
| Dataset selection | `docs/DATASET_SELECTION.md` |
| Data quality report | `docs/DATA_QUALITY_REPORT.md` |
| Model card | `docs/MODEL_CARD.md` |
| Requirements checklist | `docs/INSTRUCTOR_REQUIREMENTS_CHECKLIST.md` |
| Reproducibility notes | `docs/REPRODUCIBILITY.md` |
| Figures / tables / metrics | `outputs/figures/`, `outputs/tables/`, `outputs/metrics/` |
| Cleaning log | `outputs/tables/cleaning_log.csv` |

---

## Troubleshooting

**`FileNotFoundError: ... Run 'python scripts/download_data.py' first`**
The raw data is not there. Run the download script. The `data/raw` folder is
deliberately not committed to Git.

**The dashboard says the cleaned dataset is not available**
Run `scripts/run_pipeline.py`. The dashboard reads
`data/processed/analysis_clean.parquet`, which the pipeline produces.

**`ModuleNotFoundError: No module named 'road_safety'`**
Run from the project root, or use the venv's interpreter. The scripts,
notebooks and dashboard add `src/` to `sys.path` themselves; `pytest.ini` sets
`pythonpath = src`.

**A notebook cannot find the kernel**
Register it:
`.\.venv\Scripts\python.exe -m ipykernel install --user --name road-safety`.

**`streamlit: command not found`**
Use the venv copy: `.\.venv\Scripts\streamlit.exe run dashboard\app.py`.

**Pandas warns about mixed types when reading a CSV**
Expected, and already handled - the loader passes `low_memory=False` and reads
identifier columns as strings so 13-digit references do not become floats.

**`UserWarning: Could not find the number of physical cores`**
A harmless joblib warning on Windows. Silence it with
`$env:LOKY_MAX_CPU_COUNT = "4"`.

**The pipeline is slow**
Most of the nine minutes is model fitting and permutation importance. Use
`--skip-model` if you only need the cleaning outputs.

**A download fails**
The files are public. Retry, or download manually from the
[dataset page](https://www.gov.uk/government/statistics/road-safety-data) into
`data/raw/` keeping the published filenames, then run
`scripts/download_data.py --verify`.

---

## Known limitations

These are stated plainly here and in the report rather than buried.

1. **Reported injury collisions only.** Damage-only collisions are absent
   entirely, and so are injury collisions never reported to the police - a large
   share of cycling injuries especially. The data describes *reported* road harm,
   not all road harm.
2. **Severity is a police judgement**, made at the scene rather than medically.
   The DfT publishes severity-adjustment factors precisely because recording
   practice has changed; this project uses the unadjusted codes and says so.
3. **Modest model discrimination.** A test ROC-AUC of 0.743 is useful, not
   decisive. Injury severity depends heavily on impact dynamics, occupant health
   and medical response time, none of which are in STATS19.
4. **Low precision at the chosen threshold.** About 36% of flagged cases are
   genuinely KSI. The threshold deliberately favours recall; a different
   operating point is a policy choice, not a technical one.
5. **Substantial missingness in vehicle fields.** `age_of_vehicle` is 49%
   missing and `engine_capacity_cc` 26%, so the imputer does real work there and
   those features' apparent effects should be read cautiously.
6. **Association, not causation.** Nothing here shows that changing a factor
   would change an outcome.
7. **Great Britain, three years.** Northern Ireland is published separately, and
   the model should be refitted as new years appear.
8. **Two unlabelled codes.** The official code list leaves the label for code `0`
   blank on several condition fields. This project reads it as "none recorded"
   and **marks that reading as an interpretation** rather than asserting it.

---

## Licence

The project code is released under the MIT Licence (see `LICENSE`).

The **data** is not covered by that licence. It is Crown copyright, published
under the Open Government Licence v3.0, and must be attributed as shown above.
`data/raw/` is excluded from version control.
